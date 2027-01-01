#pragma once

// Products of staged tiles on Volta's tensor cores, which take FP16 operands only, as 8x8x4
// products (mma.m8n8k4). A tile's rows and columns hold 64 values of K each in gemm_swz64's order.
// The instruction runs once per quad pair, so a warp's four quad pairs multiply 32 rows, eight
// each, by the same eight columns, and no lane needs another lane's operand.
//
// PTX fragment layouts of mma.m8n8k4.row.col (quad pair q: lanes 4q..4q+3 and 4q+16..4q+19,
// h = lane / 16): A row (lane % 4) + 4h with k 0..3; B column (lane % 4) + 4h with k 0..3; FP32
// accumulator i at row (lane & 1) + (i & 2) + 4h, column (i & 4) + (lane & 2) + (i & 1).
//
// Columns are BF16 values staged as their FP16 roundings, saturated at +-65504. What saturation
// takes from a value of 2^16 or more is added in FP32 (tile_excess).

#include "ops/common/rowsplit_mma.cuh"
#include "ops/linear/sm70/sm70_bf16_f16.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

// Volta device code alone. NINFER_SM70_DEVICE covers Pascal too, which has no tensor cores.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 750
#    define NINFER_VOLTA_DEVICE 1
#endif

namespace ninfer::ops::detail::sm70 {

__device__ __forceinline__ void hmma884(float (&c)[8], unsigned a0, unsigned a1, unsigned b0,
                                        unsigned b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700 || __CUDA_ARCH__ == 750)
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]),
                   "+f"(c[6]), "+f"(c[7])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
#else
    (void)c;
    (void)a0;
    (void)a1;
    (void)b0;
    (void)b1;
#    if defined(__CUDA_ARCH__)
    asm volatile("trap;"); // no other card has the instruction
#    endif
#endif
}

// A lane's place in the operand and accumulator fragments above.
struct TileLane {
    int quad; // the quad pair, which holds rows 8 quad to 8 quad + 7 of 32
    int line; // the operand row or column of its eight
    int low;  // the accumulators' row and column bits that the lane fixes
    int bit1;

    __device__ __forceinline__ TileLane() {
        const int lane = static_cast<int>(threadIdx.x) & 31;
        quad           = (lane >> 2) & 3;
        line           = (lane & 3) | ((lane >> 4) << 2);
        low            = (lane & 1) | ((lane >> 4) << 2);
        bit1           = lane & 2;
    }

    // Accumulator i's row of 32 and column of eight.
    __device__ __forceinline__ int row(int i) const { return 8 * quad + low + (i & 2); }

    __device__ __forceinline__ int column(int i) const { return (i & 4) + bit1 + (i & 1); }
};

// Stages eight BF16 values of a column as FP16. True if one of them was beyond FP16.
__device__ __forceinline__ bool stage_f16_column(void* dst, const void* src, bool present) {
    if (!present) {
        *static_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
        return false;
    }
    const uint4 v             = __ldcg(static_cast<const uint4*>(src));
    *static_cast<uint4*>(dst) = make_uint4(bf16x2_to_f16x2(v.x), bf16x2_to_f16x2(v.y),
                                           bf16x2_to_f16x2(v.z), bf16x2_to_f16x2(v.w));
    return bf16x2_beyond_f16(v.x) || bf16x2_beyond_f16(v.y) || bf16x2_beyond_f16(v.z) ||
           bf16x2_beyond_f16(v.w);
}

// Adds the 64 values of K that the tile holds to the warp's sums: 32 RowTiles rows by the
// 8 ColumnTiles columns from column0. Quad pairs next to each other take the halves of an
// eight-value chunk in opposite order: a load of 32 rows then takes two passes over the banks, not
// four.
template <int RowTiles, int ColumnTiles>
__device__ __forceinline__ void add_tile(float (&sums)[RowTiles][ColumnTiles][8], const void* rows,
                                         const void* columns, int column0, const TileLane& at) {
    const auto* a = static_cast<const std::uint16_t*>(rows);
    const auto* b = static_cast<const std::uint16_t*>(columns);
#pragma unroll
    for (int step = 0; step < 16; ++step) {
        const int k = gemm_swz64(at.line, (step >> 1) * 8) + (((step ^ at.quad) & 1) << 2);
        uint2 row[RowTiles];
#pragma unroll
        for (int i = 0; i < RowTiles; ++i) {
            row[i] = *reinterpret_cast<const uint2*>(a + (32 * i + 8 * at.quad + at.line) * 64 + k);
        }
#pragma unroll
        for (int j = 0; j < ColumnTiles; ++j) {
            const uint2 column =
                *reinterpret_cast<const uint2*>(b + (column0 + 8 * j + at.line) * 64 + k);
#pragma unroll
            for (int i = 0; i < RowTiles; ++i) {
                hmma884(sums[i][j], row[i].x, row[i].y, column.x, column.y);
            }
        }
    }
}

// The same for a tile of 16 rows and the eight columns from column0: quad pairs 2 and 3 take the
// other half of K for the rows of pairs 0 and 1. join_tile16 adds the two at the end.
__device__ __forceinline__ void add_tile16(float (&sums)[8], const void* rows, const void* columns,
                                           int column0, const TileLane& at) {
    const auto* a  = static_cast<const std::uint16_t*>(rows);
    const auto* b  = static_cast<const std::uint16_t*>(columns);
    const int half = (((at.quad >> 1) ^ at.quad) & 1) << 2;
#pragma unroll
    for (int chunk = 0; chunk < 8; ++chunk) {
        const int k = gemm_swz64(at.line, chunk * 8) + half;
        const uint2 row =
            *reinterpret_cast<const uint2*>(a + (8 * (at.quad & 1) + at.line) * 64 + k);
        const uint2 column = *reinterpret_cast<const uint2*>(b + (column0 + at.line) * 64 + k);
        hmma884(sums, row.x, row.y, column.x, column.y);
    }
}

__device__ __forceinline__ void join_tile16(float (&sums)[8]) {
    const int other = (static_cast<int>(threadIdx.x) & 31) ^ 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) { sums[i] += __shfl_sync(0xffffffffu, sums[i], other); }
}

// One row's FP16 weights of a tile times what staging took from a column's 64 BF16 values.
__device__ __forceinline__ float tile_excess(const void* rows, int row,
                                             const __nv_bfloat16* column) {
    const auto* a = static_cast<const std::uint16_t*>(rows) + row * 64;
    float sum     = 0.0f;
#pragma unroll 1
    for (int k = 0; k < 64; k += 2) {
        const unsigned word = *reinterpret_cast<const unsigned*>(column + k);
        if (!bf16x2_beyond_f16(word)) { continue; }
        const float2 w = __half22float2(*reinterpret_cast<const __half2*>(a + gemm_swz64(row, k)));
        sum            = fmaf(w.x, saturated_excess(__uint_as_float(word << 16)), sum);
        sum            = fmaf(w.y, saturated_excess(__uint_as_float(word & 0xffff0000u)), sum);
    }
    return sum;
}

// Rows 16 half to 16 half + 15 of 32 rows' sums in the accumulator layout of mma.m16n8k16: rows g
// and g + 8 (g = lane / 4) by columns 2 (lane % 4) and the next, row by row.
__device__ __forceinline__ float4 m16n8_sums(const float (&sums)[8], int half) {
    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int row    = lane >> 2;
    const int pair   = lane & 3;
    const int source = ((row >> 2) << 4) | ((pair & 1) << 1) | (row & 1);
    float out[4]     = {};
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        // Output i / 4 from accumulator (i & 1) * 2 + (i & 2) * 2 + the output's column.
        const int output      = i >> 2;
        const int accumulator = ((i & 1) << 1) | ((i & 2) << 1) | (output & 1);
        const float value =
            __shfl_sync(0xffffffffu, sums[accumulator], source | ((2 * half + (output >> 1)) << 2));
        if ((row & 2) == ((i & 1) << 1) && (pair & 2) == (i & 2)) { out[output] = value; }
    }
    return make_float4(out[0], out[1], out[2], out[3]);
}

} // namespace ninfer::ops::detail::sm70
