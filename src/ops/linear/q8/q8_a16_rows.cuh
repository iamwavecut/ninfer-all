#pragma once

#include "core/device_launch.h"
#include "core/pdl_arch.cuh"
#include "ops/common/math.cuh"
#include "ops/common/math.h"
#include "ops/common/warp.cuh"
#include "ops/linear/common/epilogue.cuh"
#include "ops/linear/q8/q8_operands.h"

#include <cuda_fp16.h>

namespace ninfer::ops::detail {

// The narrow product over row-split Q8 storage without staging: a warp owns RowsPerWarp
// consecutive output rows and reads their codes straight into registers, sixteen a lane a phase of
// 512 inputs, one activation load for all its rows. A lane sums its sixteen products of a row
// unscaled (the codes are exact in FP32) and applies the group's scale once. A block of RowWarps
// warps streams RowWarps * RowsPerWarp rows, so the grid of a wide projection is a few hundred
// blocks, resident at once: every block has its first phase in flight before the wait
// (core/pdl_arch.cuh), and the kernel after it becomes resident beside it.
template <int RowWarps, int RowsPerWarp, int Ahead = 1, int MinBlocksPerSm = 1>
struct Q8A16RowsSchedule {
    static_assert(RowWarps > 0 && RowWarps <= 32 && RowsPerWarp > 0 && RowsPerWarp <= 8);
    static_assert(Ahead > 0 && Ahead <= 8 && MinBlocksPerSm > 0);
    static constexpr int kRowWarps       = RowWarps;
    static constexpr int kRowsPerWarp    = RowsPerWarp;
    static constexpr int kBlockRows      = RowWarps * RowsPerWarp;
    static constexpr int kThreads        = RowWarps * 32;
    static constexpr int kMinBlocksPerSm = MinBlocksPerSm;
    static constexpr int kLaneK          = 16;
    static constexpr int kPhaseK         = 32 * kLaneK;
    // Phases of a row's codes a thread keeps in flight: this many before the wait, and each one's
    // successor as it is consumed.
    static constexpr int kAhead = Ahead;
    // Columns one launch takes; a wider call runs as several. A lane takes them kColumnChunk at a
    // time against the codes it holds, so a launch reads the weights once whatever its width.
    static constexpr int kMaxTokens   = 8;
    static constexpr int kColumnChunk = 4;
};

// A row's two scale bytes (zero-extended), issued where the load is written, as
// pdl::arch_load_weights issues the codes'.
__device__ __forceinline__ unsigned q8_rows_load_scale(const void* pointer) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    unsigned v;
    asm volatile("ld.global.cg.u16 %0, [%1];" : "=r"(v) : "l"(pointer));
    return v;
#else
    return __ldg(static_cast<const unsigned short*>(pointer));
#endif
}

// The sixteen codes of a 16-byte vector as FP32, exact.
__device__ __forceinline__ void q8_rows_decode(const uint4& codes, float (&w)[16]) {
    const unsigned words[4] = {codes.x, codes.y, codes.z, codes.w};
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        w[i] = static_cast<float>(static_cast<std::int8_t>(words[i >> 2] >> ((i & 3) * 8)));
    }
}

// T columns from `token_begin` on, all of them live; k is a multiple of 32. FullRows: the rows
// fill every warp of the grid.
template <class Schedule, int T, bool FullRows, class Output, class Epilogue>
__global__ __launch_bounds__(Schedule::kThreads, Schedule::kMinBlocksPerSm) void q8_a16_rows_kernel(
    const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales, Output output, Epilogue epilogue, int rows, int k,
    int padded_k, int token_begin) {
    constexpr int R = Schedule::kRowsPerWarp;
    constexpr int L = Schedule::kLaneK;
    static_assert(T > 0 && T <= Schedule::kMaxTokens && L == 16);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int row0 = (static_cast<int>(blockIdx.x) * Schedule::kRowWarps + warp) * R;
    if constexpr (!FullRows) {
        if (row0 >= rows) return;
    }
    const int phases = (k + Schedule::kPhaseK - 1) / Schedule::kPhaseK;
    const int lane_k = lane * L;
    const std::uint8_t* code_row[R];
    const std::uint8_t* scale_row[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = FullRows ? row0 + r : min(row0 + r, rows - 1);
        code_row[r]   = codes + static_cast<std::int64_t>(row) * padded_k + lane_k;
        scale_row[r] =
            scales + (static_cast<std::int64_t>(row) * (padded_k / 32) + (lane_k >> 5)) * 2;
    }
    struct Phase {
        uint4 codes[R];
        unsigned scales[R];
    };
    const auto load = [&](int phase, Phase& p) {
        const int kk = phase * Schedule::kPhaseK;
        if (kk + lane_k < k) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                p.codes[r]  = pdl::arch_load_weights(code_row[r] + kk);
                p.scales[r] = q8_rows_load_scale(scale_row[r] + (kk >> 5) * 2);
            }
        }
    };
    constexpr int A = Schedule::kAhead;
    Phase flight[A];
#pragma unroll
    for (int i = 0; i < A; ++i) {
        flight[i] = Phase{};
        if (i < phases) { load(i, flight[i]); }
    }
    pdl::arch_wait_release();
    const __nv_bfloat16* const xs =
        pdl::arch_coherent(x) + static_cast<std::int64_t>(token_begin) * k + lane_k;
    float acc[R][T] = {};
#pragma unroll 1
    for (int base = 0; base < phases; base += A) {
#pragma unroll
        for (int i = 0; i < A; ++i) {
            const int phase = base + i;
            if (phase >= phases) { break; }
            const Phase now = flight[i];
            if (phase + A < phases) { load(phase + A, flight[i]); }
            const int kk = phase * Schedule::kPhaseK;
            if (kk + lane_k >= k) { continue; }
#pragma unroll
            for (int first = 0; first < T; first += Schedule::kColumnChunk) {
                constexpr int C = Schedule::kColumnChunk;
                float xv[C][L];
#pragma unroll
                for (int c = 0; c < C; ++c) {
                    if (first + c >= T) { break; }
                    const auto* p  = xs + static_cast<std::int64_t>(first + c) * k + kk;
                    const uint4 lo = load_vec<uint4>(p);
                    const uint4 hi = load_vec<uint4>(p + 8);
                    const unsigned words[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const float2 pair = bf16x2_bits_to_float2(words[e]);
                        xv[c][2 * e]      = pair.x;
                        xv[c][2 * e + 1]  = pair.y;
                    }
                }
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    float w[L];
                    q8_rows_decode(now.codes[r], w);
                    const float scale = __half2float(__ushort_as_half(
                        static_cast<unsigned short>(now.scales[r])));
#pragma unroll
                    for (int c = 0; c < C; ++c) {
                        if (first + c >= T) { break; }
                        float lo = 0.0f, hi = 0.0f;
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            lo = fmaf(w[e], xv[c][e], lo);
                            hi = fmaf(w[8 + e], xv[c][8 + e], hi);
                        }
                        acc[r][first + c] = fmaf(lo + hi, scale, acc[r][first + c]);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float sums[T];
#pragma unroll
        for (int t = 0; t < T; ++t) { sums[t] = warp_reduce_sum(acc[r][t]); }
        if (lane == 0 && (FullRows || row0 + r < rows)) {
            linear_finish_row(output, epilogue, row0 + r, token_begin, sums, T);
        }
    }
}

template <class Schedule, int T, class Output, class Epilogue>
void launch_q8_a16_rows_columns(const Q8LinearOperands& operands, Output output, Epilogue epilogue,
                                int token_begin, cudaStream_t stream) {
    const dim3 grid(div_up(operands.rows, Schedule::kBlockRows));
    const dim3 block(Schedule::kThreads);
    if (operands.rows % Schedule::kBlockRows == 0) {
        pdl::launch_arch(grid, block, 0, stream,
                         q8_a16_rows_kernel<Schedule, T, true, Output, Epilogue>, operands.x,
                         operands.codes, operands.scales, output, epilogue, operands.rows,
                         operands.k, operands.padded_k, token_begin);
    } else {
        pdl::launch_arch(grid, block, 0, stream,
                         q8_a16_rows_kernel<Schedule, T, false, Output, Epilogue>, operands.x,
                         operands.codes, operands.scales, output, epilogue, operands.rows,
                         operands.k, operands.padded_k, token_begin);
    }
    CUDA_CHECK(cudaGetLastError());
}

// Whether the rows kernel takes the operands: K in whole scale groups.
[[nodiscard]] inline bool q8_a16_rows_supported(const Q8LinearOperands& operands) {
    return operands.k % 32 == 0;
}

template <class Schedule, class Output, class Epilogue>
void launch_q8_a16_rows(const Q8LinearOperands& operands, Output output, Epilogue epilogue,
                        cudaStream_t stream) {
    validate_q8_operands(operands);
    for (int begin = 0; begin < operands.tokens; begin += Schedule::kMaxTokens) {
        switch (std::min(Schedule::kMaxTokens, operands.tokens - begin)) {
        case 1:
            launch_q8_a16_rows_columns<Schedule, 1>(operands, output, epilogue, begin, stream);
            break;
        case 2:
            launch_q8_a16_rows_columns<Schedule, 2>(operands, output, epilogue, begin, stream);
            break;
        case 3:
            launch_q8_a16_rows_columns<Schedule, 3>(operands, output, epilogue, begin, stream);
            break;
        case 4:
            launch_q8_a16_rows_columns<Schedule, 4>(operands, output, epilogue, begin, stream);
            break;
        case 5:
            launch_q8_a16_rows_columns<Schedule, 5>(operands, output, epilogue, begin, stream);
            break;
        case 6:
            launch_q8_a16_rows_columns<Schedule, 6>(operands, output, epilogue, begin, stream);
            break;
        case 7:
            launch_q8_a16_rows_columns<Schedule, 7>(operands, output, epilogue, begin, stream);
            break;
        default:
            launch_q8_a16_rows_columns<Schedule, 8>(operands, output, epilogue, begin, stream);
            break;
        }
    }
}

} // namespace ninfer::ops::detail
