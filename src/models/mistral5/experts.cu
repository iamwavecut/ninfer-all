// The routed MXFP4 experts of a prompt chunk, with the pairs grouped by expert.
//
// An expert's rows are 17-byte blocks of 32 columns: an E8M0 scale and 32 E2M1 codes, the low
// nibble of code byte j column j and its high nibble column j + 16. Every E2M1 value is exact in
// BF16, so a block enters BF16 m16n8k16 products as its codes. The products of one block start from
// zero, take the block's scale in FP32 and join the row's FP32 sum in column order: a sum depends
// only on its row and its pair, not on the pairs around it.
#include "models/mistral5/device_math.cuh"
#include "models/mistral5/activation.h"

#include "core/device_launch.h"
#include "ops/common/device_multiprocessors.h"
#include "ops/common/device_tier.h"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/linear/gguf/ggml_bridge.h"
#include "ops/linear/stq/stq_linear.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <cstdint>

namespace ninfer::models::mistral5::kernels {
namespace {

constexpr int kRows = 64, kPairs = 128, kCols = 32, kPitch = kCols + 8, kWarps = 8, kStages = 3;
constexpr int kBlock = 17;

__device__ __forceinline__ float block_scale(unsigned exponent) {
    return exponent ? __uint_as_float(exponent << 23) : 0x1p-127f;
}

// Four codes, one a byte of `codes` from bit `shift`, as BF16 pairs.
__device__ __forceinline__ void codes_bf16(unsigned codes, int shift, unsigned& a, unsigned& b) {
    codes >>= shift;
    unsigned pick = codes & 0x07070707u;
    pick          = __byte_perm(pick | (pick >> 4), 0, 0x4420) & 0x7777u;
    // The low and the high bytes of 0, .5, 1, 1.5, 2, 3, 4 and 6.
    const unsigned low  = __byte_perm(0xC0800000u, 0xC0804000u, pick);
    const unsigned high = __byte_perm(0x3F3F3F00u, 0x40404040u, pick) | (codes & 0x08080808u) << 4;
    a                   = __byte_perm(low, high, 0x5140);
    b                   = __byte_perm(low, high, 0x7362);
}

// A lane's part of a step of 32 columns of a column tile (kDownTile rows; QuantLayout::ColumnTiles)
// in the grouped kernels: lane 16 h + c of warp g takes columns 2 c and 2 c + 1 of the four rows
// from 8 g + 4 h, one nibble of a word a column. The first kDownTile threads take the rows' scales.
struct TileLane {
    int column = 0, shift = 0, row = 0;

    __device__ __forceinline__ TileLane(int warp, int lane)
        : column(2 * (lane & 15)), shift(4 * (lane >> 4)), row(8 * warp + 4 * (lane >> 4)) {}

    __device__ __forceinline__ void fetch(const unsigned char* block, int tid, unsigned& low,
                                          unsigned& high, unsigned& scale) const {
        const auto* codes = block + kDownTile + column * (kDownTile / 2) + (row & ~7) / 2;
        low               = *reinterpret_cast<const unsigned*>(codes);
        high              = *reinterpret_cast<const unsigned*>(codes + kDownTile / 2);
        if (tid < kDownTile) { scale = block[tid]; }
    }

    // The two columns' values, 16 bits each, rows two to a word: `a` the first column's, `b` the
    // second's.
    template <class T, int Rows, int Pitch>
    __device__ __forceinline__ void put(T (&rows)[Rows][Pitch], uint2 a, uint2 b) const {
        static_assert(sizeof(T) == 2);
        const auto two = [&](int i, unsigned pair) {
            *reinterpret_cast<unsigned*>(&rows[row + i][column]) = pair;
        };
        two(0, __byte_perm(a.x, b.x, 0x5410));
        two(1, __byte_perm(a.x, b.x, 0x7632));
        two(2, __byte_perm(a.y, b.y, 0x5410));
        two(3, __byte_perm(a.y, b.y, 0x7632));
    }
};

// Block (row tile, active slot): Rows rows of one expert against its pairs, 128 at a time for 64
// rows and 64 at a time for 128. Thread (row, quarter) unpacks eight codes of its row a step, and
// of the row 64 below in a tile of 128, from two aligned words loaded two steps ahead. Staged, it
// also stores a quarter step of the inputs of a pair, or of two, loaded with them; otherwise the
// inputs arrive in three cp.async stages. Tiled, the rows are a column tile (TileLane).
template <int K, int N, bool Up, int Rows, bool Staged, bool Tiled = false>
__global__ void __launch_bounds__(kWarps * 32, 2)
    grouped_kernel(Weight base, const void* const* table, int count, const int* __restrict__ bounds,
                   const int* __restrict__ sorted, const int* __restrict__ active,
                   const int* __restrict__ active_count, const B* __restrict__ x,
                   B* __restrict__ y, int routes) {
#if !defined(NINFER_PRE_SM80_DEVICE)
    // A tile's pairs, and the sets of 64 rows and of 64 pairs a thread loads.
    constexpr int kTile = kRows * kPairs / Rows, kRowSets = Rows / 64, kPairSets = kTile / 64;
    constexpr int kRowWarps = Rows / 32;
    static_assert(N % Rows == 0 && K % kCols == 0 && K / kCols % 2 == 0 &&
                  kRowWarps * kTile / 32 == kWarps);
    static_assert(!Tiled || (!Up && Rows == kDownTile));
    if (int(blockIdx.y) >= *active_count) { return; }
    constexpr int kSteps = K / kCols, kStride = kSteps * kBlock;
    __shared__ __align__(16) B ws[2][Rows][kPitch];
    __shared__ float scales[2][Rows];
    __shared__ __align__(16) B xs[Staged ? 2 : kStages][kTile][kPitch];
    const int e = active[blockIdx.y], begin = bounds[e], end = bounds[e + 1];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const int wm = warp % kRowWarps, wn = warp / kRowWarps, row0 = blockIdx.x * Rows;
    const int own = tid >> 2, quarter = tid & 3;
    const TileLane part_of(warp, lane); // Tiled
    const auto* w = table ? static_cast<const unsigned char*>(table[(Up ? 0 : 3) * count + e])
                          : static_cast<const unsigned char*>(base) + std::int64_t(e) * N * kStride;
    w += Tiled ? row0 * kStride : (row0 + own) * kStride + 1 + 4 * quarter;

    struct Codes {
        unsigned low[kRowSets], high[kRowSets], scale[kRowSets];
        uint4 in[kPairSets];
    };

    const B* from[kPairSets];
    const auto fetch = [&](Codes& c, int step) {
        if (step >= kSteps) { return; }
        if constexpr (Tiled) {
            part_of.fetch(w + step * (kDownTile * kBlock), tid, c.low[0], c.high[0], c.scale[0]);
        } else {
#    pragma unroll
            for (int r = 0; r < kRowSets; ++r) {
                const auto* row = w + 64 * r * kStride + step * kBlock;
                const auto at   = reinterpret_cast<std::uintptr_t>(row);
                c.low[r]        = *reinterpret_cast<const unsigned*>(at & ~std::uintptr_t(3));
                c.high[r]       = *reinterpret_cast<const unsigned*>((at + 3) & ~std::uintptr_t(3));
                if (quarter == 0) { c.scale[r] = row[-1]; }
            }
        }
#    pragma unroll
        for (int i = 0; i < kPairSets; ++i) {
            if (Staged && from[i]) {
                c.in[i] = *reinterpret_cast<const uint4*>(from[i] + step * kCols);
            }
        }
    };
    const auto unpack = [&](const Codes& c, int step) {
        if (step >= kSteps) { return; }
        if constexpr (Tiled) {
            uint2 a, b;
            codes_bf16(c.low[0], part_of.shift, a.x, a.y);
            codes_bf16(c.high[0], part_of.shift, b.x, b.y);
            part_of.put(ws[step & 1], a, b);
            if (tid < kDownTile) { scales[step & 1][tid] = block_scale(c.scale[0]); }
        } else {
#    pragma unroll
            for (int r = 0; r < kRowSets; ++r) {
                const auto* at = w + 64 * r * kStride + step * kBlock;
                const unsigned shift = 8 * (unsigned(reinterpret_cast<std::uintptr_t>(at)) & 3);
                const unsigned codes = __funnelshift_rc(c.low[r], c.high[r], shift);
                uint2 a, b;
                codes_bf16(codes, 0, a.x, a.y);
                codes_bf16(codes, 4, b.x, b.y);
                B* row                                            = ws[step & 1][64 * r + own];
                *reinterpret_cast<uint2*>(row + 4 * quarter)      = a;
                *reinterpret_cast<uint2*>(row + 16 + 4 * quarter) = b;
                if (quarter == 0) { scales[step & 1][64 * r + own] = block_scale(c.scale[r]); }
            }
        }
#    pragma unroll
        for (int i = 0; i < kPairSets; ++i) {
            if (Staged && from[i]) {
                *reinterpret_cast<uint4*>(&xs[step & 1][64 * i + own][8 * quarter]) = c.in[i];
            }
        }
    };
    for (int g = begin; g < end; g += kTile) {
        const int n = min(kTile, end - g);
#    pragma unroll
        for (int i = 0; i < kPairSets; ++i) {
            const int p = 64 * i + own;
            from[i] = p < n ? x + std::int64_t(Up ? sorted[g + p] / routes : sorted[g + p]) * K +
                                  8 * quarter
                            : nullptr;
        }
        const auto load = [&](int step) {
            if constexpr (!Staged) {
                if (step < kSteps) {
#    pragma unroll
                    for (int i = 0; i < kPairSets; ++i) {
                        if (from[i]) {
                            ops::cp_async<16, ops::Cache::cg>(
                                &xs[step % kStages][64 * i + own][8 * quarter],
                                from[i] + step * kCols);
                        }
                    }
                }
                ops::cp_commit();
            }
        };
        const bool computes = 32 * wn < n;
        float acc[2][4][4];
#    pragma unroll
        for (int i = 0; i < 32; ++i) { acc[i / 16][i / 4 % 4][i % 4] = 0.f; }
        const auto run = [&](int step) {
            if (!computes) { return; }
            const auto& a_rows = ws[step & 1];
            const auto& b_rows = xs[Staged ? step & 1 : step % kStages];
            float part[2][4][4];
#    pragma unroll
            for (int i = 0; i < 32; ++i) { part[i / 16][i / 4 % 4][i % 4] = 0.f; }
#    pragma unroll
            for (int k = 0; k < kCols; k += 16) {
                unsigned a[2][4], b[4][2];
#    pragma unroll
                for (int m = 0; m < 2; ++m) {
                    ops::ldmatrix_x4(
                        a[m][0], a[m][1], a[m][2], a[m][3],
                        ops::smem_addr(
                            &a_rows[32 * wm + 16 * m + (lane & 15)][k + 8 * (lane >> 4)]));
                    ops::ldmatrix_x4(
                        b[2 * m][0], b[2 * m][1], b[2 * m + 1][0], b[2 * m + 1][1],
                        ops::smem_addr(&b_rows[32 * wn + 16 * m + (lane & 7) + 8 * (lane >> 4)]
                                              [k + 8 * ((lane >> 3) & 1)]));
                }
#    pragma unroll
                for (int i = 0; i < 8; ++i) {
                    auto& c       = part[i / 4][i % 4];
                    const auto& u = a[i / 4];
                    ops::mma_bf16(c[0], c[1], c[2], c[3], u[0], u[1], u[2], u[3], b[i % 4][0],
                                  b[i % 4][1]);
                }
            }
#    pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float scale = scales[step & 1][32 * wm + 16 * (i / 2) + 8 * (i % 2) + gid];
#    pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float& sum = acc[i / 2][j / 2][2 * (i % 2) + j % 2];
                    sum        = fmaf(part[i / 2][j / 2][2 * (i % 2) + j % 2], scale, sum);
                }
            }
        };
        Codes even{}, odd{};
        __syncthreads(); // the previous pairs' last reads are done
        fetch(even, 0);
        fetch(odd, 1);
        load(0);
        load(1);
        unpack(even, 0);
        fetch(even, 2);
        const auto advance = [&](Codes& next, int step) {
            if constexpr (!Staged) { ops::cp_wait<kStages - 2>(); }
            __syncthreads(); // this step's rows and pairs are in place, the last step's read
            unpack(next, step + 1);
            fetch(next, step + 3);
            load(step + 2);
            run(step);
        };
        for (int step = 0; step < kSteps; step += 2) {
            advance(odd, step);
            advance(even, step + 1);
        }
        if (!computes) { continue; }
#    pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int p = 32 * wn + 8 * (j / 2) + 2 * tig + j % 2;
            if (p >= n) { continue; }
            B* out = y + std::int64_t(sorted[g + p]) * N + row0 + 32 * wm + gid;
#    pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float sum                 = acc[i / 2][j / 2][2 * (i % 2) + j % 2];
                out[16 * (i / 2) + 8 * (i % 2)] =
                    __float2bfloat16_rn(Up ? expert_relu2(sum) : sum);
            }
        }
    }
#endif
}

// Four codes, one a byte of `codes` from bit `shift`, as FP16 pairs: every E2M1 value is exact in
// FP16 with a zero low byte.
__device__ __forceinline__ void codes_f16(unsigned codes, int shift, unsigned& a, unsigned& b) {
    codes >>= shift;
    unsigned pick = codes & 0x07070707u;
    pick          = __byte_perm(pick | (pick >> 4), 0, 0x4420) & 0x7777u;
    // The high bytes of 0, .5, 1, 1.5, 2, 3, 4 and 6.
    const unsigned high =
        __byte_perm(0x3E3C3800u, 0x46444240u, pick) | (codes & 0x08080808u) << 4;
    a = __byte_perm(high, 0, 0x1404);
    b = __byte_perm(high, 0, 0x3424);
}

// factors[r] for row r of `x` (K BF16 values): the exponent of the power of two that brings the
// row's largest magnitude into [2^14, 2^15), at most 127; 0 for a row of zeros. Times it, every
// value of the row above 2^-31 of the largest is exactly an FP16 value.
template <int K>
__global__ void __launch_bounds__(256) factor_rows_kernel(const B* x, int* factors) {
    static_assert(K % 256 == 0);
    __shared__ unsigned most[8];
    const int t     = threadIdx.x;
    const auto* row = reinterpret_cast<const unsigned short*>(x) + std::int64_t(blockIdx.x) * K;
    unsigned high   = 0;
#pragma unroll
    for (int i = 0; i < K / 256; ++i) { high = max(high, unsigned(row[t + 256 * i]) & 0x7fffu); }
#pragma unroll
    for (int o = 16; o; o >>= 1) { high = max(high, __shfl_xor_sync(0xffffffffu, high, o)); }
    if ((t & 31) == 0) { most[t >> 5] = high; }
    __syncthreads();
    if (t == 0) {
#pragma unroll
        for (int i = 1; i < 8; ++i) { high = max(high, most[i]); }
        factors[blockIdx.x] = high ? min(141 - int(high >> 7), 127) : 0;
    }
}

// Turing's tensor cores multiply FP16 operands only (sm75_mma.cuh), so there a prompt's routed
// experts run as grouped_kernel's blocks do on FP16 ones: the codes as FP16 values, and each input
// row (a token's for the up products, a pair's for the down ones) times the power of two of its
// factor_rows_kernel exponent, which the sums give back before the squared ReLU and the BF16
// rounding. Turing has no cp.async: a step's inputs pass through registers two steps ahead, as its
// codes do, into two stages. Tiled as grouped_kernel's.
template <int K, int N, bool Up, bool Tiled = false>
__global__ void __launch_bounds__(kWarps * 32, 2)
    turing_grouped_kernel(Weight base, const void* const* table, int count,
                          const int* __restrict__ bounds, const int* __restrict__ sorted,
                          const int* __restrict__ active, const int* __restrict__ active_count,
                          const B* __restrict__ x, const int* __restrict__ factors,
                          B* __restrict__ y, int routes) {
#if defined(NINFER_SM75_DEVICE)
    static_assert(N % kRows == 0 && K % kCols == 0 && K / kCols % 2 == 0);
    static_assert(!Tiled || (!Up && kRows == kDownTile));
    if (int(blockIdx.y) >= *active_count) { return; }
    constexpr int kSteps = K / kCols, kStride = kSteps * kBlock;
    __shared__ __align__(16) __half ws[2][kRows][kPitch];
    __shared__ float scales[2][kRows];
    __shared__ __align__(16) __half xs[2][kPairs][kPitch];
    const int e = active[blockIdx.y], begin = bounds[e], end = bounds[e + 1];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const int wm = warp & 1, wn = warp >> 1, row0 = blockIdx.x * kRows;
    const int own = tid >> 2, quarter = tid & 3;
    const auto* w = table ? static_cast<const unsigned char*>(table[(Up ? 0 : 3) * count + e])
                          : static_cast<const unsigned char*>(base) + std::int64_t(e) * N * kStride;
    w += Tiled ? row0 * kStride : (row0 + own) * kStride + 1 + 4 * quarter;
    const TileLane part_of(warp, lane); // Tiled

    struct Step {
        unsigned low, high, scale;
        uint4 in[2];
    };

    const B* from[2];
    float factor[2]; // 2^f of the rows from[] reads
    const auto fetch = [&](Step& c, int step) {
        if (step >= kSteps) { return; }
        if constexpr (Tiled) {
            part_of.fetch(w + step * (kDownTile * kBlock), tid, c.low, c.high, c.scale);
        } else {
            const auto at = reinterpret_cast<std::uintptr_t>(w + step * kBlock);
            c.low         = *reinterpret_cast<const unsigned*>(at & ~std::uintptr_t(3));
            c.high        = *reinterpret_cast<const unsigned*>((at + 3) & ~std::uintptr_t(3));
            if (quarter == 0) { c.scale = w[step * kBlock - 1]; }
        }
#    pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (from[i]) { c.in[i] = *reinterpret_cast<const uint4*>(from[i] + step * kCols); }
        }
    };
    const auto stash = [&](const Step& c, int step) {
        if (step >= kSteps) { return; }
        uint2 a, b;
        if constexpr (Tiled) {
            codes_f16(c.low, part_of.shift, a.x, a.y);
            codes_f16(c.high, part_of.shift, b.x, b.y);
            part_of.put(ws[step & 1], a, b);
            if (tid < kDownTile) { scales[step & 1][tid] = block_scale(c.scale); }
        } else {
            const unsigned shift =
                8 * (unsigned(reinterpret_cast<std::uintptr_t>(w + step * kBlock)) & 3);
            const unsigned codes = __funnelshift_rc(c.low, c.high, shift);
            codes_f16(codes, 0, a.x, a.y);
            codes_f16(codes, 4, b.x, b.y);
            __half* row                                       = ws[step & 1][own];
            *reinterpret_cast<uint2*>(row + 4 * quarter)      = a;
            *reinterpret_cast<uint2*>(row + 16 + 4 * quarter) = b;
            if (quarter == 0) { scales[step & 1][own] = block_scale(c.scale); }
        }
#    pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (from[i]) {
                uint4 v      = c.in[i];
                unsigned* h  = &v.x;
#    pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const __half2 pair = __floats2half2_rn(__uint_as_float(h[j] << 16) * factor[i],
                                                           __uint_as_float(h[j] & 0xffff0000u) *
                                                               factor[i]);
                    h[j] = *reinterpret_cast<const unsigned*>(&pair);
                }
                *reinterpret_cast<uint4*>(&xs[step & 1][64 * i + own][8 * quarter]) = v;
            }
        }
    };
    for (int g = begin; g < end; g += kPairs) {
        const int n = min(kPairs, end - g);
#    pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int p = 64 * i + own, r = p < n ? sorted[g + p] / (Up ? routes : 1) : 0;
            from[i]     = p < n ? x + std::int64_t(r) * K + 8 * quarter : nullptr;
            factor[i]   = __uint_as_float(unsigned(factors[r] + 127) << 23);
        }
        const bool computes = 32 * wn < n;
        float acc[2][4][4];
#    pragma unroll
        for (int i = 0; i < 32; ++i) { acc[i / 16][i / 4 % 4][i % 4] = 0.f; }
        const auto run = [&](int step) {
            if (!computes) { return; }
            const auto& a_rows = ws[step & 1];
            const auto& b_rows = xs[step & 1];
            float part[2][4][4];
#    pragma unroll
            for (int i = 0; i < 32; ++i) { part[i / 16][i / 4 % 4][i % 4] = 0.f; }
#    pragma unroll
            for (int k = 0; k < kCols; k += 16) {
                unsigned a[2][4], b[4][2];
#    pragma unroll
                for (int m = 0; m < 2; ++m) {
                    ops::ldmatrix_x4(
                        a[m][0], a[m][1], a[m][2], a[m][3],
                        ops::smem_addr(
                            &a_rows[32 * wm + 16 * m + (lane & 15)][k + 8 * (lane >> 4)]));
                    ops::ldmatrix_x4(
                        b[2 * m][0], b[2 * m][1], b[2 * m + 1][0], b[2 * m + 1][1],
                        ops::smem_addr(&b_rows[32 * wn + 16 * m + (lane & 7) + 8 * (lane >> 4)]
                                              [k + 8 * ((lane >> 3) & 1)]));
                }
#    pragma unroll
                for (int i = 0; i < 8; ++i) {
                    auto& c       = part[i / 4][i % 4];
                    const auto& u = a[i / 4];
                    ops::mma_f16(c[0], c[1], c[2], c[3], u[0], u[1], u[2], u[3], b[i % 4][0],
                                 b[i % 4][1]);
                }
            }
#    pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float scale = scales[step & 1][32 * wm + 16 * (i / 2) + 8 * (i % 2) + gid];
#    pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float& sum = acc[i / 2][j / 2][2 * (i % 2) + j % 2];
                    sum        = fmaf(part[i / 2][j / 2][2 * (i % 2) + j % 2], scale, sum);
                }
            }
        };
        const auto advance = [&](Step& next, int step) {
            __syncthreads(); // this step's rows and pairs are in place, the last step's read
            stash(next, step + 1);
            fetch(next, step + 3);
            run(step);
        };
        Step even{}, odd{};
        __syncthreads(); // the previous pairs' last reads are done
        fetch(even, 0);
        fetch(odd, 1);
        stash(even, 0);
        fetch(even, 2);
        for (int step = 0; step < kSteps; step += 2) {
            advance(odd, step);
            advance(even, step + 1);
        }
        if (!computes) { continue; }
#    pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int p = 32 * wn + 8 * (j / 2) + 2 * tig + j % 2;
            if (p >= n) { continue; }
            const int r = sorted[g + p], f = factors[Up ? r / routes : r];
            B* out      = y + std::int64_t(r) * N + row0 + 32 * wm + gid;
#    pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float sum = ldexpf(acc[i / 2][j / 2][2 * (i % 2) + j % 2], -f);
                out[16 * (i / 2) + 8 * (i % 2)] =
                    __float2bfloat16_rn(Up ? expert_relu2(sum) : sum);
            }
        }
    }
#endif
}

// The same grouping without tensor cores, in FP32. Groups of kSimtPairs pairs of one expert, in
// expert order: (expert, first pair), from one block of 1024 threads.
constexpr int kSimtPairs = 32, kSimtRows = 256, kSimtHalf = 16, kSimtPitch = kSimtPairs + 4;

__global__ void __launch_bounds__(1024)
    simt_groups_kernel(const int* __restrict__ bounds, int count, int2* __restrict__ groups,
                       int* __restrict__ group_count) {
    __shared__ int scan[1024];
    const int t = threadIdx.x, per = (count + 1023) / 1024, first = t * per, last = min(count, first + per);
    int c = 0;
    for (int e = first; e < last; ++e) { c += (bounds[e + 1] - bounds[e] + kSimtPairs - 1) / kSimtPairs; }
    scan[t] = c;
    __syncthreads();
    for (int o = 1; o < 1024; o <<= 1) {
        const int v = t >= o ? scan[t - o] : 0;
        __syncthreads();
        scan[t] += v;
        __syncthreads();
    }
    int at = scan[t] - c;
    for (int e = first; e < last; ++e) {
        for (int g = bounds[e]; g < bounds[e + 1]; g += kSimtPairs) { groups[at++] = make_int2(e, g); }
    }
    if (t == 1023) { *group_count = scan[t]; }
}

// Block (256-row tile, group): 256 rows of one expert against up to 32 of its pairs. A half step of 16
// columns: thread t unpacks the low or the high nibbles of rows 2 t and 2 t + 1's block into shared
// FP32 weights (every E2M1 value times its scale is exact), and widens four inputs of one pair; lane l
// of warp w then sums rows 4 l ... 4 l + 3 and 128 + 4 l ... 128 + 4 l + 3 against pairs 8 w ... 8 w + 7,
// one FMA a column, in column order. The next half step's codes and inputs are in registers while a
// half step multiplies. A sum depends only on its row and its pair. Tiled, warp g unpacks column
// tile g of the 256 rows, lane 8 c + r of it columns c, c + 4, c + 8 and c + 12 of the half step's
// 16 for rows 8 r ... 8 r + 7.
template <int K, int N, bool Up, bool Tiled = false>
__global__ void __launch_bounds__(128)
    grouped_simt_kernel(Weight base, const void* const* table, int count, const int* __restrict__ bounds,
                        const int* __restrict__ sorted, const int2* __restrict__ groups,
                        const int* __restrict__ group_count, const B* __restrict__ x,
                        B* __restrict__ y, int routes) {
    if (int(blockIdx.y) >= *group_count) { return; }
    constexpr int kSteps = K / kCols, kStride = kSteps * kBlock;
    // Five words hold a block from any of its four alignments; the last block of a row ends its
    // fifth word, so no row is read past its end.
    static_assert(N % kSimtRows == 0 && K % kCols == 0 && kStride % 4 == 0 && kSteps % 4 == 0);
    static_assert(!Tiled || (!Up && kSimtRows == 4 * kDownTile));
    __shared__ __align__(16) float ws[kSimtHalf][kSimtRows];
    __shared__ __align__(16) float xs[kSimtHalf][kSimtPitch];
    const int2 group = groups[blockIdx.y];
    const int e = group.x, g = group.y, n = min(kSimtPairs, bounds[e + 1] - g);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, row0 = blockIdx.x * kSimtRows;
    const auto* expert = table ? static_cast<const unsigned char*>(table[(Up ? 0 : 3) * count + e])
                               : static_cast<const unsigned char*>(base) + std::int64_t(e) * N * kStride;
    const auto* w = reinterpret_cast<const unsigned*>(expert + std::int64_t(row0 + 2 * tid) * kStride);
    const int own = tid % kSimtPairs, quad = tid / kSimtPairs;
    const uint2* from = nullptr;
    if (own < n) {
        const int at = sorted[g + own];
        from = reinterpret_cast<const uint2*>(x + std::int64_t(Up ? at / routes : at) * K) + quad;
    }
    // Tiled: the lane's eight rows and the first of its columns of a half step, every fourth one,
    // so that a warp loads 128 bytes in a row.
    const auto* tile = expert + std::int64_t(row0 + kDownTile * warp) * kStride;
    const int octet = lane & 7, column = lane >> 3;
    uint2 exponents;
    unsigned codes[2][4];
    unsigned words[2][5];
    const auto load = [&](int s) {
        if constexpr (Tiled) {
            const auto* block = tile + s * (kDownTile * kBlock);
            exponents         = __ldg(reinterpret_cast<const uint2*>(block) + octet);
            const auto* first = block + kDownTile + column * (kDownTile / 2) + 4 * octet;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                codes[i / 4][i % 4] = __ldg(reinterpret_cast<const unsigned*>(
                    first + (16 * (i / 4) + 4 * (i % 4)) * (kDownTile / 2)));
            }
            return;
        }
        const int first = kBlock * s / 4;
#pragma unroll
        for (int r = 0; r < 2; ++r) {
#pragma unroll
            for (int i = 0; i < 5; ++i) { words[r][i] = __ldg(w + r * (kStride / 4) + first + i); }
        }
    };
    load(0);
    uint2 input = from ? __ldg(from) : make_uint2(0, 0);
    float acc[8][8] = {};
    const bool busy = 8 * warp < n;
    for (int s = 0; s < kSteps; ++s) {
        const int skip    = kBlock * s % 4;
        const unsigned sh = 8 * (skip + 1);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            __syncthreads();
            if constexpr (Tiled) {
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    // Lanes of odd columns take their last four rows first: every bank of shared
                    // memory then gets the same share of a store.
                    const int n      = i ^ (column & 1);
                    const unsigned e = n ? exponents.y : exponents.x;
                    const float s0 = block_scale(e & 0xffu), s1 = block_scale(e >> 8 & 0xffu),
                                s2 = block_scale(e >> 16 & 0xffu), s3 = block_scale(e >> 24);
#pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        unsigned a, b;
                        codes_bf16(codes[h][m], 4 * n, a, b);
                        const float2 p = pair_of(a), q = pair_of(b);
                        *reinterpret_cast<float4*>(
                            &ws[column + 4 * m][kDownTile * warp + 8 * octet + 4 * n]) =
                            make_float4(p.x * s0, p.y * s1, q.x * s2, q.y * s3);
                    }
                }
            }
#pragma unroll
            for (int m = 0; m < 4 && !Tiled; ++m) {
                float2 v[2][2];
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const float scale = block_scale((words[r][0] >> 8 * skip) & 0xffu);
                    unsigned a, b;
                    codes_bf16(__funnelshift_rc(words[r][m], words[r][m + 1], sh), 4 * h, a, b);
                    const float2 p = pair_of(a), q = pair_of(b);
                    v[r][0] = make_float2(p.x * scale, p.y * scale);
                    v[r][1] = make_float2(q.x * scale, q.y * scale);
                }
                *reinterpret_cast<float2*>(&ws[4 * m][2 * tid])     = make_float2(v[0][0].x, v[1][0].x);
                *reinterpret_cast<float2*>(&ws[4 * m + 1][2 * tid]) = make_float2(v[0][0].y, v[1][0].y);
                *reinterpret_cast<float2*>(&ws[4 * m + 2][2 * tid]) = make_float2(v[0][1].x, v[1][1].x);
                *reinterpret_cast<float2*>(&ws[4 * m + 3][2 * tid]) = make_float2(v[0][1].y, v[1][1].y);
            }
            {
                const float2 p = pair_of(input.x), q = pair_of(input.y);
                xs[4 * quad][own] = p.x, xs[4 * quad + 1][own] = p.y;
                xs[4 * quad + 2][own] = q.x, xs[4 * quad + 3][own] = q.y;
            }
            __syncthreads();
            if (const int next = 2 * s + h + 1; next < 2 * kSteps && from) {
                input = __ldg(from + (next >> 1) * (kCols / 4) + (next & 1) * (kSimtHalf / 4));
            }
            if (h == 1 && s + 1 < kSteps) { load(s + 1); }
            if (busy) {
#pragma unroll 4
                for (int k = 0; k < kSimtHalf; ++k) {
                    const float4 w0 = *reinterpret_cast<const float4*>(&ws[k][4 * lane]);
                    const float4 w1 = *reinterpret_cast<const float4*>(&ws[k][128 + 4 * lane]);
                    const float4 a  = *reinterpret_cast<const float4*>(&xs[k][8 * warp]);
                    const float4 b  = *reinterpret_cast<const float4*>(&xs[k][8 * warp + 4]);
                    const float wr[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
                    const float xr[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
#pragma unroll
                        for (int r = 0; r < 8; ++r) { acc[i][r] = fmaf(wr[r], xr[i], acc[i][r]); }
                    }
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (8 * warp + i >= n) { break; }
        float z[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) { z[r] = Up ? expert_relu2(acc[i][r]) : acc[i][r]; }
        B* out = y + std::int64_t(sorted[g + 8 * warp + i]) * N + row0;
        *reinterpret_cast<uint2*>(out + 4 * lane)       = make_uint2(pack(z[0], z[1]), pack(z[2], z[3]));
        *reinterpret_cast<uint2*>(out + 128 + 4 * lane) = make_uint2(pack(z[4], z[5]), pack(z[6], z[7]));
    }
}

// A few pairs, those with an expert (an ID of -1: another stage's pair): block (row tile, pair), 32
// rows of one expert. Only the block of an expert's first pair in the call computes, for that pair
// and every later one routed to the same expert, two at a time: a tile of the expert's weights then
// leaves memory once a call rather than once a pair (the tokens of a verification route to many of
// the same experts). Thread (row, quarter) holds eight of the row's 32 columns modulo 32 as FP32
// sums of their own for each pair, which end in one fixed tree. A warp's eight rows arrive kAhead
// blocks at a time as consecutive eight-byte words in shared memory of its own, the next blocks
// already on their way: a load then spans two or three cache lines instead of eight rows' lines.
// 256 greedy tokens with two drafts and host experts spent 270 instead of 315 ms here on an RTX
// 3090 and 599 instead of 795 ms on a Quadro RTX 6000, the same answers; an up product's whole row
// and 16 blocks of a down product's at a time took 283 ms on the 3090. The CPU's rows (cpu_rows.h)
// are these bit for bit: every weight is exact, and each sum one fused operation a column.
template <int K, int N, bool Up>
__global__ void __launch_bounds__(128)
    narrow_kernel(Weight base, const void* const* table, int count, const int* __restrict__ ids,
                  const B* __restrict__ x, B* __restrict__ y, int routes) {
    constexpr int kSteps = K / kCols, kStride = kSteps * kBlock, kAhead = 8, kTile = 32, kTogether = 2;
    // A row's kAhead blocks: kWords eight-byte words, at kRowPitch bytes a row in shared memory (36
    // words: the eight rows' four quarters read 32 different banks).
    constexpr int kWords = kAhead * kBlock / 8, kRowPitch = 144, kLoads = (8 * kWords + 31) / 32;
    static_assert(kSteps % kAhead == 0 && N % kTile == 0 && kAhead * kBlock % 8 == 0 &&
                  kStride % 8 == 0 && kWords * 8 <= kRowPitch);
    __shared__ __align__(16) B xs[kTogether][K];
    __shared__ __align__(16) unsigned char staged[4][8 * kRowPitch];
    __shared__ int list[grouped_pairs], members;
    const int tid = threadIdx.x, pair = blockIdx.y, pairs = int(gridDim.y), e = ids[pair];
    if (e < 0) { return; }
    bool seen = false;
    for (int q = tid; q < pair; q += 128) { seen |= ids[q] == e; }
    if (__syncthreads_or(seen)) { return; } // an earlier pair's block computes this one
    if (tid < 32) {
        int c = 0;
        for (int first = pair; first < pairs; first += 32) {
            const int q          = first + tid;
            const bool same      = q < pairs && ids[q] == e;
            const unsigned found = __ballot_sync(0xffffffffU, same);
            if (same) { list[c + __popc(found & ((1U << tid) - 1))] = q; }
            c += __popc(found);
        }
        if (!tid) { members = c; }
    }
    __syncthreads();
    const int warp = tid >> 5, lane = tid & 31, own = (tid >> 2) & 7;
    const int row = blockIdx.x * kTile + (tid >> 2), quarter = tid & 3;
    const auto* w = table ? static_cast<const unsigned char*>(table[(Up ? 0 : 3) * count + e])
                          : static_cast<const unsigned char*>(base) + std::int64_t(e) * N * kStride;
    w += std::int64_t(row - own) * kStride; // the warp's first row
    // A lane's words of the warp's kAhead blocks: word t = 32 j + lane of the rows' 8 kWords.
    int source[kLoads], target[kLoads];
#pragma unroll
    for (int j = 0; j < kLoads; ++j) {
        const int t = 32 * j + lane, r = t / kWords, word = t % kWords;
        source[j]   = t < 8 * kWords ? r * kStride + 8 * word : -1;
        target[j]   = r * kRowPitch + 8 * word;
    }
    unsigned char* tile = staged[warp];
    uint2 next[kLoads];
    const auto fetch = [&](int first) {
#pragma unroll
        for (int j = 0; j < kLoads; ++j) {
            if (source[j] >= 0) {
                next[j] = *reinterpret_cast<const uint2*>(w + source[j] + first * kBlock);
            }
        }
    };
    const auto stash = [&] {
#pragma unroll
        for (int j = 0; j < kLoads; ++j) {
            if (source[j] >= 0) { *reinterpret_cast<uint2*>(tile + target[j]) = next[j]; }
        }
    };
    fetch(0);
    for (int done = 0; done < members; done += kTogether) {
        const int now = min(kTogether, members - done);
        for (int g = 0; g < now; ++g) {
            const int p      = list[done + g];
            const auto* from = reinterpret_cast<const uint4*>(x + std::int64_t(Up ? p / routes : p) * K);
            for (int i = tid; i < K / 8; i += 128) { reinterpret_cast<uint4*>(xs[g])[i] = from[i]; }
        }
        __syncthreads();
        float acc[kTogether][2][4] = {};
        for (int first = 0; first < kSteps; first += kAhead) {
            stash();
            __syncwarp();
            // The next blocks: this pass's, else the next pairs' first ones.
            if (first + kAhead < kSteps) {
                fetch(first + kAhead);
            } else if (done + kTogether < members) {
                fetch(0);
            }
            const unsigned char* mine = tile + own * kRowPitch;
#pragma unroll
            for (int i = 0; i < kAhead; ++i) {
                const int at         = i * kBlock + 1 + 4 * quarter;
                const unsigned low   = *reinterpret_cast<const unsigned*>(mine + (at & ~3));
                const unsigned high  = *reinterpret_cast<const unsigned*>(mine + ((at + 3) & ~3));
                const unsigned codes = __funnelshift_rc(low, high, 8 * unsigned(at & 3));
                const float s        = block_scale(mine[i * kBlock]);
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    unsigned a, b;
                    codes_bf16(codes, 4 * half, a, b);
                    const float2 p = pair_of(a), q = pair_of(b);
                    const float v0 = __fmul_rn(p.x, s), v1 = __fmul_rn(p.y, s),
                                v2 = __fmul_rn(q.x, s), v3 = __fmul_rn(q.y, s);
#pragma unroll
                    for (int g = 0; g < kTogether; ++g) {
                        if (g < now) {
                            const uint2 in = *reinterpret_cast<const uint2*>(
                                &xs[g][(first + i) * kCols + 16 * half + 4 * quarter]);
                            const float2 c = pair_of(in.x), d = pair_of(in.y);
                            acc[g][half][0] = __fmaf_rn(v0, c.x, acc[g][half][0]);
                            acc[g][half][1] = __fmaf_rn(v1, c.y, acc[g][half][1]);
                            acc[g][half][2] = __fmaf_rn(v2, d.x, acc[g][half][2]);
                            acc[g][half][3] = __fmaf_rn(v3, d.y, acc[g][half][3]);
                        }
                    }
                }
            }
            __syncwarp(); // the next blocks replace these
        }
#pragma unroll
        for (int g = 0; g < kTogether; ++g) {
            float sum = ((acc[g][0][0] + acc[g][1][0]) + (acc[g][0][1] + acc[g][1][1])) +
                        ((acc[g][0][2] + acc[g][1][2]) + (acc[g][0][3] + acc[g][1][3]));
            sum += __shfl_xor_sync(0xffffffffU, sum, 1);
            sum += __shfl_xor_sync(0xffffffffU, sum, 2);
            if (g < now && !quarter) {
                y[std::int64_t(list[done + g]) * N + row] =
                    __float2bfloat16_rn(Up ? expert_relu2(sum) : sum);
            }
        }
        __syncthreads(); // the next pairs' inputs replace these
    }
}

// The down products of an artifact in column tiles (kDownTile rows; QuantLayout::ColumnTiles): 32
// columns of a tile are its rows' scale bytes and then, column by column, 32 bytes of codes, of
// which byte 4 g + i has row 8 g + i in its low nibble and row 8 g + 4 + i in the high one.
// Block (tile, pair): the tile's rows of one expert for the expert's first pair in the call and its
// later ones, kTogether at a time. Warp w holds rows 8 w to 8 w + 7, lane l the FP32 sums of the
// columns l modulo 32. The experts' squared ReLU leaves most inputs zero: a lane walks the others
// in column order and reads the codes of those columns only. Its sums are narrow_kernel's bit for
// bit, because a product with zero leaves a sum as it is.
template <int K, int N>
__global__ void __launch_bounds__(kDownTile * 4)
    narrow_tiled_kernel(Weight base, const void* const* table, int count,
                        const int* __restrict__ ids, const B* __restrict__ x, B* __restrict__ y) {
    constexpr int kSteps = K / kCols, kParts = kSteps / 32, kThreads = kDownTile * 4;
    constexpr int kTogether = 2, kAhead = 8, kTileBlock = kDownTile * kBlock;
    constexpr int kQuads = kDownTile / 16, kLoads = kSteps * kQuads / kThreads;
    static_assert(N % kDownTile == 0 && K % 1024 == 0 && kSteps * kQuads % kThreads == 0);
    __shared__ __align__(16) B xs[kTogether][K];
    // The tile's scales as BF16; eight more a block keep a lane's reads off one bank.
    __shared__ __align__(16) unsigned short scales[kSteps][kDownTile + 8];
    __shared__ unsigned masks[kParts][32]; // [p][lane], bit b: read column 32 (32 p + b) + lane
    __shared__ int list[grouped_pairs], members;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int pair = blockIdx.y, pairs = int(gridDim.y), e = ids[pair];
    if (e < 0) { return; }
    bool seen = false;
    for (int q = tid; q < pair; q += kThreads) { seen |= ids[q] == e; }
    if (__syncthreads_or(seen)) { return; }
    if (!warp) {
        int found = 0;
        for (int first = pair; first < pairs; first += 32) {
            const int q         = first + lane;
            const bool same     = q < pairs && ids[q] == e;
            const unsigned mask = __ballot_sync(0xffffffffU, same);
            if (same) { list[found + __popc(mask & ((1U << lane) - 1))] = q; }
            found += __popc(mask);
        }
        if (!lane) { members = found; }
    }
    const auto* w = table ? static_cast<const unsigned char*>(table[3 * count + e])
                          : static_cast<const unsigned char*>(base) +
                                std::int64_t(e) * N * kSteps * kBlock;
    w += std::int64_t(blockIdx.x) * kSteps * kTileBlock;
    uint4 bytes[kLoads];
#pragma unroll
    for (int i = 0; i < kLoads; ++i) {
        const int at = i * kThreads + tid;
        bytes[i] =
            *reinterpret_cast<const uint4*>(w + at / kQuads * kTileBlock + at % kQuads * 16);
    }
#pragma unroll
    for (int i = 0; i < kLoads; ++i) {
        const int at        = i * kThreads + tid;
        const unsigned v[4] = {bytes[i].x, bytes[i].y, bytes[i].z, bytes[i].w};
        unsigned words[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            // block_scale's powers of two are exact in BF16, the subnormal 2^-127 too.
            const unsigned two = v[k / 2] >> 16 * (k & 1), a = two & 0xffU, b = two >> 8 & 0xffU;
            words[k] = (a ? a << 7 : 0x40U) | (b ? b << 7 : 0x40U) << 16;
        }
        auto* to = reinterpret_cast<uint4*>(&scales[at / kQuads][at % kQuads * 16]);
        to[0]    = make_uint4(words[0], words[1], words[2], words[3]);
        to[1]    = make_uint4(words[4], words[5], words[6], words[7]);
    }
    __syncthreads();
    const unsigned char* codes = w + kDownTile + lane * (kDownTile / 2) + warp * 4;
    const auto pass            = [&]<int Now>(int done) {
#pragma unroll
        for (int g = 0; g < Now; ++g) {
            const auto* from = reinterpret_cast<const uint4*>(x + std::int64_t(list[done + g]) * K);
            for (int i = tid; i < K / 8; i += kThreads) {
                reinterpret_cast<uint4*>(xs[g])[i] = from[i];
            }
        }
        __syncthreads();
        if (warp < kParts) {
            unsigned bits = 0;
#pragma unroll 8
            for (int b = 0; b < 32; ++b) {
                bool any = false;
#pragma unroll
                for (int g = 0; g < Now; ++g) {
                    any |= *reinterpret_cast<const unsigned short*>(
                               &xs[g][(32 * warp + b) * kCols + lane]) != 0;
                }
                bits |= unsigned(any) << b;
            }
            masks[warp][lane] = bits;
        }
        __syncthreads();
        float sums[Now][8] = {};
        int part           = 0;
        unsigned left      = masks[0][lane];
        const auto step    = [&] { // the next block of 32 columns the lane reads, or -1
            while (!left) {
                if (part == kParts - 1) { return -1; }
                left = masks[++part][lane];
            }
            const int bit = __ffs(left) - 1;
            left &= left - 1;
            return 32 * part + bit;
        };
        while (true) {
            int at[kAhead];
            unsigned c[kAhead];
#pragma unroll
            for (int a = 0; a < kAhead; ++a) {
                at[a] = step();
                if (at[a] >= 0) {
                    c[a] = *reinterpret_cast<const unsigned*>(codes + at[a] * kTileBlock);
                }
            }
            if (at[0] < 0) { break; }
#pragma unroll
            for (int a = 0; a < kAhead; ++a) {
                if (at[a] < 0) { break; }
                float in[Now];
#pragma unroll
                for (int g = 0; g < Now; ++g) {
                    in[g] = __bfloat162float(xs[g][at[a] * kCols + lane]);
                }
                const uint4 four  = *reinterpret_cast<const uint4*>(&scales[at[a]][8 * warp]);
                const float2 s[4] = {pair_of(four.x), pair_of(four.y), pair_of(four.z),
                                     pair_of(four.w)};
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    unsigned p, q;
                    codes_bf16(c[a], 4 * half, p, q);
                    const float2 u = pair_of(p), v = pair_of(q);
                    const float f[4] = {
                        __fmul_rn(u.x, s[2 * half].x), __fmul_rn(u.y, s[2 * half].y),
                        __fmul_rn(v.x, s[2 * half + 1].x), __fmul_rn(v.y, s[2 * half + 1].y)};
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
#pragma unroll
                        for (int g = 0; g < Now; ++g) {
                            float& sum = sums[g][4 * half + i];
                            sum        = __fmaf_rn(f[i], in[g], sum);
                        }
                    }
                }
            }
        }
        // narrow_kernel's tree over the lanes: columns 16 apart, then 1, 2, 4 and 8. Each of the
        // first three additions leaves a lane half as many rows, the last two a row on many lanes.
#pragma unroll
        for (int g = 0; g < Now; ++g) {
            float* v    = sums[g];
            int row     = 0;
            bool writes = true;
#pragma unroll
            for (int s = 0; s < 5; ++s) {
                const int apart  = s == 0 ? 16 : 1 << (s - 1);
                const bool upper = lane & apart;
                if (s < 3) {
                    const int rows = 4 >> s;
#pragma unroll
                    for (int i = 0; i < rows; ++i) {
                        const float give = upper ? v[i] : v[i + rows];
                        const float keep = upper ? v[i + rows] : v[i];
                        v[i]             = keep + __shfl_xor_sync(0xffffffffU, give, apart);
                    }
                    row += upper ? rows : 0;
                } else {
                    v[0] += __shfl_xor_sync(0xffffffffU, v[0], apart);
                    writes = writes && !upper;
                }
            }
            if (writes) {
                y[std::int64_t(list[done + g]) * N + int(blockIdx.x) * kDownTile + 8 * warp + row] =
                    __float2bfloat16_rn(v[0]);
            }
        }
        __syncthreads();
    };
    for (int done = 0; done < members; done += kTogether) {
        if (members - done > 1) {
            pass.template operator()<2>(done);
        } else {
            pass.template operator()<1>(done);
        }
    }
}

// Block p: the CPU's row of pair p, which neither stage of the call computed.
template <class G>
__global__ void take_kernel(const uint4* from, uint4* to, const int* cached, const int* missing,
                            const int* cpu) {
    const int p = blockIdx.x;
    if (!*cpu || cached[p] >= 0 || missing[p] >= 0) { return; }
    const int i = p * (G::latent / 8) + threadIdx.x;
    to[i]       = from[i];
}

// Block p: the row of pair p from another rank's products, where that rank holds its expert.
template <class G>
__global__ void gather_kernel(const uint4* from, uint4* to, const int* ids, int first, int last) {
    const int p = blockIdx.x, e = ids[p];
    if (e < first || e >= last) { return; }
    const int i = p * (G::latent / 8) + threadIdx.x;
    to[i]       = from[i];
}

// Volta's FP32 products of the pairs' rows to BF16, squared ReLU first for the up products.
template <bool Up>
__global__ void volta_round_kernel(const float4* from, uint2* to, std::int64_t quads) {
    for (std::int64_t i = blockIdx.x * std::int64_t(blockDim.x) + threadIdx.x; i < quads;
         i += std::int64_t(gridDim.x) * blockDim.x) {
        float4 v = from[i];
        if (Up) {
            v = make_float4(expert_relu2(v.x), expert_relu2(v.y), expert_relu2(v.z),
                            expert_relu2(v.w));
        }
        const __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y);
        const __nv_bfloat162 b = __floats2bfloat162_rn(v.z, v.w);
        to[i] = make_uint2(*reinterpret_cast<const unsigned*>(&a),
                           *reinterpret_cast<const unsigned*>(&b));
    }
}

// Volta's down products from column tiles (kDownTile rows) on the FP16 tensor cores: the pairs'
// FP16 plane, their factors and the routing's tiles of J pairs, the fragments and the order of the
// sums are the GGUF MoE matrix kernel's (ggml_bridge_sm70.cuh), so the products are its products of
// the rows bit for bit. Block (two tiles of rows, tile of pairs): warp w widens 32 rows of 32
// columns at a time into shared memory of its own, lane 4 c + r columns 4 c ... 4 c + 3 of the rows
// from 8 r on, and multiplies them.
template <int K, int N, int J>
__global__ void __launch_bounds__(128)
    volta_tiled_kernel(const void* const* __restrict__ experts, int k_padded,
                       const __half* __restrict__ plane, const float* __restrict__ factors,
                       const int* __restrict__ sorted, const int* __restrict__ bounds,
                       const int* __restrict__ tiles, const int* __restrict__ tile_count,
                       B* __restrict__ out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    constexpr int kStep = 128, kStride = kStep + 8, kWarpRows = 32, kTileBlock = kDownTile * kBlock;
    static_assert(N % (4 * kWarpRows) == 0 && K % kStep == 0 && kDownTile == 2 * kWarpRows);
    __shared__ __align__(16) __half stage[J * kStride];
    __shared__ __align__(16) __half widened[4][kWarpRows][kCols + 4];
    __shared__ int pair_at[J];
    __shared__ float factor_at[J];
    if (int(blockIdx.y) >= *tile_count) { return; }
    const int tile = tiles[blockIdx.y], expert = tile & 0xFFFF;
    const int first   = bounds[expert] + (tile >> 16) * J;
    const int columns = min(J, bounds[expert + 1] - first);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, h = lane >> 4;
    for (int c = tid; c < J; c += 128) {
        pair_at[c]   = c < columns ? sorted[first + c] : 0;
        factor_at[c] = c < columns ? factors[first + c] : 0.f;
    }
    const int rows0 = blockIdx.x * 4 * kWarpRows + warp * kWarpRows;
    const auto* w   = static_cast<const unsigned char*>(experts[expert]) +
                    std::int64_t(rows0 / kDownTile) * (K / kCols) * kTileBlock;
    // The eight rows and the four columns the lane widens.
    const int octet = lane & 3, quad = 4 * (lane >> 2);
    const int in_tile = rows0 % kDownTile + 8 * octet;
    // The rows and the column of each eight its fragments take.
    const int base = ((lane >> 2) & 3) * 8, own = base + (lane & 3) + 4 * h;
    const int column = (lane & 3) + 4 * h;
    __half(&mine)[kWarpRows][kCols + 4] = widened[warp];
    float acc[J / 8][8] = {};
    for (int step = 0; step * kStep < K; ++step) {
        __syncthreads();
        for (int i = tid; i < J * (kStep / 8); i += 128) {
            const int c = i / (kStep / 8), q = i % (kStep / 8);
            uint4 v     = make_uint4(0u, 0u, 0u, 0u);
            if (c < columns) {
                v = *reinterpret_cast<const uint4*>(plane + std::int64_t(first + c) * k_padded +
                                                    step * kStep + q * 8);
            }
            *reinterpret_cast<uint4*>(stage + c * kStride + q * 8) = v;
        }
        __syncthreads();
        for (int s = step * (kStep / kCols); s < (step + 1) * (kStep / kCols); ++s) {
            const auto* block = w + std::int64_t(s) * kTileBlock;
            const uint2 e     = *reinterpret_cast<const uint2*>(block + in_tile);
            unsigned codes[4];
#    pragma unroll
            for (int i = 0; i < 4; ++i) {
                codes[i] = *reinterpret_cast<const unsigned*>(
                    block + kDownTile + (quad + i) * (kDownTile / 2) + in_tile / 2);
            }
#    pragma unroll
            for (int n = 0; n < 2; ++n) {
                float v[4][4]; // [row][column]
#    pragma unroll
                for (int i = 0; i < 4; ++i) {
                    unsigned a, b;
                    codes_bf16(codes[i], 4 * n, a, b);
                    const float2 p = pair_of(a), q = pair_of(b);
                    v[0][i] = p.x, v[1][i] = p.y, v[2][i] = q.x, v[3][i] = q.y;
                }
#    pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const float scale = block_scale((n ? e.y : e.x) >> 8 * r & 0xffu);
                    const __half2 x   = __floats2half2_rn(v[r][0] * scale, v[r][1] * scale);
                    const __half2 y   = __floats2half2_rn(v[r][2] * scale, v[r][3] * scale);
                    *reinterpret_cast<uint2*>(&mine[8 * octet + 4 * n + r][quad]) =
                        make_uint2(*reinterpret_cast<const unsigned*>(&x),
                                   *reinterpret_cast<const unsigned*>(&y));
                }
            }
            __syncwarp();
            uint2 a[8];
#    pragma unroll
            for (int i = 0; i < 8; ++i) {
                a[i] = *reinterpret_cast<const uint2*>(&mine[own][4 * i]);
            }
            const __half* b = stage + column * kStride + (s - step * (kStep / kCols)) * kCols;
#    pragma unroll
            for (int g = 0; g < J / 8; ++g) {
                if (g * 8 >= columns) { break; }
#    pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint2 v = *reinterpret_cast<const uint2*>(b + g * 8 * kStride + 4 * i);
                    float(&c)[8]  = acc[g];
                    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
                                 "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
                                 "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
                                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]),
                                   "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
                                 : "r"(a[i].x), "r"(a[i].y), "r"(v.x), "r"(v.y));
                }
            }
            __syncwarp(); // the next columns replace these
        }
    }
#    pragma unroll
    for (int g = 0; g < J / 8; ++g) {
#    pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int c = g * 8 + (i & 4) + (lane & 2) + (i & 1);
            if (c < columns) {
                const int r = rows0 + base + (lane & 1) + (i & 2) + 4 * h;
                out[std::int64_t(pair_at[c]) * N + r] =
                    __float2bfloat16_rn(acc[g][i] * factor_at[c]);
            }
        }
    }
#endif
}

std::size_t round256(std::size_t bytes) { return (bytes + 255) / 256 * 256; }

// A bounded number of pairs per STQ launch. Larger calls reuse the same workspace and stream;
// this keeps the transform and partial planes independent of prompt length.
constexpr int kStqChunk = 64;

__global__ void stq_activate_kernel(B* x, const int* ids, int values, int width) {
    const int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= values) { return; }
    const int pair = i / width;
    if (ids != nullptr && ids[pair] < 0) { return; }
    B* row = x + std::int64_t(pair) * width;
    row[i % width] = __float2bfloat16_rn(expert_relu2(__bfloat162float(row[i % width])));
}

ops::stq::Product stq_product(const StqMatrix& matrix, const void* const* table, int count,
                              int alias, const int* ids, int items, const B* x, B* out) {
    ops::stq::Product q;
    q.m.k = matrix.k, q.m.n = matrix.n;
    q.m.codebook = ops::stq::Codebook::Pair1W16N32;
    q.m.pair1_rate = matrix.rate;
    if (table != nullptr) {
        q.m.trellis_table = table + (alias + 0) * count;
        q.m.suh_table     = table + (alias + 1) * count;
        q.m.svh_table     = table + (alias + 2) * count;
    } else {
        q.m.trellis = static_cast<const std::uint16_t*>(matrix.trellis);
        q.m.suh     = static_cast<const __half*>(matrix.suh);
        q.m.svh     = static_cast<const __half*>(matrix.svh);
        q.m.trellis_stride = matrix.trellis_stride;
        q.m.suh_stride = matrix.suh_stride, q.m.svh_stride = matrix.svh_stride;
    }
    q.ids = ids, q.items = items, q.rows = 1;
    q.x = x, q.x_item_stride = matrix.k, q.x_row_stride = matrix.k, q.x_divisor = 1;
    q.out_bf16 = out, q.out_item_stride = matrix.n, q.out_row_stride = matrix.n;
    return q;
}

template <class G>
void stq_experts(const Layer& l, const void* const* table, int count, const int* ids,
                 const B* input, B* intermediate, B* products, void* workspace, int n,
                 int routes, cudaStream_t stream) {
    const int pairs = n * routes;
    const int sms   = ops::detail::current_device_multiprocessors(80);
    for (int first = 0; first < pairs; first += kStqChunk) {
        const int items   = std::min(kStqChunk, pairs - first);
        const int* chunk_ids = ids != nullptr ? ids + first : nullptr;
        auto up = stq_product(l.stq_w1, table, count, 0, chunk_ids, items,
                              input + std::int64_t(first) * G::latent,
                              intermediate + std::int64_t(first) * G::width);
        up.id_base = first;
        ops::stq::product(up, workspace, sms, stream);
        const int values = items * G::width;
        stq_activate_kernel<<<(values + 255) / 256, 256, 0, stream>>>(
            intermediate + std::int64_t(first) * G::width, chunk_ids, values, G::width);
        CUDA_CHECK(cudaGetLastError());
        auto down = stq_product(l.stq_w2, table, count, 3, chunk_ids, items,
                                intermediate + std::int64_t(first) * G::width,
                                products + std::int64_t(first) * G::latent);
        down.id_base = first;
        ops::stq::product(down, workspace, sms, stream);
    }
}

// Volta's part of the workspace after the routing: an FP16 plane of the pairs' inputs, then their
// FP32 products; the down product's plane takes the up products' place.
template <class G>
std::size_t volta_bytes(int pairs) {
    constexpr int latent = G::latent, width = G::width;
    const auto plane = [&](int k) {
        return round256(ops::gguf::moe_matrix_activation_bytes(k, pairs));
    };
    return std::max(plane(latent) + std::size_t(pairs) * width * sizeof(float),
                    plane(width) + std::size_t(pairs) * latent * sizeof(float));
}

// The routed experts on Volta's FP16 tensor cores through the GGUF MoE matrix kernel
// (ggml_bridge_sm70.cuh): each pair's input in an FP16 plane with a power-of-two factor per column,
// the blocks' values in FP16 (every E2M1 value times a scale from 2^-23 to 2^13 is exact there),
// FP32 sums. The table's experts carry the zero tail the MXFP4 decoder reads past a row's last
// block. With w2 in column tiles the down products are volta_tiled_kernel's.
template <class G>
void volta_experts(const void* const* table, int count, const ops::gguf::MoeRouting& r, int slots,
                   const B* input, B* intermediate, B* products, std::byte* space, int pairs,
                   int routes, bool tiled, cudaStream_t stream) {
    constexpr int latent = G::latent, width = G::width;
    const auto product = [&]<bool Up>(const void* const* experts, int rows, int k, const B* x,
                                      B* out) {
        const auto plan = ops::gguf::moe_matrix_activation(ops::gguf::GgmlType::MXFP4, k, false);
        ops::gguf::quantize_moe_matrix_activation(plan, x, r, pairs, Up ? routes : 1, space,
                                                  stream);
        auto* sums = reinterpret_cast<float*>(
            space + round256(ops::gguf::moe_matrix_activation_bytes(k, pairs)));
        const ops::gguf::MoeTable bank{.experts   = experts,
                                       .row_bytes = std::int64_t(k / 32 * kBlock),
                                       .rows      = rows,
                                       .k         = k};
        ops::gguf::moe_matrix_product(ops::gguf::GgmlType::MXFP4, bank, r, slots, pairs, false,
                                      space, sums, stream);
        const std::int64_t quads = std::int64_t(pairs) * rows / 4;
        const int blocks         = int(std::min<std::int64_t>((quads + 255) / 256, 8192));
        volta_round_kernel<Up><<<blocks, 256, 0, stream>>>(reinterpret_cast<const float4*>(sums),
                                                           reinterpret_cast<uint2*>(out), quads);
        CUDA_CHECK(cudaGetLastError());
    };
    product.template operator()<true>(table, width, latent, input, intermediate);
    if constexpr (G::down_tiles) {
        if (tiled) {
            const auto plan =
                ops::gguf::moe_matrix_activation(ops::gguf::GgmlType::MXFP4, width, false);
            ops::gguf::quantize_moe_matrix_activation(plan, intermediate, r, pairs, 1, space,
                                                      stream);
            const auto* plane = reinterpret_cast<const __half*>(space);
            // The routing's tiles of 16 << `list` pairs; 32 up to 48 pairs an expert, as the rows.
            const auto down = [&]<int J>(int list) {
                const dim3 grid(latent / 128, (pairs + J - 1) / J + slots);
                volta_tiled_kernel<width, latent, J><<<grid, 128, 0, stream>>>(
                    table + 3 * count, plan.k_padded, plane,
                    reinterpret_cast<const float*>(plane + std::size_t(pairs) * plan.k_padded),
                    r.sorted, r.bounds, r.tiles + std::int64_t(list) * r.tile_capacity,
                    r.tile_count + list, products);
            };
            if ((pairs + slots - 1) / slots <= 48) {
                down.template operator()<32>(1);
            } else {
                down.template operator()<64>(2);
            }
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }
    product.template operator()<false>(table + 3 * count, latent, width, intermediate, products);
}

} // namespace

template <class G>
void take_rows(const void* rows, B* products, const int* cached, const int* missing, const int* cpu,
               int n, int routes, cudaStream_t stream) {
    take_kernel<G><<<n * routes, G::latent / 8, 0, stream>>>(
        static_cast<const uint4*>(rows), reinterpret_cast<uint4*>(products), cached, missing, cpu);
    CUDA_CHECK(cudaGetLastError());
}

template <class G>
void gather_rows(const B* rows, B* products, const int* ids, int first, int last, int n,
                 int routes, cudaStream_t stream) {
    gather_kernel<G><<<n * routes, G::latent / 8, 0, stream>>>(
        reinterpret_cast<const uint4*>(rows), reinterpret_cast<uint4*>(products), ids, first, last);
    CUDA_CHECK(cudaGetLastError());
}

namespace {

__global__ void map_kernel(int* __restrict__ ids, const int* __restrict__ map, int count) {
    const int i = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < count) { ids[i] = map[ids[i]]; }
}

} // namespace

void map_ids(int* ids, const int* map, int count, cudaStream_t stream) {
    map_kernel<<<(count + 255) / 256, 256, 0, stream>>>(ids, map, count);
    CUDA_CHECK(cudaGetLastError());
}

template <class G>
void narrow_experts(const Layer& l, const void* const* table, int count, const int* ids,
                    const B* input, B* intermediate, B* products, void* workspace, int n,
                    int routes, cudaStream_t stream) {
    if (l.stq) {
        stq_experts<G>(l, table, count, ids, input, intermediate, products, workspace, n, routes,
                       stream);
        return;
    }
    constexpr int latent = G::latent, width = G::width;
    narrow_kernel<latent, width, true><<<dim3(width / 32, n * routes), 128, 0, stream>>>(
        l.w1, table, count, ids, input, intermediate, routes);
    if constexpr (G::down_tiles) {
        if (l.tiled) {
            narrow_tiled_kernel<width, latent>
                <<<dim3(latent / kDownTile, n * routes), kDownTile * 4, 0, stream>>>(
                    l.w2, table, count, ids, intermediate, products);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }
    narrow_kernel<width, latent, false><<<dim3(latent / 32, n * routes), 128, 0, stream>>>(
        l.w2, table, count, ids, intermediate, products, routes);
    CUDA_CHECK(cudaGetLastError());
}

// The SIMT kernels' part of the workspace after the routing: the groups, then their count.
int simt_groups(int pairs) { return pairs / kSimtPairs + std::min(pairs, experts); }

bool simt_tier() {
    const auto tier = ops::current_device_tier();
    return tier != ops::DeviceTier::Ampere && tier != ops::DeviceTier::Blackwell;
}

bool turing_tier() { return ops::current_device_tier() == ops::DeviceTier::Turing; }

// Turing's part of the workspace after the routing: the factors of the tokens' input rows, then
// those of the pairs' up products.
std::size_t turing_bytes(int n, int pairs) {
    return round256(std::size_t(n + pairs) * sizeof(int));
}

template <class G>
std::size_t expert_workspace_bytes(int n, int routes) {
    const int pairs = n * routes;
    const std::size_t simt = simt_tier() ? std::size_t(simt_groups(pairs)) * sizeof(int2) + sizeof(int) : 0;
    return round256(ops::gguf::moe_routing_bytes(experts, pairs)) +
           std::max({ops::current_device_volta() ? volta_bytes<G>(pairs) : 0,
                     turing_tier() ? turing_bytes(n, pairs) : 0, round256(simt)});
}

template <class G>
std::size_t stq_workspace_bytes(int n, int routes) {
    const int items = std::max(1, std::min(kStqChunk, n * routes));
    const int sms   = ops::detail::current_device_multiprocessors(80);
    ops::stq::Product up, down;
    up.m.k = G::latent, up.m.n = G::width;
    down.m.k = G::width, down.m.n = G::latent;
    up.items = down.items = items;
    up.rows = down.rows = 1;
    up.m.codebook = down.m.codebook = ops::stq::Codebook::Pair1W16N32;
    return std::max(ops::stq::workspace_bytes(up, sms), ops::stq::workspace_bytes(down, sms));
}

template <class G>
void grouped_experts(const Layer& l, const void* const* table, int count, const int* ids,
                     const B* input, B* intermediate, B* products, void* workspace, int n,
                     int routes, cudaStream_t stream, bool fast) {
    if (l.stq) {
        stq_experts<G>(l, table, count, ids, input, intermediate, products, workspace, n, routes,
                       stream);
        return;
    }
    constexpr int latent = G::latent, width = G::width;
    const int pairs = n * routes;
    const auto r    = ops::gguf::moe_sort_routes(ids, pairs, count, workspace, stream);
    const int slots = std::min(pairs, count);
    // The down products' kernel for w2 as the artifact stores it.
    const auto down = [&](const auto& run) {
        if constexpr (G::down_tiles) {
            if (l.tiled) {
                run.template operator()<true>();
                return;
            }
        }
        run.template operator()<false>();
    };
    if (fast && ops::current_device_fp8_mma()) {
        e4m3_experts<G>(l, table, count, r.bounds, r.sorted, r.active, r.active_count, slots, input,
                        intermediate, products, n, routes, stream);
        return;
    }
    if (fast && ops::current_device_tier() == ops::DeviceTier::Ampere) {
        i8_experts<G>(l, table, count, r.bounds, r.sorted, r.active, r.active_count, slots, input,
                      intermediate, products, n, routes, stream);
        return;
    }
    if (table && ops::current_device_volta()) {
        auto* space = static_cast<std::byte*>(workspace) +
                      round256(ops::gguf::moe_routing_bytes(experts, pairs));
        volta_experts<G>(table, count, r, slots, input, intermediate, products, space, pairs, routes,
                         l.tiled, stream);
        return;
    }
    if (turing_tier()) {
        auto* factors = reinterpret_cast<int*>(
            static_cast<std::byte*>(workspace) +
            round256(ops::gguf::moe_routing_bytes(experts, pairs)));
        factor_rows_kernel<latent><<<n, 256, 0, stream>>>(input, factors);
        turing_grouped_kernel<latent, width, true>
            <<<dim3(width / kRows, slots), kWarps * 32, 0, stream>>>(
                l.w1, table, count, r.bounds, r.sorted, r.active, r.active_count, input, factors,
                intermediate, routes);
        factor_rows_kernel<width><<<pairs, 256, 0, stream>>>(intermediate, factors + n);
        down([&]<bool Tiled>() {
            turing_grouped_kernel<width, latent, false, Tiled>
                <<<dim3(latent / kRows, slots), kWarps * 32, 0, stream>>>(
                    l.w2, table, count, r.bounds, r.sorted, r.active, r.active_count, intermediate,
                    factors + n, products, routes);
        });
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (!simt_tier()) {
        // Up products in tiles of 128 rows and 64 pairs, which read each pair's input half as
        // often, down products in tiles of 64 rows and 128 pairs; before Blackwell the inputs come
        // through registers, on Blackwell in cp.async stages. A 2048-token chunk's routes: up 3.31
        // to 3.41 ms against 4.25 to 4.34 in tiles of 64 rows on an RTX 3090 and 4.30 to 4.38
        // against 5.11 to 5.17 on an RTX 5070; down 4.16 to 4.25 against 4.38 to 4.61 in tiles of
        // 128 rows (RTX 3090), 5.02 to 5.07 against 5.09 to 5.20 (RTX 5070).
        const auto run = [&]<bool Staged>() {
            grouped_kernel<latent, width, true, 128, Staged>
                <<<dim3(width / 128, slots), kWarps * 32, 0, stream>>>(
                    l.w1, table, count, r.bounds, r.sorted, r.active, r.active_count, input,
                    intermediate, routes);
            down([&]<bool Tiled>() {
                grouped_kernel<width, latent, false, kRows, Staged, Tiled>
                    <<<dim3(latent / kRows, slots), kWarps * 32, 0, stream>>>(
                        l.w2, table, count, r.bounds, r.sorted, r.active, r.active_count,
                        intermediate, products, routes);
            });
        };
        if (ops::current_device_tier() == ops::DeviceTier::Blackwell) {
            run.template operator()<false>();
        } else {
            run.template operator()<true>();
        }
    } else {
        const int most = simt_groups(pairs);
        auto* groups   = reinterpret_cast<int2*>(static_cast<std::byte*>(workspace) +
                                               round256(ops::gguf::moe_routing_bytes(experts, pairs)));
        auto* found    = reinterpret_cast<int*>(groups + most);
        simt_groups_kernel<<<1, 1024, 0, stream>>>(r.bounds, count, groups, found);
        grouped_simt_kernel<latent, width, true><<<dim3(width / kSimtRows, most), 128, 0, stream>>>(
            l.w1, table, count, r.bounds, r.sorted, groups, found, input, intermediate, routes);
        down([&]<bool Tiled>() {
            grouped_simt_kernel<width, latent, false, Tiled>
                <<<dim3(latent / kSimtRows, most), 128, 0, stream>>>(
                    l.w2, table, count, r.bounds, r.sorted, groups, found, intermediate, products,
                    routes);
        });
    }
    CUDA_CHECK(cudaGetLastError());
}

#define NINFER_MISTRAL5_EXPERTS(G)                                                                \
    template void take_rows<G>(const void*, B*, const int*, const int*, const int*, int, int,     \
                               cudaStream_t);                                                     \
    template void gather_rows<G>(const B*, B*, const int*, int, int, int, int, cudaStream_t);     \
    template void narrow_experts<G>(const Layer&, const void* const*, int, const int*, const B*,  \
                                    B*, B*, void*, int, int, cudaStream_t);                       \
    template std::size_t expert_workspace_bytes<G>(int, int);                                     \
    template std::size_t stq_workspace_bytes<G>(int, int);                                        \
    template void grouped_experts<G>(const Layer&, const void* const*, int, const int*,           \
                                     const B*, B*, B*, void*, int, int, cudaStream_t, bool);
NINFER_MISTRAL5_EXPERTS(Nano)
NINFER_MISTRAL5_EXPERTS(Flash)
#undef NINFER_MISTRAL5_EXPERTS
} // namespace ninfer::models::mistral5::kernels
