#include "core/weight.h"
#include "ops/linear_topk/linear_topk_launch.h"

#include "core/device_launch.h"
#include "ops/common/device_limits.h"
#include "ops/common/device_tier.h"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/score_id_order.cuh"
#include "ops/linear/fp8/fp8_a16_codec.cuh"
#include "ops/linear_topk/linear_topk_workspace.h"

#include <cub/warp/warp_merge_sort.cuh>

#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

using M64WarpSort              = cub::WarpMergeSort<std::uint64_t, 2, 32>;
constexpr int kRowsPerProducer = 64;

template <int TileColumns, int kBlockK = 128>
struct M64Schedule {
    static constexpr int kColumnWarps  = TileColumns == 120  ? 3
                                         : TileColumns <= 48 ? TileColumns / 8
                                                             : 2;
    static constexpr int kWarps        = 4 * kColumnWarps;
    static constexpr int kThreads      = kWarps * 32;
    static constexpr int kBlockColumns = TileColumns;
};

template <int TileColumns, int kBlockK = 128>
struct M64Sm80Schedule {
    static constexpr int kColumnWarps  = TileColumns == 120  ? 3
                                         : TileColumns == 40 ? 5
                                                             : 2;
    static constexpr int kWarps        = 4 * kColumnWarps;
    static constexpr int kThreads      = kWarps * 32;
    static constexpr int kBlockColumns = TileColumns;
};

template <bool Unroll>
__device__ __forceinline__ void warp_sort_64_desc(std::uint64_t (&keys)[2], int lane) {
    // Exact 64-element bitonic sort in registers (2 keys/lane x 32 lanes), 0 SMEM / 0 bank conflicts.
    if constexpr (Unroll) {
#pragma unroll
        for (int size = 2; size <= 64; size <<= 1) {
            const bool desc = (lane & (size >> 1)) == 0;
#pragma unroll
            for (int stride = size >> 1; stride >= 2; stride >>= 1) {
                const int lane_stride = stride >> 1;
                const bool keep_max   = ((lane & lane_stride) == 0) == desc;
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const std::uint64_t other = __shfl_xor_sync(0xffffffffu, keys[i], lane_stride);
                    keys[i] = keep_max ? (keys[i] > other ? keys[i] : other)
                                       : (keys[i] < other ? keys[i] : other);
                }
            }
            const std::uint64_t hi = keys[0] > keys[1] ? keys[0] : keys[1];
            const std::uint64_t lo = keys[0] > keys[1] ? keys[1] : keys[0];
            keys[0]                = desc ? hi : lo;
            keys[1]                = desc ? lo : hi;
        }
    } else {
#pragma unroll 1
        for (int size = 2; size <= 64; size <<= 1) {
            const bool desc = (lane & (size >> 1)) == 0;
#pragma unroll 1
            for (int stride = size >> 1; stride >= 2; stride >>= 1) {
                const int lane_stride = stride >> 1;
                const bool keep_max   = ((lane & lane_stride) == 0) == desc;
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const std::uint64_t other = __shfl_xor_sync(0xffffffffu, keys[i], lane_stride);
                    keys[i] = keep_max ? (keys[i] > other ? keys[i] : other)
                                       : (keys[i] < other ? keys[i] : other);
                }
            }
            const std::uint64_t hi = keys[0] > keys[1] ? keys[0] : keys[1];
            const std::uint64_t lo = keys[0] > keys[1] ? keys[1] : keys[0];
            keys[0]                = desc ? hi : lo;
            keys[1]                = desc ? lo : hi;
        }
    }
}

template <int TileColumns, int kBlockK = 128>
struct alignas(16) Fp8M64MainloopStorage {
    static constexpr int kBlockRows    = 64;
    static constexpr int kBlockColumns = M64Schedule<TileColumns, kBlockK>::kBlockColumns;
    __nv_bfloat16 weights[kBlockRows][kBlockK];
    __nv_bfloat16 activations[kBlockColumns][kBlockK];
    std::uint8_t codes[kBlockRows][kBlockK];
};

template <int TileColumns, int kBlockK = 128>
struct Fp8M64ReductionStorage {
    static constexpr int kBlockRows = 64;
    float scores[TileColumns][kBlockRows];
    typename M64WarpSort::TempStorage sort[M64Schedule<TileColumns, kBlockK>::kWarps];
};

template <int TileColumns, int kBlockK = 128>
union alignas(16) Fp8M64ReusableStorage {
    Fp8M64MainloopStorage<TileColumns, kBlockK> mainloop;
    Fp8M64ReductionStorage<TileColumns, kBlockK> reduction;
};

template <int TileColumns, int kBlockK = 128>
struct alignas(16) Fp8M64Sm80MainloopStorage {
    static constexpr int kBlockRows    = 64;
    static constexpr int kBlockColumns = M64Sm80Schedule<TileColumns, kBlockK>::kBlockColumns;
    static constexpr int kStageBytes =
        kBlockColumns * kBlockK * static_cast<int>(sizeof(__nv_bfloat16)) + kBlockRows * kBlockK;
    // Double-buffer whenever 2 stages fit within 48 KiB (admits 2 CTAs/SM on 100 KiB SMs).
    static constexpr int kStages = (2 * kStageBytes <= 48 * 1024) ? 2 : 1;
    __nv_bfloat16 activations[kStages][kBlockColumns][kBlockK];
    std::uint8_t codes[kStages][kBlockRows][kBlockK];
};

template <int TileColumns, int kBlockK = 128>
struct Fp8M64Sm80ReductionStorage {
    static constexpr int kBlockRows   = 64;
    static constexpr int kScoreStride = kBlockRows + 1;
    float scores[TileColumns][kScoreStride];
};

template <int TileColumns, int kBlockK = 128>
union alignas(16) Fp8M64Sm80ReusableStorage {
    Fp8M64Sm80MainloopStorage<TileColumns, kBlockK> mainloop;
    Fp8M64Sm80ReductionStorage<TileColumns, kBlockK> reduction;
};

__device__ __forceinline__ int swizzle_128(int row, int column) {
    return (((column >> 3) ^ (row & 7)) << 3) | (column & 7);
}

template <int TileColumns, int kBlockK = 128>
__global__
__launch_bounds__(M64Schedule<TileColumns, kBlockK>::kThreads,
                  resident_ctas_bound(M64Schedule<TileColumns, kBlockK>::kThreads, 2)) void
fp8_m64_linear_topk_kernel(
    const __nv_bfloat16* __restrict__ hidden, const std::uint8_t* __restrict__ weight_codes,
    const __nv_bfloat16* __restrict__ row_scales, std::int32_t valid_rows,
    std::uint64_t* __restrict__ partial_keys, std::int32_t producer_groups, std::int32_t columns) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 800
    constexpr int kKTiles       = kLinearTopKHidden / kBlockK;
    constexpr int kBlockRows    = 64;
    constexpr int kSortItems    = 2;
    constexpr int kWarps        = M64Schedule<TileColumns, kBlockK>::kWarps;
    constexpr int kThreads      = M64Schedule<TileColumns, kBlockK>::kThreads;
    constexpr int kColumnWarps  = M64Schedule<TileColumns, kBlockK>::kColumnWarps;
    constexpr int kBlockColumns = Fp8M64MainloopStorage<TileColumns, kBlockK>::kBlockColumns;
    constexpr int kWarpColumns  = kBlockColumns / kColumnWarps;
    constexpr int kTokenMmas    = kWarpColumns / 8;
    static_assert(TileColumns % 8 == 0 && TileColumns <= 128);
    extern __shared__ __align__(16) unsigned char shared_bytes[];
    auto& reusable = *reinterpret_cast<Fp8M64ReusableStorage<TileColumns, kBlockK>*>(shared_bytes);
    const int column_begin = static_cast<int>(blockIdx.y) * TileColumns;
    const int live_columns = min(TileColumns, columns - column_begin);
    hidden += static_cast<std::int64_t>(column_begin) * kLinearTopKHidden;

    auto& mainloop = reusable.mainloop;

    const int tid      = static_cast<int>(threadIdx.x);
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int warp_row = warp / kColumnWarps;
    const int warp_col = warp - warp_row * kColumnWarps;
    const int gid      = lane >> 2;
    const int lid      = lane & 3;
    const int a_matrix = lane >> 3;
    const int a_rowoff = (lane & 7) + ((a_matrix & 1) << 3);
    const int a_coloff = (a_matrix >> 1) << 3;
    const int b_row    = lane & 7;
    const int b_coloff = ((lane >> 3) & 1) << 3;

    __syncthreads();

    const int row_begin = static_cast<int>(blockIdx.x) * kRowsPerProducer;
    {
        float accumulators[kTokenMmas][4] = {};

        const auto stage_activation = [&](int k_tile) {
            const int k_begin    = k_tile * kBlockK;
            constexpr int kItems = kBlockColumns * (kBlockK / 8);
            for (int item = tid; item < kItems; item += kThreads) {
                const int column  = item / (kBlockK / 8);
                const int k8      = item - column * (kBlockK / 8);
                auto* destination = &mainloop.activations[column][swizzle_128(column, k8 * 8)];
                if (column < live_columns) {
                    cp_async<16, Cache::ca>(destination, hidden +
                                                             static_cast<std::int64_t>(column) *
                                                                 kLinearTopKHidden +
                                                             k_begin + k8 * 8);
                } else {
                    cp_async_zfill<16, Cache::ca>(destination, hidden + k_begin + k8 * 8, 0);
                }
            }
        };

        const auto stage_codes = [&](int k_tile) {
            const int k_begin     = k_tile * kBlockK;
            constexpr int kChunks = kBlockRows * (kBlockK / 16);
            for (int item = tid; item < kChunks; item += kThreads) {
                const int local_row = item / (kBlockK / 16);
                const int chunk     = item - local_row * (kBlockK / 16);
                cp_async<16, Cache::cg>(&mainloop.codes[local_row][chunk * 16],
                                        weight_codes +
                                            static_cast<std::int64_t>(row_begin + local_row) *
                                                kLinearTopKHidden +
                                            k_begin + chunk * 16);
            }
        };

        const auto decode_codes = [&]() {
            constexpr int kChunksPerRow = kBlockK / 8;
            for (int item = tid; item < kBlockRows * kChunksPerRow; item += kThreads) {
                const int row      = item / kChunksPerRow;
                const int chunk    = item - row * kChunksPerRow;
                const int col      = chunk * 8;
                const uint2 packed = *reinterpret_cast<const uint2*>(&mainloop.codes[row][col]);
                uint4 decoded;
                decoded.x = fp8_e4m3x2_to_bf16x2_bits(packed.x & 0xffffu);
                decoded.y = fp8_e4m3x2_to_bf16x2_bits(packed.x >> 16);
                decoded.z = fp8_e4m3x2_to_bf16x2_bits(packed.y & 0xffffu);
                decoded.w = fp8_e4m3x2_to_bf16x2_bits(packed.y >> 16);
                store_vec(&mainloop.weights[row][swizzle_128(row, col)], decoded);
            }
        };

        stage_activation(0);
        stage_codes(0);
        cp_commit();

#pragma unroll 1
        for (int k_tile = 0; k_tile < kKTiles; ++k_tile) {
            cp_wait<0>();
            __syncthreads();
            decode_codes();
            __syncthreads();

            const int next = k_tile + 1;
            if (next < kKTiles) {
                stage_codes(next);
                cp_commit();
            }

            const auto load_fragments = [&](int k_step, unsigned(&a)[4],
                                            unsigned(&b)[kTokenMmas][2]) {
                const int weight_row = warp_row * 16 + a_rowoff;
                const int weight_col = k_step * 16 + a_coloff;
                ldmatrix_x4(
                    a[0], a[1], a[2], a[3],
                    smem_addr(&mainloop.weights[weight_row][swizzle_128(weight_row, weight_col)]));
#pragma unroll
                for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
                    const int activation_row = warp_col * kWarpColumns + token_mma * 8 + b_row;
                    const int activation_col = k_step * 16 + b_coloff;
                    ldmatrix_x2(b[token_mma][0], b[token_mma][1],
                                smem_addr(&mainloop.activations[activation_row][swizzle_128(
                                    activation_row, activation_col)]));
                }
            };

            unsigned a_fragments[2][4];
            unsigned b_fragments[2][kTokenMmas][2];
            load_fragments(0, a_fragments[0], b_fragments[0]);
#pragma unroll
            for (int k_step = 0; k_step < kBlockK / 16; ++k_step) {
                const int slot = k_step & 1;
                if (k_step + 1 < kBlockK / 16) {
                    load_fragments(k_step + 1, a_fragments[slot ^ 1], b_fragments[slot ^ 1]);
                }
#pragma unroll
                for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
                    mma_bf16(accumulators[token_mma][0], accumulators[token_mma][1],
                             accumulators[token_mma][2], accumulators[token_mma][3],
                             a_fragments[slot][0], a_fragments[slot][1], a_fragments[slot][2],
                             a_fragments[slot][3], b_fragments[slot][token_mma][0],
                             b_fragments[slot][token_mma][1]);
                }
            }

            if (next < kKTiles) {
                __syncthreads();
                stage_activation(next);
                cp_commit();
            }
        }

        __syncthreads();
        auto& scores         = reusable.reduction.scores;
        const int local_row0 = warp_row * 16 + gid;
        const int local_row1 = local_row0 + 8;
        const float scale0   = __bfloat162float(row_scales[row_begin + local_row0]);
        const float scale1   = __bfloat162float(row_scales[row_begin + local_row1]);
#pragma unroll
        for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
            const int column0 = warp_col * kWarpColumns + token_mma * 8 + 2 * lid;
            if (column0 < TileColumns) {
                scores[column0][local_row0] = accumulators[token_mma][0] * scale0;
                scores[column0][local_row1] = accumulators[token_mma][2] * scale1;
            }
            if (column0 + 1 < TileColumns) {
                scores[column0 + 1][local_row0] = accumulators[token_mma][1] * scale0;
                scores[column0 + 1][local_row1] = accumulators[token_mma][3] * scale1;
            }
        }
    }
    __syncthreads();

    const int reducer_warp = tid >> 5;
    const int reducer_lane = tid & 31;
    for (int column = reducer_warp; column < live_columns; column += kWarps) {
        std::uint64_t keys[kSortItems] = {};
#pragma unroll
        for (int item = 0; item < 2; ++item) {
            const int local_row = reducer_lane * 2 + item;
            const int row       = row_begin + local_row;
            if (row < valid_rows) {
                keys[item] = score_id_order_key(reusable.reduction.scores[column][local_row], row);
            }
        }
        M64WarpSort(reusable.reduction.sort[reducer_warp]).Sort(keys, ScoreIdOrderGreater{});
#pragma unroll
        for (int item = 0; item < kSortItems; ++item) {
            const int rank = reducer_lane * kSortItems + item;
            if (rank < kLinearTopK) {
                if (column < live_columns) {
                    const auto dst =
                        (static_cast<std::int64_t>(column_begin + column) * producer_groups +
                         blockIdx.x) *
                            kLinearTopK +
                        rank;
                    partial_keys[dst] = keys[item];
                }
            }
        }
    }
    __syncthreads();
#else
    (void)hidden;
    (void)weight_codes;
    (void)row_scales;
    (void)valid_rows;
    (void)partial_keys;
    (void)producer_groups;
    (void)columns;
#endif
}

template <int TileColumns, int kBlockK = 128>
__global__
__launch_bounds__(M64Sm80Schedule<TileColumns, kBlockK>::kThreads,
                  resident_ctas_bound(M64Sm80Schedule<TileColumns, kBlockK>::kThreads, 2)) void
fp8_m64_linear_topk_sm80_kernel(
    const __nv_bfloat16* __restrict__ hidden, const std::uint8_t* __restrict__ weight_codes,
    const __nv_bfloat16* __restrict__ row_scales, std::int32_t valid_rows,
    std::uint64_t* __restrict__ partial_keys, std::int32_t producer_groups, std::int32_t columns) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int kKTiles       = kLinearTopKHidden / kBlockK;
    constexpr int kBlockRows    = 64;
    constexpr int kSortItems    = 2;
    constexpr int kWarps        = M64Sm80Schedule<TileColumns, kBlockK>::kWarps;
    constexpr int kThreads      = M64Sm80Schedule<TileColumns, kBlockK>::kThreads;
    constexpr int kColumnWarps  = M64Sm80Schedule<TileColumns, kBlockK>::kColumnWarps;
    constexpr int kBlockColumns = Fp8M64Sm80MainloopStorage<TileColumns, kBlockK>::kBlockColumns;
    constexpr int kStages       = Fp8M64Sm80MainloopStorage<TileColumns, kBlockK>::kStages;
    constexpr int kWarpColumns  = kBlockColumns / kColumnWarps;
    constexpr int kTokenMmas    = kWarpColumns / 8;
    static_assert(TileColumns % 8 == 0 && TileColumns <= 128);
    extern __shared__ __align__(16) unsigned char shared_bytes[];
    auto& reusable =
        *reinterpret_cast<Fp8M64Sm80ReusableStorage<TileColumns, kBlockK>*>(shared_bytes);
    const int column_begin = static_cast<int>(blockIdx.y) * TileColumns;
    const int live_columns = min(TileColumns, columns - column_begin);
    hidden += static_cast<std::int64_t>(column_begin) * kLinearTopKHidden;

    auto& mainloop = reusable.mainloop;

    const int tid      = static_cast<int>(threadIdx.x);
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int warp_row = warp / kColumnWarps;
    const int warp_col = warp - warp_row * kColumnWarps;
    const int gid      = lane >> 2;
    const int lid      = lane & 3;
    const int b_row    = lane & 7;
    const int b_coloff = ((lane >> 3) & 1) << 3;
    const int b4_row   = (lane & 7) + ((lane >> 4) << 3);
    const int a_row0   = warp_row * 16 + gid;
    const int a_row1   = a_row0 + 8;

    const int row_begin = static_cast<int>(blockIdx.x) * kRowsPerProducer;
    {
        float accumulators[kTokenMmas][4] = {};

        const auto stage_tile = [&](int k_tile, int stage) {
            const int k_begin       = k_tile * kBlockK;
            constexpr int kActItems = kBlockColumns * (kBlockK / 8);
            for (int item = tid; item < kActItems; item += kThreads) {
                const int column  = item / (kBlockK / 8);
                const int k8      = item - column * (kBlockK / 8);
                auto* destination =
                    &mainloop.activations[stage][column][swizzle_128(column, k8 * 8)];
                if (column < live_columns) {
                    cp_async<16, Cache::ca>(destination, hidden +
                                                             static_cast<std::int64_t>(column) *
                                                                 kLinearTopKHidden +
                                                             k_begin + k8 * 8);
                } else {
                    cp_async_zfill<16, Cache::ca>(destination, hidden + k_begin + k8 * 8, 0);
                }
            }
            constexpr int kCodeChunks  = kBlockRows * (kBlockK / 16);
            constexpr int kCodeSwzMask = (kBlockK / 16) - 1;
            for (int item = tid; item < kCodeChunks; item += kThreads) {
                const int local_row      = item / (kBlockK / 16);
                const int chunk          = item - local_row * (kBlockK / 16);
                const int swizzled_chunk = chunk ^ (local_row & kCodeSwzMask);
                cp_async<16, Cache::cg>(&mainloop.codes[stage][local_row][swizzled_chunk * 16],
                                        weight_codes +
                                            static_cast<std::int64_t>(row_begin + local_row) *
                                                kLinearTopKHidden +
                                            k_begin + chunk * 16);
            }
        };

        const auto load_fragments = [&](int stage, int k_step, unsigned(&a)[4],
                                        unsigned(&b)[kTokenMmas][2]) {
            constexpr int kCodeSwzMask = (kBlockK / 16) - 1;
            const int col0             = k_step * 16 + lid * 2;
            const int col1             = col0 + 8;
            const int chunk0           = col0 >> 4;
            const int off0             = (chunk0 ^ (a_row0 & kCodeSwzMask)) * 16 + (col0 & 15);
            const int off1             = (chunk0 ^ (a_row1 & kCodeSwzMask)) * 16 + (col0 & 15);
            const int off2             = (chunk0 ^ (a_row0 & kCodeSwzMask)) * 16 + (col1 & 15);
            const int off3             = (chunk0 ^ (a_row1 & kCodeSwzMask)) * 16 + (col1 & 15);
            a[0] = fp8_e4m3x2_to_bf16x2_units_bits(
                *reinterpret_cast<const std::uint16_t*>(&mainloop.codes[stage][a_row0][off0]));
            a[1] = fp8_e4m3x2_to_bf16x2_units_bits(
                *reinterpret_cast<const std::uint16_t*>(&mainloop.codes[stage][a_row1][off1]));
            a[2] = fp8_e4m3x2_to_bf16x2_units_bits(
                *reinterpret_cast<const std::uint16_t*>(&mainloop.codes[stage][a_row0][off2]));
            a[3] = fp8_e4m3x2_to_bf16x2_units_bits(
                *reinterpret_cast<const std::uint16_t*>(&mainloop.codes[stage][a_row1][off3]));

            const int activation_col = k_step * 16 + b_coloff;
#pragma unroll
            for (int token_mma = 0; token_mma + 1 < kTokenMmas; token_mma += 2) {
                const int activation_row = warp_col * kWarpColumns + token_mma * 8 + b4_row;
                ldmatrix_x4(b[token_mma][0], b[token_mma][1], b[token_mma + 1][0],
                            b[token_mma + 1][1],
                            smem_addr(&mainloop.activations[stage][activation_row][swizzle_128(
                                activation_row, activation_col)]));
            }
            if constexpr ((kTokenMmas & 1) != 0) {
                constexpr int token_mma  = kTokenMmas - 1;
                const int activation_row = warp_col * kWarpColumns + token_mma * 8 + b_row;
                ldmatrix_x2(b[token_mma][0], b[token_mma][1],
                            smem_addr(&mainloop.activations[stage][activation_row][swizzle_128(
                                activation_row, activation_col)]));
            }
        };

        stage_tile(0, 0);
        cp_commit();

#pragma unroll 1
        for (int k_tile = 0; k_tile < kKTiles; ++k_tile) {
            const int cur  = (kStages == 2) ? (k_tile & 1) : 0;
            const int next = k_tile + 1;
            cp_wait<0>();
            __syncthreads();

            if constexpr (kStages == 2) {
                if (next < kKTiles) {
                    stage_tile(next, cur ^ 1);
                    cp_commit();
                }
            }

            unsigned a_fragments[2][4];
            unsigned b_fragments[2][kTokenMmas][2];
            load_fragments(cur, 0, a_fragments[0], b_fragments[0]);
#pragma unroll
            for (int k_step = 0; k_step < kBlockK / 16; ++k_step) {
                const int slot = k_step & 1;
                if (k_step + 1 < kBlockK / 16) {
                    load_fragments(cur, k_step + 1, a_fragments[slot ^ 1], b_fragments[slot ^ 1]);
                }
#pragma unroll
                for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
                    mma_bf16(accumulators[token_mma][0], accumulators[token_mma][1],
                             accumulators[token_mma][2], accumulators[token_mma][3],
                             a_fragments[slot][0], a_fragments[slot][1], a_fragments[slot][2],
                             a_fragments[slot][3], b_fragments[slot][token_mma][0],
                             b_fragments[slot][token_mma][1]);
                }
            }

            if constexpr (kStages == 1) {
                if (next < kKTiles) {
                    __syncthreads();
                    stage_tile(next, 0);
                    cp_commit();
                }
            }
        }

        __syncthreads();
        auto& scores         = reusable.reduction.scores;
        const int local_row0 = warp_row * 16 + gid;
        const int local_row1 = local_row0 + 8;
        const float scale0 = __bfloat162float(row_scales[row_begin + local_row0]) * kFp8A16UnitScale;
        const float scale1 = __bfloat162float(row_scales[row_begin + local_row1]) * kFp8A16UnitScale;
#pragma unroll
        for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
            const int column0 = warp_col * kWarpColumns + token_mma * 8 + 2 * lid;
            if (column0 < TileColumns) {
                scores[column0][local_row0] = accumulators[token_mma][0] * scale0;
                scores[column0][local_row1] = accumulators[token_mma][2] * scale1;
            }
            if (column0 + 1 < TileColumns) {
                scores[column0 + 1][local_row0] = accumulators[token_mma][1] * scale0;
                scores[column0 + 1][local_row1] = accumulators[token_mma][3] * scale1;
            }
        }
    }
    __syncthreads();

    const int reducer_warp = tid >> 5;
    const int reducer_lane = tid & 31;
    for (int column = reducer_warp; column < live_columns; column += kWarps) {
        std::uint64_t keys[kSortItems] = {};
#pragma unroll
        for (int item = 0; item < 2; ++item) {
            const int local_row = reducer_lane * 2 + item;
            const int row       = row_begin + local_row;
            if (row < valid_rows) {
                keys[item] = score_id_order_key(reusable.reduction.scores[column][local_row], row);
            }
        }
        warp_sort_64_desc<(kThreads <= 256)>(keys, reducer_lane);
#pragma unroll
        for (int item = 0; item < kSortItems; ++item) {
            const int rank = reducer_lane * kSortItems + item;
            if (rank < kLinearTopK) {
                if (column < live_columns) {
                    const auto dst =
                        (static_cast<std::int64_t>(column_begin + column) * producer_groups +
                         blockIdx.x) *
                            kLinearTopK +
                        rank;
                    partial_keys[dst] = keys[item];
                }
            }
        }
    }
    __syncthreads();
#else
    (void)hidden;
    (void)weight_codes;
    (void)row_scales;
    (void)valid_rows;
    (void)partial_keys;
    (void)producer_groups;
    (void)columns;
#endif
}

template <int TileColumns, int kBlockK = 128>
void launch_tile(const Tensor& hidden, const Weight& head, std::int32_t valid_rows,
                 const LinearTopKWorkspace& workspace, cudaStream_t stream) {
    if constexpr (kBuildAmpere || kBuildBlackwell) {
        const DeviceTier tier = current_device_tier();
        if (tier == DeviceTier::Ampere || tier == DeviceTier::Blackwell) {
            constexpr int shared_bytes = sizeof(Fp8M64Sm80ReusableStorage<TileColumns, kBlockK>);
            if constexpr (shared_bytes > 48 * 1024) {
                CUDA_CHECK(cudaFuncSetAttribute(
                    fp8_m64_linear_topk_sm80_kernel<TileColumns, kBlockK>,
                    cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes));
            }
            fp8_m64_linear_topk_sm80_kernel<TileColumns, kBlockK>
                <<<dim3(workspace.producer_groups, div_up(hidden.ne[1], TileColumns)),
                   M64Sm80Schedule<TileColumns, kBlockK>::kThreads, shared_bytes, stream>>>(
                    static_cast<const __nv_bfloat16*>(hidden.data),
                    static_cast<const std::uint8_t*>(head.qdata),
                    static_cast<const __nv_bfloat16*>(head.scales), valid_rows,
                    static_cast<std::uint64_t*>(workspace.partial_keys.data),
                    workspace.producer_groups, hidden.ne[1]);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }
    if constexpr (kBuildPascal || kBuildVolta || kBuildTuring) {
        constexpr int shared_bytes = sizeof(Fp8M64ReusableStorage<TileColumns, kBlockK>);
        if constexpr (shared_bytes > 48 * 1024) {
            CUDA_CHECK(cudaFuncSetAttribute(
                fp8_m64_linear_topk_kernel<TileColumns, kBlockK>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes));
        }
        fp8_m64_linear_topk_kernel<TileColumns, kBlockK>
            <<<dim3(workspace.producer_groups, div_up(hidden.ne[1], TileColumns)),
               M64Schedule<TileColumns, kBlockK>::kThreads, shared_bytes, stream>>>(
                static_cast<const __nv_bfloat16*>(hidden.data),
                static_cast<const std::uint8_t*>(head.qdata),
                static_cast<const __nv_bfloat16*>(head.scales), valid_rows,
                static_cast<std::uint64_t*>(workspace.partial_keys.data), workspace.producer_groups,
                hidden.ne[1]);
        CUDA_CHECK(cudaGetLastError());
    }
}

} // namespace

void linear_topk_fp8_m64_launch(const Tensor& hidden, const Weight& head, std::int32_t valid_rows,
                                const LinearTopKWorkspace& workspace, cudaStream_t stream) {
    if (workspace.tile_columns == 96 && workspace.block_k == 64)
        return launch_tile<96, 64>(hidden, head, valid_rows, workspace, stream);
    switch (workspace.tile_columns) {
    case 32:
        return launch_tile<32, 128>(hidden, head, valid_rows, workspace, stream);
    case 40:
        return launch_tile<40, 128>(hidden, head, valid_rows, workspace, stream);
    case 48:
        return launch_tile<48, 128>(hidden, head, valid_rows, workspace, stream);
    case 64:
        return launch_tile<64, 128>(hidden, head, valid_rows, workspace, stream);
    case 80:
        return launch_tile<80, 128>(hidden, head, valid_rows, workspace, stream);
    case 112:
        return launch_tile<112, 64>(hidden, head, valid_rows, workspace, stream);
    case 96:
        return launch_tile<96, 128>(hidden, head, valid_rows, workspace, stream);
    case 120:
        return launch_tile<120, 64>(hidden, head, valid_rows, workspace, stream);
    case 128:
        return launch_tile<128, 64>(hidden, head, valid_rows, workspace, stream);
    }
    throw std::invalid_argument("invalid linear_topk MMA tile");
}
} // namespace ninfer::ops::detail
