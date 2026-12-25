#pragma once

// ninfer::ops - normalized Sylvester Walsh-Hadamard transform of blocks of 512, 1,024 or 4,096
// values with a sign vector. The first form below takes one warp per (column, 1024-block): lane l
// holds elements 8l + j + 256r in v[r][j] (j = 0..7, r = 0..3), so every warp-wide load or store is
// 512 contiguous bytes: index bits 0..2 and 8..9 are butterflied within each lane's registers,
// bits 3..7 across lanes with shuffles. The same butterfly and sign convention as
// ops/kv_cache/hadamard_d256.cuh: the low element of a pair takes x + y, the high element x - y.

#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/warp.cuh"
#include "ops/linear/gguf/q8_1_value.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops {

inline constexpr int kHadamardTransformBlock        = 1024;
inline constexpr int kHadamardTransformLaneElements = kHadamardTransformBlock / kWarpSize;
inline constexpr int kHadamardTransformLaneVectors  = kHadamardTransformLaneElements / 8;
inline constexpr float kHadamardTransformNormalizer = 0.03125f; // 2^-5 = 1 / sqrt(1024)

// Byte offset of lane vector r inside a 1024-element block.
__device__ __forceinline__ int hadamard_lane_offset(int lane, int r) {
    return r * (kWarpSize * 8) + lane * 8;
}

__device__ __forceinline__ void hadamard_unpack8(const uint4& bits, float (&values)[8]) {
    const auto* pairs = reinterpret_cast<const __nv_bfloat162*>(&bits);
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float2 f    = __bfloat1622float2(pairs[p]);
        values[2 * p]     = f.x;
        values[2 * p + 1] = f.y;
    }
}

__device__ __forceinline__ uint4 hadamard_pack8(const float (&values)[8]) {
    uint4 bits;
    auto* pairs = reinterpret_cast<__nv_bfloat162*>(&bits);
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        pairs[p] = __floats2bfloat162_rn(values[2 * p], values[2 * p + 1]);
    }
    return bits;
}

// The ten butterfly stages over one lane's 32 elements of a 1024-block.
__device__ __forceinline__ void
hadamard_1024_butterfly(float (&v)[kHadamardTransformLaneVectors][8], int lane) {
    // Index bits 0..2 live in j.
#pragma unroll
    for (int stride = 1; stride < 8; stride <<= 1) {
#pragma unroll
        for (int r = 0; r < kHadamardTransformLaneVectors; ++r) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                if ((j & stride) == 0) {
                    const float low  = v[r][j];
                    const float high = v[r][j + stride];
                    v[r][j]          = __fadd_rn(low, high);
                    v[r][j + stride] = __fsub_rn(low, high);
                }
            }
        }
    }
    // Index bits 3..7 live in the lane id: partner lanes differ in one bit.
#pragma unroll
    for (int stride = 1; stride < kWarpSize; stride <<= 1) {
#pragma unroll
        for (int r = 0; r < kHadamardTransformLaneVectors; ++r) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float peer = __shfl_xor_sync(kFullWarpMask, v[r][j], stride);
                v[r][j] =
                    (lane & stride) == 0 ? __fadd_rn(v[r][j], peer) : __fsub_rn(peer, v[r][j]);
            }
        }
    }
    // Index bits 8..9 live in r.
#pragma unroll
    for (int stride = 1; stride < kHadamardTransformLaneVectors; stride <<= 1) {
#pragma unroll
        for (int r = 0; r < kHadamardTransformLaneVectors; ++r) {
            if ((r & stride) == 0) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float low  = v[r][j];
                    const float high = v[r + stride][j];
                    v[r][j]          = __fadd_rn(low, high);
                    v[r + stride][j] = __fsub_rn(low, high);
                }
            }
        }
    }
}

// 256 values a warp. A CTA of kWarps warps transforms one unit of kValues consecutive values of a
// column: a block of 1,024 or 4,096, or two blocks of 512, of which a column of an odd number of
// them leaves one in its last unit.
template <int Block>
struct HadamardUnit {
    static_assert(Block == 512 || Block == 1024 || Block == 4096);
    static constexpr int kValues       = Block < 1024 ? 1024 : Block;
    static constexpr int kWarps        = kValues / (kWarpSize * 8);
    static constexpr float kNormalizer = Block == 512    ? 0.04419417382415922f
                                         : Block == 1024 ? kHadamardTransformNormalizer
                                                         : 0.015625f; // 1 / sqrt(Block)

    // Units in a column of `width` values, and the 256-value quarters that the unit at `base` has.
    __host__ __device__ static constexpr int count(int width) {
        return (width + kValues - 1) / kValues;
    }

    __host__ __device__ static constexpr int quarters(int width, int base) {
        return Block == 512 && width - base < kValues ? 2 : kWarps;
    }
};

inline constexpr int kHadamardQuarterWarps = HadamardUnit<1024>::kWarps;

template <int Block>
struct alignas(16) HadamardUnitShared {
    float v[HadamardUnit<Block>::kWarps][kWarpSize * 8];
};

using HadamardQuarterShared = HadamardUnitShared<1024>;

// v times the signs of one warp's 256 elements.
__device__ __forceinline__ void
hadamard_apply_signs(float (&v)[8], const __nv_bfloat16* __restrict__ signs, int lane) {
    float s[8];
    hadamard_unpack8(load_vec<uint4>(signs + lane * 8), s);
#pragma unroll
    for (int j = 0; j < 8; ++j) { v[j] *= s[j]; }
}

// Index bits 0..7 of one warp's 256 elements.
__device__ __forceinline__ void hadamard_quarter_low_bits(float (&v)[8], int lane) {
#pragma unroll
    for (int stride = 1; stride < 8; stride <<= 1) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if ((j & stride) == 0) {
                const float low  = v[j];
                const float high = v[j + stride];
                v[j]             = __fadd_rn(low, high);
                v[j + stride]    = __fsub_rn(low, high);
            }
        }
    }
#pragma unroll
    for (int stride = 1; stride < kWarpSize; stride <<= 1) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float peer = __shfl_xor_sync(kFullWarpMask, v[j], stride);
            v[j]             = (lane & stride) == 0 ? __fadd_rn(v[j], peer) : __fsub_rn(peer, v[j]);
        }
    }
}

// The butterflies of strides 1 .. Quarters / 2 over the first index of t.
template <int Quarters>
__device__ __forceinline__ void hadamard_quarter_high_bits(float (&t)[4][2]) {
#pragma unroll
    for (int stride = 1; stride < Quarters; stride <<= 1) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            if ((r & stride) == 0) {
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    const float low  = t[r][k];
                    const float high = t[r + stride][k];
                    t[r][k]          = __fadd_rn(low, high);
                    t[r + stride][k] = __fsub_rn(low, high);
                }
            }
        }
    }
}

// The transform of one unit held by HadamardUnit<Block>::kWarps warps (v = the warp's 256
// BF16-rounded inputs, unit_signs/out_unit at the unit's start), `barrier` synchronising those
// warps: the signs, the butterfly stages, the normalisation and the store. Warp w holds the
// elements 256w + 8l + j (the r = w vector of the one-warp layout) and runs index bits 0..7 in the
// order of hadamard_1024_butterfly; the bits above cross the warps through shared memory, where a
// warp takes elements 64q + 2l + k of four quarters: of quarters 0..3 in a unit of 1,024 values
// (warp q), and in one of 4,096 of quarters 4g..4g + 3 for bits 8..9, then g, g + 4, g + 8, g + 12
// for bits 10..11 (warp 4g + q). At 1,024 each element sees the one-warp transform's operations in
// the same order, so the result is bitwise the same, with a quarter of the per-warp work.
//
// SignsAfter (the inverse form) multiplies the signs into the result instead of the input.
// Quantize also writes the stored unit into q8 as values first.. of column `column`: each warp
// stores 32 consecutive pairs of every 256-value quarter, so each half of it holds one 32-value
// block (gguf::quantize_q8_1_pair). `quarters` is HadamardUnit::quarters of the unit: where only
// two exist, warps 2 and 3 are given the values of warps 0 and 1 and repeat their stores.
template <bool Quantize, int Block = 1024, bool SignsAfter = false, class Barrier>
__device__ __forceinline__ void
hadamard_unit_store(float (&v)[8], const __nv_bfloat16* __restrict__ unit_signs,
                    __nv_bfloat16* __restrict__ out_unit, HadamardUnitShared<Block>& shared,
                    int warp, int lane, Barrier barrier, const gguf::Q8Sink& q8, int column,
                    int first, int quarters = HadamardUnit<Block>::kWarps) {
    constexpr int kQuarter = kWarpSize * 8;
    constexpr bool kWide   = HadamardUnit<Block>::kWarps > 4;
    if constexpr (!SignsAfter) {
        hadamard_apply_signs(v, unit_signs + (warp & (quarters - 1)) * kQuarter, lane);
    }
    hadamard_quarter_low_bits(v, lane);
    *reinterpret_cast<float4*>(&shared.v[warp][lane * 8])     = make_float4(v[0], v[1], v[2], v[3]);
    *reinterpret_cast<float4*>(&shared.v[warp][lane * 8 + 4]) = make_float4(v[4], v[5], v[6], v[7]);
    barrier();
    const int group = kWide ? warp / 4 : 0;
    const int e     = 64 * (kWide ? warp % 4 : warp) + 2 * lane;
    float t[4][2];
    const auto load = [&](int begin, int step) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float2 pair = *reinterpret_cast<const float2*>(&shared.v[begin + r * step][e]);
            t[r][0]           = pair.x;
            t[r][1]           = pair.y;
        }
    };
    load(4 * group, 1);
    if constexpr (kWide) {
        hadamard_quarter_high_bits<4>(t);
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            *reinterpret_cast<float2*>(&shared.v[4 * group + r][e]) = make_float2(t[r][0], t[r][1]);
        }
        barrier();
        load(group, 4);
    }
    barrier();
    hadamard_quarter_high_bits<kWide ? 4 : Block / kQuarter>(t);
    float2 stored[4];
    int at[4];
    int columns[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int offset = (kWide ? group + 4 * r : r & (quarters - 1)) * kQuarter + e;
        float2 value     = make_float2(__fmul_rn(t[r][0], HadamardUnit<Block>::kNormalizer),
                                       __fmul_rn(t[r][1], HadamardUnit<Block>::kNormalizer));
        if constexpr (SignsAfter) {
            const float2 s =
                __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(unit_signs + offset));
            value.x *= s.x;
            value.y *= s.y;
        }
        const __nv_bfloat162 packed = __floats2bfloat162_rn(value.x, value.y);
        *reinterpret_cast<__nv_bfloat162*>(out_unit + offset) = packed;
        stored[r]  = __bfloat1622float2(packed);
        at[r]                                                 = first + offset;
        columns[r] = column;
    }
    if constexpr (Quantize) { q8.pairs(stored, at, columns); }
}

// One CTA per (column, unit): the transform of blocks the one-warp kernel does not take, and with
// Quantize of every block, whose q8_1 activation it writes beside out. out may
// alias x exactly: every warp reads its quarter before the first barrier, and stores come after it.
template <int Block, bool SignsAfter, bool Quantize>
__launch_bounds__(HadamardUnit<Block>::kWarps* kWarpSize) __global__
    void hadamard_transform_unit_kernel(const __nv_bfloat16* x,
                                        const __nv_bfloat16* __restrict__ signs, __nv_bfloat16* out,
                                        std::int64_t items, std::int32_t width, gguf::Q8Sink q8) {
    using Unit = HadamardUnit<Block>;
    __shared__ HadamardUnitShared<Block> shared;
    const int lane          = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
    const int warp          = static_cast<int>(threadIdx.x) / kWarpSize;
    const std::int64_t item = static_cast<std::int64_t>(blockIdx.x);
    if (item >= items) { return; }
    const std::int64_t column = item / Unit::count(width);
    const int base           = static_cast<int>(item - column * Unit::count(width)) * Unit::kValues;
    const int quarters       = Unit::quarters(width, base);
    const std::int64_t begin = column * width + base;
    float v[8];
    hadamard_unpack8(*reinterpret_cast<const uint4*>(
                         x + begin + (warp & (quarters - 1)) * kWarpSize * 8 + lane * 8),
                     v);
    hadamard_unit_store<Quantize, Block, SignsAfter>(
        v, signs + base, out + begin, shared, warp, lane, [] { __syncthreads(); }, q8,
        static_cast<int>(column), base, quarters);
}

template <bool SignsAfter, int WarpsPerCta>
__launch_bounds__(WarpsPerCta* kWarpSize) __global__
    void hadamard_transform_1024_kernel(const __nv_bfloat16* __restrict__ x,
                                        const __nv_bfloat16* __restrict__ signs, __nv_bfloat16* out,
                                        std::int64_t items, std::int32_t blocks_per_column) {
    const int lane          = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
    const int warp          = static_cast<int>(threadIdx.x) / kWarpSize;
    const std::int64_t item = static_cast<std::int64_t>(blockIdx.x) * WarpsPerCta + warp;
    if (item >= items) { return; }
    const std::int64_t column = item / blocks_per_column;
    const int block           = static_cast<int>(item - column * blocks_per_column);
    const std::int64_t base =
        column * static_cast<std::int64_t>(blocks_per_column) * kHadamardTransformBlock +
        static_cast<std::int64_t>(block) * kHadamardTransformBlock;
    const __nv_bfloat16* block_signs =
        signs + static_cast<std::int64_t>(block) * kHadamardTransformBlock;

    float v[kHadamardTransformLaneVectors][8];
    float s[kHadamardTransformLaneVectors][8];
#pragma unroll
    for (int r = 0; r < kHadamardTransformLaneVectors; ++r) {
        const int offset = hadamard_lane_offset(lane, r);
        hadamard_unpack8(load_vec<uint4>(x + base + offset), v[r]);
        hadamard_unpack8(load_vec<uint4>(block_signs + offset), s[r]);
        if constexpr (!SignsAfter) {
#pragma unroll
            for (int j = 0; j < 8; ++j) { v[r][j] *= s[r][j]; }
        }
    }

    hadamard_1024_butterfly(v, lane);

#pragma unroll
    for (int r = 0; r < kHadamardTransformLaneVectors; ++r) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float value = __fmul_rn(v[r][j], kHadamardTransformNormalizer);
            if constexpr (SignsAfter) { value *= s[r][j]; }
            v[r][j] = value;
        }
        store_vec(out + base + hadamard_lane_offset(lane, r), hadamard_pack8(v[r]));
    }
}

} // namespace ninfer::ops
