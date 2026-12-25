#include "ops/moe_experts/expert_rotation.h"

#include "core/device_launch.h"

#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

constexpr int kThreads = 256;

// A warp a block, a lane Block / 32 consecutive values: the first stages stay in the lane, the
// others exchange with the lane as many lanes away as the distance holds lanes' values.
template <int Block, bool Quantize>
__global__ void rotate_kernel(const __nv_bfloat16* __restrict__ in, const float* __restrict__ signs,
                              int blocks_per_column, std::int64_t blocks, __nv_bfloat16* out,
                              RotatedQ8 q8) {
    constexpr int kPerLane   = Block / 32;
    constexpr float kFactor  = kRotationFactor<Block>;
    const std::int64_t block = std::int64_t(blockIdx.x) * (kThreads / 32) + threadIdx.x / 32;
    if (block >= blocks) { return; }
    const int lane        = threadIdx.x % 32;
    const std::int64_t at = block * Block + lane * kPerLane;
    const float* s        = signs + (block % blocks_per_column) * Block + lane * kPerLane;
    float v[kPerLane];
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) { v[i] = __bfloat162float(in[at + i]) * s[i]; }
#pragma unroll
    for (int half = 1; half < kPerLane; half *= 2) {
#pragma unroll
        for (int i = 0; i < kPerLane; ++i) {
            if ((i & half) != 0) { continue; }
            const float a = v[i], b = v[i + half];
            v[i]        = a + b;
            v[i + half] = a - b;
        }
    }
#pragma unroll
    for (int step = 1; step < 32; step *= 2) {
#pragma unroll
        for (int i = 0; i < kPerLane; ++i) {
            const float other = __shfl_xor_sync(0xffffffffU, v[i], step);
            v[i]              = (lane & step) != 0 ? other - v[i] : v[i] + other;
        }
    }
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) {
        const __nv_bfloat16 stored = __float2bfloat16(v[i] * kFactor);
        out[at + i]                = stored;
        v[i]                       = __bfloat162float(stored);
        amax                       = fmaxf(amax, fabsf(v[i]));
    }
    if constexpr (Quantize) {
        // 32 / kPerLane lanes hold a 32-value group. Its sum is the warp butterfly's of
        // quantize_vector_kernel (offsets 16, 8, 4, 2, 1 over the values): the first ones pair
        // lanes.
        constexpr int kGroup = 32 / kPerLane;
        float t[kPerLane];
#pragma unroll
        for (int i = 0; i < kPerLane; ++i) { t[i] = v[i]; }
#pragma unroll
        for (int step = kGroup / 2; step > 0; step /= 2) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, step));
#pragma unroll
            for (int i = 0; i < kPerLane; ++i) { t[i] += __shfl_xor_sync(0xffffffffU, t[i], step); }
        }
#pragma unroll
        for (int half = kPerLane / 2; half > 0; half /= 2) {
#pragma unroll
            for (int i = 0; i < half; ++i) { t[i] += t[i + half]; }
        }
        const float sum = t[0];
        const float d   = amax / 127.0f;
        std::uint32_t word[kPerLane / 4];
        int total = 0;
#pragma unroll
        for (int i = 0; i < kPerLane / 4; ++i) { word[i] = 0; }
#pragma unroll
        for (int i = 0; i < kPerLane; ++i) {
            const auto code = amax == 0.0f ? std::int8_t(0) : static_cast<std::int8_t>(roundf(v[i] / d));
            word[i / 4] |= std::uint32_t(std::uint8_t(code)) << (8 * (i % 4));
            total += code;
        }
#pragma unroll
        for (int step = kGroup / 2; step > 0; step /= 2) {
            total += __shfl_xor_sync(0xffffffffU, total, step);
        }
#pragma unroll
        for (int i = 0; i < kPerLane / 4; ++i) {
            reinterpret_cast<std::uint32_t*>(q8.qs + at)[i] = word[i];
        }
        if (lane % kGroup == 0) {
            q8.ds[at / 32]   = make_half2(d, sum);
            q8.qsum[at / 32] = total;
        }
    }
}

template <int Block, bool Quantize>
void launch_block(const __nv_bfloat16* in, const float* signs, int k, std::int64_t columns,
                  __nv_bfloat16* out, const RotatedQ8& q8, cudaStream_t stream) {
    if (in == nullptr || signs == nullptr || out == nullptr || k <= 0 || k % Block != 0 ||
        columns <= 0 ||
        (Quantize && (q8.qs == nullptr || q8.ds == nullptr || q8.qsum == nullptr))) {
        throw std::invalid_argument("expert rotation: K must be whole blocks");
    }
    const std::int64_t blocks = columns * (k / Block);
    const auto grid = static_cast<unsigned>((blocks + kThreads / 32 - 1) / (kThreads / 32));
    rotate_kernel<Block, Quantize>
        <<<grid, kThreads, 0, stream>>>(in, signs, k / Block, blocks, out, q8);
    CUDA_CHECK(cudaGetLastError());
}

template <bool Quantize>
void launch(const __nv_bfloat16* in, const float* signs, int block, int k, std::int64_t columns,
            __nv_bfloat16* out, const RotatedQ8& q8, cudaStream_t stream) {
    switch (block) {
    case 128:
        return launch_block<128, Quantize>(in, signs, k, columns, out, q8, stream);
    case 512:
        return launch_block<512, Quantize>(in, signs, k, columns, out, q8, stream);
    default:
        throw std::invalid_argument("expert rotation: blocks hold 128 or 512 values");
    }
}

} // namespace

void rotate_columns(const __nv_bfloat16* in, const float* signs, int block, int k,
                    std::int64_t columns, __nv_bfloat16* out, cudaStream_t stream) {
    launch<false>(in, signs, block, k, columns, out, {}, stream);
}

void rotate_quantize_columns(const __nv_bfloat16* in, const float* signs, int block, int k,
                             std::int64_t columns, __nv_bfloat16* out, const RotatedQ8& q8,
                             cudaStream_t stream) {
    launch<true>(in, signs, block, k, columns, out, q8, stream);
}

} // namespace ninfer::ops::detail
