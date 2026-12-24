#include "ops/moe_experts/expert_rotation.h"

#include "core/device_launch.h"

#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

constexpr int kThreads = 256;
constexpr int kPerLane = kRotationBlock / 32;

// A warp a 128-value block, a lane four consecutive values: the first two stages stay in the lane,
// the others exchange with the lane a quarter of the distance away.
template <bool Quantize>
__global__ void rotate_kernel(const __nv_bfloat16* __restrict__ in, const float* __restrict__ signs,
                              int blocks_per_column, std::int64_t blocks, __nv_bfloat16* out,
                              RotatedQ8 q8) {
    const std::int64_t block = std::int64_t(blockIdx.x) * (kThreads / 32) + threadIdx.x / 32;
    if (block >= blocks) { return; }
    const int lane        = threadIdx.x % 32;
    const std::int64_t at = block * kRotationBlock + lane * kPerLane;
    const float* s = signs + (block % blocks_per_column) * kRotationBlock + lane * kPerLane;
    float v[kPerLane];
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) { v[i] = __bfloat162float(in[at + i]) * s[i]; }
    const float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];
    v[0] = a + c;
    v[1] = b + d;
    v[2] = a - c;
    v[3] = b - d;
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
        const __nv_bfloat16 stored = __float2bfloat16(v[i] * kRotationFactor);
        out[at + i]                = stored;
        v[i]                       = __bfloat162float(stored);
        amax                       = fmaxf(amax, fabsf(v[i]));
    }
    if constexpr (Quantize) {
        // Eight lanes hold a 32-value group. Its sum is the warp butterfly's of
        // quantize_vector_kernel (offsets 16, 8, 4, 2, 1 over the values): the first three pair lanes.
        float t[kPerLane];
#pragma unroll
        for (int i = 0; i < kPerLane; ++i) { t[i] = v[i]; }
#pragma unroll
        for (int step = 4; step > 0; step /= 2) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, step));
#pragma unroll
            for (int i = 0; i < kPerLane; ++i) { t[i] += __shfl_xor_sync(0xffffffffU, t[i], step); }
        }
        const float even = t[0] + t[2], odd = t[1] + t[3];
        const float sum  = even + odd;
        const float d    = amax / 127.0f;
        std::uint32_t word = 0;
        int total          = 0;
#pragma unroll
        for (int i = 0; i < kPerLane; ++i) {
            const auto code = amax == 0.0f ? std::int8_t(0) : static_cast<std::int8_t>(roundf(v[i] / d));
            word |= std::uint32_t(std::uint8_t(code)) << (8 * i);
            total += code;
        }
#pragma unroll
        for (int step = 4; step > 0; step /= 2) { total += __shfl_xor_sync(0xffffffffU, total, step); }
        *reinterpret_cast<std::uint32_t*>(q8.qs + at) = word;
        if (lane % 8 == 0) {
            q8.ds[at / 32]   = make_half2(d, sum);
            q8.qsum[at / 32] = total;
        }
    }
}

template <bool Quantize>
void launch(const __nv_bfloat16* in, const float* signs, int k, std::int64_t columns,
            __nv_bfloat16* out, const RotatedQ8& q8, cudaStream_t stream) {
    if (in == nullptr || signs == nullptr || out == nullptr || k <= 0 || k % kRotationBlock != 0 ||
        columns <= 0 || (Quantize && (q8.qs == nullptr || q8.ds == nullptr || q8.qsum == nullptr))) {
        throw std::invalid_argument("expert rotation: K must be whole blocks of 128 values");
    }
    const std::int64_t blocks = columns * (k / kRotationBlock);
    const auto grid = static_cast<unsigned>((blocks + kThreads / 32 - 1) / (kThreads / 32));
    rotate_kernel<Quantize><<<grid, kThreads, 0, stream>>>(in, signs, k / kRotationBlock, blocks, out, q8);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void rotate_columns(const __nv_bfloat16* in, const float* signs, int k, std::int64_t columns,
                    __nv_bfloat16* out, cudaStream_t stream) {
    launch<false>(in, signs, k, columns, out, {}, stream);
}

void rotate_quantize_columns(const __nv_bfloat16* in, const float* signs, int k,
                             std::int64_t columns, __nv_bfloat16* out, const RotatedQ8& q8,
                             cudaStream_t stream) {
    launch<true>(in, signs, k, columns, out, q8, stream);
}

} // namespace ninfer::ops::detail
