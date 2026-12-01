#pragma once

// The matrix kernel's activation of a MoE call (quantize_moe_matrix_activation): ggml's q8_1
// numbers of each column in blocks of 128 values, with the scales and sums of the weight type's
// schedule (matrix_activation_layout), or on a device that runs sm_70 code the FP16 plane with a
// power-of-two factor per column. ggml_bridge.cu's quantizers and the model kernels that compute a
// MoE call's middle values and quantize them in the same pass (quantize_moe_glu_activation) share
// it, so their bytes are the same. Free of the ggml headers, which no NInfer translation unit may
// see.

#include "ggml_bridge.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops::gguf {

namespace matrix_detail {

// ggml's block_q8_1_mmq: four 4-byte words of scales and sums (d4, ds4 or d2s6 by the schedule),
// then 128 int8 values.
struct Block {
    std::uint32_t meta[4];
    std::int8_t qs[128];
};
static_assert(sizeof(Block) == 144);

// ggml's mmq_q8_1_ds_layout, the values matrix_activation_layout() returns.
inline constexpr int kD4 = 0, kDS4 = 1, kD2S6 = 2;
inline constexpr int kQuantizeThreads = 128;
inline constexpr int kSm70Threads     = 256;

// Values i0 .. i0 + 3 of column `column` into the activation; every lane of the warp takes part.
template <int Layout>
__device__ __forceinline__ void quantize_values(float4 xi, std::int64_t i0, int column,
                                                Block* __restrict__ y, int columns) {
    constexpr int vals_per_scale = Layout == kD2S6 ? 64 : 32;
    constexpr int vals_per_sum   = Layout == kD2S6 ? 16 : 32;

    const std::int64_t k_block = i0 / 128;
    const std::int64_t iqs     = i0 % 128;

    float amax = fabsf(xi.x);
    amax       = fmaxf(amax, fabsf(xi.y));
    amax       = fmaxf(amax, fabsf(xi.z));
    amax       = fmaxf(amax, fabsf(xi.w));
#pragma unroll
    for (int offset = vals_per_scale / 8; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, offset, 32));
    }
    float sum = 0.0f;
    if (Layout != kD4) {
        sum = xi.x + xi.y + xi.z + xi.w;
#pragma unroll
        for (int offset = vals_per_sum / 8; offset > 0; offset >>= 1) {
            sum += __shfl_xor_sync(0xFFFFFFFF, sum, offset, 32);
        }
    }
    const float d_inv = 127.0f / amax;
    char4 q;
    q.x           = roundf(xi.x * d_inv);
    q.y           = roundf(xi.y * d_inv);
    q.z           = roundf(xi.z * d_inv);
    q.w           = roundf(xi.w * d_inv);
    const float d = 1.0f / d_inv;

    Block& b = y[k_block * columns + column];
    reinterpret_cast<char4*>(b.qs)[iqs / 4] = q;
    if (Layout == kD2S6) {
        if (iqs % 16 == 0 && iqs < 96) {
            auto* d2s6         = reinterpret_cast<__half*>(b.meta);
            d2s6[2 + iqs / 16] = __float2half(sum);
            if (iqs % 64 == 0) { d2s6[iqs / 64] = __float2half(d); }
        }
    } else if (iqs % 32 == 0) {
        if (Layout == kDS4) {
            reinterpret_cast<half2*>(b.meta)[iqs / 32] = make_half2(d, sum);
        } else {
            reinterpret_cast<float*>(b.meta)[iqs / 32] = d;
        }
    }
}

// Column c from act(sorted[c], i0): values i0 .. i0 + 3 of that pair's middle (i0 % 4 == 0,
// i0 + 3 < k) as the middle plane would hold them; zero from k up to k_padded, a whole number of
// 128-value blocks, so every warp of the grid is wholly in or out.
template <int Layout, class Act>
__global__ void __launch_bounds__(kQuantizeThreads)
    glu_matrix_kernel(Act act, const std::int32_t* __restrict__ sorted, Block* __restrict__ y,
                      int k, int k_padded, int columns) {
    const std::int64_t i0 = (std::int64_t(blockDim.x) * blockIdx.y + threadIdx.x) * 4;
    if (i0 >= k_padded) { return; }
    const int column = int(blockIdx.x);
    float4 xi        = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (i0 < k) { xi = act(sorted[column], int(i0)); }
    quantize_values<Layout>(xi, i0, column, y, columns);
}

// Volta's plane (ggml_bridge.cu, moe_sm70_activation_column): column c's k values computed once
// into shared memory, then 2^-e times them in FP16 and the factor 2^e, e the least non-negative
// exponent that keeps the column's largest finite magnitude below 2^15 (zero for a column with an
// infinity or NaN).
template <class Act>
__global__ void __launch_bounds__(kSm70Threads)
    glu_sm70_kernel(Act act, const std::int32_t* __restrict__ sorted, int k, int k_padded,
                    __half* __restrict__ plane, float* __restrict__ factors) {
    extern __shared__ float values[];
    __shared__ float warp_max[kSm70Threads / 32];
    const int c    = int(blockIdx.x);
    const int pair = sorted[c];
    float largest  = 0.0f;
    for (int i = 4 * int(threadIdx.x); i < k; i += 4 * kSm70Threads) {
        const float4 v = act(pair, i);
        *reinterpret_cast<float4*>(values + i) = v;
        largest = fmaxf(largest, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        if (!isfinite(v.x) || !isfinite(v.y) || !isfinite(v.z) || !isfinite(v.w)) {
            largest = INFINITY;
        }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        largest = fmaxf(largest, __shfl_xor_sync(0xFFFFFFFFu, largest, offset));
    }
    if ((threadIdx.x & 31) == 0) { warp_max[threadIdx.x / 32] = largest; }
    __syncthreads();
    largest = warp_max[0];
#pragma unroll
    for (int w = 1; w < kSm70Threads / 32; ++w) { largest = fmaxf(largest, warp_max[w]); }
    const int e      = isfinite(largest) && largest >= 32768.0f ? ilogbf(largest) - 14 : 0;
    const float down = ldexpf(1.0f, -e);
    __half2* out     = reinterpret_cast<__half2*>(plane + std::int64_t(c) * k_padded);
    for (int i = int(threadIdx.x); i < k_padded / 2; i += kSm70Threads) {
        float2 v = make_float2(0.0f, 0.0f);
        if (2 * i < k) { v = make_float2(values[2 * i], values[2 * i + 1]); }
        out[i] = __floats2half2_rn(v.x * down, v.y * down);
    }
    if (threadIdx.x == 0) { factors[c] = ldexpf(1.0f, e); }
}

} // namespace matrix_detail

// The down product's activation of a MoE call straight from the middle values, equal byte for byte
// to quantize_moe_matrix_activation(type, middle, k, routing, pairs, 1, out) over a BF16 middle
// plane whose row p holds act(p, i0) at i0 .. i0 + 3: `act` is a device functor
// float4 act(int pair, int i0) that computes the pair's middle values (each a BF16 number), so the
// plane is never written. `plan` is moe_matrix_activation(type, k) on the current device; `out`
// holds moe_matrix_activation_bytes(k, pairs).
template <class Act>
void quantize_moe_glu_activation(const MoeMatrixActivation& plan, const MoeRouting& routing,
                                 int pairs, const Act& act, void* out, cudaStream_t stream) {
    using namespace matrix_detail;
    if (routing.sorted == nullptr || pairs <= 0) {
        throw std::invalid_argument("gguf moe glu activation: invalid routing");
    }
    if (plan.sm70) {
        auto* plane = static_cast<__half*>(out);
        glu_sm70_kernel<<<pairs, kSm70Threads, std::size_t(plan.k) * sizeof(float), stream>>>(
            act, routing.sorted, plan.k, plan.k_padded, plane,
            reinterpret_cast<float*>(plane + std::size_t(pairs) * plan.k_padded));
    } else {
        const dim3 blocks(unsigned(pairs),
                          unsigned((plan.k_padded + 4 * kQuantizeThreads - 1) / (4 * kQuantizeThreads)));
        auto* y = static_cast<Block*>(out);
        switch (plan.layout) {
        case kD4:
            glu_matrix_kernel<kD4><<<blocks, kQuantizeThreads, 0, stream>>>(
                act, routing.sorted, y, plan.k, plan.k_padded, pairs);
            break;
        case kDS4:
            glu_matrix_kernel<kDS4><<<blocks, kQuantizeThreads, 0, stream>>>(
                act, routing.sorted, y, plan.k, plan.k_padded, pairs);
            break;
        default:
            glu_matrix_kernel<kD2S6><<<blocks, kQuantizeThreads, 0, stream>>>(
                act, routing.sorted, y, plan.k, plan.k_padded, pairs);
            break;
        }
    }
    if (const cudaError_t error = cudaGetLastError(); error != cudaSuccess) {
        throw std::runtime_error(std::string("gguf moe glu activation launch: ") +
                                 cudaGetErrorString(error));
    }
}

} // namespace ninfer::ops::gguf
