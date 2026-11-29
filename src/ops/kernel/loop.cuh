#pragma once

// Implements: include/ninfer/ops/loop.h
// The low-rank product is a 16 x 64 output tile per block over 64-input steps, split over the
// inputs into ordered partials when the tiles alone would leave most SMs idle (decode). The
// expansion, the entry and mixer epilogues and LoopCD read each output element's rank values from
// a shared column tile.

#include "ninfer/ops/loop.h"
#include "ops/common/warp.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

inline constexpr int kLowRankRows    = 16;
inline constexpr int kLowRankColumns = 64;
inline constexpr int kLowRankInputs  = 64;
inline constexpr int kLowRankThreads = 256;
inline constexpr int kLoopMaximumRank = 128;
// Columns one expansion block keeps in shared memory.
inline constexpr int kLoopExpandColumns = 8;
inline constexpr int kLoopColumnThreads = 256;

// The value the product reads at input k of column t.
struct LowRankPlain {
    const __nv_bfloat16* x;
    std::int32_t inputs;
    __device__ __forceinline__ float operator()(std::int32_t k, std::int32_t t) const {
        return __bfloat162float(x[static_cast<std::size_t>(t) * inputs + k]);
    }
};

// One or two BF16 sources, each scaled by a per-input weight and a per-column factor: input k of
// the concatenation [first; second].
struct LowRankScaled {
    const __nv_bfloat16* first;
    const float* first_weight;
    const float* first_scale; // [T], stride `stats_stride`
    const __nv_bfloat16* second;
    const float* second_weight;
    const float* second_scale;
    std::int32_t hidden;
    std::int32_t stats_stride;
    __device__ __forceinline__ float operator()(std::int32_t k, std::int32_t t) const {
        const std::size_t column = static_cast<std::size_t>(t) * hidden;
        if (k < hidden) {
            return __bfloat162float(first[column + k]) * first_weight[k] *
                   first_scale[static_cast<std::size_t>(t) * stats_stride];
        }
        const std::int32_t j = k - hidden;
        return __bfloat162float(second[column + j]) * second_weight[j] *
               second_scale[static_cast<std::size_t>(t) * stats_stride];
    }
};

// The down matrices of one product: matrix i holds rank rows [offset[i], offset[i] + rank[i]) of
// u and the row tiles [tile[i], tile[i + 1]).
struct LowRankDowns {
    const float* data[kLowRankMaximumDowns];
    std::int32_t rank[kLowRankMaximumDowns];
    std::int32_t offset[kLowRankMaximumDowns];
    std::int32_t tile[kLowRankMaximumDowns + 1];
    std::int32_t count;
    std::int32_t total_rank;
};

// out[r, t] (or partial[split][r, t]) = sum over the split's inputs of A[k, r] * input(k, t).
template <class Input>
__launch_bounds__(kLowRankThreads) __global__
    void lowrank_project_kernel(Input input, LowRankDowns downs, std::int32_t inputs,
                                std::int32_t columns, std::int32_t inputs_per_split,
                                float* __restrict__ out) {
    __shared__ float a_tile[kLowRankInputs][kLowRankRows + 1];
    __shared__ float x_tile[kLowRankInputs][kLowRankColumns + 1];
    const int tid      = static_cast<int>(threadIdx.x);
    const int row      = tid % kLowRankRows;
    const int group    = tid / kLowRankRows; // four columns each
    const int tile     = static_cast<int>(blockIdx.y);
    int matrix         = 0;
    while (matrix + 1 < downs.count && tile >= downs.tile[matrix + 1]) { ++matrix; }
    const float* __restrict__ down = downs.data[matrix];
    const int rank     = downs.rank[matrix];
    const int r0       = (tile - downs.tile[matrix]) * kLowRankRows;
    const int t0       = static_cast<int>(blockIdx.x) * kLowRankColumns;
    const int k_begin  = static_cast<int>(blockIdx.z) * inputs_per_split;
    const int k_end    = min(inputs, k_begin + inputs_per_split);
    float acc[4]       = {0.0F, 0.0F, 0.0F, 0.0F};
    for (int k0 = k_begin; k0 < k_end; k0 += kLowRankInputs) {
        for (int i = tid; i < kLowRankInputs * kLowRankRows; i += kLowRankThreads) {
            const int k = i % kLowRankInputs;
            const int r = i / kLowRankInputs;
            const int gk = k0 + k;
            a_tile[k][r] = gk < k_end && r0 + r < rank
                               ? down[static_cast<std::size_t>(r0 + r) * inputs + gk]
                               : 0.0F;
        }
        for (int i = tid; i < kLowRankInputs * kLowRankColumns; i += kLowRankThreads) {
            const int k  = i % kLowRankInputs;
            const int c  = i / kLowRankInputs;
            const int gk = k0 + k;
            x_tile[k][c] = gk < k_end && t0 + c < columns ? input(gk, t0 + c) : 0.0F;
        }
        __syncthreads();
#pragma unroll 8
        for (int k = 0; k < kLowRankInputs; ++k) {
            const float a = a_tile[k][row];
#pragma unroll
            for (int c = 0; c < 4; ++c) { acc[c] += a * x_tile[k][group * 4 + c]; }
        }
        __syncthreads();
    }
    if (r0 + row >= rank) { return; }
    const int r        = downs.offset[matrix] + r0 + row;
    const int total    = downs.total_rank;
    float* destination = out + static_cast<std::size_t>(blockIdx.z) * total * columns;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int t = t0 + group * 4 + c;
        if (t < columns) { destination[static_cast<std::size_t>(t) * total + r] = acc[c]; }
    }
}

// u[i] = sum over splits, in split order, of partial[split][i].
__global__ void lowrank_reduce_kernel(const float* __restrict__ partial, std::int32_t splits,
                                      std::size_t elements, float* __restrict__ u) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= elements) { return; }
    float sum = 0.0F;
    for (std::int32_t s = 0; s < splits; ++s) { sum += partial[s * elements + i]; }
    u[i] = sum;
}

__device__ __forceinline__ float loop_gate_value(const float* base, const float* pass,
                                                 const float* remaining, std::int32_t i) {
    float value = base != nullptr ? base[i] : 0.0F;
    if (pass != nullptr) { value += pass[i]; }
    if (remaining != nullptr) { value += remaining[i]; }
    return value;
}

// destination[n, t] += sum_r B[r, n] g[r] u[offset + r, t]; column t of the destination starts
// t * stride elements in.
__launch_bounds__(kLowRankThreads) __global__ void lowrank_expand_add_kernel(
    const float* __restrict__ u, std::int32_t u_rows, std::int32_t offset,
    const float* __restrict__ up, const float* __restrict__ pass,
    const float* __restrict__ remaining, float scale, std::int32_t rank, std::int32_t outputs,
    std::int32_t columns, std::int64_t stride, __nv_bfloat16* __restrict__ destination) {
    __shared__ float u_tile[kLoopMaximumRank][kLoopExpandColumns];
    const int t0 = static_cast<int>(blockIdx.y) * kLoopExpandColumns;
    for (int i = threadIdx.x; i < rank * kLoopExpandColumns; i += blockDim.x) {
        const int r = i % rank;
        const int c = i / rank;
        const float g = scale * (1.0F + loop_gate_value(nullptr, pass, remaining, r));
        u_tile[r][c] = t0 + c < columns
                           ? g * u[static_cast<std::size_t>(t0 + c) * u_rows + offset + r]
                           : 0.0F;
    }
    __syncthreads();
    const int n = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (n >= outputs) { return; }
    float acc[kLoopExpandColumns] = {};
    const float* row = up + static_cast<std::size_t>(n) * rank;
    for (int r = 0; r < rank; ++r) {
        const float b = row[r];
#pragma unroll
        for (int c = 0; c < kLoopExpandColumns; ++c) { acc[c] += b * u_tile[r][c]; }
    }
#pragma unroll
    for (int c = 0; c < kLoopExpandColumns; ++c) {
        const int t = t0 + c;
        if (t < columns) {
            __nv_bfloat16& value = destination[t * stride + n];
            value = __float2bfloat16_rn(__bfloat162float(value) + acc[c]);
        }
    }
}

// Sums of a block, visible to every thread.
template <int Count>
__device__ __forceinline__ void loop_block_sums(float (&values)[Count], float (*partial)[Count]) {
    constexpr int Warps = kLoopColumnThreads / kWarpSize;
    const int lane      = threadIdx.x & (kWarpSize - 1);
    const int warp      = threadIdx.x / kWarpSize;
#pragma unroll
    for (int e = 0; e < Count; ++e) {
        const float sum = warp_sum(values[e]);
        if (lane == 0) { partial[warp][e] = sum; }
    }
    __syncthreads();
#pragma unroll
    for (int e = 0; e < Count; ++e) {
        float total = 0.0F;
#pragma unroll
        for (int w = 0; w < Warps; ++w) { total += partial[w][e]; }
        values[e] = total;
    }
    __syncthreads();
}

// Entry statistics of column t: stats[t] = {1 / rms_s(m), 1 / rms_s(a), rms(a) / rms(ns)}.
__launch_bounds__(kLoopColumnThreads) __global__ void loop_entry_stats_kernel(
    const __nv_bfloat16* __restrict__ anchor, const __nv_bfloat16* __restrict__ previous,
    const float* __restrict__ state_norm, std::int32_t hidden, float* __restrict__ stats) {
    __shared__ float partial[kLoopColumnThreads / kWarpSize][3];
    const std::size_t column = static_cast<std::size_t>(blockIdx.x) * hidden;
    float sums[3]            = {0.0F, 0.0F, 0.0F};
    for (int i = threadIdx.x; i < hidden; i += kLoopColumnThreads) {
        const float m = __bfloat162float(previous[column + i]);
        const float a = __bfloat162float(anchor[column + i]);
        const float s = m * state_norm[i];
        sums[0] += m * m;
        sums[1] += a * a;
        sums[2] += s * s;
    }
    loop_block_sums<3>(sums, partial);
    if (threadIdx.x == 0) {
        const float n           = static_cast<float>(hidden);
        const float inverse_s   = rsqrtf(sums[0] / n + 1e-5F);
        const float inverse_a   = rsqrtf(sums[1] / n + 1e-5F);
        const float ns_mean_sq  = sums[2] / n * inverse_s * inverse_s;
        float* out              = stats + static_cast<std::size_t>(blockIdx.x) * 3;
        out[0]                  = inverse_s;
        out[1]                  = inverse_a;
        out[2]                  = sqrtf(sums[1] / n + 1e-6F) / sqrtf(ns_mean_sq + 1e-6F);
    }
}

// stats[t] = 1 / sqrt(mean(m^2) + 1e-5).
__launch_bounds__(kLoopColumnThreads) __global__
    void loop_inverse_rms_kernel(const __nv_bfloat16* __restrict__ m, std::int32_t hidden,
                                 float* __restrict__ stats) {
    __shared__ float partial[kLoopColumnThreads / kWarpSize][1];
    const std::size_t column = static_cast<std::size_t>(blockIdx.x) * hidden;
    float sums[1]            = {0.0F};
    for (int i = threadIdx.x; i < hidden; i += kLoopColumnThreads) {
        const float v = __bfloat162float(m[column + i]);
        sums[0] += v * v;
    }
    loop_block_sums<1>(sums, partial);
    if (threadIdx.x == 0) { stats[blockIdx.x] = rsqrtf(sums[0] / static_cast<float>(hidden) + 1e-5F); }
}

struct LoopGatePointers {
    const float* base;
    const float* pass;
    const float* remaining;
};

// The low-rank delta of element (i, t) from the column tile of u.
__device__ __forceinline__ float loop_delta(const float* up, std::int32_t rank, std::int32_t i,
                                            const float (*u_tile)[kLoopExpandColumns], int c) {
    const float* row = up + static_cast<std::size_t>(i) * rank;
    float delta      = 0.0F;
    for (int r = 0; r < rank; ++r) { delta += row[r] * u_tile[r][c]; }
    return delta;
}

__launch_bounds__(kLowRankThreads) __global__ void loop_entry_finalize_kernel(
    const __nv_bfloat16* __restrict__ anchor, const __nv_bfloat16* __restrict__ previous,
    const float* __restrict__ state_norm, const float* __restrict__ stats,
    const float* __restrict__ u, const float* __restrict__ up, LoopGatePointers state_gate,
    LoopGatePointers mix_gate, std::int32_t hidden, std::int32_t rank, std::int32_t columns,
    __nv_bfloat16* __restrict__ out) {
    __shared__ float u_tile[kLoopMaximumRank][kLoopExpandColumns];
    const int t0 = static_cast<int>(blockIdx.y) * kLoopExpandColumns;
    for (int j = threadIdx.x; j < rank * kLoopExpandColumns; j += blockDim.x) {
        const int r  = j % rank;
        const int c  = j / rank;
        u_tile[r][c] = t0 + c < columns ? u[static_cast<std::size_t>(t0 + c) * rank + r] : 0.0F;
    }
    __syncthreads();
    const int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= hidden) { return; }
    const float gs = tanhf(loop_gate_value(state_gate.base, state_gate.pass, state_gate.remaining, i));
    const float gm = loop_gate_value(mix_gate.base, mix_gate.pass, mix_gate.remaining, i);
    const float ws = state_norm[i];
    float delta[kLoopExpandColumns];
    {
        const float* row = up + static_cast<std::size_t>(i) * rank;
#pragma unroll
        for (int c = 0; c < kLoopExpandColumns; ++c) { delta[c] = 0.0F; }
        for (int r = 0; r < rank; ++r) {
            const float b = row[r];
#pragma unroll
            for (int c = 0; c < kLoopExpandColumns; ++c) { delta[c] += b * u_tile[r][c]; }
        }
    }
#pragma unroll
    for (int c = 0; c < kLoopExpandColumns; ++c) {
        const int t = t0 + c;
        if (t >= columns) { continue; }
        const std::size_t index = static_cast<std::size_t>(t) * hidden + i;
        const float* column     = stats + static_cast<std::size_t>(t) * 3;
        const float a           = __bfloat162float(anchor[index]);
        const float s_hat = __bfloat162float(previous[index]) * ws * column[0] * column[2];
        out[index]        = __float2bfloat16_rn(a + gs * (s_hat - a) + gm * delta[c]);
    }
}

__launch_bounds__(kLowRankThreads) __global__ void loop_mix_finalize_kernel(
    __nv_bfloat16* __restrict__ x, const float* __restrict__ u, const float* __restrict__ up,
    LoopGatePointers kappa, LoopGatePointers gamma, std::int32_t hidden, std::int32_t rank,
    std::int32_t columns) {
    __shared__ float u_tile[kLoopMaximumRank][kLoopExpandColumns];
    const int t0 = static_cast<int>(blockIdx.y) * kLoopExpandColumns;
    for (int j = threadIdx.x; j < rank * kLoopExpandColumns; j += blockDim.x) {
        const int r  = j % rank;
        const int c  = j / rank;
        u_tile[r][c] = t0 + c < columns ? u[static_cast<std::size_t>(t0 + c) * rank + r] : 0.0F;
    }
    __syncthreads();
    const int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= hidden) { return; }
    const float dk = loop_gate_value(kappa.base, kappa.pass, kappa.remaining, i);
    const float g  = loop_gate_value(gamma.base, gamma.pass, gamma.remaining, i);
    float delta[kLoopExpandColumns];
    {
        const float* row = up + static_cast<std::size_t>(i) * rank;
#pragma unroll
        for (int c = 0; c < kLoopExpandColumns; ++c) { delta[c] = 0.0F; }
        for (int r = 0; r < rank; ++r) {
            const float b = row[r];
#pragma unroll
            for (int c = 0; c < kLoopExpandColumns; ++c) { delta[c] += b * u_tile[r][c]; }
        }
    }
#pragma unroll
    for (int c = 0; c < kLoopExpandColumns; ++c) {
        const int t = t0 + c;
        if (t >= columns) { continue; }
        const std::size_t index = static_cast<std::size_t>(t) * hidden + i;
        const float value       = __bfloat162float(x[index]);
        x[index]                = __float2bfloat16_rn(value + dk * value + g * delta[c]);
    }
}

// One block per column: h = m + omega (m - reference), RMS-matched to m.
__launch_bounds__(kLoopColumnThreads) __global__ void loop_cd_hidden_kernel(
    __nv_bfloat16* __restrict__ m, const __nv_bfloat16* __restrict__ reference,
    const float* __restrict__ lane_omega, std::int32_t lanes, const std::int32_t* __restrict__ rows,
    std::int32_t row_width, std::int32_t hidden, bool rms_match) {
    __shared__ float partial[kLoopColumnThreads / kWarpSize][2];
    const int t        = static_cast<int>(blockIdx.x);
    const int lane     = rows[t / row_width];
    const float omega  = lane >= 0 && lane < lanes ? lane_omega[lane] : 0.0F;
    if (omega == 0.0F) { return; }
    const std::size_t column = static_cast<std::size_t>(t) * hidden;
    float scale              = 1.0F;
    if (rms_match) {
        float sums[2] = {0.0F, 0.0F};
        for (int i = threadIdx.x; i < hidden; i += kLoopColumnThreads) {
            const float v = __bfloat162float(m[column + i]);
            const float h = v + omega * (v - __bfloat162float(reference[column + i]));
            sums[0] += v * v;
            sums[1] += h * h;
        }
        loop_block_sums<2>(sums, partial);
        const float n = static_cast<float>(hidden);
        scale         = sqrtf(sums[0] / n + 1e-6F) / sqrtf(sums[1] / n + 1e-6F);
    }
    for (int i = threadIdx.x; i < hidden; i += kLoopColumnThreads) {
        const float v = __bfloat162float(m[column + i]);
        const float h = v + omega * (v - __bfloat162float(reference[column + i]));
        m[column + i] = __float2bfloat16_rn(h * scale);
    }
}

// out = bf16(x * g_to / g_from), one thread an element; a channel whose from-gain is zero writes
// zero.
__device__ __forceinline__ float loop_norm_gain(const void* weight, bool bf16, std::int32_t i,
                                                bool unit_offset) {
    const float w = bf16 ? __bfloat162float(static_cast<const __nv_bfloat16*>(weight)[i])
                         : static_cast<const float*>(weight)[i];
    return unit_offset ? 1.0F + w : w;
}

__launch_bounds__(kLoopColumnThreads) __global__ void norm_reweight_kernel(
    const __nv_bfloat16* x, const void* __restrict__ from, bool from_bf16,
    const void* __restrict__ to, bool to_bf16, bool unit_offset, std::int32_t hidden,
    std::int64_t count, __nv_bfloat16* out) {
    const std::int64_t index =
        static_cast<std::int64_t>(blockIdx.x) * kLoopColumnThreads + threadIdx.x;
    if (index >= count) { return; }
    const auto d     = static_cast<std::int32_t>(index % hidden);
    const float gain = loop_norm_gain(from, from_bf16, d, unit_offset);
    out[index]       = gain == 0.0F ? __float2bfloat16_rn(0.0F)
                                    : __float2bfloat16_rn(__bfloat162float(x[index]) *
                                                          (loop_norm_gain(to, to_bf16, d,
                                                                          unit_offset) /
                                                           gain));
}

} // namespace ninfer::ops
