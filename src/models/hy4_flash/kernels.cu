#include "models/hy4_flash/kernels.h"

#include "core/device_launch.h"
#include "ops/common/bf16_lt.h"
#include "ops/common/cublas_call.h"
#include "ops/common/fixed_point.cuh"
#include "ops/common/rope_angle.cuh"
#include "ops/common/route_order.cuh"
#include "ops/common/route_rank.cuh"
#include "ops/common/silu.h"
#include "ops/linear/gguf/matrix_activation.cuh"
#include "ops/linear/stq/orbit_hadamard.cuh"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::models::hy4_flash::kernels {
namespace {

void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("hy4_flash: ") + what + ": " + cudaGetErrorString(err));
    }
}

#define NINFER_CUDA_CHECK(call) check_cuda((call), #call)

constexpr int kGemvRows  = 8;
constexpr int kIhcSplitK = 4;

__device__ __forceinline__ float warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) { v += __shfl_down_sync(0xffffffffU, v, off); }
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    for (int off = 16; off > 0; off >>= 1) { v = fmaxf(v, __shfl_down_sync(0xffffffffU, v, off)); }
    return v;
}

__device__ __forceinline__ float sigmoid_f(float x) { return 1.0F / (1.0F + expf(-x)); }

__device__ __forceinline__ float silu_f(float x) { return x / (1.0F + expf(-x)); }

__device__ __forceinline__ float block_sum(float v, float* smem) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    v              = warp_sum(v);
    if (lane == 0) { smem[warp] = v; }
    __syncthreads();
    const int warps = (blockDim.x + 31) >> 5;
    float total     = 0.0F;
    if (warp == 0) {
        total = lane < warps ? smem[lane] : 0.0F;
        total = warp_sum(total);
        if (lane == 0) { smem[0] = total; }
    }
    __syncthreads();
    const float result = smem[0];
    __syncthreads();
    return result;
}

__global__ void gemv_f32_kernel(int m, int n, int k, const float* __restrict__ w,
                                const float* __restrict__ x, float* __restrict__ out) {
    const int row = blockIdx.x;
    if (row >= m) { return; }
    const float* wr = w + std::int64_t(row) * k;
    float acc[kGemvRows];
    for (int t = 0; t < n; ++t) { acc[t] = 0.0F; }
    const int k4 = k >> 2;
    const float4* wr4 = reinterpret_cast<const float4*>(wr);
    for (int i = threadIdx.x; i < k4; i += blockDim.x) {
        const float4 wv = wr4[i];
        for (int t = 0; t < n; ++t) {
            const float4 xv = reinterpret_cast<const float4*>(x + std::int64_t(t) * k)[i];
            acc[t] += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
        }
    }
    for (int i = (k4 << 2) + threadIdx.x; i < k; i += blockDim.x) {
        const float wv = wr[i];
        for (int t = 0; t < n; ++t) { acc[t] += wv * x[std::int64_t(t) * k + i]; }
    }
    __shared__ float smem[8];
    for (int t = 0; t < n; ++t) {
        const float s = block_sum(acc[t], smem);
        if (threadIdx.x == 0) { out[std::int64_t(t) * m + row] = s; }
    }
}

__global__ void place_rows_kernel(const __nv_bfloat16* __restrict__ rows, std::int64_t n,
                                  int hidden, float* __restrict__ h, std::int64_t stride) {
    const std::int64_t k = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= n) { return; }
    h[k / hidden * stride + k % hidden] = __bfloat162float(rows[k]);
}

__global__ void expand_streams_kernel(float* __restrict__ h, int tokens, int streams, int hidden) {
    const std::int64_t idx   = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t total = std::int64_t(tokens) * hidden;
    if (idx >= total) { return; }
    const int t = int(idx / hidden);
    const int i = int(idx % hidden);
    const float v = h[std::int64_t(t) * streams * hidden + i];
    for (int s = 1; s < streams; ++s) {
        h[(std::int64_t(t) * streams + s) * hidden + i] = v;
    }
}

// Split-K iHC projection kernel: block (row, sp) computes partial dot product for row in [0, M)
// over k slice `sp`; row 0 also accumulates sum(h^2) in the same pass (zero extra DRAM reads).
__global__ void ihc_mix_splitk_kernel(int m, int n, int k, const float* __restrict__ fn,
                                      const float* __restrict__ h, float* __restrict__ partials) {
    const int row = blockIdx.x;
    const int sp  = blockIdx.y;
    const int k4  = k >> 2;
    const int c0  = (k4 * sp) / kIhcSplitK;
    const int c1  = (k4 * (sp + 1)) / kIhcSplitK;
    const float4* wr4 = reinterpret_cast<const float4*>(fn + std::int64_t(row) * k);
    float acc[kGemvRows];
    float sq[kGemvRows];
    for (int t = 0; t < n; ++t) {
        acc[t] = 0.0F;
        sq[t]  = 0.0F;
    }
    for (int i = c0 + threadIdx.x; i < c1; i += blockDim.x) {
        const float4 wv = wr4[i];
        for (int t = 0; t < n; ++t) {
            const float4 xv = reinterpret_cast<const float4*>(h + std::int64_t(t) * k)[i];
            acc[t] += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
            if (row == 0) { sq[t] += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w; }
        }
    }
    __shared__ float smem[8];
    const int slots = m + 1;
    for (int t = 0; t < n; ++t) {
        const float s = block_sum(acc[t], smem);
        if (threadIdx.x == 0) {
            partials[(std::int64_t(t) * slots + row) * kIhcSplitK + sp] = s;
        }
        if (row == 0) {
            const float s2 = block_sum(sq[t], smem);
            if (threadIdx.x == 0) {
                partials[(std::int64_t(t) * slots + m) * kIhcSplitK + sp] = s2;
            }
        }
    }
}

__global__ void ihc_splitk_reduce_kernel(int n, int streams, int hidden,
                                         const float* __restrict__ partials,
                                         const float* __restrict__ scale,
                                         const float* __restrict__ base, float rms_eps,
                                         float hc_eps, float hc_mag, float* __restrict__ pre,
                                         float* __restrict__ post) {
    const int t = blockIdx.x;
    if (t >= n || threadIdx.x >= 2 * streams) { return; }
    const int m     = 2 * streams;
    const int slots = m + 1;
    float sq_sum    = 0.0F;
    for (int sp = 0; sp < kIhcSplitK; ++sp) {
        sq_sum += partials[(std::int64_t(t) * slots + m) * kIhcSplitK + sp];
    }
    const float inv_rms = rsqrtf(sq_sum / float(streams * hidden) + rms_eps);
    const int r         = threadIdx.x;
    float dot           = 0.0F;
    for (int sp = 0; sp < kIhcSplitK; ++sp) {
        dot += partials[(std::int64_t(t) * slots + r) * kIhcSplitK + sp];
    }
    const float mv = dot * inv_rms;
    if (r < streams) {
        pre[t * streams + r] = sigmoid_f(mv * scale[0] + base[r]) + hc_eps;
    } else {
        const int s           = r - streams;
        post[t * streams + s] = hc_mag * sigmoid_f(mv * scale[1] + base[r]) + hc_eps;
    }
}

__global__ void ihc_split_wide_kernel(const float* __restrict__ h, const float* __restrict__ mixes,
                                      int tokens, int streams, int hidden,
                                      const float* __restrict__ scale,
                                      const float* __restrict__ base, float rms_eps, float hc_eps,
                                      float hc_mag, float* __restrict__ pre,
                                      float* __restrict__ post) {
    const int t = blockIdx.x;
    if (t >= tokens) { return; }
    const int k        = streams * hidden;
    const float* row   = h + std::int64_t(t) * k;
    float sq           = 0.0F;
    const int k4       = k >> 2;
    const float4* row4 = reinterpret_cast<const float4*>(row);
    for (int i = threadIdx.x; i < k4; i += blockDim.x) {
        const float4 v = row4[i];
        sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    __shared__ float smem[8];
    const float inv_rms = rsqrtf(block_sum(sq, smem) / float(k) + rms_eps);
    const int m         = 2 * streams;
    if (threadIdx.x < m) {
        const int r    = threadIdx.x;
        const float mv = mixes[std::int64_t(t) * m + r] * inv_rms;
        if (r < streams) {
            pre[t * streams + r] = sigmoid_f(mv * scale[0] + base[r]) + hc_eps;
        } else {
            const int s           = r - streams;
            post[t * streams + s] = hc_mag * sigmoid_f(mv * scale[1] + base[r]) + hc_eps;
        }
    }
}

__global__ void ihc_head_pre_kernel(const float* __restrict__ h, const float* __restrict__ mixes,
                                    int tokens, int streams, int hidden,
                                    const float* __restrict__ scale, const float* __restrict__ base,
                                    float rms_eps, float hc_eps, float* __restrict__ pre) {
    const int t = blockIdx.x;
    if (t >= tokens) { return; }
    const int k        = streams * hidden;
    const float4* row4 = reinterpret_cast<const float4*>(h + std::int64_t(t) * k);
    float sq           = 0.0F;
    for (int i = threadIdx.x; i < (k >> 2); i += blockDim.x) {
        const float4 v = row4[i];
        sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    __shared__ float smem[8];
    const float inv_rms = rsqrtf(block_sum(sq, smem) / float(k) + rms_eps);
    if (threadIdx.x < streams) {
        const int s          = threadIdx.x;
        const float mv       = mixes[std::int64_t(t) * streams + s] * inv_rms;
        pre[t * streams + s] = sigmoid_f(mv * scale[0] + base[s]) + hc_eps;
    }
}

template <bool Guard>
__global__ void ihc_pre_norm_kernel(const float* __restrict__ h, const float* __restrict__ pre,
                                    const float* __restrict__ w, int tokens, int streams,
                                    int hidden, float rms_eps, __nv_bfloat16* __restrict__ out,
                                    float* __restrict__ out_f32, float* __restrict__ guard_scale) {
    const int t = blockIdx.x;
    if (t >= tokens) { return; }
    float pr[4];
    for (int s = 0; s < streams; ++s) { pr[s] = pre[t * streams + s]; }
    const float* ht = h + std::int64_t(t) * streams * hidden;
    float sq        = 0.0F;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        float y = 0.0F;
        for (int s = 0; s < streams; ++s) { y += pr[s] * ht[std::int64_t(s) * hidden + i]; }
        sq += y * y;
    }
    __shared__ float smem[8];
    const float inv_rms = rsqrtf(block_sum(sq, smem) / float(hidden) + rms_eps);
    float max_sum       = 0.0F;
    for (int base = (threadIdx.x / 8) * 32; base < hidden; base += (blockDim.x / 8) * 32) {
        const int sub = (threadIdx.x & 7) * 4;
        float gsum    = 0.0F;
        for (int j = 0; j < 4; ++j) {
            const int i = base + sub + j;
            float y     = 0.0F;
            for (int s = 0; s < streams; ++s) { y += pr[s] * ht[std::int64_t(s) * hidden + i]; }
            const float val = y * inv_rms * w[i];
            if (out_f32 != nullptr) { out_f32[std::int64_t(t) * hidden + i] = val; }
            const __nv_bfloat16 b = __float2bfloat16(val);
            if (!Guard) {
                if (out != nullptr) { out[std::int64_t(t) * hidden + i] = b; }
            } else {
                out[std::int64_t(t) * hidden + i] = b;
                gsum += __bfloat162float(b);
            }
        }
        if constexpr (Guard) {
            gsum += __shfl_xor_sync(0xffffffffU, gsum, 1);
            gsum += __shfl_xor_sync(0xffffffffU, gsum, 2);
            gsum += __shfl_xor_sync(0xffffffffU, gsum, 4);
            max_sum = fmaxf(max_sum, fabsf(gsum));
        }
    }
    if constexpr (Guard) {
        const int lane = threadIdx.x & 31;
        const int warp = threadIdx.x >> 5;
        max_sum        = warp_max(max_sum);
        if (lane == 0) { smem[warp] = max_sum; }
        __syncthreads();
        const int warps = (blockDim.x + 31) >> 5;
        if (warp == 0) {
            float m = lane < warps ? smem[lane] : 0.0F;
            m       = warp_max(m);
            if (lane == 0) { smem[0] = m; }
        }
        __syncthreads();
        const int k = f16_sum_exponent(smem[0]);
        if (threadIdx.x == 0) { guard_scale[t] = ldexpf(1.0F, k); }
        if (k > 0) {
            const float inv = ldexpf(1.0F, -k);
            __nv_bfloat16* row = out + std::int64_t(t) * hidden;
            for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
                row[i] = __float2bfloat16(__bfloat162float(row[i]) * inv);
            }
        }
    }
}

__global__ void ihc_post_kernel(float* __restrict__ h, const float* __restrict__ y,
                                const float* __restrict__ post, int tokens, int streams,
                                int hidden) {
    const std::int64_t idx   = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t total = std::int64_t(tokens) * hidden;
    if (idx >= total) { return; }
    const int t    = int(idx / hidden);
    const int i    = int(idx % hidden);
    const float yv = y[idx];
    for (int s = 0; s < streams; ++s) {
        h[(std::int64_t(t) * streams + s) * hidden + i] += post[t * streams + s] * yv;
    }
}

__global__ void rms_rows_kernel(const float* __restrict__ x, std::int64_t x_stride, int n,
                                int tokens, const float* __restrict__ w, float eps,
                                __nv_bfloat16* __restrict__ out, float* __restrict__ out_f32) {
    const int t = blockIdx.x;
    if (t >= tokens) { return; }
    const float* row = x + std::int64_t(t) * x_stride;
    float sq         = 0.0F;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = row[i];
        sq += v * v;
    }
    __shared__ float smem[8];
    const float inv_rms = rsqrtf(block_sum(sq, smem) / float(n) + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = row[i] * inv_rms * w[i];
        if (out != nullptr) { out[std::int64_t(t) * n + i] = __float2bfloat16(v); }
        if (out_f32 != nullptr) { out_f32[std::int64_t(t) * n + i] = v; }
    }
}

// The position that turns frequency pair `pair` of row `row`, or of its pool's first token.
__device__ __forceinline__ float rope_position(const RopeAxes& axes, int position, int row,
                                               int pair, bool pool = false) {
    if (axes.values == nullptr) { return float(position); }
    const int axis = (pool ? 3 : 0) + (pair < kImageRopePairs ? pair % 3 : 0);
    return float(axes.values[std::int64_t(axis) * axes.stride + row]);
}

__global__ void rotate_heads_f32_kernel(float* __restrict__ x, int tokens, int heads, int dim,
                                        int rope_dim, const std::int32_t* __restrict__ positions,
                                        const float* __restrict__ freq, RopeAxes axes) {
    const int pairs       = rope_dim >> 1;
    const std::int64_t id = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t n  = std::int64_t(tokens) * heads * pairs;
    if (id >= n) { return; }
    const int p   = int(id % pairs);
    const int th  = int(id / pairs);
    const int t   = th / heads;
    const int off = dim - rope_dim + 2 * p;
    float* ptr    = x + std::int64_t(th) * dim + off;
    float s, c;
    ninfer::ops::rope_sincos(rope_position(axes, positions[t], t, p), freq[p], &s, &c);
    const float x0 = ptr[0];
    const float x1 = ptr[1];
    ptr[0]         = x0 * c - x1 * s;
    ptr[1]         = x0 * s + x1 * c;
}

__global__ void split_rotate_q_kernel(const float* __restrict__ q, int tokens, int heads,
                                      int qk_nope, int qk_rope,
                                      const std::int32_t* __restrict__ positions,
                                      const float* __restrict__ freq,
                                      __nv_bfloat16* __restrict__ q_nope_bf16,
                                      float* __restrict__ q_pe_out, RopeAxes axes) {
    const int th = blockIdx.x;
    if (th >= tokens * heads) { return; }
    const int t          = th / heads;
    const int qk_dim     = qk_nope + qk_rope;
    const float* src     = q + std::int64_t(th) * qk_dim;
    __nv_bfloat16* dst_n = q_nope_bf16 + std::int64_t(th) * qk_nope;
    for (int i = threadIdx.x; i < qk_nope; i += blockDim.x) {
        dst_n[i] = __float2bfloat16(src[i]);
    }
    const int pairs = qk_rope >> 1;
    float* dst_p    = q_pe_out + std::int64_t(th) * qk_rope;
    for (int p = threadIdx.x; p < pairs; p += blockDim.x) {
        float s, c;
        ninfer::ops::rope_sincos(rope_position(axes, positions[t], t, p), freq[p], &s, &c);
        const float x0   = src[qk_nope + 2 * p];
        const float x1   = src[qk_nope + 2 * p + 1];
        dst_p[2 * p]     = x0 * c - x1 * s;
        dst_p[2 * p + 1] = x0 * s + x1 * c;
    }
}

__global__ void pack_absorbed_q_kernel(const float* __restrict__ q_abs,
                                       const float* __restrict__ q_pe, int tokens, int heads,
                                       int kv_lora, int qk_rope, __half* __restrict__ out_q) {
    const int th = blockIdx.x;
    if (th >= tokens * heads) { return; }
    const int total  = kv_lora + qk_rope;
    const float* a   = q_abs + std::int64_t(th) * kv_lora;
    const float* pe  = q_pe + std::int64_t(th) * qk_rope;
    __half* dst      = out_q + std::int64_t(th) * total;
    for (int i = threadIdx.x; i < total; i += blockDim.x) {
        dst[i] = __float2half(i < kv_lora ? a[i] : pe[i - kv_lora]);
    }
}

template <bool Turned>
__global__ void mla_kv_post_kernel(MlaKvPostArgs a) {
    const int t = blockIdx.x;
    if (t >= a.tokens) { return; }
    const int lat_dim  = a.kv_lora + a.qk_rope;
    const float* src   = a.kv_pe + std::int64_t(t) * lat_dim;
    float sq           = 0.0F;
    for (int i = threadIdx.x; i < a.kv_lora; i += blockDim.x) {
        const float v = src[i];
        sq += v * v;
    }
    __shared__ float smem[8];
    const float inv_rms = rsqrtf(block_sum(sq, smem) / float(a.kv_lora) + a.rms_eps);
    const int seq       = a.sequences ? a.sequences[t] : a.sequence;
    const int pos       = a.positions[t];
    const int raw_slot  = a.slots ? a.slots[t] : pos;
    const int slot      = a.ring > 0 ? (raw_slot % a.ring) : raw_slot;
    __half* dst         = a.cache + std::int64_t(seq) * a.seq_stride + std::int64_t(slot) * lat_dim;
    if constexpr (Turned) {
        extern __shared__ float shared[]; // behind smem
        float* values = shared;
        float* turned = shared + a.kv_lora;
        for (int i = threadIdx.x; i < a.kv_lora; i += blockDim.x) {
            values[i] = src[i] * inv_rms * a.kv_norm[i];
        }
        const float unit = rsqrtf(float(a.basis.block));
        for (int round = 0; round < a.basis.rounds; ++round) {
            const std::int32_t* permutation = a.basis.permutation + std::int64_t(round) * a.kv_lora;
            const std::int8_t* signs        = a.basis.signs + std::int64_t(round) * a.kv_lora;
            __syncthreads();
            for (int i = threadIdx.x; i < a.kv_lora; i += blockDim.x) {
                turned[i] = values[permutation[i]] * float(signs[i]) * unit;
            }
            ops::detail::hadamard_blocks(turned, a.kv_lora, a.basis.block);
            float* const last = values;
            values            = turned;
            turned            = last;
        }
        for (int i = threadIdx.x; i < a.kv_lora; i += blockDim.x) {
            dst[i] = __float2half(values[i]);
        }
    } else {
        for (int i = threadIdx.x; i < a.kv_lora; i += blockDim.x) {
            dst[i] = __float2half(src[i] * inv_rms * a.kv_norm[i]);
        }
    }
    const int pairs = a.qk_rope >> 1;
    for (int p = threadIdx.x; p < pairs; p += blockDim.x) {
        float s, c;
        ninfer::ops::rope_sincos(rope_position(a.axes, pos, t, p), a.freq[p], &s, &c);
        const float x0           = src[a.kv_lora + 2 * p];
        const float x1           = src[a.kv_lora + 2 * p + 1];
        dst[a.kv_lora + 2 * p]     = __float2half(x0 * c - x1 * s);
        dst[a.kv_lora + 2 * p + 1] = __float2half(x0 * s + x1 * c);
    }
}

// Pool update kernel: runs one block per token that completes a pool (pos % kpool == kpool - 1),
// reading earlier pool members from the current call when they precede token `t` in the same
// sequence, otherwise from `tail_iv` / `tail_ig`. A second tiny pass persists the final incomplete
// tail slots for each sequence.
__global__ void indexer_pool_complete_kernel(IndexerPoolArgs a) {
    const int t = blockIdx.x;
    if (t >= a.tokens) { return; }
    const int pos = a.positions[t];
    if ((pos % a.kpool) != a.kpool - 1) { return; }
    const int seq        = a.sequences ? a.sequences[t] : a.sequence;
    const int pool_idx   = pos / a.kpool;
    const int pool_start = pool_idx * a.kpool;
    const int d          = a.index_dim;
    const float* seq_tiv = a.tail_iv + std::int64_t(seq) * a.tail_seq_stride;
    const float* seq_tig = a.tail_ig + std::int64_t(seq) * a.tail_seq_stride;

    extern __shared__ float sh[];
    float* pooled = sh; // [d]
    float* rsmem  = sh + d;

    for (int c = threadIdx.x; c < d; c += blockDim.x) {
        float lg[8];
        float vv[8];
        float mx = -1e30F;
        for (int m = 0; m < a.kpool; ++m) {
            const int back = (a.kpool - 1) - m;
            const int src_t = t - back;
            const bool in_call = src_t >= 0 &&
                                 (a.sequences == nullptr || a.sequences[src_t] == seq) &&
                                 a.positions[src_t] == pool_start + m;
            const int tail_slot = (pool_start + m) % a.tail_ring;
            const float gv = in_call ? a.ig[std::int64_t(src_t) * d + c]
                                     : seq_tig[std::int64_t(tail_slot) * d + c];
            const float val = in_call ? a.iv[std::int64_t(src_t) * d + c]
                                      : seq_tiv[std::int64_t(tail_slot) * d + c];
            lg[m] = gv + a.comp_ape[m * d + c];
            vv[m] = val;
            mx    = fmaxf(mx, lg[m]);
        }
        float sum = 0.0F;
        for (int m = 0; m < a.kpool; ++m) {
            lg[m] = expf(lg[m] - mx);
            sum += lg[m];
        }
        float acc = 0.0F;
        for (int m = 0; m < a.kpool; ++m) { acc += (lg[m] / sum) * vv[m]; }
        pooled[c] = acc;
    }
    __syncthreads();
    float sq = 0.0F;
    for (int c = threadIdx.x; c < d; c += blockDim.x) { sq += pooled[c] * pooled[c]; }
    const float inv_rms = rsqrtf(block_sum(sq, rsmem) / float(d) + a.rms_eps);
    for (int c = threadIdx.x; c < d; c += blockDim.x) { pooled[c] = pooled[c] * inv_rms * a.comp_norm[c]; }
    __syncthreads();

    __half* dst   = a.pool_cache + std::int64_t(seq) * a.pool_seq_stride + std::int64_t(pool_idx) * d;
    const int n_nope = d - a.rope_dim;
    for (int c = threadIdx.x; c < n_nope; c += blockDim.x) { dst[c] = __float2half(pooled[c]); }
    const int pairs = a.rope_dim >> 1;
    for (int p = threadIdx.x; p < pairs; p += blockDim.x) {
        float s, c;
        ninfer::ops::rope_sincos(rope_position(a.axes, pool_start, t, p, true), a.freq[p], &s, &c);
        const float x0           = pooled[n_nope + 2 * p];
        const float x1           = pooled[n_nope + 2 * p + 1];
        dst[n_nope + 2 * p]     = __float2half(x0 * c - x1 * s);
        dst[n_nope + 2 * p + 1] = __float2half(x0 * s + x1 * c);
    }
}

__global__ void indexer_tail_store_kernel(IndexerPoolArgs a) {
    // Store every non-completing token into tail_ring (ring >= 32 prevents speculative verify from
    // clobbering slots needed by accepted prefixes on partial acceptance).
    const int t = blockIdx.x;
    if (t >= a.tokens) { return; }
    const int pos = a.positions[t];
    if (pos % a.kpool == a.kpool - 1) { return; }
    const int slot = pos % a.tail_ring;
    const int seq  = a.sequences ? a.sequences[t] : a.sequence;
    if (t + a.tail_ring < a.tokens &&
        (a.sequences == nullptr || a.sequences[t + a.tail_ring] == seq)) {
        return;
    }
    const int d    = a.index_dim;
    float* dst_iv  = a.tail_iv + std::int64_t(seq) * a.tail_seq_stride + std::int64_t(slot) * d;
    float* dst_ig  = a.tail_ig + std::int64_t(seq) * a.tail_seq_stride + std::int64_t(slot) * d;
    const float* si = a.iv + std::int64_t(t) * d;
    const float* sg = a.ig + std::int64_t(t) * d;
    for (int c = threadIdx.x; c < d; c += blockDim.x) {
        dst_iv[c] = si[c];
        dst_ig[c] = sg[c];
    }
}

__global__ void indexer_scores_kernel(IndexerScoreArgs a) {
    const int t     = blockIdx.y;
    const int pos   = a.positions[t];
    const int group = pos / a.kpool;
    const int g     = blockIdx.x * blockDim.y + threadIdx.y;
    if (t >= a.tokens || g >= group) { return; }
    const int seq         = a.sequences ? a.sequences[t] : a.sequence;
    const __half* pk      = a.pool_cache + std::int64_t(seq) * a.pool_seq_stride +
                            std::int64_t(g) * a.index_dim;
    const float* qt       = a.iq + std::int64_t(t) * a.index_heads * a.index_dim;
    const float* wt       = a.weights + std::int64_t(t) * a.index_heads;
    const int lane        = threadIdx.x; // 0..31
    float kreg[4];
    for (int i = 0; i < 4; ++i) {
        const int c = lane + i * 32;
        kreg[i]     = c < a.index_dim ? __half2float(pk[c]) : 0.0F;
    }
    float total = 0.0F;
    for (int h = 0; h < a.index_heads; ++h) {
        const float* qh = qt + h * a.index_dim;
        float dot       = 0.0F;
        for (int i = 0; i < 4; ++i) {
            const int c = lane + i * 32;
            if (c < a.index_dim) { dot += qh[c] * kreg[i]; }
        }
        dot = warp_sum(dot);
        if (lane == 0) { total += fmaxf(dot, 0.0F) * wt[h]; }
    }
    if (lane == 0) { a.scores[std::int64_t(t) * a.width + g] = total * a.weight_scale; }
}

// One block a token: the n_top_pool-th largest score (as IEEE-754 bits in an unsigned order) by
// four bits a pass, then the selected pools' positions and the tail's in ascending order.
__device__ __forceinline__ std::uint32_t float_to_ordered_u32(float f) {
    std::uint32_t u = __float_as_uint(f);
    return (u & 0x80000000U) ? ~u : (u ^ 0x80000000U);
}

__global__ void indexer_select_pools_kernel(const float* __restrict__ scores, int width, int tokens,
                                            const std::int32_t* __restrict__ positions, int kpool,
                                            int top_k, bool select_tail,
                                            std::int32_t* __restrict__ out_pos,
                                            std::int32_t* __restrict__ out_count) {
    const int t = blockIdx.x;
    if (t >= tokens) { return; }
    const int pos        = positions[t];
    const int group      = pos / kpool;
    const int n_top_pool = top_k / kpool - (select_tail ? 1 : 0);
    if (group <= n_top_pool) {
        if (threadIdx.x == 0) { out_count[t] = 0; } // signals dense [0..pos]
        return;
    }
    const float* row = scores + std::int64_t(t) * width;
    constexpr int kWarps = 8;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    __shared__ std::int32_t counts[kWarps][16];
    // The digits found so far, and the scores above every value that starts with them.
    std::uint32_t thresh = 0U;
    int above            = 0;
    for (int shift = 28; shift >= 0; shift -= 4) {
        int count = 0; // lane d: the warp's scores that go on with digit d
        for (int g = threadIdx.x; (g & ~31) < group; g += blockDim.x) {
            std::uint32_t key = 0U;
            bool held         = g < group;
            if (held) {
                key  = float_to_ordered_u32(row[g]);
                held = shift == 28 || (key >> (shift + 4)) == thresh;
            }
            std::uint32_t mask = __ballot_sync(0xffffffffU, held);
            for (int bit = 0; bit < 4; ++bit) {
                const std::uint32_t ones = __ballot_sync(0xffffffffU, (key >> (shift + bit)) & 1U);
                mask &= (lane >> bit) & 1 ? ones : ~ones;
            }
            count += __popc(mask);
        }
        if (lane < 16) { counts[warp][lane] = count; }
        __syncthreads();
        int digit = 0, more = above;
        for (int d = 15; d >= 0; --d) {
            int here = 0;
            for (int w = 0; w < kWarps; ++w) { here += counts[w][d]; }
            digit = d;
            if (more + here >= n_top_pool) { break; }
            more += here;
        }
        above  = more;
        thresh = (thresh << 4) | std::uint32_t(digit);
        __syncthreads();
    }
    // Of the scores equal to the threshold the first ones fill the selection.
    const int need_eq = n_top_pool - above;
    std::int32_t* dst = out_pos + std::int64_t(t) * top_k;
    int taken_gt = 0, taken_eq = 0;
    for (int first = 0; first < group; first += blockDim.x) {
        const int g             = first + threadIdx.x;
        const std::uint32_t key = g < group ? float_to_ordered_u32(row[g]) : 0U;
        const bool gt = g < group && key > thresh, eq = g < group && key == thresh;
        const std::uint32_t gts = __ballot_sync(0xffffffffU, gt);
        const std::uint32_t eqs = __ballot_sync(0xffffffffU, eq);
        if (lane == 0) {
            counts[warp][0] = __popc(gts);
            counts[warp][1] = __popc(eqs);
        }
        __syncthreads();
        const std::uint32_t before = (1U << lane) - 1U;
        int gt_at = taken_gt + __popc(gts & before), eq_at = taken_eq + __popc(eqs & before);
        for (int w = 0; w < kWarps; ++w) {
            if (w < warp) {
                gt_at += counts[w][0];
                eq_at += counts[w][1];
            }
            taken_gt += counts[w][0];
            taken_eq += counts[w][1];
        }
        __syncthreads();
        if (gt || (eq && eq_at < need_eq)) {
            const int at = (gt_at + min(eq_at, need_eq)) * kpool;
            for (int m = 0; m < kpool; ++m) { dst[at + m] = g * kpool + m; }
        }
    }
    if (threadIdx.x == 0) {
        int written = n_top_pool * kpool;
        if (select_tail) {
            for (int p = group * kpool; p <= pos; ++p) { dst[written++] = p; }
        }
        out_count[t] = written;
    }
}

// A prompt's scores of one tile of pools from the FP32 dot products of its queries' heads with
// them: scores[t][first_pool + g] = scale * sum_h relu(dots[t][h][g]) * weights[t][h] for the
// pools completed before token t's own.
struct IndexerFoldArgs {
    const float* dots;
    const float* weights;
    float scale;
    int heads, pools, first_pool, first_position, kpool;
    float* scores;
    int width;
};

__global__ void indexer_fold_kernel(IndexerFoldArgs a) {
    const int t = blockIdx.y, g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= a.pools || a.first_pool + g >= (a.first_position + t) / a.kpool) { return; }
    const float* dots = a.dots + std::int64_t(t) * a.heads * a.pools + g;
    const float* w    = a.weights + std::int64_t(t) * a.heads;
    float total       = 0.0F;
    for (int h = 0; h < a.heads; ++h) {
        total += fmaxf(dots[std::int64_t(h) * a.pools], 0.0F) * w[h];
    }
    a.scores[std::int64_t(t) * a.width + a.first_pool + g] = total * a.scale;
}

__global__ void half_to_f32_kernel(const __half* __restrict__ x, float* __restrict__ out,
                                   std::int64_t n) {
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) { out[i] = __half2float(x[i]); }
}

// One block per (token, head, split). Each of its four warps folds every fourth key of the split
// into running softmax sums of its own: a lane holds 8 consecutive elements of a row per read, two
// reads of the 512 value elements and one of the rotary ones. The block then joins the warps' sums.
template <bool Block>
__global__ void mla_attention_split_kernel(MlaAttentionArgs a) {
    const int th    = blockIdx.x;
    const int split = blockIdx.y;
    const int t     = th / a.heads;
    const int h     = th % a.heads;
    if (t >= a.tokens) { return; }

    const int seq     = a.sequences ? a.sequences[t] : a.sequence;
    const int pos     = a.positions[t];
    const int lat_dim = a.kv_lora + a.qk_rope;
    const bool swa    = a.window_size > 0;
    const std::int64_t chosen = Block ? seq * a.selection_stride : t;
    const bool indexed        = !swa && a.vis_count != nullptr && a.vis_count[chosen] > 0;
    const int cached = swa ? min(pos + 1, a.window_size) : indexed ? a.vis_count[chosen] : pos + 1;
    const int vis_n  = Block ? cached + t % a.block_rows + 1 : cached;
    const int lo     = swa ? max(0, pos - a.window_size + 1) : 0;
    const std::int32_t* vpos =
        indexed ? a.vis_pos + (Block ? chosen : std::int64_t(t) * a.top_k) : nullptr;

    const int begin = int(std::int64_t(vis_n) * split / a.splits);
    const int end   = int(std::int64_t(vis_n) * (split + 1) / a.splits);

    constexpr int kWarps = 4, kReads = 3, kValueReads = 2;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int value_words = a.kv_lora / 8, row_words = lat_dim / 8;
    const uint4* qh = reinterpret_cast<const uint4*>(a.q + std::int64_t(th) * lat_dim);
    const uint4* kc =
        reinterpret_cast<const uint4*>(a.cache + std::int64_t(seq) * a.cache_seq_stride);
    const auto eight = [](const uint4& w, float* out) {
        const std::uint32_t words[4] = {w.x, w.y, w.z, w.w};
        for (int i = 0; i < 4; ++i) {
            __half2 pair;
            pair.x         = __ushort_as_half(static_cast<unsigned short>(words[i]));
            pair.y         = __ushort_as_half(static_cast<unsigned short>(words[i] >> 16));
            out[2 * i]     = __half2float(pair.x);
            out[2 * i + 1] = __half2float(pair.y);
        }
    };
    float qv[kReads][8];
    for (int i = 0; i < kReads; ++i) {
        const int c = lane + i * 32;
        eight(c < row_words ? qh[c] : make_uint4(0U, 0U, 0U, 0U), qv[i]);
    }
    float acc[kValueReads][8] = {};
    float m_val               = -1e30F;
    float l_val               = 0.0F;
    for (int idx = begin + warp; idx < end; idx += kWarps) {
        const uint4* row;
        if (Block && idx >= cached) {
            row = reinterpret_cast<const uint4*>(a.block) +
                  std::int64_t(t - t % a.block_rows + idx - cached) * row_words;
        } else {
            const int kp   = indexed ? vpos[idx] : (lo + idx);
            const int slot = a.ring > 0 ? (kp % a.ring) : kp;
            row            = kc + std::int64_t(slot) * row_words;
        }
        float kv[kReads][8];
        float dot = 0.0F;
        for (int i = 0; i < kReads; ++i) {
            const int c = lane + i * 32;
            if (c < row_words) {
                eight(row[c], kv[i]);
                for (int e = 0; e < 8; ++e) { dot += qv[i][e] * kv[i][e]; }
            } else {
                for (int e = 0; e < 8; ++e) { kv[i][e] = 0.0F; }
            }
        }
        for (int off = 16; off > 0; off >>= 1) { dot += __shfl_xor_sync(0xffffffffU, dot, off); }
        const float score = dot * a.scale;
        const float m_new = fmaxf(m_val, score);
        const float alpha = expf(m_val - m_new);
        const float w     = expf(score - m_new);
        l_val             = l_val * alpha + w;
        for (int i = 0; i < kValueReads; ++i) {
            for (int e = 0; e < 8; ++e) { acc[i][e] = acc[i][e] * alpha + w * kv[i][e]; }
        }
        m_val = m_new;
    }

    // The warps' sums at the block's largest score.
    __shared__ float maxima[kWarps], sums[kWarps], parts[kWarps][kValueReads * 32 * 8];
    if (lane == 0) { maxima[warp] = m_val; }
    __syncthreads();
    float m_all = maxima[0];
    for (int w = 1; w < kWarps; ++w) { m_all = fmaxf(m_all, maxima[w]); }
    const float mine = expf(m_val - m_all);
    if (lane == 0) { sums[warp] = l_val * mine; }
    for (int i = 0; i < kValueReads; ++i) {
        for (int e = 0; e < 8; ++e) { parts[warp][(lane + i * 32) * 8 + e] = acc[i][e] * mine; }
    }
    __syncthreads();
    float l_all = 0.0F;
    for (int w = 0; w < kWarps; ++w) { l_all += sums[w]; }

    if (a.splits == 1) {
        const float sink  = a.sinks[h];
        const float m_fin = fmaxf(m_all, sink);
        const float s_old = expf(m_all - m_fin);
        const float denom = l_all * s_old + expf(sink - m_fin);
        const float inv   = s_old / denom;
        __nv_bfloat16* o  = a.out + std::int64_t(th) * a.kv_lora;
        for (int c = threadIdx.x; c < value_words * 8; c += blockDim.x) {
            float sum = 0.0F;
            for (int w = 0; w < kWarps; ++w) { sum += parts[w][c]; }
            o[c] = __float2bfloat16(sum * inv);
        }
    } else {
        const std::size_t stride = std::size_t(a.kv_lora) + 2;
        float* dst = a.partial + (std::size_t(th) * a.splits + split) * stride;
        if (threadIdx.x == 0) {
            dst[0] = m_all;
            dst[1] = l_all;
        }
        for (int c = threadIdx.x; c < value_words * 8; c += blockDim.x) {
            float sum = 0.0F;
            for (int w = 0; w < kWarps; ++w) { sum += parts[w][c]; }
            dst[2 + c] = sum;
        }
    }
}

__global__ void mla_attention_reduce_kernel(MlaAttentionArgs a) {
    const int th = blockIdx.x;
    if (th >= a.tokens * a.heads) { return; }
    const int h              = th % a.heads;
    const std::size_t stride = std::size_t(a.kv_lora) + 2;
    const float* base        = a.partial + std::size_t(th) * a.splits * stride;
    float m_max              = a.sinks[h];
    for (int s = 0; s < a.splits; ++s) { m_max = fmaxf(m_max, base[s * stride]); }
    float denom = expf(a.sinks[h] - m_max);
    for (int s = 0; s < a.splits; ++s) {
        const float ms = base[s * stride];
        const float ls = base[s * stride + 1];
        if (ls > 0.0F) { denom += ls * expf(ms - m_max); }
    }
    __nv_bfloat16* o = a.out + std::int64_t(th) * a.kv_lora;
    for (int c = threadIdx.x; c < a.kv_lora; c += blockDim.x) {
        float sum = 0.0F;
        for (int s = 0; s < a.splits; ++s) {
            const float ms = base[s * stride];
            const float ls = base[s * stride + 1];
            if (ls > 0.0F) { sum += base[s * stride + 2 + c] * expf(ms - m_max); }
        }
        o[c] = __float2bfloat16(sum / denom);
    }
}

// The latent rows of each token's selected positions, side by side: rows[t][i] =
// cache[vis_pos[t][i]] for i < vis_count[t]; the rows past them are zero.
__global__ void mla_gather_rows_kernel(const __half* __restrict__ cache,
                                       const std::int32_t* __restrict__ vis_pos,
                                       const std::int32_t* __restrict__ vis_count, int top_k,
                                       int row_words, uint2* __restrict__ rows) {
    const int t = blockIdx.y, i = blockIdx.x * blockDim.y + threadIdx.y;
    if (i >= top_k) { return; }
    const bool held   = i < vis_count[t];
    const uint2* from = reinterpret_cast<const uint2*>(cache) +
                        (held ? std::int64_t(vis_pos[std::int64_t(t) * top_k + i]) * row_words : 0);
    uint2* to         = rows + (std::int64_t(t) * top_k + i) * row_words;
    for (int c = threadIdx.x; c < row_words; c += blockDim.x) {
        to[c] = held ? from[c] : make_uint2(0U, 0U);
    }
}

// The FP16 weights, times kMlaWeightScale, of one query a block over the scores of `keys` keys
// (FP32, before the scale) with the head's sink. Token t sees keys [lo, hi): with vis_count its
// first vis_count[t]; else the last window_size ones up to key first_key + t (window_size 0: all
// of them).
constexpr float kMlaWeightScale = 32768.0F;

struct MlaWeightArgs {
    const float* scores;
    __half* weights;
    int keys, heads, first_key, window_size;
    const std::int32_t* vis_count;
    const float* sinks;
    float scale;
};

__global__ void mla_prompt_weights_kernel(MlaWeightArgs a) {
    const int th = blockIdx.x, t = th / a.heads;
    int lo = 0, hi = 0;
    if (a.vis_count != nullptr) {
        hi = a.vis_count[t];
    } else {
        hi = a.first_key + t + 1;
        lo = a.window_size > 0 ? max(0, hi - a.window_size) : 0;
    }
    const float* s   = a.scores + std::int64_t(th) * a.keys;
    __half* w        = a.weights + std::int64_t(th) * a.keys;
    const float sink = a.sinks[th % a.heads];
    __shared__ float smem[8];
    float best = sink;
    for (int j = threadIdx.x; j < hi; j += blockDim.x) {
        if (j >= lo) { best = fmaxf(best, s[j] * a.scale); }
    }
    for (int i = 16; i > 0; i >>= 1) { best = fmaxf(best, __shfl_xor_sync(0xffffffffU, best, i)); }
    if ((threadIdx.x & 31) == 0) { smem[threadIdx.x >> 5] = best; }
    __syncthreads();
    for (int i = 0; i < blockDim.x / 32; ++i) { best = fmaxf(best, smem[i]); }
    __syncthreads();
    float sum = 0.0F;
    for (int j = threadIdx.x; j < hi; j += blockDim.x) {
        if (j >= lo) { sum += expf(s[j] * a.scale - best); }
    }
    const float k = kMlaWeightScale / (block_sum(sum, smem) + expf(sink - best));
    for (int j = threadIdx.x; j < a.keys; j += blockDim.x) {
        w[j] = __float2half(j >= lo && j < hi ? expf(s[j] * a.scale - best) * k : 0.0F);
    }
}

__global__ void mla_gate_mul_kernel(const float* __restrict__ attn, const float* __restrict__ gate,
                                    std::int64_t total, __nv_bfloat16* __restrict__ out) {
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < total) { out[i] = __float2bfloat16(attn[i] * sigmoid_f(gate[i])); }
}

__global__ void engram_norm_kernel(const float* __restrict__ rows, int tokens, int n_cols,
                                   int head_dim, const float* __restrict__ lookup_norm,
                                   const std::uint8_t* __restrict__ valid,
                                   __nv_bfloat16* __restrict__ out) {
    const int tc = blockIdx.x;
    if (tc >= tokens * n_cols) { return; }
    const int t    = tc / n_cols;
    const int col  = tc % n_cols;
    const bool ok  = valid == nullptr || valid[t] != 0;
    const float* vals  = rows + std::int64_t(tc) * head_dim;
    __nv_bfloat16* dst = out + std::int64_t(tc) * head_dim;
    if (!ok) {
        for (int i = threadIdx.x; i < head_dim; i += blockDim.x) { dst[i] = __float2bfloat16(0.0F); }
        return;
    }
    __shared__ float rsmem[8];
    float sq = 0.0F;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) { sq += vals[i] * vals[i]; }
    const float inv_rms = rsqrtf(block_sum(sq, rsmem) / float(head_dim) + kEngramEps);
    const float* ln     = lookup_norm + std::int64_t(col) * head_dim;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        dst[i] = __float2bfloat16(vals[i] * inv_rms * ln[i]);
    }
}

__global__ void engram_apply_kernel(EngramApplyArgs a) {
    const int t = blockIdx.x;
    if (t >= a.tokens) { return; }
    if (a.valid != nullptr && a.valid[t] == 0) { return; }
    const int S   = a.streams;
    const int H   = a.hidden;
    float* ht     = a.h + std::int64_t(t) * S * H;
    const float* kvt = a.kv + std::int64_t(t) * (S + 1) * H;
    const float* val_in = kvt + std::int64_t(S) * H;
    const float* val_b  = a.kv_b + std::int64_t(S) * H;
    __shared__ float smem[8];

    // RMS of value + bias
    float vsq = 0.0F;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        const float v = val_in[i] + val_b[i];
        vsq += v * v;
    }
    const float v_inv_rms = rsqrtf(block_sum(vsq, smem) / float(H) + kEngramEps);
    const float inv_sqrt_h = rsqrtf(float(H));

    for (int s = 0; s < S; ++s) {
        float* hs        = ht + std::int64_t(s) * H;
        const float* ks  = kvt + std::int64_t(s) * H;
        const float* kb  = a.kv_b + std::int64_t(s) * H;
        const float* gw  = a.gate_w + std::int64_t(s) * H;
        const float* hcs = a.hc_scale + std::int64_t(s) * H;
        float hsq = 0.0F, ksq = 0.0F, dot = 0.0F;
        for (int i = threadIdx.x; i < H; i += blockDim.x) {
            const float hv = hs[i];
            const float kv = ks[i] + kb[i];
            hsq += hv * hv;
            ksq += kv * kv;
            dot += hv * kv * gw[i];
        }
        const float h_inv = rsqrtf(block_sum(hsq, smem) / float(H) + kEngramEps);
        const float k_inv = rsqrtf(block_sum(ksq, smem) / float(H) + kEngramEps);
        const float d_val = block_sum(dot, smem) * h_inv * k_inv * inv_sqrt_h;
        const float mag   = sqrtf(fmaxf(fabsf(d_val), 1e-6F));
        const float g     = sigmoid_f(d_val < 0.0F ? -mag : mag);
        for (int i = threadIdx.x; i < H; i += blockDim.x) {
            const float sig = (val_in[i] + val_b[i]) * v_inv_rms * a.pre_gamma[i];
            hs[i] += sig * (g + hcs[i]);
        }
    }
}

// One block per token, one thread per expert: the experts are ranked by score plus bias (larger
// first, lower id on ties) among each warp's best top_k (ops/common/route_rank.cuh), and the best
// top_k's scores are renormalized over their sum times `scale`.
__global__ void route_sigmoid_bias_kernel(const float* __restrict__ logits,
                                          const float* __restrict__ bias, int tokens, int experts,
                                          int top_k, float scale, std::int32_t* __restrict__ ids,
                                          float* __restrict__ weights, ExpertRouteBias held) {
    const int t = blockIdx.x, e = threadIdx.x, warp = e >> 5;
    if (t >= tokens) { return; }
    extern __shared__ float s_values[]; // the candidates' values and ids, the chosen scores and ids
    const int candidates = (blockDim.x >> 5) * top_k;
    int* s_ids           = reinterpret_cast<int*>(s_values + candidates);
    float* s_scores      = s_values + 2 * candidates;
    int* s_chosen        = reinterpret_cast<int*>(s_scores + top_k);
    const bool real      = e < experts;
    const float score    = real ? sigmoid_f(logits[std::int64_t(t) * experts + e]) : 0.0F;
    const float value    = real ? ops::route_order(score + (bias != nullptr ? bias[e] : 0.0F) +
                                                   expert_route_bonus(held, e))
                                : -INFINITY;
    const int place      = ops::warp_route_rank(value);
    if (place < top_k) {
        s_values[warp * top_k + place] = value;
        s_ids[warp * top_k + place]    = e;
    }
    __syncthreads();
    if (real && place < top_k) {
        const int rank = ops::candidate_route_rank(s_values, s_ids, candidates, value, e);
        if (rank < top_k) {
            s_scores[rank] = score;
            s_chosen[rank] = e;
        }
    }
    __syncthreads();
    if (e < top_k) {
        float sum = 0.0F;
        for (int k = 0; k < top_k; ++k) { sum += s_scores[k]; }
        ids[t * top_k + e]     = s_chosen[e];
        weights[t * top_k + e] = s_scores[e] * (scale / fmaxf(sum, 1e-20F));
    }
}

__global__ void swiglu_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                              std::int64_t total, __nv_bfloat16* __restrict__ out) {
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < total) { out[i] = __float2bfloat16(silu_f(gate[i]) * up[i]); }
}

__global__ void clamped_swiglu_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                      std::int64_t x_stride, int rows,
                                      int width, float limit, const float* __restrict__ scale,
                                      int per_token, __nv_bfloat16* __restrict__ out,
                                      std::int64_t out_stride) {
    const int r = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows || i >= width) { return; }
    const float sc = scale != nullptr ? scale[r / per_token] : 1.0F;
    const std::int64_t at = std::int64_t(r) * x_stride + i;
    const float g         = fminf(gate[at] * sc, limit);
    const float u         = fminf(fmaxf(up[at] * sc, -limit), limit);
    // silu.h's SiLU, which the CPU's share of the decode misses computes bit for bit
    // (gguf_cpu_clamped_swiglu_bf16 without BF16 inputs).
    out[std::int64_t(r) * out_stride + i] = __float2bfloat16(ops::portable_silu(g) * u);
}

__global__ void moe_combine_replace_kernel(float* __restrict__ y, int tokens, int width,
                                           const float* __restrict__ rows,
                                           const float* __restrict__ weights, int top_k,
                                           const unsigned long long* __restrict__ fixed) {
    const std::int64_t idx   = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t total = std::int64_t(tokens) * width;
    if (idx >= total) { return; }
    if (fixed != nullptr) {
        y[idx] = static_cast<float>(static_cast<double>(static_cast<long long>(fixed[idx])) *
                                    (1.0 / 4294967296.0));
        return;
    }
    const int t = int(idx / width);
    const int i = int(idx % width);
    float acc   = 0.0F;
    for (int k = 0; k < top_k; ++k) {
        acc += weights[t * top_k + k] * rows[std::int64_t(t * top_k + k) * width + i];
    }
    y[idx] = acc;
}

__global__ void add_fixed_kernel(unsigned long long* __restrict__ sums,
                                 const unsigned long long* __restrict__ products,
                                 const std::int32_t* __restrict__ flag, std::int64_t n) {
    if (*flag == 0) { return; }
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) { sums[i] += products[i]; }
}

__global__ void add_f32_kernel(float* __restrict__ dst, const float* __restrict__ src,
                               std::int64_t n) {
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) { dst[i] += src[i]; }
}

__global__ void guard_columns_kernel(__nv_bfloat16* __restrict__ x, int rows, int columns,
                                     float* __restrict__ scale) {
    const int c = blockIdx.x;
    if (c >= columns) { return; }
    __nv_bfloat16* col = x + std::int64_t(c) * rows;
    float max_sum      = 0.0F;
    for (int base = (threadIdx.x / 8) * 32; base < rows; base += (blockDim.x / 8) * 32) {
        const int sub = (threadIdx.x & 7) * 4;
        float s       = 0.0F;
        for (int j = 0; j < 4; ++j) { s += __bfloat162float(col[base + sub + j]); }
        s += __shfl_xor_sync(0xffffffffU, s, 1);
        s += __shfl_xor_sync(0xffffffffU, s, 2);
        s += __shfl_xor_sync(0xffffffffU, s, 4);
        max_sum = fmaxf(max_sum, fabsf(s));
    }
    __shared__ float smem[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    max_sum        = warp_max(max_sum);
    if (lane == 0) { smem[warp] = max_sum; }
    __syncthreads();
    const int warps = (blockDim.x + 31) >> 5;
    if (warp == 0) {
        float m = lane < warps ? smem[lane] : 0.0F;
        m       = warp_max(m);
        if (lane == 0) { smem[0] = m; }
    }
    __syncthreads();
    const int k = f16_sum_exponent(smem[0]);
    if (threadIdx.x == 0) { scale[c] = ldexpf(1.0F, k); }
    if (k > 0) {
        const float inv = ldexpf(1.0F, -k);
        for (int i = threadIdx.x; i < rows; i += blockDim.x) {
            col[i] = __float2bfloat16(__bfloat162float(col[i]) * inv);
        }
    }
}

__global__ void unscale_columns_kernel(float* __restrict__ out, std::int64_t stride, int rows,
                                       int columns, const float* __restrict__ scale) {
    const int c = blockIdx.y;
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= columns || r >= rows) { return; }
    const float sc = scale[c];
    if (sc != 1.0F) { out[std::int64_t(c) * stride + r] *= sc; }
}

__global__ void f32_to_bf16_kernel(const float* __restrict__ in, __nv_bfloat16* __restrict__ out,
                                   std::int64_t n) {
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) { out[i] = __float2bfloat16(in[i]); }
}

__global__ void norm_pairs_kernel(const float* __restrict__ a, std::int64_t a_stride,
                                  const float* __restrict__ wa, const float* __restrict__ b,
                                  const float* __restrict__ wb, int width, float eps,
                                  __nv_bfloat16* __restrict__ out) {
    const int t = blockIdx.x, half = blockIdx.y;
    const float* row =
        half == 0 ? a + std::int64_t(t) * a_stride : b + std::int64_t(t) * width;
    const float* w = half == 0 ? wa : wb;
    float sq       = 0.0F;
    for (int i = threadIdx.x; i < width; i += blockDim.x) { sq += row[i] * row[i]; }
    __shared__ float smem[8];
    const float inv_rms = rsqrtf(block_sum(sq, smem) / float(width) + eps);
    __nv_bfloat16* to   = out + (2 * std::int64_t(t) + half) * width;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        to[i] = __float2bfloat16(row[i] * inv_rms * w[i]);
    }
}

__global__ void add_gated_rows_kernel(float* __restrict__ h, const float* __restrict__ rows,
                                      const float* __restrict__ gates, int block_rows, int width) {
    const int t = blockIdx.x, r = blockIdx.y;
    float* to          = h + (std::int64_t(t) * block_rows + r) * width;
    const float* from  = rows + std::int64_t(t) * width;
    const float* gated = gates + std::int64_t(r) * width;
    for (int i = threadIdx.x; i < width; i += blockDim.x) { to[i] += gated[i] * from[i]; }
}

__global__ void draft_confidence_kernel(DraftConfidenceArgs a) {
    const int t         = blockIdx.x;
    const float* hidden = a.hidden + std::int64_t(t) * a.hidden_stride;
    const float* raw    = a.raw + std::int64_t(t) * a.rank;
    float sum           = 0.0F;
    for (int i = threadIdx.x; i < a.width; i += blockDim.x) { sum += hidden[i] * a.weight[i]; }
    for (int i = threadIdx.x; i < a.rank; i += blockDim.x) {
        const float low = raw[i] * *a.scale;
        sum += low * a.weight[a.width + i];
        a.low[std::int64_t(t) * a.rank + i] = __float2bfloat16(low);
    }
    __shared__ float smem[8];
    const float total = block_sum(sum, smem);
    if (threadIdx.x == 0) { a.confidence[t] = sigmoid_f(total + *a.bias); }
}

__global__ void add_base_logits_kernel(float* __restrict__ logits,
                                       const __nv_bfloat16* __restrict__ base,
                                       std::int64_t base_stride, int width) {
    const int t = blockIdx.y, v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v < width) {
        logits[std::int64_t(t) * width + v] += __bfloat162float(base[t * base_stride + v]);
    }
}

} // namespace

void gemm_f32(int m, int n, int k, const float* w, const float* x, float* out,
              cudaStream_t stream) {
    if (m <= 0 || n <= 0 || k <= 0) { return; }
    if (n <= kGemvRows) {
        gemv_f32_kernel<<<m, 256, 0, stream>>>(m, n, k, w, x, out);
        NINFER_CUDA_CHECK(cudaGetLastError());
        return;
    }
    const ops::detail::CublasCall blas(stream);
    const float alpha = 1.0F, beta = 0.0F;
    if (cublasSgemm(blas.handle(), CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &alpha, w, k, x, k, &beta, out,
                    m) != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("hy4_flash: cublasSgemm failed");
    }
}

void gemm_bf16_f32(int m, int n, int k, const __nv_bfloat16* w, const __nv_bfloat16* x, float* out,
                   cudaStream_t stream) {
    if (m <= 0 || n <= 0 || k <= 0) { return; }
    if (ops::detail::bf16_lt::try_projection(x, w, out, n, m, k, m, CUDA_R_32F, stream)) {
        return;
    }
    const ops::detail::CublasCall blas(stream);
    const float alpha = 1.0F, beta = 0.0F;
    if (cublasGemmEx(blas.handle(), CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &alpha, w,
                     CUDA_R_16BF, k, x, CUDA_R_16BF, k, &beta, out, CUDA_R_32F, m,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("hy4_flash: cublasGemmEx (bf16->f32) failed");
    }
}

void gemm_bf16_bf16(int m, int n, int k, const __nv_bfloat16* w, const __nv_bfloat16* x,
                    __nv_bfloat16* out, cudaStream_t stream) {
    if (m <= 0 || n <= 0 || k <= 0) { return; }
    if (ops::detail::bf16_lt::try_projection(x, w, out, n, m, k, m, CUDA_R_16BF, stream)) {
        return;
    }
    const ops::detail::CublasCall blas(stream);
    const float alpha = 1.0F, beta = 0.0F;
    if (cublasGemmEx(blas.handle(), CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &alpha, w,
                     CUDA_R_16BF, k, x, CUDA_R_16BF, k, &beta, out, CUDA_R_16BF, m,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("hy4_flash: cublasGemmEx (bf16->bf16) failed");
    }
}

void batched_head_gemm_bf16_f32(int tokens, int heads, int n, int k, const __nv_bfloat16* a,
                                int a_head_stride, int a_token_stride, const __nv_bfloat16* b,
                                float* out, int out_head_stride, int out_token_stride,
                                cudaStream_t stream, bool b_by_input,
                                std::int64_t b_head_stride) {
    if (tokens <= 0 || heads <= 0) { return; }
    // Column-major view: B_h is [k, n] (stored row-major [n, k] => OP_T, lda=k), or with
    // `b_by_input` [n, k] (row-major [k, n] => OP_N, lda=n),
    // A_h is [k, tokens] (lda=a_token_stride, strideA=a_head_stride),
    // C_h is [n, tokens] (ldc=out_token_stride, strideC=out_head_stride).
    const ops::detail::CublasCall blas(stream);
    const float alpha = 1.0F, beta = 0.0F;
    if (cublasGemmStridedBatchedEx(blas.handle(), b_by_input ? CUBLAS_OP_N : CUBLAS_OP_T,
                                   CUBLAS_OP_N, n, tokens, k, &alpha, b, CUDA_R_16BF,
                                   b_by_input ? n : k,
                                   b_head_stride != 0 ? b_head_stride : std::int64_t(n) * k, a,
                                   CUDA_R_16BF,
                                   a_token_stride, a_head_stride, &beta, out, CUDA_R_32F,
                                   out_token_stride, out_head_stride, heads, CUBLAS_COMPUTE_32F,
                                   CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("hy4_flash: cublasGemmStridedBatchedEx failed");
    }
}

void place_rows(const __nv_bfloat16* rows, int count, int hidden, float* h, std::int64_t stride,
                cudaStream_t stream) {
    const std::int64_t n = std::int64_t(count) * hidden;
    if (n <= 0) { return; }
    place_rows_kernel<<<int((n + 255) / 256), 256, 0, stream>>>(rows, n, hidden, h, stride);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void expand_streams(float* h, int tokens, int streams, int hidden, cudaStream_t stream) {
    const std::int64_t total = std::int64_t(tokens) * hidden;
    expand_streams_kernel<<<int((total + 255) / 256), 256, 0, stream>>>(h, tokens, streams, hidden);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

std::size_t ihc_mix_scratch_floats(int tokens, int streams) {
    return std::size_t(tokens) * (2 * streams + 1) * kIhcSplitK;
}

void ihc_mix_split(const IhcMixArgs& args, cudaStream_t stream) {
    const int m = 2 * args.streams;
    const int k = args.streams * args.hidden;
    if (args.tokens <= kGemvRows) {
        dim3 grid(m, kIhcSplitK);
        ihc_mix_splitk_kernel<<<grid, 256, 0, stream>>>(m, args.tokens, k, args.fn, args.h,
                                                        args.scratch);
        NINFER_CUDA_CHECK(cudaGetLastError());
        ihc_splitk_reduce_kernel<<<args.tokens, 32, 0, stream>>>(
            args.tokens, args.streams, args.hidden, args.scratch, args.scale, args.base,
            args.rms_eps, args.hc_eps, args.hc_mag, args.pre, args.post);
        NINFER_CUDA_CHECK(cudaGetLastError());
        return;
    }
    gemm_f32(m, args.tokens, k, args.fn, args.h, args.scratch, stream);
    ihc_split_wide_kernel<<<args.tokens, 256, 0, stream>>>(
        args.h, args.scratch, args.tokens, args.streams, args.hidden, args.scale, args.base,
        args.rms_eps, args.hc_eps, args.hc_mag, args.pre, args.post);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void ihc_head_norm(const float* h, const float* fn, const float* scale, const float* base,
                   const float* output_norm, float* scratch, int tokens, int streams, int hidden,
                   float rms_eps, float hc_eps, __nv_bfloat16* out, float* out_f32,
                   cudaStream_t stream) {
    float* mixes = scratch;
    float* pre   = scratch + std::size_t(tokens) * streams;
    gemm_f32(streams, tokens, streams * hidden, fn, h, mixes, stream);
    ihc_head_pre_kernel<<<tokens, 256, 0, stream>>>(h, mixes, tokens, streams, hidden, scale, base,
                                                    rms_eps, hc_eps, pre);
    NINFER_CUDA_CHECK(cudaGetLastError());
    ihc_pre_norm(h, pre, output_norm, tokens, streams, hidden, rms_eps, out, out_f32, stream);
}

void ihc_pre_norm(const float* h, const float* pre, const float* w, int tokens, int streams,
                  int hidden, float rms_eps, __nv_bfloat16* out, float* out_f32,
                  cudaStream_t stream, float* guard_scale) {
    if (guard_scale != nullptr) {
        ihc_pre_norm_kernel<true><<<tokens, 256, 0, stream>>>(
            h, pre, w, tokens, streams, hidden, rms_eps, out, out_f32, guard_scale);
    } else {
        ihc_pre_norm_kernel<false><<<tokens, 256, 0, stream>>>(
            h, pre, w, tokens, streams, hidden, rms_eps, out, out_f32, nullptr);
    }
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void ihc_post(float* h, const float* y, const float* post, int tokens, int streams, int hidden,
              cudaStream_t stream) {
    const std::int64_t total = std::int64_t(tokens) * hidden;
    ihc_post_kernel<<<int((total + 255) / 256), 256, 0, stream>>>(h, y, post, tokens, streams,
                                                                  hidden);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void rms_rows(const float* x, std::int64_t x_stride, int n, int tokens, const float* w, float eps,
              __nv_bfloat16* out, float* out_f32, cudaStream_t stream) {
    rms_rows_kernel<<<tokens, 256, 0, stream>>>(x, x_stride, n, tokens, w, eps, out, out_f32);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void rotate_heads_f32(float* x, int tokens, int heads, int dim, int rope_dim,
                      const std::int32_t* positions, const float* freq, cudaStream_t stream,
                      RopeAxes axes) {
    const std::int64_t n = std::int64_t(tokens) * heads * (rope_dim >> 1);
    rotate_heads_f32_kernel<<<int((n + 255) / 256), 256, 0, stream>>>(
        x, tokens, heads, dim, rope_dim, positions, freq, axes);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void split_rotate_q(const float* q, int tokens, int heads, int qk_nope, int qk_rope,
                    const std::int32_t* positions, const float* freq, __nv_bfloat16* q_nope_bf16,
                    float* q_pe_out, cudaStream_t stream, RopeAxes axes) {
    split_rotate_q_kernel<<<tokens * heads, 256, 0, stream>>>(
        q, tokens, heads, qk_nope, qk_rope, positions, freq, q_nope_bf16, q_pe_out, axes);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void pack_absorbed_q(const float* q_abs, const float* q_pe, int tokens, int heads, int kv_lora,
                     int qk_rope, __half* out_q, cudaStream_t stream) {
    pack_absorbed_q_kernel<<<tokens * heads, 256, 0, stream>>>(
        q_abs, q_pe, tokens, heads, kv_lora, qk_rope, out_q);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void mla_kv_post(const MlaKvPostArgs& args, cudaStream_t stream) {
    if (args.basis.rounds > 0) {
        const std::size_t shared = 2 * sizeof(float) * std::size_t(args.kv_lora);
        mla_kv_post_kernel<true><<<args.tokens, 256, shared, stream>>>(args);
    } else {
        mla_kv_post_kernel<false><<<args.tokens, 256, 0, stream>>>(args);
    }
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void indexer_pool_update(const IndexerPoolArgs& args, cudaStream_t stream) {
    const std::size_t shmem = (std::size_t(args.index_dim) + 8) * sizeof(float);
    indexer_pool_complete_kernel<<<args.tokens, 128, shmem, stream>>>(args);
    NINFER_CUDA_CHECK(cudaGetLastError());
    indexer_tail_store_kernel<<<args.tokens, 128, 0, stream>>>(args);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void indexer_scores(const IndexerScoreArgs& args, cudaStream_t stream) {
    if (args.width <= 0 || args.tokens <= 0) { return; }
    dim3 block(32, 4);
    dim3 grid((args.width + 3) / 4, args.tokens);
    indexer_scores_kernel<<<grid, block, 0, stream>>>(args);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

namespace {

// A tile of a prompt's indexer scores.
constexpr int kIndexerTokens = 64;
constexpr int kIndexerPools  = 8192;

} // namespace

std::size_t indexer_prompt_scores_bytes(int index_heads, int index_dim) {
    return (std::size_t(index_dim) + std::size_t(kIndexerTokens) * index_heads) * kIndexerPools *
           sizeof(float);
}

void indexer_prompt_scores(const IndexerScoreArgs& args, int first_position, int first_token,
                           void* workspace, std::size_t workspace_bytes, cudaStream_t stream) {
    if (args.sequences != nullptr || first_position < 0 || first_token < 0 ||
        workspace_bytes < indexer_prompt_scores_bytes(args.index_heads, args.index_dim)) {
        throw std::invalid_argument("hy4_flash indexer_prompt_scores: invalid call");
    }
    const __half* pools = args.pool_cache + std::int64_t(args.sequence) * args.pool_seq_stride;
    auto* keys          = static_cast<float*>(workspace);
    float* dots         = keys + std::int64_t(kIndexerPools) * args.index_dim;
    const int complete  = (first_position + args.tokens - 1) / args.kpool;
    for (int p = 0; p < complete; p += kIndexerPools) {
        const int count      = std::min(kIndexerPools, complete - p);
        const std::int64_t n = std::int64_t(count) * args.index_dim;
        half_to_f32_kernel<<<unsigned((n + 255) / 256), 256, 0, stream>>>(
            pools + std::int64_t(p) * args.index_dim, keys, n);
        NINFER_CUDA_CHECK(cudaGetLastError());
        for (int t = first_token; t < args.tokens; t += kIndexerTokens) {
            const int rows = std::min(kIndexerTokens, args.tokens - t);
            gemm_f32(count, rows * args.index_heads, args.index_dim, keys,
                     args.iq + std::int64_t(t) * args.index_heads * args.index_dim, dots, stream);
            const dim3 grid((count + 255) / 256, rows);
            indexer_fold_kernel<<<grid, 256, 0, stream>>>(
                {dots, args.weights + std::int64_t(t) * args.index_heads, args.weight_scale,
                 args.index_heads, count, p, first_position + t, args.kpool,
                 args.scores + std::int64_t(t) * args.width, args.width});
            NINFER_CUDA_CHECK(cudaGetLastError());
        }
    }
}

void indexer_select_pools(const float* scores, int width, int tokens, const std::int32_t* positions,
                          int kpool, int top_k, bool select_tail, std::int32_t* out_pos,
                          std::int32_t* out_count, cudaStream_t stream) {
    indexer_select_pools_kernel<<<tokens, 256, 0, stream>>>(
        scores, width, tokens, positions, kpool, top_k, select_tail, out_pos, out_count);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

std::size_t mla_attention_workspace_floats(int tokens, int heads, int kv_lora, int splits) {
    return std::size_t(tokens) * heads * splits * (std::size_t(kv_lora) + 2);
}

void mla_attention(const MlaAttentionArgs& args, cudaStream_t stream) {
    if (args.kv_lora % 8 != 0 || args.kv_lora > 512 || args.qk_rope % 8 != 0 ||
        args.kv_lora + args.qk_rope > 768 || args.splits < 1) {
        throw std::invalid_argument("hy4_flash mla_attention: unsupported latent rows");
    }
    const int th = args.tokens * args.heads;
    dim3 grid(th, args.splits);
    if (args.block != nullptr) {
        mla_attention_split_kernel<true><<<grid, 128, 0, stream>>>(args);
    } else {
        mla_attention_split_kernel<false><<<grid, 128, 0, stream>>>(args);
    }
    NINFER_CUDA_CHECK(cudaGetLastError());
    if (args.splits > 1) {
        mla_attention_reduce_kernel<<<th, 256, 0, stream>>>(args);
        NINFER_CUDA_CHECK(cudaGetLastError());
    }
}

namespace {

// Tokens a group: those that share a run of keys, and those that gather keys of their own.
constexpr int kMlaRunTokens    = 64;
constexpr int kMlaGatherTokens = 16;

std::size_t mla_aligned(std::size_t bytes) { return (bytes + 255) / 256 * 256; }

// A group's scores, weights and FP32 output behind its keys.
struct MlaGroup {
    __half* keys;
    float* scores;
    __half* weights;
    float* out;
};

std::size_t mla_group_bytes(int tokens, int heads, int kv_lora, int row, int keys, int key_rows) {
    const std::size_t cells = std::size_t(tokens) * heads;
    return mla_aligned(std::size_t(key_rows) * row * 2) + mla_aligned(cells * keys * 4) +
           mla_aligned(cells * keys * 2) + mla_aligned(cells * kv_lora * 4);
}

MlaGroup mla_group(void* workspace, int tokens, int heads, int row, int keys, int key_rows) {
    auto* at                = static_cast<std::uint8_t*>(workspace);
    const std::size_t cells = std::size_t(tokens) * heads;
    MlaGroup g{};
    g.keys = reinterpret_cast<__half*>(at);
    at += mla_aligned(std::size_t(key_rows) * row * 2);
    g.scores = reinterpret_cast<float*>(at);
    at += mla_aligned(cells * keys * 4);
    g.weights = reinterpret_cast<__half*>(at);
    at += mla_aligned(cells * keys * 2);
    g.out = reinterpret_cast<float*>(at);
    return g;
}

void mla_product(cublasOperation_t left, int m, int n, int k, float alpha, const __half* a, int lda,
                 std::int64_t stride_a, const __half* b, int ldb, std::int64_t stride_b, float* c,
                 int ldc, std::int64_t stride_c, int batch, cudaStream_t stream) {
    const ops::detail::CublasCall blas(stream);
    const float beta          = 0.0F;
    const cublasStatus_t done = cublasGemmStridedBatchedEx(
        blas.handle(), left, CUBLAS_OP_N, m, n, k, &alpha, a, CUDA_R_16F, lda, stride_a, b,
        CUDA_R_16F, ldb, stride_b, &beta, c, CUDA_R_32F, ldc, stride_c, batch, CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT);
    if (done != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("hy4_flash: the prompt attention's cuBLAS product failed");
    }
}

} // namespace

std::size_t mla_prompt_attention_bytes(int heads, int kv_lora, int qk_rope, int keys) {
    const int row = kv_lora + qk_rope;
    return std::max(
        mla_group_bytes(kMlaRunTokens, heads, kv_lora, row, keys + kMlaRunTokens - 1,
                        keys + kMlaRunTokens - 1),
        mla_group_bytes(kMlaGatherTokens, heads, kv_lora, row, keys, keys * kMlaGatherTokens));
}

void mla_prompt_attention(const MlaPromptArgs& a, void* workspace, std::size_t workspace_bytes,
                          cudaStream_t stream) {
    const int row    = a.kv_lora + a.qk_rope;
    const int widest = a.window_size > 0 ? a.window_size : std::max(a.top_k, a.dense_below);
    if (a.tokens <= 0 || a.heads <= 0 || row % 4 != 0 || widest <= 0 || a.first_position < 0 ||
        (a.ring > 0 && a.ring < a.window_size - 1 + a.tokens) ||
        workspace_bytes < mla_prompt_attention_bytes(a.heads, a.kv_lora, a.qk_rope, widest)) {
        throw std::invalid_argument("hy4_flash mla_prompt_attention: invalid call");
    }
    const auto finish = [&](const MlaWeightArgs& w, const __half* values, std::int64_t stride_v,
                            const MlaGroup& g, int t0, int count, int batch) {
        const int cells = count * a.heads;
        mla_prompt_weights_kernel<<<cells, 256, 0, stream>>>(w);
        NINFER_CUDA_CHECK(cudaGetLastError());
        const int queries = cells / batch;
        mla_product(CUBLAS_OP_N, a.kv_lora, queries, w.keys, 1.0F / kMlaWeightScale, values, row,
                    stride_v, g.weights, w.keys, std::int64_t(queries) * w.keys, g.out, a.kv_lora,
                    std::int64_t(queries) * a.kv_lora, batch, stream);
        f32_to_bf16(g.out, a.out + std::int64_t(t0) * a.heads * a.kv_lora,
                    std::int64_t(cells) * a.kv_lora, stream);
    };
    // The tokens whose keys are one run.
    const int runs =
        a.window_size > 0 ? a.tokens : std::clamp(a.dense_below - a.first_position, 0, a.tokens);
    for (int t0 = 0; t0 < runs; t0 += kMlaRunTokens) {
        const int count     = std::min(kMlaRunTokens, runs - t0);
        const int first     = a.first_position + t0;
        const int lo        = a.window_size > 0 ? std::max(0, first - a.window_size + 1) : 0;
        const int keys      = first + count - lo;
        const MlaGroup g    = mla_group(workspace, kMlaRunTokens, a.heads, row,
                                        widest + kMlaRunTokens - 1, widest + kMlaRunTokens - 1);
        const int slot      = a.ring > 0 ? lo % a.ring : lo;
        const __half* where = a.cache + std::int64_t(slot) * row;
        if (a.ring > 0 && slot + keys > a.ring) {
            const std::size_t ahead = std::size_t(a.ring - slot) * row;
            NINFER_CUDA_CHECK(
                cudaMemcpyAsync(g.keys, where, ahead * 2, cudaMemcpyDeviceToDevice, stream));
            NINFER_CUDA_CHECK(cudaMemcpyAsync(g.keys + ahead, a.cache,
                                              std::size_t(slot + keys - a.ring) * row * 2,
                                              cudaMemcpyDeviceToDevice, stream));
            where = g.keys;
        }
        const int cells = count * a.heads;
        mla_product(CUBLAS_OP_T, keys, cells, row, 1.0F, where, row, 0,
                    a.q + std::int64_t(t0) * a.heads * row, row, 0, g.scores, keys, 0, 1, stream);
        finish({g.scores, g.weights, keys, a.heads, first - lo, a.window_size, nullptr, a.sinks,
                a.scale},
               where, 0, g, t0, count, 1);
    }
    for (int t0 = runs; t0 < a.tokens; t0 += kMlaGatherTokens) {
        const int count  = std::min(kMlaGatherTokens, a.tokens - t0);
        const MlaGroup g = mla_group(workspace, kMlaGatherTokens, a.heads, row, a.top_k,
                                     a.top_k * kMlaGatherTokens);
        const dim3 grid((a.top_k + 7) / 8, count), block(32, 8);
        mla_gather_rows_kernel<<<grid, block, 0, stream>>>(
            a.cache, a.vis_pos + std::int64_t(t0) * a.top_k, a.vis_count + t0, a.top_k, row / 4,
            reinterpret_cast<uint2*>(g.keys));
        NINFER_CUDA_CHECK(cudaGetLastError());
        const std::int64_t token = std::int64_t(a.top_k) * row;
        mla_product(CUBLAS_OP_T, a.top_k, a.heads, row, 1.0F, g.keys, row, token,
                    a.q + std::int64_t(t0) * a.heads * row, row, std::int64_t(a.heads) * row,
                    g.scores, a.top_k, std::int64_t(a.heads) * a.top_k, count, stream);
        finish({g.scores, g.weights, a.top_k, a.heads, 0, 0, a.vis_count + t0, a.sinks, a.scale},
               g.keys, token, g, t0, count, count);
    }
}

void mla_gate_mul(const float* attn, const float* gate, int tokens, int width, __nv_bfloat16* out,
                  cudaStream_t stream) {
    const std::int64_t total = std::int64_t(tokens) * width;
    mla_gate_mul_kernel<<<int((total + 255) / 256), 256, 0, stream>>>(attn, gate, total, out);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void engram_norm(const float* rows, int tokens, int n_cols, int head_dim, const float* lookup_norm,
                 const std::uint8_t* valid, __nv_bfloat16* out, cudaStream_t stream) {
    engram_norm_kernel<<<tokens * n_cols, 128, 0, stream>>>(rows, tokens, n_cols, head_dim,
                                                            lookup_norm, valid, out);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void engram_apply(const EngramApplyArgs& args, cudaStream_t stream) {
    engram_apply_kernel<<<args.tokens, 256, 0, stream>>>(args);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void route_sigmoid_bias(const float* logits, const float* bias, int tokens, int experts, int top_k,
                        float scale, std::int32_t* ids, float* weights, cudaStream_t stream,
                        const ExpertRouteBias& held) {
    const int threads = (experts + 31) / 32 * 32;
    if (experts > kMaxRoutedExperts || top_k > kMaxExpertsPerToken || top_k > experts) {
        throw std::invalid_argument("Hy4-Flash router: at most 1024 experts and 32 a token");
    }
    const std::size_t shmem = std::size_t(threads / 32 + 1) * top_k * 2 * sizeof(float);
    route_sigmoid_bias_kernel<<<tokens, threads, shmem, stream>>>(logits, bias, tokens, experts,
                                                                  top_k, scale, ids, weights, held);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void swiglu(const float* gate, const float* up, int rows, int width, __nv_bfloat16* out,
            cudaStream_t stream) {
    const std::int64_t total = std::int64_t(rows) * width;
    swiglu_kernel<<<int((total + 255) / 256), 256, 0, stream>>>(gate, up, total, out);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void clamped_swiglu(const float* x, std::int64_t x_stride, int rows, int width, float limit,
                    const float* scale, int per_token, __nv_bfloat16* out, std::int64_t out_stride,
                    cudaStream_t stream, bool split) {
    dim3 block(256);
    dim3 grid((width + 255) / 256, rows);
    clamped_swiglu_kernel<<<grid, block, 0, stream>>>(
        x, x + (split ? std::int64_t(rows) * x_stride : std::int64_t(width)), x_stride, rows, width, limit, scale, per_token, out, out_stride);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

struct ClampedMiddle {
    const float* __restrict__ gate;
    const float* __restrict__ up;
    std::int64_t stride;
    float limit;
    const float* __restrict__ scale;
    int per_token;

    __device__ __forceinline__ float4 operator()(int pair, int i0) const {
        const float sc   = scale != nullptr ? scale[pair / per_token] : 1.0F;
        const float4 g4  = *reinterpret_cast<const float4*>(gate + pair * stride + i0);
        const float4 u4  = *reinterpret_cast<const float4*>(up + pair * stride + i0);
        const auto one   = [this, sc](float a, float b) {
            const float g = fminf(a * sc, limit);
            const float u = fminf(fmaxf(b * sc, -limit), limit);
            return __bfloat162float(__float2bfloat16(ops::portable_silu(g) * u));
        };
        return make_float4(one(g4.x, u4.x), one(g4.y, u4.y), one(g4.z, u4.z), one(g4.w, u4.w));
    }
};

void clamped_swiglu_matrix(const float* x, int pairs, int width, float limit, const float* scale,
                           int per_token, const ops::gguf::MoeMatrixActivation& plan,
                           const ops::gguf::MoeRouting& routing, void* out, cudaStream_t stream,
                           bool split) {
    ops::gguf::quantize_moe_glu_activation(
        plan, routing, pairs,
        ClampedMiddle{x, x + (split ? std::int64_t(pairs) * width : std::int64_t(width)),
                      std::int64_t(split ? 1 : 2) * width, limit, scale, std::max(per_token, 1)},
        out, stream);
}

void moe_combine_replace(float* y, int tokens, int width, const float* rows, const float* weights,
                         int top_k, const unsigned long long* fixed, cudaStream_t stream) {
    const std::int64_t total = std::int64_t(tokens) * width;
    moe_combine_replace_kernel<<<int((total + 255) / 256), 256, 0, stream>>>(
        y, tokens, width, rows, weights, top_k, fixed);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void add_fixed(unsigned long long* sums, const void* products, const std::int32_t* flag,
               std::int64_t n, cudaStream_t stream) {
    add_fixed_kernel<<<int((n + 255) / 256), 256, 0, stream>>>(
        sums, static_cast<const unsigned long long*>(products), flag, n);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void add_f32(float* dst, const float* src, std::int64_t n, cudaStream_t stream) {
    add_f32_kernel<<<int((n + 255) / 256), 256, 0, stream>>>(dst, src, n);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void guard_columns(__nv_bfloat16* x, int rows, int columns, float* scale, cudaStream_t stream) {
    guard_columns_kernel<<<columns, 256, 0, stream>>>(x, rows, columns, scale);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void unscale_columns(float* out, std::int64_t out_stride, int out_rows, int columns,
                     const float* scale, cudaStream_t stream) {
    dim3 block(256);
    dim3 grid((out_rows + 255) / 256, columns);
    unscale_columns_kernel<<<grid, block, 0, stream>>>(out, out_stride, out_rows, columns, scale);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void f32_to_bf16(const float* in, __nv_bfloat16* out, std::int64_t n, cudaStream_t stream) {
    f32_to_bf16_kernel<<<int((n + 255) / 256), 256, 0, stream>>>(in, out, n);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void norm_pairs(const float* a, std::int64_t a_stride, const float* wa, const float* b,
                const float* wb, int rows, int width, float eps, __nv_bfloat16* out,
                cudaStream_t stream) {
    norm_pairs_kernel<<<dim3(rows, 2), 256, 0, stream>>>(a, a_stride, wa, b, wb, width, eps, out);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void add_gated_rows(float* h, const float* rows, const float* gates, int gated, int block_rows,
                    int count, int width, cudaStream_t stream) {
    add_gated_rows_kernel<<<dim3(count, gated), 256, 0, stream>>>(h, rows, gates, block_rows,
                                                                 width);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void draft_confidence(const DraftConfidenceArgs& args, cudaStream_t stream) {
    draft_confidence_kernel<<<args.rows, 256, 0, stream>>>(args);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void add_base_logits(float* logits, const __nv_bfloat16* base, std::int64_t base_stride, int rows,
                     int width, cudaStream_t stream) {
    add_base_logits_kernel<<<dim3((width + 255) / 256, rows), 256, 0, stream>>>(logits, base,
                                                                               base_stride, width);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::models::hy4_flash::kernels
