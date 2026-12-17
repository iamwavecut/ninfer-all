#include "models/mistral5/kernels.h"

#include "core/device_launch.h"

#include <algorithm>
#include <cfloat>
#include <cmath>

namespace ninfer::models::mistral5::kernels {
namespace {

__device__ float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }

__device__ float relu2(float x) {
    float a = 16.f * tanhf(fmaxf(x, 0.f) * (1.f / 16.f));
    return a * a;
}

__device__ float get(Weight w, int i) { return __bfloat162float(static_cast<const B*>(w)[i]); }

__device__ float warp_sum(float x) {
    for (int i = 16; i; i >>= 1) { x += __shfl_xor_sync(0xffffffff, x, i); }
    return x;
}

template <bool Max = false>
__device__ float reduce(float x) {
    __shared__ float partial[32];
    int tid = threadIdx.x;
    for (int i = 16; i; i >>= 1) {
        float other = __shfl_xor_sync(0xffffffff, x, i);
        x           = Max ? fmaxf(x, other) : x + other;
    }
    if (!(tid & 31)) { partial[tid / 32] = x; }
    __syncthreads();
    x = (tid & 31) < blockDim.x / 32 ? partial[tid & 31] : (Max ? -FLT_MAX : 0.f);
    __syncthreads();
    for (int i = 16; i; i >>= 1) {
        float other = __shfl_xor_sync(0xffffffff, x, i);
        x           = Max ? fmaxf(x, other) : x + other;
    }
    return x;
}

__global__ void embed_kernel(const int* ids, Weight embedding, float* residual) {
    int t = blockIdx.x;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        float x = get(embedding, ids[t] * hidden + i);
        for (int s = 0; s < 3; ++s) { residual[(3 * t + s) * hidden + i] = x; }
    }
}

__global__ void read_kernel(const float* streams, Weight logit, Weight norm, B* x) {
    const float* r = streams + blockIdx.x * (hidden * 3);
    x += blockIdx.x * hidden;
    float a = sigmoid(get(logit, 0)), b = sigmoid(get(logit, 1)), c = sigmoid(get(logit, 2));
    float z[hidden / 256], sq = 0;
#pragma unroll
    for (int j = 0; j < hidden / 256; ++j) {
        int i = j * 256 + threadIdx.x;
        z[j]  = a * r[i] + b * r[i + hidden] + c * r[i + 2 * hidden];
        sq += z[j] * z[j];
    }
    float inv = rsqrtf(reduce(sq) / hidden + 1e-5f);
#pragma unroll
    for (int j = 0; j < hidden / 256; ++j) {
        int i = j * 256 + threadIdx.x;
        x[i]  = __float2bfloat16_rn(z[j] * inv * get(norm, i));
    }
}

__global__ void write_kernel(float* r, Weight write, Weight retain, const B* update,
                             const B* extra) {
    int s   = blockIdx.y;
    float a = 1.f - 0.1f * sigmoid(-get(retain, s)), b = 2.f * sigmoid(get(write, s));
    int pos = blockIdx.x * hidden;
    r += (3 * blockIdx.x + s) * hidden;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        float x = get(update, pos + i) + (extra ? get(extra, pos + i) : 0.f);
        r[i]    = a * r[i] + b * x;
    }
}

__global__ void linear_kernel(Weight weights, const B* x, void* y, int rows, int cols, bool fp32) {
    int r = blockIdx.x * 4 + threadIdx.x / 32;
    if (r >= rows) { return; }
    float z = 0;
    for (int i = threadIdx.x & 31; i < cols; i += 32) {
        z += get(weights, r * cols + i) * get(x, blockIdx.y * cols + i);
    }
    z = warp_sum(z);
    if (!(threadIdx.x & 31)) {
        int out = blockIdx.y * rows + r;
        if (fp32) {
            static_cast<float*>(y)[out] = z;
        } else {
            static_cast<B*>(y)[out] = __float2bfloat16_rn(z);
        }
    }
}

__global__ void activate_kernel(B* x, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) { x[i] = __float2bfloat16_rn(relu2(get(x, i))); }
}

// Bias changes only the ranking. Break ties in favor of the smaller expert ID.
__global__ void route_kernel(const float* logits, const float* bias, int* ids, float* weights) {
    int t = blockIdx.x, i = threadIdx.x;
    float p    = sigmoid(logits[t * experts + i]);
    float rank = p + bias[i];
    __shared__ int best[16];
    __shared__ float prob[selected];
    for (int k = 0; k < selected; ++k) {
        float top    = reduce<true>(rank);
        unsigned tie = __ballot_sync(0xffffffff, rank == top);
        if (!(i & 31)) { best[i / 32] = tie ? i + __ffs(tie) - 1 : experts; }
        __syncthreads();
        int id = i < 16 ? best[i] : experts;
        for (int d = 8; d; d >>= 1) { id = min(id, __shfl_xor_sync(0xffffffff, id, d)); }
        if (i == 0) { ids[t * selected + k] = id; }
        __syncthreads();
        if (i == ids[t * selected + k]) {
            prob[k] = p;
            rank    = -FLT_MAX;
        }
    }
    __syncthreads();
    if (i < selected) {
        float sum = 0;
        for (float v : prob) { sum += v; }
        weights[t * selected + i] = prob[i] * (3.16f / fmaxf(sum, FLT_MIN));
    }
}

__device__ float e2m1(unsigned code) {
    // All nonzero half-integer and integer magnitudes are exact in FP32.
    unsigned m = code & 7;
    float a    = m < 4 ? .5f * m : (m < 6 ? float(m - 2) : 2.f * (m - 4));
    return (code & 8) ? -a : a;
}

template <int K, int N, bool Up>
__global__ void expert_kernel(Weight base, const void* const* table, const int* ids, const B* x,
                              B* y) {
    const int row = blockIdx.x * 4 + threadIdx.x / 32;
    int pair = blockIdx.y, id = ids[pair];
    constexpr int stride = K / 32 * 17;
    const auto* w = table ? static_cast<const unsigned char*>(table[(Up ? 0 : 3) * experts + id])
                          : static_cast<const unsigned char*>(base) + id * (N * stride);
    w += row * stride;
    x += (Up ? pair / selected : pair) * K;
    float sum = 0.f;
    int lane  = threadIdx.x & 31;
    for (int i = lane; i < K / 2; i += 32) {
        int block = i / 16, j = i & 15;
        const auto* b = w + 17 * block;
        float scale   = b[0] ? __uint_as_float(unsigned(b[0]) << 23) : 0x1p-127f;
        unsigned code = b[1 + j];
        int col       = block * 32 + j;
        sum += scale * (get(x, col) * e2m1(code) + get(x, col + 16) * e2m1(code >> 4));
    }
    sum = warp_sum(sum);
    if (lane == 0) { y[pair * N + row] = __float2bfloat16_rn(Up ? relu2(sum) : sum); }
}

__global__ void combine_kernel(const B* products, const float* weights, Weight norm, B* y) {
    int t = blockIdx.x;
    float vals[3], sq = 0.f;
    for (int j = 0; j < 3; ++j) {
        int i   = j * 256 + threadIdx.x;
        float z = 0;
        for (int k = 0; k < selected; ++k) {
            int pair = t * selected + k;
            z += weights[pair] * get(products, pair * latent + i);
        }
        vals[j] = z;
        sq += z * z;
    }
    float inv = rsqrtf(reduce(sq) / latent + 1e-5f);
    for (int j = 0; j < 3; ++j) {
        int i             = j * 256 + threadIdx.x;
        y[t * latent + i] = __float2bfloat16_rn(vals[j] * inv * get(norm, i));
    }
}

// Keep the last three raw projections, independent of prompt chunk boundaries.
template <int Dim>
__global__ void conv_kernel(B* x, Weight weights, B* past, int n) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= Dim) { return; }
    float u = get(past, c), v = get(past, c + Dim), w = get(past, c + 2 * Dim);
    float a = get(weights, 4 * c), b = get(weights, 4 * c + 1);
    float d = get(weights, 4 * c + 2), e = get(weights, 4 * c + 3);
    for (int t = 0; t < n; ++t) {
        float z        = get(x, t * Dim + c);
        float s        = a * u + b * v + d * w + e * z;
        x[t * Dim + c] = __float2bfloat16_rn(s * sigmoid(s));
        u              = v;
        v              = w;
        w              = z;
    }
    past[c]           = __float2bfloat16_rn(u);
    past[c + Dim]     = __float2bfloat16_rn(v);
    past[c + 2 * Dim] = __float2bfloat16_rn(w);
}

// Each warp owns one complete row of the transition matrix. Decay once per
// token, then apply the three rank-one corrections in checkpoint order.
__global__ void delta_kernel(Delta d, Weight a_log, Weight dt, float* state, int n) {
    int h = blockIdx.y, j = 8 * blockIdx.x + threadIdx.x / 32, lane = threadIdx.x & 31;
    state += (h * value + j) * key + lane;
    float s[4];
    for (int i = 0; i < 4; ++i) { s[i] = state[i * 32]; }
    float neg = -expf(get(a_log, h)), bias = get(dt, h);
    for (int t = 0; t < n; ++t) {
        int th      = t * heads + h;
        float a     = get(d.decay, th) + bias;
        float decay = expf(neg * (a > 20.f ? a : log1pf(expf(a))));
        for (auto& x : s) { x *= decay; }
#pragma unroll
        for (int u = 0; u < 3; ++u) {
            int sub = th * 3 + u;
            float k[4], sq = 0.f, dot = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                k[i] = get(d.k, sub * key + i * 32 + lane);
                sq += k[i] * k[i];
                dot += s[i] * k[i];
            }
            float inv   = rsqrtf(warp_sum(sq) + 1e-6f);
            float err   = get(d.v, sub * value + j) - warp_sum(dot) * inv;
            float scale = sigmoid(get(d.beta, sub)) * err * inv;
            for (int i = 0; i < 4; ++i) { s[i] += scale * k[i]; }
        }
        float sq = 0.f, dot = 0.f;
        for (int i = 0; i < 4; ++i) {
            float q = get(d.q, th * key + i * 32 + lane);
            sq += q * q;
            dot += q * s[i];
        }
        float z = warp_sum(dot) * rsqrtf(key * (warp_sum(sq) + 1e-6f));
        if (!lane) { d.out[th * value + j] = __float2bfloat16_rn(z); }
    }
    for (int i = 0; i < 4; ++i) { state[i * 32] = s[i]; }
}

__global__ void gate_kernel(B* out, const B* gate, Weight norm) {
    int i     = blockIdx.x * value + threadIdx.x;
    float g   = get(gate, i);
    float x   = get(out, i) * (g * sigmoid(g));
    float inv = rsqrtf(reduce(x * x) / value + 1e-5f);
    out[i]    = __float2bfloat16_rn(x * inv * get(norm, i % (heads * value)));
}

__global__ void norm_kernel(const B* x, Weight w, Weight bias, B* y, int dim) {
    int off   = blockIdx.x * dim;
    float sum = 0.f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) { sum += get(x, off + i); }
    float mean = reduce(sum) / dim, sq = 0.f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float z = get(x, off + i) - mean;
        sq += z * z;
    }
    float inv = rsqrtf(reduce(sq) / dim + 1e-6f);
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        y[off + i] = __float2bfloat16_rn((get(x, off + i) - mean) * inv * get(w, i) + get(bias, i));
    }
}

// One shared power of two per 128 elements. Round to E4M3, then keep
// the exactly representable result in the BF16 cache on every GPU tier.
__device__ float round_fp8(float x) {
    unsigned bits = __float_as_uint(reduce<true>(fabsf(x)) / 448.f);
    float s       = __uint_as_float((bits + 0x7fffffU) & 0x7f800000U);
    if (!s) { return 0.f; }
    float z    = fminf(448.f, fabsf(x) / s);
    float step = fmaxf(0x1p-9f, __uint_as_float(__float_as_uint(z) & 0x7f800000U) * .125f);
    return copysignf(nearbyintf(z / step) * step * s, x);
}

__global__ void store_kernel(Attention a, B* cache, const int* position, int shift) {
    int t = blockIdx.x, part = blockIdx.y, i = threadIdx.x;
    if (*position + t + shift < 0) { return; }
    if (part >= 5) {
        int q      = t * 512 + (part - 5) * 128 + i;
        a.idx_q[q] = __float2bfloat16_rn(round_fp8(get(a.idx_q, q)));
        return;
    }
    float x = part < 4 ? get(part < 2 ? a.k : a.v, t * 256 + (part % 2) * 128 + i)
                       : (a.idx_k ? get(a.idx_k, t * 128 + i) : 0.f);
    cache[(*position + t + shift) * cache_width + part * 128 + i] =
        __float2bfloat16_rn(part == 4 || a.fp8_kv ? round_fp8(x) : x);
}

__device__ unsigned sortable(float f) {
    unsigned u = __float_as_uint(f);
    return u ^ ((u & 0x80000000U) ? ~0U : 0x80000000U);
}

// Each warp computes one index score at a time. Tile the query rows to
// bound workspace even when the sequence fills the full context.
__global__ void index_kernel(Attention a, const B* cache, const int* position, int first,
                             int limit) {
    int t = first + blockIdx.y, end = *position + t + 1;
    if (end <= index_top) { return; }
    int lane = threadIdx.x & 31;
    for (int pos = blockIdx.x * 8 + threadIdx.x / 32; pos < end; pos += gridDim.x * 8) {
        float score = 0;
        for (int h = 0; h < 4; ++h) {
            float dot = 0;
            for (int j = lane; j < 128; j += 32) {
                dot +=
                    get(a.idx_q, (4 * t + h) * 128 + j) * get(cache, pos * cache_width + 512 + j);
            }
            score += fmaxf(0.f, warp_sum(dot)) * get(a.idx_weight, 4 * t + h);
        }
        if (!lane) { a.scores[blockIdx.y * limit + pos] = sortable(score); }
    }
}

// Find the exact kth score with four radix histograms, then compact the
// winning positions in chronological order. The earliest ties win.
__global__ void select_kernel(Attention a, const int* position, int first, int limit) {
    int t = first + blockIdx.x, count = *position + t + 1;
    if (count <= index_top) { return; }
    const unsigned* scores = a.scores + blockIdx.x * limit;
    int* top               = a.top + t * index_top;
    int tid                = threadIdx.x;
    __shared__ int hist[256], prefix[8], tie_prefix[8], used, left;
    __shared__ unsigned threshold;
    if (tid == 0) {
        threshold = 0;
        left      = index_top;
        used      = 0;
    }
    unsigned mask = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0;
        __syncthreads();
        for (int i = tid; i < count; i += 256) {
            unsigned v = scores[i];
            if ((v & mask) == threshold) { atomicAdd(hist + ((v >> shift) & 255), 1); }
        }
        __syncthreads();
        if (!tid) {
            for (int j = 255; j >= 0; --j) {
                if (left <= hist[j]) {
                    threshold |= unsigned(j) << shift;
                    break;
                }
                left -= hist[j];
            }
        }
        mask |= 255U << shift;
        __syncthreads(); // Complete the scan before any warp clears the next histogram.
    }
    __syncthreads();
    int lane = tid & 31, warp = tid / 32;
    unsigned lower = (1U << lane) - 1;
    for (int i = 0; i < count; i += 256) {
        int j       = i + tid;
        unsigned v  = j < count ? scores[j] : 0;
        unsigned eq = __ballot_sync(0xffffffff, j < count && v == threshold);
        unsigned gt = __ballot_sync(0xffffffff, j < count && v > threshold);
        if (!lane) {
            prefix[warp]     = __popc(gt);
            tie_prefix[warp] = __popc(eq);
        }
        __syncthreads();
        if (!tid) {
            for (int w = 0; w < 8; ++w) {
                int wins      = min(left, tie_prefix[w]);
                int total     = wins + prefix[w];
                tie_prefix[w] = wins;
                left -= wins;
                prefix[w] = used;
                used += total;
            }
        }
        __syncthreads();
        int ties = __popc(eq & lower), wins = tie_prefix[warp];
        if (j < count && (v > threshold || (v == threshold && ties < wins))) {
            top[prefix[warp] + __popc(gt & lower) + min(ties, wins)] = j;
        }
        __syncthreads();
        if (used == index_top) { break; }
    }
}

__global__ void attention_kernel(Attention a, const B* cache, const int* position) {
    __shared__ float score[index_top];
    int row = blockIdx.x, t = row / 16, tid = threadIdx.x;
    int end = *position + t + 1, count = min(end, index_top);
    const int* top = a.top + t * index_top;
    int lane       = tid & 31;
    float q[8];
    for (int j = 0; j < 8; ++j) { q[j] = get(a.q, row * 256 + j * 32 + lane); }
    float high = -FLT_MAX;
    for (int p = tid / 32; p < count; p += 8) {
        const B* k = cache + (end > index_top ? top[p] : p) * cache_width;
        float dot  = 0;
        for (int j = 0; j < 8; ++j) { dot += q[j] * get(k, j * 32 + lane); }
        float z = warp_sum(dot) * (1.f / 16.f);
        if (!lane) { score[p] = z; }
        high = fmaxf(high, z);
    }
    high      = reduce<true>(high);
    float sum = 0;
    for (int p = tid; p < count; p += 256) {
        float w  = expf(score[p] - high);
        score[p] = w;
        sum += w;
    }
    sum       = reduce(sum);
    float out = 0;
    for (int p = 0; p < count; ++p) {
        int pos = end > index_top ? top[p] : p;
        out += score[p] * get(cache, pos * cache_width + 256 + tid);
    }
    a.out[row * 256 + tid] = __float2bfloat16_rn(out / sum);
}

__global__ void pair_kernel(const int* ids, Weight embedding, const B* prior, const B* current,
                            Weight norm_e, Weight norm_h, B* paired) {
    int t         = blockIdx.x;
    const B* emb  = static_cast<const B*>(embedding) + (ids ? ids[t] : t) * hidden;
    const B* prev = t ? current + (t - 1) * hidden : prior;
    const B* x    = blockIdx.y ? prev : emb;
    Weight norm   = blockIdx.y ? norm_h : norm_e;
    float sq      = 0;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        float z = get(x, i);
        sq += z * z;
    }
    float inv = rsqrtf(reduce(sq) / hidden + 1e-5f);
    B* y      = paired + (2 * t + blockIdx.y) * hidden;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        y[i] = __float2bfloat16_rn(get(x, i) * inv * get(norm, i));
    }
}

__global__ void residual_kernel(const B* residual, const B* a, const B* b, Weight norm, B* sum,
                                B* out) {
    const int base = blockIdx.x * hidden;
    float z[hidden / 256], sq = 0;
    for (int j = 0; j < hidden / 256; ++j) {
        int i        = base + j * 256 + threadIdx.x;
        float update = (a ? get(a, i) : 0.f) + (b ? get(b, i) : 0.f);
        z[j]         = get(residual, i) + update;
        sq += z[j] * z[j];
        if (sum) { sum[i] = __float2bfloat16_rn(z[j]); }
    }
    float inv = rsqrtf(reduce(sq) / hidden + 1e-5f);
    for (int j = 0; j < hidden / 256; ++j) {
        int i         = j * 256 + threadIdx.x;
        out[base + i] = __float2bfloat16_rn(z[j] * inv * get(norm, i));
    }
}

} // namespace

void draft_input(const int* ids, Weight embedding, const B* prior, const B* current, Weight norm_e,
                 Weight norm_h, B* paired, int n, cudaStream_t stream) {
    pair_kernel<<<dim3(n, 2), 256, 0, stream>>>(ids, embedding, prior, current, norm_e, norm_h,
                                                paired);
    CUDA_CHECK(cudaGetLastError());
}

void draft_cache(Attention a, B* cache, const int* position, int n, cudaStream_t stream) {
    store_kernel<<<dim3(n, 5), 128, 0, stream>>>(a, cache, position, -1);
    CUDA_CHECK(cudaGetLastError());
}

void residual_norm(const B* residual, const B* a, const B* b, Weight norm, B* sum, B* out, int n,
                   cudaStream_t stream) {
    residual_kernel<<<n, 256, 0, stream>>>(residual, a, b, norm, sum, out);
    CUDA_CHECK(cudaGetLastError());
}

void embed(const int* tokens, Weight embedding, float* streams, int n, cudaStream_t stream) {
    embed_kernel<<<n, 256, 0, stream>>>(tokens, embedding, streams);
    CUDA_CHECK(cudaGetLastError());
}

void read(const float* streams, Weight logit, Weight norm, B* x, int n, cudaStream_t stream) {
    read_kernel<<<n, 256, 0, stream>>>(streams, logit, norm, x);
    CUDA_CHECK(cudaGetLastError());
}

void write(float* streams, const Connection& c, const B* update, const B* extra, int n,
           cudaStream_t stream) {
    write_kernel<<<dim3(n, 3), 256, 0, stream>>>(streams, c.write, c.retention, update, extra);
    CUDA_CHECK(cudaGetLastError());
}

void linear_simt(Weight weights, const B* x, void* y, int rows, int cols, int n, bool fp32,
                 cudaStream_t stream) {
    linear_kernel<<<dim3((rows + 3) / 4, n), 128, 0, stream>>>(weights, x, y, rows, cols, fp32);
    CUDA_CHECK(cudaGetLastError());
}

void activate(B* x, int count, cudaStream_t stream) {
    activate_kernel<<<(count + 255) / 256, 256, 0, stream>>>(x, count);
    CUDA_CHECK(cudaGetLastError());
}

void route(const float* logits, Weight bias, int* ids, float* weights, int n, cudaStream_t stream) {
    route_kernel<<<n, experts, 0, stream>>>(logits, static_cast<const float*>(bias), ids, weights);
    CUDA_CHECK(cudaGetLastError());
}

void moe(const Layer& l, const void* const* table, const int* ids, const float* weights,
         const B* input, B* intermediate, B* products, B* result, int n, cudaStream_t stream) {
    expert_kernel<latent, width, true>
        <<<dim3(width / 4, n * selected), 128, 0, stream>>>(l.w1, table, ids, input, intermediate);
    expert_kernel<width, latent, false><<<dim3(latent / 4, n * selected), 128, 0, stream>>>(
        l.w2, table, ids, intermediate, products);
    combine_kernel<<<n, 256, 0, stream>>>(products, weights, l.latent_norm, result);
    CUDA_CHECK(cudaGetLastError());
}

void delta(const Layer& l, Delta d, B* conv, float* state, int n, cudaStream_t stream) {
    conv_kernel<3072><<<12, 256, 0, stream>>>(d.q, l.q_conv, conv, n);
    conv_kernel<9216><<<36, 256, 0, stream>>>(d.k, l.k_conv, conv + 3 * 3072, n);
    conv_kernel<4608><<<18, 256, 0, stream>>>(d.v, l.v_conv, conv + 3 * (3072 + 9216), n);
    delta_kernel<<<dim3(value / 8, heads), 256, 0, stream>>>(d, l.a_log, l.dt, state, n);
    gate_kernel<<<n * heads, value, 0, stream>>>(d.out, d.gate, l.o_norm);
    CUDA_CHECK(cudaGetLastError());
}

void norm(const B* x, Weight weight, Weight bias, B* out, int dim, int n, cudaStream_t stream) {
    norm_kernel<<<n, 256, 0, stream>>>(x, weight, bias, out, dim);
    CUDA_CHECK(cudaGetLastError());
}

void attend(Attention a, B* cache, const int* position, int limit, int n, cudaStream_t stream) {
    store_kernel<<<dim3(n, a.idx_q ? 9 : 5), 128, 0, stream>>>(a, cache, position, 0);
    if (limit > index_top) {
        for (int first = 0; first < n; first += index_tile) {
            int rows = std::min(n - first, index_tile);
            index_kernel<<<dim3(std::min(512, (limit + 7) / 8), rows), 256, 0, stream>>>(
                a, cache, position, first, limit);
            select_kernel<<<rows, 256, 0, stream>>>(a, position, first, limit);
        }
    }
    attention_kernel<<<n * 16, 256, 0, stream>>>(a, cache, position);
    CUDA_CHECK(cudaGetLastError());
}

namespace {
constexpr int vision_dim = 2048;

__global__ void vision_norm_kernel(B* x, const B* update, Weight norm, B* out) {
    int t = blockIdx.x;
    float z[8], sq = 0;
    for (int j = 0; j < 8; ++j) {
        int i = t * vision_dim + j * 256 + threadIdx.x;
        if (update) { x[i] = __float2bfloat16_rn(get(x, i) + get(update, i)); }
        z[j] = get(x, i);
        sq += z[j] * z[j];
    }
    float inv = rsqrtf(reduce(sq) / vision_dim + 1e-5f);
    for (int j = 0; j < 8; ++j) {
        int c                   = j * 256 + threadIdx.x;
        out[t * vision_dim + c] = __float2bfloat16_rn(z[j] * inv * get(norm, c));
    }
}

// Pixtral concatenates the even y frequencies and the odd x frequencies.
__global__ void vision_rope_kernel(B* q, B* k, int grid_width) {
    int t = blockIdx.x, j = threadIdx.x % 64;
    int position  = j < 32 ? t / grid_width : t % grid_width;
    int frequency = (j % 32) * 2 + (j / 32);
    float s, c;
    sincosf(position * powf(10000.f, -float(frequency) / 64.f), &s, &c);
    for (int i = threadIdx.x; i < vision_dim / 2; i += blockDim.x) {
        int a    = t * vision_dim + 2 * i;
        float q0 = get(q, a), q1 = get(q, a + 1), k0 = get(k, a), k1 = get(k, a + 1);
        q[a]     = __float2bfloat16_rn(q0 * c - q1 * s);
        q[a + 1] = __float2bfloat16_rn(q1 * c + q0 * s);
        k[a]     = __float2bfloat16_rn(k0 * c - k1 * s);
        k[a + 1] = __float2bfloat16_rn(k1 * c + k0 * s);
    }
}

__global__ void vision_act_kernel(B* gate, const B* up, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) { return; }
    float x = get(gate, i);
    float y = up ? x * sigmoid(x) * get(up, i)
                 : .5f * x * (1.f + tanhf(.7978845608028654f * (x + .044715f * x * x * x)));
    gate[i] = __float2bfloat16_rn(y);
}

__global__ void merge_kernel(const B* x, B* out, int grid_width) {
    int cell = blockIdx.x;
    int base = (cell / (grid_width / 2)) * 2 * grid_width + (cell % (grid_width / 2)) * 2;
    for (int i = threadIdx.x; i < vision_dim; ++i) {
        for (int j = 0; j < 4; ++j) {
            out[(cell * vision_dim + i) * 4 + j] =
                x[(base + j / 2 * grid_width + j % 2) * vision_dim + i];
        }
    }
}

// Older devices use an online softmax, one warp per output head.
__global__ void vision_simt(const B* q, const B* k, const B* v, B* out, int n) {
    int lane = threadIdx.x % 32, head = (blockIdx.x * 4 + threadIdx.x / 32);
    int base  = head * 128;
    float sum = 0, high = -FLT_MAX, z[4] = {};
    for (int t = 0; t < n; ++t) {
        int at    = t * vision_dim + (head % 16) * 128;
        float dot = 0;
        for (int j = 0; j < 4; ++j) {
            dot += get(q, base + 32 * j + lane) * get(k, at + 32 * j + lane);
        }
        dot        = warp_sum(dot) * rsqrtf(128.f);
        float next = fmaxf(dot, high), weight = expf(dot - next), decay = expf(high - next);
        sum = sum * decay + weight;
        for (int j = 0; j < 4; ++j) { z[j] = z[j] * decay + weight * get(v, at + 32 * j + lane); }
        high = next;
    }
    for (int j = 0; j < 4; ++j) { out[base + 32 * j + lane] = __float2bfloat16_rn(z[j] / sum); }
}

__global__ void overlay_kernel(float* r, const B* x) {
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        float value = get(x, blockIdx.x * hidden + i);
        for (int s = 0; s < 3; ++s) { r[(3 * blockIdx.x + s) * hidden + i] = value; }
    }
}

__global__ void save_kernel(const float* r, B* out) {
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        out[blockIdx.x * hidden + i] = __float2bfloat16_rn(r[3 * blockIdx.x * hidden + i]);
    }
}
} // namespace

void vision_norm(B* x, const B* update, Weight norm, B* out, int n, cudaStream_t stream) {
    vision_norm_kernel<<<n, 256, 0, stream>>>(x, update, norm, out);
    CUDA_CHECK(cudaGetLastError());
}

void vision_rope(B* q, B* k, int n, int grid_width, cudaStream_t stream) {
    vision_rope_kernel<<<n, 256, 0, stream>>>(q, k, grid_width);
    CUDA_CHECK(cudaGetLastError());
}

void vision_activation(B* gate, const B* up, int count, cudaStream_t stream) {
    vision_act_kernel<<<(count + 255) / 256, 256, 0, stream>>>(gate, up, count);
    CUDA_CHECK(cudaGetLastError());
}

void vision_merge(const B* x, B* out, int n, int grid_width, cudaStream_t stream) {
    merge_kernel<<<n / 4, 256, 0, stream>>>(x, out, grid_width);
    CUDA_CHECK(cudaGetLastError());
}

void vision_attention_simt(const B* q, const B* k, const B* v, B* out, int n, cudaStream_t stream) {
    vision_simt<<<n * 4, 128, 0, stream>>>(q, k, v, out, n);
    CUDA_CHECK(cudaGetLastError());
}

void overlay(float* streams, const B* vectors, int n, cudaStream_t stream) {
    overlay_kernel<<<n, 256, 0, stream>>>(streams, vectors);
    CUDA_CHECK(cudaGetLastError());
}

void save_embeddings(const float* streams, B* out, int n, cudaStream_t stream) {
    save_kernel<<<n, 256, 0, stream>>>(streams, out);
    CUDA_CHECK(cudaGetLastError());
}
} // namespace ninfer::models::mistral5::kernels
