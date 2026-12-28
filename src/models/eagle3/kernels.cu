#include "models/eagle3/kernels.h"

#include "core/device_launch.h"
#include "core/pdl_arch.cuh"

#include <math_constants.h>
#include <algorithm>
#include <stdexcept>

namespace ninfer::models::eagle3::kernels {
namespace {

constexpr int kD = kHeadDim;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) { v += __shfl_xor_sync(0xFFFFFFFFU, v, d); }
    return v;
}

// The sum over the block's threads, `warps` of them full, through `scratch` [warps].
__device__ __forceinline__ float block_sum(float v, float* scratch, int warps) {
    v = warp_sum(v);
    if (threadIdx.x % 32 == 0) { scratch[threadIdx.x / 32] = v; }
    __syncthreads();
    float sum = 0.0F;
    for (int i = 0; i < warps; ++i) { sum += scratch[i]; }
    __syncthreads();
    return sum;
}

// The frequency theta^(-2 i / D) of pair i at a position; the pair is values i and i + D / 2.
__device__ __forceinline__ void rotation(int position, int i, float theta, float& c, float& s) {
    const float angle = float(position) * powf(theta, -2.0F * float(i) / float(kD));
    sincosf(angle, &s, &c);
}

// ---- The taps -----------------------------------------------------------------------------------

constexpr int kMixThreads = 256, kMixWarps = 8;

// The mix of one column in `fused` [H], normalized and times the row's norm.
__device__ __forceinline__ void mix_one(const MixArgs& a, const __nv_bfloat16* x, float* fused,
                                        float* scratch) {
    const int h = a.hidden, thread = int(threadIdx.x);
    for (int c = thread; c < h; c += kMixThreads) { fused[c] = 0.0F; }
    for (int j = 0; j < a.taps; ++j) {
        const __nv_bfloat16* tap = x + std::int64_t(j) * h;
        float square             = 0.0F;
        for (int c = thread; c < h; c += kMixThreads) {
            const float v = __bfloat162float(tap[c]);
            square        = fmaf(v, v, square);
        }
        const float inverse = rsqrtf(block_sum(square, scratch, kMixWarps) / float(h) + a.eps);
        const float* norm   = a.tap_norms + std::int64_t(j) * h;
        const float* mix    = a.fusion + (std::int64_t(a.row) * a.taps + j) * h;
        for (int c = thread; c < h; c += kMixThreads) {
            fused[c] = fmaf(mix[c] * norm[c], __bfloat162float(tap[c]) * inverse, fused[c]);
        }
    }
    float square = 0.0F;
    for (int c = thread; c < h; c += kMixThreads) { square = fmaf(fused[c], fused[c], square); }
    const float inverse = rsqrtf(block_sum(square, scratch, kMixWarps) / float(h) + a.eps);
    const float* norm   = a.norms + std::int64_t(a.row) * h;
    for (int c = thread; c < h; c += kMixThreads) { fused[c] *= inverse * norm[c]; }
}

__global__ void __launch_bounds__(kMixThreads)
    mix_columns_kernel(MixArgs a, int first, __nv_bfloat16* __restrict__ out) {
    ninfer::pdl::arch_enter();
    extern __shared__ float fused[]; // [H] and the block sums' partials
    const std::int64_t column = blockIdx.x;
    mix_one(a, a.features + (first + column) * a.taps * a.hidden, fused, fused + a.hidden);
    for (int c = threadIdx.x; c < a.hidden; c += kMixThreads) {
        out[column * a.hidden + c] = __float2bfloat16_rn(fused[c]);
    }
}

__global__ void __launch_bounds__(kMixThreads)
    mix_last_kernel(MixArgs a, const float* __restrict__ gate,
                    const std::int32_t* __restrict__ counts, const std::int32_t* __restrict__ lanes,
                    int width, float* __restrict__ state) {
    ninfer::pdl::arch_enter();
    extern __shared__ float fused[];
    const int b = int(blockIdx.x), count = counts[b];
    if (count <= 0) { return; }
    const std::int64_t column = std::int64_t(b) * width + count - 1;
    mix_one(a, a.features + column * a.taps * a.hidden, fused, fused + a.hidden);
    float* to = state + std::int64_t(lanes[b]) * a.hidden;
    for (int c = threadIdx.x; c < a.hidden; c += kMixThreads) { to[c] = gate[c] * fused[c]; }
}

std::size_t mix_shared_bytes(const MixArgs& a) {
    return std::size_t(a.hidden + kMixWarps) * sizeof(float);
}

// ---- The rows -----------------------------------------------------------------------------------

// Block: a head's row; a thread takes one value and its pair.
template <class T>
__device__ __forceinline__ float value_of(const T& v);

template <>
__device__ __forceinline__ float value_of(const float& v) {
    return v;
}

template <>
__device__ __forceinline__ float value_of(const __nv_bfloat16& v) {
    return __bfloat162float(v);
}

// This thread's value of rope(rms(x) * norm) at `position`, x [D].
template <class T>
__device__ __forceinline__ float normed_rotated(const T* x, const __nv_bfloat16* norm, float eps,
                                                float theta, int position, float* row,
                                                float* scratch) {
    const int d         = int(threadIdx.x);
    const float v       = value_of(x[d]);
    const float inverse = rsqrtf(block_sum(v * v, scratch, kD / 32) / float(kD) + eps);
    row[d]              = v * inverse * __bfloat162float(norm[d]);
    __syncthreads();
    const int half = kD / 2, i = d % half;
    float c, s;
    rotation(position, i, theta, c, s);
    return d < half ? row[i] * c - row[i + half] * s : row[i + half] * c + row[i] * s;
}

struct Ring {
    __nv_bfloat16 *k, *v;
    std::int64_t head_stride, lane_stride; // values
    int capacity;
};

Ring ring_of(const CyclicKVCacheLayerView& view) {
    const std::int64_t head = std::int64_t(view.padded_capacity) * view.head_dim;
    return {static_cast<__nv_bfloat16*>(view.k.data), static_cast<__nv_bfloat16*>(view.v.data),
            head, head * view.num_kv_heads, int(view.capacity)};
}

__global__ void __launch_bounds__(kD)
    store_context_kernel(const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v,
                         const __nv_bfloat16* __restrict__ norm, float eps, float theta,
                         const std::int32_t* __restrict__ positions,
                         const std::int32_t* __restrict__ counts,
                         const std::int32_t* __restrict__ lanes, int width, int kv_heads,
                         Ring ring) {
    ninfer::pdl::arch_enter();
    __shared__ float row[kD], scratch[kD / 32];
    const int column = int(blockIdx.x), head = int(blockIdx.y);
    const int b = column / width, i = column % width, count = counts[b];
    if (i >= count || i < count - ring.capacity) { return; }
    const std::int64_t from = (std::int64_t(column) * kv_heads + head) * kD;
    const int position      = positions[column];
    const float key         = normed_rotated(k + from, norm, eps, theta, position, row, scratch);
    const std::int64_t to   = lanes[b] * ring.lane_stride + head * ring.head_stride +
                              std::int64_t(position % ring.capacity) * kD + threadIdx.x;
    ring.k[to]              = __float2bfloat16_rn(key);
    ring.v[to]              = v[from + threadIdx.x];
}

// ---- A pass ------------------------------------------------------------------------------------

__global__ void __launch_bounds__(kMixThreads)
    pass_input_kernel(InputArgs a, __nv_bfloat16* residual) {
    ninfer::pdl::arch_enter();
    __shared__ float scratch[kMixWarps];
    const int h = a.hidden, b = int(blockIdx.x);
    const std::int64_t row = std::int64_t(b) * h;
    float inverse          = 0.0F;
    if (a.parent != nullptr) {
        float square = 0.0F;
        for (int c = threadIdx.x; c < h; c += kMixThreads) {
            const float v = __bfloat162float(a.parent[row + c]);
            square        = fmaf(v, v, square);
        }
        inverse = rsqrtf(block_sum(square, scratch, kMixWarps) / float(h) + a.eps);
    }
    const float* state = a.parent == nullptr ? a.state + std::int64_t(a.lanes[b]) * h : nullptr;
    for (int c = threadIdx.x; c < h; c += kMixThreads) {
        const float base =
            a.parent == nullptr
                ? state[c]
                : a.gate[c] * (__bfloat162float(a.parent[row + c]) * inverse * a.norm[c]);
        residual[row + c] =
            __float2bfloat16_rn(__bfloat162float(a.rows[row + c]) + base + a.bias[c]);
    }
}

// The kernels' view of AttentionArgs.
struct Pass {
    float* q;
    const float *k, *v;
    const __nv_bfloat16 *query_norm, *key_norm;
    float *own_k, *own_v;
    const std::int32_t *frontiers, *lanes;
    Ring ring;
    float* partial;
    __nv_bfloat16* out;
    int heads, kv_heads, slots, step, splits;
    float eps, theta;
};

// Block (head, b): the query heads, then the key and value heads.
__global__ void __launch_bounds__(kD) pass_rows_kernel(Pass a) {
    ninfer::pdl::arch_enter();
    __shared__ float row[kD], scratch[kD / 32];
    const int head = int(blockIdx.x), b = int(blockIdx.y), d = int(threadIdx.x);
    const int position = a.frontiers[b] + a.step;
    if (head < a.heads) {
        float* q      = a.q + (std::int64_t(b) * a.heads + head) * kD;
        const float v = normed_rotated(q, a.query_norm, a.eps, a.theta, position, row, scratch);
        __syncthreads();
        q[d] = v;
        return;
    }
    const int own           = head - a.heads;
    const std::int64_t from = (std::int64_t(b) * a.kv_heads + own) * kD;
    const std::int64_t to   = ((std::int64_t(b) * a.slots + a.step) * a.kv_heads + own) * kD + d;
    a.own_k[to] = normed_rotated(a.k + from, a.key_norm, a.eps, a.theta, position, row, scratch);
    a.own_v[to] = a.v[from + d];
}

// Block (split, KV head, b) takes kEntries rows of the context and then the pass's own, for the
// `group` query heads that read the KV head; a warp every eighth row, four rows ahead, a lane four
// values. It leaves the largest score, the sum of the weights relative to it and the weighted
// values of each query: [b][kv][split][group][2 + D].
constexpr int kEntries = 256, kGroup = 4, kPassWarps = 8, kAhead = 4;

template <int G>
__global__ void __launch_bounds__(kPassWarps * 32) attention_part_kernel(Pass a) {
    ninfer::pdl::arch_enter();
    __shared__ float score[G][kEntries];
    __shared__ float held[G][kPassWarps][kD];
    __shared__ float top[G][kPassWarps], total[G][kPassWarps];
    const int split = int(blockIdx.x), kv = int(blockIdx.y), b = int(blockIdx.z);
    const int thread = int(threadIdx.x), lane = thread % 32, warp = thread / 32;
    const int frontier = a.frontiers[b], live = min(frontier, a.ring.capacity);
    const int first = split * kEntries, count = min(live + a.step + 1 - first, kEntries);
    float* out =
        a.partial + (((std::int64_t(b) * a.kv_heads + kv) * a.splits + split) * G) * (2 + kD);
    if (count <= 0) {
        if (thread < G) {
            out[thread * (2 + kD)]     = -CUDART_INF_F;
            out[thread * (2 + kD) + 1] = 0.0F;
        }
        return;
    }
    const std::int64_t head = a.lanes[b] * a.ring.lane_stride + kv * a.ring.head_stride;
    const std::int64_t own  = (std::int64_t(b) * a.slots * a.kv_heads + kv) * kD;
    // Row e of this block, this lane's four values.
    const auto load = [&](const __nv_bfloat16* context, const float* passes, int e) -> float4 {
        const int at = first + e;
        if (at < live) {
            const int slot = (frontier - live + at) % a.ring.capacity;
            const uint2 w  = *reinterpret_cast<const uint2*>(context + head +
                                                             std::int64_t(slot) * kD + lane * 4);
            // A BF16 word is the upper half of an FP32 one.
            return make_float4(__uint_as_float(w.x << 16), __uint_as_float(w.x & 0xFFFF0000U),
                               __uint_as_float(w.y << 16), __uint_as_float(w.y & 0xFFFF0000U));
        }
        return *reinterpret_cast<const float4*>(
            passes + own + std::int64_t(at - live) * a.kv_heads * kD + lane * 4);
    };
    float4 q[G];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        q[g] = *reinterpret_cast<const float4*>(
            a.q + (std::int64_t(b) * a.heads + kv * G + g) * kD + lane * 4);
    }
    const float scale = 0.08838834764831845F; // 1 / sqrt(D)
    float best[G];
#pragma unroll
    for (int g = 0; g < G; ++g) { best[g] = -CUDART_INF_F; }
    for (int e = warp; e < count; e += kPassWarps * kAhead) {
        float4 row[kAhead];
#pragma unroll
        for (int i = 0; i < kAhead; ++i) {
            const int at = e + i * kPassWarps;
            row[i] = at < count ? load(a.ring.k, a.own_k, at) : make_float4(0.0F, 0.0F, 0.0F, 0.0F);
        }
#pragma unroll
        for (int i = 0; i < kAhead; ++i) {
            const int at = e + i * kPassWarps;
#pragma unroll
            for (int g = 0; g < G; ++g) {
                float sum = q[g].x * row[i].x;
                sum       = fmaf(q[g].y, row[i].y, sum);
                sum       = fmaf(q[g].z, row[i].z, sum);
                sum       = warp_sum(fmaf(q[g].w, row[i].w, sum)) * scale;
                if (at < count) {
                    if (lane == 0) { score[g][at] = sum; }
                    best[g] = fmaxf(best[g], sum);
                }
            }
        }
    }
    if (lane < G) { top[lane][warp] = best[lane]; }
    __syncthreads();
#pragma unroll
    for (int g = 0; g < G; ++g) {
        best[g] = top[g][0];
#pragma unroll
        for (int w = 1; w < kPassWarps; ++w) { best[g] = fmaxf(best[g], top[g][w]); }
    }
    __syncthreads();
    float4 sum[G];
    float weights[G];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        sum[g]     = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
        weights[g] = 0.0F;
    }
    for (int e = warp; e < count; e += kPassWarps * kAhead) {
        float4 row[kAhead];
#pragma unroll
        for (int i = 0; i < kAhead; ++i) {
            const int at = e + i * kPassWarps;
            row[i] = at < count ? load(a.ring.v, a.own_v, at) : make_float4(0.0F, 0.0F, 0.0F, 0.0F);
        }
#pragma unroll
        for (int i = 0; i < kAhead; ++i) {
            const int at = e + i * kPassWarps;
            if (at >= count) { break; }
#pragma unroll
            for (int g = 0; g < G; ++g) {
                const float w = expf(score[g][at] - best[g]);
                weights[g] += w;
                sum[g].x = fmaf(w, row[i].x, sum[g].x);
                sum[g].y = fmaf(w, row[i].y, sum[g].y);
                sum[g].z = fmaf(w, row[i].z, sum[g].z);
                sum[g].w = fmaf(w, row[i].w, sum[g].w);
            }
        }
    }
    if (lane < G) { total[lane][warp] = weights[lane]; }
#pragma unroll
    for (int g = 0; g < G; ++g) { *reinterpret_cast<float4*>(&held[g][warp][lane * 4]) = sum[g]; }
    __syncthreads();
    if (thread < kD) {
#pragma unroll
        for (int g = 0; g < G; ++g) {
            float value = 0.0F;
#pragma unroll
            for (int w = 0; w < kPassWarps; ++w) { value += held[g][w][thread]; }
            out[g * (2 + kD) + 2 + thread] = value;
        }
    }
    if (thread < G) {
        float all = 0.0F;
#pragma unroll
        for (int w = 0; w < kPassWarps; ++w) { all += total[thread][w]; }
        out[thread * (2 + kD)]     = best[thread];
        out[thread * (2 + kD) + 1] = all;
    }
}

// Block (query head, b): the parts of its context in one softmax.
__global__ void __launch_bounds__(kD) attention_join_kernel(Pass a) {
    ninfer::pdl::arch_enter();
    const int head = int(blockIdx.x), b = int(blockIdx.y), d = int(threadIdx.x);
    const int group = a.heads / a.kv_heads, kv = head / group, g = head % group;
    const float* parts =
        a.partial + (std::int64_t(b) * a.kv_heads + kv) * a.splits * group * (2 + kD);
    const std::int64_t stride = std::int64_t(group) * (2 + kD), at = std::int64_t(g) * (2 + kD);
    float best = -CUDART_INF_F;
    for (int s = 0; s < a.splits; ++s) { best = fmaxf(best, parts[s * stride + at]); }
    float weights = 0.0F, sum = 0.0F;
    for (int s = 0; s < a.splits; ++s) {
        const float* part = parts + s * stride + at;
        if (part[1] <= 0.0F) { continue; }
        const float w = expf(part[0] - best);
        weights       = fmaf(w, part[1], weights);
        sum           = fmaf(w, part[2 + d], sum);
    }
    a.out[(std::int64_t(b) * a.heads + head) * kD + d] = __float2bfloat16_rn(sum / weights);
}

int splits_for(std::uint32_t capacity, int slots) {
    return (int(capacity) + slots + kEntries - 1) / kEntries;
}

// ---- The token ---------------------------------------------------------------------------------

// A part of a softmax: its largest value, the sum of exp(value - largest) and the largest's id.
struct Part {
    float top, sum;
    int id;
};

__device__ __forceinline__ Part joined(const Part& a, const Part& b) {
    if (a.id < 0) { return b; }
    if (b.id < 0) { return a; }
    const bool first = a.top > b.top || (a.top == b.top && a.id < b.id);
    const Part& high = first ? a : b;
    const Part& low  = first ? b : a;
    return {high.top, high.sum + low.sum * expf(low.top - high.top), high.id};
}

constexpr int kPickThreads = 256, kPickBlocks = 32;

__device__ __forceinline__ float capped(float v, float cap) {
    return cap > 0.0F ? cap * tanhf(v / cap) : v;
}

// Joins the block's `n` parts (a power of two) into parts[0].
__device__ __forceinline__ void fold(Part* parts, int n) {
    for (int half = n / 2; half > 0; half /= 2) {
        const int i = int(threadIdx.x);
        if (i < half) { parts[i] = joined(parts[i], parts[i + half]); }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(kPickThreads) pick_part_kernel(PickArgs a) {
    ninfer::pdl::arch_enter();
    __shared__ Part parts[kPickThreads];
    const int block = int(blockIdx.x), b = int(blockIdx.y), thread = int(threadIdx.x);
    const float* logits = a.logits + b * a.stride;
    Part own{0.0F, 0.0F, -1};
    for (int id = block * kPickThreads + thread; id < a.domain; id += kPickBlocks * kPickThreads) {
        const float v = capped(logits[id], a.cap);
        if (!isfinite(v)) { continue; }
        if (own.id < 0) {
            own = {v, 1.0F, id};
        } else if (v > own.top) {
            own = {v, own.sum * expf(own.top - v) + 1.0F, id};
        } else {
            own.sum += expf(v - own.top);
        }
    }
    parts[thread] = own;
    __syncthreads();
    fold(parts, kPickThreads);
    if (thread == 0) { static_cast<Part*>(a.scratch)[b * kPickBlocks + block] = parts[0]; }
}

__global__ void __launch_bounds__(kPickBlocks) pick_join_kernel(PickArgs a) {
    ninfer::pdl::arch_enter();
    __shared__ Part parts[kPickBlocks];
    const int b = int(blockIdx.x), thread = int(threadIdx.x);
    parts[thread] = static_cast<const Part*>(a.scratch)[b * kPickBlocks + thread];
    __syncthreads();
    fold(parts, kPickBlocks);
    if (thread != 0) { return; }
    const Part all = parts[0];
    int id         = 0;
    float p        = 0.0F;
    if (all.id >= 0 && (a.drawn == nullptr || a.drawn[b] >= 0)) { // -1: a row that holds NaN
        id            = a.drawn != nullptr ? a.drawn[b] : all.id;
        const float v = a.drawn != nullptr ? capped(a.logits[b * a.stride + id], a.cap) : all.top;
        p             = expf(v - all.top) / all.sum;
    }
    a.drafts[std::int64_t(b) * a.draft_stride]     = id;
    a.confidence[std::int64_t(b) * a.draft_stride] = p;
    a.tokens[b]                                    = id;
}

void require(bool condition, const char* message) {
    if (!condition) { throw std::invalid_argument(std::string("EAGLE-3 kernels: ") + message); }
}

} // namespace

void mix_columns(const MixArgs& a, int first, int columns, __nv_bfloat16* out,
                 cudaStream_t stream) {
    if (columns <= 0) { return; }
    pdl::launch_arch(columns, kMixThreads, mix_shared_bytes(a), stream, mix_columns_kernel, a,
                     first, out);
    CUDA_CHECK(cudaGetLastError());
}

void mix_last(const MixArgs& a, const float* gate, const std::int32_t* counts,
              const std::int32_t* lanes, int width, int batch, float* state, cudaStream_t stream) {
    pdl::launch_arch(batch, kMixThreads, mix_shared_bytes(a), stream, mix_last_kernel, a, gate,
                     counts, lanes, width, state);
    CUDA_CHECK(cudaGetLastError());
}

void store_context(const __nv_bfloat16* k, const __nv_bfloat16* v, const __nv_bfloat16* norm,
                   float eps, float theta, const std::int32_t* positions,
                   const std::int32_t* counts, const std::int32_t* lanes, int width, int batch,
                   const CyclicKVCacheLayerView& ring, cudaStream_t stream) {
    require(ring.head_dim == kD, "heads of 128 values");
    pdl::launch_arch(dim3(unsigned(width * batch), unsigned(ring.num_kv_heads)), kD, 0, stream,
                     store_context_kernel, k, v, norm, eps, theta, positions, counts, lanes, width,
                     ring.num_kv_heads, ring_of(ring));
    CUDA_CHECK(cudaGetLastError());
}

void pass_input(const InputArgs& a, __nv_bfloat16* residual, cudaStream_t stream) {
    require(a.hidden % kMixThreads == 0, "a hidden width of whole 256 values");
    pdl::launch_arch(a.batch, kMixThreads, 0, stream, pass_input_kernel, a, residual);
    CUDA_CHECK(cudaGetLastError());
}

std::size_t attention_partial_floats(int heads, int batch, std::uint32_t capacity, int slots) {
    return std::size_t(heads) * std::size_t(batch) * std::size_t(splits_for(capacity, slots)) *
           (2 + kD);
}

void attention(const AttentionArgs& a, cudaStream_t stream) {
    const int group = a.kv_heads > 0 ? a.heads / a.kv_heads : 0;
    require(a.ring.head_dim == kD && a.ring.num_kv_heads == a.kv_heads && group >= 1 &&
                group <= kGroup && group * a.kv_heads == a.heads && a.step >= 0 && a.step < a.slots,
            "one to four query heads of 128 values a KV head");
    const Pass pass{a.q,
                    a.k,
                    a.v,
                    a.query_norm,
                    a.key_norm,
                    a.own_k,
                    a.own_v,
                    a.frontiers,
                    a.lanes,
                    ring_of(a.ring),
                    a.partial,
                    a.out,
                    a.heads,
                    a.kv_heads,
                    a.slots,
                    a.step,
                    splits_for(a.ring.capacity, a.slots),
                    a.eps,
                    a.theta};
    const auto batch = unsigned(a.batch);
    pdl::launch_arch(dim3(unsigned(a.heads + a.kv_heads), batch), kD, 0, stream, pass_rows_kernel,
                     pass);
    CUDA_CHECK(cudaGetLastError());
    const dim3 grid(unsigned(pass.splits), unsigned(a.kv_heads), batch);
    const auto part = [&](auto kernel) {
        pdl::launch_arch(grid, kPassWarps * 32, 0, stream, kernel, pass);
        CUDA_CHECK(cudaGetLastError());
    };
    switch (group) {
    case 1:
        part(attention_part_kernel<1>);
        break;
    case 2:
        part(attention_part_kernel<2>);
        break;
    case 3:
        part(attention_part_kernel<3>);
        break;
    default:
        part(attention_part_kernel<4>);
        break;
    }
    pdl::launch_arch(dim3(unsigned(a.heads), batch), kD, 0, stream, attention_join_kernel, pass);
    CUDA_CHECK(cudaGetLastError());
}

std::size_t pick_scratch_bytes(int batch) {
    return std::size_t(batch) * kPickBlocks * sizeof(Part);
}

void pick(const PickArgs& a, cudaStream_t stream) {
    pdl::launch_arch(dim3(kPickBlocks, unsigned(a.batch)), kPickThreads, 0, stream,
                     pick_part_kernel, a);
    CUDA_CHECK(cudaGetLastError());
    pdl::launch_arch(a.batch, kPickBlocks, 0, stream, pick_join_kernel, a);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::models::eagle3::kernels
