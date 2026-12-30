#include "models/hy4_flash/vision_kernels.h"

#include <cuda_bf16.h>

#include <cmath>
#include <stdexcept>
#include <string>

namespace ninfer::models::hy4_flash::vision_kernels {
namespace {

void check_launch(const char* what) {
    const cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string("Hy4-Flash vision ") + what + ": " +
                                 cudaGetErrorString(status));
    }
}

int blocks_for(std::int64_t n) { return int((n + 255) / 256); }

void check_width(const char* what, int hidden) {
    if (hidden % 128 != 0 || hidden > 4096) {
        throw std::invalid_argument(std::string("Hy4-Flash vision ") + what +
                                    ": hidden % 128 != 0 or > 4096");
    }
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) { v += __shfl_xor_sync(0xFFFFFFFFu, v, o); }
    return v;
}

// The sum over the block (blockDim.x a multiple of 32, at most 1024); every thread gets it.
__device__ float block_sum(float v) {
    __shared__ float partial[32];
    __shared__ float total;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) { partial[warp] = v; }
    __syncthreads();
    if (warp == 0) {
        const float s = warp_sum(lane < int(blockDim.x >> 5) ? partial[lane] : 0.0f);
        if (lane == 0) { total = s; }
    }
    __syncthreads();
    return total;
}

struct Sample {
    int first, second;
    float weight; // of the second
};

__device__ __forceinline__ Sample sample(int i, int side, int grid) {
    const float scale = (float(side) + 0.1f) / float(grid);
    const float at    = (float(i) + 0.5f) / scale - 0.5f;
    const int below   = int(floorf(at));
    const int first   = min(max(below, 0), grid - 1);
    return {first, min(max(below + 1, 0), grid - 1), fminf(fmaxf(at - float(first), 0.0f), 1.0f)};
}

// Block p.
__global__ void embed_kernel(const float* __restrict__ x, const float* __restrict__ bias,
                             const float* __restrict__ positions, int grid, int grid_w, int grid_h,
                             int hidden, float* __restrict__ h) {
    const int p    = blockIdx.x;
    const Sample r = sample(p / grid_w, grid_h, grid), c = sample(p % grid_w, grid_w, grid);
    const float w00 = (1.0f - r.weight) * (1.0f - c.weight), w01 = (1.0f - r.weight) * c.weight;
    const float w10 = r.weight * (1.0f - c.weight), w11 = r.weight * c.weight;
    const float* p00       = positions + (std::int64_t(r.first) * grid + c.first) * hidden;
    const float* p01       = positions + (std::int64_t(r.first) * grid + c.second) * hidden;
    const float* p10       = positions + (std::int64_t(r.second) * grid + c.first) * hidden;
    const float* p11       = positions + (std::int64_t(r.second) * grid + c.second) * hidden;
    const std::int64_t row = std::int64_t(p) * hidden;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        const float at = w00 * p00[i] + w01 * p01[i] + w10 * p10[i] + w11 * p11[i];
        h[row + i]     = at + x[row + i] + bias[i];
    }
}

__device__ __forceinline__ float sum4(const float4& v) { return v.x + v.y + v.z + v.w; }

// Block p, one float4 of the row per thread.
__global__ void layer_norm_kernel(const float* __restrict__ h, int hidden,
                                  const float* __restrict__ norm, const float* __restrict__ bias,
                                  float eps, __nv_bfloat16* __restrict__ xn) {
    const std::int64_t row = std::int64_t(blockIdx.x) * hidden;
    const int i            = threadIdx.x * 4;
    float4 v               = *reinterpret_cast<const float4*>(h + row + i);
    const float mean       = block_sum(sum4(v)) / float(hidden);
    v.x -= mean;
    v.y -= mean;
    v.z -= mean;
    v.w -= mean;
    const float squares = block_sum(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w);
    const float scale   = rsqrtf(squares / float(hidden) + eps);
    const float4 w      = *reinterpret_cast<const float4*>(norm + i);
    const float4 b      = *reinterpret_cast<const float4*>(bias + i);
    xn[row + i]         = __float2bfloat16_rn(v.x * scale * w.x + b.x);
    xn[row + i + 1]     = __float2bfloat16_rn(v.y * scale * w.y + b.y);
    xn[row + i + 2]     = __float2bfloat16_rn(v.z * scale * w.z + b.z);
    xn[row + i + 3]     = __float2bfloat16_rn(v.w * scale * w.w + b.w);
}

__global__ void rms_norm_kernel(const float* __restrict__ h, int hidden,
                                const float* __restrict__ norm, float eps,
                                __nv_bfloat16* __restrict__ xn) {
    const std::int64_t row = std::int64_t(blockIdx.x) * hidden;
    const int i            = threadIdx.x * 4;
    const float4 v         = *reinterpret_cast<const float4*>(h + row + i);
    const float squares    = block_sum(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w);
    const float scale      = rsqrtf(squares / float(hidden) + eps);
    const float4 w         = *reinterpret_cast<const float4*>(norm + i);
    xn[row + i]            = __float2bfloat16_rn(v.x * scale * w.x);
    xn[row + i + 1]        = __float2bfloat16_rn(v.y * scale * w.y);
    xn[row + i + 2]        = __float2bfloat16_rn(v.z * scale * w.z);
    xn[row + i + 3]        = __float2bfloat16_rn(v.w * scale * w.w);
}

struct Identity {
    __device__ float operator()(float v) const { return v; }
};

struct GeluTanh {
    __device__ float operator()(float v) const {
        return 0.5f * v * (1.0f + tanhf(0.79788456080286536f * (v + 0.044715f * v * v * v)));
    }
};

struct GeluErf {
    // 1 + erf(v / sqrt(2)) as erfc(-v / sqrt(2)), which keeps the negative tail's small values.
    __device__ float operator()(float v) const {
        return 0.5f * v * erfcf(v * -0.70710678118654752f);
    }
};

template <class Map>
__global__ void map_bias_kernel(const float* __restrict__ x, const float* __restrict__ bias,
                                std::int64_t n, int width, __nv_bfloat16* __restrict__ out) {
    const std::int64_t k = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= n) { return; }
    out[k] = __float2bfloat16_rn(Map{}(x[k] + bias[k % width]));
}

template <class Map>
void map_bias(const char* what, const float* x, const float* bias, int rows, int width,
              __nv_bfloat16* out, cudaStream_t stream) {
    const std::int64_t n = std::int64_t(rows) * width;
    if (n <= 0) { return; }
    map_bias_kernel<Map><<<blocks_for(n), 256, 0, stream>>>(x, bias, n, width, out);
    check_launch(what);
}

__global__ void accumulate_kernel(float* __restrict__ h, const float* __restrict__ x,
                                  const float* __restrict__ bias, std::int64_t n, int width) {
    const std::int64_t k = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= n) { return; }
    h[k] += x[k] + bias[k % width];
}

__global__ void merge_kernel(const __nv_bfloat16* __restrict__ x, int grid_w, int hidden, int m,
                             std::int64_t n, __nv_bfloat16* __restrict__ cells) {
    const std::int64_t k = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= n) { return; }
    const int features = hidden * m * m, columns = grid_w / m;
    const std::int64_t cell = k / features;
    const int f             = int(k % features);
    const int c = f / (m * m), ky = f % (m * m) / m, kx = f % m;
    const std::int64_t y = cell / columns * m + ky, at = cell % columns * m + kx;
    cells[k] = x[(y * grid_w + at) * hidden + c];
}

// Block t: prompt row t.
__global__ void span_kernel(const float* __restrict__ x, const float* __restrict__ bias,
                            const float* __restrict__ newline, int columns, int width,
                            __nv_bfloat16* __restrict__ out) {
    const int t = blockIdx.x, y = t / (columns + 1), c = t % (columns + 1);
    const float* src   = c == columns ? newline : x + (std::int64_t(y) * columns + c) * width;
    __nv_bfloat16* dst = out + std::int64_t(t) * width;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        dst[i] = __float2bfloat16_rn(c == columns ? src[i] : src[i] + bias[i]);
    }
}

} // namespace

void embed(const float* x, const float* bias, const float* positions, int grid, int grid_w,
           int grid_h, int hidden, float* h, cudaStream_t stream) {
    if (grid_w <= 0 || grid_h <= 0) { return; }
    embed_kernel<<<grid_w * grid_h, 256, 0, stream>>>(x, bias, positions, grid, grid_w, grid_h,
                                                      hidden, h);
    check_launch("embed");
}

void layer_norm(const float* h, int patches, int hidden, const float* norm, const float* bias,
                float eps, __nv_bfloat16* xn, cudaStream_t stream) {
    check_width("layer_norm", hidden);
    if (patches <= 0) { return; }
    layer_norm_kernel<<<patches, hidden / 4, 0, stream>>>(h, hidden, norm, bias, eps, xn);
    check_launch("layer_norm");
}

void rms_norm(const float* h, int patches, int hidden, const float* norm, float eps,
              __nv_bfloat16* xn, cudaStream_t stream) {
    check_width("rms_norm", hidden);
    if (patches <= 0) { return; }
    rms_norm_kernel<<<patches, hidden / 4, 0, stream>>>(h, hidden, norm, eps, xn);
    check_launch("rms_norm");
}

void add_bias(const float* x, const float* bias, int rows, int width, __nv_bfloat16* out,
              cudaStream_t stream) {
    map_bias<Identity>("add_bias", x, bias, rows, width, out, stream);
}

void accumulate(float* h, const float* x, const float* bias, int rows, int width,
                cudaStream_t stream) {
    const std::int64_t n = std::int64_t(rows) * width;
    if (n <= 0) { return; }
    accumulate_kernel<<<blocks_for(n), 256, 0, stream>>>(h, x, bias, n, width);
    check_launch("accumulate");
}

void gelu_tanh(const float* x, const float* bias, int rows, int width, __nv_bfloat16* out,
               cudaStream_t stream) {
    map_bias<GeluTanh>("gelu_tanh", x, bias, rows, width, out, stream);
}

void gelu_erf(const float* x, const float* bias, int rows, int width, __nv_bfloat16* out,
              cudaStream_t stream) {
    map_bias<GeluErf>("gelu_erf", x, bias, rows, width, out, stream);
}

void merge(const __nv_bfloat16* x, int grid_w, int grid_h, int hidden, int m, __nv_bfloat16* cells,
           cudaStream_t stream) {
    if (m <= 0 || grid_w % m != 0 || grid_h % m != 0) {
        throw std::invalid_argument("Hy4-Flash vision merge: the grid is whole cells");
    }
    const std::int64_t n = std::int64_t(grid_w) * grid_h * hidden;
    if (n <= 0) { return; }
    merge_kernel<<<blocks_for(n), 256, 0, stream>>>(x, grid_w, hidden, m, n, cells);
    check_launch("merge");
}

void span(const float* x, const float* bias, const float* newline, int rows, int columns, int width,
          __nv_bfloat16* out, cudaStream_t stream) {
    if (rows <= 0 || columns <= 0) { return; }
    span_kernel<<<rows*(columns + 1), 256, 0, stream>>>(x, bias, newline, columns, width, out);
    check_launch("span");
}

} // namespace ninfer::models::hy4_flash::vision_kernels
