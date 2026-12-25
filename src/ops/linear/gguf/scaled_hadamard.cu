#include "ops/linear/gguf/scaled_hadamard.h"

#include "core/device_launch.h"
#include "core/layout.h"
#include "ops/common/cublas_call.h"
#include "ops/kernel/hadamard_transform.cuh"
#include "ops/linear/gguf/gguf_linear.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

// One octave of correctly rounded 2^(i/24). Adjusting the binary exponent is exact
// for all 256 codes. Do not truncate gain * scale to a half or to a BF16 word.
__device__ __constant__ float octave[24] = {
    1.0f,        1.02930224f, 1.05946314f, 1.09050775f, 1.12246203f, 1.15535271f,
    1.18920708f, 1.2240535f,  1.25992107f, 1.29683959f, 1.33483982f, 1.3739537f,
    1.41421354f, 1.45565319f, 1.49830711f, 1.54221082f, 1.58740103f, 1.63391542f,
    1.68179286f, 1.73107314f, 1.78179741f, 1.8340081f,  1.8877486f,  1.94306386f};
__device__ __constant__ float gain[4] = {0.62f, 0.86f, 1.12f, 1.48f};

using Byte = unsigned char;

__device__ __forceinline__ float magnitude(const Byte* b, int chunk) {
    const int s       = int(b[56 + chunk / 8]) + 16; // s - 6 * 24 = code - 128
    const float scale = __int_as_float(__float_as_int(octave[s % 24]) + (s / 24 - 6) * (1 << 23));
    return scale * gain[(b[52 + chunk / 4] >> (2 * (chunk % 4))) & 3];
}

__device__ __forceinline__ float digit(int byte, int power) {
    return float((((byte * power) & 255) * 3 >> 8) - 1);
}

template <QType Type>
__device__ __forceinline__ float element(const Byte* row, int i) {
    if constexpr (Type == QType::GGUF_TQ1_G) {
        const Byte* b = row + (i / 256) * 58;
        const int c = i / 16 % 16, j = i % 16;
        const int p     = c < 10 ? c / 2 : c < 15 ? c - 10 : j / 4;
        const int at    = c < 10 ? (c % 2) * 16 + j : c < 15 ? 32 + j : 48 + j % 4;
        const int power = p == 0 ? 1 : p == 1 ? 3 : p == 2 ? 9 : p == 3 ? 27 : 81;
        return digit(b[at], power) * magnitude(b, c);
    } else {
        constexpr bool affine = Type == QType::GGUF_Q4_1;
        const Byte* b         = row + (i / 32) * (Type == QType::GGUF_Q8_0 ? 34 : affine ? 20 : 18);
        const auto* words     = reinterpret_cast<const __half*>(b);
        const float d         = __half2float(words[0]);
        if constexpr (Type == QType::GGUF_Q8_0) {
            return d * float(reinterpret_cast<const signed char*>(b + 2)[i % 32]);
        } else {
            const int v = (b[(affine ? 4 : 2) + i % 16] >> ((i % 32) / 16 * 4)) & 15;
            return affine ? d * v + __half2float(words[1]) : d * (v - 8);
        }
    }
}

// One CTA per block. The eight values a lane and the warp butterflies are shared
// with the sign-only transform. Upper stages exchange whole quarters in shared memory.
template <int Block, QType Table = QType::BF16>
__global__ void transform(const __nv_bfloat16* x, const float* factors, int k, float* out,
                          const Byte* table, int row_bytes, const int* ids, __nv_bfloat16* draft) {
    __shared__ float shared[Block];
    const int base    = int(blockIdx.x) * Block;
    const int i       = int(threadIdx.x) * 8;
    const int at      = base + i;
    const auto offset = std::int64_t(blockIdx.y) * k + at;
    float v[8];
    if constexpr (Table == QType::BF16) {
        hadamard_unpack8(*reinterpret_cast<const uint4*>(x + offset), v);
#pragma unroll
        for (int j = 0; j < 8; ++j) { v[j] *= factors[at + j]; }
    } else {
        const auto* row = table + std::int64_t(ids[blockIdx.y]) * row_bytes;
#pragma unroll
        for (int j = 0; j < 8; ++j) { v[j] = element<Table>(row, at + j); }
    }
    hadamard_quarter_low_bits(v, int(threadIdx.x) & 31);
#pragma unroll
    for (int j = 0; j < 8; ++j) { shared[i + j] = v[j]; }
    __syncthreads();
#pragma unroll
    for (int step = 256; step < Block; step *= 2) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int pair = int(threadIdx.x) + j * (Block / 8);
            const int a    = pair + (pair / step) * step;
            const float lo = shared[a], hi = shared[a + step];
            shared[a]        = lo + hi;
            shared[a + step] = lo - hi;
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        float value = shared[i + j] * HadamardUnit<Block>::kNormalizer;
        if constexpr (Table != QType::BF16) { value *= factors[at + j]; }
        if (draft) {
            draft[offset + j] = __float2bfloat16_rn(value);
        } else {
            out[offset + j] = value;
        }
    }
}

constexpr int kVectorColumns = 32;
constexpr int kScratchBytes  = 32 << 20;

// One warp decodes 256 trits in the order j, j+32, ... for each lane j.
// Reuse each weight across the verification columns without changing their reduction.
template <int Tile>
__global__ void ternary_product(const Byte* w, int bytes, int n, int k, const float* x,
                                const float* scale, float* out, int stride, int columns) {
    const int r = int(blockIdx.x) * 4 + int(threadIdx.x) / 32;
    if (r >= n) { return; }
    const int lane = threadIdx.x % 32, half = lane / 16;
    const int col   = int(blockIdx.y) * Tile;
    const Byte* row = w + std::int64_t(r) * bytes;
    x += std::int64_t(col) * k + lane;
    float sum[Tile]{};
    for (int i = 0; i < k; i += 256, row += 58) {
        const int a = row[lane], b = row[32 + lane % 16], c = row[48 + lane % 4];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int p     = j < 5 ? j : j == 7 && half ? lane % 16 / 4 : (j - 5) * 2 + half;
            const int power = p == 0 ? 1 : p == 1 ? 3 : p == 2 ? 9 : p == 3 ? 27 : 81;
            const float v   = digit(j < 5            ? a
                                    : j == 7 && half ? c
                                                     : b,
                                    power) *
                              magnitude(row, j * 2 + half);
#pragma unroll
            for (int t = 0; t < Tile; ++t) {
                if (Tile == 1 || col + t < columns) {
                    sum[t] = fmaf(v, x[t * k + i + 32 * j], sum[t]);
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < Tile; ++t) {
#pragma unroll
        for (int d = 16; d; d /= 2) { sum[t] += __shfl_down_sync(0xffffffff, sum[t], d); }
        if (lane == 0 && col + t < columns) {
            out[std::int64_t(col + t) * stride + r] = sum[t] * scale[r];
        }
    }
}

// At the intermediate row counts, smaller tiles expose more warps to the device.
// Long rows amortize the extra registers for eight columns on a wide verification.
void ternary_vectors(const Byte* data, int bytes, int n, int k, const float* rotated,
                     const float* scale, float* out, int stride, int columns, cudaStream_t stream) {
    const auto run = [&]<int Tile>() {
        const dim3 grid((n + 3) / 4, (columns + Tile - 1) / Tile);
        ternary_product<Tile>
            <<<grid, 128, 0, stream>>>(data, bytes, n, k, rotated, scale, out, stride, columns);
    };
    const bool middle = n > 4096 && n <= 8192;
    if (columns == 1) { return run.template operator()<1>(); }
    if (columns <= 2 || (middle && columns <= 4)) { return run.template operator()<2>(); }
    if (columns <= 4 || (middle && (columns <= 16 || k <= 4096))) {
        return run.template operator()<4>();
    }
    run.template operator()<8>();
}

// A warp owns a row, with the same reduction for each decode and verification column.
template <QType Type>
__global__ void vector_product(const Byte* w, int bytes, int n, int k, const float* x,
                               const float* scale, float* out, int stride) {
    const int r = int(blockIdx.x) * 4 + int(threadIdx.x) / 32;
    if (r >= n) { return; }
    const int lane  = threadIdx.x % 32;
    const Byte* row = w + std::int64_t(r) * bytes;
    x += std::int64_t(blockIdx.y) * k;
    float sum = 0;
    for (int j = lane; j < k; j += 32) { sum = fmaf(element<Type>(row, j), x[j], sum); }
#pragma unroll
    for (int delta = 16; delta; delta /= 2) { sum += __shfl_down_sync(0xffffffff, sum, delta); }
    if (lane == 0) { out[std::int64_t(blockIdx.y) * stride + r] = scale ? sum * scale[r] : sum; }
}

template <QType Type>
__global__ void unpack(const Byte* w, int bytes, int k, float* slab) {
    const int i = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (i < k) { slab[blockIdx.y * k + i] = element<Type>(w + blockIdx.y * bytes, i); }
}

__global__ void scale_rows(float* out, int stride, int n, const float* scale) {
    const int r = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (r < n) { out[std::int64_t(blockIdx.y) * stride + r] *= scale[r]; }
}

int slab_rows(const Weight& w) { return std::min(w.n, std::max(1, kScratchBytes / 4 / w.k)); }

template <class Run>
void with_block(int k, ScaledHadamard scales, Run run) {
    if (!scales.input || !scales.block || k % scales.block) {
        throw std::invalid_argument("scaled Hadamard: missing factors or incomplete block");
    }
    switch (scales.block) {
    case 512:
        return run.template operator()<512>();
    case 1024:
        return run.template operator()<1024>();
    case 4096:
        return run.template operator()<4096>();
    default:
        throw std::invalid_argument("scaled Hadamard: unsupported block");
    }
}

template <class Run>
void with_type(const Weight& w, Run run) {
    require_gguf(w, "scaled Hadamard");
    if (w.input_columns || w.output_rows) {
        throw std::invalid_argument("scaled Hadamard: unexpected gather");
    }
    switch (w.qtype) {
    case QType::GGUF_TQ1_G:
        return run.template operator()<QType::GGUF_TQ1_G>();
    case QType::GGUF_Q8_0:
        return run.template operator()<QType::GGUF_Q8_0>();
    case QType::GGUF_Q4_0:
        return run.template operator()<QType::GGUF_Q4_0>();
    case QType::GGUF_Q4_1:
        return run.template operator()<QType::GGUF_Q4_1>();
    default:
        throw std::invalid_argument("scaled Hadamard: unsupported matrix");
    }
}

int row_bytes(const Weight& w) {
    const auto b = gguf_block_shape(w.qtype);
    return w.k / b.elements * b.bytes;
}

} // namespace

std::size_t scaled_project_bytes(const Weight& w, int columns) {
    WorkspaceLayoutBuilder layout;
    (void)layout.alloc_bytes(std::size_t(w.k) * columns * sizeof(float));
    if (columns > kVectorColumns) {
        (void)layout.alloc_bytes(std::size_t(w.k) * slab_rows(w) * sizeof(float));
    }
    return layout.peak_bytes(1);
}

void scaled_project(const Weight& w, ScaledHadamard scales, const __nv_bfloat16* x, int columns,
                    float* out, int stride, WorkspaceArena& workspace, cudaStream_t stream) {
    if (columns <= 0 || !x || !out || stride < w.n || w.k <= 0 ||
        (w.qtype == QType::GGUF_TQ1_G && !scales.output)) {
        throw std::invalid_argument("scaled Hadamard: invalid projection or missing output scale");
    }
    auto scope    = workspace.scope();
    auto* rotated = static_cast<float*>(workspace.alloc(DType::FP32, {w.k, columns}).data);
    with_block(w.k, scales, [&]<int Block>() {
        transform<Block><<<dim3(w.k / Block, columns), Block / 8, 0, stream>>>(
            x, scales.input, w.k, rotated, nullptr, 0, nullptr, nullptr);
    });
    const auto* data = static_cast<const Byte*>(w.qdata);
    with_type(w, [&]<QType Type>() {
        const int bytes = row_bytes(w);
        if (columns <= kVectorColumns) {
            if constexpr (Type == QType::GGUF_TQ1_G) {
                ternary_vectors(data, bytes, w.n, w.k, rotated, scales.output, out, stride, columns,
                                stream);
            } else {
                vector_product<Type><<<dim3((w.n + 3) / 4, columns), 128, 0, stream>>>(
                    data, bytes, w.n, w.k, rotated, scales.output, out, stride);
            }
            return;
        }
        const int rows = slab_rows(w);
        auto* slab     = static_cast<float*>(workspace.alloc(DType::FP32, {w.k, rows}).data);
        const CublasCall blas(stream);
        const float alpha = 1, beta = 0;
        for (int at = 0; at < w.n; at += rows) {
            const int n = std::min(w.n - at, rows);
            unpack<Type><<<dim3((w.k + 255) / 256, n), 256, 0, stream>>>(
                data + std::int64_t(at) * bytes, bytes, w.k, slab);
            if (cublasGemmEx(blas.handle(), CUBLAS_OP_T, CUBLAS_OP_N, n, columns, w.k, &alpha, slab,
                             CUDA_R_32F, w.k, rotated, CUDA_R_32F, w.k, &beta, out + at, CUDA_R_32F,
                             stride, CUBLAS_COMPUTE_32F_PEDANTIC,
                             CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
                throw std::runtime_error("scaled Hadamard: FP32 GEMM failed");
            }
        }
        if (scales.output) {
            scale_rows<<<dim3((w.n + 255) / 256, columns), 256, 0, stream>>>(out, stride, w.n,
                                                                             scales.output);
        }
    });
    CUDA_CHECK(cudaGetLastError());
}

void scaled_embed(const Weight& table, ScaledHadamard scales, const std::int32_t* ids, int columns,
                  float* rows, __nv_bfloat16* draft_rows, cudaStream_t stream) {
    if (!ids || columns <= 0 || (!rows == !draft_rows) || scales.output) {
        throw std::invalid_argument("scaled Hadamard: invalid embedding operands");
    }
    with_type(table, [&]<QType Type>() {
        with_block(table.k, scales, [&]<int Block>() {
            transform<Block, Type><<<dim3(table.k / Block, columns), Block / 8, 0, stream>>>(
                nullptr, scales.input, table.k, rows, static_cast<const Byte*>(table.qdata),
                row_bytes(table), ids, draft_rows);
        });
    });
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
