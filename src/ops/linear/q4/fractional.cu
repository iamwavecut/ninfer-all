#include "ops/linear/q4/fractional.h"

#include "core/device_launch.h"
#include "core/fractional_q4.cuh"
#include "ops/common/device_multiprocessors.h"
#include "core/qtype.h"
#include "ops/common/mma.cuh"

#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

using B = __nv_bfloat16;

template <class Out>
__device__ __forceinline__ void store(Out* dst, float value) {
    *dst = value;
}

// One warp per output for a single token and on devices without BF16 MMA. Each lane
// reads a word of eight codes and owns the same eight positions across all groups.
template <class Out>
__global__ void vector_product(const FractionalQ4Block* weights, const B* x, Out* out, int n, int k,
                               int tokens) {
    const int lane   = threadIdx.x % 32;
    const auto index = std::int64_t(blockIdx.x) * 4 + threadIdx.x / 32;
    if (index >= std::int64_t(n) * tokens) { return; }
    const auto* row = weights + (index % n) * (k / 256);
    x += (index / n) * k;
    float sum = 0;
    for (int g = 0; g < k / 256; ++g) {
        const auto& group = row[g];
        unsigned codes    = reinterpret_cast<const unsigned*>(group.codes)[lane];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            sum = fmaf(__bfloat162float(group.value(codes & 15)),
                       __bfloat162float(x[g * 256 + lane * 8 + j]), sum);
            codes >>= 4;
        }
    }
    for (int d = 16; d; d >>= 1) { sum += __shfl_down_sync(0xffffffff, sum, d); }
    if (!lane) { store(out + index, sum); }
}

__device__ __forceinline__ unsigned pair(const FractionalQ4Block& group, int at) {
    const unsigned byte = group.codes[at];
    return unsigned(__bfloat16_as_ushort(group.value(byte & 15))) |
           (unsigned(__bfloat16_as_ushort(group.value(byte >> 4))) << 16);
}

// Each warp reuses one represented 16 x 16 tile across M groups of eight tokens.
// Keep the full K reduction on that warp and mask the last token tile on load and store.
template <class Out>
__global__ void prompt_product(const FractionalQ4Block* weights, const B* x, Out* out, int n, int k,
                               int tokens) {
#if __CUDA_ARCH__ >= 800
    constexpr int M = 8;
    const int lane = threadIdx.x % 32, r = lane / 4, c = lane % 4;
    const int row = (int(blockIdx.x) * 4 + threadIdx.x / 32) * 16;
    if (row >= n) { return; }
    const int token  = blockIdx.y * (M * 8);
    const int groups = k / 256;
    const auto* a    = weights + std::int64_t(row + r) * groups;
    float result[M][4]{};
    for (int g = 0; g < groups; ++g) {
        const auto& lo = a[g];
        const auto& hi = a[8 * groups + g];
#    pragma unroll 4
        for (int j = 0; j < 16; ++j) {
            const int pos     = 8 * j + c;
            const unsigned a0 = pair(lo, pos), a1 = pair(hi, pos);
            const unsigned a2 = pair(lo, pos + 4), a3 = pair(hi, pos + 4);
#    pragma unroll
            for (int m = 0; m < M; ++m) {
                unsigned b0 = 0, b1 = 0;
                const int t = token + 8 * m + r;
                if (t < tokens) {
                    const auto* b = reinterpret_cast<const unsigned*>(x + std::int64_t(t) * k +
                                                                      g * 256 + 16 * j);
                    b0            = b[c];
                    b1            = b[c + 4];
                }
                auto& v = result[m];
                mma_bf16(v[0], v[1], v[2], v[3], a0, a1, a2, a3, b0, b1);
            }
        }
    }
#    pragma unroll
    for (int m = 0; m < M; ++m) {
#    pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int t = token + m * 8 + c * 2 + i % 2;
            if (t < tokens) {
                store(out + std::int64_t(t) * n + row + r + (i / 2) * 8, result[m][i]);
            }
        }
    }
#endif
}

// Verification uses 8*M tokens. W warps partition whole groups and
// sum the FP32 partial dots in warp order. Keep the 64-token prompt
// kernel separate so it can spend registers on activation reuse.
template <int M, int W, class Out>
__global__ void matrix_product(const FractionalQ4Block* weights, const B* x, Out* out, int n, int k,
                               int tokens) {
#if __CUDA_ARCH__ >= 800
    const int lane = threadIdx.x % 32, r = lane / 4, c = lane % 4;
    const int warp   = threadIdx.x / 32;
    const int row    = int(blockIdx.x) * 16;
    const int token  = blockIdx.y * (M * 8);
    const int groups = k / 256;
    const auto* a    = weights + std::int64_t(row + r) * groups;
    float result[M][4]{};
    for (int g = warp; g < groups; g += W) {
        const auto& lo = a[g];
        const auto& hi = a[8 * groups + g];
#    pragma unroll 2
        for (int part = 0; part < 4; ++part) {
            unsigned l[4], h[4];
#    pragma unroll
            // Four lanes share two code words from each row. Each lane needs byte c
            // of both words. For prompt tiles the extra registers cost more than the loads.
            for (int i = 0; i < 4; i++) {
                const int pos  = 32 * part + 8 * i;
                const auto* lw = reinterpret_cast<const unsigned*>(lo.codes + pos);
                const auto* hw = reinterpret_cast<const unsigned*>(hi.codes + pos);
                const auto u   = (c < 2 ? lw[c] : hw[c - 2]);
                l[i]           = __shfl_sync(0xffffffff, u, 0, 4);
                h[i]           = __shfl_sync(0xffffffff, u, 2, 4);
                const auto l2  = __shfl_sync(0xffffffff, u, 1, 4);
                const auto h2  = __shfl_sync(0xffffffff, u, 3, 4);
                l[i]           = __byte_perm(l[i], l2, 0x4440 + 0x11 * c);
                h[i]           = __byte_perm(h[i], h2, 0x4440 + 0x11 * c);
            }
#    pragma unroll
            for (int i = 0; i < 4; i++) {
                const int j = part * 4 + i;
                auto decode = [](const FractionalQ4Block& group, unsigned byte) {
                    return unsigned(__bfloat16_as_ushort(group.value(byte & 15))) |
                           (unsigned(__bfloat16_as_ushort(group.value((byte >> 4) & 15))) << 16);
                };
                const unsigned a0 = decode(lo, l[i]), a1 = decode(hi, h[i]);
                const unsigned a2 = decode(lo, l[i] >> 8), a3 = decode(hi, h[i] >> 8);
#    pragma unroll
                for (int m = 0; m < M; ++m) {
                    unsigned b0 = 0, b1 = 0;
                    const int t = token + 8 * m + r;
                    if (t < tokens) {
                        const auto* b = reinterpret_cast<const unsigned*>(x + std::int64_t(t) * k +
                                                                          g * 256 + 16 * j);
                        b0            = b[c];
                        b1            = b[c + 4];
                    }
                    auto& v = result[m];
                    mma_bf16(v[0], v[1], v[2], v[3], a0, a1, a2, a3, b0, b1);
                }
            }
        }
    }
    __shared__ float4 parts[W][M][32];
#    pragma unroll
    for (int m = 0; m < M; ++m) {
        const auto& v        = result[m];
        parts[warp][m][lane] = make_float4(v[0], v[1], v[2], v[3]);
    }
    __syncthreads();
    for (int m = warp; m < M; m += W) {
        float4 v = parts[0][m][lane];
#    pragma unroll
        for (int i = 1; i < W; ++i) {
            const float4 u = parts[i][m][lane];
            v.x += u.x;
            v.y += u.y;
            v.z += u.z;
            v.w += u.w;
        }
        const int t = token + 8 * m + c * 2;
        if (t >= tokens) continue;
        auto* y = out + std::int64_t(t) * n + row + r;
        store(y, v.x);
        store(y + 8, v.z);
        if (t + 1 < tokens) {
            store(y + n, v.y);
            store(y + n + 8, v.w);
        }
    }
#endif
}

template <class Out>
void launch(const Tensor& x, const Weight& w, Out* out, cudaStream_t stream) {
    const auto* a = static_cast<const FractionalQ4Block*>(w.qdata);
    const auto* b = static_cast<const B*>(x.data);
    const int t   = x.ne[1];
    if (t == 1 || current_device_compute_capability(0) < 80) {
        const auto blocks = (std::int64_t(w.n) * t + 3) / 4;
        if (blocks > 0x7fffffff) { throw std::invalid_argument("fractional Q4: grid too large"); }
        vector_product<<<unsigned(blocks), 128, 0, stream>>>(a, b, out, w.n, w.k, t);
    } else {
        const unsigned rows = unsigned(w.n) / 16;
        // RTX 4090, Muse target. Narrow verification benefits from more K
        // partitions for long dots and wide output matrices. For 4K prompts
        // the one-warp reduction is faster end to end.
        if (t <= 8) {
            matrix_product<1, 8><<<rows, 256, 0, stream>>>(a, b, out, w.n, w.k, t);
        } else if (t <= 16) {
            if (w.n >= 39936 || w.k >= 19968) {
                matrix_product<2, 8><<<rows, 256, 0, stream>>>(a, b, out, w.n, w.k, t);
            } else {
                matrix_product<2, 4><<<rows, 128, 0, stream>>>(a, b, out, w.n, w.k, t);
            }
        } else {
            const unsigned tiles = (unsigned(t) + 63) / 64;
            if (tiles > 65535) { throw std::invalid_argument("fractional Q4: too many tokens"); }
            prompt_product<<<dim3((rows + 3) / 4, tiles), 128, 0, stream>>>(a, b, out, w.n, w.k, t);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void validate_fractional_q4(int n, int k, LinearPolicy policy) {
    if (k <= 0 || k % 256 || n <= 0 || n % 16 || policy != LinearPolicy::A16Only) {
        throw std::invalid_argument(
            "fractional Q4: expected A16, complete 16-row tiles and 256-column groups");
    }
}

void fractional_q4(const Tensor& x, const Weight& w, Tensor& out, LinearPolicy policy,
                   cudaStream_t stream) {
    validate_fractional_q4(w.n, w.k, policy);
    if (w.layout != QuantLayout::RowBlocks || !w.qdata ||
        reinterpret_cast<std::uintptr_t>(w.qdata) % 4 || w.group != 256) {
        throw std::invalid_argument("fractional Q4: invalid row blocks");
    }
    if (out.dtype == DType::FP32) {
        launch(x, w, static_cast<float*>(out.data), stream);
    } else {
        launch(x, w, static_cast<B*>(out.data), stream);
    }
}

} // namespace ninfer::ops::detail
