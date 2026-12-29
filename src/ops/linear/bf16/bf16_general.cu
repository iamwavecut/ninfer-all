#include "ops/linear/bf16/bf16_general.cuh"
#include "core/device_launch.h"
#include "core/work_observer.h"
#include "ops/linear/bf16/bf16_dispatch.h"
#include "ops/linear/bf16/bf16_vector.h"
#include "ops/common/bf16_lt.h"
#include "ops/common/cublas_call.h"
#include "ops/common/device_tier.h"

#include "ops/common/device_route_lookup.h"
#include <cublas_v2.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <new>
#include <span>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

// From this width a runtime-shape product takes cuBLAS's BF16 GEMM (FP32 accumulator) instead of the
// kernels of this file: every width the GEMV form leaves on the cards with BF16 tensor cores (a
// [1664, 6656] matrix by 32 columns: 16 us on an RTX 5090, 19 on an RTX 4090, 44 on an RTX 3090 and
// 20 on an A100, against 71, 68, 168 and 83 in the GEMV form). cuBLAS has none for earlier cards,
// where the same product takes it 951 us at any width up to 128 on a Quadro RTX 6000.
std::int32_t cublas_min_tokens() {
    const DeviceTier tier = current_device_tier();
    return tier == DeviceTier::Ampere || tier == DeviceTier::Blackwell ? kGemvMaxTokens + 1 : 64;
}

// out[T, N] = x[T, K] * weight[N, K]^T: column-major, the weight is a K x N matrix read
// transposed, x a K x T one and out an N x T one, BF16 or FP32.
// True when the product ran through cuBLASLt or cuBLAS; false when cuBLAS could not start (VRAM
// headroom exhausted at first use), leaving the caller the SIMT tile path.
bool bf16_cublas_gemm(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    if (bf16_lt::try_projection(x.data, weight.qdata, out.data, x.ne[1], weight.n,
                                    weight.k, weight.n,
                                    out.dtype == DType::FP32 ? CUDA_R_32F : CUDA_R_16BF,
                                    stream)) {
        return true;
    }
    // A split-K reduction rounded to BF16 before the last sum can violate the FP32
    // accumulator contract even for a BF16 result. Lt above excludes split-K entirely.
    CublasModes modes;
    if (out.dtype == DType::BF16) { modes.math = CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION; }
    const CublasCall blas(stream, std::nothrow, modes);
    if (!blas) { return false; }
    const float alpha = 1.0f, beta = 0.0f;
    const cublasStatus_t status = cublasGemmEx(
        blas.handle(), CUBLAS_OP_T, CUBLAS_OP_N, weight.n, x.ne[1], weight.k, &alpha, weight.qdata,
        CUDA_R_16BF, weight.k, x.data, CUDA_R_16BF, weight.k, &beta, out.data,
        out.dtype == DType::FP32 ? CUDA_R_32F : CUDA_R_16BF, weight.n, CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT);
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("bf16 linear: cublasGemmEx failed");
    }
    return true;
}

template <int T, class Out>
void launch_gemv(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    const std::int32_t N = weight.n;
    int warps = kGemvWarps;
    if constexpr (T <= 8) {
        if (WorkObserver::current && WorkObserver::choose(
                {WorkShape::bf16, N, weight.k, T, false, out.dtype == DType::FP32, N}) == 1) {
            warps /= 2;
        }
    }
    bf16_general_gemv_kernel<T, Out>
        <<<static_cast<unsigned>((N + warps - 1) / warps), warps * 32, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const __nv_bfloat16*>(weight.qdata), static_cast<Out*>(out.data), N,
            weight.k);
    CUDA_CHECK(cudaGetLastError());
}

template <int T>
void launch_gemv_together(const Tensor& x, const GemvProducts& products,
                          std::int32_t blocks, cudaStream_t stream) {
    bf16_general_gemv_together_kernel<T>
        <<<static_cast<unsigned>(blocks), kGemvWarps * 32, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data), products, x.ne[0]);
    CUDA_CHECK(cudaGetLastError());
}

// The GEMV form at a runtime width 1..kGemvMaxTokens, each width its own instantiation.
template <class Out, int T = 1>
void launch_gemv_width(std::int32_t tokens, const Tensor& x, const Weight& weight, Tensor& out,
                       cudaStream_t stream) {
    if constexpr (T < kGemvMaxTokens) {
        if (tokens != T) { return launch_gemv_width<Out, T + 1>(tokens, x, weight, out, stream); }
    }
    launch_gemv<T, Out>(x, weight, out, stream);
}

template <int T = 1>
void launch_gemv_together_width(std::int32_t tokens, const Tensor& x,
                                const GemvProducts& products, std::int32_t blocks,
                                cudaStream_t stream) {
    if constexpr (T < kGemvMaxTokens) {
        if (tokens != T) {
            return launch_gemv_together_width<T + 1>(tokens, x, products, blocks, stream);
        }
    }
    launch_gemv_together<T>(x, products, blocks, stream);
}

bool aligned16(const void* pointer) { return reinterpret_cast<std::uintptr_t>(pointer) % 16 == 0; }

// Runtime-shape bf16 GEMM used for every linear projection the specialised bf16 kernels do not
// tile and every FP32 result. x is [tokens, k], weight is [n, k] row-major, and out is [tokens, n]
// token-major, matching the contiguous layout the specialised kernels produce. The GEMV form takes
// kGemvMaxTokens tokens a launch, more of them where cuBLAS does not run: launches that read the
// weights again still take a fraction of the SIMT tile's time, which stays for rows of other sizes.
template <class Out>
void bf16_general_gemm_as(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    const std::int32_t N = weight.n;
    const std::int32_t K = weight.k;
    const std::int32_t T = x.ne[1];
    // cuBLAS while a handle exists; without one, fall through to the kernels below.
    bool gemm = T >= cublas_min_tokens();
    // Widths through 16 must give every column the bits of a single-token decode.
    if (T > kGemvMaxTokens && T <= 64 && K % 8 == 0 && aligned16(x.data) && aligned16(weight.qdata)) {
        char key[96];
        std::snprintf(key, sizeof(key), "bf16_product/%s/%dx%d",
                      out.dtype == DType::FP32 ? "fp32" : "bf16", N, K);
        const auto choice = device_route_schedule(key, T);
        if (choice == "gemv") { gemm = false; }
        if (choice == "gemm" && !current_device_pre_turing()) { gemm = true; }
    }
    if (gemm && bf16_cublas_gemm(x, weight, out, stream)) { return; }
    if (K % 8 == 0 && aligned16(x.data) && aligned16(weight.qdata)) {
        for (std::int32_t first = 0; first < T; first += kGemvMaxTokens) {
            const std::int32_t tokens = std::min(kGemvMaxTokens, T - first);
            const Tensor inputs(static_cast<__nv_bfloat16*>(x.data) + std::size_t(first) * K,
                                DType::BF16, {K, tokens});
            Tensor outputs(static_cast<Out*>(out.data) + std::size_t(first) * N, out.dtype,
                           {N, tokens});
            launch_gemv_width<Out>(tokens, inputs, weight, outputs, stream);
        }
        return;
    }
    const dim3 grid(static_cast<unsigned>((N + kTileN - 1) / kTileN),
                    static_cast<unsigned>((T + kTileT - 1) / kTileT));
    bf16_general_gemm_kernel<Out><<<grid, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data), static_cast<const __nv_bfloat16*>(weight.qdata),
        static_cast<Out*>(out.data), N, K, T);
    CUDA_CHECK(cudaGetLastError());
}

void bf16_general_gemm(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    if (out.dtype == DType::FP32) { return bf16_general_gemm_as<float>(x, weight, out, stream); }
    bf16_general_gemm_as<__nv_bfloat16>(x, weight, out, stream);
}

} // namespace

bool bf16_general_vector(const Tensor& x, const Weight& weight) {
    const std::int32_t T = x.ne[1];
    return T <= kGemvMaxTokens && weight.k % 8 == 0 && aligned16(x.data) &&
           aligned16(weight.qdata);
}

bool bf16_general_vector_columns(const Weight& weight, std::int32_t columns) {
    return columns <= kGemvMaxTokens && weight.k % 8 == 0 && aligned16(weight.qdata);
}

void bf16_general_vector_together(const Tensor& x, std::span<const Bf16VectorProduct> products,
                                  cudaStream_t stream) {
    if (products.empty()) { return; }
    for (const Bf16VectorProduct& product : products) {
        if ((product.out->dtype != DType::BF16 && product.out->dtype != DType::FP32) ||
            product.row < 0 || product.row > product.out->ne[0] ||
            product.weight->n > product.out->ne[0] - product.row || product.weight->k != x.ne[0] ||
            !bf16_general_vector(x, *product.weight)) {
            throw std::invalid_argument("bf16 vector products: a product outside the GEMV form");
        }
    }
    for (std::size_t first = 0; first < products.size(); first += kGemvTogether) {
        GemvProducts launch{};
        std::int32_t blocks = 0;
        for (std::size_t i = first; i < products.size() && launch.count < kGemvTogether; ++i) {
            const Bf16VectorProduct& product = products[i];
            launch.weight[launch.count] = static_cast<const __nv_bfloat16*>(product.weight->qdata);
            launch.out[launch.count] = static_cast<std::byte*>(product.out->data) +
                                       std::size_t(product.row) * dtype_size(product.out->dtype);
            launch.fp32[launch.count] = product.out->dtype == DType::FP32;
            launch.n[launch.count]      = product.weight->n;
            launch.out_stride[launch.count]  = product.out->ne[0];
            launch.first_block[launch.count] = blocks;
            blocks += (product.weight->n + kGemvWarps - 1) / kGemvWarps;
            ++launch.count;
        }
        launch_gemv_together_width(x.ne[1], x, launch, blocks, stream);
    }
}

[[nodiscard]] Bf16Launch select_bf16_general_launch(std::int32_t tokens) {
    (void)tokens;
    return &bf16_general_gemm;
}

} // namespace ninfer::ops::detail
