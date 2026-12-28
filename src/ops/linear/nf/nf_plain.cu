// ninfer::ops - the plain-basis kernels of NF*_FP16 rows (contract in ops/linear/nf/nf_plain.h).
#include "ops/linear/nf/nf_plain.h"

#include "core/device_launch.h"
#include "core/pdl_arch.cuh"
#include "ops/linear/nf/nf_decode.cuh"

#include <cuda_fp16.h>

#include <algorithm>
#include <type_traits>

namespace ninfer::ops::detail {
namespace {

constexpr int kThreads = 256;

// The order nf_rows reads its inputs in (ops::hadamard_mix_rows): of every 256 values, those of
// 4 (8 c + q) .. + 3, c and q < 8, lie at 4 (8 q + c).
__global__ void __launch_bounds__(kThreads)
    nf_lane_order_kernel(const __nv_bfloat16* __restrict__ x, int k, float* __restrict__ out) {
    ninfer::pdl::arch_enter();
    const std::int64_t row = std::int64_t(blockIdx.x) * k;
    const int thread = int(threadIdx.x), four = thread / 4;
    const int to = 4 * (8 * (four % 8) + four / 8) + thread % 4;
    for (int i = 0; i < k; i += kThreads) {
        out[row + i + to] = __bfloat162float(x[row + i + thread]);
    }
}

// Block: one row; eight codes a thread at a time, B bytes.
template <int B>
__global__ void __launch_bounds__(kThreads)
    nf_plain_kernel(NfMatrix m, __nv_bfloat16* __restrict__ out) {
    ninfer::pdl::arch_enter();
    constexpr int kGroup   = B == 5 ? 64 : 128;
    const std::int64_t row = blockIdx.x;
    const auto* codes      = static_cast<const std::uint8_t*>(m.codes) + row * (m.k * B / 8);
    const auto* scales     = static_cast<const __half*>(m.scales) + row * (m.k / kGroup);
    __nv_bfloat16* to      = out + row * m.k;
    for (int i = threadIdx.x; i < m.k / 8; i += kThreads) {
        std::uint64_t word = 0;
#pragma unroll
        for (int b = 0; b < B; ++b) { word |= std::uint64_t(codes[i * B + b]) << (8 * b); }
        const float by = __half2float(scales[i * 8 / kGroup]);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int code = int(word >> (B * j)) & ((1 << B) - 1);
            to[i * 8 + j]  = __float2bfloat16_rn(nf::centroid<B>(code) * by);
        }
    }
}

__global__ void round_kernel(const float* __restrict__ x, std::int64_t n,
                             __nv_bfloat16* __restrict__ out) {
    ninfer::pdl::arch_enter();
    for (std::int64_t i = std::int64_t(blockIdx.x) * kThreads + threadIdx.x; i < n;
         i += std::int64_t(gridDim.x) * kThreads) {
        out[i] = __float2bfloat16_rn(x[i]);
    }
}

} // namespace

void nf_lane_order(const __nv_bfloat16* x, int k, int columns, float* out, cudaStream_t stream) {
    pdl::launch_arch(columns, kThreads, 0, stream, nf_lane_order_kernel, x, k, out);
    CUDA_CHECK(cudaGetLastError());
}

void nf_write_plain(const NfMatrix& m, __nv_bfloat16* out, cudaStream_t stream) {
    const auto launch = [&](auto bits) {
        pdl::launch_arch(m.rows, kThreads, 0, stream, nf_plain_kernel<decltype(bits)::value>, m,
                         out);
    };
    switch (nf_bits(m.format)) {
    case 3:
        launch(std::integral_constant<int, 3>{});
        break;
    case 4:
        launch(std::integral_constant<int, 4>{});
        break;
    default:
        launch(std::integral_constant<int, 5>{});
        break;
    }
    CUDA_CHECK(cudaGetLastError());
}

void nf_round(const float* x, std::int64_t count, __nv_bfloat16* out, cudaStream_t stream) {
    const auto blocks = unsigned(std::min<std::int64_t>((count + kThreads - 1) / kThreads, 4096));
    pdl::launch_arch(blocks, kThreads, 0, stream, round_kernel, x, count, out);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
