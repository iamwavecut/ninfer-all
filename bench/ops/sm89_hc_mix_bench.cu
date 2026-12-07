// Direct comparison of the exact production scalar and vectorized HC mix kernels.
#include "ops/hyper_connection/hyper_connection.cu"
#include "core/device_buffer.h"
#include <algorithm>
#include <cstdio>
#include <random>
#include <cstring>
#include <vector>
using namespace ninfer;
using namespace ninfer::ops;

namespace hc_bench {
// Four virtual groups of 128 threads preserve all 16 original warp reductions
// and their final addition order while reducing the CTA's resident threads.
template <bool Write, typename Output>
__global__ void __launch_bounds__(128)
    hc_norm_compact_kernel(float* __restrict__ stack, const Output* __restrict__ y,
                           const float* __restrict__ previous_inject, DirectWeight norm, float eps,
                           bool unit_offset, float* __restrict__ normalized,
                           __nv_bfloat16* __restrict__ normalized_bf16) {
    constexpr int hidden = 2048;
    const int c = blockIdx.x, t = blockIdx.y;
    const std::int64_t base = (std::int64_t(t) * kStreams + c) * hidden;
    __shared__ float partial[16];
    float4 x[4];
    const float weight = Write ? previous_inject[t * kStreams + c] : 0.f;
#pragma unroll
    for (int v = 0; v < 4; ++v) {
        const int at = threadIdx.x + 128 * v;
        x[v]         = reinterpret_cast<const float4*>(stack + base)[at];
        if constexpr (Write) {
            const auto y_base = std::int64_t(t) * hidden + 4 * at;
            x[v].x            = fmaf(to_float(y[y_base]), weight, x[v].x);
            x[v].y            = fmaf(to_float(y[y_base + 1]), weight, x[v].y);
            x[v].z            = fmaf(to_float(y[y_base + 2]), weight, x[v].z);
            x[v].w            = fmaf(to_float(y[y_base + 3]), weight, x[v].w);
            reinterpret_cast<float4*>(stack + base)[at] = x[v];
        }
        float local = x[v].x * x[v].x + x[v].y * x[v].y + x[v].z * x[v].z + x[v].w * x[v].w;
        float sum   = warp_sum(local);
        if ((threadIdx.x & 31) == 0) partial[(threadIdx.x >> 5) + 4 * v] = sum;
    }
    __syncthreads();
    float sum = 0.f;
#pragma unroll
    for (int w = 0; w < 16; ++w) sum += partial[w];
    const float scale = rsqrtf(sum / hidden + eps), offset = unit_offset ? 1.f : 0.f;
#pragma unroll
    for (int v = 0; v < 4; ++v) {
        const int at = threadIdx.x + 128 * v;
        float2 g0, g1;
        if (norm.fp32) {
            const auto g = reinterpret_cast<const float4*>(static_cast<const float*>(norm.data) +
                                                           c * hidden)[at];
            g0           = make_float2(g.x, g.y);
            g1           = make_float2(g.z, g.w);
        } else {
            const auto* g = reinterpret_cast<const __nv_bfloat162*>(
                                static_cast<const __nv_bfloat16*>(norm.data) + c * hidden) +
                            2 * at;
            g0            = __bfloat1622float2(g[0]);
            g1            = __bfloat1622float2(g[1]);
        }
        const float4 xn =
            make_float4(x[v].x * scale * (offset + g0.x), x[v].y * scale * (offset + g0.y),
                        x[v].z * scale * (offset + g1.x), x[v].w * scale * (offset + g1.y));
        reinterpret_cast<float4*>(normalized + base)[at] = xn;
        if (normalized_bf16) {
            auto* out = reinterpret_cast<__nv_bfloat162*>(normalized_bf16 + base) + 2 * at;
            out[0]    = __floats2bfloat162_rn(xn.x, xn.y);
            out[1]    = __floats2bfloat162_rn(xn.z, xn.w);
        }
    }
}

// Four adjacent output dimensions per thread, preserving the original
// FP32 accumulation order across streams and the BF16 output boundary.
template <class G>
__global__ void __launch_bounds__(128)
    hc_mix_vec4_kernel(const float* __restrict__ normalized, const float* __restrict__ gates,
                       __nv_bfloat16* __restrict__ mixed, std::int64_t count) {
    const std::int64_t i = 4 * (std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x);
    if (i >= count) return;
    const std::int64_t t = i / G::kHidden, d = i % G::kHidden;
    float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int c = 0; c < kStreams; ++c) {
        const std::int64_t at = t * G::kWidth + c * G::kHidden + d;
        const float4 x        = *reinterpret_cast<const float4*>(normalized + at);
        const float4 g        = *reinterpret_cast<const float4*>(gates + at);
        sum.x += sigmoid_f(g.x) * x.x;
        sum.y += sigmoid_f(g.y) * x.y;
        sum.z += sigmoid_f(g.z) * x.z;
        sum.w += sigmoid_f(g.w) * x.w;
    }
    auto* out = reinterpret_cast<__nv_bfloat162*>(mixed + i);
    out[0]    = __floats2bfloat162_rn(sum.x / kStreams, sum.y / kStreams);
    out[1]    = __floats2bfloat162_rn(sum.z / kStreams, sum.w / kStreams);
}

template <class F>
double measure(F&& f) {
    cudaEvent_t a, b;
    CUDA_CHECK(cudaEventCreate(&a));
    CUDA_CHECK(cudaEventCreate(&b));
    std::vector<float> times;
    for (int r = 0; r < 7; r++) {
        CUDA_CHECK(cudaEventRecord(a));
        for (int j = 0; j < 12; j++) f();
        CUDA_CHECK(cudaEventRecord(b));
        CUDA_CHECK(cudaEventSynchronize(b));
        float ms;
        CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
        times.push_back(ms / 12);
    }
    std::sort(times.begin(), times.end());
    CUDA_CHECK(cudaEventDestroy(a));
    CUDA_CHECK(cudaEventDestroy(b));
    return times[3];
}

void run(int tokens, bool profile) {
    size_t n = size_t(tokens) * 2048, w = n * 4;
    std::vector<float> x(w), g(w);
    std::mt19937 rng(1701);
    for (auto& z : x) z = float(int(rng() % 2047) - 1023) / 256.f;
    for (auto& z : g) z = float(int(rng() % 2047) - 1023) / 128.f;
    DeviceBuffer dx(w * 4), dg(w * 4), a(n * 2), b(n * 2);
    dx.copy_from_host(x.data(), dx.bytes);
    dg.copy_from_host(g.data(), dg.bytes);
    auto base = [&] {
        hc_mix_kernel<MoeA3B><<<(n + 255) / 256, 256>>>(static_cast<const float*>(dx.p),
                                                        static_cast<const float*>(dg.p),
                                                        static_cast<__nv_bfloat16*>(a.p), n);
        CUDA_CHECK(cudaGetLastError());
    };
    auto cand = [&] {
        hc_mix_vec4_kernel<MoeA3B><<<(n + 511) / 512, 128>>>(static_cast<const float*>(dx.p),
                                                             static_cast<const float*>(dg.p),
                                                             static_cast<__nv_bfloat16*>(b.p), n);
        CUDA_CHECK(cudaGetLastError());
    };
    base();
    cand();
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<uint16_t> aa(n), bb(n);
    a.copy_to_host(aa.data(), a.bytes);
    b.copy_to_host(bb.data(), b.bytes);
    if (aa != bb) throw std::runtime_error("HC mixed output mismatch");
    for (auto v : aa)
        if ((v & 0x7f80) == 0x7f80) throw std::runtime_error("nonfinite");
    if (profile) {
        base();
        cand();
        CUDA_CHECK(cudaDeviceSynchronize());
        return;
    }
    double u = measure(base), v = measure(cand), vv = measure(cand), uu = measure(base);
    printf("HC MIX T=%d base=%.4fms vec4=%.4fms speedup=%.3fx repeat=%.3fx identical=%zu\n", tokens,
           (u + uu) / 2, (v + vv) / 2, u / v, uu / vv, n);
}
} // namespace

namespace hc_bench {
template <bool Write, class Y>
void norm_test(int t, bool normfp32, bool profile = false) {
    size_t n = size_t(t) * 2048, w = 4 * n;
    std::mt19937 rng(456);
    std::vector<float> x(w), nf(8192), previous(size_t(t) * 4);
    std::vector<__nv_bfloat16> nb(8192);
    std::vector<Y> y(n);
    for (auto& z : x) z = float(int(rng() % 2047) - 1023) / 1024.f;
    for (size_t i = 0; i < nf.size(); i++) {
        nf[i] = float(int(rng() % 511) - 255) / 256.f;
        nb[i] = __float2bfloat16(nf[i]);
    }
    for (auto& z : previous) z = float(rng() % 1000) / 1000.f;
    for (auto& z : y) z = Y(float(int(rng() % 1023) - 511) / 1024.f);
    DeviceBuffer a(w * 4), b(w * 4), dy(n * sizeof(Y)),
        dn(normfp32 ? nf.size() * 4 : nb.size() * 2), di(previous.size() * 4), oa(w * 4), ob(w * 4),
        ba(w * 2), bb(w * 2);
    a.copy_from_host(x.data(), a.bytes);
    b.copy_from_host(x.data(), b.bytes);
    dy.copy_from_host(y.data(), dy.bytes);
    dn.copy_from_host(normfp32 ? static_cast<void*>(nf.data()) : static_cast<void*>(nb.data()),
                      dn.bytes);
    di.copy_from_host(previous.data(), di.bytes);
    DirectWeight norm{dn.p, normfp32};
    auto base = [&] {
        hc_norm_kernel<MoeA3B, Write, Y><<<dim3(4, t), 512>>>(
            static_cast<float*>(a.p), static_cast<const Y*>(dy.p), static_cast<const float*>(di.p),
            norm, 1e-6f, true, static_cast<float*>(oa.p), static_cast<__nv_bfloat16*>(ba.p));
        CUDA_CHECK(cudaGetLastError());
    };
    auto cand = [&] {
        hc_norm_compact_kernel<Write, Y><<<dim3(4, t), 128>>>(
            static_cast<float*>(b.p), static_cast<const Y*>(dy.p), static_cast<const float*>(di.p),
            norm, 1e-6f, true, static_cast<float*>(ob.p), static_cast<__nv_bfloat16*>(bb.p));
        CUDA_CHECK(cudaGetLastError());
    };
    base();
    cand();
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<uint32_t> x1(w), x2(w);
    std::vector<uint16_t> z1(w), z2(w);
    a.copy_to_host(x1.data(), a.bytes);
    b.copy_to_host(x2.data(), b.bytes);
    if (x1 != x2) throw std::runtime_error("norm stack mismatch");
    oa.copy_to_host(x1.data(), oa.bytes);
    ob.copy_to_host(x2.data(), ob.bytes);
    if (x1 != x2) throw std::runtime_error("FP32 norm mismatch");
    ba.copy_to_host(z1.data(), ba.bytes);
    bb.copy_to_host(z2.data(), bb.bytes);
    if (z1 != z2) throw std::runtime_error("BF16 norm mismatch");
    CUDA_CHECK(cudaMemset(dy.p, 0, dy.bytes));
    if (profile) {
        base();
        cand();
        CUDA_CHECK(cudaDeviceSynchronize());
        return;
    }
    double u = measure(base), v = measure(cand), vv = measure(cand), uu = measure(base);
    printf("HC NORM T=%d write=%d Y=%s norm=%s base=%.4fms compact=%.4fms ratio=%.3fx repeat=%.3fx "
           "identical=%zu\n",
           t, int(Write), sizeof(Y) == 2 ? "bf16" : "fp32", normfp32 ? "fp32" : "bf16",
           (u + uu) / 2, (v + vv) / 2, u / v, uu / vv, w);
}

void inject_test(int t, bool profile = false) {
    size_t w = size_t(t) * 8192, rb = 8192 / 32 * 34;
    std::mt19937 rng(557);
    std::vector<float> x(w);
    std::vector<uint8_t> codes(4 * rb);
    for (auto& z : x) z = float(int(rng() % 2047) - 1023) / 1024.f;
    for (size_t i = 0; i < codes.size(); i += 34) {
        auto scale = __float2half_rn(float(1 + rng() % 127) / 8192.f);
        std::memcpy(codes.data() + i, &scale, 2);
        for (int j = 0; j < 32; j++) codes[i + 2 + j] = uint8_t(int(rng() % 255) - 127);
    }
    DeviceBuffer dx(w * 4), dw(codes.size()), a(size_t(t) * 16), b(a.bytes), c(a.bytes);
    dx.copy_from_host(x.data(), dx.bytes);
    dw.copy_from_host(codes.data(), dw.bytes);
    auto base = [&] {
        hc_inject_q8_kernel<MoeA3B><<<dim3(4, (t + 7) / 8), 256>>>(
            static_cast<const float*>(dx.p), static_cast<const uint8_t*>(dw.p), t,
            static_cast<float*>(a.p));
        CUDA_CHECK(cudaGetLastError());
    };
    auto two = [&] {
        hc_inject_grouped_q8_kernel<MoeA3B, 2><<<dim3(2, (t + 7) / 8), 256>>>(
            static_cast<const float*>(dx.p), static_cast<const uint8_t*>(dw.p), t,
            static_cast<float*>(b.p));
        CUDA_CHECK(cudaGetLastError());
    };
    auto four = [&] {
        hc_inject_grouped_q8_kernel<MoeA3B, 4><<<dim3(1, (t + 7) / 8), 256>>>(
            static_cast<const float*>(dx.p), static_cast<const uint8_t*>(dw.p), t,
            static_cast<float*>(c.p));
        CUDA_CHECK(cudaGetLastError());
    };
    base();
    two();
    four();
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<uint32_t> aa(size_t(t) * 4), bb(aa.size()), cc(aa.size());
    a.copy_to_host(aa.data(), a.bytes);
    b.copy_to_host(bb.data(), b.bytes);
    c.copy_to_host(cc.data(), c.bytes);
    if (aa != bb || aa != cc) throw std::runtime_error("inject output mismatch");
    if (profile) {
        base();
        two();
        four();
        CUDA_CHECK(cudaDeviceSynchronize());
        return;
    }
    double u = measure(base), v = measure(two), z = measure(four), zz = measure(four),
           vv = measure(two), uu = measure(base);
    printf("HC INJECT T=%d base=%.4fms two=%.4fms four=%.4fms twoRatio=%.3fx fourRatio=%.3fx "
           "identical=%zu\n",
           t, (u + uu) / 2, (v + vv) / 2, (z + zz) / 2, (u + uu) / (v + vv), (u + uu) / (z + zz),
           aa.size());
}
} // namespace hc_bench

int main(int argc, char** argv) {
    try {
        if (argc > 1) {
            std::string mode = argv[1];
            if (mode == "norm")
                hc_bench::norm_test<true, __nv_bfloat16>(2048, false, true);
            else if (mode == "inject")
                hc_bench::inject_test(2048, true);
            else
                hc_bench::run(2048, true);
            return 0;
        }
        for (int t : {128, 512, 1024, 2048, 4096}) {
            hc_bench::run(t, false);
            hc_bench::norm_test<false, float>(t, false);
            hc_bench::norm_test<true, __nv_bfloat16>(t, false);
            hc_bench::norm_test<true, float>(t, true);
            hc_bench::inject_test(t);
        }
    } catch (const std::exception& e) {
        fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    return 0;
}