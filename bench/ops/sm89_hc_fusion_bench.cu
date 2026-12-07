// Bit-exact HC normalization + partial Q8 injection prototype.
#include "ops/hyper_connection/hyper_connection.cu"
#include "core/device_buffer.h"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace ninfer;
using namespace ninfer::ops;

namespace fusion_bench {
template <bool Write, class Y>
void run(int tokens, bool normfp32) {
    size_t n = size_t(tokens) * 2048, w = n * 4;
    std::mt19937 rng(1735 + tokens);
    std::vector<float> x(w), nf(8192), previous(tokens * 4);
    std::vector<__nv_bfloat16> nb(8192);
    std::vector<Y> y(n);
    std::vector<uint8_t> codes(4 * 8192 / 32 * 34);
    for (auto& z : x) z = float(int(rng() % 2047) - 1023) / 1024.f;
    for (size_t i = 0; i < nf.size(); i++) {
        nf[i] = float(int(rng() % 511) - 255) / 256.f;
        nb[i] = __float2bfloat16(nf[i]);
    }
    for (auto& z : previous) z = float(rng() % 1000) / 1000.f;
    for (auto& z : y) z = Y(float(int(rng() % 1023) - 511) / 1024.f);
    for (size_t i = 0; i < codes.size(); i += 34) {
        auto scale = __float2half_rn(float(1 + rng() % 127) / 8192.f);
        memcpy(codes.data() + i, &scale, 2);
        for (int j = 0; j < 32; j++) codes[i + 2 + j] = uint8_t(int(rng() % 255) - 127);
    }
    DeviceBuffer a(w * 4), b(w * 4), dy(n * sizeof(Y)),
        dn(normfp32 ? nf.size() * 4 : nb.size() * 2), di(previous.size() * 4), oa(w * 4), ob(w * 4),
        ba(w * 2), bb(w * 2), dw(codes.size()), ia(tokens * 16), ib(tokens * 16),
        part(tokens * 4 * 8 * 4);
    a.copy_from_host(x.data(), a.bytes);
    b.copy_from_host(x.data(), b.bytes);
    dy.copy_from_host(y.data(), dy.bytes);
    dn.copy_from_host(normfp32 ? static_cast<void*>(nf.data()) : static_cast<void*>(nb.data()),
                      dn.bytes);
    di.copy_from_host(previous.data(), di.bytes);
    dw.copy_from_host(codes.data(), dw.bytes);
    DirectWeight norm{dn.p, normfp32};
    auto base = [&] {
        hc_norm_kernel<MoeA3B, Write, Y><<<dim3(4, tokens), 512>>>(
            static_cast<float*>(a.p), static_cast<const Y*>(dy.p), static_cast<const float*>(di.p),
            norm, 1e-6f, true, static_cast<float*>(oa.p), static_cast<__nv_bfloat16*>(ba.p));
        if (tokens == 4096)
            hc_inject_q8_kernel<MoeA3B><<<dim3(4, (tokens + 7) / 8), 256>>>(
                static_cast<const float*>(oa.p), static_cast<const uint8_t*>(dw.p), tokens,
                static_cast<float*>(ia.p));
        else
            hc_inject_grouped_q8_kernel<MoeA3B, 4><<<dim3(1, (tokens + 7) / 8), 256>>>(
                static_cast<const float*>(oa.p), static_cast<const uint8_t*>(dw.p), tokens,
                static_cast<float*>(ia.p));
        CUDA_CHECK(cudaGetLastError());
    };
    auto cand = [&] {
        hc_fused_norm_inject_kernel<Write, Y><<<dim3(4, tokens), 512>>>(
            static_cast<float*>(b.p), static_cast<const Y*>(dy.p), static_cast<const float*>(di.p),
            norm, 1e-6f, true, static_cast<float*>(ob.p), static_cast<__nv_bfloat16*>(bb.p),
            static_cast<const uint8_t*>(dw.p), static_cast<float*>(part.p));
        hc_finish_inject_kernel<<<(tokens * 4 + 255) / 256, 256>>>(
            static_cast<const float*>(part.p), static_cast<float*>(ib.p), tokens);
        CUDA_CHECK(cudaGetLastError());
    };
    base();
    cand();
    CUDA_CHECK(cudaDeviceSynchronize());
    auto eq = [&](DeviceBuffer& u, DeviceBuffer& v) {
        std::vector<uint8_t> h(u.bytes), j(v.bytes);
        u.copy_to_host(h.data(), u.bytes);
        v.copy_to_host(j.data(), v.bytes);
        return h == j;
    };
    if (!eq(a, b) || !eq(oa, ob) || !eq(ba, bb) || !eq(ia, ib))
        throw std::runtime_error("fusion mismatch");
    CUDA_CHECK(cudaMemset(dy.p, 0, dy.bytes));
    cudaEvent_t e1, e2;
    CUDA_CHECK(cudaEventCreate(&e1));
    CUDA_CHECK(cudaEventCreate(&e2));
    std::vector<float> times[2];
    for (int r = 0; r < 9; r++)
        for (int j = 0; j < 2; j++) {
            int arm = (r + j) % 2;
            CUDA_CHECK(cudaEventRecord(e1));
            for (int z = 0; z < 8; z++) {
                if (arm)
                    cand();
                else
                    base();
            }
            CUDA_CHECK(cudaEventRecord(e2));
            CUDA_CHECK(cudaEventSynchronize(e2));
            float ms;
            CUDA_CHECK(cudaEventElapsedTime(&ms, e1, e2));
            times[arm].push_back(ms / 8);
        }
    CUDA_CHECK(cudaEventDestroy(e1));
    CUDA_CHECK(cudaEventDestroy(e2));
    for (auto& t : times) std::sort(t.begin(), t.end());
    printf("FUSION T=%d write=%d Y=%s norm=%s base=%.4fms fused=%.4fms ratio=%.3fx exact=%zu\n",
           tokens, int(Write), sizeof(Y) == 2 ? "bf16" : "fp32", normfp32 ? "fp32" : "bf16",
           times[0][4], times[1][4], times[0][4] / times[1][4], w);
}
} // namespace fusion_bench

int main() {
    try {
        for (int t : {512, 1024, 2048, 4096}) {
            fusion_bench::run<false, float>(t, false);
            fusion_bench::run<true, __nv_bfloat16>(t, false);
            fusion_bench::run<true, float>(t, true);
            fusion_bench::run<true, float>(t, false);
        }
    } catch (const std::exception& e) {
        fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    return 0;
}
