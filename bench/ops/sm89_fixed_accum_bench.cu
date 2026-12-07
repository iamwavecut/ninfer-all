// Compare the actual fixed-point accumulator with shape-specialized vector loads.
#include "ops/moe_experts/moe_experts_gguf.cu"
#include "core/device_buffer.h"
#include <cstdio>
#include <random>
#include <vector>
#include <array>
using namespace ninfer;
using namespace ninfer::ops;

namespace fixed_bench {
template <int Top, bool Scaled>
void run(int tokens, bool masked, bool profile) {
    constexpr int rows = 2048;
    const size_t n = size_t(tokens) * rows, pairs = size_t(tokens) * Top;
    std::mt19937 rng(1735 + tokens + Top);
    std::vector<float> d(n * Top), w(pairs), sc(256 * 3);
    std::vector<int> ids(pairs);
    std::vector<unsigned long long> initial(n);
    for (auto& x : d) x = float(int(rng() % 65535) - 32767) / 2048.f;
    for (size_t p = 0; p < pairs; p++) {
        w[p]   = float(1 + rng() % 1000) / 8000.f;
        ids[p] = masked && p % 5 == 0 ? -1 : int(rng() % 256);
    }
    for (auto& x : sc) x = float(1 + rng() % 1000) / 1000.f;
    for (auto& x : initial)
        x = static_cast<unsigned long long>(static_cast<long long>(int(rng() % 65535) - 32767));
    DeviceBuffer dd(d.size() * 4), dw(w.size() * 4), di(ids.size() * 4), ds(sc.size() * 4),
        out(n * 8), seed(n * 8);
    dd.copy_from_host(d.data(), dd.bytes);
    dw.copy_from_host(w.data(), dw.bytes);
    di.copy_from_host(ids.data(), di.bytes);
    ds.copy_from_host(sc.data(), ds.bytes);
    seed.copy_from_host(initial.data(), seed.bytes);
    const auto* a = static_cast<const float*>(dd.p);
    const auto* b = static_cast<const float*>(dw.p);
    const auto* c = static_cast<const int*>(di.p);
    const auto* s = Scaled ? static_cast<const float*>(ds.p) : nullptr;
    auto* f       = static_cast<unsigned long long*>(out.p);
    auto reset    = [&] {
        CUDA_CHECK(cudaMemcpyAsync(f, seed.p, seed.bytes, cudaMemcpyDeviceToDevice));
    };
    auto launch = [&](int arm) {
        if (arm == 0)
            accumulate_fixed_kernel<<<(n + 255) / 256, 256>>>(a, b, c, Top, rows, n, f, s);
        if (arm == 1)
            accumulate_fixed_vec_kernel<Top, 1, Scaled><<<(n + 255) / 256, 256>>>(a, b, c, n, f, s);
        if (arm == 2)
            accumulate_fixed_vec_kernel<Top, 2, Scaled><<<(n + 511) / 512, 256>>>(a, b, c, n, f, s);
        if (arm == 3)
            accumulate_fixed_vec_kernel<Top, 4, Scaled><<<(n + 511) / 512, 128>>>(a, b, c, n, f, s);
        if (arm == 4)
            accumulate_fixed_vec_kernel<Top, 4, Scaled>
                <<<(n + 1023) / 1024, 256>>>(a, b, c, n, f, s);
        CUDA_CHECK(cudaGetLastError());
    };
    std::vector<unsigned long long> ref(n), actual(n);
    for (int arm = 0; arm < 5; arm++) {
        reset();
        launch(arm);
        CUDA_CHECK(cudaDeviceSynchronize());
        out.copy_to_host(actual.data(), out.bytes);
        if (!arm)
            ref = actual;
        else if (ref != actual)
            throw std::runtime_error("fixed sum mismatch");
    }
    if (profile) {
        for (int arm = 0; arm < 5; arm++) {
            reset();
            launch(arm);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        return;
    }
    cudaEvent_t aev, bev;
    CUDA_CHECK(cudaEventCreate(&aev));
    CUDA_CHECK(cudaEventCreate(&bev));
    std::array<std::vector<float>, 5> times;
    for (int r = 0; r < 9; r++)
        for (int j = 0; j < 5; j++) {
            const int arm = (r + j) % 5;
            reset();
            CUDA_CHECK(cudaEventRecord(aev));
            for (int z = 0; z < 8; z++) launch(arm);
            CUDA_CHECK(cudaEventRecord(bev));
            CUDA_CHECK(cudaEventSynchronize(bev));
            float ms;
            CUDA_CHECK(cudaEventElapsedTime(&ms, aev, bev));
            times[arm].push_back(ms / 8);
        }
    CUDA_CHECK(cudaEventDestroy(aev));
    CUDA_CHECK(cudaEventDestroy(bev));
    float m[5];
    for (int i = 0; i < 5; i++) {
        std::sort(times[i].begin(), times[i].end());
        m[i] = times[i][4];
    }
    printf("FIXED T=%d top=%d scaled=%d masked=%d base=%.4fms scalar=%.3fx vec2=%.3fx "
           "vec4_128=%.3fx vec4_256=%.3fx identical=%zu\n",
           tokens, Top, int(Scaled), int(masked), m[0], m[0] / m[1], m[0] / m[2], m[0] / m[3],
           m[0] / m[4], n);
}
} // namespace fixed_bench

int main(int argc, char** argv) {
    try {
        if (argc > 1) {
            fixed_bench::run<8, false>(2048, false, true);
            return 0;
        }
        for (int t : {128, 512, 1024, 2048, 4096}) {
            fixed_bench::run<8, false>(t, false, false);
            fixed_bench::run<8, true>(t, true, false);
            fixed_bench::run<1, false>(t, false, false);
        }
    } catch (const std::exception& e) {
        fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    return 0;
}
