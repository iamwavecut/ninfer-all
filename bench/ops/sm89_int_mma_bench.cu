// Register-resident integer MMA diagnostic, not model or dense GEMM throughput.
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <vector>
#define CU(x)                                                                                      \
    do {                                                                                           \
        auto s = (x);                                                                              \
        if (s != cudaSuccess) throw std::runtime_error(cudaGetErrorString(s));                     \
    } while (0)

template <int bits>
__device__ __forceinline__ void mma(int& c0, int& c1, int& c2, int& c3) {
    constexpr unsigned v = bits == 4 ? 0x11111111u : 0x01010101u;
    if constexpr (bits == 4) {
        asm volatile("mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 {%0,%1,%2,%3}, "
                     "{%4,%4,%4,%4}, {%4,%4}, {%0,%1,%2,%3};"
                     : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
                     : "r"(v));
    } else {
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, "
                     "{%4,%4,%4,%4}, {%4,%4}, {%0,%1,%2,%3};"
                     : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
                     : "r"(v));
    }
}

template <int bits>
__global__ void probe(int* out, int rounds) {
    int acc[8][4] = {};
    for (int i = 0; i < rounds; i++) {
#pragma unroll
        for (int j = 0; j < 8; j++) mma<bits>(acc[j][0], acc[j][1], acc[j][2], acc[j][3]);
    }
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
#pragma unroll
    for (int j = 0; j < 8; j++)
        for (int k = 0; k < 4; k++) out[idx * 32 + j * 4 + k] = acc[j][k];
}

template <int bits>
void run(int sm) {
    constexpr int threads = 128, rounds = 4096, k = bits == 4 ? 64 : 32;
    int blocks   = sm * 4;
    size_t count = size_t(blocks) * threads * 32;
    int* out;
    CU(cudaMalloc(&out, count * sizeof(int)));
    auto launch = [&] {
        probe<bits><<<blocks, threads>>>(out, rounds);
        CU(cudaGetLastError());
    };
    launch();
    CU(cudaDeviceSynchronize());
    std::vector<int> data(count);
    CU(cudaMemcpy(data.data(), out, count * sizeof(int), cudaMemcpyDeviceToHost));
    for (auto x : data)
        if (x != rounds * k) throw std::runtime_error("MMA integer output mismatch");
    cudaEvent_t a, b;
    CU(cudaEventCreate(&a));
    CU(cudaEventCreate(&b));
    std::vector<float> times;
    for (int r = 0; r < 5; r++) {
        CU(cudaEventRecord(a));
        for (int j = 0; j < 4; j++) launch();
        CU(cudaEventRecord(b));
        CU(cudaEventSynchronize(b));
        float ms;
        CU(cudaEventElapsedTime(&ms, a, b));
        times.push_back(ms / 4);
    }
    std::sort(times.begin(), times.end());
    double ops = 2.0 * 16 * 8 * k * rounds * 8 * blocks * (threads / 32);
    printf("INT%d RAW MMA %.2f TOPS, exact outputs=%zu, median=%.3f ms\n", bits,
           ops / (times[2] * 1e9), count, times[2]);
    CU(cudaEventDestroy(a));
    CU(cudaEventDestroy(b));
    CU(cudaFree(out));
}

int main() {
    try {
        cudaDeviceProp p{};
        CU(cudaGetDeviceProperties(&p, 0));
        if (p.major != 8 || p.minor != 9) throw std::runtime_error("SM89 required");
        run<8>(p.multiProcessorCount);
        run<4>(p.multiProcessorCount);
    } catch (const std::exception& e) {
        fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    return 0;
}
