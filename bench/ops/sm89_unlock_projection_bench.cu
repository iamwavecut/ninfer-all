// Compare the optional production helper with the existing column-major cuBLAS GEMM.
#include "ops/common/sm89_unlock_lt.h"
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>
#include <stdexcept>
#define CU(x)                                                                                      \
    do {                                                                                           \
        if ((x) != cudaSuccess) throw std::runtime_error(#x);                                      \
    } while (0)
#define BL(x)                                                                                      \
    do {                                                                                           \
        if ((x) != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(#x);                            \
    } while (0)
using ninfer::ops::detail::sm89_unlock::try_projection;

__global__ void fill(__nv_bfloat16* dst, size_t count, unsigned seed) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        unsigned v = unsigned(i) ^ seed;
        v ^= v >> 16;
        v *= 0x7feb352dU;
        v ^= v >> 15;
        v *= 0x846ca68bU;
        v ^= v >> 16;
        dst[i] = __float2bfloat16((int(v % 2047) - 1023) / 1024.f);
    }
}

template <class T>
float to_float(T v) {
    return float(v);
}

template <>
float to_float(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

template <class F>
double time(F f) {
    cudaEvent_t a, b;
    CU(cudaEventCreate(&a));
    CU(cudaEventCreate(&b));
    for (int i = 0; i < 5; i++) f();
    CU(cudaDeviceSynchronize());
    std::vector<float> ms;
    for (int r = 0; r < 5; r++) {
        CU(cudaEventRecord(a));
        for (int i = 0; i < 16; i++) f();
        CU(cudaEventRecord(b));
        CU(cudaEventSynchronize(b));
        float elapsed;
        CU(cudaEventElapsedTime(&elapsed, a, b));
        ms.push_back(elapsed / 16);
    }
    std::sort(ms.begin(), ms.end());
    CU(cudaEventDestroy(a));
    CU(cudaEventDestroy(b));
    return ms[2];
}

template <class T>
void run(cublasHandle_t h, int m, int n, int k, int ld, cudaDataType_t dtype) {
    size_t ac = size_t(m) * k, wc = size_t(n) * k, yc = size_t(m) * ld;
    __nv_bfloat16 *x, *w;
    T *base, *test;
    CU(cudaMalloc(&x, ac * sizeof(*x)));
    CU(cudaMalloc(&w, wc * sizeof(*w)));
    CU(cudaMalloc(&base, yc * sizeof(T)));
    CU(cudaMalloc(&test, yc * sizeof(T)));
    fill<<<(ac + 255) / 256, 256>>>(x, ac, 219);
    fill<<<(wc + 255) / 256, 256>>>(w, wc, 220);
    CU(cudaMemset(base, 0, yc * sizeof(T)));
    CU(cudaMemset(test, 0, yc * sizeof(T)));
    CU(cudaDeviceSynchronize());
    float one = 1, zero = 0;
    auto reference = [&] {
        BL(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k, &one, w, CUDA_R_16BF, k, x,
                        CUDA_R_16BF, k, &zero, base, dtype, ld, CUBLAS_COMPUTE_32F,
                        CUBLAS_GEMM_DEFAULT));
    };
    auto candidate = [&] { return try_projection(x, w, test, m, n, k, ld, dtype, 0); };
    if (!candidate()) {
        printf("SKIP M=%d N=%d K=%d ld=%d out=%s unsupported or disabled\n", m, n, k, ld,
               dtype == CUDA_R_32F ? "FP32" : "BF16");
    } else {
        reference();
        CU(cudaDeviceSynchronize());
        std::vector<T> a(yc), b(yc);
        CU(cudaMemcpy(a.data(), base, yc * sizeof(T), cudaMemcpyDeviceToHost));
        CU(cudaMemcpy(b.data(), test, yc * sizeof(T), cudaMemcpyDeviceToHost));
        double e = 0, norm = 0;
        size_t changed = 0;
        for (int i = 0; i < m; i++)
            for (int j = 0; j < ld; j++) {
                size_t z  = size_t(i) * ld + j;
                double av = to_float(a[z]), bv = to_float(b[z]);
                if (!std::isfinite(av) || !std::isfinite(bv) || (j >= n && bv != 0))
                    throw std::runtime_error("invalid output/padding");
                if (j < n) {
                    e += (av - bv) * (av - bv);
                    norm += av * av;
                    changed += av != bv;
                }
            }
        double rel = std::sqrt(e / std::max(norm, 1e-30));
        if (rel > (dtype == CUDA_R_32F ? 1e-5 : 0.004))
            throw std::runtime_error("relative error exceeds bound");
        double ref_ms = time(reference),
               lt_ms  = time([&] {
                   if (!candidate()) throw std::runtime_error("candidate unexpectedly rejected");
               });
        printf("PASS M=%d N=%d K=%d ld=%d out=%s base=%.3fms lt=%.3fms speedup=%.3fx relL2=%.8g "
               "changed=%zu\n",
               m, n, k, ld, dtype == CUDA_R_32F ? "FP32" : "BF16", ref_ms, lt_ms, ref_ms / lt_ms,
               rel, changed);
    }
    CU(cudaFree(x));
    CU(cudaFree(w));
    CU(cudaFree(base));
    CU(cudaFree(test));
}

int main(int argc, char** argv) {
    try {
        int n = argc > 1 ? std::atoi(argv[1]) : 4096, k = argc > 2 ? std::atoi(argv[2]) : 4096;
        cublasHandle_t h;
        BL(cublasCreate(&h));
        for (int m : {512, 1024, 2048, 4096}) {
            run<__nv_bfloat16>(h, m, n, k, n, CUDA_R_16BF);
            run<float>(h, m, n, k, n, CUDA_R_32F);
            run<float>(h, m, n, k, n + 128, CUDA_R_32F);
        }
        BL(cublasDestroy(h));
    } catch (const std::exception& e) {
        fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    return 0;
}
