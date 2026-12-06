// SM89 dense format screen: native types only; FP32 is deliberately pedantic.
#include <cublasLt.h>
#include <cuda_runtime.h>
#include <cuda_fp8.h>
#include <cuda_bf16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <type_traits>
#include <vector>
#define CU(x)                                                                                      \
    do {                                                                                           \
        auto s = (x);                                                                              \
        if (s != cudaSuccess) throw std::runtime_error(cudaGetErrorString(s));                     \
    } while (0)
#define LT(x)                                                                                      \
    do {                                                                                           \
        auto s = (x);                                                                              \
        if (s != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(#x);                              \
    } while (0)

unsigned __host__ __device__ hash(unsigned i, unsigned seed) {
    unsigned u = i ^ seed;
    u ^= u >> 16;
    u *= 0x7feb352dU;
    u ^= u >> 15;
    u *= 0x846ca68bU;
    u ^= u >> 16;
    return u;
}

template <class T>
__host__ __device__ T val(size_t i, unsigned seed) {
    unsigned u = hash(unsigned(i), seed);
    if constexpr (std::is_same_v<T, float>)
        return (int(u % 2047) - 1023) / 1024.f;
    else if constexpr (std::is_same_v<T, int8_t>)
        return int(u % 15) - 7;
    else
        return T((int(u % 15) - 7) / 8.f);
}

template <class T>
__global__ void fill(T* p, size_t count, unsigned seed) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) p[i] = val<T>(i, seed);
}

template <class T>
double as_double(T v) {
    return double(v);
}

template <>
double as_double(__nv_fp8_e4m3 v) {
    return float(v);
}

template <>
double as_double(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

struct Layout {
    cublasLtMatrixLayout_t p{};

    Layout(cudaDataType_t t, int rows, int cols) {
        LT(cublasLtMatrixLayoutCreate(&p, t, rows, cols, rows));
    }

    ~Layout() { cublasLtMatrixLayoutDestroy(p); }
};

struct Candidate {
    cublasLtMatmulAlgo_t algo;
    const char* from;
};

template <class In, class Out, class Scale>
void run(const char* label, int m, int n, int k, cudaDataType_t in, cudaDataType_t out,
         cublasComputeType_t compute, cudaDataType_t scale, double tolerance) {
    const size_t ac = size_t(k) * m, bc = size_t(k) * n, cc = size_t(m) * n, ws = 128ull << 20;
    In *a, *b;
    Out* c;
    void* scratch;
    CU(cudaMalloc(&a, ac * sizeof(In)));
    CU(cudaMalloc(&b, bc * sizeof(In)));
    CU(cudaMalloc(&c, cc * sizeof(Out)));
    CU(cudaMalloc(&scratch, ws));
    fill<<<(ac + 255) / 256, 256>>>(a, ac, 219);
    fill<<<(bc + 255) / 256, 256>>>(b, bc, 220);
    CU(cudaDeviceSynchronize());
    cublasLtHandle_t handle;
    LT(cublasLtCreate(&handle));
    cublasLtMatmulDesc_t desc;
    LT(cublasLtMatmulDescCreate(&desc, compute, scale));
    cublasOperation_t trans = CUBLAS_OP_T;
    LT(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans, sizeof(trans)));
    Layout la(in, k, m), lb(in, k, n), lc(out, m, n), sa(in, 4096, 4096), sc(out, 4096, 4096);
    cublasLtMatmulPreference_t pref;
    LT(cublasLtMatmulPreferenceCreate(&pref));
    LT(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws,
                                            sizeof(ws)));
    std::vector<Candidate> candidates;
    for (bool transfer : {false, true}) {
        cublasLtMatmulHeuristicResult_t res[32];
        int count = 0;
        auto s    = cublasLtMatmulAlgoGetHeuristic(handle, desc, transfer ? sa.p : la.p,
                                                   transfer ? sa.p : lb.p, transfer ? sc.p : lc.p,
                                                   transfer ? sc.p : lc.p, pref, 32, res, &count);
        if (s != CUBLAS_STATUS_SUCCESS) continue;
        for (int i = 0; i < count; i++)
            if (res[i].state == CUBLAS_STATUS_SUCCESS)
                candidates.push_back({res[i].algo, transfer ? "transfer4096" : "heuristic"});
    }
    const Scale one = 1, zero = 0;
    std::vector<double> oracle;
    for (int r = 0; r < 8; r++)
        for (int s = 0; s < 8; s++) {
            int row = (m - 1) * r / 7, col = (n - 1) * s / 7;
            double sum = 0;
            for (int q = 0; q < k; q++)
                sum += as_double(val<In>(size_t(row) * k + q, 219)) *
                       as_double(val<In>(size_t(col) * k + q, 220));
            oracle.push_back(sum);
        }
    cudaEvent_t start, stop;
    CU(cudaEventCreate(&start));
    CU(cudaEventCreate(&stop));
    double first = 0, best = 0;
    int accepted = 0;
    std::vector<Out> host(cc);
    for (size_t i = 0; i < candidates.size(); i++) {
        const auto& v = candidates[i];
        cublasLtMatmulHeuristicResult_t check{};
        if (cublasLtMatmulAlgoCheck(handle, desc, la.p, lb.p, lc.p, lc.p, &v.algo, &check) !=
                CUBLAS_STATUS_SUCCESS ||
            check.state != CUBLAS_STATUS_SUCCESS || check.workspaceSize > ws)
            continue;
        auto call = [&] {
            return cublasLtMatmul(handle, desc, &one, a, la.p, b, lb.p, &zero, c, lc.p, c, lc.p,
                                  &v.algo, scratch, ws, 0);
        };
        if (call() != CUBLAS_STATUS_SUCCESS) continue;
        CU(cudaDeviceSynchronize());
        CU(cudaMemcpy(host.data(), c, cc * sizeof(Out), cudaMemcpyDeviceToHost));
        bool finite = true;
        for (auto v : host) finite &= std::isfinite(as_double(v));
        double e = 0, norm = 0;
        for (int r = 0; r < 8; r++)
            for (int s = 0; s < 8; s++) {
                double a = as_double(host[size_t((n - 1) * s / 7) * m + (m - 1) * r / 7]),
                       b = oracle[r * 8 + s];
                e += (a - b) * (a - b);
                norm += b * b;
            }
        double err = std::sqrt(e / std::max(norm, 1e-30));
        if (!finite || err > tolerance) {
            printf("%s candidate=%zu rejected error=%.8g\n", label, i, err);
            continue;
        }
        std::vector<float> timings;
        for (int rep = 0; rep < 3; rep++) {
            CU(cudaEventRecord(start));
            for (int j = 0; j < 5; j++) LT(call());
            CU(cudaEventRecord(stop));
            CU(cudaEventSynchronize(stop));
            float ms;
            CU(cudaEventElapsedTime(&ms, start, stop));
            timings.push_back(ms / 5);
        }
        std::sort(timings.begin(), timings.end());
        double tops = 2.0 * m * n * k / (timings[1] * 1e9);
        int id = -1, tile = -1, stages = -1;
        cublasLtMatmulAlgoConfigGetAttribute(&v.algo, CUBLASLT_ALGO_CONFIG_ID, &id, sizeof(id),
                                             nullptr);
        cublasLtMatmulAlgoConfigGetAttribute(&v.algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile,
                                             sizeof(tile), nullptr);
        cublasLtMatmulAlgoConfigGetAttribute(&v.algo, CUBLASLT_ALGO_CONFIG_STAGES_ID, &stages,
                                             sizeof(stages), nullptr);
        printf("%s %s id=%d tile=%d stages=%d rate=%.2f error=%.8g workspace=%zu\n", label, v.from,
               id, tile, stages, tops, err, check.workspaceSize);
        if (!accepted) first = tops;
        accepted++;
        best = std::max(best, tops);
    }
    printf("RESULT %s M=%d N=%d K=%d accepted=%d first=%.2f best=%.2f ratio=%.3f\n", label, m, n, k,
           accepted, first, best, first ? best / first : 0);
    fflush(stdout);
    CU(cudaEventDestroy(start));
    CU(cudaEventDestroy(stop));
    LT(cublasLtMatmulPreferenceDestroy(pref));
    LT(cublasLtMatmulDescDestroy(desc));
    LT(cublasLtDestroy(handle));
    CU(cudaFree(a));
    CU(cudaFree(b));
    CU(cudaFree(c));
    CU(cudaFree(scratch));
}

int main(int argc, char** argv) {
    try {
        int m = argc > 1 ? atoi(argv[1]) : 8192, n = argc > 2 ? atoi(argv[2]) : m,
            k = argc > 3 ? atoi(argv[3]) : m;
        for (int d : {m, n, k})
            if (d < 128 || d > 8192 || d % 128)
                throw std::runtime_error("dimensions: aligned 128..8192");
        cudaDeviceProp p{};
        CU(cudaGetDeviceProperties(&p, 0));
        if (p.major != 8 || p.minor != 9) throw std::runtime_error("SM89 required");
        printf("GPU %s Lt %zu\n", p.name, cublasLtGetVersion());
        run<float, float, float>("FP32", m, n, k, CUDA_R_32F, CUDA_R_32F,
                                 CUBLAS_COMPUTE_32F_PEDANTIC, CUDA_R_32F, 1e-5);
        run<float, float, float>("TF32", m, n, k, CUDA_R_32F, CUDA_R_32F,
                                 CUBLAS_COMPUTE_32F_FAST_TF32, CUDA_R_32F, 0.002);
        run<__nv_fp8_e4m3, __nv_bfloat16, float>("FP8-E4M3", m, n, k, CUDA_R_8F_E4M3, CUDA_R_16BF,
                                                 CUBLAS_COMPUTE_32F, CUDA_R_32F, 0.004);
        run<int8_t, int32_t, int32_t>("INT8", m, n, k, CUDA_R_8I, CUDA_R_32I, CUBLAS_COMPUTE_32I,
                                      CUDA_R_32I, 0);
    } catch (const std::exception& e) {
        fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    return 0;
}
