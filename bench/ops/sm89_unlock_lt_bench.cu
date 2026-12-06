// Standalone SM89 BF16/FP16 GEMM autotuner; no runtime or clock changes.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cublasLt.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <stdexcept>
#include <string>
#include <type_traits>
#define CU(x)                                                                                      \
    do {                                                                                           \
        auto s = (x);                                                                              \
        if (s != cudaSuccess) throw std::runtime_error(cudaGetErrorString(s));                     \
    } while (0)
#define LT(x)                                                                                      \
    do {                                                                                           \
        auto s = (x);                                                                              \
        if (s != CUBLAS_STATUS_SUCCESS)                                                            \
            throw std::runtime_error("cuBLASLt status " + std::to_string(int(s)));                 \
    } while (0)
template <class T>
__device__ T cast(float x);

template <>
__device__ __nv_bfloat16 cast(float x) {
    return __float2bfloat16(x);
}

template <>
__device__ __half cast(float x) {
    return __float2half(x);
}

template <class T>
__global__ void init(T* x, size_t n, unsigned seed) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        unsigned u = unsigned(i) ^ seed;
        u ^= u >> 16;
        u *= 0x7feb352dU;
        u ^= u >> 15;
        u *= 0x846ca68bU;
        u ^= u >> 16;
        x[i] = cast<T>((int(u % 2047) - 1023) / 1024.f);
    }
}
template <class T>
float hostfloat(T x);

template <>
float hostfloat(__nv_bfloat16 x) {
    return __bfloat162float(x);
}

template <>
float hostfloat(__half x) {
    return __half2float(x);
}

template <class T>
float input_value(size_t i, unsigned seed) {
    unsigned u = unsigned(i) ^ seed;
    u ^= u >> 16;
    u *= 0x7feb352dU;
    u ^= u >> 15;
    u *= 0x846ca68bU;
    u ^= u >> 16;
    float x = (int(u % 2047) - 1023) / 1024.f;
    if constexpr (sizeof(T) == 2) {
        if constexpr (std::is_same_v<T, __nv_bfloat16>)
            return __bfloat162float(__float2bfloat16(x));
        else
            return __half2float(__float2half(x));
    }
    return x;
}

struct Layout {
    cublasLtMatrixLayout_t p{};

    Layout(cudaDataType_t t, int rows, int cols) {
        LT(cublasLtMatrixLayoutCreate(&p, t, rows, cols, cols));
        cublasLtOrder_t o = CUBLASLT_ORDER_ROW;
        LT(cublasLtMatrixLayoutSetAttribute(p, CUBLASLT_MATRIX_LAYOUT_ORDER, &o, sizeof(o)));
    }

    ~Layout() { cublasLtMatrixLayoutDestroy(p); }
};

template <class T>
void run(int m, int n, int k, bool trans, cudaDataType_t type, const char* label) {
    const size_t ac = size_t(m) * k, bc = size_t(n) * k, count = size_t(m) * n,
                 bytes = count * sizeof(T), ws = 128ull << 20;
    T *a, *b, *c;
    void* workspace;
    CU(cudaMalloc(&a, ac * sizeof(T)));
    CU(cudaMalloc(&b, bc * sizeof(T)));
    CU(cudaMalloc(&c, bytes));
    CU(cudaMalloc(&workspace, ws));
    init<<<(ac + 255) / 256, 256>>>(a, ac, 219);
    init<<<(bc + 255) / 256, 256>>>(b, bc, 220);
    CU(cudaDeviceSynchronize());
    cublasLtHandle_t handle;
    LT(cublasLtCreate(&handle));
    cublasLtMatmulDesc_t desc;
    LT(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    if (trans) {
        cublasOperation_t op = CUBLAS_OP_T;
        LT(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &op, sizeof(op)));
    }
    Layout la(type, m, k), lb(type, trans ? n : k, trans ? k : n), lc(type, m, n),
        small(type, 4096, 4096);
    cublasLtMatmulPreference_t pref;
    LT(cublasLtMatmulPreferenceCreate(&pref));
    LT(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws,
                                            sizeof(ws)));

    struct Candidate {
        cublasLtMatmulAlgo_t algo;
        const char* from;
    };

    std::vector<Candidate> candidates;
    for (bool transfer : {false, true}) {
        cublasLtMatmulHeuristicResult_t res[32];
        int got = 0;
        LT(cublasLtMatmulAlgoGetHeuristic(handle, desc, transfer ? small.p : la.p,
                                          transfer ? small.p : lb.p, transfer ? small.p : lc.p,
                                          transfer ? small.p : lc.p, pref, 32, res, &got));
        for (int i = 0; i < got; i++)
            if (res[i].state == CUBLAS_STATUS_SUCCESS)
                candidates.push_back({res[i].algo, transfer ? "4096-transfer" : "heuristic"});
    }
    cublasLtMatmulAlgo_t explicitAlgo{};
    if (cublasLtMatmulAlgoInit(handle, CUBLAS_COMPUTE_32F, CUDA_R_32F, type, type, type, type, 6,
                               &explicitAlgo) == CUBLAS_STATUS_SUCCESS) {
        bool ok  = true;
        auto set = [&](cublasLtMatmulAlgoConfigAttributes_t attr, int v) {
            ok &= cublasLtMatmulAlgoConfigSetAttribute(&explicitAlgo, attr, &v, sizeof(v)) ==
                  CUBLAS_STATUS_SUCCESS;
        };
        set(CUBLASLT_ALGO_CONFIG_TILE_ID, 24);
        set(CUBLASLT_ALGO_CONFIG_SPLITK_NUM, 1);
        set(CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, 0);
        set(CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, 1);
        set(CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, 0);
        set(CUBLASLT_ALGO_CONFIG_STAGES_ID, 9);
        if (ok) candidates.push_back({explicitAlgo, "issue308"});
    }
    const float alpha = 1, beta = 0;
    auto call = [&](const cublasLtMatmulAlgo_t& algo) {
        return cublasLtMatmul(handle, desc, &alpha, a, la.p, b, lb.p, &beta, c, lc.p, c, lc.p,
                              &algo, workspace, ws, 0);
    };
    cudaEvent_t start, stop;
    CU(cudaEventCreate(&start));
    CU(cudaEventCreate(&stop));
    std::vector<double> oracle;
    for (int i = 0; i < 8; i++)
        for (int j = 0; j < 8; j++) {
            int row = (m - 1) * i / 7, col = (n - 1) * j / 7;
            double sum = 0;
            for (int q = 0; q < k; q++)
                sum += double(input_value<T>(size_t(row) * k + q, 219)) *
                       input_value<T>(trans ? size_t(col) * k + q : size_t(q) * n + col, 220);
            oracle.push_back(sum);
        }
    std::vector<T> ref(count), out(count);
    bool have     = false;
    float best    = 0;
    int bestIndex = -1;
    for (size_t i = 0; i < candidates.size(); i++) {
        auto& cand = candidates[i];
        cublasLtMatmulHeuristicResult_t check{};
        if (cublasLtMatmulAlgoCheck(handle, desc, la.p, lb.p, lc.p, lc.p, &cand.algo, &check) !=
                CUBLAS_STATUS_SUCCESS ||
            check.state != CUBLAS_STATUS_SUCCESS || check.workspaceSize > ws)
            continue;
        if (call(cand.algo) != CUBLAS_STATUS_SUCCESS) continue;
        CU(cudaDeviceSynchronize());
        // Compare a full output against the first valid heuristic; cross-algorithm rounding can
        // differ.
        CU(cudaMemcpy(out.data(), c, bytes, cudaMemcpyDeviceToHost));
        double err = 0, norm = 0;
        bool finite = true;
        if (!have) {
            ref  = out;
            have = true;
        }
        for (size_t j = 0; j < count; j++) {
            double x = hostfloat(out[j]), y = hostfloat(ref[j]);
            finite &= std::isfinite(x) && std::isfinite(y);
            err += (x - y) * (x - y);
            norm += y * y;
        }
        double rel = std::sqrt(err / std::max(norm, 1e-30));
        double oe = 0, on = 0;
        for (int ri = 0; ri < 8; ri++)
            for (int j = 0; j < 8; j++) {
                double gold = oracle[ri * 8 + j],
                       got  = hostfloat(out[size_t((m - 1) * ri / 7) * n + (n - 1) * j / 7]);
                oe += (got - gold) * (got - gold);
                on += gold * gold;
            }
        double oracle_rel = std::sqrt(oe / std::max(on, 1e-30));
        if (!finite || rel > 0.004 || oracle_rel > 0.004) {
            printf("%s,%d,%zu,%s,rejected,%.6g\n", label, n, i, cand.from, rel);
            continue;
        }
        std::vector<float> times;
        for (int rep = 0; rep < 3; rep++) {
            CU(cudaEventRecord(start));
            for (int j = 0; j < 8; j++) LT(call(cand.algo));
            CU(cudaEventRecord(stop));
            CU(cudaEventSynchronize(stop));
            float ms;
            CU(cudaEventElapsedTime(&ms, start, stop));
            times.push_back(ms / 8);
        }
        std::sort(times.begin(), times.end());
        float t = float(2.0 * m * n * k / (times[1] * 1e9));
        int id = -1, tile = -1, stages = -1;
        cublasLtMatmulAlgoConfigGetAttribute(&cand.algo, CUBLASLT_ALGO_CONFIG_ID, &id, sizeof(id),
                                             nullptr);
        cublasLtMatmulAlgoConfigGetAttribute(&cand.algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile,
                                             sizeof(tile), nullptr);
        cublasLtMatmulAlgoConfigGetAttribute(&cand.algo, CUBLASLT_ALGO_CONFIG_STAGES_ID, &stages,
                                             sizeof(stages), nullptr);
        printf("%s,%d,%zu,%s,id=%d,tile=%d,stages=%d,TFLOPS=%.2f,relL2=%.6g,oracleL2=%.6g,"
               "workspace=%zu\n",
               label, n, i, cand.from, id, tile, stages, t, rel, oracle_rel, check.workspaceSize);
        fflush(stdout);
        if (t > best) {
            best      = t;
            bestIndex = int(i);
        }
    }
    printf("BEST %s N=%d candidate=%d TFLOPS=%.2f\n", label, n, bestIndex, best);
    if (bestIndex < 0) throw std::runtime_error("no valid candidates");
    CU(cudaEventDestroy(start));
    CU(cudaEventDestroy(stop));
    LT(cublasLtMatmulPreferenceDestroy(pref));
    LT(cublasLtMatmulDescDestroy(desc));
    LT(cublasLtDestroy(handle));
    CU(cudaFree(a));
    CU(cudaFree(b));
    CU(cudaFree(c));
    CU(cudaFree(workspace));
}

int main(int argc, char** argv) {
    try {
        cudaDeviceProp p{};
        CU(cudaGetDeviceProperties(&p, 0));
        if (p.major != 8 || p.minor != 9) throw std::runtime_error("SM89 required");
        int m = argc > 1 ? atoi(argv[1]) : 8192, n = argc > 2 ? atoi(argv[2]) : m,
            k      = argc > 3 ? atoi(argv[3]) : m;
        bool trans = argc > 3;
        for (int d : {m, n, k})
            if (d < 128 || d > 8192 || d % 128)
                throw std::runtime_error("dimensions must be multiples of 128, 128..8192");
        printf("GPU %s, cuBLASLt %zu, M=%d N=%d K=%d transB=%d\n", p.name, cublasLtGetVersion(), m,
               n, k, int(trans));
        run<__nv_bfloat16>(m, n, k, trans, CUDA_R_16BF, "BF16");
        run<__half>(m, n, k, trans, CUDA_R_16F, "FP16");
    } catch (const std::exception& e) {
        fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    return 0;
}
