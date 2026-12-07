#pragma once

// Experimental, explicitly enabled SM89 dense projection candidate from gpu-unlock #308.
// No change to weight/activation dtype, FP32 accumulation, or workspace budget.
#include <cublasLt.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <tuple>

namespace ninfer::ops::detail::sm89_unlock {
inline bool enabled() {
    static const bool on = [] {
        const char* v = std::getenv("NINFER_SM89_UNLOCK_LT");
        return v && v[0] == '1' && v[1] == '\0';
    }();
    return on;
}

struct Plan {
    cublasLtMatmulDesc_t desc{};
    cublasLtMatrixLayout_t x{}, w{}, y{};
    cublasLtMatmulAlgo_t algo{};
    bool valid = false;

    ~Plan() {
        if (y) cublasLtMatrixLayoutDestroy(y);
        if (w) cublasLtMatrixLayoutDestroy(w);
        if (x) cublasLtMatrixLayoutDestroy(x);
        if (desc) cublasLtMatmulDescDestroy(desc);
    }

    bool layout(cublasLtMatrixLayout_t& l, cudaDataType_t dtype, int rows, int cols, int ld) {
        const cublasLtOrder_t order = CUBLASLT_ORDER_ROW;
        return cublasLtMatrixLayoutCreate(&l, dtype, rows, cols, ld) == CUBLAS_STATUS_SUCCESS &&
               cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_ORDER, &order,
                                                sizeof(order)) == CUBLAS_STATUS_SUCCESS;
    }

    Plan(cublasLtHandle_t handle, int m, int n, int k, int ld, cudaDataType_t out) {
        const cublasOperation_t trans = CUBLAS_OP_T;
        if (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) !=
                CUBLAS_STATUS_SUCCESS ||
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &trans,
                                           sizeof(trans)) != CUBLAS_STATUS_SUCCESS ||
            !layout(x, CUDA_R_16BF, m, k, k) || !layout(w, CUDA_R_16BF, n, k, k) ||
            !layout(y, out, m, n, ld) ||
            cublasLtMatmulAlgoInit(handle, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF,
                                   out, out, 6, &algo) != CUBLAS_STATUS_SUCCESS)
            return;
        auto set = [&](cublasLtMatmulAlgoConfigAttributes_t attr, int value) {
            return cublasLtMatmulAlgoConfigSetAttribute(&algo, attr, &value, sizeof(value)) ==
                   CUBLAS_STATUS_SUCCESS;
        };
        if (!set(CUBLASLT_ALGO_CONFIG_TILE_ID, 24) || !set(CUBLASLT_ALGO_CONFIG_SPLITK_NUM, 1) ||
            !set(CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, 0) ||
            !set(CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, 1) ||
            !set(CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, 0) || !set(CUBLASLT_ALGO_CONFIG_STAGES_ID, 9))
            return;
        cublasLtMatmulHeuristicResult_t check{};
        valid = cublasLtMatmulAlgoCheck(handle, desc, x, w, y, y, &algo, &check) ==
                    CUBLAS_STATUS_SUCCESS &&
                check.state == CUBLAS_STATUS_SUCCESS && check.workspaceSize == 0;
    }

    Plan(const Plan&)            = delete;
    Plan& operator=(const Plan&) = delete;
};

struct Device {
    cublasLtHandle_t handle{};
    using Key = std::tuple<int, int, int, int, int>;
    std::map<Key, std::unique_ptr<Plan>> plans;

    explicit Device(int ordinal) {
        cudaDeviceProp p{};
        if (cudaGetDeviceProperties(&p, ordinal) == cudaSuccess && p.major == 8 && p.minor == 9 &&
            p.multiProcessorCount == 128) {
            if (cublasLtCreate(&handle) != CUBLAS_STATUS_SUCCESS) handle = nullptr;
        }
    }

    ~Device() {
        plans.clear();
        if (handle) cublasLtDestroy(handle);
    }

    Device(const Device&)            = delete;
    Device& operator=(const Device&) = delete;
};

// Only wide, aligned prefill projections. Decode and capture paths retain their existing kernels.
// Library IDs are not portable promises: unsupported algorithms or nonzero workspace fall back.
inline bool try_projection(const void* x, const void* w, void* y, int m, int n, int k, int ld,
                           cudaDataType_t out, cudaStream_t stream) {
    if (!enabled() || !x || !w || !y || (m != 1024 && m != 2048 && m != 4096) ||
        (n != 2048 && n != 4096) ||
        (k != 2048 && k != 4096) || (m == 1024 && (n != 4096 || k != 4096)) ||
        (ld != n && ld != n + 128) || (out != CUDA_R_16BF && out != CUDA_R_32F) ||
        (reinterpret_cast<std::uintptr_t>(x) | reinterpret_cast<std::uintptr_t>(w) |
         reinterpret_cast<std::uintptr_t>(y)) %
            16)
        return false;
    cudaStreamCaptureStatus capture{};
    int ordinal{};
    if (cudaStreamIsCapturing(stream, &capture) != cudaSuccess ||
        capture != cudaStreamCaptureStatusNone || cudaGetDevice(&ordinal) != cudaSuccess)
        return false;
    static std::mutex mutex;
    static std::map<int, std::unique_ptr<Device>> devices;
    std::lock_guard<std::mutex> guard(mutex);
    auto& d = devices[ordinal];
    if (!d) d = std::make_unique<Device>(ordinal);
    if (!d->handle) return false;
    Device::Key key{m, n, k, ld, int(out)};
    auto found = d->plans.find(key);
    if (found == d->plans.end()) {
        if (d->plans.size() >= 128) return false;
        found = d->plans.emplace(key, std::make_unique<Plan>(d->handle, m, n, k, ld, out)).first;
    }
    const auto& p = *found->second;
    if (!p.valid) return false;
    const float one = 1.f, zero = 0.f;
    auto status = cublasLtMatmul(d->handle, p.desc, &one, x, p.x, w, p.w, &zero, y, p.y, y, p.y,
                                 &p.algo, nullptr, 0, stream);
    if (status == CUBLAS_STATUS_SUCCESS) return true;
    if (status == CUBLAS_STATUS_NOT_SUPPORTED || status == CUBLAS_STATUS_INVALID_VALUE)
        return false;
    throw std::runtime_error("SM89 unlock cuBLASLt launch failed");
}
} // namespace ninfer::ops::detail::sm89_unlock
