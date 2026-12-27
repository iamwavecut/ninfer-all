// The two host functions that `third_party/ggml-quants/src/ggml-cuda/common.cuh` declares and upstream's
// `ggml-cuda.cu` defines. NInfer vendors the kernels and not that file, so on any host whose CUDART is
// 11.8 or newer -- where `GGML_CUDA_USE_PDL` is defined for the host pass as well, `__CUDA_ARCH__` being
// undefined there -- the host side of every kernel translation unit in `ninfer_ggml_quants` reaches for
// them, and a program that links the archive says so one member at a time:
//
//     undefined reference to `ggml_cuda_get_device()'
//     undefined reference to `ggml_cuda_error(char const*, char const*, char const*, int, char const*)'
//
// They belong to the host runtime, and these are what upstream's versions do: say which device this
// thread is on, and report a CUDA call that failed. Neither is kernel logic, and no kernel calls either
// one -- `ggml_cuda_kernel_can_use_pdl` reads the current device only to key its cache of
// `cudaFuncGetAttributes` results, and `ggml_cuda_error` is what the vendored `CUDA_CHECK` reaches for
// when a CUDA call reported a failure, where carrying on would mean running a launch that did not happen.
//
// They live here rather than in the vendored tree so that `third_party/ggml-quants` stays what upstream
// wrote, and in this target rather than in `ninfer_core` because only this archive's objects refer to
// them -- and because a definition that no consumer's link line reaches is not a fix.
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

int ggml_cuda_get_device() {
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) {
        // The only caller keys a cache with this value, and 0 is the device a process starts on: a
        // runtime that cannot say where it is will fail at the call that follows, not here.
        return 0;
    }
    return device;
}

void ggml_cuda_error(const char * stmt, const char * func, const char * file, int line, const char * msg) {
    std::fprintf(stderr, "ggml-cuda error at %s:%d in %s\n  statement: %s\n  reason: %s\n", file, line,
                 func, stmt ? stmt : "?", msg ? msg : "?");
    std::fflush(stderr);
    std::abort();
}
