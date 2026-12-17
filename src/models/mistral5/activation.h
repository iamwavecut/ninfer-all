#pragma once

// The experts' activation (16 tanh(max(x, 0) / 16))^2 from correctly rounded operations only, so
// that the GPU's kernels and the CPU's expert products (cpu_experts.cpp) give the same bits. Host
// translation units that include this header build with floating-point contraction off.

#include "models/inkling2/situ.h"

#if defined(__CUDACC__)
#    define NINFER_MISTRAL5_HD __host__ __device__ __forceinline__
#else
#    define NINFER_MISTRAL5_HD inline
#endif

namespace ninfer::models::mistral5 {

NINFER_MISTRAL5_HD float relu2(float x) {
    namespace s = ops::silu_detail;
    if (!(x > 0.0F)) { return 0.0F; }
    const float a = s::mul(16.0F, inkling2::portable_tanh(s::mul(x, 1.0F / 16.0F)));
    return s::mul(a, a);
}

} // namespace ninfer::models::mistral5

#undef NINFER_MISTRAL5_HD
