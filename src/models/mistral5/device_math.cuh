#pragma once

// Device helpers the Mistral 5 kernels share.

#include "models/mistral5/kernels.h"
#include "ops/common/pre_sm80.cuh"

#include <cfloat>

namespace ninfer::models::mistral5::kernels {

__device__ __forceinline__ float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }

__device__ __forceinline__ float relu2(float x) {
    float a = 16.f * tanhf(fmaxf(x, 0.f) * (1.f / 16.f));
    return a * a;
}

__device__ __forceinline__ float get(Weight w, int i) {
    return __bfloat162float(static_cast<const B*>(w)[i]);
}

__device__ __forceinline__ float2 pair_of(unsigned bits) {
    return {__uint_as_float(bits << 16), __uint_as_float(bits & 0xffff0000u)};
}

__device__ __forceinline__ unsigned pack(float a, float b) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const unsigned*>(&v);
}

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int i = 16; i; i >>= 1) { x += __shfl_xor_sync(0xffffffff, x, i); }
    return x;
}

// The decay of one head for one token, from its gate and the layer's two values a head.
__device__ __forceinline__ float decay_of(float gate, float a_log, float dt) {
    const float a = gate + dt;
    return expf(-expf(a_log) * (a > 20.f ? a : log1pf(expf(a))));
}

} // namespace ninfer::models::mistral5::kernels
