#pragma once

#include "ops/common/math.cuh"
#include "ops/common/pre_sm80.cuh"

#include <cuda_fp16.h>

#include <cstdint>

namespace ninfer::ops {

// Two integers below 1024 less `bias`. `bits` holds them as FP16 holds 1024 + n: n in the low ten
// bits of each half, 0x64 above. Pascal subtracts in FP32: all its cards but the P100 do FP16
// arithmetic at 1/64 of that rate.
__device__ __forceinline__ float2 unbiased_codes(std::uint32_t bits, int bias) {
#if defined(NINFER_PASCAL_DEVICE)
    const float offset =
        8388608.0f + static_cast<float>(bias); // FP32 holds 2^23 + n as 0x4B000000 | n
    return make_float2(__uint_as_float(0x4B000000u | (bits & 0x3FFu)) - offset,
                       __uint_as_float(0x4B000000u | ((bits >> 16) & 0x3FFu)) - offset);
#else
    return __half22float2(
        __hsub2(half2_from_bits(bits),
                __half2half2(__ushort_as_half(static_cast<unsigned short>(0x6400 + bias)))));
#endif
}

} // namespace ninfer::ops
