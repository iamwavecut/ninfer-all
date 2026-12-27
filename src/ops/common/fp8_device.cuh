#pragma once

// The vendor's FP8 types for device code that converts FP8 values. sm_89 and newer convert in one
// instruction, sm_86 in a software routine. In a build whose sm_86 code serves sm_89 cards, a unit
// that converts FP8 values therefore needs an sm_89 image of its own.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cstdint>

#if defined(NINFER_SM86_SERVES_SM89) && !defined(NINFER_SM89_IMAGE) && defined(__CUDA_ARCH__) &&    \
    __CUDA_ARCH__ == 860
#    error "Add this unit to its target's ninfer_cuda_fp8_units() pattern (cmake/NinferTargets.cmake)"
#endif

namespace ninfer::ops {

// Two E4M3 codes as FP32 values in units of 2^-8 on targets below sm_89 and as they are elsewhere.
// The caller multiplies its other factor by kE4m3PerUnit, a power of two, so products and sums keep
// their bits. sm_89 and newer convert a pair in one instruction. Below, cuda_fp8.h's routine
// branches on every code and normalizes subnormals in a loop, while a code's seven magnitude bits
// moved into an FP16's exponent and mantissa are its value times 2^-8: the exponent biases are 7
// and 15, and an E4M3 subnormal lands on an FP16 subnormal. A NaN code, which no weight has, reads
// as 480.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 890
inline constexpr float kE4m3PerUnit = 256.0F;

__device__ __forceinline__ float2 e4m3x2_to_float2_units(std::uint16_t codes) {
    const unsigned spread = __byte_perm(codes, 0u, 0x1404u);
    const unsigned bits   = (spread & 0x80008000u) | ((spread >> 1) & 0x3f803f80u);
    return __half22float2(*reinterpret_cast<const __half2*>(&bits));
}
#else
inline constexpr float kE4m3PerUnit = 1.0F;

__device__ __forceinline__ float2 e4m3x2_to_float2_units(std::uint16_t codes) {
    __nv_fp8x2_e4m3 value;
    value.__x = codes;
    return static_cast<float2>(value);
}
#endif

// Two E4M3 codes as FP32 values.
__device__ __forceinline__ float2 e4m3x2_to_float2(std::uint16_t codes) {
    const float2 value = e4m3x2_to_float2_units(codes);
    return {value.x * kE4m3PerUnit, value.y * kE4m3PerUnit};
}

} // namespace ninfer::ops
