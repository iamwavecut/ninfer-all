#pragma once

#include "ops/common/math.cuh"
#include "ops/common/pre_sm80.cuh"

#include <cuda_fp16.h>

#include <cstdint>

namespace ninfer::ops {

// Takes `bias` off two integers below 1024. `bits` holds them as FP16 holds 1024 + n: n in the low
// ten bits of each half, 0x64 above. Pascal subtracts in FP32: all its cards but the P100 do FP16
// arithmetic at 1/64 of that rate.
class CodeBias {
public:
#if defined(NINFER_PASCAL_DEVICE)
    // FP32 holds 2^23 + n as 0x4B000000 | n.
    __device__ __forceinline__ explicit CodeBias(int bias)
        : offset_(8388608.0f + static_cast<float>(bias)) {}

    __device__ __forceinline__ float2 remove(std::uint32_t bits) const {
        return make_float2(__uint_as_float(0x4B000000u | (bits & 0x3FFu)) - offset_,
                           __uint_as_float(0x4B000000u | ((bits >> 16) & 0x3FFu)) - offset_);
    }

private:
    float offset_;
#else
    __device__ __forceinline__ explicit CodeBias(int bias)
        : offset_(__half2half2(__ushort_as_half(static_cast<unsigned short>(0x6400 + bias)))) {}

    __device__ __forceinline__ float2 remove(std::uint32_t bits) const {
        return __half22float2(__hsub2(half2_from_bits(bits), offset_));
    }

private:
    __half2 offset_;
#endif
};

} // namespace ninfer::ops
