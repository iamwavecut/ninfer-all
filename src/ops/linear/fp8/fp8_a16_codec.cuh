#pragma once

// Exact E4M3-to-BF16 operand widening shared by the small-T and GEMM A16 routes.

#include "ops/common/e4m3_pair.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

// PTX 9.2 (CUDA 13.2) widens FP8 and FP4 pairs natively on the Blackwell family-specific targets;
// every other target and toolkit keeps the exact software path.
#if defined(__CUDA_ARCH__) && (defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM120_ALL)) && \
    (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2))
#define NINFER_NATIVE_FP8_FP4_PAIR_CVT 1
#else
#define NINFER_NATIVE_FP8_FP4_PAIR_CVT 0
#endif

namespace ninfer::ops::detail {

union Fp8A16PairBits {
    __nv_bfloat162 pair;
    unsigned bits;
};

__device__ __forceinline__ unsigned fp8_e4m3x2_to_bf16x2_bits(unsigned packed) {
#if NINFER_NATIVE_FP8_FP4_PAIR_CVT
    unsigned result;
    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(result) : "h"(static_cast<std::uint16_t>(packed)));
    return result;
#else
    // At most four significant bits: the BF16s are the upper halves of the FP32s.
    const float2 value = e4m3x2_to_float2(static_cast<std::uint16_t>(packed));
    return __byte_perm(__float_as_uint(value.x), __float_as_uint(value.y), 0x7632u);
#endif
}

// Same exact conversion in units of 1 / kE4m3PerUnit (2^-8 below sm_89, 1 elsewhere), allowing
// callers that already apply a row scale after accumulation to fold kE4m3PerUnit once with 0 ULP.
#if NINFER_NATIVE_FP8_FP4_PAIR_CVT
inline constexpr float kFp8A16UnitScale = 1.0F;
#else
inline constexpr float kFp8A16UnitScale = kE4m3PerUnit;
#endif

__device__ __forceinline__ unsigned fp8_e4m3x2_to_bf16x2_units_bits(unsigned packed) {
#if NINFER_NATIVE_FP8_FP4_PAIR_CVT
    unsigned result;
    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(result) : "h"(static_cast<std::uint16_t>(packed)));
    return result;
#else
    const float2 value = e4m3x2_to_float2_units(static_cast<std::uint16_t>(packed));
    return __byte_perm(__float_as_uint(value.x), __float_as_uint(value.y), 0x7632u);
#endif
}

__device__ __forceinline__ int fp8_a16_shared_col_64(int row, int col) {
    return (((col >> 3) ^ (row & 7)) << 3) | (col & 7);
}

} // namespace ninfer::ops::detail
