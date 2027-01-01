#pragma once

// FP16 products of BF16 operands on Turing, whose tensor cores have no BF16 form. mma_bf16's stand-in
// (sm75_mma.cuh) converts both operands of every product and votes on their exactness, which costs
// more than the product. These forms take A as FP16 and convert a column of B once for all rows, as
// the FP16 rounding of each value: the BF16 value itself from 2^-17 up, an FP16 subnormal or zero
// below, a change of at most 2^-25. A column with a value of 2^16 or more, which FP16 cannot hold,
// takes the FP32 product of the same operands.
//
// bf16_row_operand and mma_rows_bf16_column pick the form of the image they are compiled into: BF16
// rows on mma_bf16, or FP16 rows in a Turing image.

#include "ops/common/mma.cuh"
#include "ops/linear/sm70/sm70_bf16_f16.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#if defined(NINFER_SM75_FORMS)
namespace ninfer::ops {
namespace sm75 {

// Both BF16 halves are below 2^16 in magnitude (a biased exponent of at most 142; zero and BF16
// subnormals included), so their FP16 roundings are finite.
__device__ __forceinline__ bool bf16x2_fits_fp16(unsigned x) {
    return ((x >> 7) & 0xffu) <= 142u && ((x >> 23) & 0xffu) <= 142u;
}

// Each BF16 half below 2^16 as its FP16 rounding (still a BF16 value: at most eight significant
// bits), a larger one unchanged.
__device__ __forceinline__ unsigned bf16x2_fp16_rounded(unsigned x) {
    const auto rounded = [](unsigned bits) {
        if (((bits >> 7) & 0xffu) > 142u) { return bits; }
        return __float_as_uint(__half2float(__float2half_rn(__uint_as_float(bits << 16)))) >> 16;
    };
    return rounded(x & 0xffffu) | (rounded(x >> 16) << 16);
}

// The values of two FP16 integers (decoded weight codes) times a group's binary16 scale: one correctly
// rounded FP16 product each, saturated to +-65504.
__device__ __forceinline__ unsigned scaled_f16_codes(unsigned codes, __half2 scale) {
    const __half2 product = __hmul2(*reinterpret_cast<const __half2*>(&codes), scale);
    const unsigned bits   = *reinterpret_cast<const unsigned*>(&product);
    // An overflow is an infinity (0x7c00); one less is the largest finite value.
    return bits - ((((bits & 0x7fff7fffu) + 0x04000400u) & 0x80008000u) >> 15);
}

} // namespace sm75

// m16n8k16 with FP16 A and BF16 B: every value of B below 2^16 as its FP16 rounding, on FP16 m16n8k8
// for the columns that fit FP16 and in FP32 for the others.
__device__ __forceinline__ void mma_f16_bf16_rounded(float& c0, float& c1, float& c2, float& c3,
                                                     unsigned a0, unsigned a1, unsigned a2,
                                                     unsigned a3, unsigned b0, unsigned b1) {
    constexpr unsigned kAll = 0xffffffffu;
    const unsigned cols =
        __ballot_sync(kAll, sm75::bf16x2_fits_fp16(b0) && sm75::bf16x2_fits_fp16(b1));
    const float4 acc = make_float4(c0, c1, c2, c3);
    sm75::mma_f16_k8(c0, c1, c2, c3, a0, a1, sm75::bf16x2_to_half2(b0));
    sm75::mma_f16_k8(c0, c1, c2, c3, a2, a3, sm75::bf16x2_to_half2(b1));
    if (cols != kAll) {
        const float4 exact = sm75::mma_k16_fp32<pre_sm80::F16Operands, pre_sm80::Bf16Operands>(
            acc, a0, a1, a2, a3, sm75::bf16x2_fp16_rounded(b0), sm75::bf16x2_fp16_rounded(b1));
        sm75::take_inexact_outputs(c0, c1, c2, c3, exact, kAll, kAll, cols);
    }
}

// Adds one BF16 column fragment's m16n8k16 products with Rows FP16 row fragments to sums(0) to
// sums(Rows - 1), each a float[4]. The fragment is converted once for all of them.
template <int Rows, class Sums>
__device__ __forceinline__ void mma_f16_rows_bf16_column(const unsigned (&rows)[Rows][4], unsigned b0,
                                                         unsigned b1, Sums&& sums) {
    if (__all_sync(0xffffffffu, sm75::bf16x2_fits_fp16(b0) && sm75::bf16x2_fits_fp16(b1))) {
        const unsigned h0 = sm75::bf16x2_to_half2(b0), h1 = sm75::bf16x2_to_half2(b1);
#    pragma unroll
        for (int i = 0; i < Rows; ++i) {
            auto& c = sums(i);
            sm75::mma_f16(c[0], c[1], c[2], c[3], rows[i][0], rows[i][1], rows[i][2], rows[i][3], h0,
                          h1);
        }
        return;
    }
#    pragma unroll
    for (int i = 0; i < Rows; ++i) {
        auto& c = sums(i);
        mma_f16_bf16_rounded(c[0], c[1], c[2], c[3], rows[i][0], rows[i][1], rows[i][2], rows[i][3], b0,
                             b1);
    }
}

} // namespace ninfer::ops
#endif

namespace ninfer::ops {

// Two BF16 values of a row in the form mma_rows_bf16_column takes: unchanged, or in a Turing image
// their FP16 roundings, saturated to +-65504.
__device__ __forceinline__ unsigned bf16_row_operand(unsigned bits) {
#if defined(NINFER_SM75_DEVICE)
    return detail::sm70::bf16x2_to_f16x2(bits);
#else
    return bits;
#endif
}

// Adds one BF16 column fragment's m16n8k16 products with Rows row fragments of this image's form to
// sums(0) to sums(Rows - 1), each a float[4].
template <int Rows, class Sums>
__device__ __forceinline__ void mma_rows_bf16_column(const unsigned (&rows)[Rows][4], unsigned b0,
                                                     unsigned b1, Sums&& sums) {
#if defined(NINFER_SM75_DEVICE)
    mma_f16_rows_bf16_column(rows, b0, b1, sums);
#else
#pragma unroll
    for (int i = 0; i < Rows; ++i) {
        auto& c = sums(i);
        mma_bf16(c[0], c[1], c[2], c[3], rows[i][0], rows[i][1], rows[i][2], rows[i][3], b0, b1);
    }
#endif
}

} // namespace ninfer::ops
