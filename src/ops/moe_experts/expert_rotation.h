#pragma once

// The input rotation of Agention's trellis experts (GgufMoeWeights::input_signs, middle_signs): each
// 128 consecutive values v of a column become H (signs * v) / sqrt(128), H the 128-point Walsh-Hadamard
// matrix in Sylvester's order. In FP32: seven stages of sums and differences at distances 1, 2, 4,
// ... 64, then one multiplication by the FP32 factor and the rounding to BF16; the CPU's
// gguf_cpu_rotate_bf16 computes the same bits.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::detail {

inline constexpr int kRotationBlock    = 128;
inline constexpr float kRotationFactor = 0.08838834764831845F; // 1 / sqrt(128)

// out[c] = the rotation of column in[c], BF16 [columns][k], k whole blocks; `out` may be `in`.
void rotate_columns(const __nv_bfloat16* in, const float* signs, int k, std::int64_t columns,
                    __nv_bfloat16* out, cudaStream_t stream);

// The same into `out`, whose q8_1 the decode form's down kernels read (MoeDecodeUpArgs::middle_qs,
// not transposed): codes [columns][k], then (d, sum) and the codes' sum per 32 values.
struct RotatedQ8 {
    std::int8_t* qs = nullptr;
    half2* ds       = nullptr;
    int* qsum       = nullptr;
};
void rotate_quantize_columns(const __nv_bfloat16* in, const float* signs, int k,
                             std::int64_t columns, __nv_bfloat16* out, const RotatedQ8& q8,
                             cudaStream_t stream);

} // namespace ninfer::ops::detail
