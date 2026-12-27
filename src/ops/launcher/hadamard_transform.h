#pragma once

// ninfer::ops::detail - private launch prototype for hadamard_transform.

#include "core/hadamard_signs.h"
#include "core/tensor.h"
#include "core/weight.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::detail {

// Geometries with a fused producer route; every other shape takes the op followed by
// hadamard_transform in place, which the fused routes reproduce bit for bit.
inline constexpr std::int32_t kRmsnormHadamardFusedWidth        = 5120;
inline constexpr std::int32_t kGatedRmsnormHadamardFusedHeadDim = 128;

// Head rows of one token that a CTA of the fused gated_rmsnorm takes.
constexpr std::int32_t gated_rmsnorm_hadamard_fused_rows(std::int32_t block) noexcept {
    return block == 4096 ? 32 : 16;
}

void hadamard_transform_launch(const Tensor& x, const HadamardSigns& signs, bool inverse,
                               Tensor& out, cudaStream_t stream, void* vector_input,
                               bool transposed);
// The producers' vector_input (null: none) also receives out as the GGUF vector products' q8_1
// activation of [signs width, columns], transposed where `transposed` says so.
void silu_mul_hadamard_launch(const Tensor& plane, const HadamardSigns& signs, Tensor& out,
                              cudaStream_t stream, void* vector_input, bool transposed);
void rmsnorm_hadamard_5120_launch(const Tensor& x, const Tensor& weight, float eps,
                                  bool unit_offset, const HadamardSigns& signs, Tensor& out,
                                  cudaStream_t stream, void* vector_input, bool transposed);
void gated_rmsnorm_hadamard_d128_launch(const Tensor& x, const Tensor& weight, const Tensor& z,
                                        float eps, const HadamardSigns& signs,
                                        std::int32_t heads_per_column, Tensor& out,
                                        cudaStream_t stream, void* vector_input, bool transposed,
                                        const std::int32_t* columns);
void sigmoid_mul_hadamard_launch(const Tensor& gate, const Tensor& x, const HadamardSigns& signs,
                                 Tensor& out, cudaStream_t stream, void* vector_input,
                                 bool transposed);
void embedding_rotated_t2_launch(const Tensor& ids, const Weight& table, const HadamardSigns& signs,
                                 Tensor& out, cudaStream_t stream);
void embedding_rotated_ptq1_launch(const Tensor& ids, const Weight& table,
                                   const HadamardSigns& signs, Tensor& out, cudaStream_t stream);

} // namespace ninfer::ops::detail
