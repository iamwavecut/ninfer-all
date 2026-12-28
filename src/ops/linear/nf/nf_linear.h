#pragma once

// ops::linear and ops::linear_together over matrices of the NF*_FP16 formats in the plain basis of
// their input (core/qtype.h, QuantLayout::CodeRows):
//
//   out[t][r] = sum_g scale[r][g] * sum_{j in g} centroid(code[r][j]) * x[t][j]
//
// for a BF16 x and an FP32 or BF16 out. Up to kNfVectorColumns columns multiply the stored codes in
// FP32 (nf_rows), several matrices in one launch; wider calls write the matrix out as BF16, each
// weight rounded once, and multiply that.

#include "core/arena.h"
#include "core/tensor.h"
#include "core/weight.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>

namespace ninfer::ops::detail {

inline constexpr std::int32_t kNfVectorColumns = 64;

struct NfLinearProduct {
    const Weight* weight = nullptr;
    Tensor* out          = nullptr; // [rows, T], the weight's rows from `row` on
    std::int32_t row     = 0;
};

// Of one product of [rows, k]; products that share their input need no more than the largest alone.
[[nodiscard]] std::size_t nf_linear_workspace_bytes(std::int32_t rows, std::int32_t k,
                                                    std::int32_t max_tokens);

void nf_linear(const Tensor& x, std::span<const NfLinearProduct> products,
               WorkspaceArena& workspace, cudaStream_t stream);

} // namespace ninfer::ops::detail
