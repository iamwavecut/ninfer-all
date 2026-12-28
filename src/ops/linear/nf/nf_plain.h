#pragma once

// What ops::linear needs beside nf_rows for an NF*_FP16 matrix in the plain basis of its input
// (ops/linear/nf/nf_linear.h).

#include "ops/linear/nf/nf_rows.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::detail {

// BF16 rows [columns][k] as the FP32 rows that nf_rows reads, each in the order of its lanes.
void nf_lane_order(const __nv_bfloat16* x, int k, int columns, float* out, cudaStream_t stream);

// The matrix as BF16 [rows][k], each weight rounded once.
void nf_write_plain(const NfMatrix& m, __nv_bfloat16* out, cudaStream_t stream);

// FP32 values rounded to BF16.
void nf_round(const float* x, std::int64_t count, __nv_bfloat16* out, cudaStream_t stream);

} // namespace ninfer::ops::detail
