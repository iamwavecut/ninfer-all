#pragma once

// Matrices of the NF*_FP16 formats (core/qtype.h, QuantLayout::CodeRows) in the rotated basis of
// ops::HadamardMix, with an optional low-rank term in the plain one. For every row r and column t
//
//   out[t][r] = sum_g scale[r][g] * (sum_{j in g} centroid(code[r][j]) * x[t][j])
//               + sum_i left[r][i] * y[t][i]
//
// in FP32, x[t] the rotated input and y[t] = right . (the plain input). nf_rows multiplies up to
// kNfColumns columns, several matrices in one launch; nf_expand writes a matrix's rows in the plain
// basis as BF16 (rounded from FP32) without the low-rank term, for the dense products of wider
// calls.

#include "core/qtype.h"
#include "ops/rotation/hadamard_mix.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <span>

namespace ninfer::ops {

inline constexpr int kNfColumns = 16, kNfMatrices = 6;

struct NfMatrix {
    const void* codes  = nullptr; // [rows][k * bits / 8], 4-byte aligned
    const void* scales = nullptr; // FP16 [rows][k / group]
    QType format       = QType::NF4_G128_FP16;
    int rows = 0, k = 0;
};

struct NfProduct {
    NfMatrix matrix;
    const float* x = nullptr; // [columns][k], rotated, as hadamard_mix_rows writes them
    // out[t * out_stride + r], or with `places` out[t * out_stride + places[r]].
    float* out                 = nullptr;
    std::int64_t out_stride    = 0;
    const std::int32_t* places = nullptr;
    // The low-rank term: left [rows][rank], y [columns][rank]; rank a multiple of 8, 0 for none.
    const float* left = nullptr;
    const float* y    = nullptr;
    int rank          = 0;
};

void nf_rows(std::span<const NfProduct> products, int columns, cudaStream_t stream);

// out [rows][k].
void nf_expand(const NfMatrix& matrix, const HadamardMix& basis, __nv_bfloat16* out,
               cudaStream_t stream);

// out[t * out_stride + r] += sum_i left[r][i] * y[t][i] for any number of columns.
void add_low_rank(const float* left, const float* y, int rows, int rank, int columns, float* out,
                  std::int64_t out_stride, cudaStream_t stream);

} // namespace ninfer::ops
