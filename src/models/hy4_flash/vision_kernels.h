#pragma once

// The Hy4-Flash vision tower's own kernels. Activations are patch-major: an FP32 residual h[p][i],
// BF16 projection inputs x[p][k] and FP32 projection outputs, the patches of one image row by row
// of its grid_w x grid_h grid.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::models::hy4_flash::vision_kernels {

// h[p] = x[p] + bias + the learned positions [grid * grid][hidden] sampled at patch p: bilinear
// between the grid's centres, clamped at its edges, with the release's scale (side + 0.1) / grid.
void embed(const float* x, const float* bias, const float* positions, int grid, int grid_w,
           int grid_h, int hidden, float* h, cudaStream_t stream);

// xn[p] = bf16((h[p] - mean) * rsqrt(variance + eps) * norm + bias), mean and (biased) variance
// over the row. hidden % 128 == 0, at most 4096.
void layer_norm(const float* h, int patches, int hidden, const float* norm, const float* bias,
                float eps, __nv_bfloat16* xn, cudaStream_t stream);

// xn[p] = bf16(h[p] * rsqrt(mean h[p]^2 + eps) * norm); hidden as in layer_norm.
void rms_norm(const float* h, int patches, int hidden, const float* norm, float eps,
              __nv_bfloat16* xn, cudaStream_t stream);

// out[p][i] = bf16(x[p][i] + bias[i]).
void add_bias(const float* x, const float* bias, int rows, int width, __nv_bfloat16* out,
              cudaStream_t stream);

// h[p][i] += x[p][i] + bias[i].
void accumulate(float* h, const float* x, const float* bias, int rows, int width,
                cudaStream_t stream);

// out[r][i] = bf16(gelu(x[r][i] + bias[i])) with the tanh approximation, or the exact erf GELU.
void gelu_tanh(const float* x, const float* bias, int rows, int width, __nv_bfloat16* out,
               cudaStream_t stream);
void gelu_erf(const float* x, const float* bias, int rows, int width, __nv_bfloat16* out,
              cudaStream_t stream);

// The projector's input from the normed patches x [grid_h * grid_w][hidden]: a row of hidden * m *
// m values per cell of m x m patches, value c * m * m + ky * m + kx of cell (cy, cx) being x at
// patch (cy m + ky, cx m + kx), channel c. The grid is whole cells.
void merge(const __nv_bfloat16* x, int grid_w, int grid_h, int hidden, int m, __nv_bfloat16* cells,
           cudaStream_t stream);

// An image's prompt rows, BF16 [rows (columns + 1)][width]: per row of cells its `columns` rows
// x + bias and the newline row.
void span(const float* x, const float* bias, const float* newline, int rows, int columns, int width,
          __nv_bfloat16* out, cudaStream_t stream);

} // namespace ninfer::models::hy4_flash::vision_kernels
