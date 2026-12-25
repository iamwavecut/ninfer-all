// Product of INT8 activations and STQ weight tiles on CUDA. The tiles are decoded in the registers
// of the GPU, so no dense weight is stored. Device pointers throughout; the calls enqueue work on
// `stream` of the current device and throw std::runtime_error when CUDA reports an error.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "orbitquant/stq_format.h"

namespace orbitquant::stq::cuda {

// More rows than this are multiplied on tensor cores. That needs a GPU of compute capability 8.0
// (Ampere) or newer and code for 8.0 or newer in the library: nvcc 13 takes 7.5 by default. Other
// GPUs multiply all rows with the kernel for few rows, which decodes the tiles once for 4 rows.
inline constexpr std::int64_t kRowsWithoutTensorCores = 4;

// out[r][o] = sum_i(x[r][i] * code[o][i]) * x_scales[r] * output_scales[o] * scale + bias[o],
// where code * int8_scale(bits) approximates the unit-variance weight (see decode_int8).
struct Product {
  const std::int8_t* x;     // [rows][inputs], 4-byte aligned
  const float* x_scales;    // [rows]
  const std::uint8_t* packed;  // tiles of [outputs][inputs] weights, 16-byte aligned
  int bits;
  TileOrder order;
  const void* output_scales;  // [outputs]
  ValueType output_scales_type;
  float scale;
  const void* bias;  // [outputs] of the type of `out`, or null
  void* out;         // [rows][outputs]
  ValueType type;
  std::int64_t rows, outputs, inputs;
};

// Scratch memory of `multiply`, 16-byte aligned; none for up to kRowsWithoutTensorCores rows. It is
// in use until the stream has run past the call.
std::size_t product_workspace_bytes(std::int64_t rows, std::int64_t inputs);

void multiply(const Product& product, void* workspace, cudaStream_t stream);

}  // namespace orbitquant::stq::cuda
