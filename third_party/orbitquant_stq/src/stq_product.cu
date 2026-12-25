#include "orbitquant/stq_product.h"

#include <algorithm>
#include <stdexcept>
#include <string>

#include "orbitquant/stq.h"
#include "orbitquant/stq_product.cuh"

namespace orbitquant::stq::cuda {
namespace {

void check(cudaError_t status) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string("STQ CUDA product: ") + cudaGetErrorString(status));
  }
}

unsigned blocks(std::int64_t items, std::int64_t per_block) {
  return unsigned((items + per_block - 1) / per_block);
}

// Whether the code that runs on the current device multiplies on tensor cores: code for GPUs before
// 8.0 also runs on newer ones, but its tensor core kernels are empty.
bool has_tensor_cores() {
  cudaFuncAttributes attributes;
  check(cudaFuncGetAttributes(&attributes, product_kernel<4, 2>));
  return attributes.ptxVersion >= 80;
}

template <int kBits>
void launch(const Product& p, void* workspace, cudaStream_t stream) {
  constexpr std::int64_t kWords = format(kBits).tile_words();
  const std::int64_t bands = p.outputs / kTile, columns = p.inputs / kTile;
  const bool major = p.order == TileOrder::kOutputMajor;
  const Tiles tiles{reinterpret_cast<const std::uint32_t*>(p.packed),
                    major ? columns * kWords : kWords, major ? kWords : bands * kWords, int(bands),
                    int(columns)};
  const Epilogue epilogue{p.out,   p.x_scales,  p.output_scales, p.bias, p.type, p.output_scales_type,
                          p.scale, int(p.rows), int(p.outputs)};
  if (p.rows <= kRowsWithoutTensorCores || !has_tensor_cores()) {
    const auto* x = reinterpret_cast<const std::uint32_t*>(p.x);
    if (p.rows == 1) {
      few_rows_kernel<kBits, 1><<<dim3(1, unsigned(bands)), 256, 0, stream>>>(x, tiles, epilogue);
    } else {
      few_rows_kernel<kBits, 4><<<dim3(blocks(p.rows, 4), unsigned(bands)), 256, 0, stream>>>(
          x, tiles, epilogue);
    }
    return;
  }
  const int groups = int(blocks(columns, kGroupTiles));
  auto* x = static_cast<uint4*>(workspace);
  interleave_kernel<<<blocks(p.rows, kOctet) * unsigned(groups), 128, 0, stream>>>(
      reinterpret_cast<const std::uint8_t*>(p.x), static_cast<std::uint32_t*>(workspace),
      int(p.rows), int(p.inputs), groups);
  // Blocks of 256 rows first, then one launch for the rest: a tile is decoded once per block.
  int first = 0;
  while (first < p.rows) {
    const int left = int(p.rows) - first;
    if (left > 128) {
      const int count = std::max(1, left / 256);
      staged_product_kernel<kBits, 4>
          <<<dim3(unsigned(count), blocks(bands, 4)), 256, 0, stream>>>(x, tiles, first, epilogue);
      first += count * 256;
    } else if (left > 64) {
      staged_product_kernel<kBits, 2><<<dim3(1, blocks(bands, 4)), 128, 0, stream>>>(
          x, tiles, first, epilogue);
      return;
    } else {
      const unsigned grid = blocks(bands, 2);
      if (left <= 16) {
        product_kernel<kBits, 2><<<grid, 128, 0, stream>>>(x, tiles, first, epilogue);
      } else if (left <= 32) {
        product_kernel<kBits, 4><<<grid, 128, 0, stream>>>(x, tiles, first, epilogue);
      } else {
        product_kernel<kBits, 8><<<grid, 128, 0, stream>>>(x, tiles, first, epilogue);
      }
      return;
    }
  }
}

}  // namespace

std::size_t product_workspace_bytes(std::int64_t rows, std::int64_t inputs) {
  if (rows <= kRowsWithoutTensorCores) return 0;
  return std::size_t(blocks(rows, kOctet)) * blocks(inputs, kGroupTiles * kTile) *
         (kOctet * kGroupTiles * kTile);
}

void multiply(const Product& p, void* workspace, cudaStream_t stream) {
  packed_bytes(p.outputs, p.inputs, p.bits);  // validates
  if (p.rows <= 0) return;
  if (p.bits == 2) {
    launch<2>(p, workspace, stream);
  } else if (p.bits == 3) {
    launch<3>(p, workspace, stream);
  } else {
    launch<4>(p, workspace, stream);
  }
  check(cudaGetLastError());
}

}  // namespace orbitquant::stq::cuda
