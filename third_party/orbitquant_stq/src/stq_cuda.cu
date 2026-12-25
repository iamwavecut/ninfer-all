#include "orbitquant/stq_cuda.h"

#include <algorithm>
#include <stdexcept>
#include <string>

#include "orbitquant/stq.h"
#include "orbitquant/stq_kernels.cuh"

namespace orbitquant::stq::cuda {
namespace {

void check(cudaError_t status) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string("STQ CUDA codec: ") + cudaGetErrorString(status));
  }
}

template <typename Value>
void launch_decode(const std::uint8_t* packed, std::int64_t outputs, std::int64_t inputs, int bits,
                   TileOrder order, float factor, Value* target, cudaStream_t stream) {
  packed_bytes(outputs, inputs, bits);  // validates
  const auto* words = reinterpret_cast<const std::uint32_t*>(packed);
  const std::int64_t rows = outputs / kTile, columns = inputs / kTile;
  const bool major = order == TileOrder::kOutputMajor;
  const auto blocks = unsigned((outputs * inputs / 4 + 255) / 256);
  if (bits == 2) {
    decode_kernel<2, Value><<<blocks, 256, 0, stream>>>(words, rows, columns, major, factor, target);
  } else if (bits == 3) {
    decode_kernel<3, Value><<<blocks, 256, 0, stream>>>(words, rows, columns, major, factor, target);
  } else {
    decode_kernel<4, Value><<<blocks, 256, 0, stream>>>(words, rows, columns, major, factor, target);
  }
  check(cudaGetLastError());
}

}  // namespace

std::size_t encode_workspace_bytes(int bits, std::int64_t tiles) {
  if (!supported(bits) || tiles <= 0) throw std::invalid_argument("STQ workspace needs tiles");
  return std::size_t(tiles) * format(bits).steps() * prefixes(format(bits));
}

void encode(const float* weight, std::int64_t stride, std::int64_t outputs, std::int64_t inputs,
            int bits, TileOrder order, std::uint8_t* packed, void* workspace,
            std::size_t workspace_bytes, cudaStream_t stream) {
  packed_bytes(outputs, inputs, bits);  // validates
  const std::int64_t rows = outputs / kTile, columns = inputs / kTile, tiles = rows * columns;
  const auto batch =
      std::min<std::int64_t>(tiles, workspace_bytes / encode_workspace_bytes(bits, 1));
  if (batch == 0) throw std::invalid_argument("STQ encode workspace is smaller than one tile");
  const float inverse = float(1.0 / unit_scale(bits));
  const bool major = order == TileOrder::kOutputMajor;
  auto* words = reinterpret_cast<std::uint32_t*>(packed);
  auto* choices = static_cast<std::uint8_t*>(workspace);
  for (std::int64_t first = 0; first < tiles; first += batch) {
    const auto blocks = unsigned(std::min(batch, tiles - first));
    if (bits == 2) {
      encode_kernel<2><<<blocks, kThreads, 0, stream>>>(weight, stride, rows, columns, first, major,
                                                        inverse, words, choices);
    } else if (bits == 3) {
      encode_kernel<3><<<blocks, kThreads, 0, stream>>>(weight, stride, rows, columns, first, major,
                                                        inverse, words, choices);
    } else {
      encode_kernel<4><<<blocks, kThreads, 0, stream>>>(weight, stride, rows, columns, first, major,
                                                        inverse, words, choices);
    }
    check(cudaGetLastError());
  }
}

void decode_int8(const std::uint8_t* packed, std::int64_t outputs, std::int64_t inputs, int bits,
                 TileOrder order, std::int8_t* codes, cudaStream_t stream) {
  launch_decode(packed, outputs, inputs, bits, order, int8_factor(bits), codes, stream);
}

void decode(const std::uint8_t* packed, std::int64_t outputs, std::int64_t inputs, int bits,
            TileOrder order, float* weight, cudaStream_t stream) {
  launch_decode(packed, outputs, inputs, bits, order, float(unit_scale(bits)), weight, stream);
}

}  // namespace orbitquant::stq::cuda
