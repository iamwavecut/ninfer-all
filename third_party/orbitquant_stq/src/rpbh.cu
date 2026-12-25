#include "orbitquant/rpbh_cuda.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "orbitquant/rpbh.cuh"

namespace orbitquant::stq::cuda {
namespace {

void check(cudaError_t status) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string("RPBH rotation: ") + cudaGetErrorString(status));
  }
}

// Shared memory that the quantize kernels declare themselves.
constexpr std::size_t kStaticBytes = kMaxLevels * 5;

std::size_t shared_limit() {
  int device = 0, limit = 0;
  check(cudaGetDevice(&device));
  check(cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
  return std::size_t(limit) - kStaticBytes;
}

// Columns of a row that a CUDA block rotates: all of them, or as many whole Hadamard blocks as fit
// into the shared memory. 0 if there is no room for one.
std::int64_t part_columns(std::int64_t dim, std::int64_t block) {
  const std::int64_t unit = std::max<std::int64_t>(block, 8);
  std::int64_t part = dim;
  if (rotation_shared_bytes(part) > shared_limit()) {
    const std::size_t overhead = rotation_shared_bytes(0);
    part = std::int64_t((shared_limit() - overhead) / sizeof(float)) / unit * unit;
  }
  return part;
}

bool valid_block(std::int64_t dim, std::int64_t block) {
  return dim > 0 && dim % 8 == 0 && block > 0 && (block & (block - 1)) == 0 && dim % block == 0;
}

Rotation view(const RotationTables& r) {
  if (!valid_block(r.dim, r.block)) {
    throw std::invalid_argument("an RPBH block is a power of two that divides the dimension");
  }
  int stages = 0;
  while ((std::int64_t(1) << stages) < r.block) ++stages;
  const std::int64_t part = part_columns(r.dim, r.block);
  if (part == 0) {
    throw std::runtime_error("RPBH rotation: a Hadamard block does not fit into shared memory");
  }
  return Rotation{r.permutation, reinterpret_cast<const signed char*>(r.signs), int(r.dim),
                  int(part),     stages, float(1.0 / std::sqrt(double(r.block)))};
}

// A kernel has to ask for more than 48 KiB of shared memory. The request is always the same, because
// another thread may be between its own request and its launch.
template <typename Kernel>
void reserve(Kernel* kernel, std::size_t bytes) {
  if (bytes + kStaticBytes > 48 * 1024) {
    check(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                               int(shared_limit())));
  }
}

dim3 row_parts(std::int64_t rows, const Rotation& r) {
  return dim3(unsigned(rows), unsigned((r.dim + r.part - 1) / r.part));
}

bool is_aligned(const void* data, std::uintptr_t bytes) {
  return reinterpret_cast<std::uintptr_t>(data) % bytes == 0;
}

// Values per cell for the kernels that hold a row in registers, or 0 if they cannot take it.
int register_cell(const void* x, std::int64_t rows, const Rotation& r) {
  if (r.stages > kRegisterStages || !is_aligned(x, 16) || !is_aligned(r.permutation, 16) ||
      !is_aligned(r.signs, 8)) {
    return 0;
  }
  // The crossover of the RTX 4060 Ti.
  int cell = rows <= 64 && r.dim < 4096 ? 1 : 2;
  while (cell <= 4 && register_threads(r.dim, cell) > max_register_threads(cell)) cell *= 2;
  return cell <= 4 && register_shared_bytes(r.dim, cell) <= shared_limit() ? cell : 0;
}

// Calls `function` with the values per cell as a constant.
template <typename Function>
void dispatch_cell(int cell, Function&& function) {
  if (cell == 1) {
    function(std::integral_constant<int, 1>{});
  } else if (cell == 2) {
    function(std::integral_constant<int, 2>{});
  } else {
    function(std::integral_constant<int, 4>{});
  }
}

}  // namespace

bool rotation_supported(std::int64_t dim, std::int64_t block) {
  if (block == 0) block = dim & -dim;
  return valid_block(dim, block) && part_columns(dim, block) > 0;
}

void rotate(const void* x, ValueType type, std::int64_t rows, const RotationTables& rotation,
            void* out, cudaStream_t stream) {
  if (rows <= 0) return;
  const Rotation r = view(rotation);
  if (const int cell = register_cell(x, rows, r)) {
    dispatch_cell(cell, [&](auto constant) {
      constexpr int kCell = decltype(constant)::value;
      const auto threads = unsigned(register_threads(r.dim, kCell));
      const std::size_t bytes = register_shared_bytes(r.dim, kCell);
      reserve(register_rotate_kernel<kCell>, bytes);
      register_rotate_kernel<kCell><<<unsigned(rows), threads, bytes, stream>>>(x, out, type, r);
    });
  } else {
    const std::size_t bytes = rotation_shared_bytes(r.part);
    reserve(rotate_kernel, bytes);
    rotate_kernel<<<row_parts(rows, r), kRotationThreads, bytes, stream>>>(x, out, type, r);
  }
  check(cudaGetLastError());
}

void quantize_activations(const void* x, ValueType type, std::int64_t rows,
                          const RotationTables& rotation, const ActivationTables* codebook,
                          std::int8_t* codes, float* scales, cudaStream_t stream) {
  if (rows <= 0) return;
  const Rotation r = view(rotation);
  ActivationCodebook table{nullptr, nullptr, 0, 0.0f};
  if (codebook != nullptr) {
    const int levels = codebook->levels;
    if (levels < 2 || levels > kMaxLevels || (levels & (levels - 1)) != 0) {
      throw std::invalid_argument("an activation codebook has 2 to 64 levels, a power of two");
    }
    table = ActivationCodebook{codebook->boundaries,
                               reinterpret_cast<const signed char*>(codebook->codes), levels,
                               codebook->eps};
  }
  auto* words = reinterpret_cast<std::uint32_t*>(codes);
  if (const int cell = register_cell(x, rows, r)) {
    dispatch_cell(cell, [&](auto constant) {
      constexpr int kCell = decltype(constant)::value;
      const auto threads = unsigned(register_threads(r.dim, kCell));
      const std::size_t bytes = register_shared_bytes(r.dim, kCell);
      const auto launch = [&](auto* kernel) {
        reserve(kernel, bytes);
        kernel<<<unsigned(rows), threads, bytes, stream>>>(x, type, r, table, words, scales);
      };
      if (codebook != nullptr) {
        launch(register_quantize_kernel<kCell, true>);
      } else {
        launch(register_quantize_kernel<kCell, false>);
      }
    });
    check(cudaGetLastError());
    return;
  }
  const std::size_t bytes = rotation_shared_bytes(r.part);
  if (r.part < r.dim) {
    // The parts of a row need its scale before they can write their codes.
    if (codebook != nullptr) {
      norm_kernel<<<unsigned(rows), kRotationThreads, 0, stream>>>(x, type, r, scales);
    } else {
      check(cudaMemsetAsync(scales, 0, std::size_t(rows) * sizeof(float), stream));
      reserve(peak_kernel, bytes);
      peak_kernel<<<row_parts(rows, r), kRotationThreads, bytes, stream>>>(x, type, r, scales);
      peak_scale_kernel<<<unsigned((rows + 255) / 256), 256, 0, stream>>>(scales, int(rows));
    }
  }
  reserve(quantize_kernel, bytes);
  quantize_kernel<<<row_parts(rows, r), kRotationThreads, bytes, stream>>>(x, type, r, table, words,
                                                                           scales);
  check(cudaGetLastError());
}

}  // namespace orbitquant::stq::cuda
