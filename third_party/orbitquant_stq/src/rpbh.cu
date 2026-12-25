#include "orbitquant/rpbh_cuda.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include "orbitquant/rpbh.cuh"

namespace orbitquant::stq::cuda {
namespace {

void check(cudaError_t status) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string("RPBH rotation: ") + cudaGetErrorString(status));
  }
}

// Shared memory that quantize_kernel declares itself.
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

struct SharedMemory {
  std::size_t bytes;
  bool copy;  // whether there is room for the row in its own type
};

template <typename Kernel>
SharedMemory reserve(Kernel* kernel, const void* x, ValueType type, const Rotation& r) {
  const std::size_t limit = shared_limit();
  SharedMemory memory{rotation_shared_bytes(r.part), false};
  const std::size_t with_copy = memory.bytes + std::size_t(r.dim) * value_bytes(type);
  // The copy reads 8 bytes at a time.
  if (r.part == r.dim && with_copy <= limit && reinterpret_cast<std::uintptr_t>(x) % 8 == 0) {
    memory = {with_copy, true};
  }
  // A kernel has to ask for more than 48 KiB. The limit is always the same, because another thread
  // may be between its own request and its launch.
  if (memory.bytes + kStaticBytes > 48 * 1024) {
    check(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(limit)));
  }
  return memory;
}

dim3 row_parts(std::int64_t rows, const Rotation& r) {
  return dim3(unsigned(rows), unsigned((r.dim + r.part - 1) / r.part));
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
  const SharedMemory memory = reserve(rotate_kernel, x, type, r);
  rotate_kernel<<<row_parts(rows, r), kRotationThreads, memory.bytes, stream>>>(x, out, type, r,
                                                                               memory.copy);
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
  if (r.part < r.dim) {
    // The parts of a row need its scale before they can write their codes.
    if (codebook != nullptr) {
      norm_kernel<<<unsigned(rows), kRotationThreads, 0, stream>>>(x, type, r, scales);
    } else {
      check(cudaMemsetAsync(scales, 0, std::size_t(rows) * sizeof(float), stream));
      const SharedMemory memory = reserve(peak_kernel, x, type, r);
      peak_kernel<<<row_parts(rows, r), kRotationThreads, memory.bytes, stream>>>(x, type, r,
                                                                                 scales);
      peak_scale_kernel<<<unsigned((rows + 255) / 256), 256, 0, stream>>>(scales, int(rows));
    }
  }
  const SharedMemory memory = reserve(quantize_kernel, x, type, r);
  quantize_kernel<<<row_parts(rows, r), kRotationThreads, memory.bytes, stream>>>(
      x, type, r, table, reinterpret_cast<std::uint32_t*>(codes), scales, memory.copy);
  check(cudaGetLastError());
}

}  // namespace orbitquant::stq::cuda
