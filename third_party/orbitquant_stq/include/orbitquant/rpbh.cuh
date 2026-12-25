// CUDA kernels of the RPBH rotation (random permutation, random signs, block Hadamard transform)
// and of the activations that OrbitQuant quantizes in the rotated basis.
//
// A CUDA block rotates `part` columns of one row in shared memory: rotation_shared_bytes(part) of
// it. That is the whole row where it fits. Then there may also be room for the row in its own type,
// and the kernel runs faster with `copy`.
#pragma once

#include "orbitquant/kernel_values.cuh"

namespace orbitquant::stq::cuda {

inline constexpr int kRotationThreads = 256;
inline constexpr int kMaxLevels = 64;

// One RPBH rotation: column i of the output of a block starts from signs[i] * x[permutation[i]].
struct Rotation {
  const int* permutation;       // [dim]
  const signed char* signs;     // [dim], 1 or -1
  int dim;                      // a multiple of the block and of 8
  int part;                     // dim, or fewer columns: a multiple of the block and of 8
  int stages;                   // log2 of the block
  float normalization;          // 1 / sqrt(block)
};

// The columns from `first` on that one CUDA block makes.
__device__ __forceinline__ Rotation part_from(const Rotation& r, int first) {
  const int left = r.dim - first, columns = left < r.part ? left : r.part;
  return Rotation{r.permutation + first, r.signs + first, columns, columns, r.stages,
                  r.normalization};
}

// Lloyd-Max codebook of the activations as INT8 codes; no codebook means one absmax scale per row.
struct ActivationCodebook {
  const float* boundaries;     // [levels - 1], ascending
  const signed char* codes;    // [levels]
  int levels;                  // a power of two up to kMaxLevels, or 0
  float eps;
};

ORBITQUANT_STQ_HD constexpr std::size_t rotation_shared_bytes(std::int64_t dim) {
  return std::size_t(dim) * 4 + kRotationThreads * 4;
}

// Where the copy of a row starts.
__device__ __forceinline__ uint2* row_copy(float* shared, int dim) {
  return reinterpret_cast<uint2*>(shared + dim + kRotationThreads);
}

// log2(kRadix) stages of the transform for values in registers. The stages run from narrow to wide,
// so the result has the bits of a transform that runs them one by one.
template <int kRadix>
__device__ __forceinline__ void butterflies(float (&v)[kRadix]) {
#pragma unroll
  for (int width = 1; width < kRadix; width *= 2) {
#pragma unroll
    for (int i = 0; i < kRadix; ++i) {
      if (i & width) continue;
      const float left = v[i], right = v[i + width];
      v[i] = left + right;
      v[i + width] = left - right;
    }
  }
}

template <int kRadix>
__device__ __forceinline__ void transform_pass(float* values, int dim, int stage) {
  const int distance = 1 << stage;
  for (int unit = threadIdx.x; unit < dim / kRadix; unit += kRotationThreads) {
    const int first = (unit >> stage) * (distance * kRadix) + (unit & (distance - 1));
    float v[kRadix];
#pragma unroll
    for (int i = 0; i < kRadix; ++i) v[i] = values[first + i * distance];
    butterflies(v);
#pragma unroll
    for (int i = 0; i < kRadix; ++i) values[first + i * distance] = v[i];
  }
  __syncthreads();
}

// Leaves the transform of a row, without its normalization, in `values`. Returns this thread's
// share of the squared norm of the row. `copy` is room for the row in its own type, or null: the
// permuted reads are faster from shared memory.
__device__ __forceinline__ float rotate_row(const Rotation& r, const void* x, ValueType type,
                                            std::size_t row_start, float* values, uint2* copy) {
  if (copy != nullptr) {
    const int width = value_bytes(type);
    const auto* row =
        reinterpret_cast<const uint2*>(static_cast<const char*>(x) + row_start * width);
    for (int at = threadIdx.x; at < r.dim * width / 8; at += kRotationThreads) copy[at] = row[at];
    __syncthreads();
    x = copy;
    row_start = 0;
  }
  float squares = 0.0f;
  // The first stages run on the way into shared memory.
  const int first_stages = r.stages < 3 ? 0 : 3;
  for (int unit = threadIdx.x; unit < r.dim / 8; unit += kRotationThreads) {
    float v[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int at = unit * 8 + i;
      v[i] = load(x, type, row_start + r.permutation[at]) * float(r.signs[at]);
      squares = __fmaf_rn(v[i], v[i], squares);
    }
    if (first_stages == 3) butterflies(v);
#pragma unroll
    for (int i = 0; i < 8; ++i) values[unit * 8 + i] = v[i];
  }
  __syncthreads();
  int stage = first_stages;
  for (; stage + 3 <= r.stages; stage += 3) transform_pass<8>(values, r.dim, stage);
  if (r.stages - stage == 2) transform_pass<4>(values, r.dim, stage);
  if (r.stages - stage == 1) transform_pass<2>(values, r.dim, stage);
  return squares;
}

// Combines one value of every thread; all threads get the result.
template <typename Combine>
__device__ __forceinline__ float reduce(float value, float* scratch, Combine combine) {
#pragma unroll
  for (int step = 16; step > 0; step /= 2) {
    value = combine(value, __shfl_xor_sync(0xffffffffu, value, step));
  }
  if (threadIdx.x % 32 == 0) scratch[threadIdx.x / 32] = value;
  __syncthreads();
  value = scratch[0];
#pragma unroll
  for (int w = 1; w < kRotationThreads / 32; ++w) value = combine(value, scratch[w]);
  __syncthreads();
  return value;
}

// x [rows, dim] times the rotation, in the type of x. The grid is [rows, parts].
__global__ void rotate_kernel(const void* __restrict__ x, void* __restrict__ out, ValueType type,
                              Rotation whole, bool copy) {
  extern __shared__ __align__(16) float shared[];
  const int first = blockIdx.y * whole.part;
  const Rotation rotation = part_from(whole, first);
  const std::size_t row = std::size_t(blockIdx.x) * whole.dim;
  rotate_row(rotation, x, type, row, shared, copy ? row_copy(shared, rotation.dim) : nullptr);
  for (int at = threadIdx.x; at < rotation.dim; at += kRotationThreads) {
    store(out, type, row + first + at, shared[at] * rotation.normalization);
  }
}

// Largest value of a rotated row or part of a row; all threads get it.
__device__ __forceinline__ float find_peak(const Rotation& rotation, const float* values,
                                           float* scratch) {
  float peak = 0.0f;
  for (int at = threadIdx.x; at < rotation.dim; at += kRotationThreads) {
    peak = fmaxf(peak, fabsf(values[at] * rotation.normalization));
  }
  return reduce(peak, scratch, [](float a, float b) { return fmaxf(a, b); });
}

__device__ __forceinline__ float absmax_scale(float peak) {
  return __fdiv_rn(fmaxf(peak, 1e-12f), 127.0f);
}

// The scales of rows that do not fit into shared memory, with the bits that quantize_kernel finds
// for a whole row. norm_kernel: one CUDA block per row.
__global__ void norm_kernel(const void* __restrict__ x, ValueType type, Rotation rotation,
                            float* __restrict__ scales) {
  __shared__ float scratch[kRotationThreads / 32];
  const std::size_t row = std::size_t(blockIdx.x) * rotation.dim;
  float squares = 0.0f;
  for (int unit = threadIdx.x; unit < rotation.dim / 8; unit += kRotationThreads) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float value = load(x, type, row + rotation.permutation[unit * 8 + i]);
      squares = __fmaf_rn(value, value, squares);
    }
  }
  squares = reduce(squares, scratch, [](float a, float b) { return a + b; });
  if (threadIdx.x == 0) scales[blockIdx.x] = __fsqrt_rn(squares);
}

// The largest value of every row, in memory that starts as zeros. The grid is [rows, parts].
// Positive floats have the order of their bits.
__global__ void peak_kernel(const void* __restrict__ x, ValueType type, Rotation whole,
                            float* __restrict__ peaks) {
  extern __shared__ __align__(16) float shared[];
  const Rotation rotation = part_from(whole, blockIdx.y * whole.part);
  rotate_row(rotation, x, type, std::size_t(blockIdx.x) * whole.dim, shared, nullptr);
  const float peak = find_peak(rotation, shared, shared + rotation.dim);
  if (threadIdx.x == 0) {
    atomicMax(reinterpret_cast<unsigned*>(peaks) + blockIdx.x, __float_as_uint(peak));
  }
}

__global__ void peak_scale_kernel(float* scales, int rows) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row < rows) scales[row] = absmax_scale(scales[row]);
}

// Rotates the rows of x and quantizes them to INT8. With a codebook `scales` gets the norm of every
// row and the codes are those of the normalized row; without one it gets max|row| / 127. The grid is
// [rows, parts]; with more than one part `scales` must hold these values already.
__global__ void quantize_kernel(const void* __restrict__ x, ValueType type, Rotation whole,
                                ActivationCodebook codebook, std::uint32_t* __restrict__ out,
                                float* __restrict__ scales, bool copy) {
  extern __shared__ __align__(16) float shared[];
  __shared__ float boundaries[kMaxLevels];
  __shared__ signed char codes[kMaxLevels];
  const int first = blockIdx.y * whole.part;
  const Rotation rotation = part_from(whole, first);
  const std::size_t row_start = std::size_t(blockIdx.x) * whole.dim;
  float* scratch = shared + rotation.dim;
  const int thread = threadIdx.x, levels = codebook.levels;
  if (thread < levels) {
    codes[thread] = codebook.codes[thread];
    if (thread + 1 < levels) boundaries[thread] = codebook.boundaries[thread];
  }
  const float squares = rotate_row(rotation, x, type, row_start, shared,
                                   copy ? row_copy(shared, rotation.dim) : nullptr);
  float scale;
  if (whole.part < whole.dim) {
    scale = scales[blockIdx.x];
  } else {
    scale = levels > 0
                ? __fsqrt_rn(reduce(squares, scratch, [](float a, float b) { return a + b; }))
                : absmax_scale(find_peak(rotation, shared, scratch));
    if (thread == 0) scales[blockIdx.x] = scale;
  }
  const float factor = levels > 0 ? rotation.normalization / (scale + codebook.eps) : 0.0f;
  std::uint32_t* row = out + (row_start + first) / 4;
  for (int word = thread; word < rotation.dim / 4; word += kRotationThreads) {
    std::uint32_t value = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      int code;
      if (levels > 0) {
        const float at = shared[word * 4 + i] * factor;
        int index = 0;
        for (int step = levels / 2; step > 0; step /= 2) {
          if (at > boundaries[index + step - 1]) index += step;
        }
        code = codes[index];
      } else {
        const float at = rintf(__fdiv_rn(shared[word * 4 + i] * rotation.normalization, scale));
        code = int(fminf(fmaxf(at, -127.0f), 127.0f));
      }
      value |= std::uint32_t(code & 255) << (8 * i);
    }
    row[word] = value;
  }
}

}  // namespace orbitquant::stq::cuda
