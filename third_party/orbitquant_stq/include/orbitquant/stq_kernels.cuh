// CUDA kernels of the STQ encoder and decoder. src/stq_cuda.cu compiles them with nvcc; OrbitQuant's
// Python package compiles the same text at run time with NVRTC, so this file includes nothing else.
#pragma once

#include "orbitquant/stq_format.h"

namespace orbitquant::stq::cuda {

inline constexpr int kThreads = 512;
// Weights on each side of the closing point that pick the window a tile starts and ends with.
inline constexpr int kClosingValues = 64;

__host__ __device__ constexpr int prefixes(Format f) { return 1 << (f.window_bits - f.fresh_bits()); }

// Searches one tile per block. `cost` holds, for every prefix (the bits a window hands on to the
// next one), the distance of the best path into it.
template <int kBits>
struct Search {
  static constexpr Format kFormat = format(kBits);
  static constexpr int kFresh = kFormat.fresh_bits(), kWindow = kFormat.window_bits;
  static constexpr int kPrefixes = 1 << (kWindow - kFresh), kSteps = kFormat.steps();
  static constexpr int kValues = kFormat.values_per_window;

  __device__ static float distance(std::uint32_t window, float x0, float x1) {
    const float d0 = decode_window(kFormat, window, 0) - x0;
    if (kValues == 1) return d0 * d0;
    const float d1 = decode_window(kFormat, window, 1) - x1;
    return d0 * d0 + d1 * d1;
  }

  // Runs `count` steps from `first`; `closing` >= 0 pins the window right before the first step
  // and at the last one. Leaves the windows in `path`, which thread 0 alone writes and reads.
  __device__ static void run(const float* targets, int first, int count, int closing, float* cost,
                             float* next, float* reduce_cost, int* reduce_window,
                             std::uint8_t* choices, std::uint32_t* path) {
    const int thread = threadIdx.x;
    for (int p = thread; p < kPrefixes; p += kThreads) {
      cost[p] = closing < 0 || p == (closing & (kPrefixes - 1)) ? 0.0f : 1e9f;
    }
    __syncthreads();
    for (int k = 0; k + 1 < count; ++k) {
      const float* x = targets + ((first + k) % kSteps) * kValues;
      const float x0 = x[0], x1 = x[kValues - 1];
      for (int p = thread; p < kPrefixes; p += kThreads) {
        float best = 1e30f;
        int choice = 0;
        for (int b = 0; b < (1 << kFresh); ++b) {
          const std::uint32_t window = (std::uint32_t(b) << (kWindow - kFresh)) | p;
          const float total = cost[window >> kFresh] + distance(window, x0, x1);
          if (total < best) {
            best = total;
            choice = b;
          }
        }
        next[p] = best;
        choices[k * kPrefixes + p] = std::uint8_t(choice);
      }
      __syncthreads();
      float* swap = cost;
      cost = next;
      next = swap;
    }
    if (closing < 0) {
      const float* x = targets + ((first + count - 1) % kSteps) * kValues;
      const float x0 = x[0], x1 = x[kValues - 1];
      float best = 1e30f;
      int best_window = 0;
      for (int w = thread; w < (1 << kWindow); w += kThreads) {
        const float total = cost[w >> kFresh] + distance(w, x0, x1);
        if (total < best) {
          best = total;
          best_window = w;
        }
      }
      reduce_cost[thread] = best;
      reduce_window[thread] = best_window;
      __syncthreads();
      if (thread == 0) {
        for (int i = 1; i < kThreads; ++i) {
          if (reduce_cost[i] < best || (reduce_cost[i] == best && reduce_window[i] < best_window)) {
            best = reduce_cost[i];
            best_window = reduce_window[i];
          }
        }
        closing = best_window;
      }
    }
    if (thread == 0) {
      std::uint32_t window = std::uint32_t(closing);
      path[count - 1] = window;
      for (int k = count - 2; k >= 0; --k) {
        const std::uint32_t prefix = window >> kFresh;
        window = (std::uint32_t(choices[k * kPrefixes + prefix]) << (kWindow - kFresh)) | prefix;
        path[k] = window;
      }
    }
    __syncthreads();
  }
};

template <int kBits>
__global__ void encode_kernel(const float* weight, std::int64_t stride, std::int64_t rows,
                              std::int64_t columns, std::int64_t first_tile, bool output_major,
                              float inverse_scale, std::uint32_t* packed, std::uint8_t* choices) {
  using S = Search<kBits>;
  __shared__ float cost[S::kPrefixes], next[S::kPrefixes], targets[kTileValues];
  // The closing reduction reuses `next`, which its pass no longer needs.
  static_assert(S::kPrefixes >= 2 * kThreads);
  __shared__ std::uint32_t path[S::kSteps];
  const std::int64_t tile = first_tile + blockIdx.x;
  const std::int64_t output = tile / columns, input = tile % columns;
  const int thread = threadIdx.x;
  if (thread < kTileValues) {
    targets[thread] = weight[(output * kTile + slot_output(thread)) * stride + input * kTile +
                             slot_input(thread)] *
                      inverse_scale;
  }
  std::uint8_t* tile_choices = choices + std::size_t(blockIdx.x) * S::kSteps * S::kPrefixes;
  constexpr int kMargin = kClosingValues / S::kValues;
  // 2 * kMargin - 1 buffer swaps leave the last costs in `next`, so the reduction takes `cost`.
  static_assert((2 * kMargin - 1) % 2 == 1);
  S::run(targets, S::kSteps - kMargin, 2 * kMargin, -1, cost, next, cost,
         reinterpret_cast<int*>(cost + kThreads), tile_choices, path);
  const int closing = int(path[kMargin - 1]);
  __syncthreads();
  S::run(targets, 0, S::kSteps, closing, cost, next, nullptr, nullptr, tile_choices, path);
  constexpr int kWords = S::kFormat.tile_words();
  if (thread < kWords) {
    // Bit `at` of the stream is bit (at % kFresh) of step at / kFresh, oldest first.
    std::uint32_t word = 0;
    for (int bit = 0; bit < 32; ++bit) {
      const int at = 32 * thread + bit;
      word = (word << 1) | ((path[at / S::kFresh] >> (S::kFresh - 1 - at % S::kFresh)) & 1u);
    }
    const std::int64_t index = output_major ? tile : input * rows + output;
    packed[index * kWords + thread] = word;
  }
}

// Each thread writes four consecutive inputs of one output.
template <int kBits, typename Value>
__global__ void decode_kernel(const std::uint32_t* packed, std::int64_t rows, std::int64_t columns,
                              bool output_major, float factor, Value* target) {
  constexpr Format f = format(kBits);
  const std::int64_t groups = columns * (kTile / 4);
  const std::int64_t at = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (at >= rows * kTile * groups) return;
  const std::int64_t output = at / groups, input = (at % groups) * 4;
  const std::int64_t row = output / kTile, column = input / kTile;
  const std::uint32_t* words =
      packed + (output_major ? row * columns + column : column * rows + row) * f.tile_words();
  Value values[4];
  std::uint32_t window = 0;
  for (int i = 0; i < 4; ++i) {
    const int slot = weight_slot(int(output % kTile), int(input % kTile) + i);
    if (f.values_per_window == 1 || i % 2 == 0) {
      window = read_window(words, f, slot / f.values_per_window);
    }
    const float value = decode_window(f, window, slot % f.values_per_window) * factor;
    if constexpr (sizeof(Value) == 1) {
      values[i] = Value(__float2int_rn(value));
    } else {
      values[i] = value;
    }
  }
  if constexpr (sizeof(Value) == 1) {
    std::uint32_t word = 0;
    for (int i = 0; i < 4; ++i) word |= std::uint32_t(std::uint8_t(values[i])) << (8 * i);
    reinterpret_cast<std::uint32_t*>(target)[at] = word;
  } else {
    *reinterpret_cast<float4*>(target + 4 * at) =
        make_float4(values[0], values[1], values[2], values[3]);
  }
}

}  // namespace orbitquant::stq::cuda
