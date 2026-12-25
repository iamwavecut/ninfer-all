// CUDA kernels of the product of INT8 activations and STQ weight tiles, which they decode in
// registers (see stq_tile.cuh). The kernels with tensor cores need compute capability 8.0 (Ampere).
// Like every kernel header of this library the file includes no system header, so that NVRTC
// compiles it too.
//
// Activations are blocks of 8 rows and 64 inputs: interleave_kernel writes the 512 bytes of a block
// in the order in which the 32 lanes of a warp read them.
#pragma once

#include "orbitquant/kernel_values.cuh"
#include "orbitquant/stq_format.h"
#include "orbitquant/stq_tile.cuh"

namespace orbitquant::stq::cuda {

inline constexpr int kOctet = 8;       // rows of one tensor core operand
inline constexpr int kGroupTiles = 4;  // tiles along the inputs of one activation block

__device__ __forceinline__ std::uint32_t part_of(uint4 values, int i) {
  return i == 0 ? values.x : i == 1 ? values.y : i == 2 ? values.z : values.w;
}

// Each block writes one activation block. Rows and inputs past the end are zero.
__global__ void interleave_kernel(const std::uint8_t* __restrict__ x,
                                  std::uint32_t* __restrict__ out, int rows, int inputs,
                                  int groups) {
  const int lane = threadIdx.x % 32, word = threadIdx.x / 32;
  const int block = blockIdx.x, octet = block / groups, group = block % groups;
  const int row = octet * kOctet + lane / 4;
  const int input = (group * kGroupTiles + word) * kTile + lane % 4 * 2;
  std::uint32_t value = 0;
  if (row < rows && input < inputs) {
    const auto* at = reinterpret_cast<const unsigned short*>(x + std::size_t(row) * inputs + input);
    value = std::uint32_t(at[0]) | std::uint32_t(at[4]) << 16;
  }
  out[std::size_t(block) * 32 * kGroupTiles + lane * kGroupTiles + word] = value;
}

// How a product scales its sums: out = sum * x_scales[row] * output_scales[output] * scale + bias.
struct Epilogue {
  void* out;  // [rows, outputs]
  const float* x_scales;  // [rows]
  const void* output_scales;  // [outputs]
  const void* bias;  // [outputs] of the type of `out`, or null
  ValueType type, output_scales_type;
  float scale;
  int rows, outputs;

  __device__ __forceinline__ void operator()(int row, int output, int sum) const {
    if (row >= rows) return;
    const float output_scale = load(output_scales, output_scales_type, output);
    const float scaled = __fmul_rn(__fmul_rn(float(sum), x_scales[row]), output_scale);
    const float value =
        bias ? __fmaf_rn(scaled, scale, load(bias, type, output)) : __fmul_rn(scaled, scale);
    store(out, type, std::size_t(row) * outputs + output, value);
  }
};

// Where the tile of an output band and an input column starts, in 32-bit words.
struct Tiles {
  const std::uint32_t* packed;
  std::int64_t band_words, column_words;
  int bands, columns;

  __device__ __forceinline__ const std::uint32_t* at(int band, int column) const {
    return packed + band * band_words + column * column_words;
  }
};

// The sums of a tile and an octet that a lane holds: value i is output lane / 4 + 8 * (i / 2) for
// row lane % 4 * 2 + i % 2.
__device__ __forceinline__ void finish_sum(const Epilogue& epilogue, int first_row, int band,
                                           int lane, int i, int sum) {
  epilogue(first_row + lane % 4 * 2 + i % 2, band * kTile + lane / 4 + i / 2 * 8, sum);
}

// The product for a few rows, on any GPU: x holds the codes [rows][inputs] themselves. A block
// computes one band of 16 outputs for kRows rows; its warps share the tiles.
template <int kBits, int kRows>
__global__ void few_rows_kernel(const std::uint32_t* __restrict__ x, Tiles tiles,
                                Epilogue epilogue) {
  constexpr int kWarps = 8;
  __shared__ int partial[kWarps][kRows][2][8];
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, pair = lane % 4;
  const int band = blockIdx.y, first_row = blockIdx.x * kRows;
  const LaneWindow<kBits> window(lane);
  const std::uint32_t* inputs = x + std::size_t(first_row) * tiles.columns * 4 + pair / 2;
  const std::uint32_t halves = pair % 2 ? 0x7632u : 0x5410u;
  int sums[kRows][2] = {};
  for (int t = warp; t < tiles.columns; t += kWarps) {
    const uint2 codes = window.codes(tiles.at(band, t));
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
      if (first_row + r < epilogue.rows) {
        const std::uint32_t* at = inputs + (std::size_t(r) * tiles.columns + t) * 4;
        const int values = int(__byte_perm(at[0], at[2], halves));
        sums[r][0] = dot4(values, int(codes.x), sums[r][0]);
        sums[r][1] = dot4(values, int(codes.y), sums[r][1]);
      }
    }
  }
#pragma unroll
  for (int r = 0; r < kRows; ++r) {
#pragma unroll
    for (int half = 0; half < 2; ++half) {
#pragma unroll
      for (int step = 1; step <= 2; step *= 2) {
        sums[r][half] += __shfl_xor_sync(0xffffffffu, sums[r][half], step);
      }
      if (pair == 0) partial[warp][r][half][lane / 4] = sums[r][half];
    }
  }
  __syncthreads();
  const int at = threadIdx.x;
  if (at >= kRows * kTile) return;
  int sum = 0;
#pragma unroll
  for (int w = 0; w < kWarps; ++w) sum += partial[w][at / kTile][at % kTile / 8][at % 8];
  epilogue(first_row + at / kTile, band * kTile + at % kTile, sum);
}

// The product for up to kOctets * 8 rows from `first_row`. A block computes two bands of 16
// outputs, each with two warps that share the inputs.
template <int kBits, int kOctets>
__global__ void product_kernel(const uint4* __restrict__ x, Tiles tiles, int first_row,
                               Epilogue epilogue) {
  constexpr int kBands = 2, kParts = 2;
  __shared__ int partial[kBands][kParts][kOctets][4][32];
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, part = warp % kParts;
  const int band = blockIdx.x * kBands + warp / kParts;
  const LaneWindow<kBits> window(lane);
  const int groups = (tiles.columns + kGroupTiles - 1) / kGroupTiles;
  const uint4* inputs = x + std::size_t(first_row / kOctet) * groups * 32 + lane;
  const int octets = (epilogue.rows - first_row + kOctet - 1) / kOctet;
  int sums[kOctets][4] = {};
  for (int g = part; g < groups && band < tiles.bands; g += kParts) {
    uint4 values[kOctets];
#pragma unroll
    for (int o = 0; o < kOctets; ++o) {
      values[o] = o < octets ? inputs[(std::size_t(o) * groups + g) * 32] : uint4{};
    }
#pragma unroll
    for (int i = 0; i < kGroupTiles; ++i) {
      if (g * kGroupTiles + i >= tiles.columns) break;
      const uint2 codes = window.codes(tiles.at(band, g * kGroupTiles + i));
#pragma unroll
      for (int o = 0; o < kOctets; ++o) {
        multiply_tile(sums[o], codes.x, codes.y, part_of(values[o], i));
      }
    }
  }
#pragma unroll
  for (int i = 0; i < kOctets * 4; ++i) {
    partial[warp / kParts][part][i / 4][i % 4][lane] = sums[i / 4][i % 4];
  }
  __syncthreads();
  if (band >= tiles.bands) return;
#pragma unroll
  for (int i = 0; i < kOctets * 4; ++i) {
    if (i % kParts != part) continue;
    int sum = 0;
#pragma unroll
    for (int p = 0; p < kParts; ++p) sum += partial[warp / kParts][p][i / 4][i % 4][lane];
    finish_sum(epilogue, first_row + i / 4 * kOctet, band, lane, i % 4, sum);
  }
}

__device__ __forceinline__ void copy_async(uint4* to, const uint4* from) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
               :
               : "r"(std::uint32_t(__cvta_generic_to_shared(to))), "l"(from));
#endif
}
__device__ __forceinline__ void commit_copies() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;");
#endif
}
__device__ __forceinline__ void wait_for_copies() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group 0;");
#endif
}

// The product for many rows. A block computes kRowWarps * 64 rows of 64 outputs. While it
// multiplies one chunk of 64 inputs it decodes the tiles of the next one, once for all of its rows,
// and copies the packed tiles of the one after into shared memory.
// The launch bounds keep a thread within 128 registers, so that a multiprocessor holds 16 warps.
template <int kBits, int kRowWarps>
__global__ void __launch_bounds__(kRowWarps * 64, 8 / kRowWarps) staged_product_kernel(
    const uint4* __restrict__ x, Tiles tiles, int first_row, Epilogue epilogue) {
  constexpr int kBandWarps = 2, kWarps = kRowWarps * kBandWarps, kOctets = 8, kWarpBands = 2;
  constexpr int kBands = kBandWarps * kWarpBands, kUnits = format(kBits).tile_words() / 4;
  constexpr int kRowOctets = kRowWarps * kOctets;
  __shared__ uint4 raw[2][kBands][kGroupTiles][kUnits];
  __shared__ uint4 inputs[2][kRowOctets][32];
  __shared__ uint2 codes[2][kBands][kGroupTiles][32];
  const int thread = threadIdx.x, lane = thread % 32, warp = thread / 32;
  const int row_warp = warp % kRowWarps, band_warp = warp / kRowWarps;
  const int row = first_row + blockIdx.x * kRowOctets * kOctet, band = blockIdx.y * kBands;
  const int chunks = (tiles.columns + kGroupTiles - 1) / kGroupTiles;
  const int octets = (epilogue.rows + kOctet - 1) / kOctet;
  const LaneWindow<kBits> window(lane);
  const auto fetch_tiles = [&](int chunk) {
    for (int at = thread; at < kBands * kGroupTiles * kUnits; at += kWarps * 32) {
      const int b = at / kUnits / kGroupTiles, i = at / kUnits % kGroupTiles, unit = at % kUnits;
      const int column = chunk * kGroupTiles + i;
      if (band + b < tiles.bands && column < tiles.columns) {
        copy_async(&raw[chunk % 2][b][i][unit],
                   reinterpret_cast<const uint4*>(tiles.at(band + b, column)) + unit);
      }
    }
  };
  const auto fetch_inputs = [&](int chunk) {
    if (chunk >= chunks) return;
    for (int at = thread; at < kRowOctets * 32; at += kWarps * 32) {
      const int octet = row / kOctet + at / 32;
      if (octet < octets) {
        copy_async(&inputs[chunk % 2][at / 32][lane],
                   x + (std::size_t(octet) * chunks + chunk) * 32 + lane);
      }
    }
  };
  const auto decode = [&](int chunk) {
#pragma unroll
    for (int at = warp; at < kBands * kGroupTiles; at += kWarps) {
      const int b = at / kGroupTiles, i = at % kGroupTiles;
      codes[chunk % 2][b][i][lane] =
          window.codes(reinterpret_cast<const std::uint32_t*>(raw[chunk % 2][b][i]));
    }
  };
  fetch_tiles(0);
  commit_copies();
  wait_for_copies();
  __syncthreads();
  decode(0);
  fetch_tiles(1);
  fetch_inputs(0);
  commit_copies();
  int sums[kWarpBands][kOctets][4] = {};
  for (int chunk = 0; chunk < chunks; ++chunk) {
    wait_for_copies();
    __syncthreads();
    fetch_tiles(chunk + 2);
    fetch_inputs(chunk + 1);
    commit_copies();
    decode(chunk + 1);
#pragma unroll
    for (int i = 0; i < kGroupTiles; i += 2) {
      uint2 values[kOctets];
#pragma unroll
      for (int o = 0; o < kOctets; ++o) {
        values[o] = reinterpret_cast<const uint2*>(
            &inputs[chunk % 2][row_warp * kOctets + o][lane])[i / 2];
      }
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        if (chunk * kGroupTiles + i + half >= tiles.columns) break;
#pragma unroll
        for (int b = 0; b < kWarpBands; ++b) {
          const uint2 pair = codes[chunk % 2][band_warp * kWarpBands + b][i + half][lane];
#pragma unroll
          for (int o = 0; o < kOctets; ++o) {
            multiply_tile(sums[b][o], pair.x, pair.y, half == 0 ? values[o].x : values[o].y);
          }
        }
      }
    }
  }
  // The sums pass through shared memory: stores straight from the registers would be unrolled, and
  // need more registers than the products.
  __syncthreads();
  int(*own)[32] = reinterpret_cast<int(*)[32]>(&inputs[0][0][0]) + warp * kOctets * 4;
  static_assert(sizeof(inputs) >= sizeof(int) * 32 * kOctets * 4 * kWarps);
#pragma unroll
  for (int b = 0; b < kWarpBands; ++b) {
    const int at = band + band_warp * kWarpBands + b;
#pragma unroll
    for (int i = 0; i < kOctets * 4; ++i) own[i][lane] = sums[b][i / 4][i % 4];
#pragma unroll 1
    for (int i = 0; i < kOctets * 4 && at < tiles.bands; ++i) {
      finish_sum(epilogue, row + (row_warp * kOctets + i / 4) * kOctet, at, lane, i % 4,
                 own[i][lane]);
    }
  }
}

}  // namespace orbitquant::stq::cuda
