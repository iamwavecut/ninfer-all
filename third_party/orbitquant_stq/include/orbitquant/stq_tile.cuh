// Device functions that decode an STQ tile in registers and multiply it by INT8 activations. A
// tile holds its weights in the order in which a tensor core reads a 16x16 operand, so a kernel
// stores no dense weight. The file defines no kernel: any number of .cu files of a program can
// include it, and NVRTC compiles it too.
#pragma once

#include "orbitquant/stq_format.h"

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 600
#error "STQ tiles need compute capability 6.0: set CMAKE_CUDA_ARCHITECTURES to 60 or newer"
#endif

namespace orbitquant::stq::cuda {

// round(4096 * int8_factor * (binary16 sum of the halves)) of two hashes, as the low bytes of the
// halves of the result. 1536 + n has the integer n in the low bits of its mantissa. The factors are
// binary16 numbers whose product gives the codes of decode_window for every window.
template <int kBits>
__device__ __forceinline__ std::uint32_t two_codes(std::uint32_t first, std::uint32_t second) {
  constexpr std::uint32_t kFirst = kBits == 2 ? 0x768C768Cu : 0x78007800u;   // 26816, 32768
  constexpr std::uint32_t kSecond = kBits == 2 ? 0x471C471Cu : 0x44004400u;  // 7.109375, 4
  constexpr std::uint32_t kRound = 0x66006600u;                              // 1536
  std::uint32_t value;
  asm("add.rn.f16x2 %0, %1, %2;"
      : "=r"(value)
      : "r"(__byte_perm(first, second, 0x5410)), "r"(__byte_perm(first, second, 0x7632)));
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(value) : "r"(value), "r"(kFirst));
  asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(value) : "r"(value), "r"(kSecond), "r"(kRound));
  return value;
}

// INT8 codes of four consecutive slots. `high` and `low` hold 64 bits of the stream that start with
// the window of slot 0; `first_slot` is 0 or 4.
template <int kBits>
__device__ __forceinline__ std::uint32_t four_slot_codes(std::uint32_t high, std::uint32_t low,
                                                        int first_slot) {
  constexpr Format f = format(kBits);
  constexpr Codebook c = codebook_constants(kBits);
  std::uint32_t hashes[4];
#pragma unroll
  for (int i = 0; i < 4; i += f.values_per_window) {
    const int shift = (first_slot + i) / f.values_per_window * f.fresh_bits();
    const std::uint32_t window =
        shift <= 16 ? high >> (16 - shift) : __funnelshift_l(low, high, shift) >> 16;
    const std::uint32_t hash = (window & ((1u << f.window_bits) - 1u)) * c.multiplier;
    hashes[i] = hash & c.masks[0];
    if constexpr (f.values_per_window == 2) {
      hashes[i + 1] = ((hash << 3) | (hash >> 29)) & c.masks[1];
    }
  }
  return __byte_perm(two_codes<kBits>(hashes[0], hashes[1]), two_codes<kBits>(hashes[2], hashes[3]),
                     0x6420);
}

// Where the lane's eight slots start in the stream of a tile. They are the weights of the outputs
// lane / 4 and lane / 4 + 8 for the inputs i, i + 1, i + 8 and i + 9 with i = 2 * (lane % 4).
template <int kBits>
struct LaneWindow {
  int first, second, offset;

  __device__ __forceinline__ explicit LaneWindow(int lane) {
    constexpr int kWords = format(kBits).tile_words(), kTotal = 32 * kWords;
    const int start = (lane * 8 * kBits + format(kBits).fresh_bits() - 16 + kTotal) % kTotal;
    first = start / 32;
    second = first + 1 == kWords ? 0 : first + 1;
    offset = start % 32;
  }

  // The codes of outputs lane / 4 (x) and lane / 4 + 8 (y), one byte for each of the four inputs.
  __device__ __forceinline__ uint2 codes(const std::uint32_t* tile) const {
    const std::uint32_t next = tile[second];
    const std::uint32_t high = __funnelshift_l(next, tile[first], offset), low = next << offset;
    return make_uint2(four_slot_codes<kBits>(high, low, 0), four_slot_codes<kBits>(high, low, 4));
  }
};

// Adds the product of a tile and one tensor core operand of 8 rows and 16 inputs to the sums of a
// lane. `upper` and `lower` are the codes of a LaneWindow. Code for GPUs before 8.0 does nothing.
__device__ __forceinline__ void multiply_tile(int (&sums)[4], std::uint32_t upper,
                                              std::uint32_t lower, std::uint32_t inputs) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5}, {%6}, "
      "{%0, %1, %2, %3};"
      : "+r"(sums[0]), "+r"(sums[1]), "+r"(sums[2]), "+r"(sums[3])
      : "r"(upper), "r"(lower), "r"(inputs));
#endif
}

// sum + a . b of four INT8 pairs. GPUs before compute capability 6.1 have no instruction for it.
__device__ __forceinline__ int dot4(int a, int b, int sum) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 610
  return __dp4a(a, b, sum);
#else
  for (int shift = 0; shift < 32; shift += 8) {
    sum += int(static_cast<signed char>(a >> shift)) * int(static_cast<signed char>(b >> shift));
  }
  return sum;
#endif
}

}  // namespace orbitquant::stq::cuda
