// STQ (Sushi Trellis Quant) weight tiles: constants and the window decoder, usable from host and
// CUDA code. The codebooks, the bit order and the slot order are those of
// https://github.com/beamivalice/sushi.
//
// The width of a weight is 2 to 5 bits, or a fraction with the name of its bits per 16 weights:
// 24, 28 and 40 are 1.5, 1.75 and 2.5 bits.
//
// A 16x16 tile is a circular stream of 16 * rate bits, stored as little-endian 32-bit words that
// are read from their most significant bit. Step t of the stream reads the 16-bit window that ends
// after bit end(t). PAIR1 (up to 2.5 bits) decodes a window to two weights, SPEC1 (3 to 5 bits)
// to one.
#pragma once

#if defined(__CUDACC_RTC__)  // NVRTC has no standard headers
namespace std {
using uint8_t = unsigned char;
using uint32_t = unsigned int;
using int64_t = long long;
using uint64_t = unsigned long long;
using size_t = decltype(sizeof(0));
}  // namespace std
#else
#include <cstdint>
#endif

#if defined(__CUDACC__)
#define ORBITQUANT_STQ_HD __host__ __device__
#else
#define ORBITQUANT_STQ_HD
#endif

namespace orbitquant::stq {

inline constexpr int kTile = 16;
inline constexpr int kTileValues = kTile * kTile;

struct Format {
  int bits;               // the width: bits per weight, or its name
  int window_bits;        // trellis states are 2^window_bits windows
  int values_per_window;  // weights one window decodes to

  // Bits per 16 weights.
  ORBITQUANT_STQ_HD constexpr int rate() const { return bits <= 5 ? 16 * bits : bits; }
  ORBITQUANT_STQ_HD constexpr int steps() const { return kTileValues / values_per_window; }
  ORBITQUANT_STQ_HD constexpr int end(int step) const {
    return (step + 1) * rate() * values_per_window / 16;
  }
  // Bits that a step adds to the stream. At 1.75 bits even steps add 3 and odd ones 4; at the other
  // widths all steps add the same.
  ORBITQUANT_STQ_HD constexpr int fresh_bits(int step = 0) const {
    return end(step) - end(step - 1);
  }
  ORBITQUANT_STQ_HD constexpr int tile_words() const { return rate() / 2; }
  ORBITQUANT_STQ_HD constexpr int tile_bytes() const { return rate() * 2; }
};

ORBITQUANT_STQ_HD constexpr bool supported(int bits) {
  return (bits >= 2 && bits <= 5) || bits == 24 || bits == 28 || bits == 40;
}

ORBITQUANT_STQ_HD constexpr Format format(int bits) {
  return bits >= 3 && bits <= 5 ? Format{bits, 15, 1} : Format{bits, 16, 2};
}

// The width with `rate` bits per 16 weights: 32, 48, 64 and 80 are 2, 3, 4 and 5.
ORBITQUANT_STQ_HD constexpr int width_of_rate(int rate) {
  return rate % 16 == 0 ? rate / 16 : rate;
}

// Order of the tiles of a matrix. Output-major [out / 16][in / 16] is what OrbitQuant packages
// hold; input-major [in / 16][out / 16] is what sushi and NInfer read.
enum class TileOrder { kOutputMajor, kInputMajor };

// Floating point types of the tensors that the CUDA kernels read and write.
enum class ValueType : int { kFloat32, kBfloat16, kFloat16 };

ORBITQUANT_STQ_HD constexpr int value_bytes(ValueType type) {
  return type == ValueType::kFloat32 ? 4 : 2;
}

// Column (output) and row (input) inside a tile of a stream slot.
ORBITQUANT_STQ_HD constexpr int slot_output(int slot) {
  return slot / 32 + 8 * ((slot % 8) / 4);
}
ORBITQUANT_STQ_HD constexpr int slot_input(int slot) {
  return 2 * ((slot / 8) % 4) + (slot & 1) + 8 * ((slot >> 1) & 1);
}

// The stream slot of a weight: the inverse of slot_output and slot_input.
ORBITQUANT_STQ_HD constexpr int weight_slot(int output, int input) {
  return 32 * (output % 8) + 8 * ((input % 8) / 2) + 4 * (output / 8) + 2 * (input / 8) +
         (input & 1);
}

// The window of step `step` of a tile stored at `words`.
ORBITQUANT_STQ_HD inline std::uint32_t read_window(const std::uint32_t* words, Format f, int step) {
  const int total = 32 * f.tile_words();
  const int start = (f.end(step) - 16 + total) % total;
  const int first = start >> 5, offset = start & 31;
  const int second = first + 1 == f.tile_words() ? 0 : first + 1;
  const std::uint64_t pair = (std::uint64_t(words[first]) << 32) | words[second];
  return std::uint32_t(pair >> (48 - offset)) & ((1u << f.window_bits) - 1u);
}

// The codebook of a format: which bits of the hash `window * multiplier` hold the two binary16
// numbers whose sum is the weight. The second value of a PAIR1 window takes them from the hash
// rotated left by `turn` bits. The rows are those of sushi's tables pair1-w16-v1 (up to 2.5 bits)
// and spec1-w15 (3 to 5 bits), which have one row per width.
struct Codebook {
  std::uint32_t multiplier;
  std::uint32_t masks[2];
  int turn;
};

ORBITQUANT_STQ_HD constexpr Codebook codebook_constants(int bits) {
  return bits == 24   ? Codebook{0x58F41BF3u, {0x8ED78C13u, 0x8EEE8C03u}, 3}
         : bits == 28 ? Codebook{0x7AA2BE15u, {0x8ED78C13u, 0x8ECE8C03u}, 3}
         : bits == 2  ? Codebook{0x3B22BE15u, {0x8ED78C13u, 0x8ECE8C03u}, 3}
         : bits == 40 ? Codebook{0x46C63E17u, {0x8F9A8E6Eu, 0x8E258FFEu}, 19}
         : bits == 3  ? Codebook{0x84181FB5u, {0x8FE08F80u, 0u}, 0}
         : bits == 4  ? Codebook{0x3FED4CEFu, {0x8FF08FF0u, 0u}, 0}
                      : Codebook{0x8000387Bu, {0x8FE08FF7u, 0u}, 0};
}

// Whether binary16 holds the sum of every window of a width. A decoder of the other widths has to
// round the sum before it scales it.
ORBITQUANT_STQ_HD constexpr bool exact_sums(int bits) { return bits == 3 || bits == 4; }

// A binary16 number below 2^-11, the range the codebook masks leave, in units of 2^-24.
ORBITQUANT_STQ_HD constexpr int half_units(std::uint32_t half) {
  const int exponent = int((half >> 10) & 31u), mantissa = int(half & 1023u);
  const int magnitude = exponent == 0 ? mantissa : (mantissa | 1024) << (exponent - 1);
  return (half & 0x8000u) != 0 ? -magnitude : magnitude;
}

// The binary16 sum of the two halves of `product` (nearest, ties to even), times 4096.
ORBITQUANT_STQ_HD inline float half_sum(std::uint32_t product) {
#if defined(__CUDA_ARCH__)
  // The binary32 sum is exact; the conversion to binary16 rounds it.
  float low, high;
  unsigned short sum;
  asm("cvt.f32.f16 %0, %1;" : "=f"(low) : "h"(static_cast<unsigned short>(product & 0xFFFFu)));
  asm("cvt.f32.f16 %0, %1;" : "=f"(high) : "h"(static_cast<unsigned short>(product >> 16)));
  asm("cvt.rn.f16.f32 %0, %1;" : "=h"(sum) : "f"(low + high));
  asm("cvt.f32.f16 %0, %1;" : "=f"(low) : "h"(sum));
  return low * 4096.0f;
#else
  const int sum = half_units(product & 0xFFFFu) + half_units(product >> 16);
  int magnitude = sum < 0 ? -sum : sum;
  int shift = 0;
  while ((magnitude >> shift) >= 2048) ++shift;  // binary16 keeps 11 significant bits
  if (shift > 0) {
    const int rest = magnitude & ((1 << shift) - 1), half = 1 << (shift - 1);
    int kept = magnitude >> shift;
    if (rest > half || (rest == half && (kept & 1) != 0)) ++kept;
    magnitude = kept << shift;
  }
  return float(sum < 0 ? -magnitude : magnitude) * (1.0f / 4096.0f);
#endif
}

// The weights of a window, in codebook units: value `index` (0, or 0 and 1 for PAIR1).
ORBITQUANT_STQ_HD inline float decode_window(Format f, std::uint32_t window, int index) {
  const Codebook c = codebook_constants(f.bits);
  const std::uint32_t hash = window * c.multiplier;
  return index == 0 ? half_sum(hash & c.masks[0])
                    : half_sum(((hash << c.turn) | (hash >> (32 - c.turn))) & c.masks[1]);
}

}  // namespace orbitquant::stq
