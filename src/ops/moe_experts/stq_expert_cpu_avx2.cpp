// The integer sums of stq_expert_cpu.h with AVX2, FMA's level without its use, and F16C.
//
// A tile's stream is a circle of bits read from the most significant bit of 32-bit words. Sixteen
// steps at a time, a step's window is the 16 bits that end with its fresh ones (the low 15 of them
// from 3 bits on), its hash window * multiplier mod 2^32 holds two binary16 numbers under the
// codebook's masks, up to 2.5 bits also after a rotation, and the INT8 code is their binary16 sum
// times 4096 * int8_factor, rounded to nearest even (orbitquant/stq_format.h).
#include "ops/moe_experts/stq_expert_cpu.h"

#include <orbitquant/stq.h>
#include <orbitquant/stq_format.h>

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <utility>

namespace ninfer::ops::stq_cpu_detail {
namespace {

namespace orbit = orbitquant::stq;

constexpr int kSteps   = 16; // of a group: one 256-bit register of 16-bit windows
constexpr int kOutputs = 8;  // pairs of outputs o, o + 8 of a tile, 32 slots each
constexpr int kColumns = 4;  // multiplied with one decoding

// How the bytes of a 16-byte load make a group's windows: (high two bytes << shift) | (third byte
// >> (8 - shift)), whose bytes `pair` and `third` move into every 16-bit lane.
struct Windows {
    alignas(32) std::uint8_t pair[32]{};
    alignas(32) std::uint8_t third[32]{};
    alignas(32) std::uint16_t shift[16]{};
};

// The group's stream starts 16 bits after byte `first` of the load. The ends of its steps repeat
// from group to group.
constexpr Windows windows(const orbit::Format& format, int first) {
    Windows out;
    const auto byte = [&](int at) { return static_cast<std::uint8_t>((first + at) ^ 3); };
    for (int step = 0; step < kSteps; ++step) {
        const int start = format.end(step), at = start / 8, shift = start % 8;
        out.pair[2 * step]      = byte(at + 1);
        out.pair[2 * step + 1]  = byte(at);
        out.third[2 * step]     = 0x80;
        out.third[2 * step + 1] = shift == 0 ? std::uint8_t(0x80) : byte(at + 2);
        out.shift[step]         = static_cast<std::uint16_t>(1 << shift);
    }
    return out;
}

// The 16 bytes of whole words, from byte `from` of the tile on, that hold a group's windows.
struct Load {
    int from = 0;
    Windows windows{};
};

template <int kBits>
struct Tile {
    static constexpr orbit::Format kFormat     = orbit::format(kBits);
    static constexpr orbit::Codebook kCodebook = orbit::codebook_constants(kBits);
    static constexpr bool kTwo                 = kFormat.values_per_window == 2;
    static constexpr int kGroupBytes           = kFormat.end(kSteps - 1) / 8;
    static constexpr int kGroups               = kFormat.steps() / kSteps;

    // The load of each group. The first group's windows begin two bytes before the tile does, in the
    // tile's last word.
    static constexpr std::array<Load, kGroups> kLoads = [] {
        std::array<Load, kGroups> out{};
        for (int group = 0; group < kGroups; ++group) {
            const int begin = group * kGroupBytes - 2;
            const int from  = std::min(begin / 4 * 4, kFormat.tile_bytes() - 16);
            out[std::size_t(group)] = group == 0 ? Load{0, windows(kFormat, 2)}
                                                 : Load{from, windows(kFormat, begin - from)};
        }
        return out;
    }();

    // The sixteen windows of a group, whose first one starts two bytes before the group.
    static __m256i group_windows(const std::uint8_t* tile, int group) {
        const Load& load = kLoads[std::size_t(group)];
        __m128i bytes    = _mm_loadu_si128(reinterpret_cast<const __m128i*>(tile + load.from));
        if (group == 0) {
            bytes = _mm_alignr_epi8(
                bytes,
                _mm_loadu_si128(
                    reinterpret_cast<const __m128i*>(tile + kFormat.tile_bytes() - 16)),
                12);
        }
        const Windows* at   = &load.windows;
        const __m256i both  = _mm256_broadcastsi128_si256(bytes);
        const __m256i shift = _mm256_load_si256(reinterpret_cast<const __m256i*>(at->shift));
        const __m256i pair  = _mm256_shuffle_epi8(
            both, _mm256_load_si256(reinterpret_cast<const __m256i*>(at->pair)));
        const __m256i third = _mm256_shuffle_epi8(
            both, _mm256_load_si256(reinterpret_cast<const __m256i*>(at->third)));
        const __m256i window =
            _mm256_or_si256(_mm256_mullo_epi16(pair, shift), _mm256_mulhi_epu16(third, shift));
        return kFormat.window_bits == 16 ? window
                                         : _mm256_and_si256(window, _mm256_set1_epi16(0x7FFF));
    }

    // The codes of eight steps from the two binary16 numbers of each. The binary32 sum is exact;
    // x * 8193 - (x * 8193 - x) rounds it to the 11 bits of binary16, to nearest even for every
    // window. Where every sum is exact in binary16 no code depends on that rounding.
    static __m256i codes(__m128i low, __m128i high, __m256 factor) {
        __m256 x = _mm256_add_ps(_mm256_cvtph_ps(low), _mm256_cvtph_ps(high));
        if constexpr (!orbit::exact_sums(kBits)) {
            const __m256 wide = _mm256_mul_ps(x, _mm256_set1_ps(8193.0F));
            x                 = _mm256_sub_ps(wide, _mm256_sub_ps(wide, x));
        }
        return _mm256_cvtps_epi32(_mm256_mul_ps(x, factor));
    }

    struct Codes {
        __m256i first, second; // of eight steps each
    };

    static Codes codes(__m256i low, __m256i high, std::uint32_t mask, __m256 factor) {
        low  = _mm256_and_si256(low, _mm256_set1_epi16(static_cast<short>(mask & 0xFFFFU)));
        high = _mm256_and_si256(high, _mm256_set1_epi16(static_cast<short>(mask >> 16)));
        return {codes(_mm256_castsi256_si128(low), _mm256_castsi256_si128(high), factor),
                codes(_mm256_extracti128_si256(low, 1), _mm256_extracti128_si256(high, 1), factor)};
    }

    // The 32 slots of the outputs o and o + 8 as 16-bit codes.
    static Codes slots(const std::uint8_t* tile, int o, __m256 factor) {
        const auto hash = [](__m256i window, __m256i& low, __m256i& high) {
            const __m256i m0 = _mm256_set1_epi16(static_cast<short>(kCodebook.multiplier & 0xFFFFU));
            const __m256i m1 = _mm256_set1_epi16(static_cast<short>(kCodebook.multiplier >> 16));
            low              = _mm256_mullo_epi16(window, m0);
            high = _mm256_add_epi16(_mm256_mulhi_epu16(window, m0), _mm256_mullo_epi16(window, m1));
        };
        __m256i low, high;
        if constexpr (kTwo) {
            hash(group_windows(tile, o), low, high);
            const Codes even = codes(low, high, kCodebook.masks[0], factor);
            // A half of the rotated hash: rotations by 3 and by 19 differ by its halves' places.
            const auto turned = [](__m256i top, __m256i bottom) {
                return _mm256_or_si256(_mm256_slli_epi16(top, 3), _mm256_srli_epi16(bottom, 13));
            };
            static_assert(kCodebook.turn == 3 || kCodebook.turn == 19);
            __m256i first = turned(low, high), second = turned(high, low);
            if constexpr (kCodebook.turn == 19) { std::swap(first, second); }
            const Codes odd = codes(first, second, kCodebook.masks[1], factor);
            const auto join = [](__m256i a, __m256i b) {
                return _mm256_blend_epi16(a, _mm256_slli_epi32(b, 16), 0xAA);
            };
            return {join(even.first, odd.first), join(even.second, odd.second)};
        } else {
            const auto half = [&](int group) {
                hash(group_windows(tile, group), low, high);
                const Codes c = codes(low, high, kCodebook.masks[0], factor);
                return _mm256_permute4x64_epi64(_mm256_packs_epi32(c.first, c.second), 0xD8);
            };
            const __m256i first = half(2 * o);
            return {first, half(2 * o + 1)};
        }
    }

    // `kTokens` columns from token `t` on.
    template <int kTokens>
    static void sums(const std::uint8_t* tiles, const StqCpuActivation& x, int t,
                     std::int32_t* out) {
        const int count     = x.k() / orbit::kTile;
        const __m256 factor = _mm256_set1_ps(4096.0F * orbit::int8_factor(kBits));
        const std::int16_t* inputs[kTokens];
        for (int i = 0; i < kTokens; ++i) { inputs[i] = x.codes(t + i); }
        for (int o = 0; o < kOutputs; ++o) {
            __m256i sum[kTokens];
            for (__m256i& s : sum) { s = _mm256_setzero_si256(); }
            const std::uint8_t* tile = tiles;
            for (int at = 0; at < count; ++at, tile += kFormat.tile_bytes()) {
                const Codes c = slots(tile, o, factor);
                for (int i = 0; i < kTokens; ++i) {
                    const auto* in = reinterpret_cast<const __m256i*>(inputs[i] + 32 * at);
                    sum[i]         = _mm256_add_epi32(
                        sum[i],
                        _mm256_add_epi32(_mm256_madd_epi16(c.first, _mm256_loadu_si256(in)),
                                                 _mm256_madd_epi16(c.second, _mm256_loadu_si256(in + 1))));
                }
            }
            for (int i = 0; i < kTokens; ++i) {
                // Of every four sums two are output o's and two are o + 8's.
                const __m128i four = _mm_add_epi32(_mm256_castsi256_si128(sum[i]),
                                                   _mm256_extracti128_si256(sum[i], 1));
                const __m128i two  = _mm_hadd_epi32(four, four);
                out[(t + i) * orbit::kTile + o]     = _mm_cvtsi128_si32(two);
                out[(t + i) * orbit::kTile + o + 8] = _mm_extract_epi32(two, 1);
            }
        }
    }

    static void run(const std::uint8_t* tiles, const StqCpuActivation& x, std::int32_t* out) {
        int t = 0;
        for (; t + kColumns <= x.tokens(); t += kColumns) { sums<kColumns>(tiles, x, t, out); }
        for (; t + 2 <= x.tokens(); t += 2) { sums<2>(tiles, x, t, out); }
        if (t < x.tokens()) { sums<1>(tiles, x, t, out); }
    }
};

} // namespace

Sums sums_avx2(int width) {
    switch (width) {
    case 24: return Tile<24>::run;
    case 28: return Tile<28>::run;
    case 2: return Tile<2>::run;
    case 40: return Tile<40>::run;
    case 3: return Tile<3>::run;
    case 4: return Tile<4>::run;
    case 5:
        return Tile<5>::run;
    default: throw std::invalid_argument("STQ CPU rows: no such width");
    }
}

} // namespace ninfer::ops::stq_cpu_detail
