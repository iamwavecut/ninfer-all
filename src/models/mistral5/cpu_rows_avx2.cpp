#include "models/mistral5/cpu_rows_x86.h"
#include "models/mistral5/weights.h"

#include <algorithm>
#include <bit>
#include <vector>

namespace ninfer::models::mistral5 {
namespace {

// The high bytes of the IEEE halves of a block's 16 codes, times the power of two of its E8M0
// scale; the low bytes are zero. Every product of the scales kExactFirst .. kExactLast is a normal
// half. Outside them the codes stay unscaled.
constexpr int kExactFirst = 114, kExactLast = 140;

struct ScaledCodes {
    alignas(16) std::uint8_t bytes[256][16] = {};

    constexpr ScaledCodes() {
        constexpr std::uint8_t magnitudes[8] = {0, 0x38, 0x3c, 0x3e, 0x40, 0x42, 0x44, 0x46};
        for (int scale = 0; scale < 256; ++scale) {
            const bool exact = scale >= kExactFirst && scale <= kExactLast;
            for (int code = 0; code < 8; ++code) {
                const int value        = magnitudes[code] + (exact && code ? 4 * (scale - 127) : 0);
                bytes[scale][code]     = static_cast<std::uint8_t>(value);
                bytes[scale][code + 8] = static_cast<std::uint8_t>(value | 0x80);
            }
        }
    }
};

constexpr ScaledCodes kScaledCodes;

// For one input, decode both signs with a byte shuffle before widening. F16C widens the scaled
// codes; a scale outside the exact range multiplies them in FP32.
void single(const CpuRowsCall& call) {
    const __m128i mask = _mm_set1_epi8(15);
    rows<1>(call, [&](const std::uint8_t* w, float* sums) {
        __m256 acc[4] = {};
        for (int at = 0; at < call.k; at += 32, w += kMxfp4Block) {
            const __m128i values =
                _mm_load_si128(reinterpret_cast<const __m128i*>(kScaledCodes.bytes[w[0]]));
            const __m128i codes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 1));
            const __m128i lo    = _mm_shuffle_epi8(values, _mm_and_si128(codes, mask));
            const __m128i hi =
                _mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16(codes, 4), mask));
            const auto add = [&](const auto& scaled) {
                for (int h = 0; h < 2; ++h) {
                    const auto expand = [&](const __m128i bytes) {
                        const __m128i zero = _mm_setzero_si128();
                        return scaled(_mm256_cvtph_ps(h ? _mm_unpackhi_epi8(zero, bytes)
                                                        : _mm_unpacklo_epi8(zero, bytes)));
                    };
                    const float* x = call.x[0] + at + 8 * h;
                    acc[h]         = _mm256_fmadd_ps(expand(lo), _mm256_loadu_ps(x), acc[h]);
                    acc[2 + h] = _mm256_fmadd_ps(expand(hi), _mm256_loadu_ps(x + 16), acc[2 + h]);
                }
            };
            if (w[0] >= kExactFirst && w[0] <= kExactLast) [[likely]] {
                add([](__m256 value) { return value; });
            } else {
                const __m256 scale = _mm256_set1_ps(block_scale(w[0]));
                add([&](__m256 value) { return _mm256_mul_ps(value, scale); });
            }
        }
        sums[0] = tree(_mm256_add_ps(acc[0], acc[2]), _mm256_add_ps(acc[1], acc[3]));
    });
}

template <int C>
void run(const CpuRowsCall& call) {
    const __m256 magnitudes = _mm256_setr_ps(0.F, .5F, 1.F, 1.5F, 2.F, 3.F, 4.F, 6.F);
    const __m256i sign      = _mm256_set1_epi32(int(0x80000000U));
    rows<C>(call, [&](const std::uint8_t* w, float* sums) {
        __m256 acc[C][4];
        for (auto& lanes : acc) {
            for (auto& lane : lanes) { lane = _mm256_setzero_ps(); }
        }
        for (int at = 0; at < call.k; at += 32, w += kMxfp4Block) {
            const __m256 table = _mm256_mul_ps(magnitudes, _mm256_set1_ps(block_scale(w[0])));
            for (int h = 0; h < 2; ++h) {
                const __m256i codes = _mm256_cvtepu8_epi32(
                    _mm_loadl_epi64(reinterpret_cast<const __m128i*>(w + 1 + 8 * h)));
                // Columns 8 h .. (the low nibbles) and 16 + 8 h .. (the high ones).
                const __m256 low = _mm256_castsi256_ps(
                    _mm256_xor_si256(_mm256_castps_si256(_mm256_permutevar8x32_ps(table, codes)),
                                     _mm256_and_si256(_mm256_slli_epi32(codes, 28), sign)));
                const __m256 high = _mm256_castsi256_ps(
                    _mm256_xor_si256(_mm256_castps_si256(_mm256_permutevar8x32_ps(
                                         table, _mm256_srli_epi32(codes, 4))),
                                     _mm256_and_si256(_mm256_slli_epi32(codes, 24), sign)));
                for (int c = 0; c < C; ++c) {
                    const float* x = call.x[c] + at + 8 * h;
                    acc[c][h]      = _mm256_fmadd_ps(low, _mm256_loadu_ps(x), acc[c][h]);
                    acc[c][2 + h]  = _mm256_fmadd_ps(high, _mm256_loadu_ps(x + 16), acc[c][2 + h]);
                }
            }
        }
        for (int c = 0; c < C; ++c) {
            sums[c] =
                tree(_mm256_add_ps(acc[c][0], acc[c][2]), _mm256_add_ps(acc[c][1], acc[c][3]));
        }
    });
}

} // namespace

// cpu_rows_scalar's sums by column: lane j of the 32 takes column j of every block, for all the
// rows of a tile at once.
void cpu_tiles_avx2(const CpuRowsCall& call) {
    const __m256i values = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        0, 0x38, 0x3c, 0x3e, 0x40, 0x42, 0x44, 0x46, -128, -72, -68, -66, -64, -62, -60, -58));
    const __m256i mask   = _mm256_set1_epi8(15), none = _mm256_setzero_si256();
    // Spans of eight rows; the blocks a tile's reads are prefetched ahead.
    constexpr int kSpans = kDownTile / 8, kReach = 6, kTileBlock = kDownTile * kMxfp4Block;
    const int blocks     = call.k / 32;
    alignas(32) float acc[32][kDownTile];
    alignas(32) float scales[kDownTile];
    std::vector<std::uint32_t> active(static_cast<std::size_t>(blocks));
    for (int c = 0; c < call.columns; ++c) {
        const float* x = call.x[c];
        for (int b = 0; b < blocks; ++b) {
            std::uint32_t bits = 0;
            for (int i = 0; i < 4; ++i) {
                bits |= std::uint32_t(_mm256_movemask_ps(_mm256_cmp_ps(
                            _mm256_loadu_ps(x + 32 * b + 8 * i), _mm256_setzero_ps(), _CMP_NEQ_UQ)))
                        << (8 * i);
            }
            active[b] = bits;
        }
        for (int first = call.begin; first < call.end; first += kDownTile) {
            const std::uint8_t* tile = call.weights + std::int64_t(first) * blocks * kMxfp4Block;
            for (auto& lane : acc) { std::fill_n(lane, kDownTile, 0.F); }
            for (int b = 0; b < blocks; ++b) {
                if (b + kReach < blocks || first + kDownTile < call.end) { // the next tile follows
                    const auto* next = tile + std::int64_t(b + kReach) * kTileBlock;
                    _mm_prefetch(reinterpret_cast<const char*>(next), _MM_HINT_T0);
                    for (std::uint32_t m = active[(b + kReach) % blocks]; m; m &= m - 1) {
                        const auto* codes =
                            next + kDownTile + std::countr_zero(m) * (kDownTile / 2);
                        _mm_prefetch(reinterpret_cast<const char*>(codes), _MM_HINT_T0);
                    }
                }
                if (!active[b]) { continue; }
                const std::uint8_t* block = tile + std::int64_t(b) * kTileBlock;
                for (int s = 0; s < kSpans; ++s) {
                    const __m256i e = _mm256_cvtepu8_epi32(
                        _mm_loadl_epi64(reinterpret_cast<const __m128i*>(block + 8 * s)));
                    // The power of two of an exponent byte; byte 0 is the subnormal 2^-127.
                    const __m256i zero = _mm256_and_si256(_mm256_cmpeq_epi32(e, none),
                                                          _mm256_set1_epi32(0x00400000));
                    _mm256_store_si256(reinterpret_cast<__m256i*>(scales + 8 * s),
                                       _mm256_or_si256(_mm256_slli_epi32(e, 23), zero));
                }
                for (std::uint32_t m = active[b]; m; m &= m - 1) {
                    const int j      = std::countr_zero(m);
                    const __m256 in  = _mm256_set1_ps(x[32 * b + j]);
                    float* sum       = acc[j];
                    const __m256i w  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(
                        block + kDownTile + j * (kDownTile / 2)));
                    const __m256i lo = _mm256_shuffle_epi8(values, _mm256_and_si256(w, mask));
                    const __m256i hi = _mm256_shuffle_epi8(
                        values, _mm256_and_si256(_mm256_srli_epi16(w, 4), mask));
                    const auto add = [&](__m128i halves, int span) {
                        const __m256 v = _mm256_mul_ps(_mm256_cvtph_ps(halves),
                                                       _mm256_load_ps(scales + 8 * span));
                        _mm256_store_ps(sum + 8 * span,
                                        _mm256_fmadd_ps(v, in, _mm256_load_ps(sum + 8 * span)));
                    };
                    const __m256i spans[2] = {_mm256_unpacklo_epi32(lo, hi),
                                              _mm256_unpackhi_epi32(lo, hi)};
                    for (int i = 0; i < 2; ++i) {
                        const __m256i even = _mm256_unpacklo_epi8(none, spans[i]);
                        const __m256i odd  = _mm256_unpackhi_epi8(none, spans[i]);
                        add(_mm256_castsi256_si128(even), 2 * i);
                        add(_mm256_castsi256_si128(odd), 2 * i + 1);
                        add(_mm256_extracti128_si256(even, 1), 4 + 2 * i);
                        add(_mm256_extracti128_si256(odd, 1), 5 + 2 * i);
                    }
                }
            }
            for (int s = 0; s < kSpans; ++s) { // cpu_rows_scalar's tree, eight rows at a time
                __m256 lane[32];
                for (int j = 0; j < 32; ++j) { lane[j] = _mm256_load_ps(acc[j] + 8 * s); }
                for (int n = 16; n; n /= 2) {
                    for (int j = 0; j < n; ++j) {
                        lane[j] = n == 16 ? _mm256_add_ps(lane[j], lane[j + 16])
                                          : _mm256_add_ps(lane[2 * j], lane[2 * j + 1]);
                    }
                }
                _mm256_storeu_ps(call.out[c] + first + 8 * s, to_bf16(lane[0]));
            }
        }
    }
}

void cpu_rows_avx2(const CpuRowsCall& call) {
    switch (call.columns) {
    case 1:
        return single(call);
    case 2:
        return run<2>(call);
    case 3:
        return run<3>(call);
    default:
        return run<4>(call);
    }
}

} // namespace ninfer::models::mistral5
