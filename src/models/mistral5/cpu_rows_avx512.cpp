#include "models/mistral5/cpu_rows_x86.h"
#include "models/mistral5/weights.h"

#include <bit>
#include <vector>

namespace ninfer::models::mistral5 {
namespace {

template <int C>
void run(const CpuRowsCall& call) {
    const __m512 values = _mm512_setr_ps(0.F, .5F, 1.F, 1.5F, 2.F, 3.F, 4.F, 6.F, -0.F, -.5F, -1.F,
                                         -1.5F, -2.F, -3.F, -4.F, -6.F);
    rows<C>(call, [&](const std::uint8_t* w, float* sums) {
        __m512 acc[C][2];
        for (auto& lanes : acc) { lanes[0] = lanes[1] = _mm512_setzero_ps(); }
        for (int at = 0; at < call.k; at += 32, w += kMxfp4Block) {
            const __m512 table = _mm512_mul_ps(values, _mm512_set1_ps(block_scale(w[0])));
            const __m512i codes =
                _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 1)));
            // permutexvar reads the low four bits of each lane.
            const __m512 low  = _mm512_permutexvar_ps(codes, table);
            const __m512 high = _mm512_permutexvar_ps(_mm512_srli_epi32(codes, 4), table);
            for (int c = 0; c < C; ++c) {
                acc[c][0] = _mm512_fmadd_ps(low, _mm512_loadu_ps(call.x[c] + at), acc[c][0]);
                acc[c][1] = _mm512_fmadd_ps(high, _mm512_loadu_ps(call.x[c] + at + 16), acc[c][1]);
            }
        }
        for (int c = 0; c < C; ++c) {
            const __m512 t = _mm512_add_ps(acc[c][0], acc[c][1]);
            sums[c]        = tree(_mm512_castps512_ps256(t),
                                  _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(t), 1)));
        }
    });
}

} // namespace

// cpu_tiles_avx2's sums, sixteen rows of a tile at a time.
void cpu_tiles_avx512(const CpuRowsCall& call) {
    const __m512 values = _mm512_setr_ps(0.F, .5F, 1.F, 1.5F, 2.F, 3.F, 4.F, 6.F, -0.F, -.5F, -1.F,
                                         -1.5F, -2.F, -3.F, -4.F, -6.F);
    const __m128i mask  = _mm_set1_epi8(15);
    // The blocks a tile's reads are prefetched ahead.
    constexpr int kSpans = kDownTile / 16, kReach = 6, kTileBlock = kDownTile * kMxfp4Block;
    const int blocks     = call.k / 32;
    std::vector<std::uint32_t> active(static_cast<std::size_t>(blocks));
    for (int c = 0; c < call.columns; ++c) {
        const float* x = call.x[c];
        for (int b = 0; b < blocks; ++b) {
            const auto bits = [&](int at) {
                return std::uint32_t(_mm512_cmp_ps_mask(_mm512_loadu_ps(x + at),
                                                        _mm512_setzero_ps(), _CMP_NEQ_UQ));
            };
            active[b] = bits(32 * b) | bits(32 * b + 16) << 16;
        }
        for (int first = call.begin; first < call.end; first += kDownTile) {
            const std::uint8_t* tile = call.weights + std::int64_t(first) * blocks * kMxfp4Block;
            __m512 acc[32][kSpans];
            for (auto& lane : acc) {
                for (__m512& sum : lane) { sum = _mm512_setzero_ps(); }
            }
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
                __m512 scale[kSpans];
                for (int s = 0; s < kSpans; ++s) {
                    const __m512i e = _mm512_cvtepu8_epi32(
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(block + 16 * s)));
                    // The power of two of an exponent byte; byte 0 is the subnormal 2^-127.
                    scale[s] = _mm512_castsi512_ps(_mm512_mask_mov_epi32(
                        _mm512_slli_epi32(e, 23), _mm512_testn_epi32_mask(e, e),
                        _mm512_set1_epi32(0x00400000)));
                }
                for (std::uint32_t m = active[b]; m; m &= m - 1) {
                    const int j         = std::countr_zero(m);
                    const __m512 in     = _mm512_set1_ps(x[32 * b + j]);
                    const auto* columns = block + kDownTile + j * (kDownTile / 2);
                    for (int half = 0; half < 2; ++half) {
                        const __m128i w =
                            _mm_loadu_si128(reinterpret_cast<const __m128i*>(columns + 16 * half));
                        const __m128i lo = _mm_and_si128(w, mask);
                        const __m128i hi = _mm_and_si128(_mm_srli_epi16(w, 4), mask);
                        const __m128i spans[2] = {_mm_unpacklo_epi32(lo, hi),
                                                  _mm_unpackhi_epi32(lo, hi)};
                        for (int i = 0; i < 2; ++i) {
                            const int s    = 2 * half + i;
                            const __m512 v = _mm512_mul_ps(
                                _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(spans[i]), values),
                                scale[s]);
                            acc[j][s] = _mm512_fmadd_ps(v, in, acc[j][s]);
                        }
                    }
                }
            }
            for (int s = 0; s < kSpans; ++s) { // cpu_rows_scalar's tree, sixteen rows at a time
                __m512 lane[32];
                for (int j = 0; j < 32; ++j) { lane[j] = acc[j][s]; }
                for (int n = 16; n; n /= 2) {
                    for (int j = 0; j < n; ++j) {
                        lane[j] = n == 16 ? _mm512_add_ps(lane[j], lane[j + 16])
                                          : _mm512_add_ps(lane[2 * j], lane[2 * j + 1]);
                    }
                }
                float* out = call.out[c] + first + 16 * s;
                _mm256_storeu_ps(out, to_bf16(_mm512_castps512_ps256(lane[0])));
                _mm256_storeu_ps(out + 8, to_bf16(_mm256_castpd_ps(_mm512_extractf64x4_pd(
                                              _mm512_castps_pd(lane[0]), 1))));
            }
        }
    }
}

void cpu_rows_avx512(const CpuRowsCall& call) {
    switch (call.columns) {
    case 1:
        return run<1>(call);
    case 2:
        return run<2>(call);
    case 3:
        return run<3>(call);
    default:
        return run<4>(call);
    }
}

} // namespace ninfer::models::mistral5
