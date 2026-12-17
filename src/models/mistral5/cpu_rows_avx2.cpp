#include "models/mistral5/cpu_rows_x86.h"

namespace ninfer::models::mistral5 {
namespace {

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

void cpu_rows_avx2(const CpuRowsCall& call) {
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
