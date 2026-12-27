#pragma once

// The experimental two-stage verification head of Mistral 5 PP2. The first stage projects a
// row-split T2 copy of the output head and keeps 64 candidates per column. The second gathers
// those rows from the original Matrix and projects them again, overwriting only the candidates'
// entries in the dense BF16 logits. The other entries deliberately remain the T2 scores: this is
// an approximate shortlist, not a claim of bit parity with the exact head.

#include "models/mistral5/kernels.h"

#include <cstdint>

namespace ninfer::models::mistral5::kernels {

inline constexpr int fused_verify_candidates = 64;
inline constexpr int fused_verify_band_rows  = 1024;

// The sampling modes for which the shortlist is useful without changing the runtime contract.
// A zero top_k has the sampler's usual cap-at-64 meaning; negative values are left to the
// exact path here so malformed host input cannot silently select a different candidate domain.
[[nodiscard]] constexpr bool fused_verify_sampling(float temperature, std::int32_t top_k) {
    return temperature <= 0.0F || (top_k >= 0 && top_k <= fused_verify_candidates);
}

// Scratch for one verification call. `capacity` is the number of logits columns the row, id and
// score planes can hold. The T2 planes are persistent; the other three are call scratch.
struct FusedVerifyWorkspace {
    const std::uint8_t* codes   = nullptr;
    const std::uint16_t* scales = nullptr;
    B* exact_rows               = nullptr;
    std::int32_t* candidate_ids = nullptr;
    B* candidate_scores         = nullptr;
    int capacity                = 0;
};

// Quantize `rows` BF16 rows of `cols` values into the T2 row-split representation: 32 code bytes
// and one binary16 scale per 128 values. `codes` and `scales` point at the first row's planes;
// their row strides are cols / 4 and cols / 128 respectively. Each group uses its represented
// FP16 absmax as scale and keeps values at least half that scale, with the sign in the code.
void quantize_t2(const B* words, int rows, int cols, std::uint8_t* codes,
                 std::uint16_t* scales, cudaStream_t stream);

// Select the 64 largest finite-or-infinite, non-NaN logits per column, with lower token ids first
// on ties. The output is I32 [columns][64], candidate rank fastest; unused slots are -1.
void select_verify_candidates(const B* logits, int rows, int columns, std::int32_t* ids,
                              cudaStream_t stream);

// Run both stages. `hidden` is [columns][cols], `logits` is [rows][columns] in column-major
// order, and `exact` is the original head. The candidate rows are gathered from `exact`, so BF16,
// BF16_C12_G256 and MXFP8 inputs all use their represented values. No allocation is hidden here.
void fused_verify(const Matrix& exact, int rows, int cols, const B* hidden, int columns,
                  const FusedVerifyWorkspace& work, B* logits, cudaStream_t stream);

} // namespace ninfer::models::mistral5::kernels
