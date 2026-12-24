#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>

namespace ninfer::runtime {

// Extra verification rows per decoding request. On Gemma 4 (RTX 3090), two requests gain
// with one draft each and lose with three. Four lose even with one. Both proposers use
// these limits. A copy after a model proposal counts against the same limit.
// `shared` (--batch-draft-tokens) names other limits: a round of two requests, of three and so on,
// its last for every larger round.
constexpr std::uint32_t round_drafts(std::size_t decoding, std::uint32_t widest,
                                     std::span<const std::uint32_t> shared = {}) noexcept {
    if (decoding > 1 && !shared.empty()) {
        return std::min(widest, shared[std::min(decoding - 2, shared.size() - 1)]);
    }
    return decoding == 1 ? widest : decoding <= 3 ? std::min(widest, 1U) : 0U;
}

// Peak across all rounds, including a single request on a many-slot engine. Each sequence
// keeps its final state in place, so only the extra rows need intermediate states.
constexpr std::uint32_t verification_rows(std::uint32_t slots, std::uint32_t widest) noexcept {
    std::uint32_t peak = 0;
    for (std::uint32_t n = 1; n <= slots; ++n) {
        peak = std::max(peak, n * round_drafts(n, widest));
    }
    return peak;
}

// Rows of the widest verification of several requests, their anchors included.
constexpr std::uint32_t shared_round_rows(std::uint32_t slots, std::uint32_t widest,
                                          std::span<const std::uint32_t> shared) noexcept {
    std::uint32_t peak = 0;
    for (std::uint32_t n = 2; n <= slots; ++n) {
        peak = std::max(peak, n * (round_drafts(n, widest, shared) + 1));
    }
    return peak;
}

} // namespace ninfer::runtime
