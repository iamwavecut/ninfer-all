#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace ninfer::runtime {

// Extra verification rows per decoding request. On Gemma 4 (RTX 3090), two requests gain
// with one draft each and lose with three. Four lose even with one. Both proposers use
// these limits. A copy after a model proposal counts against the same limit.
constexpr std::uint32_t round_drafts(std::size_t decoding, std::uint32_t widest) noexcept {
    return decoding == 1 ? widest : decoding <= 3 ? std::min(widest, 1U) : 0U;
}

// The rows in all, anchors included, of a round whose drafts a plan divides among its requests
// (SharedRoundPlanner): few, since the executor keeps a CUDA graph of each.
inline constexpr std::array<std::uint32_t, 17> kSharedRoundTotals{
    2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 32, 40, 48, 64};

// The most drafts a request takes where several share a round of up to `rows` rows, anchors
// included, which a plan spends (SharedRoundPlanner): as many as fit for each of them, within
// `caps` (--batch-draft-tokens): a round of two requests, of three and so on, the last cap for every
// larger round.
constexpr std::uint32_t shared_round_drafts(std::size_t decoding, std::uint32_t widest,
                                            std::uint32_t rows,
                                            std::span<const std::uint32_t> caps = {}) noexcept {
    if (decoding < 2) { return widest; }
    const auto each = static_cast<std::uint32_t>(rows / decoding);
    if (!caps.empty()) { widest = std::min(widest, caps[std::min(decoding - 2, caps.size() - 1)]); }
    return each == 0 ? 0U : std::min(widest, each - 1U);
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

} // namespace ninfer::runtime
