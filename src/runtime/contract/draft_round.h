#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace ninfer::runtime {

// Extra verification rows per decoding request of an Engine whose rounds no plan divides
// (shared_round_drafts otherwise): on Gemma 4 (RTX 3090) two requests gained with one draft each
// and lost with three, four lost even with one. A copy after a model proposal counts against the
// same limit.
constexpr std::uint32_t round_drafts(std::size_t decoding, std::uint32_t widest) noexcept {
    return decoding == 1 ? widest : decoding <= 3 ? std::min(widest, 1U) : 0U;
}

// The rows in all, anchors included, of a round whose drafts a plan divides among its requests
// (SharedRoundPlanner): few, since the executor keeps a CUDA graph of each.
inline constexpr std::array<std::uint32_t, 17> kSharedRoundTotals{
    2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 32, 40, 48, 64};

// The most drafts a request takes where several share a round of up to `rows` rows, anchors
// included, which a plan divides (SharedRoundPlanner, whose limit() keeps the round within them):
// an even share, rounded up so that the plan can spend every row, within `caps`
// (--batch-draft-tokens): a round of two requests, of three and so on, the last cap for every
// larger round. `uniform`: every request verifies the round's width, so that the share is rounded
// down.
constexpr std::uint32_t shared_round_drafts(std::size_t decoding, std::uint32_t widest,
                                            std::uint32_t rows,
                                            std::span<const std::uint32_t> caps = {},
                                            bool uniform                        = false) noexcept {
    if (decoding < 2) { return widest; }
    if (rows <= decoding) { return 0; }
    const auto requests = static_cast<std::uint32_t>(decoding);
    const auto each     = (rows - requests + (uniform ? 0U : requests - 1U)) / requests;
    if (!caps.empty()) { widest = std::min(widest, caps[std::min(decoding - 2, caps.size() - 1)]); }
    return std::min(widest, each);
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

// Acceptance-adaptive width for host context proposals. A wide proposal is tried first;
// a mismatch contracts it to the accepted prefix, and three complete rounds at a narrower
// width probe twice as wide again. Short source endings are not treated as mismatches.
class ContextAdaptiveWidth {
public:
    void reset() noexcept {
        selected_ = 0;
        streak_   = 0;
    }

    [[nodiscard]] std::uint32_t select(std::uint32_t maximum) const noexcept {
        if (maximum == 0) { return 0; }
        return selected_ == 0 ? maximum : std::min(selected_, maximum);
    }

    void observe(std::uint32_t proposed, std::uint32_t accepted,
                 std::uint32_t maximum) noexcept {
        if (maximum == 0 || proposed == 0) { return; }
        proposed = std::min(proposed, maximum);
        accepted = std::min(accepted, proposed);
        const std::uint32_t current = select(maximum);
        if (accepted < proposed) {
            selected_ = std::max(1U, accepted);
            streak_   = 0;
            return;
        }
        // A source that ended before the selected width supplies no tail evidence.
        if (proposed != current || selected_ == 0 || selected_ >= maximum) { return; }
        if (streak_ < 3) { ++streak_; }
        if (streak_ == 3) {
            selected_ = selected_ > maximum / 2 ? maximum : std::min(maximum, selected_ * 2);
            streak_   = 0;
        }
    }

private:
    std::uint32_t selected_ = 0; // zero: probe the configured maximum
    std::uint8_t streak_    = 0;
};

} // namespace ninfer::runtime
