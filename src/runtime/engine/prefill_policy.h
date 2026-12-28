#pragma once

#include "runtime/contract/execution.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace ninfer::runtime {

struct PrefillPriority {
    std::size_t remaining;
    std::uint64_t tie; // admission ID or lane, as specified by the scheduler
    std::uint32_t skips = 0;
    bool owns_media = false;

    [[nodiscard]] static constexpr PrefillPriority prompt(
        std::size_t count, std::size_t processed, std::uint64_t id,
        std::uint32_t age = 0, bool media = false) noexcept {
        return {count - std::min(count, processed), id, age, media};
    }

    [[nodiscard]] constexpr bool operator<(const PrefillPriority& other) const noexcept {
        if (owns_media != other.owns_media) { return owns_media; }
        if (skips >= kPrefillMaxSkip || other.skips >= kPrefillMaxSkip) {
            if (skips != other.skips) { return skips > other.skips; }
        } else if (remaining != other.remaining) {
            return remaining < other.remaining;
        }
        return tie < other.tie;
    }
};

// Keep one lane available for interactive work only when every other lane is computing
// a long prompt. A cached prompt is classified by the tokens still to be evaluated.
[[nodiscard]] constexpr bool reserve_short_prefill_lane(std::size_t lanes,
                                                       std::size_t long_prefills) noexcept {
    return lanes > 1 && long_prefills == lanes - 1;
}

[[nodiscard]] constexpr bool is_long_prefill(std::size_t tokens, std::size_t reused,
                                            std::uint32_t chunk_tokens) noexcept {
    return tokens - std::min(tokens, reused) > std::uint64_t{4} * std::max(chunk_tokens, 1U);
}

// Charge the actual work of a step. Only the single-chunk scheduler caps its unit.
[[nodiscard]] constexpr std::uint32_t prefill_delay(std::uint32_t rounds,
                                                    std::uint32_t chunk_tokens,
                                                    std::uint32_t unit_tokens) noexcept {
    const std::uint64_t chunk = std::max(chunk_tokens, 1U);
    return static_cast<std::uint32_t>(std::max<std::uint64_t>(
        1, (std::uint64_t(rounds) * unit_tokens + chunk - 1) / chunk));
}

} // namespace ninfer::runtime
