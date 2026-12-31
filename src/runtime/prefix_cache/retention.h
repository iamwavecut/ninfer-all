#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace ninfer::runtime::prefix_cache {

// Two taps closer than this cover too little to pay for a second snapshot and split.
inline constexpr std::uint32_t kMinimumTapSeparation = 64;

// Only keep an additional endpoint above a useful span of history.
inline constexpr std::uint32_t kEndpointAnchorMinimumGainTokens = 1024;

// A turnover is measured in each pool's own work units. Sleeping, inspecting
// victims and probing the same key do not advance it. Only a restore earns heat.
// Keep the fraction until the next hit, even when the policy sees zero whole hits.
struct ReuseHeat {
    double weight = 0;
    std::uint64_t last = 0;

    [[nodiscard]] double at(std::uint64_t now, std::uint64_t turnover) const noexcept {
        if (!weight || now <= last) { return weight; }
        return weight * std::exp2(-2.0 * double(now - last) / double(std::max(turnover, std::uint64_t{1})));
    }

    void restored(std::uint64_t now, std::uint64_t turnover) noexcept {
        weight = std::min(at(now, turnover) + 1.0,
                          double(std::numeric_limits<std::uint32_t>::max()));
        last = now;
    }

    [[nodiscard]] std::uint32_t hits(std::uint64_t now, std::uint64_t turnover) const noexcept {
        return static_cast<std::uint32_t>(at(now, turnover) + 0.5);
    }
};

// A later cut only helps if it saves work beyond the deepest restorable
// ancestor. A grid preserves an existing prefill shape.
[[nodiscard]] constexpr std::uint32_t branch_frontier(std::uint32_t matched,
                                                        std::uint32_t restored,
                                                        std::uint32_t minimum_gain,
                                                        std::uint32_t grid = 0) noexcept {
    const auto at = grid ? matched - matched % grid : matched;
    return at > restored && at - restored >= minimum_gain ? at : 0;
}

} // namespace ninfer::runtime::prefix_cache
