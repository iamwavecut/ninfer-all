#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace ninfer::models::qwen4_exp {

// Above this many columns a pass can switch from vector to matrix products. One MTP
// verification packs all of its rows, including one anchor per row, into that pass.
inline constexpr std::int32_t kVectorTokens = 8;

// A lone sequence keeps its own width. With device experts, avoid a matrix verification
// of several rows: even a one-ULP difference can turn a winning logit into a tie.
[[nodiscard]] constexpr std::uint32_t device_mtp_drafts(std::size_t rows, std::uint32_t limit) {
    if (rows <= 1) { return limit; }
    const auto columns = static_cast<std::uint32_t>(std::size_t(kVectorTokens) / rows);
    return columns > 1 ? std::min(limit, columns - 1) : 0;
}

// The automatic limit stays at 31. Only explicit wider lookups can earn a longer
// round, and only while they copy full rounds from the prompt.
inline constexpr std::uint32_t kAutomaticLookupDrafts = 31;

struct CopyWindow {
    bool copying = false;

    [[nodiscard]] std::uint32_t limit(std::uint32_t found, std::uint32_t width,
                                      std::size_t source, std::size_t prompt) const {
        if (copying && found == width && source <= prompt && found <= prompt - source) {
            return found;
        }
        return std::min(found, kAutomaticLookupDrafts);
    }

    void observe(std::uint32_t proposed, std::uint32_t accepted) {
        copying = proposed >= kAutomaticLookupDrafts && accepted == proposed;
    }
};

} // namespace ninfer::models::qwen4_exp
