#pragma once

#include "ninfer/base.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace ninfer::runtime {

// Continue a token suffix that repeats with a constant period. The reversed suffix's Z array
// finds the longest periodic prefix for every candidate period in one linear scan. Three full
// periods (four tokens for a one-token period) are required, so isolated repeated punctuation
// does not become a proposal. Verification remains authoritative: a wrong continuation only
// costs a round and never changes the committed output.
class SuffixDraft {
public:
    static std::uint32_t propose(std::span<const TokenId> ledger, std::uint32_t most,
                                 TokenId* out) noexcept {
        if (most == 0 || out == nullptr || ledger.size() < 4) { return 0; }
        constexpr std::size_t kMaximumPeriod = 64;
        constexpr std::size_t kWindow       = 4 * kMaximumPeriod;
        const std::size_t window            = std::min(ledger.size(), kWindow);
        std::array<TokenId, kWindow> reversed{};
        std::array<std::size_t, kWindow + 1> z{};
        for (std::size_t i = 0; i < window; ++i) {
            reversed[i] = ledger[ledger.size() - 1 - i];
        }
        // Z[i] is the longest common prefix of reversed and reversed+i. A prefix of length
        // period+Z[period] therefore has that period. The scan is linear in the bounded window.
        for (std::size_t i = 1, left = 0, right = 0; i < window; ++i) {
            if (i < right) { z[i] = std::min(right - i, z[i - left]); }
            while (i + z[i] < window && reversed[z[i]] == reversed[i + z[i]]) { ++z[i]; }
            if (i + z[i] > right) {
                left  = i;
                right = i + z[i];
            }
        }
        std::size_t best_length = 0, best_period = 0;
        for (std::size_t period = 1; period <= kMaximumPeriod && period < window; ++period) {
            const std::size_t required = period == 1 ? 4 : 3 * period;
            if (required > window) { continue; }
            const std::size_t length = period + z[period];
            if (length < required) { continue; }
            if (length > best_length ||
                (length == best_length && (best_period == 0 || period < best_period))) {
                best_length = length;
                best_period = period;
            }
        }
        if (best_period == 0) { return 0; }
        for (std::uint32_t j = 0; j < most; ++j) {
            out[j] = ledger[ledger.size() - best_period + (j % best_period)];
        }
        return most;
    }
};

} // namespace ninfer::runtime
