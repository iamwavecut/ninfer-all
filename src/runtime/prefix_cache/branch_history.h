#pragma once

#include "runtime/prefix_cache/block_hash.h"
#include "runtime/prefix_cache/retention.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <span>

namespace ninfer::runtime::prefix_cache {

// Predictions have no state or page references. A collision can suggest an
// unnecessary capture, but only the owning cache can verify a restore.
class BranchHistory {
public:
    struct Candidate {
        std::uint32_t position = 0;
        double benefit = 0;
    };

    void clear() noexcept { size_ = 0; }

    // Call once on admission. Looking up an existing prediction cannot renew
    // it. Only a new observation at the same prefix earns another vote.
    // Key receives positions in increasing order so an executor without a
    // precomputed block index can hash the prompt in a single pass.
    template <class Key, class Value>
    [[nodiscard]] std::uint32_t predict(std::uint32_t observed, std::uint32_t from,
                                        std::uint32_t end, Key key, Value value) {
        ++clock_;
        const bool record = observed >= kMinimumTapSeparation && observed < end &&
                            end - observed > 1;
        if (end <= kMinimumTapSeparation || (!size_ && !record)) { return 0; }
        // Reject unrelated histories before hashing long prompts. The full
        // prefix key still includes every token and media identity up to at.
        const auto root = static_cast<std::uint32_t>(key(kMinimumTapSeparation));
        Candidate best;
        const auto rank = [&](std::uint32_t at, double votes) {
            if (at <= from || at >= end || votes < 0.5) { return; }
            const Candidate candidate = value(at, votes);
            if (candidate.benefit > best.benefit) { best = candidate; }
        };
        bool recorded = !record;
        Entry fresh{};
        std::size_t kept = 0;
        for (std::size_t i = 0; i < size_; ++i) {
            auto entry = entries_[i];
            if (!recorded && observed < entry.at) {
                fresh = {observed, root, key(observed), {1, clock_}};
                recorded = true;
            }
            const auto weight = entry.heat.at(clock_, kTurnover);
            if (weight < 0.5) { continue; }
            if (entry.root == root && entry.at < end &&
                (entry.at > from || entry.at == observed) &&
                key(entry.at) == entry.key) {
                if (record && entry.at == observed) {
                    entry.heat.restored(clock_, kTurnover);
                    recorded = true;
                }
                rank(entry.at, entry.heat.at(clock_, kTurnover));
            }
            entries_[kept++] = entry;
        }
        size_ = kept;
        if (!recorded) { fresh = {observed, root, key(observed), {1, clock_}}; }
        if (fresh.at) {
            rank(fresh.at, 1);
            // Do not fill the history with ordinary endpoint hits.
            if (fresh.at > from) { insert(fresh); }
        }
        return best.position;
    }

private:
    // At most eight KiB per cache. Halve the weight after 128 admissions.
    static constexpr std::size_t kTurnover = 256;
    struct Entry {
        std::uint32_t at, root;
        std::uint64_t key;
        ReuseHeat heat;
    };
    void insert(Entry fresh) {
        if (size_ == entries_.size()) {
            auto victim = std::min_element(entries_.begin(), entries_.end(), [&](auto& a, auto& b) {
                return a.heat.at(clock_, kTurnover) < b.heat.at(clock_, kTurnover);
            });
            std::move(victim + 1, entries_.end(), victim);
            --size_;
        }
        auto end = entries_.begin() + size_;
        auto pos = std::lower_bound(entries_.begin(), end, fresh.at,
                                    [](const Entry& a, auto at) { return a.at < at; });
        std::move_backward(pos, end, end + 1);
        *pos = fresh;
        ++size_;
    }
    std::array<Entry, kTurnover> entries_{};
    std::size_t size_ = 0;
    std::uint64_t clock_ = 0;
};

} // namespace ninfer::runtime::prefix_cache
