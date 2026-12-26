#pragma once

#include "runtime/prefix_cache/block_hash.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace ninfer::runtime::prefix_cache {

// A scheduling-only trie over chained full-block lookup hashes. It owns no KV pages and does not
// certify a hit: the caller still compares tokens, media and state identity before restoring.
class BlockPrefixTree {
public:
    void insert(std::span<const std::uint64_t> hashes) {
        std::size_t node = 0;
        for (const std::uint64_t hash : hashes) {
            auto [it, inserted] = nodes_[node].children.try_emplace(hash, 0);
            if (inserted) {
                const auto next = static_cast<std::uint32_t>(nodes_.size());
                it->second      = next;
                nodes_.emplace_back();
                node = next;
            } else {
                node = it->second;
            }
        }
    }

    // The number of tokens covered by complete matching blocks. A partial block is not a node.
    [[nodiscard]] std::uint32_t longest_prefix(
        std::span<const std::uint64_t> hashes) const noexcept {
        std::size_t node = 0, blocks = 0;
        for (const std::uint64_t hash : hashes) {
            const auto it = nodes_[node].children.find(hash);
            if (it == nodes_[node].children.end()) { break; }
            node = it->second;
            ++blocks;
        }
        const std::size_t tokens = blocks * kBlockTokens;
        return tokens > std::numeric_limits<std::uint32_t>::max()
                   ? std::numeric_limits<std::uint32_t>::max()
                   : static_cast<std::uint32_t>(tokens);
    }

    void clear() {
        nodes_.clear();
        nodes_.emplace_back();
    }

private:
    struct Node {
        std::unordered_map<std::uint64_t, std::uint32_t> children;
    };
    std::vector<Node> nodes_{Node{}};
};

// Highest cache benefit first; equal benefits and an all-zero vector retain FIFO order.
[[nodiscard]] inline std::size_t
cache_aware_choice(std::span<const std::uint32_t> scores) {
    if (scores.empty()) { throw std::invalid_argument("cache-aware admission needs a request"); }
    std::size_t best = 0;
    for (std::size_t i = 1; i < scores.size(); ++i) {
        if (scores[i] > scores[best]) { best = i; }
    }
    return best;
}

} // namespace ninfer::runtime::prefix_cache
