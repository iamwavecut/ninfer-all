#pragma once

#include "ninfer/base.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace ninfer::runtime::prefix_cache {

// A compressed token trie for immutable checkpoints. An edge borrows a slice
// of one descendant by index. The owner appends entries and invalidates the
// index when it compacts them. Relocating the array alone is harmless.
// Token matches identify candidates only. Media and state compatibility,
// and whether a whole checkpoint can serve the prompt, belong to the caller.
class PrefixTree {
public:
    void clear() noexcept {
        nodes_.clear();
        indexed_ = 0;
    }

    // Visit the common length with each potentially useful checkpoint. A
    // restore needs a whole path. An edit also needs the first mismatch
    // inside an edge, even if no state exists there yet.
    template <class Entries, class Visit>
    void match(const Entries& entries, std::span<const TokenId> prompt, bool partial, Visit visit) {
        if (entries.empty() || prompt.empty()) { return; }
        try {
            if (nodes_.empty()) { nodes_.emplace_back(); }
            for (; indexed_ < entries.size(); ++indexed_) { insert(entries, indexed_); }
        } catch (...) {
            clear();
            throw;
        }
        struct Step {
            std::size_t node;
            std::uint32_t common;
        };
        std::vector<Step> work{{0, 0}};
        while (!work.empty()) {
            const auto [index, common] = work.back();
            work.pop_back();
            const auto& node = nodes_[index];
            for (const auto i : node.ends) { visit(i, common); }
            for (const auto child : node.children) {
                const auto& edge = nodes_[child];
                const auto at = common < node.depth
                    ? common : compare(entries[edge.source].tokens, prompt, common, edge.depth);
                if (at && (partial || at == edge.depth)) { work.push_back({child, at}); }
            }
        }
    }

private:
    struct Node {
        std::size_t source = 0;
        std::uint32_t depth = 0;
        std::vector<std::size_t> children, ends;
    };

    static std::uint32_t compare(std::span<const TokenId> a, std::span<const TokenId> b,
                                 std::uint32_t start, std::uint32_t end) {
        const auto limit = std::min<std::size_t>(b.size(), end);
        const auto stop = std::mismatch(a.begin() + start, a.begin() + limit, b.begin() + start);
        return static_cast<std::uint32_t>(stop.first - a.begin());
    }

    template <class Entries>
    void insert(const Entries& entries, std::size_t source) {
        const auto& tokens = entries[source].tokens;
        std::size_t at = 0;
        while (nodes_[at].depth < tokens.size()) {
            const auto start = nodes_[at].depth;
            auto& children = nodes_[at].children;
            const auto next = std::find_if(children.begin(), children.end(), [&](auto i) {
                return entries[nodes_[i].source].tokens[start] == tokens[start];
            });
            if (next == children.end()) {
                children.push_back(nodes_.size());
                nodes_.push_back({source, static_cast<std::uint32_t>(tokens.size()), {}, {source}});
                return;
            }
            const auto child = *next;
            const auto depth = nodes_[child].depth;
            const auto common = compare(entries[nodes_[child].source].tokens, tokens, start, depth);
            if (common == depth) {
                at = child;
            } else {
                at = *next = nodes_.size();
                nodes_.push_back({source, common, {child}, {}});
            }
        }
        nodes_[at].ends.push_back(source);
    }

    std::vector<Node> nodes_;
    std::size_t indexed_ = 0;
};

} // namespace ninfer::runtime::prefix_cache
