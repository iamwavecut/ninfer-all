#pragma once

#include "ninfer/observability/snapshot.h"
#include "runtime/contract/session_digest.h"
#include "runtime/prefix_cache/prefix_index.h"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace ninfer::runtime::prefix_cache {

// A lane reports its last completed session only while the endpoint is still in the tree.
// These generation-checked references neither pin pages nor affect eviction priorities.
class Session {
public:
    void capture(const PrefixCacheIndex& index, SnapshotRef endpoint,
                 std::span<const SnapshotRef> taps, std::span<const TokenId> tokens) {
        *this = {};
        if (!index.valid(endpoint)) { return; }
        const auto frontier = index.snapshot(endpoint).frontier;
        if (tokens.size() < frontier || tokens.size() - frontier > 1) { return; }

        SessionDigest digest;
        std::uint32_t cursor = 0;
        // Taps are published in prompt order. A tap may already have been reclaimed.
        for (const SnapshotRef tap : taps) {
            if (!index.valid(tap)) { continue; }
            const auto at = index.snapshot(tap).frontier;
            if (at <= cursor || at >= frontier) { continue; }
            digest.append(tokens.subspan(cursor, at - cursor));
            checkpoints_.push_back({tap, {at, digest.hex()}});
            cursor = at;
        }
        digest.append(tokens.subspan(cursor, frontier - cursor));
        checkpoints_.push_back({endpoint, {frontier, digest.hex()}});
        digest.append(tokens.subspan(frontier));
        digest_ = digest.hex();
        depth_ = static_cast<std::uint32_t>(tokens.size());
        if (depth_ > frontier) { sampled_ = tokens.back(); }
        endpoint_ = endpoint;
    }

    [[nodiscard]] SlotState state(const PrefixCacheIndex& index) const {
        if (!index.valid(endpoint_)) { return {}; }
        SlotState out;
        out.retained       = true;
        out.prompt_tokens  = depth_;
        out.cached_tokens  = depth_;
        out.session_digest = digest_;
        for (const auto& entry : checkpoints_) {
            if (index.valid(entry.ref)) { out.checkpoints.push_back(entry.checkpoint); }
        }
        return out;
    }

    [[nodiscard]] SnapshotRef endpoint() const noexcept { return endpoint_; }
    [[nodiscard]] std::optional<TokenId> sampled() const noexcept { return sampled_; }

    [[nodiscard]] std::vector<SnapshotRef> snapshots(const PrefixCacheIndex& index) const {
        std::vector<SnapshotRef> refs;
        if (index.valid(endpoint_)) {
            for (const auto& entry : checkpoints_) {
                if (index.valid(entry.ref)) { refs.push_back(entry.ref); }
            }
        }
        return refs;
    }

    [[nodiscard]] bool references(SnapshotRef snapshot) const noexcept {
        return std::any_of(checkpoints_.begin(), checkpoints_.end(),
                           [&](const Entry& entry) { return entry.ref == snapshot; });
    }

private:
    struct Entry {
        SnapshotRef ref;
        SlotCheckpoint checkpoint;
    };

    SnapshotRef endpoint_;
    std::optional<TokenId> sampled_;
    std::uint32_t depth_ = 0;
    std::string digest_;
    std::vector<Entry> checkpoints_;
};

} // namespace ninfer::runtime::prefix_cache
