#pragma once

#include "runtime/prefix_cache/block_hash.h"
#include "runtime/prefix_cache/retention.h"

#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace ninfer::runtime::prefix_cache {

// Prompt boundary facts supplied by the Frontend (docs/maintainer/hybrid-prefix-cache-spec.md
// §7.1). Positions are exact token frontiers.
enum class TapHintKind : std::uint8_t {
    Explicit,         // client-named breakpoint (explicit-evidence protocol / PromptInput marker)
    GenerationOpener, // start of the final assistant generation opener
    Structural,       // end of tools, end of the leading System/Developer block
    // A protocol-automatic marker (OpenAI default prompt caching, Anthropic request-level
    // cache_control). Planned like a structural boundary, but it marks the conversation's latest
    // turn rather than a prefix conversations share, so its snapshot can be superseded.
    Automatic,
    MessageBoundary, // any message boundary; used to snap ladder taps
};

struct TapHint {
    std::uint32_t position = 0;
    TapHintKind kind       = TapHintKind::MessageBoundary;
};

// Half-open token span in which no resume point may lie (a media item's tokens, media_exclusion).
struct TapExclusion {
    std::uint32_t begin = 0;
    std::uint32_t end   = 0;
};

// The exclusion of a media item whose tokens are [begin, end): the item's span, extended to the end
// of the block the item begins in. A block's key carries every item that begins before the block's
// end, and a snapshot's tail, the tokens past its last full block, is compared as tokens alone,
// where media tokens are placeholders. A frontier inside the block an item begins in would leave
// that item in no key, so two prompts that differ only in that item would share the snapshot.
[[nodiscard]] constexpr TapExclusion media_exclusion(std::uint32_t begin,
                                                     std::uint32_t end) noexcept {
    const std::uint32_t block_end = (begin / kBlockTokens + 1U) * kBlockTokens;
    return TapExclusion{begin, end > block_end ? end : block_end};
}

// Whether a frontier lies inside an exclusion. Both ends of a span are valid frontiers.
[[nodiscard]] constexpr bool inside_exclusion(std::uint32_t frontier,
                                              std::span<const TapExclusion> exclusions) noexcept {
    for (const TapExclusion& span : exclusions) {
        if (span.begin < frontier && frontier < span.end) { return true; }
    }
    return false;
}

// How the prefill loop realizes a tap.
enum class TapPlacement : std::uint8_t {
    // Snapshot exactly at `position`: semantic boundaries where a later prompt is expected to
    // diverge. A text chunk on one device writes the state there in its pass (up to four taps a
    // chunk); otherwise the chunk is split at `position`.
    Exact,
    // Snapshot at a prefill chunk boundary instead of splitting: at the end of the chunk that
    // reaches `position`, or at the start of the prompt's final chunk when `position` lies in it.
    // A split costs one more forward pass, an in-pass tap one more Gated DeltaNet call a layer,
    // a chunk boundary nothing.
    Flexible,
};

struct PlannedTap {
    std::uint32_t position = 0;
    TapPlacement placement = TapPlacement::Exact;
    // A boundary later prompts may share across conversations (a client breakpoint or a
    // structural boundary): its snapshot is published as SnapshotKind::Boundary, superseded only
    // while no other conversation has continued from it.
    bool boundary = false;
    // An Exact tap that settle_flexible_taps made of flexible ones: no request asks for the hidden
    // state there.
    bool settled = false;
    // The optional gap filler is the first point. Do not spend a waiter's
    // time on a speculative state when its actual branch is known.
    bool spare = false;

    [[nodiscard]] friend bool operator==(PlannedTap, PlannedTap) noexcept = default;
};

inline void prioritize_peer(std::vector<PlannedTap>& taps, std::size_t next,
                            std::uint32_t cursor, std::uint32_t target) {
    if (!next && !taps.empty() && taps.front().spare &&
        taps.front().position > cursor && taps.front().position <= target) {
        taps.erase(taps.begin());
    }
}

// Chunks in flight update one recurrent state. Drain at a checkpoint before
// any later chunk can overwrite it. An interior exact tap stays in its own
// chunk so the in-pass capture can take it without changing chunk widths.
[[nodiscard]] constexpr std::uint32_t pipeline_span(std::uint32_t cursor,
                                                    std::uint32_t remaining,
                                                    std::uint32_t chunk, PlannedTap tap) {
    if (remaining <= chunk || !chunk) { return remaining; }
    if (tap.position <= cursor) { return chunk; }
    const auto distance = tap.position - cursor;
    if (tap.placement == TapPlacement::Exact) {
        const auto whole = distance - distance % chunk;
        return whole == 0 ? chunk : whole < remaining ? whole : remaining;
    }
    // A flexible tap in the final chunk belongs at the previous chunk end.
    const auto full = (remaining - 1) / chunk;
    const auto count = (distance - 1) / chunk + 1;
    return (count < full ? count : full) * chunk;
}

// Save a complete history point on each rank's stream before issuing the
// next head. Exact taps stay inside a single chunk. When that chunk ends
// the prompt, its head can follow the earlier heads without a drain.
struct PipelineStep {
    std::uint32_t tokens;
    bool stream_copy = false;
    bool last_chunk_taps = false;
};

[[nodiscard]] constexpr PipelineStep pipeline_step(std::uint32_t cursor,
                                                    std::uint32_t remaining,
                                                    std::uint32_t chunk,
                                                    std::span<const PlannedTap> taps,
                                                    bool stream_copy) {
    if (taps.empty()) { return {remaining}; }
    if (!stream_copy || chunk < kMinimumTapSeparation || remaining <= chunk ||
        chunk % kBlockTokens || cursor % kBlockTokens) {
        return {pipeline_span(cursor, remaining, chunk, taps.front())};
    }
    const auto last_start = cursor + ((remaining - 1) / chunk) * chunk;
    for (const auto& tap : taps) {
        if (tap.placement == TapPlacement::Exact) {
            if (tap.position > last_start && tap.position < cursor + remaining) {
                return {remaining, true, true};
            }
            return {pipeline_span(cursor, remaining, chunk, tap), true};
        }
    }
    return {remaining, true};
}

// A flexible tap in the final chunk belongs at the preceding chunk end.
// Several hints can name the same state. Do not consume an exact boundary.
[[nodiscard]] constexpr std::size_t pipeline_history(std::span<const PlannedTap> taps,
                                                      std::uint32_t frontier,
                                                      std::uint32_t prompt_tokens,
                                                      std::uint32_t chunk) {
    std::size_t n = 0;
    for (const auto& tap : taps) {
        if (tap.placement == TapPlacement::Exact ||
            (tap.position > frontier && prompt_tokens - frontier > chunk)) { break; }
        ++n;
    }
    return n;
}

// A small change at the end of a prompt can move by a token when the
// client edits the same field again. Prefer a complete KV block there.
// Keep a measured cut inside an earlier message, or when rounding would
// lose the minimum gain. A match up to the logits token can be a retry.
[[nodiscard]] constexpr std::uint32_t predicted_tap(std::uint32_t matched, std::uint32_t end,
                                                     std::uint32_t from, std::uint32_t gain) {
    if (!matched || matched >= end) { return 0; }
    if (end - matched > 1 && end - matched < kMinimumTapSeparation) {
        // Even an edit on a block boundary can move into the preceding block.
        const auto at = branch_frontier(matched - 1, from, gain, kBlockTokens);
        if (at) { return at; }
    }
    return branch_frontier(matched, from, gain);
}

// Read rendered message ends from newest to oldest. Count a boundary even
// when a stronger hint already reserves it. A retry then meets the same grid.
struct MessageGrid {
    std::uint32_t previous;
    std::uint64_t gap;

    bool take(std::uint32_t at) {
        if (!at || at >= previous || previous - at < gap) { return false; }
        previous = at;
        gap *= 2; // The accepted gap fits in 32 bits.
        return true;
    }
};

template <class Offer>
void message_points(std::span<const TapHint> hints, std::uint32_t end, std::uint32_t spacing,
                    std::uint32_t count, Offer offer) {
    MessageGrid grid{end, spacing};
    for (auto it = hints.rbegin(); count && it != hints.rend(); ++it) {
        if (it->kind != TapHintKind::MessageBoundary || !grid.take(it->position)) { continue; }
        --count;
        if (!offer(it->position)) { break; }
    }
}

// Absolute positions let a retry that resumes inside a stride meet the
// original prompt again. Advance in 64 bits even near the token limit.
template <class Offer>
void progress_points(std::uint32_t from, std::uint32_t end, std::uint32_t stride, Offer offer) {
    if (!stride || from >= end) { return; }
    for (auto at = std::uint64_t{from - from % stride} + stride; at < end; at += stride) {
        if (!offer(static_cast<std::uint32_t>(at))) { break; }
    }
}

struct TapPlannerConfig {
    std::uint32_t max_new_taps   = 8;
    std::uint32_t ladder_tokens  = 4096;
    std::uint32_t min_gap_tokens = 1024;
    std::uint32_t chunk_tokens   = 0;
    std::uint32_t progress_tokens = 0;
    std::optional<std::uint32_t> message_spacing;
    std::uint32_t message_limit = 0;
    std::optional<std::uint32_t> history_limit;
};

// A newly completed page may already be in the tree from a different
// prefill schedule. An exact retry must pair its hidden state with the KV
// computed on that pass. Only the private tail stays with its own image.
[[nodiscard]] constexpr bool private_retry_tail(std::uint32_t from, std::uint32_t end) {
    return from != 0 && from < end && from / kBlockTokens == end / kBlockTokens;
}

// A partial tail needs its complete block before the producer finishes.
// A waiting sibling can use a block boundary as soon as prefill reaches it.
[[nodiscard]] constexpr bool publishes_in_prefill(std::uint32_t at, std::uint32_t end) {
    return at <= end - end % kBlockTokens;
}

// A short final question after an edited message can share the previous
// message. Reuse the existing opener tap for it, without adding a split.
[[nodiscard]] std::uint32_t preceding_message(std::span<const TapHint> hints,
                                                std::uint32_t matched, std::uint32_t end);

// Returns taps sorted by position with base < position <= prompt_tokens - 1, outside every
// exclusion and not near an existing snapshot frontier on the matched path. Priority: Explicit,
// GenerationOpener, Structural, then the flexible prompt tail and geometric history ladder
// (prompt_tokens - G * 2^k, snapped back to a message boundary when one lies within the gap).
// A snapshot serves every prompt diverging after it, so proximity only makes a later tap redundant:
// semantic boundaries (opener, structural) closer than kMinimumTapSeparation keep only the
// earliest, and a non-Explicit, non-ladder candidate is dropped when an accepted tap, an existing
// snapshot or the base lies at most kMinimumTapSeparation before it. Ladder taps keep
// min_gap_tokens spacing on both sides.
[[nodiscard]] std::vector<PlannedTap> plan_taps(std::uint32_t prompt_tokens, std::uint32_t base,
                                                std::span<const TapHint> hints,
                                                std::span<const std::uint32_t> existing_frontiers,
                                                std::span<const TapExclusion> exclusions,
                                                const TapPlannerConfig& config);

// The piece ends of a prompt whose steps may take several pieces of `width` tokens: every `width`
// positions from `origin`, where a step began.
struct PieceGrid {
    std::uint32_t origin = 0;
    std::uint32_t width  = 0;

    // The first piece end past `position`.
    [[nodiscard]] constexpr std::uint32_t end_after(std::uint32_t position) const noexcept {
        return origin + ((position - origin) / width + 1U) * width;
    }

    // The last piece end, or the origin, at or before `position`.
    [[nodiscard]] constexpr std::uint32_t end_before(std::uint32_t position) const noexcept {
        return origin + (position - origin) / width * width;
    }
};

// Settles the flexible taps of `taps` from `next` on that a prompt taken one piece a step realizes
// at a piece end inside (`cursor`, `step_end`), the step of several pieces ahead: each becomes an
// Exact tap there, so such a step leaves the snapshots of the shorter ones. Those it realizes at
// `step_end` or later stay flexible. `last_capture` is the lane's latest snapshot.
void settle_flexible_taps(std::vector<PlannedTap>& taps, std::size_t next, PieceGrid grid,
                          std::uint32_t cursor, std::uint32_t step_end, std::uint32_t prompt_tokens,
                          std::uint32_t last_capture, std::span<const TapExclusion> exclusions);

} // namespace ninfer::runtime::prefix_cache
