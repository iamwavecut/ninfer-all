#pragma once

#include "core/image_blocks.h"
#include "core/stage_plan.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>

namespace ninfer::models::mistral5 {

// The part of one rank's state image that grows with the context, and the part that does not.
// `fixed_bytes` is the rank-local recurrent state plus any sealed-cache edge stores.
struct PipelineImageRank {
    std::uint64_t position_bytes = 0;
    std::uint64_t fixed_bytes    = 0;
};

struct PipelineImageLayout {
    std::uint64_t bytes        = 0;
    std::uint64_t stable_bytes = 0;
};

// Whether every rank can grant its pages before any rank maps them. Snapshot and image
// backing uses this as a preflight: a rank that cannot grant must not leave its peer with a
// partially admitted grant. An empty set is invalid; a rank without a page pool is not passed here.
[[nodiscard]] inline bool pipeline_page_grants_fit(std::span<const bool> ranks) {
    if (ranks.empty()) { throw std::invalid_argument("a pipeline page grant needs a rank"); }
    for (const bool can_reserve : ranks) {
        if (!can_reserve) { return false; }
    }
    return true;
}

// The lowest position any rank moved back to since its last image take or load. `ImageFloors`
// uses UINT32_MAX for no floor; taking every rank and keeping the minimum is conservative. A
// rank that has not moved back must not hide another rank's rewind and make stale KV pages
// eligible for host-page reuse.
[[nodiscard]] inline std::uint32_t take_pipeline_image_floor(std::span<ImageFloors*> ranks,
                                                             std::uint32_t sequence) {
    if (ranks.empty()) { throw std::invalid_argument("a pipeline image floor needs a rank"); }
    for (const ImageFloors* rank : ranks) {
        if (!rank) { throw std::invalid_argument("a pipeline image floor has no rank state"); }
    }
    std::uint32_t out = std::numeric_limits<std::uint32_t>::max();
    for (ImageFloors* rank : ranks) {
        const std::uint32_t floor = rank->take(sequence);
        if (floor < out) { out = floor; }
    }
    return out;
}

namespace detail {

inline std::uint64_t image_add(std::uint64_t a, std::uint64_t b) {
    if (b > std::numeric_limits<std::uint64_t>::max() - a) {
        throw std::overflow_error("Mistral 5 pipeline image size overflow");
    }
    return a + b;
}

inline std::uint64_t image_mul(std::uint64_t a, std::uint64_t b) {
    if (a != 0 && b > std::numeric_limits<std::uint64_t>::max() / a) {
        throw std::overflow_error("Mistral 5 pipeline image size overflow");
    }
    return a * b;
}

} // namespace detail

// The size of one image shared by the pipeline ranks. The image starts with every rank's whole
// image blocks, rank by rank, and only then carries each rank's remaining rows, edges and recurrent
// state. Consequently `stable_bytes` is a prefix of the image, including when the ranks' row sizes
// differ. The store shares only complete pages of that prefix.
[[nodiscard]] inline PipelineImageLayout
pipeline_image_layout(std::span<const PipelineImageRank> ranks, std::uint32_t position,
                      bool blocks) {
    if (ranks.empty()) { throw std::invalid_argument("a pipeline image needs a rank"); }
    const std::uint32_t whole            = blocks ? whole_image_blocks(position) : 0;
    const std::uint64_t stable_positions = std::uint64_t(whole) * kImageBlockTokens;
    PipelineImageLayout out;
    for (const PipelineImageRank& rank : ranks) {
        const std::uint64_t bytes =
            detail::image_add(detail::image_mul(rank.position_bytes, position), rank.fixed_bytes);
        out.bytes        = detail::image_add(out.bytes, bytes);
        out.stable_bytes = detail::image_add(
            out.stable_bytes, detail::image_mul(rank.position_bytes, stable_positions));
    }
    return out;
}

// Visit the parts of a shared image in their on-host order. A block is a whole 1024-position block;
// `std::nullopt` is the rank's remaining rows, edge stores and recurrent state. Keeping this order
// in one host-side helper makes the save and load paths identical and testable without a device.
template <class Fn>
void for_each_pipeline_image_part(std::size_t rank_count, std::uint32_t position, bool blocks,
                                  Fn&& fn) {
    if (rank_count == 0) { throw std::invalid_argument("a pipeline image needs a rank"); }
    const std::uint32_t whole = blocks ? whole_image_blocks(position) : 0;
    for (std::uint32_t block = 0; block < whole; ++block) {
        for (std::size_t rank = 0; rank < rank_count; ++rank) { fn(rank, block); }
    }
    for (std::size_t rank = 0; rank < rank_count; ++rank) { fn(rank, std::nullopt); }
}

// Rank-local layouts are part of a persistent image's identity. A single-stage profile keeps its
// existing spelling; a pipeline adds its stages and every exclusive boundary, so two cuts with
// the same aggregate byte count can never share a record or disk directory.
[[nodiscard]] inline std::string pipeline_cache_identity(const StagePlan& stages) {
    if (stages.single_stage()) { return {}; }
    std::string out = "-pp" + std::to_string(stages.stages());
    for (const std::uint32_t end : stages.boundaries()) { out += "-" + std::to_string(end); }
    return out;
}

} // namespace ninfer::models::mistral5
