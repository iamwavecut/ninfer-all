#pragma once
#include "models/qwen3_5/program/internal.h"

#include "models/qwen3_5/program/vision_control.h"

#include "runtime/prefix_cache/tap_planner.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace ninfer::models::qwen3_5::detail {

struct VisionUseSpan {
    std::uint32_t begin               = 0;
    std::uint32_t end                 = 0;
    std::uint32_t prepared_item_index = 0;
    std::uint32_t control_index       = 0;
};

// One pass can use the embeddings of one media item. Compute the same end
// before reserving checkpoints and before encoding, without advancing the session.
[[nodiscard]] inline std::uint32_t vision_chunk_end(std::span<const VisionUseSpan> uses,
                                                    std::uint32_t begin, std::uint32_t end,
                                                    runtime::prefix_cache::PieceGrid pieces) {
    while (!uses.empty() && uses.front().end <= begin) { uses = uses.subspan(1); }
    if (uses.size() < 2 || uses[1].begin >= end) { return end; }
    end = uses[1].begin;
    if (pieces.width && pieces.end_before(end) > begin) { end = pieces.end_before(end); }
    return end;
}

struct VisionPrefillPlan {
    std::shared_ptr<const qwen3_5::VisionControlPlan> control_plan;
    std::shared_ptr<const qwen3_5::VisionControl> control;
    std::vector<VisionUseSpan> uses;
    std::size_t max_merged_count = 0;
};

} // namespace ninfer::models::qwen3_5::detail
