#pragma once

#include <cstddef>
#include <limits>
#include <stdexcept>

namespace ninfer::models::mistral5 {

struct PipelineTrailLayout {
    std::size_t offset = 0;
    std::size_t stride = 0;
};

// Rebase one rank-zero verification trail into a rank-local trail. `rows` is the number of
// intermediate recurrent states the call writes (tokens - 1). Both ranks must hold the whole
// rollback range; checking only the first child row is not sufficient for a wide lookup round.
[[nodiscard]] inline PipelineTrailLayout
pipeline_trail_layout(std::size_t parent_offset, std::size_t parent_stride,
                      std::size_t parent_bytes, std::size_t child_stride, std::size_t child_bytes,
                      std::size_t rows) {
    if (parent_stride == 0 || child_stride == 0) {
        throw std::logic_error("Mistral 5 pipeline trail has zero stride");
    }
    if (parent_offset % parent_stride != 0) {
        throw std::logic_error("Mistral 5 pipeline trail is not row-aligned");
    }
    if (parent_offset > parent_bytes || rows > (parent_bytes - parent_offset) / parent_stride) {
        throw std::logic_error("Mistral 5 pipeline trail exceeds the rank-zero capacity");
    }
    const std::size_t row = parent_offset / parent_stride;
    if (row > std::numeric_limits<std::size_t>::max() / child_stride) {
        throw std::overflow_error("Mistral 5 pipeline trail offset overflows");
    }
    const std::size_t child_offset = row * child_stride;
    if (child_offset > child_bytes || rows > (child_bytes - child_offset) / child_stride) {
        throw std::logic_error("Mistral 5 pipeline trail exceeds the rank-local capacity");
    }
    return {child_offset, child_stride};
}

} // namespace ninfer::models::mistral5
