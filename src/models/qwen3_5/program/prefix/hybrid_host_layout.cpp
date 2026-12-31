#include "models/qwen3_5/program/prefix/hybrid_host_layout.h"

#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::models::qwen3_5::detail {
namespace {

// Slab records start on page boundaries so every DMA run begins aligned.
constexpr std::size_t kSlabAlignment = 4096;

std::size_t align_slab(std::size_t bytes) {
    if (bytes > std::numeric_limits<std::size_t>::max() - (kSlabAlignment - 1U)) {
        throw std::overflow_error("hybrid Host slab size overflows");
    }
    return (bytes + kSlabAlignment - 1U) / kSlabAlignment * kSlabAlignment;
}

} // namespace

HybridHostLayout plan_hybrid_host_layout(const KVPageGeometry& text, const KVPageGeometry* backend,
                                         const StateImageHostLayout& image) {
    const auto image_bytes = image.image_bytes;
    if (image_bytes == 0) { throw std::invalid_argument("hybrid Host layout has no StateImage"); }
    HybridHostLayout out;
    out.text                = plan_host_kv_page_layout(text);
    std::size_t bytes       = out.text.page_stride;
    out.block_record_bytes = out.text.page_stride;
    out.text_payload       = plan_host_kv_transfer_work(out.text, 1, 1).payload_bytes;
    out.image_payload      = state_image_transfer_work(image).payload_bytes;
    if (backend != nullptr) {
        out.backend        = plan_host_kv_page_layout(*backend);
        out.backend_offset = align_slab(bytes);
        bytes              = out.backend_offset + out.backend->page_stride;
        out.block_record_bytes += out.backend->page_stride;
        out.backend_payload = plan_host_kv_transfer_work(*out.backend, 1, 1).payload_bytes;
    }
    out.slab_bytes          = align_slab(bytes);
    out.image_bytes         = image_bytes;
    const std::size_t slabs = 1U + (image_bytes - 1U) / out.slab_bytes;
    if (slabs > std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("hybrid StateImage slab count exceeds uint32");
    }
    out.image_slabs = static_cast<std::uint32_t>(slabs);
    return out;
}

std::uint32_t hybrid_host_slabs(const HybridHostLayout& layout, std::uint64_t budget_bytes,
                                std::optional<std::uint32_t> images) {
    if (!budget_bytes && !images.value_or(0)) { return 0; }
    if (!layout.slab_bytes || (images.value_or(0) && !layout.image_slabs)) {
        throw std::logic_error("hybrid Host layout is empty");
    }
    if (images) {
        const auto limit = std::numeric_limits<std::uint32_t>::max() / 2U;
        const auto states = std::uint64_t{*images} * layout.image_slabs;
        const auto blocks = budget_bytes / layout.slab_bytes;
        if (states > limit || blocks > limit - states ||
            states + blocks > std::numeric_limits<std::size_t>::max() / layout.slab_bytes) {
            throw std::overflow_error("separate Host capacities exceed the hybrid slab range");
        }
        return static_cast<std::uint32_t>(states + blocks);
    }
    const std::uint64_t slabs   = budget_bytes / layout.slab_bytes;
    const std::uint64_t minimum = static_cast<std::uint64_t>(layout.image_slabs) + 2U;
    if (slabs < minimum) {
        const std::uint64_t minimum_mib = (minimum * layout.slab_bytes + (1ULL << 20U) - 1U) >> 20U;
        throw std::invalid_argument(
            "--host-cache-mib is too small for the hybrid prefix cache: one state snapshot needs " +
            std::to_string(minimum_mib) + " MiB; use at least that or 0 to disable the Host tier");
    }
    if (slabs > std::numeric_limits<std::uint32_t>::max() / 2U) {
        throw std::overflow_error("hybrid Host slab count is not representable");
    }
    return static_cast<std::uint32_t>(slabs);
}

} // namespace ninfer::models::qwen3_5::detail
