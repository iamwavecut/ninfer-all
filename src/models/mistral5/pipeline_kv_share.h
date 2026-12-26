#pragma once

// Host-side contracts for a future Mistral 5 PP2 cross-rank KV share.
//
// This header deliberately contains no device pointers, mappings, or executor integration. The
// current PP2 executor keeps an independent page pool and cache region on each rank. These types
// define the ownership and layout rules that a later copy-on-write/page-table implementation must
// satisfy; they do not enable physical cross-GPU aliases.

#include "models/mistral5/kv_rows.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

namespace ninfer::models::mistral5 {

// A normal attention layer has one combined Rows plane. A sealed Index layer has separate
// indexer, key-page, and value-page planes; keeping Index separate is essential to dedup/layout.
enum class PipelineKvPlane : std::uint8_t { Rows, Index, Key, Value };

struct PipelineKvPlaneSpec {
    std::uint32_t rank        = 0;
    std::uint32_t global_layer = 0;
    std::uint32_t local_layer  = 0;
    std::uint32_t positions    = 0;
    std::uint32_t row_bytes    = 0;
    PipelineKvPlane plane      = PipelineKvPlane::Rows;
};

struct PipelineKvPlaneLayout {
    std::uint32_t global_layer = 0;
    std::uint32_t local_layer  = 0;
    PipelineKvPlane plane      = PipelineKvPlane::Rows;
    std::uint64_t offset       = 0;
    std::uint64_t bytes        = 0;
};

struct PipelineKvRankLayout {
    std::uint64_t bytes = 0;
    std::vector<PipelineKvPlaneLayout> planes;
};

namespace pipeline_kv_detail {

inline std::uint64_t add(std::uint64_t a, std::uint64_t b) {
    if (b > std::numeric_limits<std::uint64_t>::max() - a) {
        throw std::overflow_error("Mistral 5 PP2 KV layout overflow");
    }
    return a + b;
}

inline std::uint64_t multiply(std::uint64_t a, std::uint64_t b) {
    if (a != 0 && b > std::numeric_limits<std::uint64_t>::max() / a) {
        throw std::overflow_error("Mistral 5 PP2 KV layout overflow");
    }
    return a * b;
}

inline std::uint64_t align(std::uint64_t value) {
    constexpr std::uint64_t alignment = 16;
    if (value > std::numeric_limits<std::uint64_t>::max() - (alignment - 1)) {
        throw std::overflow_error("Mistral 5 PP2 KV layout alignment overflow");
    }
    return (value + alignment - 1) / alignment * alignment;
}

} // namespace pipeline_kv_detail

// Lay out one sequence's planes on one rank. Every plane starts at a 16-byte boundary and the
// returned byte count includes final padding. A layer cannot mix a combined Rows plane with split
// planes, and a split plane kind cannot occur twice for the same global layer.
[[nodiscard]] inline PipelineKvRankLayout
pipeline_kv_rank_layout(std::span<const PipelineKvPlaneSpec> specs) {
    PipelineKvRankLayout out;
    if (specs.empty()) { return out; }
    const std::uint32_t rank = specs.front().rank;
    std::uint64_t cursor     = 0;
    for (std::size_t i = 0; i < specs.size(); ++i) {
        const PipelineKvPlaneSpec& spec = specs[i];
        if (spec.rank != rank) {
            throw std::invalid_argument("Mistral 5 PP2 KV layout mixes ranks");
        }
        if (spec.positions == 0 || spec.row_bytes == 0) {
            throw std::invalid_argument("Mistral 5 PP2 KV plane has empty geometry");
        }
        for (std::size_t j = 0; j < i; ++j) {
            const PipelineKvPlaneSpec& prior = specs[j];
            if (prior.global_layer != spec.global_layer) { continue; }
            if (prior.plane == PipelineKvPlane::Rows ||
                spec.plane == PipelineKvPlane::Rows || prior.plane == spec.plane) {
                throw std::invalid_argument("Mistral 5 PP2 KV layer has overlapping planes");
            }
        }
        const std::uint64_t offset = pipeline_kv_detail::align(cursor);
        const std::uint64_t bytes  = pipeline_kv_detail::multiply(spec.positions,
                                                                  spec.row_bytes);
        cursor = pipeline_kv_detail::add(offset, bytes);
        out.planes.push_back({.global_layer = spec.global_layer,
                              .local_layer  = spec.local_layer,
                              .plane        = spec.plane,
                              .offset       = offset,
                              .bytes        = bytes});
    }
    out.bytes = pipeline_kv_detail::align(cursor);
    return out;
}

// The logical identity of an immutable row/block eligible for deduplication. Rank and local layer
// are intentionally absent: a replicated logical layer can use the same key on different ranks,
// while different global layers can never dedup. `content_id` is a stable content/prefix identity
// supplied by the publisher; a zero id, or a mutable row, is never deduplicated. Sequence/slot
// numbers alone are not sufficient because slots are reused for different prompts.
struct PipelineKvRowKey {
    std::uint64_t content_id   = 0;
    std::uint32_t global_layer = 0;
    std::uint32_t sequence     = 0;
    std::uint32_t block        = 0;
    std::uint32_t context_rows = 0;
    std::uint32_t row_bytes    = 0;
    KvForm form                = KvForm::Exact;
    PipelineKvPlane plane      = PipelineKvPlane::Rows;

    friend bool operator==(const PipelineKvRowKey&, const PipelineKvRowKey&) = default;
};

struct PipelineKvRowSpec {
    std::uint64_t content_id   = 0;
    std::uint32_t rank         = 0;
    std::uint32_t global_layer = 0;
    std::uint32_t local_layer  = 0;
    std::uint32_t sequence     = 0;
    std::uint32_t block        = 0;
    std::uint32_t context_rows = 0;
    std::uint32_t row_bytes    = 0;
    KvForm form                = KvForm::Exact;
    PipelineKvPlane plane      = PipelineKvPlane::Rows;
};

[[nodiscard]] inline std::optional<PipelineKvRowKey>
pipeline_kv_dedup_key(const PipelineKvRowSpec& row, bool immutable) {
    if (row.context_rows == 0 || row.row_bytes == 0) {
        throw std::invalid_argument("Mistral 5 PP2 KV dedup row has empty geometry");
    }
    if (!immutable || row.content_id == 0) { return std::nullopt; }
    return PipelineKvRowKey{.content_id   = row.content_id,
                            .global_layer = row.global_layer,
                            .sequence     = row.sequence,
                            .block        = row.block,
                            .context_rows = row.context_rows,
                            .row_bytes    = row.row_bytes,
                            .form         = row.form,
                            .plane        = row.plane};
}

// A logical table entry and the physical page it names. `rank` is the rank whose table owns the
// logical entry; `owner_rank` is the rank/device that owns the physical allocation. `shared` says
// another logical reference exists. `immutable` says the contents cannot change while referenced;
// snapshot copies and shared read-only keeps require it. `generation` changes when a physical page
// is reused, preventing an old snapshot name from reviving a new page with the same number.
struct PipelineKvPageRef {
    std::uint32_t rank         = 0;
    std::uint32_t owner_rank   = 0;
    std::uint32_t page         = 0;
    std::uint64_t generation   = 0;
    bool shared                = false;
    bool immutable             = false;
    bool valid                 = false;

    friend bool operator==(const PipelineKvPageRef&, const PipelineKvPageRef&) = default;
};

enum class PipelineKvRestoreAction : std::uint8_t { Keep, Copy };

struct PipelineKvRestoreStep {
    std::size_t logical_page = 0;
    PipelineKvRestoreAction action = PipelineKvRestoreAction::Copy;
    PipelineKvPageRef source;
};

// Plan a restore without changing any page table. A missing saved page makes the whole plan
// unavailable. Keep is allowed only for an exact, generation-matching reference that is read-only
// and stable, or for an exclusive rank-owned page. Every other case copies from an immutable saved
// page, including a shared page whose owner happens to be the writing rank. A mutable shared saved
// page, or any other unstable copy source, invalidates the whole plan. The caller must preflight
// all ranks before applying any step; this function itself has no side effects.
[[nodiscard]] inline std::optional<std::vector<PipelineKvRestoreStep>>
pipeline_kv_restore_plan(std::span<const PipelineKvPageRef> current,
                         std::span<const PipelineKvPageRef> saved,
                         std::span<const bool> writable) {
    if (current.size() != saved.size() || current.size() != writable.size()) {
        throw std::invalid_argument("Mistral 5 PP2 KV restore rank lists differ");
    }
    std::vector<PipelineKvRestoreStep> out;
    out.reserve(current.size());
    for (std::size_t i = 0; i < current.size(); ++i) {
        if (!saved[i].valid) { return std::nullopt; }
        if (current[i].valid && current[i].rank != saved[i].rank) {
            throw std::invalid_argument("Mistral 5 PP2 KV restore changes rank ownership");
        }
        const bool same = current[i].valid && current[i] == saved[i];
        const bool exclusive_rank_page = !saved[i].shared &&
                                         saved[i].owner_rank == saved[i].rank;
        const bool stable = !saved[i].shared || saved[i].immutable;
        if (same && (!writable[i] || exclusive_rank_page) && stable) {
            out.push_back({.logical_page = i,
                           .action = PipelineKvRestoreAction::Keep,
                           .source = saved[i]});
            continue;
        }
        if (!saved[i].immutable) { return std::nullopt; }
        out.push_back({.logical_page = i,
                       .action = PipelineKvRestoreAction::Copy,
                       .source = saved[i]});
    }
    return out;
}

// One rank's page budget for admission. `required` is additional physical pages owned by this
// rank after logical dedup; `held` is pages owned by this rank and held by other busy sequences.
// A page shared from another rank is charged to its owner, never charged again to the reader.
struct PipelineKvRankGrant {
    std::uint32_t rank      = 0;
    std::uint64_t capacity  = 0;
    std::uint64_t held      = 0;
    std::uint64_t required  = 0;
};

struct PipelineKvAdmissionPlan {
    std::vector<std::uint64_t> required;
};

// Check every rank before any rank maps a page. nullopt means at least one rank does not fit;
// malformed or overflowing accounting throws and likewise cannot produce a partial plan.
[[nodiscard]] inline std::optional<PipelineKvAdmissionPlan>
pipeline_kv_admission(std::span<const PipelineKvRankGrant> grants) {
    if (grants.empty()) {
        throw std::invalid_argument("Mistral 5 PP2 KV admission needs a rank");
    }
    PipelineKvAdmissionPlan out;
    out.required.reserve(grants.size());
    std::vector<std::uint64_t> needed;
    needed.reserve(grants.size());
    for (std::size_t i = 0; i < grants.size(); ++i) {
        for (std::size_t j = 0; j < i; ++j) {
            if (grants[j].rank == grants[i].rank) {
                throw std::invalid_argument("Mistral 5 PP2 KV admission repeats a rank");
            }
        }
        needed.push_back(pipeline_kv_detail::add(grants[i].held, grants[i].required));
    }
    for (std::size_t i = 0; i < grants.size(); ++i) {
        if (needed[i] > grants[i].capacity) { return std::nullopt; }
        out.required.push_back(grants[i].required);
    }
    return out;
}

} // namespace ninfer::models::mistral5
