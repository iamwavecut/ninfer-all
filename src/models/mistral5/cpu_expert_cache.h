#pragma once

// Host-only reuse for Mistral 5's CPU expert offload. A plan names the stored blobs and the
// pairs of one call; a schedule names the row tasks of one projection. Neither cache owns or
// reads expert contents, and neither caches an input or a product. ExpertDelivery uses one of
// these helpers per service thread, including each PP2 rank and each remote expert rank.

#include "core/cpu_spin_pool.h"
#include "core/expert_split.h"
#include "models/mistral5/cpu_rows.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ninfer::models::mistral5 {

// Up to kCpuColumns pairs of one expert, whose stored rows are decoded together.
struct CpuExpertGroup {
    const std::uint8_t* up   = nullptr;
    const std::uint8_t* down = nullptr;
    int pairs[kCpuColumns]   = {};
    int size                 = 0;
    std::size_t at           = 0; // its first column of the call's middle and product rows
};

struct CpuExpertPlan {
    std::vector<CpuExpertGroup> groups;
    std::size_t columns = 0;
};

class CpuExpertHelperCache {
public:
    // Reuse a plan only when every route, expert and blob address is unchanged. In particular, a
    // disk expert's staging buffer can change address between calls; its new contents must never
    // be hidden by a host expert's cached plan. IDs not in `experts` are other ranks'/sets' pairs
    // and remain ignored, as ExpertDelivery requires.
    [[nodiscard]] const CpuExpertPlan& plan(std::span<const std::int32_t> ids,
                                            std::span<const std::int32_t> experts,
                                            std::span<const std::vector<const std::byte*>> blobs) {
        if (ids.size() > std::size_t(std::numeric_limits<int>::max())) {
            throw std::invalid_argument("Mistral 5 CPU experts: too many pairs");
        }
        if (experts.size() != blobs.size()) {
            throw std::invalid_argument("Mistral 5 CPU experts: expert/blob count mismatch");
        }
        if (!matches(ids, experts, blobs)) {
            valid_ = false;
            CpuExpertPlan next;
            std::vector<BlobIdentity> identities;
            identities.reserve(experts.size());
            for (const auto& expert : blobs) {
                if (expert.size() < 2 || !expert[0] || !expert[1]) {
                    throw std::invalid_argument("Mistral 5 CPU experts: an expert without its blobs");
                }
                identities.push_back({reinterpret_cast<const std::uint8_t*>(expert[0]),
                                      reinterpret_cast<const std::uint8_t*>(expert[1])});
            }
            for (std::size_t i = 0; i < experts.size(); ++i) {
                bool open = false;
                for (std::size_t p = 0; p < ids.size(); ++p) {
                    if (ids[p] != experts[i]) { continue; }
                    if (!open || next.groups.back().size == kCpuColumns) {
                        next.groups.push_back({identities[i][0], identities[i][1], {}, 0,
                                               next.columns});
                        open = true;
                    }
                    auto& group = next.groups.back();
                    group.pairs[group.size++] = int(p);
                    ++next.columns;
                }
            }
            key_ids.assign(ids.begin(), ids.end());
            key_experts.assign(experts.begin(), experts.end());
            key_blobs = std::move(identities);
            plan_     = std::move(next);
            ++plan_builds_;
            valid_ = true;
        }
        return plan_;
    }

    // Reuse row_tasks() for a projection when its group sizes and scheduling parameters are the
    // same. The two phases have independent entries, so an up schedule cannot replace a down one.
    [[nodiscard]] const std::vector<RowTask>& tasks(bool up,
                                                    std::span<const CpuExpertGroup> groups,
                                                    int rows, std::uint32_t threads, int quantum) {
        Entry& entry = up ? up_ : down_;
        if (!entry.valid || entry.rows != rows || entry.threads != threads ||
            entry.quantum != quantum || !same_sizes(groups, entry.groups)) {
            Entry next;
            next.rows     = rows;
            next.threads  = threads;
            next.quantum  = quantum;
            next.groups.reserve(groups.size());
            next.parts.reserve(groups.size());
            for (const CpuExpertGroup& group : groups) {
                next.groups.push_back(group.size);
                next.parts.push_back({rows, ExpertSplit::cpu_work(1.0, group.size)});
            }
            next.tasks = row_tasks(next.parts, threads, quantum);
            next.valid = true;
            entry      = std::move(next);
            ++task_builds_;
        }
        return entry.tasks;
    }

    [[nodiscard]] std::uint64_t plan_builds() const noexcept { return plan_builds_; }
    [[nodiscard]] std::uint64_t task_builds() const noexcept { return task_builds_; }

private:
    using BlobIdentity = std::array<const std::uint8_t*, 2>;
    struct Entry {
        std::vector<int> groups;
        std::vector<RowPart> parts;
        std::vector<RowTask> tasks;
        int rows         = 0;
        std::uint32_t threads = 0;
        int quantum      = 0;
        bool valid       = false;
    };

    static bool same_sizes(std::span<const CpuExpertGroup> groups,
                           const std::vector<int>& sizes) {
        if (groups.size() != sizes.size()) { return false; }
        for (std::size_t i = 0; i < groups.size(); ++i) {
            if (groups[i].size != sizes[i]) { return false; }
        }
        return true;
    }

    bool matches(std::span<const std::int32_t> ids, std::span<const std::int32_t> experts,
                 std::span<const std::vector<const std::byte*>> blobs) const {
        if (!valid_ || ids.size() != key_ids.size() || experts.size() != key_experts.size() ||
            blobs.size() != key_blobs.size()) {
            return false;
        }
        for (std::size_t i = 0; i < ids.size(); ++i) {
            if (ids[i] != key_ids[i]) { return false; }
        }
        for (std::size_t i = 0; i < experts.size(); ++i) {
            if (experts[i] != key_experts[i] || blobs[i].size() < 2 ||
                reinterpret_cast<const std::uint8_t*>(blobs[i][0]) != key_blobs[i][0] ||
                reinterpret_cast<const std::uint8_t*>(blobs[i][1]) != key_blobs[i][1]) {
                return false;
            }
        }
        return true;
    }

    std::vector<std::int32_t> key_ids, key_experts;
    std::vector<BlobIdentity> key_blobs;
    CpuExpertPlan plan_;
    Entry up_, down_;
    bool valid_ = false;
    std::uint64_t plan_builds_ = 0, task_builds_ = 0;
};

} // namespace ninfer::models::mistral5
