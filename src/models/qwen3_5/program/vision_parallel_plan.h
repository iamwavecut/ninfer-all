#pragma once

#include <algorithm>
#include <cstddef>
#include <span>
#include <vector>

namespace ninfer::models::qwen3_5 {

// Capacity is expressed in complete independent temporal groups. The caller
// checks memory, device compatibility, ownership and transport before offering
// a worker. No assumptions about the number or identity of physical devices.
struct VisionWorkerCapacity {
    std::size_t rank   = 0;
    std::size_t groups = 0;
};

struct VisionWorkerSlice {
    std::size_t rank  = 0;
    std::size_t first = 0;
    std::size_t count = 0;
};

// Deterministic bounded water filling. Keep temporal ranges contiguous for
// native patch views and ordered embedding scatter. An empty plan means that
// the caller should retain the existing serial execution path.
[[nodiscard]] inline std::vector<VisionWorkerSlice>
plan_vision_parallel(std::span<const VisionWorkerCapacity> workers, std::size_t groups,
                     std::size_t max_workers) {
    if (groups < 2 || max_workers < 2) { return {}; }
    std::vector<VisionWorkerCapacity> eligible;
    for (const auto& worker : workers) {
        if (!worker.groups) { continue; }
        if (std::any_of(eligible.begin(), eligible.end(),
                        [&](const auto& w) { return w.rank == worker.rank; })) {
            return {};
        }
        eligible.push_back(worker);
    }
    // Prefer larger available capacities when an explicit worker limit excludes
    // some ranks. Stable tie-breaks keep the original device order.
    std::stable_sort(eligible.begin(), eligible.end(),
                     [](const auto& a, const auto& b) { return a.groups > b.groups; });
    eligible.resize(std::min({eligible.size(), max_workers, groups}));
    if (eligible.size() < 2) { return {}; }
    std::sort(eligible.begin(), eligible.end(),
              [](const auto& a, const auto& b) { return a.rank < b.rank; });
    std::vector<VisionWorkerSlice> result;
    result.reserve(eligible.size());
    for (const auto& w : eligible) { result.push_back({w.rank, 0, 0}); }
    for (std::size_t assigned = 0; assigned < groups;) {
        bool progress = false;
        for (std::size_t i = 0; i < result.size() && assigned < groups; ++i) {
            if (result[i].count == eligible[i].groups) { continue; }
            ++result[i].count;
            ++assigned;
            progress = true;
        }
        if (!progress) { return {}; }
    }
    std::size_t first = 0;
    for (auto& slice : result) {
        slice.first = first;
        first += slice.count;
    }
    return result;
}

} // namespace ninfer::models::qwen3_5
