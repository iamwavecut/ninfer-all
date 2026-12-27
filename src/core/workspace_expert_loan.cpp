#include "core/workspace_expert_loan.h"

#include "core/vmm.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <utility>

namespace ninfer {

WorkspaceExpertLoan::WorkspaceExpertLoan(GrowableRegion& region, std::vector<Range> ranges,
                                         KvExpertLoan::Cache cache)
    : region_(region), ranges_(std::move(ranges)), cache_(std::move(cache)) {
    if (!cache_.grow || !cache_.shrink) {
        throw std::invalid_argument("a workspace loan needs an expert cache");
    }
    for (const Range& range : ranges_) {
        if (range.begin > range.end || range.end > region.bytes()) {
            throw std::invalid_argument("a workspace loan lies outside its region");
        }
    }
}

std::size_t WorkspaceExpertLoan::lendable_bytes(Range range, std::size_t granule) noexcept {
    if (granule == 0 || range.begin >= range.end) { return 0; }
    const std::size_t first = (range.begin + granule - 1) / granule;
    const std::size_t last  = range.end / granule;
    return first < last ? (last - first) * granule : 0;
}

std::size_t WorkspaceExpertLoan::lent_bytes() const noexcept {
    std::size_t bytes = 0;
    if (!lent_) { return bytes; }
    for (const Range& range : ranges_) {
        bytes += region_.unmapped_bytes(range.begin, range.end - range.begin);
    }
    return bytes;
}

void WorkspaceExpertLoan::lend(std::uint64_t bytes) {
    if (lent_) { return; }
    const vmm::GranuleExchange exchange(region_.device());
    const std::size_t granule = region_.granule();
    for (const Range& range : ranges_) {
        const std::size_t part = std::min<std::uint64_t>(lendable_bytes(range, granule),
                                                         (bytes + granule - 1) / granule * granule);
        region_.unmap(range.end / granule * granule - part, part);
        bytes -= std::min<std::uint64_t>(bytes, part);
    }
    lent_ = true;
    cache_.grow();
}

bool WorkspaceExpertLoan::take() {
    if (!lent_) { return true; }
    const vmm::GranuleExchange exchange(region_.device());
    const std::uint64_t missing = lent_bytes();
    cache_.shrink(missing);
    for (const Range& range : ranges_) {
        while (!region_.map(range.begin, range.end - range.begin)) {
            // Another user of the device took what the cache gave.
            if (cache_.shrink(missing) == 0) {
                for (const Range& taken : ranges_) {
                    region_.unmap(taken.begin, taken.end - taken.begin);
                }
                cache_.grow();
                return false;
            }
        }
    }
    lent_ = false;
    return true;
}

} // namespace ninfer
