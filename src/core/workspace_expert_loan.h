#pragma once

#include "core/growable_region.h"
#include "core/kv_expert_loan.h"

#include <cstddef>
#include <vector>

namespace ninfer {

// Memory that only some passes use (prompt steps wider than one piece of a layer's calls) as expert
// cache memory between them. It lies in a growable region, whole at first; lend() gives the device
// granules that lie entirely inside the ranges, as many as hold the bytes that the elastic expert
// cache can take, and lets the cache grow into them; take() has the cache give the bytes back and
// maps them again. Before either the caller drains every stream that addresses the ranges.
class WorkspaceExpertLoan {
public:
    struct Range {
        std::size_t begin = 0;
        std::size_t end   = 0;
    };

    WorkspaceExpertLoan(GrowableRegion& region, std::vector<Range> ranges,
                        KvExpertLoan::Cache cache);

    // What lend() frees of a range.
    [[nodiscard]] static std::size_t lendable_bytes(Range range, std::size_t granule) noexcept;

    [[nodiscard]] bool lent() const noexcept { return lent_; }

    [[nodiscard]] std::size_t lent_bytes() const noexcept;

    void lend(std::uint64_t bytes);
    // False when the device cannot supply the bytes, which then stay lent.
    [[nodiscard]] bool take();

private:
    GrowableRegion& region_;
    std::vector<Range> ranges_;
    KvExpertLoan::Cache cache_;
    bool lent_ = false;
};

} // namespace ninfer
