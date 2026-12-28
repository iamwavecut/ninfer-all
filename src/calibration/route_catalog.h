#pragma once

// Fixed schedule candidates by code tier. Shape-specific trials can supply their own candidates.
// The complete digest is provenance. Local validity is decided per key in route_environment.cpp.

#include "ops/common/device_tier.h"

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::ops {
struct DeviceRouteProfile;
}

namespace ninfer::calibration {

struct RouteCatalogEntry {
    std::string key;
    std::vector<std::string> candidates;
};

// In key order; built once per tier.
[[nodiscard]] const std::vector<RouteCatalogEntry>& calibration_route_catalog(ops::DeviceTier tier);

// The candidate schedules calibration times for `key` on a card of `tier`; throws
// std::logic_error for a key outside that catalog, so a family the catalog does not list cannot be
// calibrated.
[[nodiscard]] const std::vector<std::string>& calibration_candidates(std::string_view key,
                                                                     ops::DeviceTier tier);

// 64-bit FNV-1a over the catalog keys and candidate names. Pass the target device's
// compute capability (major * 10 + minor) for stored profiles; zero names the whole tier.
[[nodiscard]] const std::string& calibration_route_catalog_digest(ops::DeviceTier tier,
                                                                  int compute_capability = 0);

// The keys that a full calibration measures on a card of `compute_capability` running the code of
// `tier`, and how many of them `profile` does not name: those keep the compiled routes.
struct RouteCoverage {
    std::size_t measured = 0;
    std::size_t lacking  = 0;
};

[[nodiscard]] RouteCoverage route_coverage(const ops::DeviceRouteProfile& profile,
                                           ops::DeviceTier tier, int compute_capability);

} // namespace ninfer::calibration
