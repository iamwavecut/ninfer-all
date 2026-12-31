#pragma once

#include "core/device_probe.h"
#include "ops/common/device_tier.h"

#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::calibration {

// Local records have a per-key identity. Rates are compared with a dead band, never hashed.
struct RouteStamp {
    std::string revision;
    std::vector<double> rates;
    unsigned dependencies = 0; // Wire mask for the measured rates. Recompute from the family.
};

struct RouteEnvironment {
    std::string uuid;
    int driver = 0, runtime = 0, lt = 0;
    int l2_bytes = 0;
    DeviceRates rates;
    double power_limit = 0;
    std::map<std::string, std::string, std::less<>> revisions;

    [[nodiscard]] RouteStamp stamp(std::string_view key) const;
    // Largest fraction of any relevant tolerance consumed. Incompatible records have no score.
    [[nodiscard]] std::optional<double> distance(std::string_view key, const RouteStamp& previous,
                                                 bool* below = nullptr) const;
    [[nodiscard]] bool accepts(std::string_view key, const RouteStamp& previous) const {
        return distance(key, previous).has_value();
    }
};

[[nodiscard]] RouteEnvironment route_environment(ops::DeviceTier tier, DeviceRates rates,
                                                 double power_limit);

} // namespace ninfer::calibration
