#pragma once

#include "ops/common/device_route.h"

#include <algorithm>
#include <utility>

namespace ninfer::calibration {

// An empty schedule explicitly selects the Op's fallback. "builtin" leaves the
// choice open, including for widths between two confirmed overrides.
using Bands = std::vector<ops::DeviceRouteBand>;

inline void append_band(Bands& bands, int last, const std::string& schedule) {
    if (!bands.empty() && bands.back().schedule == schedule) {
        bands.back().last = last;
    } else {
        bands.push_back({last, schedule});
    }
}

inline const Bands& defaults_for(const ops::DeviceRouteProfile* defaults, std::string_view key) {
    static const Bands empty;
    if (defaults) {
        const auto it = defaults->routes.find(key);
        if (it != defaults->routes.end()) { return it->second; }
    }
    return empty;
}

inline void append_tail(Bands& bands, const Bands& previous) {
    for (const auto& band : previous) {
        if (bands.empty() || band.last > bands.back().last) {
            append_band(bands, band.last, band.schedule);
        }
    }
}

// For dispatch append the unmeasured tail of the previous profile. Without a
// tail, report only measured widths, including votes for the incumbent.
inline Bands resolve_bands(const Bands& decisions, const Bands& defaults, const Bands* tail) {
    Bands result;
    auto lower = defaults.begin();
    int last = 0;
    for (const auto& decision : decisions) {
        while (last < decision.last) {
            while (lower != defaults.end() && lower->last <= last) { ++lower; }
            const bool inherit = decision.schedule == "builtin";
            if (inherit && lower != defaults.end()) {
                last = std::min(lower->last, decision.last);
                append_band(result, last, lower->schedule);
            } else {
                last = decision.last;
                append_band(result, last, inherit && !tail ? "" : decision.schedule);
            }
        }
    }
    if (tail) {
        append_tail(result, *tail);
        if (!result.empty() && result.back().schedule == "builtin") { result.pop_back(); }
    }
    return result;
}

inline void apply_decisions(ops::DeviceRouteProfile& profile, const ops::DeviceRouteProfile& upper,
                            const ops::DeviceRouteProfile* defaults) {
    for (const auto& [key, bands] : upper.routes) {
        auto resolved = resolve_bands(bands, defaults_for(defaults, key), &defaults_for(&profile, key));
        if (resolved.empty()) { profile.routes.erase(key); }
        else { profile.routes.insert_or_assign(key, std::move(resolved)); }
    }
}

} // namespace ninfer::calibration
