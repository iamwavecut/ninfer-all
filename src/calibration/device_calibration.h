#pragma once

// Device calibration: measures every route family a device profile can steer on the current GPU
// (the route catalog, calibration/route_catalog.h) and returns, for each key it measured, the
// bands of the schedule that won: a candidate where one beat the compiled route, the compiled
// route (an empty schedule) elsewhere.
//
// Each family is timed through the same dispatch an inference call uses, with the family's route
// forced to one candidate at a time (ops::DeviceRouteForce), on synthetic weights of the registered
// model shapes and with L2 flushed before every sample. A candidate replaces the compiled choice
// only where it is faster by more than `margin`, so a profile records measured wins rather than
// noise. Where one key steers several products of a model, their summed time decides.

#include "ops/common/device_route.h"

#include <cmath>
#include <cstddef>
#include <functional>
#include <span>
#include <string>

namespace ninfer::calibration {

struct CalibrationOptions {
    bool ternary   = true; // T2G128 projections (Ternary Bonsai 2)
    bool groupwise = true; // Q4/Q5 fused projections and Q8 K-split tiles (groupwise-int, MTP)
    bool nvfp4     = true; // NVFP4 fused projections, and their switch onto the unified table
    bool attention = true; // INT8-family small-T attention launch tiers
    bool linear_attention = true; // GDN prefill algorithm per prompt width
    int warmup     = 2;
    int repeat     = 11;
    double margin  = 0.03;
    bool detail    = false; // log every candidate's time, not only the winner
    std::string only;       // calibrate only the families whose key starts with this
    std::function<void(const std::string&)> log;
};

// Whether a schedule replaces the compiled route, given the time of every product the key steers
// under both: their sum falls by more than `margin` and no product takes over 3 % longer.
[[nodiscard]] inline bool replaces_compiled(std::span<const double> compiled,
                                            std::span<const double> candidate, double margin) {
    double before = 0.0;
    double after  = 0.0;
    for (std::size_t i = 0; i < compiled.size(); ++i) {
        if (!(candidate[i] <= compiled[i] * 1.03)) { return false; }
        before += compiled[i];
        after += candidate[i];
    }
    return std::isfinite(after) && after < before * (1.0 - margin);
}

[[nodiscard]] ops::DeviceRouteProfile calibrate_device_routes(const CalibrationOptions& options);

} // namespace ninfer::calibration
