#pragma once

// Device calibration: measures every route family a device profile can steer on the current GPU
// (the route catalog, calibration/route_catalog.h) and returns, for each key it measured, the
// bands of confirmed overrides. "builtin" retains the incumbent. An empty schedule
// explicitly selects the kernel fallback over a named incumbent.
//
// Each family is timed through the same dispatch an inference call uses, with the family's route
// forced to one candidate at a time (ops::DeviceRouteForce), on synthetic weights of the registered
// model shapes. Time cold reads and, for shares that fit in L2, immediate reuse. A candidate wins
// only where it is faster by more than `margin`, so a profile records measured wins rather than
// noise. Where one key steers several products of a model, their summed time decides.

#include "calibration/probe_stability.h"
#include "ninfer/kv_cache_storage.h"
#include "ops/common/device_route.h"

#include <chrono>
#include <map>
#include <set>
#include <cmath>
#include <cstddef>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <utility>

namespace ninfer::calibration {

struct StartupWork {
    using Shapes = std::set<std::pair<int, int>>;
    Shapes fp8, nvfp4, bf16;
    Shapes fp8_shares, nvfp4_shares;
    [[nodiscard]] bool rank_shares() const {
        return !fp8_shares.empty() || !nvfp4_shares.empty();
    }
    // A previous narrow product decision can bypass the exact Lt trial.
    ops::DeviceRouteProfile bf16_crossovers;
    std::set<std::string, std::less<>> bf16_plans;
    std::set<std::string> gguf;
    KvCacheStorage storage = KvCacheStorage::BFloat16;
    int query_heads = 0, kv_heads = 0;
    int chunk = 2048;
    // The local layer alone can suppress a hardware-sensitive check.
    std::map<std::string, int, std::less<>> covered;

    [[nodiscard]] bool needs(std::string_view key, int width = 1) const {
        const auto it = covered.find(key);
        return it == covered.end() || it->second < width;
    }
    [[nodiscard]] bool needs_bf16_projection(std::string_view key, int width) const;
    [[nodiscard]] bool needs_bf16_product(std::string_view key, int n, int k, bool fp32) const;
};

// Confirmation statistics for this run only. A key can steer several widths and products.
struct Confirmation {
    int pairs = 0;
    int rejected = 0;
    int split = 0; // the two comparisons disagree on the replacement test
    int min_gain_bp = 10000;
    int max_spread_bp = 0;
};

using Confirmations = std::map<std::string, Confirmation>;

struct CalibrationOptions {
    const ops::DeviceRouteProfile* defaults = nullptr; // built-in for this device, if available
    const StartupWork* startup = nullptr;
    std::chrono::steady_clock::time_point deadline = std::chrono::steady_clock::time_point::max();
    [[nodiscard]] bool expired() const {
        return startup && std::chrono::steady_clock::now() >= deadline;
    }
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
    CalibrationMonitor* monitor = nullptr;
    // Owned by the caller's checkpoint for the duration of the sweep.
    std::map<std::string, const ops::DeviceRouteProfile*, std::less<>> resumed;
    std::function<void(std::string_view, const ops::DeviceRouteProfile&)> checkpoint;
    // A width-specific Lt key can inherit the generic plan for this library.
    ops::DeviceRouteProfile* report_references = nullptr;
    Confirmations* confirmations = nullptr; // separate utility only
};

// Only publish a group after the GPU check. Discard its confirmations as well
// as its routes on a retry. The preceding groups remain in the caller's profile.
template <class Run>
void measure_group(ops::DeviceRouteProfile& completed, const CalibrationOptions& settings,
                   std::string_view stage, Run run) {
    if (!settings.monitor) {
        run(completed, settings);
        return;
    }
    if (settings.resumed.contains(stage)) {
        // Check the live environment even if the remaining groups are empty.
        if (!settings.monitor->check(stage, false)) { (void)settings.monitor->check(stage, true); }
        return;
    }
    for (bool retry = false; ; retry = true) {
        ops::DeviceRouteProfile pending;
        CalibrationOptions trial = settings;
        Confirmations checks;
        if (settings.confirmations) { trial.confirmations = &checks; }
        run(pending, trial);
        if (!settings.monitor->check(stage, retry)) { continue; }
        if (settings.checkpoint && !pending.routes.empty()) {
            settings.checkpoint(stage, pending);
        }
        for (auto& [key, bands] : pending.routes) {
            completed.routes.insert_or_assign(key, std::move(bands));
        }
        if (settings.confirmations) {
            for (const auto& [key, result] : checks) {
                settings.confirmations->insert_or_assign(key, result);
            }
        }
        return;
    }
}

// Whether a schedule replaces the reference route, given the time of every product the key steers
// under both: their sum falls by more than `margin` and no product takes over 3 % longer.
[[nodiscard]] inline bool beats_reference(std::span<const double> reference,
                                          std::span<const double> candidate, double margin) {
    double before = 0.0;
    double after  = 0.0;
    for (std::size_t i = 0; i < reference.size(); ++i) {
        if (!(candidate[i] <= reference[i] * 1.03)) { return false; }
        before += reference[i];
        after += candidate[i];
    }
    return std::isfinite(before) && std::isfinite(after) && after < before * (1.0 - margin);
}

[[nodiscard]] ops::DeviceRouteProfile calibrate_device_routes(const CalibrationOptions& options);

} // namespace ninfer::calibration
