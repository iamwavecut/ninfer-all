#pragma once

#include "core/device_probe.h"
#include "core/gpu_telemetry.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <functional>
#include <string>
#include <string_view>

namespace ninfer::calibration {

inline constexpr auto probe_fields = std::array{
    &DeviceRates::simt, &DeviceRates::half, &DeviceRates::mixed, &DeviceRates::bf16,
    &DeviceRates::int8, &DeviceRates::fp8, &DeviceRates::d2d};

inline double rate_distance(const DeviceRates& a, const DeviceRates& b) {
    double distance = 0;
    for (auto field : probe_fields) {
        const double x = a.*field, y = b.*field;
        if (!std::isfinite(x) || !std::isfinite(y) || x < 0 || y < 0) { return 1; }
        if (x != y) { distance = std::max(distance, std::abs(x - y) / std::max(x, y)); }
    }
    return distance;
}

inline bool usable_probe(const DeviceRates& r) {
    return r.simt > 0 && r.d2d > 0 && r.spread >= 0 && r.spread <= 0.30 &&
           rate_distance(r, r) == 0;
}

inline bool compatible_reading(const DeviceRates& rates, double limit, const GpuReading& gpu) {
    const double current = gpu.configured_limit_watts.value_or(0);
    return usable_probe(rates) && !gpu.thermal_slowdown() &&
           std::abs(current - limit) <= 0.12 * std::max(current, limit);
}

// A short automatic trial must not publish measurements under a cold stamp.
inline bool compatible_trial(const DeviceRates& before, double limit,
                             const DeviceRates& after, const GpuReading& gpu) {
    return usable_probe(before) && compatible_reading(after, limit, gpu) &&
           rate_distance(before, after) <= 0.15;
}

struct ProbeQuality {
    int windows = 0;
    int checks = 0;
    int drift_bp = 0;
};

struct ProbeWindow {
    DeviceRates rates;
    GpuReading gpu;
};

using ProbeSample = std::function<ProbeWindow(std::chrono::milliseconds)>;

// One 100 ms window on an idle GPU can still run at an intermediate clock. Sample until three
// consecutive windows agree in clocks and rates, for at most ten windows. Without agreement,
// return the last usable window: the caller checks the rates again after its trials.
[[nodiscard]] ProbeWindow settled_window(const ProbeSample& sample);

// One monitor per device and manual calibration. No state survives the run.
class CalibrationMonitor {
  public:
    using Log = std::function<void(const std::string&)>;
    using Sample = ProbeSample;
    DeviceRates baseline{};
    double power_limit = 0;
    ProbeQuality quality{};

    explicit CalibrationMonitor(int device, Log log = {}, bool detail = false);
    explicit CalibrationMonitor(Sample sample, Log log = {}, bool detail = false);
    void begin();
    // False means that the GPU recovered but the group must be measured again.
    [[nodiscard]] bool check(std::string_view stage, bool retry);

  private:
    Sample sample_;
    Log log_;
    bool detail_;
    ProbeWindow measure(std::string_view stage, bool warm);
    std::string difference(const ProbeWindow& now) const;
};

} // namespace ninfer::calibration
