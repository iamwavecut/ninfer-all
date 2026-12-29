#pragma once

#include "core/device_probe.h"
#include "core/gpu_telemetry.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <stdexcept>

namespace ninfer::calibration {

// Probe bursts can agree with each other while a card is still leaving idle clocks.
// Compare complete passes. Zero on both sides denotes an unsupported instruction.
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

struct ProbeQuality {
    int windows = 0;
    int checks = 0;
    int drift_bp = 0;
};

template <class Sample>
DeviceRates converged_probe(Sample sample, ProbeQuality& quality) {
    using Clock = std::chrono::steady_clock;
    const auto deadline = Clock::now() + std::chrono::seconds(2);
    std::array<DeviceRates, 3> readings{};
    int count = 0;
    for (int i = 0; i < 16 && Clock::now() < deadline; ++i) {
        const auto next = sample();
        ++quality.windows;
        if (!usable_probe(next)) {
            count = 0;
            continue;
        }
        readings[count++ % 3] = next;
        if (count < 3) { continue; }
        const auto& [a, b, c] = readings;
        if (std::max({rate_distance(a, b), rate_distance(b, c), rate_distance(c, a)}) > 0.12) {
            continue;
        }
        DeviceRates result = next;
        for (auto field : probe_fields) {
            result.*field = std::clamp(a.*field, std::min(b.*field, c.*field),
                                       std::max(b.*field, c.*field));
        }
        result.spread = std::max({a.spread, b.spread, c.spread});
        return result;
    }
    throw std::runtime_error("GPU throughput did not stabilize. Retry with an idle GPU");
}

struct CalibrationMonitor {
    DeviceRates baseline{};
    double power_limit = 0;
    ProbeQuality quality{};

    void observe(const DeviceRates& now, const GpuReading& gpu) {
        const double cap = gpu.power_limit_watts.value_or(0);
        if (!usable_probe(now) || gpu.thermal_slowdown()) {
            throw std::runtime_error("Unstable GPU or thermal slowdown during calibration");
        }
        if (quality.checks == 0) {
            baseline = now;
            power_limit = cap;
        }
        const double delta = rate_distance(now, baseline);
        if (delta > 0.15 || std::abs(cap - power_limit) > 0.12 * std::max(cap, power_limit)) {
            throw std::runtime_error("GPU throughput or power limit changed. No profile saved");
        }
        quality.drift_bp = std::max(quality.drift_bp, int(std::lround(10000 * delta)));
        ++quality.checks;
    }

    void check(int device) {
        const auto r = converged_probe([] { return probe_device_rates(false); }, quality);
        GpuReading gpu{};
        for (const auto& reading : read_gpu_telemetry()) {
            if (reading.device == device) { gpu = reading; }
        }
        observe(r, gpu);
    }
};

} // namespace ninfer::calibration
