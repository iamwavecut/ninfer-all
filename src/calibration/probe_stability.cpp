#include "calibration/probe_stability.h"

#include <cstdio>
#include <deque>
#include <optional>
#include <stdexcept>
#include <utility>

namespace ninfer::calibration {
namespace {
using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;

constexpr std::array names{"FP32", "FP16", "mixed", "BF16", "INT8", "FP8", "D2D"};

std::string describe(const ProbeWindow& w) {
    const auto& g = w.gpu;
    const auto& r = w.rates;
    auto value = [](auto x) {
        if (!x) { return std::string("n/a"); }
        char s[32];
        std::snprintf(s, sizeof(s), "%.1f", double(*x));
        return std::string(s);
    };
    char s[512];
    std::snprintf(s, sizeof(s),
        "SM/memory %s/%s MHz, %s C, load %s%%, draw/configured/enforced %s/%s/%s W, "
        "events 0x%llx, FP32/FP16/mixed/BF16/INT8/FP8 %.2f/%.2f/%.2f/%.2f/%.2f/%.2f TOP/s, "
        "D2D %.1f GB/s, spread %.1f%%",
        value(g.sm_clock_mhz).c_str(), value(g.memory_clock_mhz).c_str(),
        value(g.temperature_celsius).c_str(), value(g.utilization_percent).c_str(),
        value(g.power_watts).c_str(), value(g.configured_limit_watts).c_str(),
        value(g.power_limit_watts).c_str(), g.clock_events.value_or(0),
        r.simt, r.half, r.mixed, r.bf16, r.int8, r.fp8, r.d2d, 100 * r.spread);
    return s;
}

double delta(double x, double y) {
    return x == y ? 0 : std::abs(x - y) / std::max(x, y);
}

// Three disjoint medians suppress an isolated noisy product. Require a plateau
// across time, including the middle of the interval, not just its endpoints.
DeviceRates median(const std::deque<ProbeWindow>& samples, std::size_t start, int count) {
    DeviceRates result = samples.back().rates;
    result.spread = 0;
    for (auto field : probe_fields) {
        std::array<double, 9> values{};
        for (int i = 0; i < count; ++i) {
            const auto& r = samples[start + i].rates;
            values[i] = r.*field;
            result.spread = std::max(result.spread, r.spread);
        }
        std::sort(values.begin(), values.begin() + count);
        result.*field = values[count / 2];
    }
    return result;
}

// `loaded` samples carry a full window of load each: hold their clocks and rates to the plateau
// limits. Eleven samples compare three medians, three samples compare one another.
std::string instability(const std::deque<ProbeWindow>& samples, bool loaded) {
    const bool medians = samples.size() >= 11;
    std::optional<double> configured;
    for (const auto& w : samples) {
        if (!w.gpu.configured_limit_watts) { continue; }
        if (!configured) { configured = w.gpu.configured_limit_watts; }
        if (delta(*w.gpu.configured_limit_watts, *configured) > 0.12) {
            return "the configured power limit changed";
        }
    }
    if (loaded) {
        for (auto field : {&GpuReading::sm_clock_mhz, &GpuReading::memory_clock_mhz}) {
            unsigned lo = 0, hi = 0;
            for (const auto& w : samples) {
                if (auto v = w.gpu.*field; v && *v) {
                    lo = lo ? std::min(lo, *v) : *v;
                    hi = std::max(hi, *v);
                }
            }
            if (delta(lo, hi) > 0.03) {
                return field == &GpuReading::sm_clock_mhz ? "SM clocks changed" : "memory clocks changed";
            }
        }
    }
    const auto a = medians ? median(samples, 0, 3) : samples[0].rates;
    const auto b = medians ? median(samples, 4, 3) : samples[1].rates;
    const auto c = medians ? median(samples, 8, 3) : samples[2].rates;
    for (std::size_t i = 0; i < names.size(); ++i) {
        const auto f = probe_fields[i];
        const auto [low, high] = std::minmax({a.*f, b.*f, c.*f});
        // An oscillation can alias all three medians. Allow one outlier.
        const auto center = std::clamp(a.*f, std::min(b.*f, c.*f), std::max(b.*f, c.*f));
        const auto outliers = std::count_if(samples.begin(), samples.end(), [&](const auto& w) {
            return delta(w.rates.*f, center) > 0.12;
        });
        if (outliers > 1 || delta(low, high) > (loaded ? 0.05 : 0.12)) {
            return std::string(names[i]) + " did not settle (" + std::to_string(low) +
                   " to " + std::to_string(high) + ")";
        }
    }
    return {};
}
} // namespace

ProbeWindow settled_window(const ProbeSample& sample) {
    std::deque<ProbeWindow> samples;
    ProbeWindow last{};
    for (int i = 0; i < 10; ++i) {
        auto window = sample(100ms);
        if (!usable_probe(window.rates)) {
            samples.clear();
            continue;
        }
        last = std::move(window);
        samples.push_back(last);
        if (samples.size() > 3) { samples.pop_front(); }
        if (samples.size() == 3 && instability(samples, true).empty()) {
            last.rates = median(samples, 0, 3);
            break;
        }
    }
    return last;
}

CalibrationMonitor::CalibrationMonitor(int device, Log log, bool detail)
    : CalibrationMonitor([device](std::chrono::milliseconds load) {
          ProbeWindow w{};
          w.rates = probe_device_rates(false, load, &w.gpu);
          if (w.gpu.device != device && w.gpu.sm_clock_mhz) {
              throw std::runtime_error("The active CUDA device changed during calibration");
          }
          return w;
      }, std::move(log), detail) {}

CalibrationMonitor::CalibrationMonitor(Sample sample, Log log, bool detail)
    : sample_(std::move(sample)), log_(std::move(log)), detail_(detail) {}

ProbeWindow CalibrationMonitor::measure(std::string_view stage, bool warm) {
    const auto start = Clock::now();
    // The warmup is the only measurement that can abort a calibration before it has measured
    // one route. A card that hits a power cap needs much more than a short burst to settle: on
    // an RTX 3090 at the stock 280 W limit, started warm (1800 MHz, 204 W, 60 C) the warmup took
    // 8.5 s of a 10 s budget, and the run would have died on "insufficient stable readings"
    // with nothing saved. A cold card settles in under 3 s, so the extra time only costs a
    // genuinely unstable card, and it still reports the failure after the deadline.
    const auto deadline = start + (warm ? 30s : 2s);
    const auto load = warm ? 100ms : 10ms;
    const std::string prefix = "GPU " + std::string(stage) + " ";
    std::deque<ProbeWindow> samples;
    std::string reason = "insufficient stable readings";
    const std::size_t need = warm ? 11 : 3;
    int loaded = 0;
    bool started_hot = false;
    bool warned = false;
    ProbeWindow last{};
    // With 100 ms of load each window, the deadline is what bounds the warmup; keep the
    // iteration cap above it so a slow card is rejected for not settling, not for the cap.
    for (int i = 0; i < (warm ? 400 : 16) && Clock::now() < deadline; ++i) {
        last = sample_(load);
        ++quality.windows;
        const auto& g = last.gpu;
        if (log_ && (detail_ || (i == 0 && warm))) {
            log_(prefix + "sample " + std::to_string(i + 1) + " " + describe(last));
        }
        // A thermal event can be the normal operating point. Reject the
        // group only if its measured rates or configuration fail the checks.
        if (g.thermal_slowdown() && !warned && log_) {
            log_(prefix + "warning: thermal slowdown. Checking measured rates. " + describe(last));
            warned = true;
        }
        if (!loaded) {
            started_hot = g.utilization_percent.value_or(0) >= 80 &&
                          g.sm_clock_mhz.value_or(0) && g.memory_clock_mhz.value_or(0);
        }
        ++loaded;
        if (!usable_probe(last.rates)) {
            samples.clear();
            reason = "invalid rates or excessive spread";
            continue;
        }
        samples.push_back(last);
        if (samples.size() > need) { samples.pop_front(); }
        if (samples.size() < need || (warm && !started_hot && loaded < 20)) { continue; }
        reason = instability(samples, warm);
        if (!reason.empty()) { continue; }
        last.rates = median(samples, warm ? 2 : 0, warm ? 9 : 3);
        if (!last.gpu.configured_limit_watts) {
            for (auto it = samples.rbegin(); it != samples.rend(); ++it) {
                if (it->gpu.configured_limit_watts) {
                    last.gpu.configured_limit_watts = it->gpu.configured_limit_watts;
                    break;
                }
            }
        }
        if (log_ && (warm || detail_)) {
            const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - start);
            log_(prefix + "stable after " + std::to_string(ms.count()) + " ms, " + describe(last));
        }
        return last;
    }
    throw std::runtime_error(prefix + "failed. " + reason + ". " + describe(last));
}

void CalibrationMonitor::begin() {
    const auto w = measure("warmup", true);
    baseline = w.rates;
    power_limit = w.gpu.configured_limit_watts.value_or(0);
    ++quality.checks;
}

std::string CalibrationMonitor::difference(const ProbeWindow& now) const {
    auto message = [](const char* metric, double before, double after) {
        char s[180];
        std::snprintf(s, sizeof(s), "%s changed from %.2f to %.2f (%.1f%%)",
                      metric, before, after, 100 * delta(before, after));
        return std::string(s);
    };
    if (auto cap = now.gpu.configured_limit_watts; cap && power_limit && delta(*cap, power_limit) > 0.12) {
        return message("configured limit (W)", power_limit, *cap);
    }
    for (std::size_t i = 0; i < names.size(); ++i) {
        const auto f = probe_fields[i];
        if (delta(baseline.*f, now.rates.*f) > 0.15) {
            return message(names[i], baseline.*f, now.rates.*f);
        }
    }
    return {};
}

bool CalibrationMonitor::check(std::string_view stage, bool retry) {
    ProbeWindow current;
    std::string problem;
    try {
        current = measure(stage, false);
        problem = difference(current);
    } catch (const std::runtime_error& e) {
        problem = e.what();
    }
    if (!problem.empty()) {
        const std::string failure = "GPU check after " + std::string(stage) + " failed. " + problem;
        if (log_) { log_(failure + ". Checking again under load."); }
        current = measure(std::string(stage) + " recovery", true);
        problem = difference(current);
        if (!problem.empty()) {
            throw std::runtime_error("GPU check after " + std::string(stage) + " failed again. " +
                                     problem + ". No profile saved.");
        }
        if (!retry) {
            if (log_) { log_("GPU recovered. Repeating " + std::string(stage) + "."); }
            return false;
        }
        // A heavy group throttles the card on every pass, so repeating it cannot clear a
        // transient the group itself causes: the check after the repeat reads the same
        // throttled rate and aborts a run that a recovered card would have kept. The recovery
        // reading matches the baseline, so the environment did not change. A card that is
        // genuinely unstable fails the recovery above and still aborts here.
        if (log_) { log_("GPU recovered after the repeat. Keeping " + std::string(stage) + "."); }
    }
    const double drift = rate_distance(current.rates, baseline);
    quality.drift_bp = std::max(quality.drift_bp, int(std::lround(10000 * drift)));
    ++quality.checks;
    return true;
}
} // namespace ninfer::calibration
