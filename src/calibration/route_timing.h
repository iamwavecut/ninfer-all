#pragma once

#include "calibration/device_calibration.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::calibration::timing {

// On short launches many elapsed times can fall in the same bin. Average the central
// samples so that a single sample moving across the median does not move the whole block.
inline double block_time(std::span<float> samples, bool startup) {
    std::sort(samples.begin(), samples.end());
    if (startup || samples.size() < 5) { return samples[samples.size() / 2]; }
    const auto trim = samples.size() / 5;
    return std::accumulate(samples.begin() + trim, samples.end() - trim, 0.0) /
           (samples.size() - 2 * trim);
}

using Times = std::vector<double>;

inline double total_us(const Times& times) {
    return std::accumulate(times.begin(), times.end(), 0.0);
}

struct Trial {
    std::string name;
    Times screen;
    Times first;
    Times second;
    double confirmed = 0;
    double low_ratio = 0;
    double high_ratio = 0;
};

// The screen selects work, not the winner. Keep both sides of the margin and
// compare near neighbours against the same reference. Preserve catalog order.
inline void shortlist(std::vector<Trial>& trials, const Times& base, double margin, bool startup) {
    std::erase_if(trials, [&](const Trial& trial) {
        return !beats_reference(base, trial.screen, startup ? margin : margin / 2);
    });
    if (trials.empty()) { return; }
    const auto best = std::min_element(trials.begin(), trials.end(), [](const Trial& a, const Trial& b) {
        return total_us(a.screen) < total_us(b.screen);
    });
    if (startup) {
        if (best != trials.begin()) { trials.front() = std::move(*best); }
        trials.resize(1);
        return;
    }
    const double limit = total_us(best->screen) * 1.02;
    std::erase_if(trials, [&](const Trial& trial) { return total_us(trial.screen) > limit; });
}

// Spend extra samples only on ambiguous offline decisions. The startup path has a deadline.
inline bool refine(const std::vector<Trial>& trials, const Times& base, double margin) {
    return trials.size() > 1 ||
           (!trials.empty() && !beats_reference(base, trials.front().screen, margin + 0.02));
}

struct Comparison {
    bool accepted;
    bool split;
    int gain_bp;
    int spread_bp;
};

// Compare the same products across both passes. A single slow product can veto a win.
inline Comparison confirm(const Times& first, const Times& second, Trial& trial, double margin) {
    const auto passes = [&](const Times& x, const Times& y) {
        return beats_reference(x, y, margin);
    };
    const bool split = passes(first, trial.first) != passes(second, trial.second);
    const auto gain = [](double ratio) {
        return std::isfinite(ratio) ? int(std::lround(10000 * (1 - std::min(ratio, 2.0)))) : -10000;
    };
    const double forward = total_us(trial.first) / total_us(first);
    const double reverse = total_us(trial.second) / total_us(second);
    trial.low_ratio = std::min(forward, reverse);
    trial.high_ratio = std::max(forward, reverse);
    const int spread = std::abs(gain(forward) - gain(reverse));
    Times base = first, candidate = trial.first;
    for (std::size_t i = 0; i < base.size(); ++i) {
        base[i] += second[i];
        candidate[i] += trial.second[i];
    }
    const bool accepted = !split && passes(first, trial.first) && passes(base, candidate);
    trial.confirmed = accepted ? total_us(candidate) : 0;
    return {accepted, split, gain(total_us(candidate) / total_us(base)), spread};
}

// Even a small advantage matters when both passes separate the two schedules.
// Break ties in catalog order only inside the fastest schedule's measured range,
// and cap the cost of a tie at one percent of its combined time.
inline const Trial* winner(const std::vector<Trial>& trials) {
    const Trial* best = nullptr;
    for (const auto& trial : trials) {
        if (trial.confirmed > 0 && (!best || trial.confirmed < best->confirmed)) { best = &trial; }
    }
    if (!best) { return nullptr; }
    for (const auto& trial : trials) {
        if (trial.confirmed > 0 && trial.confirmed <= best->confirmed * 1.01 &&
            trial.low_ratio <= best->high_ratio && best->low_ratio <= trial.high_ratio) {
            return &trial;
        }
    }
    return best;
}

} // namespace ninfer::calibration::timing
