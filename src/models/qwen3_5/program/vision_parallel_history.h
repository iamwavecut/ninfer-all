#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <vector>

namespace ninfer::models::qwen3_5 {

// Arm zero is the original serial encode. Subsequent arms are feasible,
// deterministic partitions in increasing worker-count order. Timings are
// obtained from real windows, never from an extra encode in auto mode.
class VisionScheduleHistory {
public:
    explicit VisionScheduleHistory(std::size_t arms) : stats_(arms) {
        if (!arms) { throw std::invalid_argument("empty Vision schedule"); }
    }

    [[nodiscard]] std::size_t choose() const noexcept {
        // Interleave exploration: serial first, then each feasible partition,
        // twice. A one-off tail uses serial, not an expensive calibration.
        for (std::size_t n = 0; n < 2; ++n) {
            for (std::size_t i = 0; i < stats_.size(); ++i) {
                if (stats_[i].samples <= n) { return i; }
            }
        }
        // Sparse refresh handles temperature/clock/host-load changes without
        // ever repeating a window or interrupting the request for profiling.
        if (completed_ % 32 == 0) {
            return static_cast<std::size_t>(
                std::min_element(stats_.begin(), stats_.end(),
                                 [](const auto& a, const auto& b) { return a.last < b.last; }) -
                stats_.begin());
        }
        std::size_t best = 0;
        for (std::size_t i = 1; i < stats_.size(); ++i) {
            // Prefer fewer workers unless the gain exceeds the noise margin.
            if (stats_[i].ms < stats_[best].ms * 0.95) { best = i; }
        }
        return best;
    }

    void observe(std::size_t arm, double ms) {
        if (arm >= stats_.size() || !std::isfinite(ms) || ms <= 0) {
            throw std::invalid_argument("invalid Vision schedule observation");
        }
        auto& s = stats_[arm];
        s.ms    = s.samples == 0 ? ms : s.samples == 1 ? (s.ms + ms) / 2 : s.ms * 0.75 + ms * 0.25;
        ++s.samples;
        s.last = ++completed_;
    }

    [[nodiscard]] std::uint64_t completed() const noexcept { return completed_; }
private:
    struct Stats {
        double ms             = 0;
        std::uint64_t samples = 0, last = 0;
    };

    std::vector<Stats> stats_;
    std::uint64_t completed_ = 0;
};

// Executor-local, bounded metadata only; no pixels, embeddings or VRAM.
// Exact geometry + feasible assignments form the key. LRU avoids accumulating
// arbitrary input resolutions over a long-lived server.
class VisionScheduleCache {
public:
    using Key = std::vector<std::size_t>;

    VisionScheduleHistory& get(const Key& key, std::size_t arms) {
        auto it = entries_.find(key);
        if (it == entries_.end()) {
            if (entries_.size() >= 64) {
                auto old = std::min_element(
                    entries_.begin(), entries_.end(),
                    [](const auto& a, const auto& b) { return a.second.used < b.second.used; });
                entries_.erase(old);
            }
            it = entries_.try_emplace(key, Entry{VisionScheduleHistory(arms), 0}).first;
        }
        it->second.used = ++tick_;
        return it->second.history;
    }

    [[nodiscard]] std::size_t size() const noexcept { return entries_.size(); }
private:
    struct Entry {
        VisionScheduleHistory history;
        std::uint64_t used;
    };

    std::map<Key, Entry> entries_;
    std::uint64_t tick_ = 0;
};

} // namespace ninfer::models::qwen3_5
