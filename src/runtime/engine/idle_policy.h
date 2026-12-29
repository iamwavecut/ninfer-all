#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace ninfer::runtime {

// A D2D probe reports payload GB/s. Budget a quarter millisecond of
// copies for a matrix read. Admission is conservative, not a time bound.
// Round down to the size of one interruptible staging transfer.
inline constexpr std::size_t kMaxIdleMatrix = 192ULL << 20;
inline std::size_t idle_matrix_capacity(std::size_t free_bytes, double d2d) noexcept {
    if (!(d2d > 0) || !std::isfinite(d2d)) { return 0; }
    const auto cap = std::min(kMaxIdleMatrix, free_bytes / 32);
    const auto bytes = static_cast<std::size_t>(std::min(double(cap), d2d * 250000.0));
    return (bytes >> 20) << 20;
}


// Only one scheduler parks the worker. Multiple callers may be preparing
// or admitting work. A request that arrives and finishes inside one sample
// still invalidates it. No CUDA call or mutex sits on the caller's path.
struct IdleGate {
    std::atomic<bool> parked{false}, stopped{false};
    std::atomic<unsigned> ingress{0};
    std::atomic<std::uint64_t> epoch{0};

    void enter() noexcept { ++ingress; ++epoch; }
    void leave() noexcept { ++epoch; --ingress; }
    void park(bool ready) noexcept {
        if (ready) { ++epoch; parked = true; }
        else { parked = false; ++epoch; }
    }
    bool open(std::uint64_t ticket) const noexcept {
        return !stopped && parked && !ingress && epoch == ticket;
    }
};

// Read clocks only under load. A clock falling because the GPU is idle
// is not evidence that a different schedule will run faster.
struct OperatingPoint {
    double power = 0, sm = 0, memory = 0;
    double pending = 0, next_sm = 0, next_memory = 0;
    unsigned count = 0;

    static bool close(double a, double b, double fraction) {
        return std::abs(a - b) <= fraction * std::max(a, b);
    }

    bool observe(double cap, double clock, double mem, bool loaded) {
        if (loaded && clock && mem && !sm) { sm = clock; memory = mem; }
        const bool changed = !close(cap, power, 0.05);
        if (!changed && (!loaded || !clock || !mem)) { return false; }
        if (!changed && close(sm, clock, 0.15) && close(memory, mem, 0.12)) {
            count = 0;
            return false;
        }
        const double current_sm = loaded ? clock : sm, current_mem = loaded ? mem : memory;
        if (!close(pending, cap, 0.05) || !close(next_sm, current_sm, 0.12) ||
            !close(next_memory, current_mem, 0.12)) { count = 0; }
        pending = cap;
        next_sm = current_sm;
        next_memory = current_mem;
        if (++count < 3) { return false; }
        power = cap;
        sm = current_sm;
        memory = current_mem;
        count = 0;
        return true;
    }
};

// One ABBA block is a vote. Alternate which arm goes first between
// blocks. Reject a nominal win that depends on one sample or high jitter.
struct IdleComparison {
    static constexpr int blocks = 7;
    std::array<double, blocks> gains{};
    int count = 0;
    bool valid = true;

    void add(double a0, double b0, double b1, double a1) noexcept {
        if (count >= blocks || !(std::min({a0, a1, b0, b1}) > 0) ||
            !std::isfinite(a0 + a1 + b0 + b1)) {
            valid = false;
            return;
        }
        gains[count++] = 1 - (b0 + b1) / (a0 + a1);
    }
    bool wins(bool pipeline = false) const noexcept {
        if (!valid || count != blocks) { return false; }
        auto sorted = gains;
        std::sort(sorted.begin(), sorted.end());
        const double median = sorted[blocks / 2];
        if (sorted[1] < 0.02 || median < (pipeline ? 0.10 : 0.05)) { return false; }
        for (auto& value : sorted) { value = std::abs(value - median); }
        std::sort(sorted.begin(), sorted.end());
        return sorted[blocks / 2] < median / 2;
    }
};

} // namespace ninfer::runtime
