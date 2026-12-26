#pragma once

#include <algorithm>
#include <chrono>
#include <functional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

namespace ninfer {

// A bounded wait is a host-side policy, not a CUDA cancellation mechanism. The ready predicate must
// be nonblocking (cudaStreamQuery/cudaEventQuery have that contract). A timeout or cancellation is
// reported to the caller; it does not abandon work that is still queued on a device.
class BoundedWaitTimeout : public std::runtime_error {
public:
    explicit BoundedWaitTimeout(const std::string& message) : std::runtime_error(message) {}
};

class BoundedWaitCancelled : public std::runtime_error {
public:
    explicit BoundedWaitCancelled(const std::string& message) : std::runtime_error(message) {}
};

struct BoundedWaitControl {
    // A hard backstop for a call that cannot make progress. Zero is invalid rather than an
    // accidental infinite wait. The PP2 default is longer than the device stall watch so normal
    // host-expert service can use the existing progress-aware watch first.
    std::chrono::milliseconds timeout{300000};
    std::function<bool()> cancelled{};
    std::chrono::microseconds poll_interval{100};
};

namespace detail {

template <class Ready, class Sleep>
void wait_bounded_with_sleep(Ready&& ready, const BoundedWaitControl& control, Sleep&& sleep) {
    if (control.timeout.count() <= 0) {
        throw std::invalid_argument("a bounded wait needs a positive timeout");
    }
    if (control.poll_interval.count() <= 0) {
        throw std::invalid_argument("a bounded wait needs a positive poll interval");
    }
    using Clock = std::chrono::steady_clock;
    const auto deadline = Clock::now() + control.timeout;
    for (;;) {
        if (control.cancelled && control.cancelled()) {
            throw BoundedWaitCancelled("bounded wait cancelled");
        }
        if (ready()) { return; }
        const auto now = Clock::now();
        if (now >= deadline) {
            throw BoundedWaitTimeout("bounded wait exceeded " +
                                     std::to_string(control.timeout.count()) + " ms");
        }
        const auto remaining =
            std::chrono::duration_cast<std::chrono::microseconds>(deadline - now);
        const auto pause = std::min(control.poll_interval, remaining);
        if (pause.count() > 0) { sleep(pause); }
    }
}

} // namespace detail

// Poll `ready` until it reports completion, cancellation, or the hard deadline. Errors from the
// predicate and cancellation callback propagate unchanged.
template <class Ready>
void wait_bounded(Ready&& ready, const BoundedWaitControl& control) {
    detail::wait_bounded_with_sleep(
        std::forward<Ready>(ready), control,
        [](std::chrono::microseconds pause) { std::this_thread::sleep_for(pause); });
}

} // namespace ninfer
