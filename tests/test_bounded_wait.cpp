#include "core/bounded_wait.h"

#include <atomic>
#include <chrono>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

int failures = 0;

void check(bool condition, const char* label) {
    if (!condition) {
        std::cerr << "expectation failed: " << label << '\n';
        ++failures;
    }
}

template <class Error, class Fn>
void expect_throw(Fn&& fn, const char* label) {
    try {
        fn();
    } catch (const Error&) {
        return;
    } catch (...) {
        check(false, label);
        return;
    }
    check(false, label);
}

} // namespace

int main() {
    using namespace std::chrono;
    using ninfer::BoundedWaitCancelled;
    using ninfer::BoundedWaitControl;
    using ninfer::BoundedWaitTimeout;

    BoundedWaitControl control;
    control.timeout       = milliseconds(1000);
    control.poll_interval = microseconds(1);
    int ready_calls       = 0;
    ninfer::wait_bounded(
        [&] {
            return ++ready_calls == 3;
        },
        control);
    check(ready_calls == 3, "a ready predicate completes after polling");

    control.timeout       = milliseconds(5);
    control.poll_interval = microseconds(100);
    ready_calls           = 0;
    expect_throw<BoundedWaitTimeout>(
        [&] {
            ninfer::wait_bounded(
                [&] {
                    ++ready_calls;
                    return false;
                },
                control);
        },
        "an unfinished wait reaches its deadline");
    check(ready_calls > 1, "the timeout actually polls the predicate");

    std::atomic<int> cancellation_calls{0};
    control.timeout       = milliseconds(1000);
    control.poll_interval = microseconds(100);
    control.cancelled     = [&] { return ++cancellation_calls >= 3; };
    expect_throw<BoundedWaitCancelled>(
        [&] {
            ninfer::wait_bounded(
                [] { return false; },
                control);
        },
        "cancellation interrupts an unfinished wait");
    check(cancellation_calls.load() >= 3, "the cancellation callback is observed");

    control.cancelled = {};
    control.timeout   = milliseconds(0);
    expect_throw<std::invalid_argument>(
        [&] { ninfer::wait_bounded([] { return true; }, control); },
        "a zero timeout is rejected instead of becoming infinite");

    control.timeout = milliseconds(1000);
    expect_throw<std::logic_error>(
        [&] {
            ninfer::wait_bounded(
                []() -> bool { throw std::logic_error("injected readiness error"); },
                control);
        },
        "readiness errors reach the caller");

    if (failures != 0) { return 1; }
    std::cout << "bounded wait policy checks passed\n";
    return 0;
}
