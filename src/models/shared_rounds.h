#pragma once

#include "core/device_launch.h"
#include "core/device_wait.h"

#include <cuda_runtime.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace ninfer::models {

// The rounds that two sequences share, of every total of rows from 2 to `most`: each run eagerly,
// captured, then timed by a replay, whose seconds a plan of the first rounds starts from
// (runtime::SharedRoundPlanner::seed). round(tokens, widths) verifies widths[j] tokens of sequence
// j and settle() takes both sequences back to their start; reserve(widths) says whether the caches
// hold such a round (false ends the list).
template <typename Reserve, typename Round, typename Settle>
[[nodiscard]] std::vector<std::pair<std::uint32_t, double>>
time_shared_rounds(std::uint32_t most, cudaStream_t stream, Reserve&& reserve, Round&& round,
                   Settle&& settle) {
    std::vector<std::pair<std::uint32_t, double>> times;
    const auto wait = [&] { CUDA_CHECK(ninfer::wait_for_stream(stream)); };
    for (std::uint32_t rows = 2; rows <= most; ++rows) {
        const std::array<std::uint32_t, 2> widths{rows - rows / 2, rows / 2};
        if (!reserve(widths)) { break; }
        const std::vector<std::int32_t> tokens(rows, 2);
        double seconds = 0.0;
        for (int pass = 0; pass < 3; ++pass) {
            wait();
            const auto start = std::chrono::steady_clock::now();
            round(tokens, widths);
            wait();
            seconds =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            settle();
        }
        times.emplace_back(rows, seconds);
    }
    return times;
}

} // namespace ninfer::models
