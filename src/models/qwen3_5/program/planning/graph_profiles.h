#pragma once
#include "models/qwen3_5/program/program.h"
#include "ninfer/ops/attention_geometry.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace ninfer::models::qwen3_5::detail {

// Rounds of at most this many rows replay a CUDA Graph captured for their exact row count. A wider
// ordinary round runs its kernels directly at its exact row count: its kernels are long enough that
// the launches keep ahead of the device, and it needs no capture, padding or graph memory.
inline constexpr std::uint32_t kMaximumGraphRows = 8;

[[nodiscard]] constexpr std::uint32_t graph_rows(std::uint32_t max_concurrency) {
    return max_concurrency < kMaximumGraphRows ? max_concurrency : kMaximumGraphRows;
}

// The device memory that CUDA graphs take: `first` once, with the first of them, and for every
// topology class of a drafting round `narrow` where one to four requests decode together and `wide`
// where more do, a class for 64 text layers.
struct GraphPrice {
    std::size_t first  = 0;
    std::size_t narrow = 0;
    std::size_t wide   = 0;

    [[nodiscard]] constexpr std::size_t draft_class(std::uint32_t batch_size) const {
        return batch_size <= 4U ? narrow : wide;
    }
};

// The price on a device of this compute capability, above what the captures at startup took
// (cuda_graph_measured_bytes; Qwen3.8-27B, 64 layers, with MTP 3 to 7 and DFlash2 5 for one, four and
// eight requests, 2026-12-24 and 25). A class takes more with some drivers: 6.4 MiB on Ampere and Ada
// on one day's hosts, 11.6 on an RTX 4090 with driver 615.71. On Blackwell it took 2.6, on Turing 8.5
// beside 62 with the first graph, and on Volta 8.8, or 30 for more than four requests. The 40 layers
// of Qwen3.6-35B-A3B take as much a class. Pascal has not been measured.
[[nodiscard]] constexpr std::optional<GraphPrice> measured_graph_price(int capability) {
    constexpr std::size_t kMiB = 1024ULL * 1024ULL;
    switch (capability) {
    case 120: return GraphPrice{.narrow = 6 * kMiB, .wide = 6 * kMiB};
    case 89:
    case 86:
    case 80: return GraphPrice{.narrow = 16 * kMiB, .wide = 16 * kMiB};
    case 75: return GraphPrice{.first = 64 * kMiB, .narrow = 16 * kMiB, .wide = 16 * kMiB};
    case 70: return GraphPrice{.narrow = 12 * kMiB, .wide = 40 * kMiB};
    default: return std::nullopt;
    }
}

// One-token decode profiles of rounds of `batch_size` requests; profiles whose attention takes the
// same route share an executable.
[[nodiscard]] std::vector<GraphExecutionProfile>
ordinary_graph_profiles(std::uint32_t capacity, ops::AttentionHeadGeometry attention,
                        KvCacheStorage storage, std::uint32_t batch_size);
// An MTP round of `batch_size` requests verifies verify_window drafts and proposes draft_window for
// the next round: as many as it verifies, or in a copy round the whole draft window. The target's
// attention geometry, the KV storage and the count of requests decide which attention route each
// profile takes, and so which profiles can share an executable: the prompt route that short
// contexts take exists for a single request only.
[[nodiscard]] std::vector<GraphExecutionProfile>
mtp_graph_profiles(std::uint32_t capacity, std::uint32_t verify_window, std::uint32_t draft_window,
                   ops::AttentionHeadGeometry attention, KvCacheStorage storage,
                   std::uint32_t batch_size);

// The widths of an MTP round without a copy: the draft window, and under --adaptive-mtp also one
// draft and those from three up. Two drafts commit tokens at about the rate of the better of one and
// three, and each width costs graphs of its own for every count of requests.
[[nodiscard]] inline std::vector<std::uint32_t> mtp_neural_windows(std::uint32_t draft_window,
                                                                   bool adaptive) {
    std::vector<std::uint32_t> windows;
    for (std::uint32_t window = 1; adaptive && window < draft_window; ++window) {
        if (window != 2) { windows.push_back(window); }
    }
    windows.push_back(draft_window);
    return windows;
}

// The widths a masked drafter's rounds verify without a copy: the draft window, and under
// --adaptive-mtp also half of it (MaskedWidthController picks one a round), narrowest first.
[[nodiscard]] inline std::vector<std::uint32_t> masked_neural_windows(std::uint32_t draft_window,
                                                                      bool adaptive) {
    const std::uint32_t narrow = draft_window / 2U;
    if (!adaptive || narrow == 0) { return {draft_window}; }
    return {narrow, draft_window};
}

[[nodiscard]] std::vector<GraphExecutionProfile> dflash_graph_profiles(SpeculativeBackend backend,
                                                                       std::uint32_t capacity,
                                                                       std::uint32_t draft_window,
                                                                       std::uint32_t batch_size);

} // namespace ninfer::models::qwen3_5::detail
