#pragma once

#include "models/expert_profile.h"

#include <cstddef>
#include <span>
#include <stdexcept>
#include <vector>

namespace ninfer::models::mistral5 {

// Whether a prompt chunk takes the streamed layer-bank path. The boundary is the same
// grouped-pair boundary as the expert kernels: shorter calls can leave their misses to the CPU.
[[nodiscard]] inline bool prompt_chunk_streams(int tokens, int routes, int grouped_pairs) {
    return tokens > 0 && routes > 0 && grouped_pairs > 0 &&
           std::size_t(tokens) * std::size_t(routes) >= std::size_t(grouped_pairs);
}

// Select the global profile rows owned by one pipeline stage. The stage view's bank_sources map
// is also the map used to put its delivery's route counts back into the global profile order.
[[nodiscard]] inline ExpertRouteCounts
pipeline_expert_profile(const ExpertRouteCounts& global,
                        std::span<const std::size_t> bank_sources) {
    ExpertRouteCounts out;
    out.reserve(bank_sources.size());
    for (const std::size_t source : bank_sources) {
        if (source >= global.size()) {
            throw std::invalid_argument("Mistral 5 routing profile has no stage bank");
        }
        out.push_back(global[source]);
    }
    return out;
}

// Merge one stage's local delivery totals into a global, zero-initialized profile. `seen` prevents
// two stages from claiming the same global bank; each row must retain its source bank's width.
inline void merge_pipeline_expert_totals(ExpertRouteCounts& out,
                                         std::span<const std::size_t> bank_sources,
                                         const ExpertRouteCounts& local,
                                         std::vector<unsigned char>& seen) {
    if (bank_sources.size() != local.size() || seen.size() != out.size()) {
        throw std::invalid_argument("Mistral 5 pipeline route map has the wrong dimensions");
    }
    for (std::size_t layer = 0; layer < local.size(); ++layer) {
        const std::size_t source = bank_sources[layer];
        if (source >= out.size() || seen[source]) {
            throw std::logic_error("Mistral 5 pipeline banks overlap or exceed the model");
        }
        if (local[layer].size() != out[source].size()) {
            throw std::logic_error("Mistral 5 pipeline delivery returned the wrong bank width");
        }
        out[source]  = local[layer];
        seen[source] = 1;
    }
}

} // namespace ninfer::models::mistral5
