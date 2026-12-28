#pragma once

// An executor whose sequences keep a part of their attention caches on each of several devices
// (Mistral 5's pipeline stages) offers cache_ranks() and forms of its cache queries that take the
// device's rank: a sequence has room only where every one of them has. Every other executor counts
// as one rank.

#include <cstddef>
#include <cstdint>

namespace ninfer::runtime {

// One rank's caches, behind the names of the queries that take no rank.
template <class Executor>
struct CacheRank {
    static constexpr bool ranked = requires(const Executor& executor) { executor.cache_ranks(); };

    const Executor& executor;
    std::size_t rank = 0;

    [[nodiscard]] static std::size_t count(const Executor& executor) {
        if constexpr (ranked) {
            return executor.cache_ranks();
        } else {
            return 1;
        }
    }

    // The room that the sequences' growing caches share (shared_context.h).
    [[nodiscard]] std::uint64_t shared_bytes() const {
        if constexpr (ranked) {
            return executor.shared_bytes(rank);
        } else {
            return executor.shared_bytes();
        }
    }

    [[nodiscard]] std::uint64_t context_bytes(std::uint32_t positions) const {
        if constexpr (ranked) {
            return executor.context_bytes(rank, positions);
        } else {
            return executor.context_bytes(positions);
        }
    }

    [[nodiscard]] std::uint32_t backed_positions(std::uint32_t sequence) const {
        if constexpr (ranked) {
            return executor.backed_positions(rank, sequence);
        } else {
            return executor.backed_positions(sequence);
        }
    }

    // The page pool (kv_page_pool.h).
    [[nodiscard]] std::uint64_t pool_pages() const {
        if constexpr (ranked) {
            return executor.kv_pool_pages(rank);
        } else {
            return executor.kv_pool_pages();
        }
    }

    [[nodiscard]] std::uint64_t pages_for(std::uint32_t sequence, std::uint32_t positions) const {
        if constexpr (ranked) {
            return executor.pages_for(rank, sequence, positions);
        } else {
            return executor.pages_for(sequence, positions);
        }
    }

    [[nodiscard]] std::uint64_t held_pages(std::uint32_t sequence) const {
        if constexpr (ranked) {
            return executor.held_pages(rank, sequence);
        } else {
            return executor.held_pages(sequence);
        }
    }
};

} // namespace ninfer::runtime
