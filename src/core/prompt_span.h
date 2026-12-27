#pragma once

// When a prompt span pays. With host or disk experts a span runs several prompt chunks block by
// block, so that the experts a block's device cache lacks cross the bus once for all of them; its
// chunks' rows wait between the blocks in buffers of the span.

#include "core/growable_region.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace ninfer {

class ExpertDelivery;

struct PromptSpanMemory {
    // The expert cache beside the span: elastic, it lends the buffers while a span runs; of a given
    // size (--expert-cache-mib), or automatic but not elastic, it leaves them their memory for
    // good.
    enum class Cache { Elastic, Given, Automatic };

    Cache kind = Cache::Elastic;
    // Free on the device beside all else and two whole-layer banks. An elastic cache has what the
    // growing KV caches have not taken: a span that no longer fits beside them runs as its halves.
    std::uint64_t room    = 0;
    std::uint64_t cache   = 0; // the expert cache's
    std::uint64_t experts = 0; // every routed expert's
};

// Whether a span with `others` chunks after its first pays for `buffers` bytes. A chunk routes to
// nearly every expert of every block, so each of the others alone would copy or read about what the
// cache lacks. An elastic cache keeps its most routed experts in what it has not lent: the span
// copies those that gave way, and decode after it copies them back, at most once each. Buffers that
// stay take at most half the memory beside a given cache, an eighth of an automatic one's.
[[nodiscard]] constexpr bool span_pays(const PromptSpanMemory& memory, std::uint64_t buffers,
                                       std::uint64_t others) {
    if (memory.cache >= memory.experts || buffers > memory.room) { return false; }
    switch (memory.kind) {
    case PromptSpanMemory::Cache::Elastic:
        return others * (memory.experts - memory.cache) > 2 * buffers;
    case PromptSpanMemory::Cache::Given:
        return 2 * buffers <= memory.room;
    case PromptSpanMemory::Cache::Automatic:
        return 8 * buffers <= memory.room;
    }
    return false;
}

// The cache's kind and size where `room` is what the device has left for an automatic one.
[[nodiscard]] constexpr PromptSpanMemory span_memory(bool elastic,
                                                     std::optional<std::uint64_t> given,
                                                     std::uint64_t room, std::uint64_t experts) {
    using Cache = PromptSpanMemory::Cache;
    return {.kind    = elastic ? Cache::Elastic
                       : given ? Cache::Given
                               : Cache::Automatic,
            .room    = room,
            .cache   = given.value_or(room),
            .experts = experts};
}

// The first half of `tokens` in whole chunks, for a span whose buffers the cache cannot lend; 0 for
// one chunk or less.
[[nodiscard]] constexpr std::size_t half_span(std::size_t tokens, std::size_t chunk) {
    return tokens <= chunk ? 0 : (tokens / 2 + chunk - 1) / chunk * chunk;
}

// The bytes a cache needs to hold every expert of `banks` (each with an ExpertDeliveryLayer
// `delivery`), each layer's in slots of its own largest expert's room.
template <typename Banks>
[[nodiscard]] std::uint64_t all_expert_bytes(const Banks& banks) {
    constexpr std::uint64_t align = 256;
    std::uint64_t all             = 0;
    for (const auto& bank : banks) {
        std::vector<std::uint64_t> sizes;
        for (const auto& expert : bank.delivery.experts) {
            sizes.resize(std::max(sizes.size(), expert.size()), 0);
            for (std::size_t b = 0; b < expert.size(); ++b) {
                const std::uint64_t bytes = expert[b].bytes + expert[b].zero_tail;
                sizes[b]                  = std::max(sizes[b], (bytes + align - 1) / align * align);
            }
        }
        std::uint64_t slot = 0;
        for (const auto bytes : sizes) { slot += bytes; }
        all += slot * bank.delivery.experts.size();
    }
    return all;
}

// Beside an elastic expert cache, `bytes` for a span on the cache's device: the cache gives memory
// back when the device keeps less than them and `reserve`, and its granules become the span's
// (vmm::GranuleExchange). Empty when the cache has less to give. Outside capture.
[[nodiscard]] GrowableRegion borrow_span(ExpertDelivery& delivery, std::size_t bytes,
                                         std::size_t reserve);
// After the span: its buffers back to the expert cache, once the span's work on `stream` is done.
void return_span(ExpertDelivery& delivery, GrowableRegion& borrowed, cudaStream_t stream);

// Returns a span that an error ends, its own errors swallowed under that one. A call that
// completes returns the span itself, so that an error there reaches it.
struct SpanGuard {
    ExpertDelivery* delivery;
    GrowableRegion& borrowed;
    cudaStream_t stream;
    ~SpanGuard();
};

// Inside a vmm::GranuleExchange, `bytes` more of the current device's memory in granules beside
// `reserve`: what an elastic cache has to give for them, 0 when it need not. That is what the
// device lacks. Under WDDM, where a granule that the driver creates can cost seconds, it is every
// byte that the exchange does not hold, unless the device has room to spare.
[[nodiscard]] std::size_t loan_lack(std::size_t bytes, std::size_t reserve);
// Whether the device has them, the exchange's granules included.
[[nodiscard]] bool loan_fits(std::size_t bytes, std::size_t reserve);
// Has the elastic cache of the current device make that room; loan_fits says whether it could.
void make_loan_room(ExpertDelivery& delivery, std::size_t bytes, std::size_t reserve);

// `bytes` as a region; empty when the device lacks them. Under WDDM it takes the exchange's
// granules first, elsewhere it is one piece and the exchange's go to the device.
[[nodiscard]] GrowableRegion loan_region(std::size_t bytes);

} // namespace ninfer
