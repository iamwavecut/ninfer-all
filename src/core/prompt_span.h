#pragma once

// When a prompt span pays. With host or disk experts a span runs several prompt chunks block by
// block, so that the experts a block's device cache lacks cross the bus once for all of them; its
// chunks' rows wait between the blocks in buffers of the span.

#include <cstdint>
#include <optional>

namespace ninfer {

struct PromptSpanMemory {
    // The expert cache beside the span: elastic, it lends the buffers while a span runs; of a given
    // size (--expert-cache-mib), or automatic but not elastic, it leaves them their memory for good.
    enum class Cache { Elastic, Given, Automatic };

    Cache kind            = Cache::Elastic;
    std::uint64_t room    = 0; // free on the device beside all else and two whole-layer banks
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
    case PromptSpanMemory::Cache::Given: return 2 * buffers <= memory.room;
    case PromptSpanMemory::Cache::Automatic: return 8 * buffers <= memory.room;
    }
    return false;
}

// The cache's kind and size where `room` is what the device has left for an automatic one.
[[nodiscard]] constexpr PromptSpanMemory span_memory(bool elastic,
                                                     std::optional<std::uint64_t> given,
                                                     std::uint64_t room, std::uint64_t experts) {
    using Cache = PromptSpanMemory::Cache;
    return {.kind    = elastic ? Cache::Elastic : given ? Cache::Given : Cache::Automatic,
            .room    = room,
            .cache   = given.value_or(room),
            .experts = experts};
}

} // namespace ninfer
