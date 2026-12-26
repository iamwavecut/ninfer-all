#pragma once

#include "core/device_buffer.h"
#include "ninfer/types_fwd.h"
#include "runtime/contract/resources.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace ninfer::runtime {

// The device's memory after the weights does not hold the Engine's runtime reservation for the KV
// capacity asked for. The device's memory runs short, so an Engine that chose drafts without
// --spec loads again without them (Engine::Impl::construct).
struct KvCapacityShortage : DeviceMemoryExhausted {
    using DeviceMemoryExhausted::DeviceMemoryExhausted;
};

// `available_runtime_bytes` is the primary device's free memory after weights;
// `extra_rank_available_bytes` is the same for each further device, in the order of
// `curve.extra_ranks`. The capacity is the largest that fits every device, and a failure names the
// device that could not hold it.
[[nodiscard]] KvCapacityResolution
resolve_kv_capacity(const KvCapacityPolicy& policy, const SequenceCapacityCurve& curve,
                    std::size_t available_runtime_bytes,
                    std::span<const std::size_t> extra_rank_available_bytes = {});

// Whether the capacity asked for fits every device: the explicit capacity, or under automatic
// capacity the smallest reservation beside the headroom.
[[nodiscard]] bool kv_capacity_fits(const KvCapacityPolicy& policy,
                                    const SequenceCapacityCurve& curve,
                                    std::size_t available_runtime_bytes,
                                    std::span<const std::size_t> extra_rank_available_bytes = {});

// What each device (device 0 first) keeps free beyond the Engine's reservation for the KV cache
// asked for, negative where it falls short: the explicit capacity, or `automatic_page_groups` Main
// page groups (and the resident ones) under automatic capacity, which also keeps its headroom free
// on every device. The page count is held to the curve's range.
[[nodiscard]] std::vector<std::int64_t>
kv_capacity_spare(const KvCapacityPolicy& policy, const SequenceCapacityCurve& curve,
                  std::uint32_t automatic_page_groups, std::size_t available_runtime_bytes,
                  std::span<const std::size_t> extra_rank_available_bytes = {});

// Whether drafts that the Engine chose without --spec for several requests may stay: the KV pool
// beside them holds every request's whole context (`context_tokens` together), or at least half of
// the tokens it would hold without drafts.
[[nodiscard]] constexpr bool drafts_leave_kv(std::uint64_t drafted_tokens,
                                             std::uint64_t plain_tokens,
                                             std::uint64_t context_tokens) noexcept {
    return drafted_tokens >= context_tokens || 2U * drafted_tokens >= plain_tokens;
}

// What a KV pool with a host tier (--kv-host-mib) has to work with.
struct KvHostTierRoom {
    std::uint64_t device_bytes      = 0; // the device's room for the pool
    std::uint64_t page_bytes        = 0; // the part of a page that may lie in the tier
    std::uint64_t device_page_bytes = 0; // what every page keeps on the device beside that
    std::uint64_t budget_pages      = 0; // pages the tier may hold
};

struct KvHostSplit {
    std::uint64_t device_pages = 0;
    std::uint64_t host_pages   = 0;
};

// Divides a pool of at most `target_pages` pages: the device holds what it can, the tier the rest.
// At least one page lies on the device; the pool is empty where the device has no room for one.
[[nodiscard]] constexpr KvHostSplit split_kv_pool(const KvHostTierRoom& room,
                                                  std::uint64_t target_pages) noexcept {
    const std::uint64_t step = room.page_bytes + room.device_page_bytes;
    const std::uint64_t held = room.device_bytes / step;
    if (held == 0) { return {}; }
    if (target_pages <= held) { return {.device_pages = target_pages}; }
    std::uint64_t reach = (room.device_bytes + room.budget_pages * room.page_bytes) / step;
    if (room.device_page_bytes != 0) {
        reach = std::min(reach, (room.device_bytes - room.page_bytes) / room.device_page_bytes);
    }
    const std::uint64_t pages = std::min(target_pages, std::max(reach, held));
    if (pages == held) { return {.device_pages = held}; }
    const std::uint64_t host =
        (pages * step - room.device_bytes + room.page_bytes - 1U) / room.page_bytes;
    return {.device_pages = pages - host, .host_pages = host};
}

} // namespace ninfer::runtime
