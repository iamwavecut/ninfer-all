#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace ninfer::runtime {

// Snapshot of one sequence slot's KV pool accounting used by admission, idle eviction, and
// active-generation preemption when a fixed-slot engine shares a token pool smaller than
// `slots * max_context`.
struct KvPoolSlotState {
    std::uint32_t slot            = 0;
    bool active                   = false;
    bool eligible_victim          = true; // false while awaiting grammar mask / rewind / branches
    std::uint64_t request_id      = 0;
    std::uint64_t last_used       = 0;
    std::uint64_t reserved_tokens = 0; // active request's prompt/current + step headroom reservation
    std::uint64_t resident_tokens = 0; // tokens currently backed on device (active or idle)
    std::uint64_t next_step_tokens = 0; // active request's worst-case position after the next step
};

// Worst-case extra device bytes required when `sequences` slots partition a shared pool of tokens
// across `attention_layers` independently VMM-mapped layers (256-token backing tiles plus one VMM
// granule of boundary rounding per slot and layer).
[[nodiscard]] inline std::size_t kv_pool_vmm_slack_bytes(std::uint32_t sequences,
                                                         std::uint32_t attention_layers,
                                                         std::size_t position_bytes,
                                                         std::size_t vmm_granule) noexcept {
    if (sequences <= 1) { return 0; }
    const std::size_t tile_slack =
        static_cast<std::size_t>(sequences - 1) * 256U * position_bytes;
    const std::size_t granule_slack =
        static_cast<std::size_t>(sequences) * attention_layers * vmm_granule;
    return tile_slack + granule_slack;
}

// Device bytes needed to guarantee any partition of `pool_tokens` across `sequences` slots fits
// without running out of physical VMM pages. Clamped to the total virtual reservation `unbacked`.
[[nodiscard]] inline std::size_t kv_pool_budget_bytes(std::uint32_t pool_tokens,
                                                      std::uint32_t sequences,
                                                      std::uint32_t attention_layers,
                                                      std::size_t position_bytes,
                                                      std::size_t vmm_granule,
                                                      std::size_t unbacked_bytes) noexcept {
    if (pool_tokens == 0) { return unbacked_bytes; }
    const std::size_t slack =
        kv_pool_vmm_slack_bytes(sequences, attention_layers, position_bytes, vmm_granule);
    const std::size_t need = static_cast<std::size_t>(pool_tokens) * position_bytes + slack;
    return std::min(unbacked_bytes, need);
}

// Resolves `--kv-capacity auto` for a growing-cache pool: the largest 256-token multiple in
// [max_context, sequences * max_context] that fits within `free_bytes` beside `keep_bytes` and
// `headroom_bytes`. Returns 0 if even `max_context` does not fit; returns `sequences * max_context`
// (meaning unpooled) when every sequence fits at full `max_context`.
[[nodiscard]] inline std::uint64_t resolve_auto_kv_pool_tokens(
    std::uint32_t max_context, std::uint32_t sequences, std::uint32_t attention_layers,
    std::size_t position_bytes, std::size_t vmm_granule, std::size_t free_bytes,
    std::size_t keep_bytes, std::size_t headroom_bytes) noexcept {
    if (max_context == 0 || sequences == 0 || position_bytes == 0) { return 0; }
    const std::uint64_t full = static_cast<std::uint64_t>(max_context) * sequences;
    const std::size_t slack =
        kv_pool_vmm_slack_bytes(sequences, attention_layers, position_bytes, vmm_granule);
    const std::size_t floor = keep_bytes + headroom_bytes + slack;
    if (free_bytes <= floor) { return 0; }
    const std::uint64_t raw = static_cast<std::uint64_t>((free_bytes - floor) / position_bytes);
    if (raw >= full) { return full; }
    if (raw < max_context) { return 0; }
    const std::uint64_t aligned = (raw / 256ULL) * 256ULL;
    return std::max<std::uint64_t>(max_context, aligned);
}

// Whether a queued request needing `request_need_tokens` (clamped to `max_context`) can be admitted
// into the shared KV pool right now. Guarantees deadlock freedom: when zero slots are active, any
// valid request up to `max_context` (<= `pool_tokens`) is always admitted.
[[nodiscard]] inline bool can_admit_into_kv_pool(std::uint32_t pool_tokens,
                                                 std::uint32_t max_context,
                                                 const std::vector<KvPoolSlotState>& slots,
                                                 std::uint64_t request_need_tokens) noexcept {
    if (pool_tokens == 0) { return true; }
    std::uint32_t active_count   = 0;
    std::uint64_t active_reserve = 0;
    for (const auto& s : slots) {
        if (!s.active) { continue; }
        ++active_count;
        active_reserve += s.reserved_tokens;
    }
    const std::uint64_t clamped_need = std::min<std::uint64_t>(request_need_tokens, max_context);
    if (active_count == 0) { return clamped_need <= pool_tokens; }
    return active_reserve + clamped_need <= pool_tokens;
}

// Idle slots to retire and reset (in LRU order by `last_used` ascending) so that remaining idle
// resident tokens plus `target_active_tokens` fit within `pool_tokens`. Never evicts `skip_slot`
// (for example, the idle slot being reused by an incoming admission).
[[nodiscard]] inline std::vector<std::uint32_t> idle_slots_to_evict_for_kv_pool(
    std::uint32_t pool_tokens, const std::vector<KvPoolSlotState>& slots,
    std::uint64_t target_active_tokens, std::optional<std::uint32_t> skip_slot = std::nullopt) {
    std::vector<std::uint32_t> evict;
    if (pool_tokens == 0) { return evict; }
    std::uint64_t idle_total = 0;
    std::vector<const KvPoolSlotState*> idle;
    for (const auto& s : slots) {
        if (s.active || s.resident_tokens == 0) { continue; }
        if (skip_slot && s.slot == *skip_slot) { continue; }
        idle_total += s.resident_tokens;
        idle.push_back(&s);
    }
    if (target_active_tokens + idle_total <= pool_tokens) { return evict; }
    std::sort(idle.begin(), idle.end(), [](const KvPoolSlotState* a, const KvPoolSlotState* b) {
        return a->last_used != b->last_used ? a->last_used < b->last_used : a->slot < b->slot;
    });
    for (const KvPoolSlotState* s : idle) {
        if (target_active_tokens + idle_total <= pool_tokens) { break; }
        evict.push_back(s->slot);
        idle_total -= s->resident_tokens;
    }
    return evict;
}

// Chooses one active slot to preempt when active slots' combined next-step token footprint exceeds
// `pool_tokens` (assuming idle slots have already been evicted). Uses LIFO victim selection
// (largest `request_id` first) so the oldest running request always makes progress and finishes
// without livelock. Never preempts the sole remaining active request.
[[nodiscard]] inline std::optional<std::uint32_t> select_kv_pool_preemption_victim(
    std::uint32_t pool_tokens, const std::vector<KvPoolSlotState>& slots) noexcept {
    if (pool_tokens == 0) { return std::nullopt; }
    std::uint32_t active_count   = 0;
    std::uint64_t active_needed  = 0;
    std::uint64_t oldest_id      = UINT64_MAX;
    std::uint32_t oldest_slot    = 0;
    for (const auto& s : slots) {
        if (!s.active) { continue; }
        ++active_count;
        active_needed += s.next_step_tokens;
        if (s.request_id < oldest_id || (s.request_id == oldest_id && s.slot < oldest_slot)) {
            oldest_id   = s.request_id;
            oldest_slot = s.slot;
        }
    }
    if (active_count <= 1 || active_needed <= pool_tokens) { return std::nullopt; }

    auto pick = [&](bool require_eligible) -> std::optional<std::uint32_t> {
        std::optional<std::uint32_t> victim;
        std::uint64_t newest_id = 0;
        for (const auto& s : slots) {
            if (!s.active) { continue; }
            if (s.slot == oldest_slot) { continue; } // protect the oldest active request
            if (require_eligible && !s.eligible_victim) { continue; }
            if (!victim || s.request_id > newest_id ||
                (s.request_id == newest_id && s.slot > *victim)) {
                victim    = s.slot;
                newest_id = s.request_id;
            }
        }
        return victim;
    };

    if (auto clean = pick(true)) { return clean; }
    return pick(false);
}

} // namespace ninfer::runtime
