#include "runtime/engine/kv_pool_policy.h"

#include <cstdint>
#include <iostream>
#include <vector>

namespace {

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << "FAIL: " << message << '\n';
    return 1;
}

} // namespace

int main() {
    using namespace ninfer::runtime;
    int failures = 0;

    // 1. VMM slack & budget math (4 slots, 9 layers, rk4v4+MTP = 4608 B/tok, 2 MiB VMM granule).
    {
        constexpr std::uint32_t kCtx    = 1048576;
        constexpr std::uint32_t kSlots  = 4;
        constexpr std::uint32_t kLayers = 9;
        constexpr std::size_t kPosBytes = 4608;
        constexpr std::size_t kGranule  = 2ULL << 20;
        constexpr std::size_t kUnbacked = std::size_t(kSlots) * kCtx * kPosBytes;

        failures += check(kv_pool_vmm_slack_bytes(1, kLayers, kPosBytes, kGranule) == 0,
                          "single slot should have zero VMM slack");
        const std::size_t slack = kv_pool_vmm_slack_bytes(kSlots, kLayers, kPosBytes, kGranule);
        failures += check(slack == 3ULL * 256 * kPosBytes + 4ULL * kLayers * kGranule,
                          "4-slot VMM slack must cover tile + per-layer granule rounding");
        const std::size_t budget =
            kv_pool_budget_bytes(kCtx, kSlots, kLayers, kPosBytes, kGranule, kUnbacked);
        failures += check(budget == std::size_t(kCtx) * kPosBytes + slack && budget < kUnbacked,
                          "1M pooled budget must be much smaller than 4x1M unpooled virtual bytes");
        failures += check(kv_pool_budget_bytes(0, kSlots, kLayers, kPosBytes, kGranule, kUnbacked) ==
                              kUnbacked,
                          "pool_tokens=0 must preserve unpooled virtual check");

        // Auto resolution on a 16 GiB card (~7032 MiB free beside workspace, 768 MiB keep).
        const std::uint64_t auto_tok = resolve_auto_kv_pool_tokens(
            kCtx, kSlots, kLayers, kPosBytes, kGranule, 7032ULL << 20, 768ULL << 20, 0);
        failures += check(auto_tok >= kCtx && auto_tok < std::uint64_t(kSlots) * kCtx &&
                              (auto_tok % 256 == 0),
                          "auto pool on 16 GiB should resolve >= 1M aligned to 256 tokens");
        // Insufficient free memory should return 0 (cannot fit even 1x max_context).
        failures += check(resolve_auto_kv_pool_tokens(kCtx, kSlots, kLayers, kPosBytes, kGranule,
                                                      2048ULL << 20, 768ULL << 20, 0) == 0,
                          "auto pool must return 0 when free VRAM cannot hold 1x max_context");
        // Ample free memory should return full slots * max_context (unpooled).
        failures += check(resolve_auto_kv_pool_tokens(kCtx, kSlots, kLayers, kPosBytes, kGranule,
                                                      32768ULL << 20, 768ULL << 20, 0) ==
                              std::uint64_t(kSlots) * kCtx,
                          "auto pool with ample VRAM should return full unpooled capacity");
    }

    // 2. Dynamic admission: 1x1M solo, 4x262K concurrent, 1x700K + 3x100K, queueing & non-deadlock.
    {
        constexpr std::uint32_t kPool = 1048576;
        constexpr std::uint32_t kCtx  = 1048576;
        std::vector<KvPoolSlotState> slots(4);
        for (std::uint32_t i = 0; i < 4; ++i) { slots[i].slot = i; }

        // Solo 1x1M request must always be admitted when 0 slots are active.
        failures += check(can_admit_into_kv_pool(kPool, kCtx, slots, kCtx),
                          "solo 1x1M request must be admitted on empty pool");

        // 1x700K active blocks a 500K request, allows 3x100K requests.
        slots[0].active          = true;
        slots[0].request_id      = 1;
        slots[0].reserved_tokens = 700000;
        failures += check(!can_admit_into_kv_pool(kPool, kCtx, slots, 500000),
                          "500K prompt must queue behind 700K active in 1M pool");
        failures += check(can_admit_into_kv_pool(kPool, kCtx, slots, 100000),
                          "100K prompt must admit beside 700K active in 1M pool");
        slots[1].active          = true;
        slots[1].request_id      = 2;
        slots[1].reserved_tokens = 100000;
        slots[2].active          = true;
        slots[2].request_id      = 3;
        slots[2].reserved_tokens = 100000;
        failures += check(can_admit_into_kv_pool(kPool, kCtx, slots, 100000),
                          "third 100K prompt (total 1.0M) must admit");
        failures += check(!can_admit_into_kv_pool(kPool, kCtx, slots, 200000),
                          "200K prompt (total 1.1M) must queue");

        // 4x262K concurrent fits exactly inside 1M pool.
        for (std::uint32_t i = 0; i < 4; ++i) { slots[i] = KvPoolSlotState{.slot = i}; }
        for (std::uint32_t i = 0; i < 4; ++i) {
            failures += check(can_admit_into_kv_pool(kPool, kCtx, slots, 262144),
                              "4x262K concurrent requests must all admit into 1M pool");
            slots[i].active          = true;
            slots[i].request_id      = i + 1;
            slots[i].reserved_tokens = 262144;
        }
    }

    // 3. Idle-slot LRU eviction frees VRAM before any active preemption.
    {
        constexpr std::uint32_t kPool = 16384;
        std::vector<KvPoolSlotState> slots = {
            {.slot = 0, .active = false, .last_used = 10, .resident_tokens = 6000},
            {.slot = 1, .active = false, .last_used = 5, .resident_tokens = 6000},
            {.slot = 2, .active = true, .request_id = 3, .reserved_tokens = 4000,
             .resident_tokens = 4000, .next_step_tokens = 4000},
            {.slot = 3, .active = false, .last_used = 20, .resident_tokens = 0},
        };
        // Incoming 8000-tok request targeting slot 3 -> target active = 12000; idle = 12000;
        // must evict slot 1 (oldest, 6000) and slot 0 (next, 6000) so 12000 + 0 <= 16384.
        const auto evict = idle_slots_to_evict_for_kv_pool(kPool, slots, 12000, 3U);
        failures += check(evict.size() == 2 && evict[0] == 1 && evict[1] == 0,
                          "idle eviction must follow LRU order (slot 1 then slot 0)");

        // If target active is 10000, evicting only the single LRU slot (slot 1, 6000) suffices
        // (10000 + 6000 = 16000 <= 16384), preserving warm slot 0!
        const auto evict_one = idle_slots_to_evict_for_kv_pool(kPool, slots, 10000, 3U);
        failures += check(evict_one.size() == 1 && evict_one[0] == 1,
                          "idle eviction must stop once pool budget is satisfied");
    }

    // 4. Active-generation LIFO preemption: newest victim first, oldest protected, never solo.
    {
        constexpr std::uint32_t kPool = 16384;
        // Solo request at full pool must never be preempted.
        std::vector<KvPoolSlotState> solo = {
            {.slot = 0, .active = true, .request_id = 1, .next_step_tokens = 16384},
        };
        failures += check(!select_kv_pool_preemption_victim(kPool, solo).has_value(),
                          "solo active request must never be preempted");

        // 4 active requests grow to 4200 each (16800 > 16384): newest (req 4 on slot 3) is victim.
        std::vector<KvPoolSlotState> quad = {
            {.slot = 0, .active = true, .eligible_victim = true, .request_id = 1, .next_step_tokens = 4200},
            {.slot = 1, .active = true, .eligible_victim = true, .request_id = 2, .next_step_tokens = 4200},
            {.slot = 2, .active = true, .eligible_victim = true, .request_id = 3, .next_step_tokens = 4200},
            {.slot = 3, .active = true, .eligible_victim = true, .request_id = 4, .next_step_tokens = 4200},
        };
        const auto v1 = select_kv_pool_preemption_victim(kPool, quad);
        failures += check(v1 && *v1 == 3, "LIFO preemption must select newest request (slot 3)");

        // If newest slot is ineligible (e.g., awaiting grammar mask), skip to next newest (slot 2).
        quad[3].eligible_victim = false;
        const auto v2           = select_kv_pool_preemption_victim(kPool, quad);
        failures += check(v2 && *v2 == 2,
                          "preemption must prefer clean eligible victim (slot 2) over masked slot 3");

        // Even if all non-oldest slots are ineligible, never preempt the oldest request (slot 0).
        quad[1].eligible_victim = false;
        quad[2].eligible_victim = false;
        const auto v3           = select_kv_pool_preemption_victim(kPool, quad);
        failures += check(v3 && *v3 == 3,
                          "fallback preemption must still protect oldest request (slot 0)");
    }

    // 5. Simulated full lifecycle: 4 concurrent 3,800-tok prompts each generating 1,200 tokens in a
    //    16,384-token pool -> must trigger preemption, never exceed pool, and complete all 4!
    {
        constexpr std::uint32_t kPool = 16384;
        constexpr std::uint32_t kCtx  = 16384;
        struct SimReq {
            std::uint64_t id;
            std::uint32_t tokens;
            std::uint32_t remaining_gen;
            bool done = false;
        };
        std::vector<SimReq> reqs = {
            {1, 3800, 1200}, {2, 3800, 1200}, {3, 3800, 1200}, {4, 3800, 1200},
        };
        std::vector<std::uint64_t> queue = {1, 2, 3, 4};
        std::vector<KvPoolSlotState> slots(4);
        for (std::uint32_t i = 0; i < 4; ++i) { slots[i].slot = i; }
        auto find_req = [&](std::uint64_t id) -> SimReq& { return reqs[id - 1]; };

        std::uint32_t preemptions = 0;
        std::uint32_t steps       = 0;
        while (steps < 20000) {
            ++steps;
            // Admit from queue head while room exists.
            while (!queue.empty()) {
                std::optional<std::uint32_t> free_slot;
                for (const auto& s : slots) {
                    if (!s.active) {
                        free_slot = s.slot;
                        break;
                    }
                }
                if (!free_slot) { break; }
                const SimReq& front = find_req(queue.front());
                if (!can_admit_into_kv_pool(kPool, kCtx, slots, front.tokens + 3)) { break; }
                queue.erase(queue.begin());
                slots[*free_slot].active           = true;
                slots[*free_slot].request_id       = front.id;
                slots[*free_slot].reserved_tokens  = front.tokens + 3;
                slots[*free_slot].resident_tokens  = front.tokens;
                slots[*free_slot].next_step_tokens = front.tokens + 3;
            }
            // Preempt if active next step exceeds pool.
            while (auto victim = select_kv_pool_preemption_victim(kPool, slots)) {
                ++preemptions;
                const std::uint64_t vid = slots[*victim].request_id;
                slots[*victim]          = KvPoolSlotState{.slot = *victim};
                queue.insert(queue.begin(), vid); // preempted request resumes first
            }
            // Verify hard pool invariant before executing step.
            std::uint64_t total_step = 0;
            bool any_active          = false;
            for (const auto& s : slots) {
                if (!s.active) { continue; }
                any_active = true;
                total_step += s.next_step_tokens;
            }
            failures += check(total_step <= kPool, "active step footprint exceeded KV pool!");
            if (!any_active) { break; }
            // Advance all active requests by 1 token.
            for (auto& s : slots) {
                if (!s.active) { continue; }
                SimReq& r = find_req(s.request_id);
                ++r.tokens;
                --r.remaining_gen;
                if (r.remaining_gen == 0) {
                    r.done = true;
                    s      = KvPoolSlotState{.slot = s.slot};
                } else {
                    s.reserved_tokens  = r.tokens + 3;
                    s.resident_tokens  = r.tokens;
                    s.next_step_tokens = r.tokens + 3;
                }
            }
        }
        failures += check(preemptions > 0, "4x3800+1200 in 16384 pool must exercise preemption");
        for (const auto& r : reqs) {
            failures += check(r.done, "all 4 simulated requests must complete without deadlock");
        }
    }

    if (failures == 0) { std::cout << "test_kv_pool_policy: all passed\n"; }
    return failures == 0 ? 0 : 1;
}
