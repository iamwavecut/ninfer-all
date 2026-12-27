#include "models/mistral5/cpu_expert_cache.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

int failures = 0;

void check(bool condition, const char* label) {
    if (condition) { return; }
    std::cerr << "expectation failed: " << label << '\n';
    ++failures;
}

template <class Fn>
void check_throws(Fn&& fn, const char* label) {
    try {
        fn();
    } catch (const std::exception&) {
        return;
    }
    std::cerr << "expectation failed: " << label << " (nothing was thrown)\n";
    ++failures;
}

} // namespace

int main() {
    using namespace ninfer;
    using namespace ninfer::models::mistral5;

    std::array<std::byte, 64> bytes{};
    std::vector<std::vector<const std::byte*>> blobs{
        {bytes.data(), bytes.data() + 2},
        {bytes.data() + 4, bytes.data() + 6},
        {bytes.data() + 8, bytes.data() + 10},
    };
    const std::vector<std::int32_t> experts{0, 1, 2};
    const std::vector<std::int32_t> ids{0, 1, 0, 2, 1, 0, 0, 0};
    CpuExpertHelperCache cache;

    const auto& first = cache.plan(ids, experts, blobs);
    check(cache.plan_builds() == 1, "the first route plan is built once");
    check(first.columns == 8 && first.groups.size() == 4,
          "five pairs of one expert split into four-column groups");
    check(first.groups[0].size == 4 && first.groups[0].at == 0 &&
              first.groups[0].pairs[0] == 0 && first.groups[0].pairs[3] == 6,
          "the first group retains its pair order");
    check(first.groups[1].size == 1 && first.groups[1].at == 4 &&
              first.groups[1].pairs[0] == 7,
          "the overflow group starts at the next column");
    check(first.groups[2].size == 2 && first.groups[2].at == 5 &&
              first.groups[3].size == 1 && first.groups[3].at == 7,
          "later experts retain their own blob and column ranges");
    (void)cache.plan(ids, experts, blobs);
    check(cache.plan_builds() == 1, "an identical route plan is a cache hit");

    const auto& up = cache.tasks(true, first.groups, 128, 4, 16);
    check(!up.empty() && cache.task_builds() == 1, "the first up schedule is built");
    const auto& up_again = cache.tasks(true, first.groups, 128, 4, 16);
    check(cache.task_builds() == 1 && up_again.size() == up.size(),
          "an identical up schedule is a cache hit");
    const auto& down = cache.tasks(false, first.groups, 64, 4, 16);
    check(!down.empty() && cache.task_builds() == 2,
          "the down projection has an independent schedule");
    (void)cache.tasks(true, first.groups, 128, 8, 16);
    check(cache.task_builds() == 3, "a thread-count change rebuilds the schedule");
    (void)cache.tasks(true, first.groups, 128, 8, 32);
    check(cache.task_builds() == 4, "a quantum change rebuilds the schedule");

    auto other_ids = ids;
    other_ids[0]   = -1; // another rank's pair
    other_ids[1]   = 99; // an ID outside this delivery
    const auto& other = cache.plan(other_ids, experts, blobs);
    check(other.columns == 6 && other.groups.size() == 3,
          "nonlocal and unknown route IDs stay out of the CPU plan");
    check(cache.plan_builds() == 2, "a route change invalidates the plan");

    auto changed_blobs = blobs;
    changed_blobs[1][0] = bytes.data() + 20;
    const auto& changed = cache.plan(ids, experts, changed_blobs);
    check(changed.groups[2].up == reinterpret_cast<const std::uint8_t*>(bytes.data() + 20) &&
              cache.plan_builds() == 3,
          "a new blob address cannot reuse the old plan");

    const std::vector<std::int32_t> no_experts;
    const std::vector<std::vector<const std::byte*>> no_blobs;
    const auto& empty = cache.plan(ids, no_experts, no_blobs);
    check(empty.columns == 0 && empty.groups.empty(), "an empty expert set has an empty plan");
    check(cache.tasks(true, empty.groups, 128, 4, 16).empty(),
          "an empty plan has no row tasks");

    auto short_blobs = blobs;
    short_blobs[0].pop_back();
    check_throws([&] { (void)cache.plan(ids, experts, short_blobs); },
                 "an expert without two blobs is rejected");
    auto null_blobs = blobs;
    null_blobs[0][0] = nullptr;
    check_throws([&] { (void)cache.plan(ids, experts, null_blobs); },
                 "a null blob is rejected");
    check_throws([&] { (void)cache.plan(ids, no_experts, blobs); },
                 "an expert/blob count mismatch is rejected");

    const auto& recovered = cache.plan(ids, experts, blobs);
    check(recovered.columns == 8 && cache.plan_builds() == 5,
          "a valid call recovers after rejected inputs");

    if (failures) { return 1; }
    std::cout << "Mistral 5 CPU expert helper-cache checks passed\n";
    return 0;
}
