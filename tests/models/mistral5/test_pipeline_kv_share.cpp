#include "models/mistral5/pipeline_kv_share.h"

#include <array>
#include <cstdint>
#include <iostream>
#include <limits>
#include <optional>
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

ninfer::models::mistral5::PipelineKvPageRef
ref(std::uint32_t rank, std::uint32_t owner, std::uint32_t page, std::uint64_t generation,
    bool shared = false, bool immutable = false) {
    using namespace ninfer::models::mistral5;
    return {.rank = rank, .owner_rank = owner, .page = page, .generation = generation,
            .shared = shared, .immutable = immutable, .valid = true};
}

} // namespace

int main() {
    using namespace ninfer;
    using namespace ninfer::models::mistral5;

    // Combined and sealed planes have different layouts; the indexer is never hidden in K/V.
    const std::array<PipelineKvPlaneSpec, 2> combined{{
        {.rank = 0, .global_layer = 2, .local_layer = 0, .positions = 64,
         .row_bytes = static_cast<std::uint32_t>(row_layout(KvForm::Exact).bytes)},
        {.rank = 0, .global_layer = 5, .local_layer = 1, .positions = 32,
         .row_bytes = static_cast<std::uint32_t>(row_layout(KvForm::K8v4).bytes)},
    }};
    const auto combined_layout = pipeline_kv_rank_layout(combined);
    check(combined_layout.planes.size() == 2, "combined layout keeps both layers");
    check(combined_layout.planes[0].offset == 0 &&
              combined_layout.planes[0].bytes == std::uint64_t(64) * 656,
          "the first combined plane starts at zero");
    check(combined_layout.planes[1].offset == combined_layout.planes[0].bytes &&
              combined_layout.planes[1].bytes == std::uint64_t(32) * 544,
          "the second combined plane follows without overlap");
    check(combined_layout.bytes == combined_layout.planes[1].offset +
                                      combined_layout.planes[1].bytes,
          "combined layout includes the complete cache");

    const std::array<PipelineKvPlaneSpec, 3> sealed{{
        {.rank = 1, .global_layer = 7, .local_layer = 2, .positions = 64,
         .row_bytes = static_cast<std::uint32_t>(row_layout(KvForm::Index).bytes),
         .plane = PipelineKvPlane::Index},
        {.rank = 1, .global_layer = 7, .local_layer = 2, .positions = 64, .row_bytes = 2048,
         .plane = PipelineKvPlane::Key},
        {.rank = 1, .global_layer = 7, .local_layer = 2, .positions = 64, .row_bytes = 1024,
         .plane = PipelineKvPlane::Value},
    }};
    const auto sealed_layout = pipeline_kv_rank_layout(sealed);
    check(sealed_layout.planes[0].plane == PipelineKvPlane::Index &&
              sealed_layout.planes[0].bytes == std::uint64_t(64) * 144,
          "sealed layout keeps the indexer plane");
    check(sealed_layout.planes[1].offset == sealed_layout.planes[0].bytes &&
              sealed_layout.planes[2].offset ==
                  sealed_layout.planes[1].offset + sealed_layout.planes[1].bytes,
          "sealed key and value planes are disjoint");
    check(sealed_layout.bytes == sealed_layout.planes[2].offset +
                                      sealed_layout.planes[2].bytes,
          "sealed layout includes every plane");

    const std::array<PipelineKvPlaneSpec, 2> padded{{
        {.rank = 0, .global_layer = 0, .positions = 1, .row_bytes = 1},
        {.rank = 0, .global_layer = 1, .positions = 1, .row_bytes = 1},
    }};
    const auto padded_layout = pipeline_kv_rank_layout(padded);
    check(padded_layout.planes[1].offset == 16 && padded_layout.bytes == 32,
          "plane offsets and final size are 16-byte aligned");
    check(pipeline_kv_rank_layout({}).bytes == 0, "an empty rank has an empty layout");

    auto invalid = combined;
    invalid[1].rank = 1;
    check_throws([&] { (void)pipeline_kv_rank_layout(invalid); },
                 "a rank layout refuses mixed ranks");
    invalid = combined;
    invalid[1].global_layer = invalid[0].global_layer;
    check_throws([&] { (void)pipeline_kv_rank_layout(invalid); },
                 "a rank layout refuses overlapping combined layers");
    std::array<PipelineKvPlaneSpec, 3> invalid_sealed = sealed;
    invalid_sealed[2].plane = PipelineKvPlane::Key;
    check_throws([&] { (void)pipeline_kv_rank_layout(invalid_sealed); },
                 "a rank layout refuses duplicate split planes");
    invalid_sealed = sealed;
    invalid_sealed[1].plane = PipelineKvPlane::Rows;
    check_throws([&] { (void)pipeline_kv_rank_layout(invalid_sealed); },
                 "a rank layout refuses combined and split plane mixing");
    invalid = combined;
    invalid[0].positions = 0;
    check_throws([&] { (void)pipeline_kv_rank_layout(invalid); },
                 "a rank layout refuses zero positions");
    invalid = combined;
    invalid[0].row_bytes = 0;
    check_throws([&] { (void)pipeline_kv_rank_layout(invalid); },
                 "a rank layout refuses zero row bytes");
    const std::array<PipelineKvPlaneSpec, 2> huge{{
        {.rank = 0, .global_layer = 0, .positions = std::numeric_limits<std::uint32_t>::max(),
         .row_bytes = std::numeric_limits<std::uint32_t>::max()},
        {.rank = 0, .global_layer = 1, .positions = std::numeric_limits<std::uint32_t>::max(),
         .row_bytes = std::numeric_limits<std::uint32_t>::max()},
    }};
    check_throws([&] { (void)pipeline_kv_rank_layout(huge); },
                 "rank layout overflow is rejected");

    PipelineKvRowSpec row{.content_id = 42, .rank = 0, .global_layer = 7, .local_layer = 2,
                          .sequence = 11, .block = 3, .context_rows = 64, .row_bytes = 656,
                          .form = KvForm::Exact, .plane = PipelineKvPlane::Rows};
    const auto key = pipeline_kv_dedup_key(row, true);
    check(key.has_value(), "an immutable row has a dedup key");
    check(!pipeline_kv_dedup_key(row, false).has_value(),
          "a mutable row is never content-deduplicated");
    auto replicated = row;
    replicated.rank        = 1;
    replicated.local_layer = 9;
    check(pipeline_kv_dedup_key(replicated, true) == key,
          "rank and local layer do not change a replicated logical row key");
    auto different = row;
    different.content_id = 43;
    check(pipeline_kv_dedup_key(different, true) != key,
          "different content identities cannot dedup");
    different = row;
    different.content_id = 0;
    check(!pipeline_kv_dedup_key(different, true).has_value(),
          "an immutable row without a content identity is not deduplicated");
    different = row;
    different.global_layer = 8;
    check(pipeline_kv_dedup_key(different, true) != key,
          "different global layers cannot dedup");
    different = row;
    different.form = KvForm::K8v4;
    check(pipeline_kv_dedup_key(different, true) != key,
          "different row formats cannot dedup");
    different = row;
    different.context_rows = 128;
    check(pipeline_kv_dedup_key(different, true) != key,
          "different context layouts cannot dedup");
    different = row;
    different.row_bytes = 544;
    check(pipeline_kv_dedup_key(different, true) != key,
          "different row strides cannot dedup");
    different = row;
    different.plane = PipelineKvPlane::Index;
    check(pipeline_kv_dedup_key(different, true) != key,
          "indexer and combined rows cannot dedup");
    different = row;
    different.row_bytes = 0;
    check_throws([&] { (void)pipeline_kv_dedup_key(different, true); },
                 "dedup rejects empty row geometry");

    // Admission is all-rank and charges shared pages to their physical owner only.
    const std::array<PipelineKvRankGrant, 2> grants{{
        {.rank = 0, .capacity = 5, .held = 1, .required = 4},
        {.rank = 1, .capacity = 0, .held = 0, .required = 0},
    }};
    const auto admitted = pipeline_kv_admission(grants);
    check(admitted.has_value() && admitted->required == std::vector<std::uint64_t>({4, 0}),
          "all ranks fit and a peer-only shared page is not double-charged");
    auto denied = grants;
    denied[1].capacity = 0;
    denied[1].required = 1;
    check(!pipeline_kv_admission(denied).has_value(),
          "one rank refusing admission rejects the whole plan");
    const std::array<PipelineKvRankGrant, 1> overflow{{
        {.rank = 0, .capacity = std::numeric_limits<std::uint64_t>::max(),
         .held = std::numeric_limits<std::uint64_t>::max() - 1, .required = 2},
    }};
    check_throws([&] { (void)pipeline_kv_admission(overflow); },
                 "admission accounting overflow is rejected");
    const std::array<PipelineKvRankGrant, 2> duplicate{{
        {.rank = 0, .capacity = 0, .required = 1}, {.rank = 0},
    }};
    check_throws([&] { (void)pipeline_kv_admission(duplicate); },
                 "admission rejects a repeated rank");
    check_throws([] { (void)pipeline_kv_admission({}); },
                 "admission rejects an empty rank set");

    // Restore planning is conservative about sharing, generation, and rank ownership.
    const auto own = ref(0, 0, 4, 9, false, true);
    const std::array<PipelineKvPageRef, 1> current_own{own};
    const std::array<PipelineKvPageRef, 1> saved_own{own};
    const std::array<bool, 1> write{{true}};
    auto plan = pipeline_kv_restore_plan(current_own, saved_own, write);
    check(plan.has_value() && plan->size() == 1 &&
              (*plan)[0].action == PipelineKvRestoreAction::Keep,
          "an exclusive rank-owned page can be kept on restore");

    const auto shared_own = ref(0, 0, 4, 9, true, true);
    const std::array<PipelineKvPageRef, 1> current_shared{shared_own};
    const std::array<PipelineKvPageRef, 1> saved_shared{shared_own};
    plan = pipeline_kv_restore_plan(current_shared, saved_shared, write);
    check(plan.has_value() && (*plan)[0].action == PipelineKvRestoreAction::Copy,
          "a shared rank-owned page is copied before a write");
    const std::array<bool, 1> read{{false}};
    plan = pipeline_kv_restore_plan(current_shared, saved_shared, read);
    check(plan.has_value() && (*plan)[0].action == PipelineKvRestoreAction::Keep,
          "an exact immutable shared page can be kept for a read-only restore");
    const auto mutable_shared = ref(0, 0, 4, 9, true, false);
    const std::array<PipelineKvPageRef, 1> current_mutable_shared{mutable_shared};
    const std::array<PipelineKvPageRef, 1> saved_mutable_shared{mutable_shared};
    check(!pipeline_kv_restore_plan(current_mutable_shared, saved_mutable_shared, read)
               .has_value(),
          "a mutable shared page is not a stable read-only restore source");

    const auto peer = ref(1, 0, 4, 9, true, true);
    const std::array<PipelineKvPageRef, 1> current_peer{peer};
    const std::array<PipelineKvPageRef, 1> saved_peer{peer};
    plan = pipeline_kv_restore_plan(current_peer, saved_peer, write);
    check(plan.has_value() && (*plan)[0].action == PipelineKvRestoreAction::Copy,
          "a writable peer-owned page is detached");
    plan = pipeline_kv_restore_plan(current_peer, saved_peer, read);
    check(plan.has_value() && (*plan)[0].action == PipelineKvRestoreAction::Keep,
          "a read-only peer page can be shared");

    auto stale = own;
    stale.generation = 10;
    const std::array<PipelineKvPageRef, 1> current_stale{own};
    const std::array<PipelineKvPageRef, 1> saved_stale{stale};
    plan = pipeline_kv_restore_plan(current_stale, saved_stale, write);
    check(plan.has_value() && (*plan)[0].action == PipelineKvRestoreAction::Copy,
          "a reused physical page number cannot revive an old snapshot");
    const std::array<PipelineKvPageRef, 1> missing_current{};
    plan = pipeline_kv_restore_plan(missing_current, saved_own, write);
    check(plan.has_value() && (*plan)[0].action == PipelineKvRestoreAction::Copy,
          "a missing current page is restored by copy");
    const std::array<PipelineKvPageRef, 1> missing_saved{};
    check(!pipeline_kv_restore_plan(current_own, missing_saved, write).has_value(),
          "a missing saved page invalidates the whole restore");
    const std::array<PipelineKvPageRef, 1> wrong_rank{ref(1, 1, 4, 9)};
    check_throws([&] { (void)pipeline_kv_restore_plan(current_own, wrong_rank, write); },
                 "restore rejects a rank-table mismatch");
    check_throws([&] {
        (void)pipeline_kv_restore_plan(current_own, saved_own, std::span<const bool>{});
    }, "restore rejects mismatched rank lists");
    check(pipeline_kv_restore_plan(std::span<const PipelineKvPageRef>{},
                                   std::span<const PipelineKvPageRef>{},
                                   std::span<const bool>{})
              .has_value(),
          "an empty restore plan is valid");

    if (failures) { return 1; }
    std::cout << "Mistral 5 PP2 KV sharing safety contracts passed\n";
    return 0;
}
