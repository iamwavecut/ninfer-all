#include "models/load_options.h"
#include "models/qwen3_5/program/planning/startup.h"
#include "models/qwen3_5/program/prefix/hybrid_host_layout.h"
#include "runtime/engine/context_cache/hybrid_resource_manager.h"
#include "runtime/engine/model_instance.h"

#include <iostream>
#include <optional>
#include <stdexcept>

namespace {

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

// Oracle for the Host RAM budget split. Every expectation below is computed by hand from the
// resolver's contract: one StateImage per retained position (2 + A per private owner plus one per
// shared entry), a state footprint capped at half the budget, extra anchors bought with the
// headroom under that cap at one image per private owner each, and a usefulness ceiling of
// pages(capacity) / pages(buyback tokens) - 2 where one image buys back
// state_image_bytes / host_kv_group_bytes page groups of re-prefill.
//
// The unit costs are round numbers on purpose: one image is 1 MiB and one Main page group is
// 256 KiB, so the image is exactly four page groups, buyback tokens are 4 * 64 = 256, and one page
// group is 4 logical pages. Nothing here mirrors the implementation's expression; the values are
// the arithmetic a reader can repeat.
constexpr std::uint64_t kImageBytes = 1ULL << 20; // 1 MiB per Host StateImage.
constexpr std::uint64_t kGroupBytes = 1ULL << 18; // 256 KiB per Main Host KV page group.
constexpr std::uint64_t kMiB        = 1ULL << 20;

ninfer::ContextCacheOptions budgeted(std::size_t budget_mib, std::uint32_t private_capacity,
                                     std::uint32_t shared_capacity, std::uint32_t configured) {
    ninfer::ContextCacheOptions cache;
    cache.mode = ninfer::ContextCacheMode::Legacy;
    cache.host_cache_budget_bytes           = static_cast<std::size_t>(budget_mib * kMiB);
    cache.max_private_continuations         = private_capacity;
    cache.max_shared_prefixes               = shared_capacity;
    cache.max_long_anchors_per_continuation = configured;
    return cache;
}

void resolve(ninfer::ContextCacheOptions& cache, std::uint32_t capacity) {
    ninfer::models::qwen3_5::detail::resolve_host_cache_budget(
        cache, *cache.max_private_continuations, *cache.max_shared_prefixes, capacity, kImageBytes,
        kGroupBytes);
}

int check_split(const ninfer::ContextCacheOptions& cache, std::uint32_t anchors,
                std::uint32_t state_slots, std::uint64_t host_kv_mib, const char* message) {
    const std::uint64_t host_kv = cache.host_kv_capacity_bytes;
    if (*cache.max_long_anchors_per_continuation == anchors &&
        cache.host_state_slots == state_slots && host_kv == host_kv_mib * kMiB) {
        return 0;
    }
    std::cerr << message << ": anchors " << *cache.max_long_anchors_per_continuation << " (want "
              << anchors << "), state slots " << cache.host_state_slots << " (want " << state_slots
              << "), host KV " << host_kv << " B (want " << host_kv_mib << " MiB)\n";
    return 1;
}

} // namespace

int main() {
    using ninfer::EngineOptions;
    using ninfer::kMaximumPreparedPromptCacheCandidatesPerRequest;
    using ninfer::runtime::normalize_engine_options;

    int failures = 0;
    {
        // A page moves only one residue sibling. The two main planes move
        // 192 + 96 bytes, the backend moves 72. All three have aligned records.
        namespace q35 = ninfer::models::qwen3_5;
        const ninfer::KVPageGeometry main{
            .page_tokens = 3,
            .planes = {{ninfer::DType::BF16, 8, 4, 256, 2, 0},
                       {ninfer::DType::BF16, 8, 4, 256, 2, 1},
                       {ninfer::DType::I8, 16, 2}}};
        const ninfer::KVPageGeometry backend{
            .page_tokens = 3,
            .device_plane_order = ninfer::PagedKVPlaneOrder::HeadMajor,
            .planes = {{ninfer::DType::I8, 8, 3}}};
        q35::StateImageHostLayout image{};
        image.linear_conv.bytes         = 1920;
        image.linear_recurrent.bytes    = 3072;
        image.continuation_hidden.bytes = 8;
        image.image_bytes               = 5376;
        const auto layout = q35::detail::plan_hybrid_host_layout(main, &backend, image);
        failures += check(layout.block_record_bytes > 360 && layout.block_payload() == 360 &&
                              layout.image_bytes > 5000 && layout.image_payload == 5000,
                          "host storage padding entered the transfer size");
        // Three full pages and a tail went to the host. One page and a tail came back.
        q35::HybridPrefixCacheStats cache;
        cache.host_slab_bytes         = layout.slab_bytes;
        cache.host_main_page_bytes    = layout.text_payload;
        cache.host_backend_page_bytes = layout.backend_payload;
        cache.host_image_bytes        = layout.image_payload;
        cache.host_image_writes       = 2;
        cache.host_block_writes       = 3;
        cache.host_tail_writes        = 1;
        cache.host_image_restores     = 1;
        cache.host_block_restores     = 1;
        cache.host_tail_restores      = 1;
        ninfer::RuntimeStats stats;
        ninfer::runtime::publish_hybrid_transfers(cache, stats);
        failures += check(stats.state_d2h_bytes == 10000 && stats.state_h2d_bytes == 5000 &&
                              stats.main_kv_d2h_bytes == 1152 && stats.main_kv_h2d_bytes == 576 &&
                              stats.backend_kv_d2h_bytes == 288 && stats.backend_kv_h2d_bytes == 144 &&
                              stats.hybrid_host_write_bytes == 11440 &&
                              stats.hybrid_host_restore_bytes == 5720,
                          "host transfers lost a tail, included slab padding or counted a page twice");
        cache.host_backend_page_bytes =
            q35::detail::plan_hybrid_host_layout(main, nullptr, image).backend_payload;
        cache.host_tail_writes = cache.host_tail_restores = 0;
        ninfer::runtime::publish_hybrid_transfers(cache, stats);
        failures += check(!stats.backend_kv_d2h_pages && !stats.backend_kv_h2d_pages &&
                              !stats.backend_kv_d2h_bytes && !stats.backend_kv_h2d_bytes &&
                              stats.hybrid_host_write_bytes == 10864 &&
                              stats.hybrid_host_restore_bytes == 5288,
                          "a device-only tail or absent backend contributed host bytes");
    }


    // A single request can materialize up to kMaximumPreparedPromptCacheCandidatesPerRequest
    // distinct shared-prefix candidates on its own: four explicit markers plus the engine's
    // tool/leading-instruction/full-prompt automatic candidates. The default
    // Engine-wide shared catalog must be able to hold at least one request's own candidates even
    // at the smallest concurrency, or ordinary DefaultAutomatic-evidence traffic starts losing
    // cache hits to its own prior turns as soon as the catalog fills.
    for (const std::uint32_t concurrency : {1U, 2U, 8U}) {
        EngineOptions options;
        options.context_cache.mode = ninfer::ContextCacheMode::Legacy;
        options.max_concurrency = concurrency;
        const EngineOptions normalized = normalize_engine_options(options);
        const std::uint32_t default_shared_prefixes = *normalized.context_cache.max_shared_prefixes;
        failures += check(
            default_shared_prefixes >=
                static_cast<std::uint32_t>(kMaximumPreparedPromptCacheCandidatesPerRequest),
            "default shared-prefix catalog capacity is smaller than one request's own candidate ceiling");
        failures += check(default_shared_prefixes >= concurrency,
                          "default shared-prefix catalog capacity did not cover active concurrency");
    }

    // An explicit override is still respected verbatim, including a deliberately small value.
    {
        EngineOptions options;
        options.context_cache.mode = ninfer::ContextCacheMode::Legacy;
        options.max_concurrency               = 1;
        options.context_cache.max_shared_prefixes = 1;
        const EngineOptions normalized = normalize_engine_options(options);
        failures += check(*normalized.context_cache.max_shared_prefixes == 1,
                          "explicit max_shared_prefixes override was not preserved");
    }

    // A scoring Engine keeps no context cache, and its sharing choice stays resolved: the
    // families that keep whole state images read it when they start.
    {
        EngineOptions options;
        options.purpose                          = ninfer::EnginePurpose::CausalScoring;
        options.context_cache.host_cache_sharing = true;
        const EngineOptions normalized           = normalize_engine_options(options);
        failures += check(!normalized.context_cache.enabled,
                          "a scoring Engine kept its context cache");
        failures += check(normalized.context_cache.host_cache_sharing.has_value() &&
                              !*normalized.context_cache.host_cache_sharing,
                          "a scoring Engine left host cache sharing unresolved");
    }

    // A disabled context cache still normalizes to a root-only zero capacity.
    {
        EngineOptions options;
        options.max_concurrency        = 1;
        options.context_cache.enabled  = false;
        const EngineOptions normalized = normalize_engine_options(options);
        failures += check(normalized.context_cache.mode == ninfer::ContextCacheMode::Hybrid &&
                              !normalized.context_cache.enabled &&
                              normalized.context_cache.hybrid.device_snapshot_slots == 0 &&
                              normalized.context_cache.hybrid.max_new_taps == 0,
                          "disabled generation must admit from the root without snapshot storage");
        failures += check(*normalized.context_cache.max_shared_prefixes == 0,
                          "disabled context cache did not normalize shared-prefix capacity to zero");
        failures += check(!normalized.context_cache.endpoint_anchors,
                          "disabled context cache kept endpoint anchors");
    }

    // The catalog uses long-anchor capacity. The tree keeps an existing endpoint in place.
    {
        EngineOptions options;
        options.context_cache.mode = ninfer::ContextCacheMode::Legacy;
        options.max_concurrency = 1;
        failures += check(normalize_engine_options(options).context_cache.endpoint_anchors,
                          "the default catalog did not keep endpoint anchors");
        options.context_cache.max_long_anchors_per_continuation = 0;
        failures += check(!normalize_engine_options(options).context_cache.endpoint_anchors,
                          "endpoint anchors stayed on without long-anchor capacity");
        EngineOptions hybrid;
        hybrid.max_concurrency    = 1;
        hybrid.context_cache.mode = ninfer::ContextCacheMode::Hybrid;
        failures += check(normalize_engine_options(hybrid).context_cache.endpoint_anchors,
                          "the tree lost endpoint anchors by default");
        hybrid.context_cache.endpoint_anchors = false;
        failures += check(!normalize_engine_options(hybrid).context_cache.endpoint_anchors,
                          "the tree ignored an explicit endpoint opt-out");
    }

    // A zero budget turns off both Host pools without taking Device anchors away.
    for (const auto count : {0U, 2U, ninfer::ContextCacheOptions::kDefaultLongAnchors}) {
        EngineOptions options;
        options.context_cache.mode = ninfer::ContextCacheMode::Legacy;
        options.context_cache.host_cache_budget_bytes = 0;
        if (count != ninfer::ContextCacheOptions::kDefaultLongAnchors) {
            options.context_cache.max_long_anchors_per_continuation = count;
        }
        auto cache = normalize_engine_options(options).context_cache;
        resolve(cache, 4096);
        failures += check_split(cache, count, 0, 0, "zero budget kept a host pool");
        failures += check(cache.endpoint_anchors == (count > 0),
                          "host budget changed the device anchor policy");
    }

    // With no explicit inventory, adding automatic checkpoints must not
    // prevent the same budget from serving a request. Count complete
    // state images per owner and leave at least half the budget for KV.
    for (std::uint32_t n = 0; n <= 4; ++n) {
        EngineOptions options;
        options.context_cache.mode = ninfer::ContextCacheMode::Legacy;
        options.max_concurrency = 1;
        const auto mib = 2 * (11 + n * 2) + 1;
        options.context_cache.host_cache_budget_bytes = mib * kMiB;
        auto cache = normalize_engine_options(options).context_cache;
        resolve(cache, 32768);
        failures += check_split(cache, n, 11 + 2 * n, mib - (11 + 2 * n),
                                "optional checkpoints exceeded the funded inventory");
        failures += check(cache.endpoint_anchors == (n > 0),
                          "endpoint must have a funded anchor");
    }

    // A comfortable budget buys anchors. 64 MiB halves to a 32 MiB state cap; the mandatory
    // 2 + 4 per owner plus 7 shared is 19 images = 19 MiB, leaving 13 images of headroom = 6 extra
    // anchors per owner, so A = 4 + 6 = 10 and the pool holds (2 + 10) * 2 + 7 = 31 images. The
    // usefulness ceiling at 32768 tokens is 512 pages / 4 pages per 256 tokens - 2 = 126, far
    // above the budget's 10, so the budget binds.
    {
        ninfer::ContextCacheOptions cache = budgeted(64, 2, 7, 4);
        resolve(cache, 32768);
        failures += check_split(cache, 10, 31, 33, "comfortable budget did not buy anchors");
    }

    // The half-budget cap is respected exactly when no shared entry competes with the per-owner
    // images: 64 MiB / 2 is exactly (2 + 14) * 2 images of 1 MiB.
    {
        ninfer::ContextCacheOptions cache = budgeted(64, 2, 0, 4);
        resolve(cache, 32768);
        failures += check_split(cache, 14, 32, 32,
                                "budget-funded anchors did not fill the state cap exactly");
    }

    // A budget that exactly covers the mandatory inventory buys nothing extra and still starts.
    {
        ninfer::ContextCacheOptions cache = budgeted(38, 2, 7, 4);
        resolve(cache, 32768);
        failures += check_split(cache, 4, 19, 19,
                                "boundary budget did not keep the configured anchor count");
    }

    // A budget below the mandatory inventory falls back to the configured count and rejects, so
    // the caller reports the real shortfall instead of an inventory the budget never funded.
    {
        bool rejected                     = false;
        ninfer::ContextCacheOptions cache = budgeted(37, 2, 7, 4);
        try {
            resolve(cache, 32768);
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "an undersized budget did not reject the checkpoint inventory");
    }

    // An explicitly disabled anchor count stays disabled: the frontend anchors nothing, so extra
    // anchors would only pin images nothing creates. The 11 images of endpoint, rewrite and shared
    // inventory fit the 12 MiB half-budget and Host KV takes the rest.
    {
        ninfer::ContextCacheOptions cache = budgeted(64, 2, 7, 0);
        resolve(cache, 32768);
        failures += check_split(cache, 0, 11, 53, "an explicitly disabled anchor count was grown");
    }

    // The payoff ceiling binds before the budget: at 4096 tokens the logical space holds
    // 64 / 4 - 2 = 14 useful anchors, so a 256 MiB budget stops there and the rest stays Host KV.
    {
        ninfer::ContextCacheOptions cache = budgeted(256, 2, 7, 4);
        resolve(cache, 4096);
        failures +=
            check_split(cache, 14, 39, 217, "the anchor payoff ceiling did not bound the budget");
    }

    // The ceiling never lowers a count the caller configured, even one above it.
    {
        ninfer::ContextCacheOptions cache = budgeted(256, 2, 7, 20);
        resolve(cache, 4096);
        failures +=
            check_split(cache, 20, 51, 205, "the anchor payoff ceiling lowered a configured count");
    }

    // The production nvidia deployment shape: 52,000 MiB budget with the real int8 page-group
    // (2,162,688 B) and DFlash2 StateImage (195,897,344 B) unit costs, at --max-concurrency 2
    // (4 private continuations, 7 shared prefixes) and 240,000-token capacity. Hand oracle: the
    // half budget is 27,262,976,000 B; the mandatory inventory at 4 anchors is 31 images =
    // 6,072,817,664 B, leaving 108 images of headroom = 27 extra anchors, so A = 31. The payoff
    // ceiling is pages(240000) / pages(5760 buyback tokens) - 2 = 3750 / 90 - 2 = 39, so the
    // budget binds. The pool holds (2 + 31) * 4 + 7 = 139 images = 27,229,730,816 B of state,
    // and Host KV gets 52000 * 2^20 - that = 27,296,221,184 B.
    {
        ninfer::ContextCacheOptions cache;
        cache.mode = ninfer::ContextCacheMode::Legacy;
        cache.host_cache_budget_bytes           = static_cast<std::size_t>(52000ULL * kMiB);
        cache.max_private_continuations         = 4;
        cache.max_shared_prefixes               = 7;
        cache.max_long_anchors_per_continuation = 4;
        ninfer::models::qwen3_5::detail::resolve_host_cache_budget(
            cache, *cache.max_private_continuations, *cache.max_shared_prefixes, 240000,
            195897344ULL, 2162688ULL);
        failures += check(
            *cache.max_long_anchors_per_continuation == 31 && cache.host_state_slots == 139 &&
                cache.host_kv_capacity_bytes == 27296221184ULL,
            "production budget did not resolve to the hand-computed 31 anchors / 139 images / "
            "27,296,221,184 B Host KV split");
    }

    // Hybrid mode derives every tuning value from the rest of the configuration. With the default
    // Host tier (8 GiB) at concurrency 2 and a 2048-token chunk: one resident snapshot per lane
    // plus a staging slot and a spare one = 4, which may yield to the KV capacity, 8 taps, ladder max(4096, 2 * 2048) = 4096 and
    // minimum gap max(1024, 2048) = 2048. The Legacy catalogs and Host pools are empty.
    {
        EngineOptions options;
        options.max_concurrency                = 2;
        options.prefill_chunk                  = 2048;
        const EngineOptions normalized         = normalize_engine_options(options);
        const ninfer::ContextCacheOptions& out = normalized.context_cache;
        failures +=
            check(out.mode == ninfer::ContextCacheMode::Hybrid &&
                      out.host_cache_budget_bytes == ninfer::kDefaultHybridHostCacheBytes &&
                      out.hybrid.device_snapshot_slots == 4U && out.device_state_slots == 4U &&
                      out.hybrid.fit_device_snapshot_slots && out.progress_anchor_tokens == 0U &&
                      out.hybrid.max_new_taps == 8U && out.hybrid.tap_ladder_tokens == 4096U &&
                      out.hybrid.tap_min_gap_tokens == 2048U && out.host_state_slots == 0 &&
                      out.host_kv_capacity_bytes == 0 && out.max_private_continuations == 2U &&
                      out.max_shared_prefixes == 0U && !out.max_long_anchors_per_continuation,
                  "hybrid defaults did not derive from concurrency, chunk and Host tier");
    }

    // Without a Host tier Device slots are the only snapshot storage: the same two spare slots and
    // a two-tap budget. A large chunk coarsens the ladder: max(4096, 2 * 8192) and
    // max(1024, 8192).
    {
        EngineOptions options;
        options.max_concurrency                       = 8;
        options.prefill_chunk                         = 8192;
        options.context_cache.mode                    = ninfer::ContextCacheMode::Hybrid;
        options.context_cache.host_cache_budget_bytes = 0;
        const ninfer::ContextCacheOptions out = normalize_engine_options(options).context_cache;
        failures +=
            check(out.host_cache_budget_bytes == 0U && out.hybrid.device_snapshot_slots == 10U &&
                      out.hybrid.max_new_taps == 2U && out.hybrid.tap_ladder_tokens == 16384U &&
                      out.hybrid.tap_min_gap_tokens == 8192U,
                  "Device-only hybrid defaults are wrong");
    }

    // Explicit hybrid overrides are kept verbatim, and a given slot count does not yield.
    {
        EngineOptions options;
        options.max_concurrency                            = 4;
        options.context_cache.mode                         = ninfer::ContextCacheMode::Hybrid;
        options.context_cache.hybrid.device_snapshot_slots = 12;
        options.context_cache.hybrid.max_new_taps          = 3;
        options.context_cache.hybrid.tap_ladder_tokens     = 8192;
        options.context_cache.hybrid.tap_min_gap_tokens    = 512;
        const ninfer::ContextCacheOptions out = normalize_engine_options(options).context_cache;
        failures +=
            check(out.hybrid.device_snapshot_slots == 12U && out.device_state_slots == 12U &&
                      !out.hybrid.fit_device_snapshot_slots && out.hybrid.max_new_taps == 3U && out.hybrid.tap_ladder_tokens == 8192U &&
                      out.hybrid.tap_min_gap_tokens == 512U,
                  "explicit hybrid overrides were not preserved");
    }

    {
        EngineOptions options;
        options.context_cache.mode = ninfer::ContextCacheMode::Legacy;
        failures += check(normalize_engine_options(options).context_cache.progress_anchor_tokens == 16384U,
                          "the catalog lost its default progress interval");
        options.context_cache.mode = ninfer::ContextCacheMode::Hybrid;
        options.context_cache.value_aware_demote = true;
        failures += check(normalize_engine_options(options).context_cache.value_aware_demote,
                          "the tree lost the rebuild policy");
        options.context_cache.release_diverged_checkpoints = true;
        failures += check(normalize_engine_options(options).context_cache.release_diverged_checkpoints,
                          "the tree lost the release policy");
        options.context_cache.thorough_admission_search = true;
        const auto thorough = normalize_engine_options(options).context_cache;
        failures += check(thorough.mode == ninfer::ContextCacheMode::Hybrid && thorough.thorough_admission_search,
                          "a thorough search must keep the selected cache");
        failures += check(!thorough.long_anchor_min_spacing_tokens,
                          "the tree acquired an implicit message interval");
        options.context_cache.long_anchor_min_spacing_tokens = 0;
        failures += check(normalize_engine_options(options).context_cache
                              .long_anchor_min_spacing_tokens == 0U,
                          "the tree lost an explicit zero message spacing");
        for (const auto mode : {ninfer::ContextCacheMode::Images, ninfer::ContextCacheMode::Hybrid}) {
            auto capped = options;
            capped.context_cache.mode = mode;
            capped.context_cache.progress_anchor_tokens = 4096;
            const auto automatic = normalize_engine_options(capped).context_cache;
            failures += check(!automatic.max_long_anchors_per_continuation &&
                                  automatic.progress_anchor_tokens == 4096,
                              "a cache inherited the catalog's history limit");
            capped.context_cache.max_long_anchors_per_continuation = 0;
            const auto none = normalize_engine_options(capped).context_cache;
            failures += check(none.mode == mode && none.max_long_anchors_per_continuation == 0 &&
                                  !none.endpoint_anchors && none.progress_anchor_tokens == 0,
                              "zero must disable optional private anchors in either cache");
        }
        auto no_taps = options;
        no_taps.context_cache.hybrid.max_new_taps = 0;
        no_taps.context_cache.max_long_anchors_per_continuation = 3;
        const auto limit = normalize_engine_options(no_taps).context_cache;
        failures += check(limit.max_long_anchors_per_continuation == 3 && limit.endpoint_anchors,
                          "the tap budget cannot disable independent endpoint retention");
        options.context_cache.progress_anchor_tokens = 4096;
        failures += check(normalize_engine_options(options).context_cache.progress_anchor_tokens == 4096U,
                          "an explicit progress interval was lost");
        options.context_cache.progress_anchor_tokens = 255;
        bool rejected = false;
        try {
            (void)normalize_engine_options(options);
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "the hybrid tree accepted a progress interval below 256");
    }

    for (const auto extra : {0U, 2U, 65U}) {
        EngineOptions options;
        options.max_concurrency = 2;
        options.context_cache.mode = ninfer::ContextCacheMode::Hybrid;
        options.context_cache.device_state_slots = extra;
        const auto out = normalize_engine_options(options).context_cache;
        failures += check(out.device_state_slots == extra &&
                              out.hybrid.device_snapshot_slots == extra &&
                              !out.hybrid.fit_device_snapshot_slots,
                          "the active lane guarantee must not add a staging image");
        failures += check(ninfer::models::stop_hold_slots(out, 2) == (extra == 0 ? 2U : 0U),
                          "a separate stop hold is only needed without snapshot slots");
        auto tight = out;
        tight.stop_hold_images = false;
        failures += check(!ninfer::models::stop_hold_slots(tight, 2),
                          "a stop hold did not yield to the requested KV capacity");
    }
    {
        EngineOptions options;
        options.max_concurrency = 2;
        options.context_cache.mode = ninfer::ContextCacheMode::Hybrid;
        options.context_cache.max_private_continuations = 7;
        options.context_cache.max_shared_prefixes = 0;
        const auto cache = normalize_engine_options(options).context_cache;
        failures += check(cache.hybrid.private_limit == 7 && cache.hybrid.shared_limit == 0 &&
                              cache.max_private_continuations == 2 && cache.max_shared_prefixes == 0,
                          "tree history limits must not allocate extra address spaces");
    }
    // Reject conflicting capacities and out-of-range tuning.
    for (int variant = 0; variant < 4; ++variant) {
        EngineOptions options;
        options.context_cache.mode = ninfer::ContextCacheMode::Hybrid;
        if (variant == 0) {
            options.context_cache.device_state_slots = 2;
            options.context_cache.hybrid.device_snapshot_slots = 2;
        }
        if (variant == 1) { options.context_cache.max_private_continuations = 0; }
        if (variant == 2) { options.context_cache.hybrid.device_snapshot_slots = 65; }
        if (variant == 3) { options.context_cache.hybrid.tap_min_gap_tokens = 16; }
        bool rejected = false;
        try {
            (void)normalize_engine_options(options);
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "hybrid normalization accepted an invalid capacity");
    }

    {
        EngineOptions options;
        auto& cache = options.context_cache;
        cache.mode = ninfer::ContextCacheMode::Hybrid;
        cache.host_state_slots = 0;
        cache.host_kv_capacity_bytes = 16U << 20;
        const auto out = normalize_engine_options(options).context_cache;
        failures += check(out.host_limits && out.host_limits->images == 0 &&
                              out.host_limits->kv_bytes == (16U << 20) &&
                              out.hybrid.max_new_taps == 2 && !out.host_cache_budget_bytes,
                          "separate Host limits must not allocate a default pool");
        cache.host_limits = ninfer::ContextCacheOptions::HostLimits{3, 0};
        cache.mode = ninfer::ContextCacheMode::Legacy;
        const auto catalog = normalize_engine_options(options).context_cache;
        failures += check(catalog.host_state_slots == 3 && !catalog.host_kv_capacity_bytes,
                          "the catalog ignored explicit component limits");
        cache.mode = ninfer::ContextCacheMode::Hybrid;
        cache.host_cache_budget_bytes = 0;
        bool rejected = false;
        try { (void)normalize_engine_options(options); }
        catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "explicit split and combined Host budgets must conflict");
    }

    // The hybrid Host budget buys whole slabs; it must hold one snapshot (image slabs + tail slab)
    // plus one block. A 2 MiB slab and a 7-slab image need 9 slabs = 18 MiB; 0 disables the tier.
    {
        ninfer::models::qwen3_5::detail::HybridHostLayout layout;
        layout.slab_bytes  = 2ULL << 20;
        layout.image_slabs = 7;
        using ninfer::models::qwen3_5::detail::hybrid_host_slabs;
        failures += check(hybrid_host_slabs(layout, 0, 3) == 21 &&
                              hybrid_host_slabs(layout, (5U << 20), 0) == 2 &&
                              hybrid_host_slabs(layout, (5U << 20), 3) == 23,
                          "separate Host counts include whole KV slabs and padded states");
        bool empty = false;
        try { (void)hybrid_host_slabs({}, 0, 1); }
        catch (const std::logic_error&) { empty = true; }
        failures += check(empty, "a separate state limit requires a physical slab layout");
        bool too_many = false;
        try { (void)hybrid_host_slabs(layout, 0, UINT32_MAX); }
        catch (const std::overflow_error&) { too_many = true; }
        failures += check(too_many, "unrepresentable state count must fail before allocation");
        failures += check(hybrid_host_slabs(layout, 0) == 0, "a zero Host budget must disable");
        failures += check(hybrid_host_slabs(layout, 18ULL << 20) == 9U,
                          "the minimum Host budget did not buy exactly one snapshot and a block");
        failures += check(hybrid_host_slabs(layout, (21ULL << 20) - 1U) == 10U,
                          "a Host budget must buy whole slabs");
        bool rejected = false;
        try {
            (void)hybrid_host_slabs(layout, (18ULL << 20) - 1U);
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "a Host budget below one snapshot was accepted");
    }

    if (failures == 0) { std::cout << "ok\n"; }
    return failures == 0 ? 0 : 1;
}
