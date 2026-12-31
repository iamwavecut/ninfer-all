// Hybrid prefix cache orchestration inside the Qwen3.5 Program
// (docs/maintainer/hybrid-prefix-cache-spec.md). Admission (staging, Host restores, activation),
// block publication, prefill taps and terminal snapshots; the index and physical bindings live in
// hybrid_cache.{h,cpp}.

#include "core/device_wait.h"
#include "core/host_copy.h"
#include "models/qwen3_5/program/program_impl.h"
#include "models/qwen3_5/program/context.h"
#include "models/qwen3_5/program/context_work.h"
#include "models/qwen3_5/program/internal.h"
#include "models/qwen3_5/program/planning/rebuild_work.h"
#include "models/qwen3_5/execution/vision_overlay.h"
#include "models/qwen3_5/execution/vision.h"
#include "models/qwen3_5/program/vision_control.h"
#include "models/qwen3_5/program/vision_prefill.h"
#include "models/qwen3_5/program/prefix/block_keys.h"
#include "core/device_launch.h"
#include "core/startup.h"
#include "runtime/prefix_cache/block_hash.h"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstdint>
#include <functional>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ninfer::models::qwen3_5::detail {

namespace pc = runtime::prefix_cache;

namespace {

constexpr std::uint32_t kBlock = pc::kBlockTokens;

// Blocks one prefetch batch copies (§6.6): about 20 ms of PCIe for 27B INT8, which a quote may
// wait for before it resumes over them.
constexpr std::uint32_t kPrefetchBatchBlocks = 256;

// How long requests resume without the Host tier's copies after the driver refused one: what
// filled the memory rarely goes sooner, and each refusal waits for the restore stream.
constexpr std::chrono::seconds kRefusedRestorePause{30};

// What a prompt is matched by. A branched read may resume at its whole prompt, since its branches
// follow the frontier: its lookup reads one branch token past the prompt.
class PromptLookup {
public:
    PromptLookup(const PreparedPromptData& prompt, const std::vector<runtime::ReadBranch>* branches)
        : prompt_(prompt), tokens_(prompt.token_ids) {
        if (branches == nullptr) { return; }
        branched_.reserve(prompt.token_ids.size() + 1U);
        branched_.assign(prompt.token_ids.begin(), prompt.token_ids.end());
        branched_.push_back(branches->front().tokens.front());
        tokens_ = branched_;
    }

    PromptLookup(const PromptLookup&)            = delete;
    PromptLookup& operator=(const PromptLookup&) = delete;

    [[nodiscard]] std::uint32_t tokens() const noexcept {
        return static_cast<std::uint32_t>(tokens_.size());
    }

    [[nodiscard]] pc::MatchResult match(const pc::PrefixCacheIndex& index) const {
        return index.match(tokens_, prompt_.block_hashes, prompt_.block_extras, tokens(),
                           branched_.empty());
    }

private:
    const PreparedPromptData& prompt_;
    std::vector<TokenId> branched_;
    std::span<const TokenId> tokens_;
};

// Where no snapshot of a prompt with these media items may resume or be taken
// (pc::media_exclusion).
std::vector<pc::TapExclusion> media_exclusions(std::span<const VisionTokenRange> ranges) {
    std::vector<pc::TapExclusion> exclusions;
    exclusions.reserve(ranges.size());
    for (const VisionTokenRange& range : ranges) {
        exclusions.push_back(pc::media_exclusion(range.begin, range.end));
    }
    return exclusions;
}

PrefixReusePath reuse_path_for(pc::SnapshotKind kind) noexcept {
    return kind == pc::SnapshotKind::Endpoint ? PrefixReusePath::PrivateEndpoint
                                              : PrefixReusePath::SharedStablePrefix;
}

} // namespace

// ---- construction ------------------------------------------------------------------------------

void ProgramImpl::create_hybrid_prefix_cache() {
    if (context_cache.mode != ContextCacheMode::Hybrid || causal_scoring) {
        return;
    }
    const DeviceKVPagePool& text_pool = text_kv_pages->physical_pool();
    const KVPageGeometry* backend_geometry =
        backend_kv_pages ? &backend_kv_pages->physical_pool().geometry() : nullptr;
    const HybridHostLayout host = plan_hybrid_host_layout(text_pool.geometry(), backend_geometry,
                                                          state_images->host_layout());
    const auto& limits = context_cache.host_limits;
    const auto slabs = limits ? hybrid_host_slabs(host, limits->kv_bytes, limits->images)
                              : hybrid_host_slabs(host, context_cache.host_cache_budget_bytes.value_or(0U));
    const std::uint32_t device_slots        = context_cache.hybrid.device_snapshot_slots.value_or(0U);
    const HybridPrefixCacheOptions& options = context_cache.hybrid;
    if (!options.device_snapshot_slots || !options.max_new_taps || !options.tap_ladder_tokens ||
        !options.tap_min_gap_tokens) {
        throw std::logic_error("hybrid prefix cache options are not normalized");
    }
    pc::PrefixIndexConfig config;
    // Every node holds a Device page bundle or a Host slab.

    config.host_slabs            = slabs;
    config.image_slabs           = host.image_slabs;
    // When the checkpoint pool cannot keep even one endpoint per lane,
    // completed turns can also occupy inactive lanes. These index entries
    // reserve no extra physical states.
    config.device_snapshot_slots = device_slots;
    if (context_cache.enabled && device_slots < max_concurrency &&
        !options.fit_device_snapshot_slots) {
        config.device_snapshot_slots += max_concurrency;
    }
    // One device working set can move out while another runs. Grow beyond
    // that as the server actually reads backups. File and split pools keep
    // their explicit capacity and retention policies.
    if (!limits && options.persistent_file.empty() && !disk_kv_write && !disk_kv_restore &&
        !options.session_files) {
        config.backup_slabs = static_cast<std::uint32_t>(std::min<std::uint64_t>(
            slabs, text_pool.capacity_pages() +
                       std::uint64_t{config.device_snapshot_slots} * host.image_slabs));
    }
    config.block_bytes           = host.block_payload();
    config.image_bytes           = host.image_payload;
    if (limits) { config.host_image_limit = limits->images; }
    config.host_blocks   = config.kv_limit() != 0;
    config.max_nodes     = context_cache.enabled ? text_pool.capacity_pages() + config.kv_limit() + 1U : 1U;
    config.max_snapshots = config.device_snapshot_slots +
                           config.host_image_limit.value_or(slabs / host.image_slabs) + 1U;
    config.cost                  = hybrid_cost_;
    config.recency_eviction      = context_cache.recency_eviction;
    config.value_aware_demote    = context_cache.value_aware_demote;
    config.release_diverged_checkpoints = context_cache.release_diverged_checkpoints;
    config.endpoint_anchors = context_cache.endpoint_anchors;
    config.private_limit = options.private_limit;
    config.shared_limit = options.shared_limit;
    config.cost.chunk_tokens     = prefill_chunk;
    const pc::TapPlannerConfig taps{
        .max_new_taps   = !device_slots && (!slabs || config.host_image_limit == 0U)
                              ? 0U : *options.max_new_taps,
        .ladder_tokens  = *options.tap_ladder_tokens,
        .min_gap_tokens = *options.tap_min_gap_tokens,
        .chunk_tokens   = slabs && config.host_image_limit != 0U ? prefill_chunk : 0U,
        .progress_tokens = context_cache.progress_anchor_tokens.value_or(0U),
        .message_spacing = context_cache.long_anchor_min_spacing_tokens,
        .message_limit = context_cache.max_long_anchors_per_continuation.value_or(
            ContextCacheOptions::kDefaultLongAnchors),
        .history_limit = context_cache.max_long_anchors_per_continuation,
    };
    // Restores land in forward order: each layer's KV planes or recurrent state.
    const TextConfig& text = parameters.model.config().text;
    std::vector<HybridRestoreLayer> layers;
    layers.reserve(text.layer_types.size());
    for (std::size_t layer = 0; layer < text.layer_types.size(); ++layer) {
        layers.push_back(
            HybridRestoreLayer{.attention = text.layer_types[layer] == MixerKind::FullAttention,
                               .index     = text.compact_layer_indices[layer]});
    }
    hybrid_ = std::make_unique<HybridPrefixCache>(
        device, config, taps, *text_kv_pages, backend_kv_pages.get(), *state_store, *state_images,
        host, std::move(layers));
    hybrid_sessions_.resize(config.private_limit.value_or(max_concurrency));
    hybrid_sources_.resize(hybrid_sessions_.size());
    for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
        hybrid_lane_slots_[lane] = lane;
    }
    if (disk_kv_write || branch_handoff_) { set_branch_handoff(std::move(branch_handoff_)); }
}

void ProgramImpl::set_branch_handoff(BranchHandoff observer) {
    branch_handoff_ = std::move(observer);
    if (!hybrid_) { return; }
    if (!branch_handoff_ && !disk_kv_write) {
        hybrid_->on_remove = {};
        return;
    }
    hybrid_->on_remove = [this](pc::SnapshotRef ref) noexcept {
        if (disk_kv_write) { spill_branch(ref); }
        if (!branch_handoff_) { return; }
        for (std::uint32_t slot = 0; slot < hybrid_sessions_.size(); ++slot) {
            if (hybrid_sessions_[slot].endpoint() == ref) {
                try { branch_handoff_(slot, {}); } catch (...) {}
            }
        }
    };
}

void ProgramImpl::set_hybrid_cost(const pc::CacheCostModel& cost) {
    hybrid_cost_              = cost;
    hybrid_cost_.chunk_tokens = prefill_chunk;
    if (hybrid_) { hybrid_->set_cost(hybrid_cost_); }
}

namespace {

HybridCachePersistence public_result(const HybridPersistResult& result) {
    return HybridCachePersistence{
        .ok                  = result.ok,
        .message             = result.message,
        .blocks              = result.blocks,
        .snapshots           = result.snapshots,
        .bytes               = result.bytes,
        .seconds             = result.seconds,
        .saved_blocks        = result.saved_blocks,
        .saved_snapshots     = result.saved_snapshots,
        .required_host_bytes = result.required_host_bytes,
        .host_bytes          = result.host_bytes,
    };
}

} // namespace

HybridCachePersistence ProgramImpl::attach_hybrid_cache_file(const std::filesystem::path& path,
                                                             std::string fingerprint,
                                                             const StartupObserver& observer) {
    if (!hybrid_) { return {.message = "the hybrid prefix cache is not enabled"}; }
    // Equal byte counts need not mean equal layout. Linear convolution channels
    // are packed by tensor part, and the same KV stride can cover different heads.
    fingerprint += ";linear";
    for (const auto& shard : state_images->linear_shards()) {
        fingerprint += "/" + std::to_string(shard.first_layer) + "," +
                       std::to_string(shard.layers) + "," + std::to_string(shard.part) + "," +
                       std::to_string(shard.value_heads) + "," + std::to_string(shard.conv_channels);
    }
    const auto planes = [&](const HostKVPageLayout& pages) {
        fingerprint += ";kvplanes=" + std::to_string(pages.page_stride);
        for (const auto& plane : pages.planes) {
            fingerprint += "/" + std::to_string(plane.offset) + "," +
                           std::to_string(plane.page_payload_bytes) + "," +
                           std::to_string(plane.head_payload_bytes);
        }
    };
    const auto& layout = hybrid_->host_layout();
    planes(layout.text);
    if (layout.backend) { planes(*layout.backend); }
    hybrid_disk_seed_ = pc::kRootLookupHash;
    for (const unsigned char byte : fingerprint) {
        hybrid_disk_seed_ = pc::block_lookup_hash(hybrid_disk_seed_, {}, byte);
    }
    if (path.empty()) {
        hybrid_fingerprint_ = std::move(fingerprint);
        return {};
    }
    HybridCachePersistence loaded = public_result(hybrid_->load(path, fingerprint, observer));
    hybrid_file_                  = path;
    hybrid_fingerprint_           = std::move(fingerprint);
    return loaded;
}

void ProgramImpl::save_hybrid_cache_for_shutdown() noexcept {
    if (!hybrid_ || hybrid_file_.empty()) { return; }
    try {
        // Only Host-resident entries are saved, so every Host write must land before the slabs
        // are read. Lanes still pinning a path do not matter: the save only reads.
        device.synchronize();
        if (device.transfer_stream != nullptr) {
            CUDA_CHECK(ninfer::wait_for_stream(device.transfer_stream));
        }
        hybrid_->drain();
        // The product may abandon the save (a Ctrl+C during the stop). It counts as running only
        // from here, so an exit never waits for the Device work above.
        const PrefixCacheSaveControl& control = context_cache.hybrid.persistent_save;
        if (!control.begin()) {
            hybrid_shutdown_save_ = HybridCachePersistence{.message = "abandoned before it began"};
            return;
        }
        struct Ended {
            const PrefixCacheSaveControl& control;
            bool saved = false;
            ~Ended() { control.end(saved); }
        } ended{control};
        hybrid_shutdown_save_ = public_result(hybrid_->save(
            hybrid_file_, hybrid_fingerprint_,
            CancellationView([&control] { return control.abandoned(); })));
        ended.saved = hybrid_shutdown_save_->ok;
    } catch (const std::exception& error) {
        hybrid_shutdown_save_ = HybridCachePersistence{.message = error.what()};
    } catch (...) { hybrid_shutdown_save_ = HybridCachePersistence{.message = "unknown error"}; }
}

std::uint32_t ProgramImpl::hybrid_backend_frontier(std::uint32_t frontier) const noexcept {
    return speculative_backend == SpeculativeBackend::Mtp && frontier != 0 ? frontier - 1U
                                                                           : frontier;
}

// ---- admission ---------------------------------------------------------------------------------

// Count live lanes even when a cold request has no checkpoint yet. A
// continued lane extends its deepest surviving point instead of paying
// for the same history twice. No allocations on the release path.
bool ProgramImpl::hybrid_trim_owners() {
    auto& index = hybrid_->index();
    if (!index.config().private_limit && !index.config().shared_limit) { return true; }
    std::array<pc::SnapshotRef, kMaximumConcurrency> tips;
    std::size_t count = 0;
    for (const auto& lane : hybrid_lanes_) {
        if (!lane.active) { continue; }
        auto& tip = tips[count++];
        std::uint32_t deepest = 0;
        const auto consider = [&](pc::SnapshotRef ref) {
            if (!index.valid(ref)) { return; }
            const auto view = index.snapshot(ref);
            if (view.frontier > deepest) {
                tip = ref;
                deepest = view.frontier;
            }
        };
        consider(lane.resume_snapshot);
        consider(lane.matched_tap);
        for (auto it = lane.published.rbegin(); it != lane.published.rend(); ++it) {
            if (index.valid(*it)) {
                consider(*it);
                break;
            }
        }
    }
    return index.trim_owners(std::span(tips).first(count));
}

HybridAdmissionQuote ProgramImpl::hybrid_quote(const PreparedPromptData& prompt,
                                               const RequestBasePlan& base,
                                               runtime::LaneId destination, bool may_wait) {
    if (!hybrid_ || base.impl_ == nullptr) {
        throw std::logic_error("hybrid admission requires the hybrid prefix cache");
    }
    if (destination.value >= max_concurrency) {
        throw std::out_of_range("hybrid admission lane is out of range");
    }
    reap_disk_read();
    hybrid_->poll();
    // A transfer can temporarily pin the only victim. Retry after completion.
    while (!hybrid_trim_owners() && hybrid_->await_snapshot_write()) {}
    const RequestBasePlanImpl& plan = *base.impl_;
    const auto n                    = static_cast<std::uint32_t>(prompt.token_ids.size());
    if (n == 0 || n != plan.summary.prompt_tokens) {
        throw std::logic_error("hybrid admission prompt does not match its base plan");
    }

    auto quote                         = std::make_shared<HybridQuoteImpl>();
    quote->summary                     = plan.summary;
    quote->allow_prefix_reuse          = plan.allow_prefix_reuse;
    quote->sampling                    = plan.sampling;
    quote->grammar                     = plan.grammar;
    quote->logprobs                    = plan.logprobs;
    quote->prompt_logprobs             = plan.prompt_logprobs;
    quote->readout_tokens              = plan.readout_tokens;
    quote->penalized_prompt_tokens     = plan.penalized_prompt_tokens;
    quote->branches                    = plan.branches;
    quote->drafting                    = plan.drafting;
    quote->text_kv_page_entitlement    = plan.text_kv_page_entitlement;
    quote->backend_kv_page_entitlement = plan.backend_kv_page_entitlement;
    quote->vision_control_plan         = plan.vision_control_plan;
    quote->root_rebuild_work           = plan.root_rebuild_work;
    quote->root_rebuild_tail_begin     = plan.root_rebuild_tail_begin;
    quote->destination                 = destination.value;
    quote->destination_epoch           = lane_epochs[destination.value];

    // The pinned root is required even for a request that declines reusable snapshots.
    // Feeding the placeholder ids to the model would corrupt both the answer and future hits.
    std::optional<std::uint32_t> graft;
    if (!prompt.graft_name.empty()) {
        const auto it = graft_prefix_slots.find(prompt.graft_name);
        if (it == graft_prefix_slots.end() || it->second.slot_index >= shared_prefix_capacity) {
            throw std::logic_error("direct graft is not resident");
        }
        graft = it->second.slot_index;
        const auto& slot = shared_prefix_slots[*graft];
        const auto& source = shared_prefix_states[*graft];
        if (slot.role != SharedPrefixSlotRole::Pinned || slot.generation != it->second.generation ||
            !source.kv || !source.frontier || source.frontier != prompt.graft_frontier ||
            source.frontier >= n || !is_pinned_graft(source)) {
            throw std::logic_error("invalid direct graft prefix");
        }
    }
    pc::PrefixCacheIndex& index = hybrid_->index();
    const bool backend_pool     = backend_kv_pages != nullptr;
    // Every unpinned Device-resident cache entry owns its page bundle exclusively, so evicting
    // one returns exactly one page to each pool. Pages this admission must newly take: the fork
    // entitlement beyond the shared full blocks, plus one per block or tail restored from Host.
    const auto fits = [&](const pc::MatchCandidate* candidate, std::uint32_t reclaimable) {
        const std::uint32_t frontier = candidate != nullptr ? candidate->frontier : prompt.graft_frontier;
        const std::uint32_t restored =
            candidate != nullptr ? candidate->host_only_blocks +
                                       (candidate->tail && !candidate->tail_on_device &&
                                                !candidate->tail_filling ? 1U : 0U)
                                 : 0U;
        const std::uint32_t evictable_on_path = candidate ? candidate->evictable_on_path : 0U;
        if (evictable_on_path > reclaimable) {
            throw std::logic_error("hybrid admission counted more path pages than cache pages");
        }
        const std::uint64_t evictable = reclaimable - evictable_on_path;
        const std::uint64_t text_need = static_cast<std::uint64_t>(plan.text_kv_page_entitlement) -
                                        frontier / kBlock + restored;
        if (text_need > text_kv_pages->physical_pool().available_pages() + evictable) {
            return false;
        }
        if (backend_pool) {
            const std::uint64_t backend_need =
                static_cast<std::uint64_t>(plan.backend_kv_page_entitlement) -
                hybrid_backend_frontier(frontier) / kBlock + restored;
            if (backend_need > backend_kv_pages->physical_pool().available_pages() + evictable) {
                return false;
            }
        }
        return true;
    };

    HybridAdmissionQuote out;
    out.destination    = destination;
    const auto blocked = [&] {
        out.readiness = runtime::Readiness::TemporarilyBlocked;
        out.summary   = quote->summary;
        return std::move(out);
    };
    std::optional<pc::MatchCandidate> selected;
    bool base_fits = false;
    if (plan.allow_prefix_reuse && prompt.identity.reusable) {
        // Preparation computed the lookup keys once; every quote of this prompt reads them.
        if (prompt.block_hashes.size() != prompt.token_ids.size() / kBlock) {
            throw std::logic_error("prepared prompt carries no hybrid block keys");
        }
        const PromptLookup lookup(prompt, plan.branches.get());
        const std::vector<pc::TapExclusion> exclusions =
            prompt.vision_items.empty() ? std::vector<pc::TapExclusion>{}
                                        : media_exclusions(vision_ranges(prompt));
        const auto usable_match = [&] {
            pc::MatchResult result = lookup.match(index);
            std::erase_if(result.candidates, [&](const pc::MatchCandidate& candidate) {
                return candidate.frontier < prompt.graft_frontier ||
                       (candidate.restore_bytes != 0 && hybrid_restores_paused()) ||
                       pc::inside_exclusion(candidate.frontier, exclusions) ||
                       !root_snapshot_allowed(prompt.lora_key, candidate.path_blocks);
            });
            // One stream runs every restore: a candidate's own copies queue behind all of them.
            for (pc::MatchCandidate& candidate : result.candidates) {
                if (candidate.restore_bytes != 0) {
                    candidate.landing_bytes = hybrid_->landing_bytes();
                } else if (candidate.filling()) {
                    candidate.landing_bytes = hybrid_->landing_bytes(
                        std::span(result.path).first(candidate.path_blocks), candidate.snapshot);
                }
            }
            return result;
        };
        pc::MatchResult match = usable_match();
        if (disk_kv_restore && may_wait && !plan.branches) {
            const auto resident = match.candidates.empty() ? 0U : match.candidates.front().frontier;
            const auto result = load_disk_branch(prompt, plan, resident, match.path.size());
            if (result == DiskLookup::Pending) {
                out.readiness = runtime::Readiness::WaitingForIO;
                return out;
            }
            if (result == DiskLookup::Imported) { match = usable_match(); }
        }
        // Match and count pages again after a restore settles. A host-only path
        // can then be resident, and the restore may have released its pins.
        const auto choose = [&] {
            const auto reclaimable = index.admission_reclaimable_blocks();
            base_fits = fits(nullptr, reclaimable);
            std::erase_if(match.candidates, [&](const pc::MatchCandidate& candidate) {
                return !fits(&candidate, reclaimable);
            });
            return index.choose(match, lookup.tokens(), prompt.graft_frontier, base_fits);
        };
        pc::AdmissionChoice choice = choose();
        if (choice.candidate && match.candidates[*choice.candidate].filling()) {
            // Another admission or a prefetch (§6.6) is copying what this prompt resumes from.
            const pc::MatchCandidate source = match.candidates[*choice.candidate];
            const std::span<const pc::NodeRef> path =
                std::span<const pc::NodeRef>(match.path).first(source.path_blocks);
            // A lane that computes more of this prompt serves it better, and its next pass need
            // not wait for the copies. A request behind the blocked head cannot start in any
            // case.
            if (!may_wait || hybrid_await_sibling(prompt, source.frontier, destination.value)) {
                return blocked();
            }
            // The choice counted the copies this waits for: a shallower source takes longer.
            hybrid_->settle_restores(path, source.snapshot);
            match = usable_match();
            std::erase_if(match.candidates,
                          [](const pc::MatchCandidate& candidate) { return candidate.filling(); });
            choice = choose();
        }
        quote->divergence = match.divergence;
        for (const auto& range : exclusions) {
            if (range.begin < quote->divergence && quote->divergence < range.end) {
                quote->divergence = range.begin;
            }
        }
        quote->cached_prefix_tokens = static_cast<std::uint32_t>(match.path.size()) * kBlock;
        if (choice.candidate) { selected = match.candidates[*choice.candidate]; }
    } else {
        base_fits = fits(nullptr, index.admission_reclaimable_blocks());
    }

    // Coalescing only defers a quote that could otherwise be admitted now.
    if (plan.allow_prefix_reuse && prompt.identity.reusable && (selected || base_fits) &&
        hybrid_await_sibling(prompt, selected ? selected->frontier : prompt.graft_frontier, destination.value)) {
        return blocked();
    }
    if (selected) {
        quote->snapshot                       = selected->snapshot;
        quote->reuse_frontier                 = selected->frontier;
        quote->summary.reusable_prompt_tokens = selected->frontier;
        quote->summary.prefix_reuse_path = reuse_path_for(index.snapshot(selected->snapshot).kind);
    } else if (base_fits) {
        quote->graft_slot = graft;
        quote->reuse_frontier = prompt.graft_frontier;
        quote->summary.reusable_prompt_tokens = quote->reuse_frontier;
        quote->summary.prefix_reuse_path = graft ? PrefixReusePath::SharedStablePrefix
                                                 : PrefixReusePath::Root;
    } else if (may_wait && hybrid_->transfers_pending()) {
        // Blocks pinned only by their in-flight Host writes become evictable once those land.
        hybrid_->drain();
        return hybrid_quote(prompt, base, destination, may_wait);
    } else {
        return blocked();
    }

    // Scheduler service units: one per nominal prefill chunk, one per Vision item use (which may
    // shorten a chunk) and one per further generated token.
    const std::uint32_t reuse  = quote->reuse_frontier;
    const std::uint32_t suffix = n - reuse;
    std::uint64_t units        = suffix == 0 ? 1ULL : 1ULL + (suffix - 1ULL) / prefill_chunk;
    if (plan.vision_control_plan) {
        for (const auto& item : plan.vision_control_plan->items) {
            if (item.token_end > reuse) { ++units; }
        }
    }
    if (quote->summary.effective_output_tokens != 0) {
        units += quote->summary.effective_output_tokens - 1ULL;
    }
    units += branch_service_work(plan.branches.get(), shared_pass_columns);
    quote->summary.service_work_quanta = units;

    out.readiness = runtime::Readiness::Ready;
    out.summary   = quote->summary;
    out.impl      = std::move(quote);
    return out;
}

std::optional<std::uint32_t> ProgramImpl::hybrid_prefetch(const PreparedPromptData& prompt,
                                                          const RequestBasePlan& base) {
    if (!hybrid_ || !hybrid_->host_tier() || base.impl_ == nullptr ||
        !base.impl_->allow_prefix_reuse || !prompt.identity.reusable) {
        return 0U;
    }
    if (has_context_transaction() || hybrid_->restore_open()) { return std::nullopt; }
    if (hybrid_restores_paused()) { return 0U; }
    reap_disk_read();
    hybrid_->poll();
    if (hybrid_->prefetch_landing()) { return std::nullopt; }
    const auto n = static_cast<std::uint32_t>(prompt.token_ids.size());
    if (n == 0 || prompt.block_hashes.size() != prompt.token_ids.size() / kBlock) { return 0U; }

    // The source an admission would choose, restores in flight counted by their blocks alone.
    pc::PrefixCacheIndex& index = hybrid_->index();
    const PromptLookup lookup(prompt, base.impl_->branches.get());
    pc::MatchResult match = lookup.match(index);
    const std::vector<pc::TapExclusion> exclusions =
        prompt.vision_items.empty() ? std::vector<pc::TapExclusion>{}
                                    : media_exclusions(vision_ranges(prompt));
    std::erase_if(match.candidates, [&](const pc::MatchCandidate& candidate) {
        return pc::inside_exclusion(candidate.frontier, exclusions) ||
               !root_snapshot_allowed(prompt.lora_key, candidate.path_blocks);
    });
    const pc::AdmissionChoice choice = index.choose(match, lookup.tokens(), prompt.graft_frontier);
    if (!choice.candidate) { return 0U; }
    // Another admission's restore holds part of it: once that has landed, the rest may follow.
    if (match.candidates[*choice.candidate].filling()) { return std::nullopt; }
    if (match.candidates[*choice.candidate].host_only_blocks == 0) { return 0U; }
    const std::span<const pc::NodeRef> path(match.path.data(),
                                            match.candidates[*choice.candidate].path_blocks);

    // Pinned while room is made, so no block of this path is evicted to hold another of them.
    // Room comes from free pages and host-backed cache, least recently used first: a prefetch
    // never waits for a transfer and never drops a block's last copy.
    index.acquire_path(path);
    std::uint32_t started = 0;
    try {
        DeviceKVPagePool& text_pool = text_kv_pages->physical_pool();
        DeviceKVPagePool* backend_pool =
            backend_kv_pages ? &backend_kv_pages->physical_pool() : nullptr;
        const auto available = [&] {
            const std::uint32_t text = text_pool.available_pages();
            return backend_pool != nullptr ? std::min(text, backend_pool->available_pages()) : text;
        };
        std::uint32_t wanted =
            std::min(match.candidates[*choice.candidate].host_only_blocks, kPrefetchBatchBlocks);
        while (available() < wanted && index.evict_backed_device_blocks(1) != 0) {}
        wanted = std::min(wanted, available());
        std::optional<DeviceKVPageReservation> text_pages;
        std::optional<DeviceKVPageReservation> backend_pages;
        if (wanted != 0) {
            text_pages = text_pool.reserve(wanted);
            if (backend_pool != nullptr) { backend_pages = backend_pool->reserve(wanted); }
        }
        if (text_pages && (backend_pool == nullptr || backend_pages)) {
            hybrid_->open_restore(compute_streams);
            for (const pc::NodeRef node : path) {
                if (started == wanted) { break; }
                if (index.node(node).device != pc::CopyState::Absent) { continue; }
                HybridBlockPages pages{
                    .text = text_kv_pages->materialize_transfer_destination(*text_pages, kBlock)};
                if (backend_pool != nullptr) {
                    pages.backend =
                        backend_kv_pages->materialize_transfer_destination(*backend_pages, kBlock);
                }
                hybrid_->restore_block(node, pages);
                ++started;
            }
            hybrid_->submit_restore();
            hybrid_->detach_prefetch();
        }
    } catch (const HostCopyRefused&) {
        hybrid_->abort_restore();
        index.release_path(path);
        pause_hybrid_restores();
        return 0U;
    } catch (...) {
        hybrid_->abort_restore();
        index.release_path(path);
        throw;
    }
    index.release_path(path);
    if (started != 0) { advance_resource_revision(); }
    return started;
}

void ProgramImpl::pause_hybrid_restores() noexcept {
    hybrid_restores_resume_ = Clock::now() + kRefusedRestorePause;
    hybrid_->count_refused_restore();
}

bool ProgramImpl::hybrid_restores_paused() const noexcept {
    return Clock::now() < hybrid_restores_resume_;
}

std::uint32_t ProgramImpl::hybrid_prefetch_room() const noexcept {
    if (!hybrid_ || !hybrid_->host_tier()) { return 0U; }
    const std::uint32_t cached = hybrid_->index().device_backed_evictable_blocks();
    std::uint32_t room         = text_kv_pages->physical_pool().available_pages() + cached;
    if (backend_kv_pages) {
        room = std::min(room, backend_kv_pages->physical_pool().available_pages() + cached);
    }
    return room;
}

bool ProgramImpl::hybrid_await_sibling(const PreparedPromptData& prompt, std::uint32_t reuse,
                                       std::uint32_t destination) {
    if (hybrid_coalesce_wait_seconds_ <= 0.0 || prompt.token_ids.size() < 2 ||
        !hybrid_->taps().max_new_taps || hybrid_->index().config().shared_limit == 0U) {
        return false;
    }
    const auto n = static_cast<std::uint32_t>(prompt.token_ids.size());

    struct Wait {
        std::uint32_t lane   = 0;
        std::uint32_t target = 0;
        bool plan_tap        = false;
    };

    std::optional<Wait> best;
    for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
        const HybridLaneState& state  = hybrid_lanes_[lane];
        const RequestControl& request = requests[lane];
        if (lane == destination || !state.active || !state.publish ||
            request.lifecycle != Lifecycle::Prefilling || !request.prefill) {
            continue;
        }
        const RequestControl::Prefill& prefill = *request.prefill;
        // A prefill lane installs the entire prompt identity before the first
        // chunk. Token equality alone cannot identify media or adapter scales.
        const auto& identity = active_sequence(lane).prefix_identity;
        if (identity.lora_key() != prompt.lora_key) { continue; }
        const std::size_t limit = std::min<std::size_t>(n - 1U, prefill.prompt.token_ids.size());
        const auto matched = static_cast<std::uint32_t>(
            std::mismatch(prompt.token_ids.begin(), prompt.token_ids.begin() + limit,
                          prefill.prompt.token_ids.begin()).first - prompt.token_ids.begin());
        if (matched <= reuse) { continue; }
        const auto shared = identity.common_frontier(prompt, matched);
        if (shared <= reuse) { continue; }
        const auto consider = [&](const Wait& wait) {
            if (!best || wait.target > best->target) { best = wait; }
        };
        // A new tap goes on the block boundary below the divergence: a frontier inside a block
        // publishes only once the sibling completes that block.
        const std::uint32_t aligned = shared / kBlock * kBlock;
        std::optional<Wait> wait;
        if (aligned > prefill.cursor && aligned > reuse) {
            wait = Wait{.lane = lane, .target = aligned, .plan_tap = true};
        }
        // An exact tap the sibling already plans near the divergence serves instead, unless
        // prefilling the tokens between it and the new tap costs more than the split.
        for (std::size_t tap = state.next_tap; tap < state.taps.size(); ++tap) {
            const pc::PlannedTap& planned = state.taps[tap];
            if (planned.position > shared ||
                !pc::publishes_in_prefill(planned.position, prefill.prompt_tokens)) {
                break;
            }
            if (planned.placement != pc::TapPlacement::Exact ||
                planned.position <= prefill.cursor || planned.position <= reuse) {
                continue;
            }
            if (planned.position >= aligned ||
                hybrid_cost_.prefill_seconds(planned.position, aligned - planned.position) <=
                    hybrid_cost_.chunk_seconds) {
                wait = Wait{.lane = lane, .target = planned.position, .plan_tap = false};
            }
        }
        if (wait && !pc::inside_exclusion(wait->target, state.exclusions) &&
            wait->target > state.last_capture) {
            // Waiting saves this request's prefill of the shared tokens, beyond the pass it runs
            // either way; a new tap costs the sibling one split. The sibling's remaining prefill
            // to the snapshot is the wait, doubled because decode rounds of other lanes
            // interleave with it.
            const double saved = hybrid_cost_.prefill_seconds(reuse, n - reuse) -
                                 hybrid_cost_.prefill_seconds(wait->target, n - wait->target);
            const double predicted =
                2.0 * hybrid_cost_.prefill_seconds(prefill.cursor, wait->target - prefill.cursor);
            if (saved > (wait->plan_tap ? hybrid_cost_.chunk_seconds : 0.0) &&
                predicted <= hybrid_coalesce_wait_seconds_) {
                consider(*wait);
                continue;
            }
        }
        // A snapshot the sibling captured inside the shared prefix but has not published yet (its
        // block or its MTP backend page is incomplete) publishes within the sibling's next chunk.
        for (const HybridPendingTap& tap : state.pending) {
            if (tap.frontier > reuse && tap.frontier <= shared &&
                pc::publishes_in_prefill(tap.frontier, prefill.prompt_tokens)) {
                consider(Wait{.lane = lane, .target = tap.frontier, .plan_tap = false});
            }
        }
    }
    if (!best) { return false; }
    // The snapshot the waiting request resumes from is where two conversations diverge: it is
    // published as a boundary, so neither lineage supersedes it.
    HybridLaneState& state = hybrid_lanes_[best->lane];
    pc::prioritize_peer(state.taps, state.next_tap, requests[best->lane].prefill->cursor,
                        best->target);
    const auto first       = state.taps.begin() + static_cast<std::ptrdiff_t>(state.next_tap);
    const auto at = std::upper_bound(first, state.taps.end(), best->target,
                                     [](std::uint32_t position, const pc::PlannedTap& planned) {
                                         return position < planned.position;
                                     });
    if (at != first && std::prev(at)->position == best->target &&
        std::prev(at)->placement == pc::TapPlacement::Exact) {
        std::prev(at)->boundary = true;
    } else if (best->plan_tap && at != state.taps.end() && !at->boundary &&
               at->placement == pc::TapPlacement::Exact &&
               at->position - best->target < pc::kMinimumTapSeparation) {
        // The live peer needs this state before decode. Move a nearby automatic
        // point instead of making a second split. Never move a client boundary.
        at->position = best->target;
        at->boundary = true;
    } else if (best->plan_tap) {
        state.taps.insert(at, pc::PlannedTap{.position  = best->target,
                                             .placement = pc::TapPlacement::Exact,
                                             .boundary  = true});
    }
    for (HybridPendingTap& tap : state.pending) {
        if (tap.frontier == best->target) { tap.boundary = true; }
    }
    return true;
}

bool ProgramImpl::hybrid_reservable(const HybridAdmissionQuote& quote,
                                    runtime::CancellationFlagView cancellation) const noexcept {
    if (!hybrid_ || has_context_transaction() || pending_transaction_ || !quote.impl ||
        quote.readiness != runtime::Readiness::Ready || cancellation.requested()) {
        return false;
    }
    const std::uint32_t lane = quote.impl->destination;
    return lane < max_concurrency && lane_epochs[lane] == quote.impl->destination_epoch &&
           requests[lane].lifecycle == Lifecycle::Empty &&
           active_continuations[lane] >= continuation_capacity;
}

runtime::ContextTransactionReserveStatus
ProgramImpl::hybrid_reserve_materialization(HybridAdmissionQuote&& quote,
                                            const PreparedPromptData& prompt,
                                            const std::function<PreparedPromptData()>& take_prompt,
                                            runtime::CancellationFlagView cancellation) {
    if (!hybrid_reservable(quote, cancellation)) {
        throw std::logic_error("hybrid admission quote is no longer reservable");
    }
    // Staging runs before the prompt is taken: a quote that went stale since it was computed
    // leaves the waiting request intact, and the Engine plans it again.
    HybridMaterializationTransaction transaction;
    quote.impl->publication_order = quote.publication_order;
    transaction.quote = std::move(quote.impl);
    bool staged       = false;
    try {
        staged = hybrid_stage(transaction, prompt);
    } catch (const HostCopyRefused&) {
        // The Engine plans the request again, from what the Device holds.
        pause_hybrid_restores();
    } catch (...) {
        hybrid_abort_materialization(transaction);
        throw;
    }
    if (!staged) {
        hybrid_abort_materialization(transaction);
        return runtime::ContextTransactionReserveStatus::Aborted;
    }
    try {
        transaction.prompt = take_prompt();
        context_transaction_.emplace<HybridMaterializationTransaction>(std::move(transaction));
    } catch (...) {
        hybrid_abort_materialization(transaction);
        throw;
    }
    advance_resource_revision();
    return runtime::ContextTransactionReserveStatus::Reserved;
}

MaterializationResult
ProgramImpl::progress_hybrid_materialization(runtime::CancellationFlagView cancellation) {
    auto& transaction = std::get<HybridMaterializationTransaction>(context_transaction_);
    MaterializationResult out;
    const auto abort = [&] {
        hybrid_abort_materialization(transaction);
        context_transaction_.emplace<std::monostate>();
        advance_resource_revision();
        out.status = runtime::ContextTransactionStatus::Aborted;
    };
    try {
        if (!transaction.staged) {
            throw std::logic_error("hybrid admission was reserved without staging");
        }
        if (cancellation.requested()) {
            abort();
            return out;
        }
        // A Host restore does not hold the admission: the lane starts now and its Device work
        // queues behind the copies, activation behind the restore's prelude and each layer of
        // its first prefill pass behind that layer's copies (§6.5).
        if (hybrid_->restore_pending()) {
            transaction.restore_ticket = hybrid_->land_restore(compute_streams);
        }
        out.diagnostics.cached_prefix_tokens = transaction.quote->cached_prefix_tokens;
        out.diagnostics.restored_host_bytes  = transaction.restore_bytes;
        out.published.emplace(hybrid_activate(transaction));
    } catch (...) {
        // The abort returns the state slot a landing restore may still be writing.
        if (transaction.restore_ticket != 0) {
            try {
                hybrid_->order_after_restore(transaction.restore_ticket, compute_streams);
            } catch (...) {}
        }
        hybrid_abort_materialization(transaction);
        context_transaction_.emplace<std::monostate>();
        throw;
    }
    transaction.terminal = true;
    out.status           = runtime::ContextTransactionStatus::Published;
    return out;
}

bool ProgramImpl::hybrid_make_room(std::uint32_t text_pages, std::uint32_t backend_pages,
                                   bool admission) {
    const DeviceKVPagePool& text_pool = text_kv_pages->physical_pool();
    const DeviceKVPagePool* backend_pool =
        backend_kv_pages ? &backend_kv_pages->physical_pool() : nullptr;
    auto& index = hybrid_->index();
    const auto deficit = [&] {
        const auto missing = [](std::uint32_t need, std::uint32_t available) {
            return need > available ? need - available : 0U;
        };
        return std::max(missing(text_pages, text_pool.available_pages()),
                        backend_pool ? missing(backend_pages, backend_pool->available_pages()) : 0U);
    };
    if (const auto need = deficit(); need && index.config().host_blocks) {
        // A large admission can exceed the background reserve. Protect only the
        // shortfall. The incoming path is already pinned and cannot be selected.
        const auto writes = index.pending_evictions(need);
        if (!writes.empty()) {
            hybrid_->start_block_host_writes(writes, {}, 0.0, compute_streams, device.transfer_stream);
        }
    }
    while (deficit()) {
        if (index.evict_backed_device_blocks(deficit()) != 0) { continue; }
        if (hybrid_->transfers_pending()) {
            hybrid_->drain();
            continue;
        }
        if (index.evict_device_blocks(deficit()) != 0) { continue; }
        if (admission && index.evict_slot_tail()) { continue; }
        return false;
    }
    return true;
}

bool ProgramImpl::hybrid_stage(HybridMaterializationTransaction& transaction,
                               const PreparedPromptData& prompt) {
    const HybridQuoteImpl& quote = *transaction.quote;
    const std::uint32_t lane     = quote.destination;
    if (lane >= max_concurrency || lane_epochs[lane] != quote.destination_epoch ||
        requests[lane].lifecycle != Lifecycle::Empty ||
        active_continuations[lane] < continuation_capacity || requests[lane].prefill) {
        throw std::logic_error("hybrid admission destination is not free");
    }
    const auto n = static_cast<std::uint32_t>(prompt.token_ids.size());
    if (n != quote.summary.prompt_tokens) {
        throw std::logic_error("hybrid admission prompt changed after its quote");
    }
    reap_disk_read();
    hybrid_->poll();
    pc::PrefixCacheIndex& index = hybrid_->index();
    const std::uint32_t reuse   = quote.reuse_frontier;
    const std::uint32_t full    = reuse / kBlock;
    const std::uint32_t tail    = reuse % kBlock;
    if (prompt.block_hashes.size() != prompt.token_ids.size() / kBlock) {
        throw std::logic_error("prepared prompt carries no hybrid block keys");
    }
    transaction.hashes = prompt.block_hashes;
    transaction.extras = prompt.block_extras;

    std::vector<pc::NodeRef> path;
    pc::SnapshotView snapshot;
    const bool cached = reuse && !quote.graft_slot;
    if (quote.graft_slot) {
        const auto it = graft_prefix_slots.find(prompt.graft_name);
        if (it == graft_prefix_slots.end() || it->second.slot_index != *quote.graft_slot ||
            prompt.graft_frontier != reuse) { return false; }
    }
    if (cached) {
        if (!index.valid(quote.snapshot)) { return false; }
        snapshot = index.snapshot(quote.snapshot);
        const pc::MatchResult match = PromptLookup(prompt, quote.branches.get()).match(index);
        if (snapshot.frontier != reuse || match.path.size() < full ||
            (full != 0 ? !(snapshot.anchor == match.path[full - 1U]) : snapshot.anchor.valid())) {
            return false;
        }
        path.assign(match.path.begin(), match.path.begin() + full);
    }
    index.acquire_path(path);
    transaction.path   = std::move(path);
    transaction.staged = true;
    if (cached) {
        index.pin_snapshot(quote.snapshot);
        transaction.snapshot_pinned = true;
    }

    std::vector<pc::NodeRef> host_only;
    for (const pc::NodeRef node : transaction.path) {
        const pc::NodeView view = index.node(node);
        if (view.device == pc::CopyState::Absent) {
            host_only.push_back(node);
        } else if (view.device != pc::CopyState::Resident) {
            return false;
        }
    }
    if (tail != 0 && snapshot.tail_device_copy == pc::CopyState::Filling) { return false; }
    const bool tail_restore  = cached && tail != 0 && snapshot.tail_device_copy == pc::CopyState::Absent;
    const bool image_restore = cached && snapshot.device_slot == pc::kNoId;
    const bool backend_pool  = backend_kv_pages != nullptr;
    const auto restored = static_cast<std::uint32_t>(host_only.size()) + (tail_restore ? 1U : 0U);
    const std::uint32_t text_need = quote.text_kv_page_entitlement - full + restored;
    const std::uint32_t backend_need =
        backend_pool
            ? quote.backend_kv_page_entitlement - hybrid_backend_frontier(reuse) / kBlock + restored
            : 0U;
    // The quote counted these pages; failing here means it went stale, and the Engine plans the
    // request again instead of failing it.
    if (!hybrid_make_room(text_need, backend_need, true)) { return false; }
    transaction.text_pages = text_kv_pages->physical_pool().reserve(text_need);
    if (!transaction.text_pages) { return false; }
    if (backend_pool) {
        transaction.backend_pages = backend_kv_pages->physical_pool().reserve(backend_need);
        if (!transaction.backend_pages) { return false; }
    }
    // Pin ahead during prefill. A full pass can publish an interior image
    // and an endpoint. Only anticipate KV when the next similar prompt
    // would exhaust the remaining device pages.
    if (hybrid_->host_tier() && index.config().host_image_limit != 0U && n > reuse) {
        const auto used = index.used_host_slabs();
        const auto chunks = 1U + (n - reuse - 1U) / prefill_chunk;
        const auto images = std::min(chunks, 1U + hybrid_->taps().max_new_taps);
        const auto pages = 1U + (n - reuse - 1U) / kBlock;
        const auto free = text_kv_pages->physical_pool().available_pages();
        const auto next = index.config().host_blocks && pages > free ? pages - free : 0U;
        hybrid_->anticipate_host_writes(static_cast<std::uint32_t>(std::min<std::uint64_t>(
            index.backup_target(), used + std::uint64_t{images} * index.config().image_slabs + next)));
    }
    transaction.state = state_store->reserve_destination();
    if (!transaction.state &&
        index.config().device_snapshot_slots > *context_cache.hybrid.device_snapshot_slots) {
        // A write may still pin the last idle image. Do not start a restore
        // until its source has settled and one lane is guaranteed a state.
        hybrid_->drain();
        if (cached && !image_restore && index.snapshot(quote.snapshot).pins == 1) {
            transaction.take_idle = true;
        } else if (hybrid_->reclaim_idle_image(compute_streams, device.transfer_stream)) {
            transaction.state = state_store->reserve_destination();
        }
    }
    if (!transaction.state && !transaction.take_idle) { return false; }
    if (restored == 0 && !image_restore) { return true; }

    // Host restores run on the restore stream while other lanes keep executing; the transaction
    // stays in progress until they complete.
    const std::uint64_t block_bytes = hybrid_->host_layout().block_payload();
    transaction.restore_bytes =
        static_cast<std::uint64_t>(restored) * block_bytes +
        (image_restore ? hybrid_->host_layout().image_payload : 0U);
    hybrid_->open_restore(compute_streams);
    const auto destination = [&](std::uint32_t columns) {
        HybridBlockPages pages{.text = text_kv_pages->materialize_transfer_destination(
                                   *transaction.text_pages, columns)};
        if (backend_pool) {
            pages.backend = backend_kv_pages->materialize_transfer_destination(
                *transaction.backend_pages, columns);
        }
        return pages;
    };
    for (const pc::NodeRef node : host_only) { hybrid_->restore_block(node, destination(kBlock)); }
    if (tail_restore) { hybrid_->restore_tail(quote.snapshot, destination(tail)); }
    if (image_restore) {
        hybrid_->restore_image(quote.snapshot, state_store->physical_slot(*transaction.state));
        transaction.state_restored = true;
    }
    hybrid_->submit_restore();
    return true;
}

void ProgramImpl::hybrid_abort_materialization(
    HybridMaterializationTransaction& transaction) noexcept {
    if (!hybrid_) { return; }
    if (hybrid_->restore_open()) { hybrid_->abort_restore(); }
    transaction.text_pages.reset();
    transaction.backend_pages.reset();
    if (transaction.state) {
        (void)state_store->release(*transaction.state);
        transaction.state.reset();
    }
    try {
        pc::PrefixCacheIndex& index = hybrid_->index();
        if (transaction.snapshot_pinned && index.valid(transaction.quote->snapshot)) {
            index.unpin_snapshot(transaction.quote->snapshot);
        }
        transaction.snapshot_pinned = false;
        if (!transaction.path.empty()) { index.release_path(transaction.path); }
        transaction.path.clear();
    } catch (...) { std::terminate(); }
}

StartResult ProgramImpl::hybrid_activate(HybridMaterializationTransaction& transaction) {
    const HybridQuoteImpl& quote = *transaction.quote;
    PreparedPromptData& prompt   = transaction.prompt;
    const std::uint32_t lane     = quote.destination;
    if (lane >= max_concurrency || lane_epochs[lane] != quote.destination_epoch ||
        requests[lane].lifecycle != Lifecycle::Empty ||
        active_continuations[lane] < continuation_capacity || requests[lane].prefill ||
        (!transaction.state && !transaction.take_idle)) {
        throw std::logic_error("hybrid admission destination is not free");
    }
    const auto started          = Clock::now();
    RequestControl& request     = requests[lane];
    const auto n                = static_cast<std::uint32_t>(prompt.token_ids.size());
    pc::PrefixCacheIndex& index = hybrid_->index();
    const std::uint32_t reuse   = quote.reuse_frontier;
    const std::uint32_t full    = reuse / kBlock;
    const std::uint32_t tail    = reuse % kBlock;
    const std::span<const pc::NodeRef> path(transaction.path);
    const SharedPrefixState* graft =
        quote.graft_slot ? &shared_prefix_states[*quote.graft_slot] : nullptr;
    const bool cached = reuse != 0 && !graft;
    const pc::SnapshotView snapshot =
        cached ? index.snapshot(quote.snapshot) : pc::SnapshotView{};
    if (cached && tail != 0 && snapshot.tail_device_copy == pc::CopyState::Absent) {
        throw std::logic_error("hybrid admission tail is not on the Device");
    }

    bool continuation_bound = false;
    try {
        const bool backend_pool = backend_kv_addresses && quote.backend_kv_page_entitlement != 0;
        const std::uint32_t backend_reuse = hybrid_backend_frontier(reuse);
        const std::uint32_t backend_full  = backend_reuse / kBlock;
        const std::uint32_t backend_tail  = backend_reuse % kBlock;
        // The staged reservations return to the pools here and the fork takes them back at once.
        transaction.text_pages.reset();
        transaction.backend_pages.reset();

        const std::optional<std::uint32_t> continuation = allocate_continuation_slot();
        if (!continuation) { throw std::logic_error("hybrid admission has no continuation slot"); }
        active_continuations[lane] = *continuation;
        continuation_bound         = true;
        SequenceState& sequence    = continuation_states[*continuation];
        sequence.lane              = lane;

        // State: a zero image, a Device snapshot copy, or the Host restore already landed in the
        // destination.
        const StateImageHandle state = transaction.take_idle
            ? hybrid_->image(quote.snapshot) : *transaction.state;
        transaction.state.reset();
        sequence.state = ActiveStateBinding{.read = state, .write = state};
        if (transaction.take_idle) {
            // The prefill starts only after activation commits. Until then this
            // binding only reads the immutable image and the source stays pinned.
        } else if (reuse == 0) {
            state_store->activate_reset(state, compute_streams);
        } else if (transaction.state_restored) {
            state_store->activate_copied(state);
        } else {
            const StateImageHandle image = graft ? graft->state : hybrid_->image(quote.snapshot);
            state_images->copy_slot(state_store->physical_slot(image),
                                    state_store->physical_slot(state), compute_streams);
            state_store->activate_copied(state);
        }

        // KV: cached full pages are shared; a partial tail is copied into a private page.
        const auto activate = [&](KVAddressSpaceStore& addresses, LogicalKVPageStore& pages,
                                  std::uint32_t frontier, std::uint32_t full_pages,
                                  std::uint32_t tail_columns, std::uint32_t entitlement,
                                  bool backend) -> KVAddressSpaceHandle {
            const std::optional<KVAddressSpaceHandle> address = addresses.create_inactive();
            if (!address) { throw std::logic_error("hybrid admission has no KV address space"); }
            try {
                if (frontier == 0) {
                    addresses.activate(*address, entitlement, static_cast<std::int32_t>(lane),
                                       compute_streams);
                    return *address;
                }
                std::vector<LogicalKVPageHandle> shared;
                shared.reserve(full_pages);
                for (std::uint32_t page = 0; page < full_pages; ++page) {
                    if (graft) {
                        shared.push_back(addresses.logical_page(
                            backend ? graft->kv->backend.value() : graft->kv->text, page));
                        continue;
                    }
                    const HybridBlockPages& block =
                        hybrid_->block(index.node(path[page]).device_id);
                    shared.push_back(backend ? *block.backend : block.text);
                }
                std::optional<LogicalKVPageHandle> tail_source;
                if (tail_columns && graft) {
                    tail_source = addresses.logical_page(
                        backend ? graft->kv->backend.value() : graft->kv->text, full_pages);
                } else if (tail_columns != 0) {
                    const HybridBlockPages& block =
                        full_pages < full ? hybrid_->block(index.node(path[full_pages]).device_id)
                                          : hybrid_->block(snapshot.tail_device);
                    tail_source = backend ? *block.backend : block.text;
                }
                KVPagePrefixForkReservation fork = addresses.prepare_page_prefix_fork(
                    *address, shared, tail_source, tail_columns, entitlement,
                    static_cast<std::int32_t>(lane));
                if (fork.needs_tail_copy()) {
                    pages.physical_pool().copy_page(
                        addresses.page_prefix_fork_tail_source(fork),
                        addresses.page_prefix_fork_tail_destination(fork), compute_streams);
                }
                addresses.commit_page_prefix_fork(std::move(fork), compute_streams);
                return *address;
            } catch (...) {
                if (addresses.active(*address)) { addresses.deactivate(*address); }
                (void)addresses.release(*address);
                throw;
            }
        };
        SequenceKVBundle bundle{.text = activate(*text_kv_addresses, *text_kv_pages, reuse, full,
                                                 tail, quote.text_kv_page_entitlement, false)};
        sequence.kv.emplace(bundle);
        if (backend_pool) {
            sequence.kv->backend =
                activate(*backend_kv_addresses, *backend_kv_pages, backend_reuse, backend_full,
                         backend_tail, quote.backend_kv_page_entitlement, true);
        }

        const bool prepare_mtp = speculative_backend == SpeculativeBackend::Mtp;
        if (reuse == 0) {
            ordered_reset(sequence);
        } else {
            refresh_state_views(sequence);
            sequence.text_kv_valid = reuse;
            sequence.mtp_kv_valid  = prepare_mtp ? reuse - 1U : 0U;
            sequence.dflash_context_frontier =
                is_masked_draft_backend(speculative_backend) ? reuse : 0U;
        }
        sequence.endpoint_valid    = false;
        sequence.tail_hidden_valid = cached && reuse == n && !quote.branches;
        sequence.ledger.assign(prompt.token_ids.begin(), prompt.token_ids.end());
        sequence.prefix_identity.assign(prompt);
        sequence.prefix_digests.assign(prompt);
        // The root recipe determines rebuild work for every reuse source.
        sequence.rebuild_work       = quote.root_rebuild_work;
        sequence.rebuild_tail_begin = quote.root_rebuild_tail_begin;
        bind_sequence_kv(sequence);
        write_lane_scales(sequence, prompt);

        const std::uint32_t initial_mtp_extent =
            prepare_mtp ? std::min({draft_window,
                                    quote.summary.effective_output_tokens > 1
                                        ? quote.summary.effective_output_tokens - 2
                                        : 0U,
                                    capacity - n > 0 ? capacity - n - 1 : 0U})
                        : 0U;
        const std::uint32_t backend_materialized =
            speculative_backend == SpeculativeBackend::Mtp
                ? std::min(capacity, n + (initial_mtp_extent == 0 ? 0U : initial_mtp_extent - 1U))
            : speculative_backend == SpeculativeBackend::DFlash ? n
                                                                : 0U;
        ensure_sequence_kv_mapped(sequence, n, backend_materialized);
        request.grammar  = quote.grammar;
        request.logprobs = quote.logprobs;
        request.prompt_logprobs = quote.prompt_logprobs;
        request.prompt_records.clear();
        request.prompt_scored = 0;
        request.readout_tokens = quote.readout_tokens;
        request.branches       = quote.branches;
        install_sampling(
            sequence, request, quote.sampling,
            std::span<const TokenId>(prompt.token_ids).last(quote.penalized_prompt_tokens));
        sequence.mtp_draft_count    = 0;
        sequence.mtp_drafts_pending = false;
        sequence.rope_delta = prompt.rope_delta;
        set_device_i32(io.rope_delta, sequence.rope_delta);

        request.timings              = {};
        request.pending              = {};
        request.publish_continuation =
            quote.summary.publish_continuation && quote.drafting && !quote.branches;
        request.lease_ceiling =
            std::min(capacity, n + std::max(quote.summary.effective_output_tokens == 0
                                                ? 0U
                                                : quote.summary.effective_output_tokens - 1U,
                                            branch_extent(quote.branches.get())));
        request.active_resources = detail::PhysicalResources{
            .device = {.active_lanes     = 1,
                       .state_slots      = 1,
                       .main_kv_pages    = quote.text_kv_page_entitlement,
                       .backend_kv_pages = backend_pool ? quote.backend_kv_page_entitlement : 0U}};
        request.optional_resources = {};

        request.digits = prompt.digits;
        if (ngram_draft_window != 0) { take_ngram_index(request, prompt); }

        std::optional<VisionPrefillPlan> vision;
        if (quote.vision_control_plan) {
            VisionPrefillPlan plan;
            plan.control_plan      = quote.vision_control_plan;
            std::size_t max_merged = 0;
            for (std::size_t index_item = 0; index_item < quote.vision_control_plan->items.size();
                 ++index_item) {
                const qwen3_5::VisionItemControlPlan& item =
                    quote.vision_control_plan->items[index_item];
                if (item.token_end <= reuse) { continue; }
                const std::uint32_t begin =
                    prepare_mtp && item.token_begin != 0 ? item.token_begin - 1 : item.token_begin;
                plan.uses.push_back(VisionUseSpan{
                    .begin               = begin,
                    .end                 = item.token_end,
                    .prepared_item_index = static_cast<std::uint32_t>(index_item),
                });
                max_merged = std::max(max_merged, item.merged_count);
            }
            if (!plan.uses.empty()) {
                plan.max_merged_count = max_merged;
                std::vector<bool> used(prompt.media_payloads.size(), false);
                for (const VisionUseSpan& use : plan.uses) { used[use.prepared_item_index] = true; }
                for (std::size_t item = 0; item < used.size(); ++item) {
                    if (!used[item]) { prompt.media_payloads[item].reset(); }
                }
                const std::uint32_t first_item = plan.uses.front().prepared_item_index;
                auto control                   = std::make_shared<qwen3_5::VisionControl>(
                    qwen3_5::build_vision_control(prompt, *plan.control_plan, first_item));
                for (VisionUseSpan& use : plan.uses) {
                    use.control_index = use.prepared_item_index - first_item;
                }
                plan.control = std::move(control);
                plan.control_plan.reset();
                vision = std::move(plan);
            }
        }
        if (prompt.has_media() && !vision) { prompt.release_all_media_payloads(); }

        // Taps are planned before the prompt moves into the prefill state.
        const std::vector<VisionTokenRange> ranges = vision_ranges(prompt);
        const bool publish = quote.summary.publish_continuation && prompt.identity.reusable;
        std::vector<pc::TapExclusion> exclusions = media_exclusions(ranges);
        std::vector<pc::PlannedTap> taps;
        if (publish && hybrid_->taps().max_new_taps) {
            // A request that resumed from a previous generation's endpoint proves its client
            // echoes generated turns token for token (agent loops, preserved reasoning): its own
            // endpoint will serve the next turn, so the generation opener is not worth the prefill
            // split an exact tap costs. Otherwise the history is re-rendered (for example with
            // reasoning stripped) and the next turn diverges at the opener.
            std::vector<pc::TapHint> hints = prompt.tap_hints.hints;
            if (cached && snapshot.kind == pc::SnapshotKind::Endpoint) {
                std::erase_if(hints, [](const pc::TapHint& hint) {
                    return hint.kind == pc::TapHintKind::GenerationOpener;
                });
            }
            // Only an admitted prompt can vote. Remember the precise cut even
            // when no state slot exists or this pass cannot justify a split.
            if (quote.allow_prefix_reuse && !quote.prompt_logprobs && !quote.branches &&
                !prompt.tap_hints.disposable && hybrid_->taps().max_new_taps) {
                const auto key = [&](std::uint32_t at) {
                    return pc::prefix_lookup_hash(prompt.token_ids, prompt.block_hashes, at, 0);
                };
                const auto value = [&](std::uint32_t at, double votes)
                    -> pc::BranchHistory::Candidate {
                    if (pc::inside_exclusion(at, exclusions)) { return {}; }
                    const auto gap = std::max(pc::kMinimumTapSeparation,
                        static_cast<std::uint32_t>(hybrid_->taps().min_gap_tokens /
                                                   std::max(1.0, votes)));
                    const auto cut = pc::predicted_tap(at, n, reuse, gap);
                    if (!cut || pc::inside_exclusion(cut, exclusions)) { return {}; }
                    const auto io = hybrid_cost_.restore_seconds(hybrid_->host_layout().image_payload);
                    const auto saved = hybrid_cost_.prefill_seconds(reuse, cut - reuse);
                    return {cut, votes * (saved - io) - hybrid_cost_.chunk_seconds - io};
                };
                const auto cut = hybrid_->branches.predict(
                    quote.divergence, reuse, n, key, value, prompt.context_cache.grid);
                if (cut) {
                    hints.push_back({cut, pc::TapHintKind::Structural});
                } else if (quote.divergence > reuse &&
                           quote.divergence - reuse >= pc::kMinimumTapSeparation) {
                    const auto before = pc::preceding_message(hints, quote.divergence, n);
                    if (before && !pc::inside_exclusion(before, exclusions)) {
                        hints.push_back({before, pc::TapHintKind::Automatic});
                    }
                }
            }
            const std::array<std::uint32_t, 1> existing{reuse};
            // A branched read's prompt frontier is a tap position: its branches follow it, and its
            // explicit boundary is what the next read of the same state resumes from.
            const std::uint32_t tap_tokens = quote.branches != nullptr ? n + 1U : n;
            // The extra history image is speculative. When every slot is
            // occupied, leave eviction and transfer waits to the regular plan.
            auto planner = hybrid_->taps();
            if (quote.branches || quote.prompt_logprobs || prompt.tap_hints.disposable ||
                !quote.allow_prefix_reuse) {
                planner.progress_tokens = 0;
                planner.message_spacing.reset();
            }
            if (planner.chunk_tokens && !index.stats().free_device_slots) {
                planner.chunk_tokens = 0;
            }
            taps = pc::plan_taps(tap_tokens, reuse, hints,
                                 reuse != 0 ? std::span<const std::uint32_t>(existing)
                                            : std::span<const std::uint32_t>(),
                                 exclusions, planner);
            if (index.config().shared_limit == 0U) {
                std::erase_if(taps, [](const pc::PlannedTap& tap) { return tap.boundary; });
            }
            if (prompt.tap_hints.disposable) {
                // No request continues a disposable one: past the last boundary its client named,
                // the prompt is its own (a decision read's question), so no snapshot there serves
                // another request, and an exact tap would only cost a prefill pass.
                std::uint32_t named = 0;
                for (const pc::TapHint& hint : hints) {
                    if (hint.kind == pc::TapHintKind::Explicit) {
                        named = std::max(named, hint.position);
                    }
                }
                std::erase_if(taps,
                              [named](const pc::PlannedTap& tap) { return tap.position > named; });
            }
        }
        // Without drafting the drafter stops at the deepest exact tap; a flexible tap lands at a
        // chunk boundary, possibly past it.
        std::optional<std::uint32_t> drafter_frontier;
        if (!quote.drafting) {
            std::erase_if(taps, [](const pc::PlannedTap& tap) {
                return tap.placement != pc::TapPlacement::Exact;
            });
            drafter_frontier = taps.empty() ? reuse : std::max(reuse, taps.back().position);
        }
        const bool disposable = prompt.tap_hints.disposable;
        std::string session_key;
        if (publish && request.publish_continuation && !disposable && !quote.prompt_logprobs) {
            session_key = prompt.context_cache.live_session();
        }
        // For media, keep the prompt's final state when the generation opener
        // is on the same private page. Otherwise a retry replays the opener in
        // a separate pass and can change the state used by the following turn.
        const bool save_retry =
            publish && reuse < n && !disposable && !quote.branches && !quote.prompt_logprobs &&
            quote.drafting && taps.size() < hybrid_->taps().max_new_taps &&
            ((cached && pc::private_retry_tail(reuse, n)) ||
             (prompt.has_media() &&
              std::ranges::any_of(prompt.tap_hints.hints, [n](const pc::TapHint& hint) {
                  return hint.kind == pc::TapHintKind::GenerationOpener &&
                         pc::private_retry_tail(hint.position, n);
              })));
        if (reuse == n && transaction.restore_ticket) {
            // Sampling skips the layer loop that normally waits on these copies.
            hybrid_->order_after_restore(transaction.restore_ticket, compute_streams);
        }
        const std::uint64_t path_hash =
            transaction.path.empty() ? pc::kRootLookupHash : transaction.hashes[full - 1U];
        const std::uint64_t trailing = prompt.trailing_extra;

        RequestControl::Prefill prefill{
            .prompt             = std::move(prompt),
            .vision_plan        = std::move(vision),
            .vision             = nullptr,
            .capture_groups     = {},
            .base               = reuse,
            .cursor             = reuse,
            .prompt_tokens      = n,
            .initial_mtp_extent = initial_mtp_extent,
            .drafter_frontier   = drafter_frontier,
            .elapsed_seconds    = 0.0,
            .prepare_mtp        = prepare_mtp,
            .reuse              = quote.summary.prefix_reuse_path,
            .mtp_bridge =
                !prepare_mtp || reuse == 0 ? MtpBridgeMode::None
                : reuse == n && !quote.branches ? MtpBridgeMode::AfterExactHit
                                                : MtpBridgeMode::BeforeSuffix,
        };
        request.prefill.emplace(std::move(prefill));
        if (request.prefill->vision_plan) {
            if (!workspace_plan.vision) {
                throw std::logic_error("Vision prefill has no startup workspace plan");
            }
            if (parameters.model.cpu_vision()) {
                request.prefill->vision = std::make_unique<execution::VisionPrefillSession>(
                    device, parameters, *workspace_plan.vision, request.prefill->prompt,
                    *request.prefill->vision_plan, vision_handoff_peak_bytes,
                    DeviceSpan{static_cast<std::byte*>(workspace_storage.base()) +
                                   workspace_plan.vision_bridge_offset,
                               workspace_plan.vision_bridge_bytes});
                request.prefill->vision->reuse_embeddings(vision_embeddings);
                // The first item starts encoding on CPU threads while other lanes decode.
                request.prefill->vision->submit_next_item();
            } else if (vision_broker) {
                request.prefill->vision = std::make_unique<execution::VisionPrefillSession>(
                    device, parameters, *workspace_plan.vision, request.prefill->prompt,
                    *request.prefill->vision_plan, vision_handoff_peak_bytes, *vision_broker,
                    vision_results->acquire(),
                    DeviceSpan{static_cast<std::byte*>(workspace_storage.base()) +
                                   workspace_plan.vision_bridge_offset,
                               workspace_plan.vision_bridge_bytes});
                request.prefill->vision->reuse_embeddings(vision_embeddings);
                request.prefill->vision->submit_next_item();
            } else {
                request.prefill->vision = std::make_unique<execution::VisionPrefillSession>(
                    device, parameters,
                    DeviceSpan{workspace_storage.base(), workspace_storage.capacity()},
                    *workspace_plan.vision, request.prefill->prompt, *request.prefill->vision_plan,
                    vision_handoff_peak_bytes);
                request.prefill->vision->reuse_embeddings(vision_embeddings);
            }
        }

        if (is_masked_draft_backend(speculative_backend)) {
            if (!dflash || !io.dflash_decode || (backend_kv_cache() && !sequence.kv->backend)) {
                throw std::logic_error("DFlash prefill state is incomplete");
            }
        }

        // The lane takes over the staged path pins; nothing below throws.
        HybridLaneState& lane_state = hybrid_lanes_[lane];
        // A public slot identifies a session, not a physical state. With
        // an explicit history limit, follow the resumed conversation or
        // pick an unused slot before replacing a cold session.
        auto& destination = hybrid_lane_slots_[lane];
        const bool independent = index.config().private_limit.has_value();
        if (independent || branch_handoff_) {
            std::size_t count = 0;
            auto free = pc::kNoId;
            auto cold = pc::kNoId;
            double lowest = 0;
            for (std::uint32_t slot = 0; slot < hybrid_sessions_.size(); ++slot) {
                const auto& session = hybrid_sessions_[slot];
                const auto ref = session.endpoint();
                if (cached && ref == quote.snapshot &&
                    (!session.sampled() || (reuse < sequence.ledger.size() &&
                                            sequence.ledger[reuse] == *session.sampled()))) {
                    hybrid_sources_[count++] = slot;
                }
                if (!independent || free != pc::kNoId || count) { continue; }
                bool busy = false;
                for (std::uint32_t peer = 0; peer < max_concurrency; ++peer) {
                    if (hybrid_lanes_[peer].active && hybrid_lane_slots_[peer] == slot) {
                        busy = true;
                        break;
                    }
                }
                if (busy) { continue; }
                if (!index.valid(ref)) {
                    free = slot;
                } else {
                    const double score = index.retained_priority(std::span(&ref, 1));
                    if (cold == pc::kNoId || score < lowest) {
                        cold = slot;
                        lowest = score;
                    }
                }
            }
            if (independent) {
                destination = count ? hybrid_sources_[0] : free != pc::kNoId ? free : cold;
            }
            if (branch_handoff_) {
                try { branch_handoff_(destination, std::span(hybrid_sources_).first(count)); }
                catch (...) {}
            }
        }
        hybrid_sessions_[destination] = {};
        lane_state                  = HybridLaneState{};
        lane_state.session_key = std::move(session_key);
        lane_state.session_prompt_tokens = n;
        lane_state.publication_order = quote.publication_order;
        lane_state.save_retry = save_retry;
        lane_state.taps.swap(taps);
        lane_state.exclusions.swap(exclusions);
        lane_state.prompt_extras.swap(transaction.extras);
        lane_state.path.swap(transaction.path);
        lane_state.graft_blocks = graft ? full : 0U;
        lane_state.active                 = true;
        lane_state.publish                = publish;
        lane_state.disposable             = disposable;
        lane_state.path_hash              = path_hash;
        lane_state.trailing_extra         = trailing;
        lane_state.deepest_snapshot       = reuse;
        lane_state.resume_snapshot        = cached ? quote.snapshot : pc::SnapshotRef{};
        lane_state.resume_frontier        = reuse;
        lane_state.last_capture           = reuse;
        lane_state.restore_ticket         = transaction.restore_ticket;
        lane_state.restore_layers_pending = transaction.restore_ticket != 0;

        request.prefill->elapsed_seconds =
            std::chrono::duration<double>(Clock::now() - started).count();
        begin_prefill(request);

        HybridCacheCounters& counters = hybrid_->counters();
        ++counters.admissions;
        if (publish) { index.admitted(); }
        if (graft) { counters.reused_tokens += reuse; }
        if (cached) {
            index.note_hit(quote.snapshot);
            if (context_cache.rolling_retention && publish && !disposable &&
                !quote.branches) {
                lane_state.lineage_heat = index.rolling_heat(quote.snapshot, lane_state.session_key);
            }
            ++counters.snapshot_hits;
            counters.reused_tokens += reuse;
            index.unpin_snapshot(quote.snapshot);
            transaction.snapshot_pinned = false;
            if (transaction.take_idle) {
                hybrid_->take_idle_image(quote.snapshot);
                transaction.take_idle = false;
                if (!index.valid(quote.snapshot)) { lane_state.resume_snapshot = {}; }
            }
        }
        hybrid_trim_owners();
        invalidate_lane(lane);
        advance_resource_revision();
        return StartResult{
            .sequence =
                ContractAccess::make_sequence(this, runtime::LaneId{lane}, lane_epochs[lane]),
        };
    } catch (...) {
        if (continuation_bound) {
            if (transaction.take_idle) { active_sequence(lane).state = {}; }
            clear_lane_best_effort(active_sequence(lane), request);
        }
        invalidate_lane(lane);
        throw;
    }
}

// ---- publication -------------------------------------------------------------------------------

void ProgramImpl::hybrid_publish_blocks(SequenceState& sequence) {
    if (!hybrid_ || sequence.lane >= max_concurrency) { return; }
    HybridLaneState& lane = hybrid_lanes_[sequence.lane];
    if (!lane.active || !lane.publish || !sequence.kv) { return; }
    reap_disk_read();
    hybrid_->poll();
    std::uint32_t frontier = sequence.text_kv_valid;
    // Every enabled pool must hold the whole block. The DFlash2 draft ring is StateImage content,
    // not block content, so it does not bound block publication.
    if (sequence.kv->backend) { frontier = std::min(frontier, backend_kv_valid(sequence)); }
    frontier =
        std::min<std::uint32_t>(frontier, static_cast<std::uint32_t>(sequence.ledger.size()));
    const std::uint32_t full = frontier / kBlock;
    while (lane.path.size() < full) {
        const auto block = static_cast<std::uint32_t>(lane.path.size());
        const std::span<const TokenId> tokens(
            sequence.ledger.data() + static_cast<std::size_t>(block) * kBlock, kBlock);
        const std::uint64_t extra =
            block < lane.prompt_extras.size() ? lane.prompt_extras[block] : lane.trailing_extra;
        const std::uint64_t hash = pc::block_lookup_hash(lane.path_hash, tokens, extra);
        HybridBlockPages pages{.text = text_kv_addresses->logical_page(sequence.kv->text, block)};
        if (sequence.kv->backend) {
            pages.backend = backend_kv_addresses->logical_page(*sequence.kv->backend, block);
        }
        const pc::NodeRef parent      = lane.path.empty() ? pc::NodeRef{} : lane.path.back();
        const pc::InsertResult result = hybrid_->insert_block(parent, hash, tokens, extra, pages);
        lane.path.push_back(result.node);
        // Full graft pages remain owned by their startup slot. A device eviction could
        // never recover them. Hold a single extra pin until the whole index is cleared.
        if (block < lane.graft_blocks && result.device_attached) {
            hybrid_->index().pin_node(result.node);
        }
        lane.path_hash = hash;
    }
    if (!lane.pending.empty()) { hybrid_publish_pending(sequence, false); }
}

std::optional<std::uint32_t> ProgramImpl::hybrid_copy_tail(const HybridBlockPages& source,
                                                           std::uint32_t columns) {
    const bool backend_pool = backend_kv_pages != nullptr;
    if (!hybrid_make_room(1U, backend_pool ? 1U : 0U, false)) { return std::nullopt; }
    std::optional<DeviceKVPageReservation> text_reservation =
        text_kv_pages->physical_pool().reserve(1U);
    std::optional<DeviceKVPageReservation> backend_reservation;
    if (!text_reservation) { return std::nullopt; }
    if (backend_pool) {
        backend_reservation = backend_kv_pages->physical_pool().reserve(1U);
        if (!backend_reservation) { return std::nullopt; }
    }
    HybridBlockPages copy{
        .text = text_kv_pages->materialize_transfer_destination(*text_reservation, columns)};
    if (backend_pool) {
        copy.backend =
            backend_kv_pages->materialize_transfer_destination(*backend_reservation, columns);
    }
    // Each tail owns its bundle, so evicting any cache entry returns exactly one page per pool.
    text_kv_pages->physical_pool().copy_page(text_kv_pages->physical(source.text),
                                             text_kv_pages->physical(copy.text), compute_streams);
    if (backend_pool) {
        backend_kv_pages->physical_pool().copy_page(backend_kv_pages->physical(*source.backend),
                                                    backend_kv_pages->physical(*copy.backend),
                                                    compute_streams);
    }
    return hybrid_->register_tail_copy(copy, columns);
}

pc::SnapshotRef ProgramImpl::hybrid_publish_pending(SequenceState& sequence, bool finishing) {
    pc::SnapshotRef endpoint;
    HybridLaneState& lane         = hybrid_lanes_[sequence.lane];
    pc::PrefixCacheIndex& index   = hybrid_->index();
    HybridCacheCounters& counters = hybrid_->counters();
    const auto drop               = [&](const HybridPendingTap& tap) {
        if (tap.image.valid()) { (void)state_store->release(tap.image); }
        index.release_device_slot(tap.slot);
        ++counters.taps_skipped;
    };
    while (!lane.pending.empty()) {
        const HybridPendingTap tap  = lane.pending.front();
        const std::uint32_t full    = tap.frontier / kBlock;
        const std::uint32_t tail    = tap.frontier % kBlock;
        const bool anchored         = lane.path.size() >= full;
        // The lane's own page holds the tail once its block is published, and a finishing lane's
        // partial page as soon as its tokens are; it is copied before the lane releases it. The
        // published block may name another page: one that a restore is still filling with what
        // this lane computed again.
        const bool tail_written =
            lane.path.size() > full ||
            (finishing && sequence.kv && sequence.text_kv_valid >= tap.frontier &&
             (!sequence.kv->backend ||
              backend_kv_valid(sequence) >= hybrid_backend_frontier(tap.frontier)));
        std::optional<HybridBlockPages> tail_source;
        if (anchored && tail != 0 && tail_written && sequence.kv) {
            tail_source.emplace(
                HybridBlockPages{.text = text_kv_addresses->logical_page(sequence.kv->text, full)});
            if (sequence.kv->backend) {
                tail_source->backend =
                    backend_kv_addresses->logical_page(*sequence.kv->backend, full);
            }
        }
        if (!anchored || (tail != 0 && !tail_source)) {
            if (!finishing) { return endpoint; }
            lane.pending.erase(lane.pending.begin());
            drop(tap);
            continue;
        }
        if (!root_snapshot_allowed(sequence.prefix_identity.lora_key(), full)) {
            lane.pending.erase(lane.pending.begin());
            drop(tap);
            continue;
        }
        lane.pending.erase(lane.pending.begin());
        std::optional<std::uint32_t> tail_id;
        if (tail != 0) {
            try {
                tail_id = hybrid_copy_tail(*tail_source, tail);
            } catch (...) {
                drop(tap);
                throw;
            }
            if (!tail_id) {
                drop(tap);
                continue;
            }
        }
        const pc::NodeRef anchor = full == 0 ? pc::NodeRef{} : lane.path[full - 1U];
        const std::span<const TokenId> tail_tokens(
            sequence.ledger.data() + static_cast<std::size_t>(full) * kBlock, tail);
        // publish_snapshot consumes the staging slot and the tail id on every outcome.
        const pc::PublishResult published = index.publish_snapshot(
            anchor, tap.frontier, tail_tokens, tail_id, tap.slot,
            tap.endpoint   ? pc::SnapshotKind::Endpoint
            : tap.boundary ? pc::SnapshotKind::Boundary
                           : pc::SnapshotKind::Tap,
            lane.lineage_heat, tap.final_hidden);
        if (tap.endpoint) { endpoint = published.snapshot; }
        if (published.created && !context_cache.rolling_retention) { lane.lineage_heat = {}; }
        if (!published.created) {
            // A peer owns the exact same tap. It may serve both sessions,
            // but this lane did not create it or acquire its storage.
            if (published.snapshot.valid()) { lane.matched_tap = published.snapshot; }
            if (tap.image.valid()) { (void)state_store->release(tap.image); }
            ++counters.taps_skipped;
            continue;
        }
        if (tap.image.valid()) {
            hybrid_->attach_image(published.snapshot, tap.image);
        } else if (!hybrid_->write_live_image(published.snapshot, sequence.state.write,
                                               lane.superseded_tap, compute_streams,
                                               device.transfer_stream)) {
            ++counters.taps_skipped;
            continue;
        }
        lane.deepest_snapshot = std::max(lane.deepest_snapshot, tap.frontier);
        ++(tap.endpoint ? counters.endpoints_created : counters.taps_created);
        lane.published.push_back(published.snapshot);
        if (tap.endpoint) {
            // As the endpoint it stands for: it supersedes an endpoint the lane resumed from, and
            // leaves the prompt's own taps to a next turn that renders the reply again.
            hybrid_supersede_resume(lane, tap.frontier, pc::Supersession::Endpoint);
        } else if (!tap.boundary) {
            // A previous tap still pending when this one was captured is superseded here, before
            // the Host write below can take its slabs.
            hybrid_supersede_tap(lane, tap.frontier);
            lane.tap_snapshot = published.snapshot;
            lane.tap_frontier = tap.frontier;
        }
        if (lane.lineage_heat.weight) {
            index.inherit_heat(published.snapshot, lane.lineage_heat);
            if (!context_cache.rolling_retention) { lane.lineage_heat = {}; }
        }
        if (tap.image.valid() && (index.eager_backup() || !hybrid_file_.empty())) {
            (void)hybrid_->start_snapshot_host_write(published.snapshot, lane.superseded_tap,
                                                     compute_streams, device.transfer_stream);
        }
    }
    if (!finishing) { hybrid_trim_owners(); }
    return endpoint;
}

void ProgramImpl::hybrid_capture_tap(SequenceState& sequence, std::uint32_t frontier,
                                     bool boundary, bool final_hidden) {
    HybridLaneState& lane         = hybrid_lanes_[sequence.lane];
    pc::PrefixCacheIndex& index   = hybrid_->index();
    HybridCacheCounters& counters = hybrid_->counters();
    if (sequence.state.fork_pending || frontier == 0 || frontier > sequence.text_kv_valid) {
        ++counters.taps_skipped;
        return;
    }
    hybrid_supersede_resume(lane, frontier, pc::Supersession::Resumed);
    hybrid_supersede_tap(lane, frontier);
    const std::optional<std::uint32_t> slot = hybrid_tap_slot(index.estimate_priority(
        lane.last_capture, frontier, frontier % kBlock != 0, lane.lineage_heat));
    if (!slot) {
        ++counters.taps_skipped;
        return;
    }
    const auto image = context_cache.hybrid.device_snapshot_slots == 0U
                           ? std::nullopt : state_store->reserve_destination();
    if (!image) {
        // With no staging image a tap must complete now. Never queue a
        // mutable state for publication after the next prefill step.
        if (!hybrid_->host_tier() || index.config().host_image_limit == 0U ||
            frontier != sequence.text_kv_valid || sequence.state.read != sequence.state.write ||
            !lane.pending.empty()) {
            index.release_device_slot(*slot);
            ++counters.taps_skipped;
            return;
        }
        try {
            lane.pending.push_back(HybridPendingTap{
                .frontier = frontier, .slot = *slot, .boundary = boundary,
                .final_hidden = final_hidden});
        } catch (...) {
            index.release_device_slot(*slot);
            throw;
        }
        lane.last_capture = frontier;
        hybrid_publish_pending(sequence, true);
        return;
    }
    try {
        state_images->copy_slot(state_store->physical_slot(sequence.state.write),
                                state_store->physical_slot(*image), compute_streams);
        state_store->publish_copied_checkpoint(*image);
        lane.pending.push_back(HybridPendingTap{
            .frontier = frontier, .image = *image, .slot = *slot, .boundary = boundary,
            .final_hidden = final_hidden});
    } catch (...) {
        (void)state_store->release(*image);
        index.release_device_slot(*slot);
        throw;
    }
    lane.last_capture = frontier;
    hybrid_publish_pending(sequence, false);
}

std::optional<HybridPendingTap> ProgramImpl::hybrid_hold_reserve(SequenceState& sequence,
                                                                std::uint32_t frontier) {
    if (!hybrid_ || sequence.lane >= max_concurrency) { return std::nullopt; }
    HybridLaneState& lane = hybrid_lanes_[sequence.lane];
    hybrid_hold_drop(lane);
    // The conditions of an endpoint there (hybrid_finish_lane): nearer the deepest snapshot than
    // a tap's separation, the turn's rest is cheaper to compute again than a snapshot is to keep.
    if (context_cache.hybrid.device_snapshot_slots == 0U ||
        !lane.active || !lane.publish || !requests[sequence.lane].publish_continuation ||
        !sequence.kv || frontier == 0 || pc::inside_exclusion(frontier, lane.exclusions) ||
        frontier < lane.deepest_snapshot + pc::kMinimumTapSeparation ||
        !root_snapshot_allowed(sequence.prefix_identity.lora_key(), frontier / kBlock)) {
        return std::nullopt;
    }
    pc::PrefixCacheIndex& index             = hybrid_->index();
    const auto slot = hybrid_->acquire_slot(
        compute_streams, device.transfer_stream,
        index.estimate_priority(lane.deepest_snapshot, frontier, frontier % kBlock != 0,
                                lane.lineage_heat));
    if (!slot) { return std::nullopt; }
    const std::optional<StateImageHandle> image = state_store->reserve_destination();
    if (!image) {
        index.release_device_slot(*slot);
        return std::nullopt;
    }
    return HybridPendingTap{.frontier = frontier, .image = *image, .slot = *slot, .endpoint = true};
}

void ProgramImpl::hybrid_hold_keep(SequenceState& sequence, const HybridPendingTap& hold) {
    state_store->publish_copied_checkpoint(hold.image);
    hybrid_lanes_[sequence.lane].hold = hold;
}

void ProgramImpl::stop_hold_copy(SequenceState& sequence) {
    // A masked-draft backend's context reaches the frontier with the next round, from features
    // that round replaces: only a context already there is a whole state (after a prompt).
    if ((is_masked_draft_backend(speculative_backend) &&
         sequence.dflash_context_frontier != sequence.execution_frontier) ||
        sequence.state.fork_pending ||
        sequence.state.read != sequence.state.write || !state_store->valid(sequence.state.write) ||
        state_store->role(sequence.state.write) != StateImageRole::ActiveMutable) {
        if (stop_hold_slots_) { stop_hold_release(sequence.lane); }
        return;
    }
    if (!hybrid_ || stop_hold_slots_) {
        const std::optional<std::int32_t> slot =
            stop_hold_slot(sequence, sequence.execution_frontier);
        if (!slot) { return; }
        state_images->copy_slot(state_store->physical_slot(sequence.state.write), *slot,
                                compute_streams);
        stop_hold_keep(sequence, sequence.execution_frontier, sequence.tail_hidden_valid,
                       sequence.dflash_context_frontier);
        return;
    }
    const std::optional<HybridPendingTap> hold =
        hybrid_hold_reserve(sequence, sequence.execution_frontier);
    if (!hold) { return; }
    try {
        state_images->copy_slot(state_store->physical_slot(sequence.state.write),
                                state_store->physical_slot(hold->image), compute_streams);
        hybrid_hold_keep(sequence, *hold);
    } catch (...) {
        (void)state_store->release(hold->image);
        hybrid_->index().release_device_slot(hold->slot);
        throw;
    }
}

std::optional<std::int32_t> ProgramImpl::stop_hold_slot(SequenceState& sequence,
                                                         std::uint32_t frontier) {
    if (sequence.lane >= max_concurrency) { return std::nullopt; }
    stop_holds_[sequence.lane].reset();
    if (stop_hold_slots_ == 0 || !requests[sequence.lane].publish_continuation || !sequence.kv ||
        frontier == 0 || frontier < sequence.execution_frontier) {
        return std::nullopt;
    }
    std::optional<std::uint32_t>& image = stop_hold_images_[sequence.lane];
    if (!image) {
        // Every image is another lane's: this turn keeps no hold.
        if (stop_hold_free_ == 0) { return std::nullopt; }
        image = static_cast<std::uint32_t>(std::countr_zero(stop_hold_free_));
        stop_hold_free_ &= stop_hold_free_ - 1ULL;
    }
    return state_images->slot_count() - static_cast<std::int32_t>(stop_hold_slots_) +
           static_cast<std::int32_t>(*image);
}

void ProgramImpl::stop_hold_release(std::uint32_t lane) noexcept {
    if (lane >= max_concurrency) { return; }
    stop_holds_[lane].reset();
    const std::optional<std::uint32_t> image = std::exchange(stop_hold_images_[lane], std::nullopt);
    if (image) { stop_hold_free_ |= 1ULL << *image; }
}

void ProgramImpl::stop_hold_keep(SequenceState& sequence, std::uint32_t frontier,
                                 bool tail_hidden_valid, std::uint32_t draft_context_frontier) {
    StopHold hold{.frontier               = frontier,
                  .draft_context_frontier = draft_context_frontier,
                  .rebuild_work           = sequence.rebuild_work,
                  .rebuild_tail_begin = sequence.rebuild_tail_begin,
                  .tail_hidden_valid  = tail_hidden_valid};
    runtime_support::advance_segmented_rebuild_work(hold.rebuild_work, hold.rebuild_tail_begin,
                                                    sequence.execution_frontier, frontier,
                                                    prefill_chunk);
    stop_holds_[sequence.lane] = hold;
}

void ProgramImpl::stop_hold_rewind(std::uint32_t lane) {
    if (hybrid_ || lane >= max_concurrency) { return; }
    const std::optional<StopHold> hold = std::exchange(stop_holds_[lane], std::nullopt);
    // The lane's turn ends here: its image goes back once the copy below is queued, ahead of any
    // later writer on the same streams.
    const std::optional<std::uint32_t> image =
        std::exchange(stop_hold_images_[lane], std::nullopt);
    if (image) { stop_hold_free_ |= 1ULL << *image; }
    RequestControl& request = requests[lane];
    if (!hold || !image || request.lifecycle != Lifecycle::Finishable ||
        !request.publish_continuation) {
        return;
    }
    SequenceState& sequence      = active_sequence(lane);
    const std::uint32_t frontier = hold->frontier;
    // The state returns only where every checkpoint of the sequence stays behind it and the
    // image is the sequence's own: anything else keeps the turn as it ended.
    if (!sequence.kv || sequence.state.fork_pending ||
        sequence.state.read != sequence.state.write || !state_store->valid(sequence.state.write) ||
        state_store->role(sequence.state.write) != StateImageRole::ActiveMutable ||
        state_store->checkpoint_references(sequence.state.write) != 0 ||
        frontier >= sequence.execution_frontier || frontier > sequence.text_kv_valid ||
        frontier + 1U > sequence.ledger.size() ||
        (sequence.rewrite_checkpoint.valid && sequence.rewrite_checkpoint.frontier > frontier) ||
        std::any_of(sequence.long_anchors.begin(), sequence.long_anchors.end(),
                    [&](const LongAnchorCheckpoint& anchor) { return anchor.frontier > frontier; }) ||
        (speculative_backend == SpeculativeBackend::Mtp && sequence.mtp_kv_valid < frontier) ||
        (is_masked_draft_backend(speculative_backend) &&
         (hold->draft_context_frontier != frontier ||
          sequence.dflash_context_frontier < frontier))) {
        return;
    }
    state_images->copy_slot(state_images->slot_count() -
                                static_cast<std::int32_t>(stop_hold_slots_) +
                                static_cast<std::int32_t>(*image),
                            state_store->physical_slot(sequence.state.write), compute_streams);
    // The token that began the match stays the ledger's last one, sampled and not read, as after
    // any round.
    requests[sequence.lane].lookup_index.reset();
    sequence.ledger.resize(frontier + 1U);
    sequence.prefix_identity.truncate(frontier + 1U);
    sequence.prefix_digests.truncate(frontier + 1U);
    sequence.execution_frontier = frontier;
    sequence.ledger_frontier    = frontier + 1U;
    sequence.text_kv_valid      = frontier;
    sequence.tail_hidden_valid  = hold->tail_hidden_valid;
    sequence.rebuild_work       = hold->rebuild_work;
    sequence.rebuild_tail_begin = hold->rebuild_tail_begin;
    sequence.mtp_draft_count    = 0;
    sequence.mtp_drafts_pending = false;
    if (speculative_backend == SpeculativeBackend::Mtp) { sequence.mtp_kv_valid = frontier; }
    // The image's draft context ends at the frontier, and the rows of its tokens are the
    // sequence's own up to there.
    if (is_masked_draft_backend(speculative_backend)) {
        sequence.dflash_context_frontier = frontier;
    }
    trim_sequence_kv(sequence, sequence.text_kv_valid, backend_kv_valid(sequence));
    advance_resource_revision();
}

void ProgramImpl::hybrid_hold_drop(HybridLaneState& lane) noexcept {
    if (!lane.hold) { return; }
    (void)state_store->release(lane.hold->image);
    hybrid_->index().release_device_slot(lane.hold->slot);
    lane.hold.reset();
}

void ProgramImpl::hybrid_settle_taps(const SequenceState& sequence, std::uint32_t cursor,
                                     std::uint32_t tokens, std::uint32_t prompt_tokens) {
    if (!hybrid_ || sequence.lane >= max_concurrency) { return; }
    HybridLaneState& lane = hybrid_lanes_[sequence.lane];
    if (!lane.active || !lane.publish) { return; }
    pc::settle_flexible_taps(lane.taps, lane.next_tap,
                             {.origin = cursor, .width = shared_pass_columns}, cursor,
                             cursor + tokens, prompt_tokens, lane.last_capture, lane.exclusions);
}

void ProgramImpl::hybrid_after_prefill_chunk(SequenceState& sequence, std::uint32_t cursor,
                                             std::uint32_t prompt_tokens) {
    if (!hybrid_ || sequence.lane >= max_concurrency) { return; }
    HybridLaneState& lane = hybrid_lanes_[sequence.lane];
    if (!lane.active || !lane.publish || cursor >= prompt_tokens) { return; }
    // The next chunk, or a wide chunk's next piece (settle_flexible_taps), reaches the prompt end,
    // so a flexible tap inside it is realized here.
    const bool final_chunk_next = prompt_tokens - cursor <= shared_pass_columns;
    bool exact                  = false;
    bool flexible               = false;
    bool boundary               = false;
    while (lane.next_tap < lane.taps.size()) {
        const pc::PlannedTap& tap = lane.taps[lane.next_tap];
        if (tap.placement == pc::TapPlacement::Exact) {
            if (tap.position > cursor) { break; }
            exact    = exact || tap.position == cursor;
            boundary = boundary || (tap.position == cursor && tap.boundary);
        } else if (tap.position > cursor && !final_chunk_next) {
            break;
        } else {
            flexible = true;
        }
        ++lane.next_tap;
    }
    if (!exact && !flexible) { return; }
    if (pc::inside_exclusion(cursor, lane.exclusions) || cursor <= lane.last_capture ||
        (!exact && cursor - lane.last_capture < pc::kMinimumTapSeparation)) {
        ++hybrid_->counters().taps_skipped;
        return;
    }
    hybrid_capture_tap(sequence, cursor, boundary);
}

std::optional<std::uint32_t> ProgramImpl::hybrid_tap_slot(double claim) {
    // The snapshots of the step before may hold every slot while they go to Host memory: a few
    // milliseconds, where a tap that finds none is lost or splits its chunk into two passes.
    const auto reserve = [&] {
        return hybrid_->acquire_slot(compute_streams, device.transfer_stream, claim);
    };
    auto slot = reserve();
    while (!slot && hybrid_->await_snapshot_write()) { slot = reserve(); }
    // A free descriptor can represent an active lane. Recycle an idle
    // image with a complete backup before splitting the prompt for a tap.
    auto& index = hybrid_->index();
    if (slot && *context_cache.hybrid.device_snapshot_slots &&
        index.config().device_snapshot_slots > *context_cache.hybrid.device_snapshot_slots &&
        state_store->device_occupied() == state_store->device_capacity()) {
        const auto victim = index.idle_victim();
        if (victim.valid() && index.snapshot(victim).host == pc::CopyState::Resident) {
            index.release_idle_image(victim);
        }
    }
    return slot;
}

std::optional<HybridPendingTap> ProgramImpl::hybrid_in_pass_reserve(SequenceState& sequence,
                                                                   std::uint32_t frontier,
                                                                   bool boundary) {
    if (!hybrid_ || sequence.lane >= max_concurrency) { return std::nullopt; }
    HybridLaneState& lane       = hybrid_lanes_[sequence.lane];
    pc::PrefixCacheIndex& index = hybrid_->index();
    // The conditions hybrid_after_prefill_chunk and hybrid_capture_tap put on an exact tap.
    if (context_cache.hybrid.device_snapshot_slots == 0U ||
        !lane.active || !lane.publish || sequence.state.fork_pending || frontier == 0 ||
        pc::inside_exclusion(frontier, lane.exclusions) || frontier <= lane.last_capture) {
        return std::nullopt;
    }
    const std::optional<std::uint32_t> slot = hybrid_tap_slot(index.estimate_priority(
        lane.last_capture, frontier, frontier % kBlock != 0, lane.lineage_heat));
    if (!slot) { return std::nullopt; }
    const std::optional<StateImageHandle> image = state_store->reserve_destination();
    if (!image) {
        index.release_device_slot(*slot);
        return std::nullopt;
    }
    return HybridPendingTap{
        .frontier = frontier, .image = *image, .slot = *slot, .boundary = boundary};
}

void ProgramImpl::hybrid_in_pass_keep(SequenceState& sequence, const HybridPendingTap& tap) {
    HybridLaneState& lane = hybrid_lanes_[sequence.lane];
    hybrid_supersede_resume(lane, tap.frontier, pc::Supersession::Resumed);
    hybrid_supersede_tap(lane, tap.frontier);
    state_store->publish_copied_checkpoint(tap.image);
    lane.pending.push_back(tap);
    lane.last_capture = tap.frontier;
    hybrid_publish_pending(sequence, false);
}

void ProgramImpl::hybrid_in_pass_release(const HybridPendingTap& tap, bool skipped) noexcept {
    if (tap.image.valid()) { (void)state_store->release(tap.image); }
    hybrid_->index().release_device_slot(tap.slot);
    if (skipped) { ++hybrid_->counters().taps_skipped; }
}

void ProgramImpl::hybrid_supersede_resume(HybridLaneState& lane, std::uint32_t frontier,
                                          pc::Supersession cause) {
    pc::PrefixCacheIndex& index = hybrid_->index();
    // No request continues a disposable one, so the snapshot it resumed from still serves the
    // requests that share it (the other reads of one decision request).
    if (lane.disposable || !lane.resume_snapshot.valid() || frontier <= lane.resume_frontier ||
        !index.valid(lane.resume_snapshot)) {
        return;
    }
    // A short extension can require a new saveable endpoint even though it would
    // not justify a separate tap. Its predecessor still serves a retry or a turn
    // that renders the reply differently. Leave it eligible for ordinary eviction.
    if (context_cache.endpoint_anchors && cause == pc::Supersession::Endpoint &&
        frontier - lane.resume_frontier < pc::kMinimumTapSeparation) { return; }
    const auto carried = index.supersede(lane.resume_snapshot, cause, lane.session_key,
                                         lane.publication_order);
    if (!carried.weight && !index.snapshot(lane.resume_snapshot).superseded) { return; }
    if (carried.weight && (!context_cache.rolling_retention || !lane.lineage_heat.weight)) {
        lane.lineage_heat = carried;
    }
    lane.resume_snapshot = {};
}

void ProgramImpl::hybrid_supersede_tap(HybridLaneState& lane, std::uint32_t frontier) {
    pc::PrefixCacheIndex& index = hybrid_->index();
    if (!lane.tap_snapshot.valid() || frontier <= lane.tap_frontier ||
        !index.valid(lane.tap_snapshot)) {
        return;
    }
    const auto carried = index.supersede(lane.tap_snapshot, pc::Supersession::NextTap);
    if (carried.weight && (!context_cache.rolling_retention || !lane.lineage_heat.weight)) {
        lane.lineage_heat = carried;
    }
    if (index.snapshot(lane.tap_snapshot).superseded) { lane.superseded_tap = lane.tap_snapshot; }
    lane.tap_snapshot = {};
}

std::span<const cudaEvent_t> ProgramImpl::hybrid_take_restore_layers(std::uint32_t lane) {
    if (!hybrid_ || lane >= max_concurrency) { return {}; }
    HybridLaneState& state = hybrid_lanes_[lane];
    if (!std::exchange(state.restore_layers_pending, false)) { return {}; }
    return hybrid_->restore_layer_events(state.restore_ticket);
}

void ProgramImpl::hybrid_release_lane(std::uint32_t lane, AbortResult* aborted) noexcept {
    if (!hybrid_ || lane >= max_concurrency) { return; }
    HybridLaneState& state = hybrid_lanes_[lane];
    try {
        // The state slot the lane returns may still be a destination of its restore (a lane can
        // end before its first prefill pass waits for the copies), so later Device work waits
        // for whatever of the restore is still landing.
        if (state.restore_ticket != 0) {
            hybrid_->order_after_restore(state.restore_ticket, compute_streams);
        }
        pc::PrefixCacheIndex& index = hybrid_->index();
        for (const HybridPendingTap& tap : state.pending) {
            if (tap.image.valid()) { (void)state_store->release(tap.image); }
            index.release_device_slot(tap.slot);
        }
        state.pending.clear();
        hybrid_hold_drop(state);
        if (state.active) {
            index.release_path(state.path);
            state.active = false;
            hybrid_trim_owners();
            try {
                if (!hybrid_file_.empty()) {
                    // A shutdown file exports the host tier, including still-resident paths.
                    hybrid_->start_block_host_writes(state.path, state.superseded_tap,
                                                     index.retained_priority(state.published),
                                                     compute_streams, device.transfer_stream);
                } else if (index.config().host_blocks) {
                    // Cover one more prefill chunk in the tighter pool, not the entire
                    // completed conversation. The transfer stream owns each page until landing.
                    auto available = text_kv_pages->physical_pool().available_pages();
                    if (backend_kv_pages) {
                        available = std::min(available, backend_kv_pages->physical_pool().available_pages());
                    }
                    const auto chunk = 1U + (prefill_chunk - 1U) / kBlock;
                    if (chunk > available) {
                        const auto writes = index.pending_evictions(chunk - available);
                        hybrid_->start_block_host_writes(writes, state.superseded_tap, 0.0,
                                                         compute_streams, device.transfer_stream);
                    }
                }
            } catch (...) {}
            // Host write-through can evict a tap. Check after it settles the
            // victims and before the lane forgets which snapshots it created.
            if (aborted) {
                const auto& prefill = requests[lane].prefill;
                aborted->salvaged = index.kept_progress(state.published, state.resume_frontier,
                                                          prefill ? prefill->prompt_tokens : 0U);
            }
        }
    } catch (...) { std::terminate(); }
    state = HybridLaneState{};
}

bool ProgramImpl::hybrid_finish_lane(SequenceState& sequence, RequestControl& request,
                                     std::uint32_t lane, bool endpoint, AbortResult* aborted) noexcept {
    HybridLaneState& lane_state = hybrid_lanes_[lane];
    bool image_moved            = false;
    pc::SnapshotRef retained;
    if (aborted) { lane_state.session_key.clear(); }
    try {
        if (lane_state.active && lane_state.publish && sequence.kv) {
            hybrid_publish_blocks(sequence);
            // A turn that ends at a stop string resumes where its visible text ends: the state
            // kept when the stop string's match began. The live state has read the tokens the
            // cut removed, so no prompt continues it and it is not published.
            const auto& hold = stop_holds_[lane];
            const bool held = lane_state.stop_cut && hold && stop_hold_images_[lane] &&
                              hold->frontier <= sequence.text_kv_valid;
            if (lane_state.stop_cut && !held) {
                endpoint = false;
                if (lane_state.hold && lane_state.hold->frontier <= sequence.text_kv_valid &&
                    lane_state.hold->frontier >=
                        lane_state.deepest_snapshot + pc::kMinimumTapSeparation) {
                    lane_state.pending.push_back(*lane_state.hold);
                    lane_state.hold.reset();
                }
            }
            retained = hybrid_publish_pending(sequence, true);
            const auto frontier = held ? hold->frontier : sequence.text_kv_valid;
            const auto draft_frontier = held ? hold->draft_context_frontier
                                             : sequence.dflash_context_frontier;
            const std::uint32_t backend_frontier = hybrid_backend_frontier(frontier);
            const bool backend_caught_up =
                (!sequence.kv->backend || backend_kv_valid(sequence) >= backend_frontier) &&
                (!is_masked_draft_backend(speculative_backend) ||
                 draft_frontier == frontier);
            const std::uint32_t anchor_blocks = frontier / kBlock;
            // Moving the endpoint image into the index commits this lane to the strict KV release
            // below, which cannot report failure; a release that would fail keeps the image here
            // so the ordinary strict clear can refuse it and the Engine recovers.
            const bool kv_releasable =
                text_kv_addresses->can_release_after_deactivate(sequence.kv->text) &&
                (!sequence.kv->backend || backend_kv_addresses->can_release_after_deactivate(
                                              *sequence.kv->backend));
            // A nearby shared boundary can leave the cache independently
            // of a private session. Let a short answer compete for its own
            // state under explicit owner limits, at its normal priority.
            const bool keep_endpoint = context_cache.hybrid.session_files ||
                context_cache.hybrid.private_limit || context_cache.hybrid.shared_limit ||
                hybrid_->index().config().device_snapshot_slots >
                    *context_cache.hybrid.device_snapshot_slots;
            if (endpoint && request.publish_continuation && kv_releasable && backend_caught_up &&
                frontier != 0 && !pc::inside_exclusion(frontier, lane_state.exclusions) &&
                root_snapshot_allowed(sequence.prefix_identity.lora_key(), anchor_blocks) &&
                (keep_endpoint || frontier >= lane_state.deepest_snapshot + pc::kMinimumTapSeparation) &&
                frontier <= sequence.ledger.size() && lane_state.path.size() >= anchor_blocks &&
                !sequence.state.fork_pending && sequence.state.read == sequence.state.write &&
                state_store->role(sequence.state.write) == StateImageRole::ActiveMutable) {
                pc::PrefixCacheIndex& index = hybrid_->index();
                // An echoing client's lineage moves past the endpoint it resumed from here, so a
                // slot it needs comes from its own lineage before another conversation's snapshot.
                hybrid_supersede_resume(lane_state, frontier, pc::Supersession::Endpoint);
                // Save even a short reply for file-backed sessions. A lane can
                // also lend its own image without taking a spare from a peer.
                const double claim = context_cache.hybrid.session_files
                    ? std::numeric_limits<double>::infinity()
                    : index.estimate_priority(lane_state.deepest_snapshot, frontier,
                                              frontier % kBlock != 0, lane_state.lineage_heat);
                const auto slot = hybrid_->acquire_slot(compute_streams, device.transfer_stream,
                                                        claim);
                if (slot) {
                    const std::uint32_t tail = frontier % kBlock;
                    std::optional<std::uint32_t> tail_id;
                    try {
                        if (held) {
                            // Reuse the retiring lane's state slot. Keep every KV page
                            // intact, including a full block shared past the visible cut.
                            const auto source = state_images->slot_count() -
                                static_cast<std::int32_t>(stop_hold_slots_) +
                                static_cast<std::int32_t>(*stop_hold_images_[lane]);
                            state_images->copy_slot(source, state_store->physical_slot(
                                sequence.state.write), compute_streams);
                        }
                        if (tail != 0) {
                            // The finishing lane lends the page up to the endpoint.
                            HybridBlockPages pages{.text = text_kv_addresses->logical_page(
                                                       sequence.kv->text, anchor_blocks)};
                            std::uint32_t backend_columns = 0;
                            if (sequence.kv->backend) {
                                pages.backend = backend_kv_addresses->logical_page(
                                    *sequence.kv->backend, anchor_blocks);
                                backend_columns = backend_frontier > anchor_blocks * kBlock
                                                      ? backend_frontier - anchor_blocks * kBlock
                                                      : 0U;
                            }
                            tail_id = hybrid_->register_tail(pages, tail, backend_columns);
                        }
                    } catch (...) {
                        index.release_device_slot(*slot);
                        throw;
                    }
                    const StateImageHandle image = sequence.state.write;
                    state_store->freeze(image);
                    const std::span<const TokenId> tail_tokens(
                        sequence.ledger.data() + static_cast<std::size_t>(anchor_blocks) * kBlock,
                        tail);
                    const pc::NodeRef anchor =
                        anchor_blocks == 0 ? pc::NodeRef{} : lane_state.path[anchor_blocks - 1U];
                    const pc::PublishResult published =
                        index.publish_snapshot(anchor, frontier, tail_tokens, tail_id, *slot,
                                               pc::SnapshotKind::Endpoint, lane_state.lineage_heat);
                    retained = published.snapshot;
                    if (published.snapshot.valid()) {
                        lane_state.deepest_snapshot =
                            std::max(lane_state.deepest_snapshot, frontier);
                    }
                    if (published.created) {
                        hybrid_->attach_image(published.snapshot, image);
                        image_moved    = true;
                        sequence.state = {};
                        ++hybrid_->counters().endpoints_created;
                        lane_state.published.push_back(published.snapshot);
                        // Superseded first, so the Host write below can take its slabs.
                        hybrid_supersede_resume(lane_state, lane_state.deepest_snapshot,
                                                pc::Supersession::Endpoint);
                        if (index.eager_backup() || !hybrid_file_.empty()) {
                            (void)hybrid_->start_snapshot_host_write(
                                published.snapshot, lane_state.superseded_tap, compute_streams,
                                device.transfer_stream);
                        }
                    } else {
                        state_store->thaw(image);
                    }
                }
            }
            hybrid_supersede_resume(lane_state, lane_state.deepest_snapshot,
                                    pc::Supersession::Endpoint);
        }
    } catch (...) {
        // Terminal publication is optional; a failure keeps whatever was published and releases
        // the lane normally.
    }
    // A multi-round stop has executed tokens beyond the retained state.
    // The slot and the named session end before the first removed token.
    auto visible = std::span<const TokenId>(sequence.ledger);
    if (lane_state.stop_cut && hybrid_->index().valid(retained)) {
        const auto cut = hybrid_->index().snapshot(retained).frontier;
        if (cut <= visible.size()) { visible = visible.first(cut); }
    }
    if (!lane_state.session_key.empty()) {
        try {
            auto& index = hybrid_->index();
            const auto target = index.valid(retained) ? retained : lane_state.matched_tap;
            index.publish_session(lane_state.session_key, lane_state.publication_order,
                                  target, lane_state.published, lane_state.path,
                                  visible, lane_state.session_prompt_tokens);
        } catch (const std::bad_alloc&) {
            // Session metadata is optional. The content remains reusable.
        }
    }
    if (retained.valid()) {
        try {
            hybrid_sessions_[hybrid_lane_slots_[lane]].capture(hybrid_->index(), retained, lane_state.published,
                                           visible);
        } catch (...) {
            // A missing observation must not fail the release of a completed request.
            hybrid_sessions_[hybrid_lane_slots_[lane]] = {};
        }
    }
    hybrid_release_lane(lane, aborted);
    if (!image_moved) { return clear_lane_strict(sequence, request); }
    // The endpoint StateImage now belongs to the index; release the rest of the lane. The release
    // was checked before the image moved, so its strict invariants hold here.
    release_active_sequence_kv_strict(sequence);
    retire_continuation_slot(static_cast<std::uint32_t>(&sequence - continuation_states.data()));
    request.retire();
    return true;
}

SlotState ProgramImpl::hybrid_slot_state(std::uint32_t lane) const {
    if (!hybrid_ || lane >= hybrid_sessions_.size()) { return {}; }
    return hybrid_sessions_[lane].state(hybrid_->index());
}

// ---- Device pressure and statistics ------------------------------------------------------------

std::uint32_t ProgramImpl::hybrid_reclaim_device_kv(std::uint32_t main_pages,
                                                    std::uint32_t backend_pages) {
    if (!hybrid_) { return 0; }
    reap_disk_read();
    hybrid_->poll();
    const DeviceKVPagePool& text_pool = text_kv_pages->physical_pool();
    const DeviceKVPagePool* backend_pool =
        backend_kv_pages ? &backend_kv_pages->physical_pool() : nullptr;
    const std::uint32_t text_target = text_pool.available_pages() + main_pages;
    const std::uint32_t backend_target =
        backend_pool != nullptr ? backend_pool->available_pages() + backend_pages : 0U;
    const auto before = text_pool.available_pages();
    (void)hybrid_make_room(text_target, backend_target, false);
    const auto released = text_pool.available_pages() - before;
    if (released != 0) { advance_resource_revision(); }
    return released;
}

HybridPrefixCacheStats ProgramImpl::hybrid_stats() const noexcept {
    HybridPrefixCacheStats out;
    if (!hybrid_) { return out; }
    const pc::PrefixIndexStats index    = hybrid_->index().stats();
    const HybridCacheCounters& counters = hybrid_->counters();
    const pc::PrefixIndexConfig& config = hybrid_->index().config();
    out.nodes                           = index.nodes;
    out.snapshots                       = index.snapshots;
    out.device_resident_blocks          = index.device_resident_blocks;
    out.device_evictable_blocks         = index.device_evictable_blocks;
    out.host_pinned_bytes               = hybrid_->pinned_bytes();
    out.first_kv_read_bytes             = counters.first_kv_read_bytes;
    out.first_state_read_bytes          = counters.first_state_read_bytes;
    out.host_slabs                      = config.host_slabs;
    out.host_free_slabs                 = index.host_free_slabs;
    out.host_state_slots                = index.host_images;
    out.host_kv_slabs                   = index.host_kv_slabs;
    out.host_slab_bytes                 = hybrid_->host_layout().slab_bytes;
    out.free_device_snapshot_slots = std::min({index.free_device_slots,
        *context_cache.hybrid.device_snapshot_slots,
        state_store->device_capacity() - state_store->device_occupied()});
    out.admissions                      = counters.admissions;
    out.snapshot_hits                   = counters.snapshot_hits;
    out.reused_tokens                   = counters.reused_tokens;
    out.blocks_inserted                 = counters.blocks_inserted;
    out.blocks_reattached               = counters.blocks_reattached;
    out.blocks_duplicate                = counters.blocks_duplicate;
    out.taps_created                    = counters.taps_created;
    out.taps_skipped                    = counters.taps_skipped;
    out.endpoints_created               = counters.endpoints_created;
    out.host_image_writes               = counters.host_image_writes;
    out.host_block_writes               = counters.host_block_writes;
    out.host_copies_refused             = counters.host_copies_refused;
    out.host_image_restores             = counters.host_image_restores;
    out.host_block_restores             = counters.host_block_restores;
    out.host_tail_restores              = counters.host_tail_restores;
    out.host_tail_writes                = counters.host_tail_writes;
    const auto& layout                  = hybrid_->host_layout();
    out.host_image_bytes                = layout.image_payload;
    out.host_main_page_bytes            = layout.text_payload;
    out.host_backend_page_bytes         = layout.backend_payload;
    out.evicted_blocks                  = counters.evicted_blocks;
    out.host_snapshot_evictions         = index.host_snapshot_evictions;
    out.host_dead_reclaims              = index.host_dead_reclaims;
    out.unbacked_node_losses            = index.unbacked_node_losses;
    return out;
}

} // namespace ninfer::models::qwen3_5::detail
