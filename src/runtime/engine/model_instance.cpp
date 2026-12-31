#include "runtime/engine/model_instance.h"

#include "core/vmm.h"
#include "core/mapped_host_copy.h"
#include "core/host_memory.h"
#include "artifact/materializer.h"
#include "artifact/formats.h"
#include "calibration/device_calibration.h"
#include "runtime/engine/startup_profile.h"
#include "core/arena.h"
#include "ops/common/device_route.h"
#include "ops/linear/gguf/ggml_bridge.h"
#include "runtime/engine/context_cache/context_cost.h"
#include "runtime/engine/cuda_graph_mode.h"
#include "runtime/engine/device_profile.h"
#include "runtime/engine/diagnostics.h"
#include "runtime/engine/prefill_pacing.h"
#include "artifact/reader.h"
#include "artifact/formats.h"
#include "core/paged_kv_view.h"
#include "core/startup.h"
#include "core/tensor_parallel.h"
#include "core/wddm_budget.h"
#include "models/qwen3_5/frontend/graft.h"
#include "models/qwen3_5/load.h"
#include "ops/linear/fp8/fp8_dispatch.h"
#include "ops/linear/nvfp4/nvfp4_dispatch.h"
#include "models/qwen3_5/execution/expert_runtime.h"
#include "models/qwen3_5/expert_admission.h"
#include "models/qwen3_5/measurement.h"
#include "runtime/engine/host_memory.h"
#include "runtime/engine/pinned_block.h"
#include "runtime/engine/weight_source.h"
#include "runtime/contract/rope_scaling.h"

#include <algorithm>
#include <bit>
#include <limits>
#include <numeric>
#include <cmath>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <system_error>
#include <chrono>
#include <cstdio>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ninfer::runtime {
namespace {
using Clock = std::chrono::steady_clock;

constexpr std::uint32_t kMaximumDecodeRoundsPerPrefill = 4096;

void validate_options(const EngineOptions& options) {
    if (options.artifact_path.empty()) {
        throw std::invalid_argument("Engine artifact_path must not be empty");
    }
    if (options.artifact_path.extension() != ".ninfer") {
        throw std::invalid_argument("NInfer accepts only .ninfer artifacts");
    }
    if (options.max_context == 0) {
        throw std::invalid_argument("Engine max_context must be nonzero");
    }
    switch (options.kv_capacity.mode) {
    case KvCapacityMode::Explicit:
        if (options.kv_capacity.explicit_tokens == 0) {
            throw std::invalid_argument("Engine explicit kv_capacity must be nonzero");
        }
        if (options.kv_capacity.automatic_headroom_bytes != 0) {
            throw std::invalid_argument(
                "Engine explicit kv_capacity must not carry automatic headroom");
        }
        break;
    case KvCapacityMode::Automatic:
        if (options.kv_capacity.explicit_tokens != 0) {
            throw std::invalid_argument(
                "Engine automatic kv_capacity must not carry explicit tokens");
        }
        break;
    default:
        throw std::invalid_argument("Engine kv_capacity mode is invalid");
    }
    if (options.vision_max_merged_tokens != 0 &&
        options.vision_min_merged_tokens > options.vision_max_merged_tokens) {
        throw std::invalid_argument(
            "--vision-min-merged " + std::to_string(options.vision_min_merged_tokens) +
            " exceeds --vision-max-merged " + std::to_string(options.vision_max_merged_tokens));
    }
    if (options.suspend.enabled) {
        if (options.wddm_evictable_budget) {
            throw std::invalid_argument(
                "model suspend cannot be combined with the WDDM evictable budget: the budget "
                "commits the device arenas at startup, and a suspend releases them");
        }
        const std::vector<int> ids =
            options.devices.empty() ? std::vector<int>{options.device} : options.devices;
        for (const int id : ids) {
            if (!vmm::supported(id)) {
                throw std::invalid_argument(
                    "model suspend requires CUDA virtual memory management on device " +
                    std::to_string(id));
            }
        }
    }
    if (options.max_concurrency == 0 || options.max_concurrency > kMaximumConcurrency) {
        throw std::invalid_argument("Engine max_concurrency must be in [1," +
                                    std::to_string(kMaximumConcurrency) + "]");
    }
    if (options.pending_timeout_ms == 0) {
        throw std::invalid_argument("Engine pending timeout must be nonzero");
    }
    const ContextCacheOptions& cache = options.context_cache;
    if (cache.host_cache_auto ? cache.host_cache_budget_bytes.has_value()
                              : cache.host_cache_max_bytes || cache.host_cache_percent) {
        throw std::invalid_argument(
            "an automatic host cache takes no budget, and its cap and percent need it");
    }
    if (cache.host_cache_percent &&
        (*cache.host_cache_percent == 0 || *cache.host_cache_percent > 100)) {
        throw std::invalid_argument("host cache percent must be in [1,100]");
    }
    if (options.decode_rounds_per_prefill > kMaximumDecodeRoundsPerPrefill) {
        throw std::invalid_argument("Engine decode_rounds_per_prefill must be in [0,4096]");
    }
    if (options.peer_prefill_span_chunks > 8) {
        throw std::invalid_argument("Engine peer_prefill_span_chunks must be in [0,8]");
    }
    if (options.prefill_stall_budget_ms > runtime::kMaximumPrefillStallBudgetMs) {
        throw std::invalid_argument("Engine prefill_stall_budget_ms must be in [0,60000]");
    }
    if (options.enable_vision && options.media_live_bytes == 0) {
        throw std::invalid_argument(
            "Engine media_live_bytes must be nonzero when Vision is enabled");
    }
    if (options.cuda_graph_allowance_bytes != 0 && options.cuda_graph_mode == CudaGraphMode::Off) {
        throw std::invalid_argument(
            "Engine cuda_graph_allowance_bytes requires CUDA graphs to be enabled");
    }
    if (options.kv_host_tier.enabled()) {
        // One device's arena; host-memory pages the device reads in place; and pinned host
        // memory that host or disk experts would compete for.
        if (options.devices.size() > 1 || options.tensor_parallel) {
            throw std::invalid_argument("--kv-host-mib runs on one device");
        }
        if (options.expert_residency != ExpertResidency::Device) {
            throw std::invalid_argument("--kv-host-mib requires --expert-residency device");
        }
        if (serialized_copy_queue()) {
            throw std::invalid_argument(
                "--kv-host-mib needs a native Linux driver: Windows and WSL2 charge pinned host "
                "memory to the GPU's shared segment");
        }
    }
    if (options.media_preprocess_threads > 64) {
        throw std::invalid_argument("Engine media_preprocess_threads must be in [0,64]");
    }
    if (!std::isfinite(options.rope_yarn_factor) || options.rope_yarn_factor < 1.0F ||
        options.rope_yarn_factor > 4.0F) {
        throw std::invalid_argument("Engine rope_yarn_factor must be finite and in [1,4]");
    }
    if (!std::isfinite(options.rope_scaling_factor) || options.rope_scaling_factor < 1.0F ||
        options.rope_scaling_factor > 32.0F) {
        throw std::invalid_argument("Engine rope_scaling_factor must be finite and in [1,32]");
    }
    if (options.rope_scaling_factor > 1.0F &&
        (options.rope_yarn || options.rope_yarn_factor > 1.0F)) {
        throw std::invalid_argument(
            "Engine rope_scaling_factor excludes rope_yarn and rope_yarn_factor");
    }
}

// The hybrid index ranks admission sources and values snapshots with the same calibrated
// prefill and Host-to-Device coefficients the Legacy ResourceManager prices materialization with.
// Uncalibrated (zero) terms keep the index's generic defaults.
prefix_cache::CacheCostModel hybrid_cache_cost(const ContextMachineCostModel& model) {
    constexpr double kSecondsPerNs = 1.0e-9;
    constexpr double kQ32          = 4294967296.0;
    prefix_cache::CacheCostModel cost;
    if (model.prefill.chunk_ns != 0) {
        cost.chunk_seconds = static_cast<double>(model.prefill.chunk_ns) * kSecondsPerNs;
    }
    if (model.prefill.token_ns_q32 != 0) {
        cost.token_seconds = static_cast<double>(model.prefill.token_ns_q32) / kQ32 * kSecondsPerNs;
    }
    if (model.prefill.attention_pair_ns_q32 != 0) {
        cost.attention_pair_seconds =
            static_cast<double>(model.prefill.attention_pair_ns_q32) / kQ32 * kSecondsPerNs;
    }
    const ContextTransferCost& d2h =
        model.transfer[static_cast<std::size_t>(ContextTransferDirection::DeviceToHost)];
    if (d2h.ns_per_byte_q32 != 0) {
        cost.d2h_bytes_per_second =
            1.0 / (static_cast<double>(d2h.ns_per_byte_q32) / kQ32 * kSecondsPerNs);
    }
    if (d2h.batch_ns != 0) {
        cost.write_batch_seconds = static_cast<double>(d2h.batch_ns) * kSecondsPerNs;
    }
    const ContextTransferCost& h2d =
        model.transfer[static_cast<std::size_t>(ContextTransferDirection::HostToDevice)];
    if (h2d.ns_per_byte_q32 != 0) {
        cost.h2d_bytes_per_second =
            1.0 / (static_cast<double>(h2d.ns_per_byte_q32) / kQ32 * kSecondsPerNs);
    }
    if (h2d.batch_ns != 0) {
        cost.transfer_batch_seconds = static_cast<double>(h2d.batch_ns) * kSecondsPerNs;
    }
    return cost;
}

// The LoRA adapters a request runs are part of its prompt's cache keys; the control vectors every
// request runs are not, so what a persisted cache holds depends on them: their digest in hex, or
// empty without control vectors.
std::string control_vectors_digest(const models::qwen3_5::Steering* steering) {
    if (steering == nullptr || steering->layer_vectors.empty()) { return {}; }
    std::string out;
    for (const std::uint8_t byte : steering->control_digest) {
        char hex[3];
        std::snprintf(hex, sizeof(hex), "%02x", static_cast<unsigned>(byte));
        out += hex;
    }
    return out;
}

std::shared_ptr<const models::qwen3_5::Steering>
load_engine_steering(const EngineOptions& options, const models::qwen3_5::TextConfig& text) {
    // A loop adapter's visits have no steering sites or graft states of their own yet.
    if (text.loop && (!options.lora_adapters.empty() || !options.control_vectors.empty() ||
                      !options.grafts.empty())) {
        throw std::invalid_argument(
            "a model with a loop adapter runs without --lora, control vectors or grafts");
    }
    if (options.lora_adapters.empty() && options.control_vectors.empty()) { return nullptr; }
    return std::make_shared<const models::qwen3_5::Steering>(models::qwen3_5::load_steering(
        options.lora_adapters, options.control_vectors, options.control_vector_layers, text));
}

// Everything the bytes of a persisted hybrid Host tier depend on besides its geometry (which the
// file records itself): the exact artifact, its execution signature, the KV and speculative
// formats, RoPE scaling, the control vectors, --kv-recall and the product binary's build identity.
// Any difference makes the saved state meaningless, so the file is ignored.
std::string hybrid_cache_fingerprint(const EngineOptions& options, const std::string& signature,
                                     const std::string& control_vectors,
                                     const RopeScalingSummary& rope) {
    const auto bits = [](float x) { return std::to_string(std::bit_cast<std::uint32_t>(x)); };
    std::error_code error;
    const auto size = std::filesystem::file_size(options.artifact_path, error);
    const auto time = std::filesystem::last_write_time(options.artifact_path, error);
    std::string out = "artifact=" + std::filesystem::absolute(options.artifact_path).string();
    out += ";size=" + std::to_string(error ? 0U : size);
    out += ";mtime=" +
           std::to_string(error ? 0LL : static_cast<long long>(time.time_since_epoch().count()));
    out += ";signature=" + signature;
    out += ";kv=" + std::to_string(static_cast<int>(options.kv_cache));
    out += ";speculative=" + std::to_string(static_cast<int>(options.speculative.backend));
    out += ";rope=" + std::to_string(static_cast<int>(rope.type)) + "," +
           bits(rope.factor) + "@" + std::to_string(rope.native_context);
    out += ";build=" + options.context_cache.hybrid.persistent_identity;
    if (!control_vectors.empty()) { out += ";control=" + control_vectors; }
    if (options.kv_recall.enabled()) {
        out += ";recall=" + std::to_string(options.kv_recall.tokens);
    }
    if (!options.loop_depth.adapter.empty()) {
        const auto& adapter     = options.loop_depth.adapter;
        const auto adapter_size = std::filesystem::file_size(adapter, error);
        const auto adapter_time = std::filesystem::last_write_time(adapter, error);
        out += ";loop_adapter=" + std::filesystem::absolute(adapter).string() + "," +
               std::to_string(error ? 0U : adapter_size) + "," +
               std::to_string(
                   error ? 0LL : static_cast<long long>(adapter_time.time_since_epoch().count()));
    }
    if (!options.loop_depth.defaulted()) {
        out += ";loop=" + std::to_string(options.loop_depth.passes) + "," +
               (options.loop_depth.cd_omega ? bits(*options.loop_depth.cd_omega)
                                            : std::string("auto")) +
               "," + std::to_string(static_cast<int>(options.loop_depth.cd_reference)) + "," +
               std::to_string(static_cast<int>(options.loop_depth.cd_mode)) + "," +
               (options.loop_depth.halt_threshold
                    ? bits(*options.loop_depth.halt_threshold)
                    : std::string("auto")) +
               (options.loop_depth.early_exit ? ",exit" : "") +
               (options.loop_depth.scope == LoopScope::Thinking ? ",think" : "");
    }
    return out;
}

std::size_t current_free_device_bytes() {
    std::size_t free_bytes  = 0;
    std::size_t total_bytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    return free_bytes;
}

// What an explicit KV capacity leaves free on every device. CUDA loads a kernel on its first launch
// (lazy module loading), and a request can reach kernels the startup graphs never launched, such
// as the prompt tail's widths; with every byte planned that load fails. An RTX 3090 serving
// Bonsai 2.5 PTQ1_0 at 1,036,288 tokens of rk4v4 started with 1.06 MiB free and stopped at the end
// of its first prompt (cudaFuncSetAttribute: out of memory). Automatic capacity keeps its larger
// headroom instead.
constexpr std::size_t kExplicitKernelReserve = std::size_t(64) << 20;

std::size_t kernel_reserve(const EngineOptions& options) {
    return options.kv_capacity.mode == KvCapacityMode::Explicit ? kExplicitKernelReserve : 0;
}

// Free memory on each rank's device, in rank order, less `reserve` on each physical device. Ranks
// that share a physical device (a test mode that exercises the multi-stage path on one card) split
// what is free between them, since each one's budget is spent from the same memory. Under the WDDM
// evictable budget the primary device may also count what other processes hold beyond the desktop
// floor: all of it but the resident weights.
std::vector<std::size_t> free_bytes_by_rank(const DeviceContext& device, std::size_t reserve,
                                            bool evictable_budget      = false,
                                            std::size_t resident_bytes = 0) {
    std::vector<std::size_t> out;
    for (std::size_t rank = 0; rank < device.size(); ++rank) {
        std::size_t sharing = 0;
        for (std::size_t other = 0; other < device.size(); ++other) {
            if (device.same_physical_device(rank, other)) { ++sharing; }
        }
        DeviceBinding bind(device.rank(rank).device);
        std::size_t free_bytes = current_free_device_bytes();
        if (evictable_budget && rank == 0) {
            constexpr std::size_t kDesktopFloor = 512ULL << 20;
            std::size_t free_now                = 0;
            std::size_t total                   = 0;
            CUDA_CHECK(cudaMemGetInfo(&free_now, &total));
            if (total > resident_bytes + kDesktopFloor) {
                free_bytes = std::max(free_bytes, total - resident_bytes - kDesktopFloor);
            }
        }
        out.push_back((free_bytes - std::min(free_bytes, reserve)) / sharing);
    }
    return out;
}

// Disk-tier pages are keyed by token digests, which say nothing about the weights that produced
// them: each artifact, each set of control vectors run with it, each DSpine drafter beside it
// (whose ring every StateImage holds) and each --kv-recall gets its own directory so one model can
// never restore another's KV or drafter state.
EngineOptions artifact_scoped_disk_tier(const EngineOptions& options,
                                        const artifact::ArtifactId& artifact,
                                        const std::string& control_vectors,
                                        const std::string& drafter) {
    EngineOptions scoped = options;
    if (scoped.context_cache.disk_kv_path.empty()) { return scoped; }
    std::string name = "artifact_";
    for (const std::byte byte : artifact) {
        char hex[3];
        std::snprintf(hex, sizeof(hex), "%02x", static_cast<unsigned>(byte));
        name += hex;
    }
    if (!control_vectors.empty()) { name += "_control_" + control_vectors; }
    if (!drafter.empty()) { name += "_dspine_" + drafter; }
    if (options.kv_recall.enabled()) {
        name += "_recall_" + std::to_string(options.kv_recall.tokens);
    }
    scoped.context_cache.disk_kv_path /= name;
    return scoped;
}

// Past this many requests a request's Device KV lease is by default a bounded window of its output
// (ContextCacheOptions::kv_lease_growth), and a prefill step beside generating requests is cut to
// about one decode round (EngineOptions::prefill_stall_round_budget).
constexpr std::uint32_t kLeaseGrowthDefaultConcurrency = 8;

// The options of `options` at `concurrency` requests: the counts its normalization derived from
// the request count follow it (the hybrid cache's lanes and its default snapshot slots, and a
// default KV lease). The catalog keeps the capacities it was normalized with, which cover fewer
// requests too.
void adopt_concurrency(EngineOptions& options, std::uint32_t concurrency) {
    options.max_concurrency    = concurrency;
    ContextCacheOptions& cache = options.context_cache;
    if (cache.enabled && !cache.kv_lease_growth) {
        cache.kv_lease_growth = concurrency > kLeaseGrowthDefaultConcurrency;
    }
    if (!options.prefill_stall_round_budget) {
        options.prefill_stall_round_budget =
            options.prefill_stall_budget_ms == 0 && concurrency > kLeaseGrowthDefaultConcurrency;
    }
    if (!cache.enabled || cache.mode == ContextCacheMode::Hybrid) {
        cache.max_private_continuations = concurrency;
    }
    if (cache.enabled && cache.mode == ContextCacheMode::Hybrid &&
        cache.hybrid.fit_device_snapshot_slots) {
        cache.hybrid.device_snapshot_slots = std::min(concurrency, kDefaultCheckpointImages) + 2U;
        cache.device_state_slots = *cache.hybrid.device_snapshot_slots + cache.max_shared_prefixes.value_or(0U);
    }
}

} // namespace

EngineOptions normalize_engine_options(EngineOptions options) {
    switch (options.purpose) {
    case EnginePurpose::Generation:
        break;
    case EnginePurpose::CausalScoring:
        if (!options.grafts.empty()) {
            throw std::invalid_argument("a CausalScoring Engine takes no prompt grafts");
        }
        options.max_concurrency      = 1;
        options.max_concurrency_auto = false;
        options.max_pending_requests = 1;
        options.prefill_chunk        = 1024;
        options.kv_capacity          = KvCapacityPolicy::explicit_capacity(options.max_context);
        options.speculative          = {};
        options.enable_vision        = false;
        options.cuda_graph_mode      = CudaGraphMode::Off;
        // No context cache; the families that keep whole state images read the sharing choice
        // at startup, so it stays resolved.
        options.context_cache                    = ContextCacheOptions{.enabled = false};
        options.context_cache.host_cache_sharing = false;
        break;
    default:
        throw std::invalid_argument("Engine purpose is invalid");
    }
    if (options.max_concurrency == 0 || options.max_concurrency > kMaximumConcurrency) {
        throw std::invalid_argument("Engine max_concurrency must be in [1," +
                                    std::to_string(kMaximumConcurrency) + "]");
    }
    // An automatic count with a block drafter looks no further than a speculative round's rows;
    // MTP runs ordinary rounds past them.
    if (options.max_concurrency_auto && options.speculative.backend != SpeculativeBackend::None &&
        options.speculative.backend != SpeculativeBackend::Mtp) {
        options.max_concurrency = std::min(options.max_concurrency, kMaximumSpeculativeRows);
    }
    ContextCacheOptions& cache = options.context_cache;
    if (options.speculative.ngram_archive_bytes != 0 &&
        options.speculative.ngram_draft_tokens == 0) {
        throw std::invalid_argument(
            "the cross-request ngram archive requires ngram drafting; enable --ngram-draft-tokens");
    }
    if (options.speculative.ngram_archive_bytes != 0 &&
        (options.speculative.ngram_session_bytes < (1ULL << 20) ||
         options.speculative.ngram_session_bytes > options.speculative.ngram_archive_bytes)) {
        throw std::invalid_argument("ngram session capacity must be between 1 MiB and the total "
                                    "archive capacity");
    }
    // The GDN conv-record workspace admits at most 16 verification columns once a batch holds
    // more than one request.
    if (options.speculative.ngram_draft_tokens > 15 && options.max_concurrency != 1) {
        throw std::invalid_argument("ngram draft widths above 15 require engine concurrency one");
    }
    const std::uint32_t concurrency = options.max_concurrency;
    // An automatic count resolves its default lease with the count (adopt_concurrency).
    if (cache.enabled && !options.max_concurrency_auto) {
        cache.kv_lease_growth =
            cache.kv_lease_growth.value_or(concurrency > kLeaseGrowthDefaultConcurrency);
    }
    if (!options.max_concurrency_auto) {
        options.prefill_stall_round_budget = options.prefill_stall_round_budget.value_or(
            options.prefill_stall_budget_ms == 0 && concurrency > kLeaseGrowthDefaultConcurrency);
    }
    // Injected grafts stay resident for the life of the Engine, each in a StateImage and a
    // shared-prefix slot of its own, so the pools grow by that many beyond what requests use.
    const std::uint32_t direct_grafts = models::qwen3_5::count_direct_grafts(options.grafts);
    if (options.lora_adapters.size() > kMaximumLoraAdapters) {
        throw std::invalid_argument("at most " + std::to_string(kMaximumLoraAdapters) +
                                    " LoRA adapters can be loaded");
    }
    // A direct graft's stored KV was computed by the unedited model, and a request's adapter
    // scales are part of the prefix identity it would resume from.
    const bool edits_residual =
        !options.lora_adapters.empty() || !options.control_vectors.empty();
    if (direct_grafts != 0 && edits_residual) {
        throw std::invalid_argument(
            "direct grafts cannot be loaded with LoRA adapters or control vectors");
    }
    if (options.control_vector_layers && options.control_vectors.empty()) {
        throw std::invalid_argument("a control vector layer range needs a control vector");
    }
    if (!cache.enabled && direct_grafts != 0) {
        throw std::invalid_argument(
            "direct grafts are held in the context cache, which is disabled");
    }
    if (cache.enabled && cache.progress_anchor_tokens.value_or(0U) != 0 &&
        *cache.progress_anchor_tokens < kMinimumProgressAnchorTokens) {
        throw std::invalid_argument("context cache progress anchors need a stride of at least " +
                                    std::to_string(kMinimumProgressAnchorTokens) + " tokens");
    }

    if (cache.enabled) {
        if (cache.mode != ContextCacheMode::Legacy && !cache.host_limits &&
            !cache.host_cache_budget_bytes && !cache.host_cache_auto &&
            (cache.host_state_slots != kDefaultHostStateSlots ||
             cache.host_kv_capacity_bytes != kDefaultHostKvCapacityBytes)) {
            cache.host_limits = ContextCacheOptions::HostLimits{
                cache.host_state_slots != kDefaultHostStateSlots
                    ? std::optional{cache.host_state_slots} : std::nullopt,
                cache.host_kv_capacity_bytes};
        }
        if (auto& limits = cache.host_limits) {
            if (cache.host_cache_auto || cache.host_cache_budget_bytes) {
                throw std::invalid_argument("separate Host limits conflict with a shared budget");
            }
            limits->pinned_bytes.reset();
            cache.host_kv_capacity_bytes = limits->kv_bytes;
            if (cache.mode != ContextCacheMode::Images) {
                limits->images = limits->images.value_or(kDefaultHostStateSlots);
                cache.host_state_slots = *limits->images;
            }
        }
    }
    // Resolve shared history controls without allocating a catalog. In the
    // image stores an omitted limit lets each image pay for its own pages.
    if (cache.enabled && cache.mode != ContextCacheMode::Legacy) {
        cache.progress_anchor_tokens = cache.progress_anchor_tokens.value_or(0U);
        if (cache.max_long_anchors_per_continuation == 0U) {
            cache.endpoint_anchors = false;
            cache.progress_anchor_tokens = 0;
        }
    }
    if (cache.enabled && cache.mode == ContextCacheMode::Hybrid) {
        if (cache.max_private_continuations && *cache.max_private_continuations < concurrency) {
            throw std::invalid_argument(
                "context cache max_private_continuations must cover every active request");
        }
        cache.hybrid.private_limit = cache.max_private_continuations;
        cache.hybrid.shared_limit  = cache.max_shared_prefixes;
        if (cache.device_state_slots) {
            if (cache.hybrid.device_snapshot_slots) {
                throw std::invalid_argument("set the device checkpoint capacity only once");
            }
            if (std::uint64_t{*cache.device_state_slots} + concurrency + direct_grafts >
                std::numeric_limits<std::int32_t>::max()) {
                throw std::invalid_argument("context cache device state count exceeds int32");
            }
            cache.hybrid.device_snapshot_slots = cache.device_state_slots;
        }
        // One pinned Host slab pool serves blocks and snapshots alike; its size is the only
        // capacity a deployment has to choose (docs/maintainer/hybrid-prefix-cache-spec.md §5.4).
        // An automatic budget is sized once the weights are loaded, and holds a Host tier.
        if (!cache.host_cache_auto && !cache.host_limits) {
            cache.host_cache_budget_bytes =
                cache.host_cache_budget_bytes.value_or(kDefaultHybridHostCacheBytes);
        }
        const bool host_tier = cache.host_limits ? cache.host_limits->images != 0
            : cache.host_cache_auto || *cache.host_cache_budget_bytes != 0;
        HybridPrefixCacheOptions& hybrid = cache.hybrid;
        // One resident snapshot per request lane, up to kDefaultCheckpointImages lanes, keeps
        // every live conversation's latest endpoint restorable without PCIe traffic; one more slot
        // stages taps and endpoints while their Host copies are written, and one more keeps a
        // shared prefix or another conversation's snapshot. A Host tier smaller than the
        // conversations it serves cannot stand in for that slot: its images would take the slabs
        // their blocks need. Past kDefaultCheckpointImages lanes more snapshots would take the
        // memory the requests' own states need, and the Host tier keeps the other conversations.
        // The default yields to a KV capacity that would not fit beside it (kv_capacity.cpp).
        hybrid.fit_device_snapshot_slots =
            hybrid.fit_device_snapshot_slots || !hybrid.device_snapshot_slots.has_value();
        hybrid.device_snapshot_slots = hybrid.device_snapshot_slots.value_or(
            std::min(concurrency, kDefaultCheckpointImages) + 2U);
        // Taps without a Host tier would evict other conversations' resident snapshots.
        hybrid.max_new_taps = hybrid.max_new_taps.value_or(host_tier ? 8U : 2U);
        // Ladder taps are realized on prefill chunk boundaries, so the ladder never refines below
        // the chunk: coarser ladders only waste snapshots on taps that share one boundary.
        const std::uint32_t chunk = std::max<std::uint32_t>(options.prefill_chunk, 64U);
        hybrid.tap_ladder_tokens =
            hybrid.tap_ladder_tokens.value_or(std::max<std::uint32_t>(4096U, 2U * chunk));
        hybrid.tap_min_gap_tokens =
            hybrid.tap_min_gap_tokens.value_or(std::max<std::uint32_t>(1024U, chunk));
        if (!cache.device_state_slots &&
            (*hybrid.device_snapshot_slots == 0 || *hybrid.device_snapshot_slots > 64)) {
            throw std::invalid_argument("hybrid device snapshot slots must be in [1,64]");
        }
        if (*hybrid.max_new_taps > 64) {
            throw std::invalid_argument("hybrid taps per request must be at most 64");
        }
        if (*hybrid.tap_ladder_tokens < 64 || *hybrid.tap_min_gap_tokens < 64) {
            throw std::invalid_argument(
                "hybrid tap ladder and minimum gap must be at least 64 tokens");
        }
        // The hybrid tree keeps no catalog of owners: every lane holds one active continuation
        // and retained context lives in the Program's prefix index. The Legacy Host pools are
        // replaced by the hybrid slab pool.
        cache.device_state_slots                = *hybrid.device_snapshot_slots + direct_grafts;
        cache.max_cache_markers_per_request     = cache.max_cache_markers_per_request.value_or(4U);
        cache.max_private_continuations         = concurrency;
        cache.max_shared_prefixes               = direct_grafts;
        cache.host_state_slots                  = 0;
        cache.host_kv_capacity_bytes            = 0;
        return options;
    }
    if (!cache.enabled) {
        // Uncached generation uses the same lane and lease transactions as a cache miss.
        // It has no snapshot capacity and cannot publish a continuation.
        if (options.purpose == EnginePurpose::Generation) {
            cache.mode                          = ContextCacheMode::Hybrid;
            cache.hybrid.device_snapshot_slots = 0;
            cache.hybrid.max_new_taps           = 0;
            cache.hybrid.tap_ladder_tokens      = 0;
            cache.hybrid.tap_min_gap_tokens     = 0;
        }
        if ((cache.device_state_slots && *cache.device_state_slots != 0) ||
            (cache.max_private_continuations && *cache.max_private_continuations != concurrency) ||
            (cache.max_shared_prefixes && *cache.max_shared_prefixes != 0) ||
            (cache.max_long_anchors_per_continuation &&
             *cache.max_long_anchors_per_continuation != 0) ||
            cache.host_limits || cache.host_cache_budget_bytes || cache.host_cache_auto) {
            throw std::invalid_argument("disabled context cache accepts only root-only capacities");
        }
        cache.device_state_slots                = 0;
        cache.host_state_slots                  = 0;
        cache.host_kv_capacity_bytes            = 0;
        cache.max_private_continuations         = concurrency;
        cache.max_shared_prefixes               = direct_grafts;
        cache.max_long_anchors_per_continuation = 0;
        cache.max_cache_markers_per_request     = cache.max_cache_markers_per_request.value_or(4U);
        // Without a catalog no continuation is ever evicted or restored.
        cache.disk_kv_path.clear();
        cache.disk_kv_restore       = false;
        cache.disk_kv_directstorage = false;
        cache.rolling_retention            = false;
        cache.release_diverged_checkpoints = false;
        cache.thorough_admission_search    = false;
        cache.recency_eviction             = false;
        cache.value_aware_demote           = false;
        cache.kv_lease_growth              = false;
        cache.endpoint_anchors             = false;
        cache.progress_anchor_tokens       = 0;
        return options;
    }

    // Checkpoint images grow with the request count up to kDefaultCheckpointImages.
    cache.device_state_slots =
        cache.device_state_slots.value_or(std::min(concurrency, kDefaultCheckpointImages)) +
        direct_grafts;
    const std::uint64_t default_private = 2ULL * concurrency;
    cache.max_private_continuations =
        cache.max_private_continuations.value_or(static_cast<std::uint32_t>(default_private));
    cache.max_shared_prefixes = cache.max_shared_prefixes.value_or(std::max(
        concurrency, static_cast<std::uint32_t>(kMaximumPreparedPromptCacheCandidatesPerRequest))) +
                                direct_grafts;
    // Keep an omitted count distinct from a required inventory until the
    // planner knows how many complete state images the host budget can hold.
    if (cache.mode == ContextCacheMode::Legacy && !cache.host_cache_budget_bytes &&
        !cache.host_cache_auto && !cache.max_long_anchors_per_continuation) {
        cache.max_long_anchors_per_continuation = ContextCacheOptions::kDefaultLongAnchors;
    }
    cache.max_cache_markers_per_request     = cache.max_cache_markers_per_request.value_or(4U);
    cache.progress_anchor_tokens = cache.progress_anchor_tokens.value_or(16384U);
    // Endpoint and progress anchors are long anchors: without long-anchor capacity they have
    // nowhere to stay.
    if (cache.max_long_anchors_per_continuation == 0U) {
        cache.endpoint_anchors       = false;
        cache.progress_anchor_tokens = 0;
    }
    if (*cache.max_private_continuations < concurrency) {
        throw std::invalid_argument(
            "context cache max_private_continuations must cover every active request");
    }
    const std::uint64_t total_device_state_slots =
        static_cast<std::uint64_t>(concurrency) + *cache.device_state_slots;
    if (total_device_state_slots > std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("context cache Device state capacity exceeds uint32");
    }
    const std::uint64_t address_spaces =
        static_cast<std::uint64_t>(*cache.max_private_continuations) + *cache.max_shared_prefixes;
    if (address_spaces > std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("context cache address-space capacity exceeds uint32");
    }
    if (cache.max_long_anchors_per_continuation.value_or(0) != 0 &&
        *cache.max_private_continuations >
            std::numeric_limits<std::size_t>::max() / *cache.max_long_anchors_per_continuation) {
        throw std::overflow_error("context cache long-anchor capacity exceeds size_t");
    }
    return options;
}

ModelInstance::ModelInstance(std::unique_ptr<models::qwen3_5::Model> source,
                             const EngineOptions& options)
    : model(std::move(source)), parameters(*model),
      steering(load_engine_steering(options, model->config().text)),
      frontend(models::qwen3_5::make_frontend(
          model->resources(),
          {.chat_template_path       = options.chat_template_path,
           .diagnostics              = &options.diagnostic_observer,
           .architecture             = model->config().text.architecture,
           .vision_enabled           = options.enable_vision,
           .max_context              = options.max_context,
           .media_cache_bytes        = options.media_cache_bytes,
           .media_live_bytes         = options.media_live_bytes,
           .media_preprocess_threads = options.media_preprocess_threads,
           .vision_max_merged_tokens = options.vision_max_merged_tokens,
           .vision_min_merged_tokens = options.vision_min_merged_tokens,
           .thinking_budget_message  = options.thinking_budget_message,
           .ngram_sources_enabled    = options.speculative.ngram_draft_tokens != 0,
           .ngram_archive_enabled    = options.speculative.ngram_archive_bytes != 0,
           .message_anchor_limit = options.context_cache.mode == ContextCacheMode::Legacy
                                       ? options.context_cache.max_long_anchors_per_continuation
                                             .value_or(ContextCacheOptions::kDefaultLongAnchors)
                                       : 0U,
           .long_anchor_min_spacing_tokens = options.context_cache.long_anchor_min_spacing_tokens.value_or(0U),
           .progress_anchor_tokens = options.context_cache.mode == ContextCacheMode::Legacy
                                         ? options.context_cache.progress_anchor_tokens.value_or(0U)
                                         : 0U,
           .grafts = models::qwen3_5::load_prompt_grafts(options.grafts, model->config().text),
           .steering = steering,
           .loop_cd  = model->config().text.loop && model->config().text.loop->passes > 1 &&
                      model->config().text.loop->cd_omega != 0})),
      capacity(options.max_context) {}

ModelInstance::~ModelInstance() = default;

void ModelInstance::inject_pinned_grafts() {
    for (const auto& graft : frontend.grafts()) {
        if (graft.kind != models::qwen3_5::GraftKind::PrefillKV) { program->inject_graft(graft); }
    }
}

namespace {

// Inspect the existing directory without materializing weights or reading payloads.
calibration::StartupWork startup_work(
    const EngineOptions& options, const artifact::Directory& dir, bool causal_cache,
    std::span<const models::qwen3_5::BoundWeight> bound,
    std::span<const models::qwen3_5::TensorShare> shares, const DeviceContext& device,
    std::size_t rank) {
    calibration::StartupWork work;
    work.chunk = options.prefill_chunk ? static_cast<int>(std::min(options.prefill_chunk, 4096U)) : 2048;
    if (causal_cache) {
        const auto& text = dir.component("text").config;
        const auto dim = [&](const char* name) {
            const auto field = text.find(name);
            if (field == text.end() || !field->is_number_unsigned()) { return 0; }
            const auto value = field->get<std::uint64_t>();
            return value <= INT32_MAX ? static_cast<int>(value) : 0;
        };
        if (dim("head_dim") == 256) {
            work.storage = options.kv_cache;
            work.query_heads = dim("num_attention_heads");
            work.kv_heads = dim("num_key_value_heads");
            if (rank < shares.size() && work.kv_heads > 0) {
                const auto group = work.query_heads / work.kv_heads;
                work.kv_heads = static_cast<int>(shares[rank].kv_head_end - shares[rank].kv_head_begin);
                work.query_heads = group * work.kv_heads;
            }
        }
    }
    const auto add = [&](std::string_view format, const auto& shape, bool a8) {
        if (shape.size() != 2 || shape[0] > INT32_MAX || shape[1] > INT32_MAX) { return; }
        const int n = static_cast<int>(shape[0]), k = static_cast<int>(shape[1]);
        if (format == "nvfp4" && n >= 128 && n <= 40960 && k >= 256 && k <= 32768 &&
            n % 128 == 0 && k % 256 == 0 && std::size_t(n) * k <= (256ULL << 20)) {
            work.nvfp4.emplace(n, k);
        }
        if (format == "fp8_e4m3fn_row_bf16" && options.prefill_a8 && a8 &&
            ((k == 5120 && (n == 14336 || n == 16384 || n == 34816)) ||
             (n == 5120 && (k == 6144 || k == 17408)))) { work.fp8.emplace(n, k); }
        if (format == "bf16" && n >= 128 && k >= 128 && n <= 32768 && k <= 32768 &&
            n % 8 == 0 && k % 8 == 0 && std::size_t(n) * k <= (96ULL << 20)) {
            work.bf16.emplace(n, k);
        }
        if (format == "gguf_q4_k" || format == "gguf_q5_k" || format == "gguf_q6_k") {
            work.gguf.emplace(format.substr(5));
        }
    };
    if (!bound.empty()) {
        // A TP cut may produce a shape absent from the source directory.
        for (const auto& weight : bound) {
            // Several logical ranks can share a physical GPU. Install their union once.
            if (weight.view.parts.empty() ||
                device.rank(weight.rank).device != device.rank(rank).device) { continue; }
            const auto* parent = weight.view.parts.front().parent;
            if (!parent) { continue; }
            const bool a8 = std::ranges::any_of(weight.uses, [](const auto& use) {
                return use.policy == ops::LinearPolicy::AllowA8 || use.policy == ops::LinearPolicy::AllowA4;
            });
            const auto format = artifact::format_name(parent->geometry.format);
            if (options.device_profile == "calibrate") {
                // A rank's share has its own geometry and activation policy. Only
                // unregistered shapes use the wave selector.
                const auto& shape = weight.view.shape;
                if (shape.size() != 2 || shape[0] <= 0 || shape[1] <= 0 ||
                    shape[0] > 32768 || shape[1] > 32768) continue;
                const int n = static_cast<int>(shape[0]), k = static_cast<int>(shape[1]);
                if (std::size_t(n) * k > (96ULL << 20)) continue;
                using namespace ops::detail;
                if (format == "nvfp4" && !options.nvfp4_w4a16 && !options.nvfp4_w4a8_int &&
                    n % kNvfp4ShareUnits.rows == 0 && k % kNvfp4ShareUnits.columns == 0 &&
                    nvfp4_general_uses_a4(k, work.chunk) && !nvfp4_registered(n, k) &&
                    std::ranges::any_of(weight.uses, [](const auto& use) {
                        return use.policy == ops::LinearPolicy::AllowA4;
                    })) {
                    work.nvfp4_shares.emplace(n, k);
                }
                if (format == "fp8_e4m3fn_row_bf16" && a8 &&
                    n % kFp8ShareUnits.rows == 0 && k % kFp8ShareUnits.columns == 0 &&
                    fp8_general_uses_a8(work.chunk) && !fp8_registered(n, k)) {
                    work.fp8_shares.emplace(n, k);
                }
            } else {
                add(format, weight.view.shape, a8);
            }
        }
        return work;
    }
    std::set<std::size_t> allow_a8;
    if (options.prefill_a8) {
        for (const auto& [key, use] : dir.uses) {
            if (!use.activation_policy || *use.activation_policy == artifact::ActivationPolicy::A16Only) {
                continue;
            }
            const auto binding = dir.bindings.find(use.parameter);
            if (binding == dir.bindings.end()) { continue; }
            for (const auto& part : binding->second.parts) { allow_a8.insert(part.object.index); }
        }
    }
    for (std::size_t index = 0; index < dir.objects.size(); ++index) {
        const auto& object = dir.objects[index];
        const auto* t = std::get_if<artifact::TensorObject>(&object);
        if (!t || (!options.enable_vision && (t->id.starts_with("vision/") ||
                                              t->id.starts_with("vision.")))) { continue; }
        add(t->format, t->shape, allow_a8.contains(index));
    }
    return work;
}

} // namespace

DeviceRates install_device_route_profile_for(const EngineOptions& options, const DeviceContext& device,
                                              const artifact::Directory& directory,
                                              CacheProbe probe,
                                              std::span<const models::qwen3_5::BoundWeight> bound,
                                              std::span<const models::qwen3_5::TensorShare> shares) {
    ops::gguf::set_matrix_shared_scales(false);
    const auto path = options.device_profile_path.empty() ? default_device_profile_path()
                                                          : options.device_profile_path;
    DeviceRates primary;
    std::set<int> installed;
    for (std::size_t rank = 0; rank < device.size(); ++rank) {
        const int id = device.rank(rank).device;
        if (!installed.insert(id).second) { continue; }
        const bool supplement = options.device_profile == "calibrate" && !bound.empty();
        auto work = (options.device_profile == "auto" || options.device_profile == "startup") || supplement
            ? startup_work(options, directory, probe == CacheProbe::Causal, bound, shares, device, rank)
            : calibration::StartupWork{};
        DeviceBinding bind(id);
        if (supplement && (!work.rank_shares() || !ops::current_device_blackwell())) continue;
        const auto rates = install_startup_profile(
            id, options.device_profile, path, std::move(work),
            !supplement && probe != CacheProbe::None && options.context_cache.enabled && id == device.device,
            [&](bool warning, const std::string& line) {
                publish_diagnostic(options.diagnostic_observer,
                                   warning ? DiagnosticLevel::Warning : DiagnosticLevel::Info,
                                   "%s", line.c_str());
            });
        if (id == device.device) { primary = rates; }
    }
    if (options.gguf_shared_scales) {
        ops::gguf::set_matrix_shared_scales(true);
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "dense matrix products of GGUF weights take one activation scale per 128 "
                           "values on Turing and newer cards (--gguf-shared-scales, lossy)");
    }
    return primary;
}

void check_expert_route_bias(const EngineOptions& options) {
    const float bias = options.hybrid_experts.route_bias;
    if (!(bias >= 0 && bias <= 1)) {
        throw std::invalid_argument("the expert route bias takes a finite value in 0..1");
    }
    if (bias == 0) { return; }
    if (options.expert_residency == ExpertResidency::Device) {
        throw std::invalid_argument("--expert-route-bias requires host or disk experts "
                                    "(--expert-residency host|disk)");
    }
    if (options.tensor_parallel) {
        throw std::invalid_argument("--expert-route-bias runs on one device: with "
                                    "--tensor-parallel each device would route by its own cache");
    }
}

bool ModelInstance::suspendable() const noexcept {
    return model->weights_suspendable() && program->device_state_suspendable();
}

std::uint64_t ModelInstance::releasable_device_bytes() const noexcept {
    return model->weight_backing_bytes() + program->device_state_backing_bytes();
}

std::uint64_t ModelInstance::weight_host_copy_bytes() const noexcept {
    std::uint64_t bytes = 0;
    for (const auto& arena : model->device_weight_arenas()) { bytes += arena.span.bytes; }
    return bytes;
}

namespace {

std::vector<DeviceSnapshot::Range>
weight_ranges(const std::vector<artifact::MaterializedArtifact::RankArena>& arenas) {
    std::vector<DeviceSnapshot::Range> out;
    for (const auto& arena : arenas) {
        out.push_back({arena.rank, arena.span.data, arena.span.bytes});
    }
    return out;
}

double seconds_between(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double>(end - start).count();
}

} // namespace

ResidencyTransition ModelInstance::suspend(DeviceContext& device, DeviceSnapshot& state,
                                           DeviceSnapshot* weights) {
    if (!suspendable()) { throw std::logic_error("model instance is not suspendable"); }
    const auto start = Clock::now();
    ResidencyTransition out;
    const DeviceSnapshot::Stats state_stats = program->suspend_device_state(state);
    out.state_bytes                         = state_stats.bytes;
    out.state_seconds                       = state_stats.seconds;
    try {
        if (weights != nullptr) {
            const auto ranges                        = weight_ranges(model->device_weight_arenas());
            const DeviceSnapshot::Stats weight_stats = weights->capture(device, ranges);
            out.weight_bytes                         = weight_stats.bytes;
            out.weight_seconds                       = weight_stats.seconds;
        }
        model->release_device_weights();
    } catch (...) {
        // Put the Program back: its memory is free again and its state is in `state`.
        if (weights != nullptr) { weights->clear(); }
        (void)program->resume_device_state(state);
        throw;
    }
    out.seconds = seconds_between(start, Clock::now());
    return out;
}

ResidencyTransition ModelInstance::resume(DeviceContext& device, DeviceSnapshot& state,
                                          DeviceSnapshot* weights) {
    if (!suspendable()) { throw std::logic_error("model instance is not suspendable"); }
    const auto start = Clock::now();
    ResidencyTransition out;
    model->restore_device_weight_backing(device);
    try {
        if (weights != nullptr && !weights->empty()) {
            const DeviceSnapshot::Stats weight_stats = weights->restore(device);
            out.weight_bytes                         = weight_stats.bytes;
            out.weight_seconds                       = weight_stats.seconds;
        } else {
            const auto reload       = model->reload_device_weights(device);
            out.weight_bytes        = reload.h2d_bytes;
            out.weight_seconds      = reload.upload_seconds;
            out.artifact_read_bytes = reload.read_bytes;
        }
        const DeviceSnapshot::Stats state_stats = program->resume_device_state(state);
        out.state_bytes                         = state_stats.bytes;
        out.state_seconds                       = state_stats.seconds;
    } catch (...) {
        try {
            model->release_device_weights();
        } catch (...) {}
        throw;
    }
    if (weights != nullptr) { weights->clear(); }
    out.seconds = seconds_between(start, Clock::now());
    return out;
}

ConstructedModel construct_model(const EngineOptions& requested, DeviceContext& device) {
    validate_options(requested);
    const auto start = Clock::now();
    // Every later stage of startup checks its options against the ones the model was loaded with, so
    // the stage split is decided once, here, and carried in the options from then on.
    EngineOptions options = requested;
    if (options.prefill_chunk == 0) {
        options.prefill_chunk = options.expert_residency == ExpertResidency::Device ? 1024 : 4096;
    }
    StartupPhaseScope inspect(options.startup_observer, StartupPhase::ArtifactInspect);
    // Shared so a suspendable model can keep its files open and upload the weights again on resume.
    // A loop adapter overlay joins the artifact's directory: its components replace the
    // artifact's of the same names (artifact::Reader).
    std::vector<std::filesystem::path> overlays;
    if (!options.loop_depth.adapter.empty()) { overlays.push_back(options.loop_depth.adapter); }
    const auto retained_reader =
        std::make_shared<artifact::Reader>(options.artifact_path, overlays, weight_source(options));
    const artifact::Reader& reader = *retained_reader;
    inspect.complete();
    DeviceRates rates;
    const bool rank_profiles = options.tensor_parallel && (options.device_profile == "auto" || options.device_profile == "startup");
    if (!rank_profiles) {
        rates = install_device_route_profile_for(options, device, reader.directory(), CacheProbe::Causal);
    }
    // An automatic draft head is the artifact's optimized proposal head when it stores one: it
    // projects drafts onto a shortlist of the vocabulary instead of all of it.
    if (options.speculative.proposal_head == ProposalHead::Auto) {
        // DSpine's refinement reads the whole head's logits, so it never takes a shortlist.
        const bool stored = options.purpose == EnginePurpose::Generation &&
                            options.speculative.backend != SpeculativeBackend::None &&
                            options.speculative.backend != SpeculativeBackend::DSpine &&
                            reader.directory().component("text").proposal.has_value();
        options.speculative.proposal_head = stored ? ProposalHead::Optimized : ProposalHead::Full;
    }
    // Before the splits below, which size the head stage with the table where it will live. Only
    // a pool that takes all free memory puts the table's device memory to use: automatic KV
    // capacity with the hybrid prefix cache, whose pages no request holds are block cache, or
    // the device cache of host or disk experts, which takes what automatic KV leaves
    // (expert_admission.h). Any other automatic pool stops at --max-context per request. A draft
    // step gathers its token's row over the bus on its round's critical path (MTP with 3 drafts
    // decoded 0.15% to 0.39% slower), so one drafting request keeps the table on the device;
    // several leave its memory to their KV.
    if (options.embedding_residency == EmbeddingResidency::Auto) {
        const bool automatic_kv = options.kv_capacity.mode == KvCapacityMode::Automatic;
        const bool kv_fills_memory =
            automatic_kv &&
            ((options.context_cache.enabled &&
              options.context_cache.mode == ContextCacheMode::Hybrid) ||
             (options.expert_residency != ExpertResidency::Device &&
              options.expert_cache_bytes.value_or(1) != 0));
        const bool drafts = (options.speculative.backend != SpeculativeBackend::None ||
                             options.speculative.lookup_ngram != 0) &&
                            options.max_concurrency == 1;
        options.embedding_residency =
            kv_fills_memory && !drafts &&
                    models::qwen3_5::host_embedding_suits(reader, models::load_options(options))
                ? EmbeddingResidency::Host
                : EmbeddingResidency::Device;
    }
    // Without --tensor-split the first load takes default_tensor_split's shares. Only the loaded
    // model's planner knows what the Engine reserves on each device; a device left short of it
    // (or with room the estimate did not give it) loads the model again with the shares
    // refit_tensor_split moves, so a device gives up only what it lacks. A second refit corrects
    // what the first one sized from the artifact alone; there is no third.
    const bool automatic_split = options.tensor_parallel && options.tensor_split.empty();
    std::vector<double> split_speed;
    models::qwen3_5::StageSizing split_sizing;
    if (automatic_split) {
        const std::vector<std::size_t> free_now =
            free_bytes_by_rank(device, kernel_reserve(options));
        const std::vector<std::uint64_t> free_bytes(free_now.begin(), free_now.end());
        split_sizing = models::qwen3_5::StageSizing{
            .kv_storage = options.kv_cache,
            .state_slots =
                options.max_concurrency + options.context_cache.device_state_slots.value_or(0U) +
                models::stop_hold_slots(options.context_cache, options.max_concurrency),
            .kv_tokens         = std::uint64_t(options.max_context) * options.max_concurrency,
            .minimum_kv_tokens = options.max_context,
            .automatic_kv      = options.kv_capacity.mode == KvCapacityMode::Automatic,
            .kv_headroom_bytes = options.kv_capacity.automatic_headroom_bytes};
        split_speed          = rank_copy_bandwidth(device);
        options.tensor_split = models::qwen3_5::default_tensor_split(
            reader, models::load_options(options), split_sizing, free_bytes, split_speed);
    }
    if (options.devices.size() > 1 && options.stage_layers.empty() && !options.tensor_parallel) {
        const std::vector<std::size_t> free_now =
            free_bytes_by_rank(device, kernel_reserve(options));
        const std::vector<std::uint64_t> free_bytes(free_now.begin(), free_now.end());
        const models::qwen3_5::StageSizing sizing{
            .kv_storage = options.kv_cache,
            .state_slots =
                options.max_concurrency + options.context_cache.device_state_slots.value_or(0U) +
                models::stop_hold_slots(options.context_cache, options.max_concurrency),
            .automatic_kv      = options.kv_capacity.mode == KvCapacityMode::Automatic,
            .kv_headroom_bytes = options.kv_capacity.automatic_headroom_bytes};
        options.stage_layers = models::qwen3_5::default_stage_layers(
            reader, models::load_options(options), sizing, free_bytes);
    }
    core::set_wddm_evictable_budget(options.wddm_evictable_budget);
    const ContextCacheOptions requested_cache = options.context_cache;
    std::unique_ptr<ModelInstance> instance;
    std::optional<models::qwen3_5::SequencePlanner> planner;
    std::optional<StartupPhaseScope> planning;
    std::vector<std::size_t> free_by_rank;
    std::size_t overlay_window_bytes = 0;
    std::uint32_t graft_main_pages   = 0;
    const auto plan_sequences = [&] {
        planner.emplace(models::qwen3_5::make_sequence_planner(
            instance->parameters, device,
            artifact_scoped_disk_tier(options, instance->model->info().artifact_id,
                                      control_vectors_digest(instance->steering.get()),
                                      instance->model->dspine() != nullptr
                                          ? instance->model->dspine()->artifact_hex()
                                          : std::string()),
            graft_main_pages));
    };
    for (int refits = 0;; ++refits) {
        StartupPhaseScope binding(options.startup_observer, StartupPhase::TargetPlan);
        auto plan = models::qwen3_5::plan_load(reader, models::load_options(options),
                                               options.artifact_path,
                                               models::qwen3_5::rank_tiers(device),
                                               models::qwen3_5::rank_compute_capabilities(device));
        binding.complete();
        auto model = models::qwen3_5::materialize_model(
            std::move(plan), device, &options.startup_observer, &options.diagnostic_observer,
            artifact::MaterializeOptions{
                .suspendable       = options.suspend.enabled,
                .retained_reader   = options.suspend.enabled ? retained_reader : nullptr,
                .files_after_bytes  = options.hybrid_experts.host_bytes,
                .later_pins_bytes   = models::expert_pinning(options).later_pins_bytes,
                .locked_after_bytes = options.hybrid_experts.locked_bytes});
        device.synchronize();
        if (rank_profiles || (options.tensor_parallel && options.device_profile == "calibrate")) {
            const auto rank_rates = install_device_route_profile_for(
                options, device, reader.directory(), CacheProbe::Causal, model->weight_data(),
                model->weights().text.tensor_shares);
            if (rank_profiles) { rates = rank_rates; }
        }
        // An automatic Host budget is sized now that the weights are in place, from what the host
        // still has; the media caches grow after startup, so they are reserved too.
        options.context_cache = requested_cache;
        if (options.context_cache.host_cache_auto) {
            const std::uint64_t media_bytes =
                options.enable_vision
                    ? std::uint64_t(options.media_cache_bytes) + options.media_live_bytes
                    : 0U;
            options.context_cache =
                resolve_auto_host_cache_now(options.context_cache, media_bytes, device);
        }
        StartupPhaseScope frontend(options.startup_observer, StartupPhase::FrontendInitialize);
        instance = std::make_unique<ModelInstance>(std::move(model), options);
        frontend.complete();
        planning.emplace(options.startup_observer, StartupPhase::TargetFinalize);
        overlay_window_bytes =
            models::qwen3_5::prepare_vision_overlay(instance->parameters, device, options);
        // Each injected graft keeps its text KV pages for good; the pool grows by that many so a
        // request can still use all the capacity that was asked for.
        graft_main_pages = 0;
        for (const auto& graft : instance->frontend.grafts()) {
            if (graft.kind != models::qwen3_5::GraftKind::PrefillKV) {
                const auto page_tokens = static_cast<std::uint32_t>(kPagedKVPageSize);
                graft_main_pages += (graft.n_slots + page_tokens - 1U) / page_tokens;
            }
        }
        plan_sequences();
        free_by_rank = free_bytes_by_rank(device, kernel_reserve(options),
                                          options.wddm_evictable_budget,
                                          instance->model->storage_stats().device_capacity_bytes);
        if (!automatic_split || refits == 2) { break; }
        const auto& curve = planner->capacity_curve();
        const std::uint32_t context_pages =
            (options.max_context + curve.main_page_tokens - 1U) / curve.main_page_tokens;
        const auto extra_free = std::span<const std::size_t>(free_by_rank).subspan(1);
        // Each spare carries its unit, so a list of them does not read as one number.
        const auto mib = [](std::span<const std::int64_t> bytes) {
            std::string out;
            for (std::size_t rank = 0; rank < bytes.size(); ++rank) {
                out += (rank == 0 ? "" : ", ") + std::to_string(bytes[rank] / (1LL << 20)) + " MiB";
            }
            return out;
        };
        const auto shares = [](std::span<const double> split) {
            std::string out;
            for (std::size_t rank = 0; rank < split.size(); ++rank) {
                char text[32];
                std::snprintf(text, sizeof(text), "%.3f", split[rank]);
                out += (rank == 0 ? "" : ",") + std::string(text);
            }
            return out;
        };
        // Shares move work between the devices, not off them: when together they lack even the
        // smallest reservation, no split starts, and the planner says so below.
        const std::vector<std::int64_t> least =
            kv_capacity_spare(options.kv_capacity, curve, 0, free_by_rank.front(), extra_free);
        if (std::accumulate(least.begin(), least.end(), std::int64_t{0}) < 0) {
            publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                               "tensor split: the devices keep %s beyond the smallest reservation "
                               "at shares %s; no split holds it",
                               mib(least).c_str(), shares(options.tensor_split).c_str());
            break;
        }
        const std::vector<std::int64_t> spare =
            kv_capacity_spare(options.kv_capacity, curve, context_pages * options.max_concurrency,
                              free_by_rank.front(), extra_free);
        auto refit = models::qwen3_5::refit_tensor_split(
            reader, models::load_options(options), split_sizing, spare, split_speed,
            options.artifact_path, models::qwen3_5::rank_tiers(device),
            models::qwen3_5::rank_compute_capabilities(device));
        if (!refit) {
            if (std::ranges::any_of(spare, [](std::int64_t bytes) { return bytes < 0; })) {
                publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                                   "tensor split: the devices keep %s beyond the reservation at "
                                   "shares %s; no other split the weights allow does better",
                                   mib(spare).c_str(), shares(options.tensor_split).c_str());
            }
            break;
        }
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "tensor split: the devices keep %s beyond the reservation at shares "
                           "%s; loading again with %s",
                           mib(spare).c_str(), shares(options.tensor_split).c_str(),
                           shares(*refit).c_str());
        // Free this load's device memory before the next one.
        planner.reset();
        planning->complete();
        planning.reset();
        instance.reset();
        device.synchronize();
        options.tensor_split = std::move(*refit);
    }
    // One request with host or disk experts on one device: a prompt step carries every expert its
    // tokens route to and the device does not hold over the bus or off the drive once, so steps of
    // several pieces (TextParameters::prompt_piece) carry them for more tokens. The pieces keep the
    // arithmetic and its workspace; the Engine holds the steps to a few seconds (PromptStepPacing).
    // The longer chunk's rows take some memory of the expert cache. Where they would push the
    // context asked for off the device, or a bank of a whole layer's experts, the chunk stays one
    // piece.
    std::optional<std::uint32_t> one_piece;
    std::int64_t banks_held = 0;
    if (requested.prefill_chunk == 0 && options.expert_residency != ExpertResidency::Device &&
        options.max_concurrency == 1 && free_by_rank.size() == 1 &&
        instance->parameters.text.prompt_piece() != 0) {
        constexpr std::uint64_t kGranule = 2ULL << 20;
        const std::uint64_t bank =
            (models::qwen3_5::execution::NativeExpertRuntime::layer_bytes(*instance->model) +
             kGranule - 1U) /
            kGranule * kGranule;
        // The banks, two at most, that fit beside one context's KV, the expert cache asked for and
        // the memory the delivery leaves free.
        const auto banks = [&]() -> std::int64_t {
            const auto& curve = planner->capacity_curve();
            const std::int64_t spare =
                kv_capacity_spare(options.kv_capacity, curve,
                                  (options.max_context + curve.main_page_tokens - 1U) /
                                      curve.main_page_tokens,
                                  free_by_rank.front())
                    .front() -
                static_cast<std::int64_t>((512ULL << 20) + options.expert_cache_bytes.value_or(0));
            return spare < 0 ? 0
                             : std::min<std::int64_t>(2, spare / static_cast<std::int64_t>(bank));
        };
        banks_held                 = banks();
        const std::uint32_t narrow = std::exchange(options.prefill_chunk, 16384U);
        plan_sequences();
        if (banks_held != 0 && banks() == banks_held) {
            one_piece = narrow;
        } else {
            options.prefill_chunk = narrow;
            plan_sequences();
        }
    }
    // --max-concurrency auto: the most requests, up to the count asked for, whose recurrent states
    // and one --max-context KV window each fit beside the weights (with an explicit KV capacity,
    // whose windows it holds), the default hybrid snapshot slots yielding as they do to KV.
    if (options.max_concurrency_auto) {
        const auto extra_free = std::span<const std::size_t>(free_by_rank).subspan(1);
        const std::uint32_t page_tokens = planner->capacity_curve().main_page_tokens;
        const std::uint32_t context_pages =
            (options.max_context + page_tokens - 1U) / page_tokens;
        const std::uint64_t explicit_pages =
            options.kv_capacity.mode == KvCapacityMode::Explicit
                ? (std::uint64_t(options.kv_capacity.explicit_tokens) + page_tokens - 1U) /
                      page_tokens
                : std::numeric_limits<std::uint64_t>::max();
        const auto fits = [&](std::uint32_t concurrency) {
            if (std::uint64_t(concurrency) * context_pages > explicit_pages) { return false; }
            EngineOptions trial = options;
            adopt_concurrency(trial, concurrency);
            const auto trial_planner = models::qwen3_5::make_sequence_planner(
                instance->parameters, device,
                artifact_scoped_disk_tier(trial, instance->model->info().artifact_id,
                                          control_vectors_digest(instance->steering.get()),
                                          instance->model->dspine() != nullptr
                                              ? instance->model->dspine()->artifact_hex()
                                              : std::string()),
                graft_main_pages);
            const auto& curve = trial_planner.capacity_curve();
            std::vector<std::int64_t> spare =
                kv_capacity_spare(options.kv_capacity, curve, concurrency * context_pages,
                                  free_by_rank.front(), extra_free);
            if (curve.state_slots_automatic) {
                spare.front() += static_cast<std::int64_t>(
                    std::uint64_t(curve.state_slots - curve.minimum_state_slots) *
                    curve.bytes_per_state_slot);
            }
            return std::ranges::all_of(spare, [](std::int64_t bytes) { return bytes >= 0; });
        };
        std::uint32_t fitted = 1;
        std::uint32_t last   = options.max_concurrency;
        while (fitted < last) {
            const std::uint32_t middle = fitted + (last - fitted + 1U) / 2U;
            if (fits(middle)) {
                fitted = middle;
            } else {
                last = middle - 1U;
            }
        }
        const std::uint32_t asked = options.max_concurrency;
        adopt_concurrency(options, fitted);
        plan_sequences();
        // The default snapshot slots yield afterwards (resolve_capacity), and say so.
        const auto& curve = planner->capacity_curve();
        constexpr double kMiB = 1024.0 * 1024.0;
        publish_diagnostic(
            options.diagnostic_observer, DiagnosticLevel::Info,
            "--max-concurrency auto: %u of %u requests fit in the %.1f MiB free after the "
            "weights, each with %.1f MiB of state and %.1f MiB of KV (%u tokens)",
            fitted, asked, static_cast<double>(free_by_rank.front()) / kMiB,
            static_cast<double>(curve.bytes_per_state_slot) / kMiB,
            static_cast<double>(std::uint64_t(context_pages) *
                                curve.bytes_per_additional_main_page_group) /
                kMiB,
            options.max_context);
    }
    const auto signature = models::qwen3_5::prefill_signature(*instance->model);
    auto context_cost    = resolve_context_machine_cost(
        {.hardware_class =
                context_cost_hardware_class(device.props.name, device.props.major, device.props.minor),
            .prefill_signature = signature},
        options.context_cost.preset_path);
    apply_device_transfer_rates(context_cost, rates);
    // A default count of hybrid snapshot slots that yields to the KV capacity is planned again
    // with that many fewer slots, and the capacity resolved on that plan; arena alignment may
    // leave it a little off the curve's estimate, so the smaller plan may yield further.
    const auto resolve_capacity = [&] {
        const auto extra_free = std::span<const std::size_t>(free_by_rank).subspan(1);
        ContextCacheOptions& cache = options.context_cache;
        // Separate stop-string hold images give way to the capacity asked for.
        if (models::stop_hold_slots(cache, options.max_concurrency) != 0 &&
            !kv_capacity_fits(options.kv_capacity, planner->capacity_curve(), free_by_rank.front(),
                              extra_free)) {
            cache.stop_hold_images = false;
            plan_sequences();
            publish_diagnostic(
                options.diagnostic_observer, DiagnosticLevel::Info,
                "stop-string hold images dropped to fit the %s KV capacity: a turn that a stop "
                "string ends rounds after its match began resumes from the prompt",
                options.kv_capacity.mode == KvCapacityMode::Explicit ? "requested"
                                                                     : "--max-context window's");
        }
        const std::uint32_t from   = cache.device_state_slots.value_or(0U);
        const std::size_t per_slot = planner->capacity_curve().bytes_per_state_slot;
        for (;;) {
            KvCapacityResolution fitted = resolve_kv_capacity(
                options.kv_capacity, planner->capacity_curve(), free_by_rank.front(), extra_free);
            const std::uint32_t slots = cache.device_state_slots.value_or(0U);
            if (fitted.yielded_state_slots == 0) {
                if (slots != from) {
                    publish_diagnostic(
                        options.diagnostic_observer, DiagnosticLevel::Info,
                        "device snapshot slots %u -> %u to fit the %s KV capacity (%.1f MiB per "
                        "slot; --device-snapshot-slots sets them)",
                        from, slots,
                        options.kv_capacity.mode == KvCapacityMode::Explicit
                            ? "requested"
                            : "--max-context window's",
                        static_cast<double>(per_slot) / (1024.0 * 1024.0));
                }
                return fitted;
            }
            if (!cache.enabled || cache.mode != ContextCacheMode::Hybrid ||
                slots <= fitted.yielded_state_slots) {
                throw std::logic_error(
                    "only default hybrid device snapshot slots yield to the KV capacity");
            }
            cache.device_state_slots           = slots - fitted.yielded_state_slots;
            cache.hybrid.device_snapshot_slots = *cache.device_state_slots - cache.max_shared_prefixes.value_or(0U);
            plan_sequences();
        }
    };
    // KV host tier: the pool continues past the device into pinned host memory. Free memory is
    // raised by the tier's host bytes less what each KV plane may keep of its host pages on the
    // device (two partial granules at most), so a plan of M pages keeps no more than the device
    // holds once its last kv_host_pages pages are host memory.
    std::uint32_t kv_host_pages  = 0;
    std::uint64_t kv_device_pages = 0;
    if (options.kv_host_tier.enabled()) {
        const auto shape              = planner->host_tier_shape();
        const auto& curve             = planner->capacity_curve();
        const std::size_t granularity = vmm::granularity(device.device);
        const std::uint64_t step      = curve.bytes_per_additional_main_page_group;
        if (shape.planes == 0 || granularity == 0 || step == 0 ||
            step != shape.page_bytes + shape.device_page_bytes) {
            throw std::invalid_argument(
                "--kv-host-mib needs one device with CUDA virtual memory management and no "
                "full-attention draft layers");
        }
        const std::uint64_t slack    = 2ULL * granularity * shape.planes;
        const std::uint64_t headroom = options.kv_capacity.mode == KvCapacityMode::Automatic
                                           ? options.kv_capacity.automatic_headroom_bytes
                                           : 0;
        const std::uint64_t fixed    = headroom + slack + curve.minimum_device_reservation_bytes;
        const std::uint64_t free     = free_by_rank.front();
        if (free <= fixed - std::min<std::uint64_t>(fixed, curve.minimum_main_page_groups * step)) {
            throw std::invalid_argument(
                "--kv-host-mib: the device lacks room for the Program beside its KV pages");
        }
        KvHostTierRoom room{.device_bytes = free + curve.minimum_main_page_groups * step - fixed,
                            .page_bytes   = shape.page_bytes,
                            .device_page_bytes = shape.device_page_bytes};
        const std::uint64_t context_pages =
            (std::uint64_t(options.max_context) + curve.main_page_tokens - 1U) /
            curve.main_page_tokens;
        if (options.kv_host_tier.automatic) {
            // Pinned host memory left once the hybrid cache's Host tier and the media caches
            // have theirs, less the headroom every pinned allocation keeps.
            std::optional<std::uint64_t> available = available_host_memory_bytes();
            if (!available) {
                throw std::runtime_error(
                    "--kv-host-mib auto needs the host's available memory, which this platform "
                    "does not report; give the tier in MiB");
            }
            // Windows and WSL2 charge the tier to every GPU's shared memory segment.
            if (const auto pinnable = pinnable_host_memory_bytes(device)) {
                available = std::min(*available, *pinnable);
            }
            std::uint64_t taken = artifact::kPinnedHeadroomBytes +
                                  shape.cache_bytes +
                                  (options.enable_vision ? std::uint64_t(options.media_cache_bytes) +
                                                               options.media_live_bytes
                                                         : 0U);
            room.budget_pages = *available > taken ? (*available - taken) / shape.page_bytes : 0;
        } else {
            room.budget_pages = options.kv_host_tier.bytes / shape.page_bytes;
        }
        const std::uint64_t target_pages =
            options.kv_capacity.mode == KvCapacityMode::Explicit
                ? (std::uint64_t(options.kv_capacity.explicit_tokens) + curve.main_page_tokens -
                   1U) / curve.main_page_tokens +
                      curve.resident_main_pages
            : options.kv_host_tier.automatic
                ? context_pages * options.max_concurrency + curve.resident_main_pages
                : curve.maximum_main_page_groups;
        const KvHostSplit split = split_kv_pool(
            room, std::min(target_pages, std::uint64_t(curve.maximum_main_page_groups)));
        if (split.device_pages == 0) {
            throw std::invalid_argument(
                "--kv-host-mib: the device holds no KV page beside the Program");
        }
        if (split.host_pages != 0) {
            kv_host_pages   = static_cast<std::uint32_t>(split.host_pages);
            kv_device_pages = split.device_pages;
            free_by_rank.front() += split.host_pages * shape.page_bytes - slack;
        }
        if (kv_host_pages == 0) {
            publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                               "KV host tier: the device holds the pool, no host pages");
        }
    }
    auto resolution = resolve_capacity();
    if (options.speculative.automatic && options.speculative.backend != SpeculativeBackend::None &&
        options.max_concurrency > 1 && options.kv_capacity.mode == KvCapacityMode::Automatic &&
        !options.kv_host_tier.enabled()) {
        // The pool without drafts, whose weights would leave it a little more still.
        const std::uint64_t undrafted =
            resolve_kv_capacity(
                options.kv_capacity,
                models::qwen3_5::make_sequence_planner(instance->parameters, device, options,
                                                       graft_main_pages, /*without_drafts=*/true)
                    .capacity_curve(),
                free_by_rank.front(), std::span<const std::size_t>(free_by_rank).subspan(1))
                .resolved_tokens;
        if (!drafts_leave_kv(resolution.resolved_tokens, undrafted,
                             std::uint64_t(options.max_concurrency) * options.max_context)) {
            throw KvCapacityShortage("they leave a KV pool of " +
                                     std::to_string(resolution.resolved_tokens) + " tokens for " +
                                     std::to_string(options.max_concurrency) +
                                     " requests, against " +
                                     std::to_string(undrafted) + " without them");
        }
    }
    if (kv_host_pages != 0) {
        // The pages beyond what the device holds: fewer when the pool's maximum capped the plan.
        const std::uint64_t resolved = resolution.main_page_groups;
        kv_host_pages = static_cast<std::uint32_t>(std::min<std::uint64_t>(
            kv_host_pages, resolved > kv_device_pages ? resolved - kv_device_pages : 0));
    }
    std::unique_ptr<models::qwen3_5::execution::NativeExpertRuntime> experts;
    if (!instance->model->expert_sources().layers.empty()) {
        // Price startup with the real allocations before the KV plan is finalized: the delivery
        // keeps free what the runtime reserves (expert_admission.h decides how much KV that is),
        // and automatic KV then resolves on what the cache left.
        std::uint64_t kept = 0; // the first device's part of what stays free
        const auto deliver = [&] {
            std::vector<std::uint64_t> reserved{resolution.runtime_reservation_bytes};
            reserved.insert(reserved.end(), resolution.extra_rank_reservation_bytes.begin(),
                            resolution.extra_rank_reservation_bytes.end());
            const bool automatic_kv = options.kv_capacity.mode == KvCapacityMode::Automatic;
            const std::uint64_t headroom =
                automatic_kv ? options.kv_capacity.automatic_headroom_bytes : 0;
            const auto& curve = planner->capacity_curve();
            reserved[0]       = models::qwen3_5::native_expert_runtime_reservation(
                                    automatic_kv, options.expert_cache_bytes, reserved[0],
                                    curve.minimum_device_reservation_bytes) +
                                headroom;
            for (std::size_t rank = 1; rank < reserved.size(); ++rank) {
                reserved[rank] = models::qwen3_5::native_expert_runtime_reservation(
                                     automatic_kv, options.expert_cache_bytes, reserved[rank],
                                     curve.extra_ranks[rank - 1].minimum_device_reservation_bytes) +
                                 headroom;
            }
            kept = reserved[0];
            // The routing profile given, else the one recorded on this family's release.
            models::qwen3_5::execution::NativeExpertProfile profile;
            const auto widths =
                models::qwen3_5::execution::NativeExpertRuntime::widths(*instance->model);
            profile.counts = models::expert_profile(
                options.hybrid_experts.routing_profile, instance->model->info().base_artifact_id,
                "qwen3.5-moe", widths, instance->model->info().expert_counts);
            profile.record   = options.hybrid_experts.record_profile;
            profile.artifact = instance->model->info().base_artifact_id;
            return std::make_unique<models::qwen3_5::execution::NativeExpertRuntime>(
                *instance->model, device, reserved, options.expert_cache_bytes, std::move(profile),
                models::qwen3_5::execution::NativeExpertCpu{options.hybrid_experts.dma_share,
                                                            options.hybrid_experts.cpu_threads},
                ExpertDiskReads{options.hybrid_experts.mirror, options.hybrid_experts.direct},
                resolve_cuda_graphs(options));
        };
        try {
            experts = deliver();
        } catch (const DeviceMemoryExhausted&) {
            if (!one_piece) { throw; }
        }
        if (one_piece && experts && std::int64_t(experts->memory(0).banks) < banks_held) {
            experts.reset();
        }
        if (!experts) {
            // The rows of the wider chunk took what a bank needed after all.
            options.prefill_chunk = *one_piece;
            plan_sequences();
            resolution = resolve_capacity();
            experts    = deliver();
        }
        experts->set_route_bias(options.hybrid_experts.route_bias,
                                options.hybrid_experts.route_bias_prompts);
        if (const std::string cpu = experts->cpu_description(); !cpu.empty()) {
            publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                               "native experts: missing experts split between copies and %s (%s)",
                               cpu.c_str(), options.hybrid_experts.dma_share ? "fixed share"
                                                                             : "by measured speeds");
        }
        const auto measure = [&] {
            free_by_rank = free_bytes_by_rank(
                device, kernel_reserve(options), options.wddm_evictable_budget,
                instance->model->storage_stats().device_capacity_bytes);
        };
        measure();
        // Under WDDM the device may have less left than the cache was sized to leave: an elastic
        // one gives the difference back, as long as that shows in what is free.
        const std::size_t left = free_by_rank.front();
        for (std::size_t before = 0; experts->elastic() && free_by_rank.front() < kept &&
                                     free_by_rank.front() > before;) {
            before = free_by_rank.front();
            if (experts->give_way(kept - before) == 0) { break; }
            measure();
        }
        if (free_by_rank.front() > left) {
            publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                               "expert cache: gave %llu MiB back to the KV cache and the workspace",
                               static_cast<unsigned long long>((free_by_rank.front() - left) >> 20));
        }
        resolution = resolve_capacity();
    }
    auto sequence = std::move(*planner).finalize(resolution.main_page_groups, kv_host_pages);
    if (sequence.device_reservation_bytes() != resolution.runtime_reservation_bytes ||
        sequence.kv_capacity() != resolution.resolved_tokens ||
        !std::ranges::equal(sequence.extra_rank_reservation_bytes(),
                            resolution.extra_rank_reservation_bytes)) {
        throw std::logic_error("resolved KV capacity does not match the finalized Program plan");
    }
    // The plan is the one authority for the resolved context-cache shape: its Host state slots,
    // Host KV bytes and long-anchor count may have been derived from the single host RAM budget.
    // Publishing that shape to the options the Engine keeps — and to the frontend grid built
    // before the plan existed — keeps the reported options, the ResourceManager and the Program
    // on the same capacity instead of a silently divergent default.
    EngineOptions resolved = options;
    resolved.cuda_graph_mode = resolved_cuda_graph_mode(resolve_cuda_graphs(options));
    resolved.context_cache = sequence.context_cache_options();
    instance->frontend.publish_long_anchor_limit(
        resolved.context_cache.max_long_anchors_per_continuation.value_or(0));
    instance->kv_capacity_resolution = resolution;
    planning->complete();
    StartupPhaseScope program(options.startup_observer, StartupPhase::ProgramInitialize);
    instance->program = models::qwen3_5::create_program(
        instance->parameters, std::move(sequence), device, options.startup_observer,
        std::move(experts), instance->steering.get(),
        {instance->frontend.vision_embedding_cache(), options});
    if (const std::string routes = instance->program->tensor_parallel_routes(); !routes.empty()) {
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info, "%s",
                           routes.c_str());
    }
    const auto rope = runtime::resolve_rope_scaling(
        options, instance->model->config().text.max_position_embeddings, runtime::kQwen35RopeScaling);
    LoadSummary::PrefixCacheRestore restore;
    if (resolved.context_cache.enabled && resolved.context_cache.mode == ContextCacheMode::Hybrid) {
        instance->program->set_hybrid_cost(hybrid_cache_cost(context_cost.model));
        // A request waiting for a sibling's snapshot stays in the FIFO, so the predicted wait
        // is kept well inside its queue timeout.
        instance->program->set_hybrid_coalesce_wait_limit(
            static_cast<double>(options.pending_timeout_ms) / 1000.0 / 2.0);
        const std::filesystem::path& file = resolved.context_cache.hybrid.persistent_file;
        if (!file.empty() || resolved.context_cache.hybrid.session_files ||
            !resolved.context_cache.disk_kv_path.empty()) {
            const models::qwen3_5::HybridCachePersistence loaded =
                instance->program->attach_hybrid_cache_file(
                    file,
                    hybrid_cache_fingerprint(options, signature,
                                             control_vectors_digest(instance->steering.get()), rope.summary),
                    options.startup_observer);
            restore = LoadSummary::PrefixCacheRestore{
                .attempted           = !file.empty(),
                .restored            = loaded.ok,
                .message             = loaded.message,
                .blocks              = loaded.blocks,
                .snapshots           = loaded.snapshots,
                .bytes               = loaded.bytes,
                .seconds             = loaded.seconds,
                .saved_blocks        = loaded.saved_blocks,
                .saved_snapshots     = loaded.saved_snapshots,
                .required_host_bytes = loaded.required_host_bytes,
                .host_bytes          = loaded.host_bytes,
            };
        }
    }
    instance->inject_pinned_grafts();
    device.synchronize();
    program.complete();
    instance->kv_capacity_resolution.available_after_startup_bytes = current_free_device_bytes();
    const auto& stats = instance->model->storage_stats();
    if (stats.files_bytes > 0) {
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "host experts: %.0f MiB pinned, %.0f MiB outside the pinned block%s",
                           double(stats.pinned_or_files_bytes) / 1048576, double(stats.files_bytes) / 1048576,
                           pinned_block_end_note(stats).c_str());
    }
    LoadSummary summary;
    summary.architecture = models::architecture_name(instance->model->config().text.architecture);
    summary.model_name   = instance->model->info().name;
    summary.prefill_signature = signature;
    summary.control_vectors_digest = control_vectors_digest(instance->steering.get());
    std::set<std::string> formats;
    for (const auto& weight : instance->model->weight_data()) {
        for (const auto& part : weight.view.parts) {
            formats.emplace(artifact::format_name(part.parent->geometry.format));
        }
    }
    for (const auto& layer : instance->model->expert_sources().layers) {
        formats.emplace(artifact::format_name(layer.gate_up.format));
        formats.emplace(artifact::format_name(layer.down.format));
    }
    summary.weight_formats.assign(formats.begin(), formats.end());
    summary.load_seconds         = std::chrono::duration<double>(Clock::now() - start).count();
    summary.upload_seconds       = stats.upload_seconds;
    summary.artifact_bytes_read  = stats.read_bytes;
    summary.host_to_device_bytes = stats.h2d_bytes;
    summary.peak_staging_bytes   = stats.peak_staging_bytes;
    summary.pinned_weight_bytes  = stats.pinned_bytes;
    summary.overlay_window_bytes = overlay_window_bytes;
    summary.device_object_count  = stats.device_object_count;
    summary.host_object_count    = stats.host_object_count;
    summary.context_cost         = std::move(context_cost.summary);
    summary.prefix_cache         = std::move(restore);
    summary.rope                 = rope.summary;

    // Static /v1/models metadata: the model identity and dimension facts come from the loaded
    // model; the parameters, weight bytes, and weights profile are pure functions of the
    // artifact's tensor inventory.
    const auto& text_config = instance->model->config().text;
    ModelMetadata metadata;
    metadata.model_id       = summary.model_name;
    metadata.vocab_size     = text_config.vocab_size;
    metadata.embedding_size = text_config.hidden_size;
    metadata.native_context = text_config.max_position_embeddings;
    std::uint64_t parameters   = 0;
    std::uint64_t weight_bytes = 0;
    std::set<std::string> tensor_formats;
    for (const auto& object : reader.directory().objects) {
        const auto* tensor = std::get_if<artifact::TensorObject>(&object);
        if (tensor == nullptr) { continue; } // Non-weight resources (tokenizer, templates).
        std::uint64_t elements = 1;
        for (const auto dimension : tensor->shape) { elements *= dimension; }
        parameters     += elements;
        weight_bytes   += tensor->bytes;
        tensor_formats.emplace(tensor->format);
    }
    metadata.parameters   = parameters;
    metadata.weight_bytes = weight_bytes;
    for (const auto& format : tensor_formats) {
        if (!metadata.weights_id.empty()) { metadata.weights_id += "+"; }
        metadata.weights_id += format;
    }
    return {std::move(instance), std::move(summary), std::move(metadata),
            std::move(context_cost.model), std::move(resolved)};
}

} // namespace ninfer::runtime
