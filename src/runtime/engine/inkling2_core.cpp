#include "runtime/engine/inkling2_core.h"

#include "artifact/formats.h"
#include "artifact/reader.h"
#include "core/startup.h"
#include "core/tensor_parallel.h"
#include "models/expert_profile.h"
#include "models/inkling2/kv_format.h"
#include "models/kv_storage_name.h"
#include "models/direction.h"
#include "models/qwen3_5/frontend/steering.h"
#include "runtime/contract/lookup_draft.h"
#include "runtime/contract/rope_scaling.h"
#include "runtime/engine/effective_thinking_budget.h"
#include "runtime/engine/host_memory.h"
#include "runtime/engine/pinned_block.h"
#include "runtime/engine/score_window.h"
#include "runtime/engine/cuda_graph_mode.h"
#include "runtime/engine/model_instance.h"
#include "runtime/engine/weight_source.h"


#include <algorithm>
#include <optional>
#include <set>
#include <stdexcept>

namespace ninfer::runtime {
namespace {

using Clock = std::chrono::steady_clock;

double seconds(Clock::time_point from, Clock::time_point to) {
    return std::chrono::duration<double>(to - from).count();
}

// --loop-kv's spelling.
const char* loop_kv_name(LoopKvCache mode) {
    switch (mode) {
    case LoopKvCache::PerPass: return "per-pass";
    case LoopKvCache::LastFull: return "last-full";
    case LoopKvCache::LastAll: return "last-all";
    }
    return "per-pass";
}

// What the state of a run holds past the model and the KV format (Inkling2Instance::state_form).
std::string state_form(const models::inkling2::Model& model,
                       const models::inkling2::ExecutorOptions& options) {
    std::string form;
    if (model.dspine() != nullptr) { form += "-dspine" + model.dspine()->artifact_hex(); }
    if (options.loop_kv != LoopKvCache::PerPass) {
        form += std::string("-loop-") + loop_kv_name(options.loop_kv);
    }
    if (options.loop_cd_omega != 0.0F) {
        form += "-cd" + std::to_string(options.loop_cd_omega) + "-" +
                std::to_string(options.loop_cd_reference);
        if (options.loop_cd_mode != LoopCdMode::Hidden) { form += "-logits"; }
    }
    return form;
}

} // namespace

bool is_inkling2_artifact(const std::filesystem::path& path) {
    if (path.extension() != ".ninfer") { return false; }
    std::error_code error;
    if (!std::filesystem::is_regular_file(path, error)) { return false; }
    try {
        const artifact::Reader reader(path);
        return models::inkling2::is_inkling2(reader);
    } catch (const std::exception&) { return false; }
}

ConstructedInkling2 construct_inkling2(const EngineOptions& options, DeviceContext& device) {
    const auto start = Clock::now();
    if (options.max_context == 0) {
        throw std::invalid_argument("Engine max_context must be nonzero");
    }
    if (options.prefill_stall_budget_ms != 0) {
        throw std::invalid_argument("Inkling 2 sizes its own prefill steps; --prefill-stall-budget-ms "
                                    "applies to Qwen3.5-family models");
    }
    // The release's vision tower (the artifact's `vision` component, --vision): its matrices on the
    // device, or in pinned host memory through a window of two device slots (--vision-residency
    // overlay).
    auto vision = models::inkling2::VisionPlacement::None;
    if (options.enable_vision) {
        switch (options.vision_residency) {
        case VisionResidency::Resident:
            vision = models::inkling2::VisionPlacement::Device;
            break;
        case VisionResidency::Overlay:
            vision = models::inkling2::VisionPlacement::Pinned;
            break;
        case VisionResidency::Cpu:
            throw std::invalid_argument("Inkling 2's vision tower runs on the GPU "
                                        "(--vision-residency resident|overlay)");
        }
    }
    // A speculative round verifies what a context lookup, the release's DSpark drafter (--spec
    // dspark, the artifact's `dspark` component), incoai's DFlash2 drafter (--spec dflash2, the
    // artifact's `dflash2` component), Fermion Research's EAGLE-3 drafter of Neutrino-2 (--spec
    // eagle3, the artifact's `eagle3` component) or a standalone DSpine drafter (--spec dspine
    // --draft-model) proposes. DSpark and DFlash2 are block drafters: a block of drafts a round
    // for one decoding request. An EAGLE-3 drafter runs a pass a draft and stops at an unlikely
    // one.
    const SpeculativeOptions& speculative = options.speculative;
    const bool dspine  = speculative.backend == SpeculativeBackend::DSpine;
    const bool dspark  = speculative.backend == SpeculativeBackend::DSpark;
    const bool dflash2 = speculative.backend == SpeculativeBackend::DFlash2;
    const bool eagle3                     = speculative.backend == SpeculativeBackend::Eagle3;
    const bool block                      = dspark || dflash2 || eagle3;
    if (speculative.backend != SpeculativeBackend::None && !dspine && !block) {
        throw std::invalid_argument("Inkling 2 drafts with its DSpark drafter (--spec dspark), its "
                                    "DFlash2 drafter (--spec dflash2), its EAGLE-3 drafter (--spec "
                                    "eagle3), a DSpine drafter (--spec dspine --draft-model) or by "
                                    "context lookup (--lookup-ngram)");
    }
    // A context lookup's drafts a round, apart from the drafter's: a verification takes at most
    // eight rows, the anchor and seven drafts.
    const runtime::LookupWidths lookups =
        runtime::lookup_widths(speculative, 7, Inkling2Instance::kCopyDrafts, "Inkling 2");
    if (dspine && (speculative.draft_tokens == 0 || speculative.draft_tokens > 7)) {
        throw std::invalid_argument("Inkling 2 verifies 1 to 7 drafts a round (--draft-tokens)");
    }
    if (!dspine && !block && speculative.draft_tokens != 0) {
        throw std::invalid_argument("Inkling 2: --draft-tokens sizes a drafter's rounds; a context "
                                    "lookup's take --lookup-draft-tokens");
    }
    if ((speculative.draft_min_p.value_or(0.0F) != 0 && !dspine && !block) ||
        speculative.draft_confidence.has_value() ||
        speculative.mtp_attention_window.value_or(0) != 0 ||
        (speculative.ngram_draft_tokens != 0 && !dflash2) || speculative.ngram_archive_bytes != 0 ||
        speculative.proposal_head == ProposalHead::Optimized ||
        (speculative.proposal_head != ProposalHead::Auto && !dspine) ||
        (speculative.mtp_policy == MtpDraftPolicy::Adaptive && !block)) {
        throw std::invalid_argument("Inkling 2 has no --draft-confidence, n-gram copy proposals or "
                                    "archive, --mtp-attention-window or proposal head, "
                                    "--adaptive-mtp only with --spec dspark, dflash2 or eagle3 and "
                                    "--draft-min-p only with --spec dspine, dspark, dflash2 or "
                                    "eagle3");
    }
    const auto ink_kv = models::inkling2::kv_format(options.kv_cache);
    if (options.interleave_prompts) {
        if (options.tensor_parallel || device.size() != 1) {
            throw std::invalid_argument(
                "Inkling 2: --interleave-prompts pauses prompt steps on one device");
        }
        if (options.kv_page_budget_mib != 0) {
            throw std::invalid_argument(
                "Inkling 2: --interleave-prompts cannot use --kv-page-budget");
        }
        if (options.expert_residency == ExpertResidency::Device) {
            throw std::invalid_argument(
                "Inkling 2: --interleave-prompts requires --expert-residency host or disk");
        }
        if (options.expert_cache_bytes) {
            throw std::invalid_argument(
                "Inkling 2: --interleave-prompts needs an elastic expert cache, not "
                "--expert-cache-mib");
        }
        if (options.max_concurrency == 1) {
            throw std::invalid_argument(
                "Inkling 2: --interleave-prompts requires --max-concurrency at least 2");
        }
        if (ink_kv.sealed()) {
            throw std::invalid_argument(
                "Inkling 2: --interleave-prompts refuses sealed KV (--kv-dtype sk4v4, sk4v2 or "
                "sk2v2)");
        }
        if (dspine || dspark || dflash2 || eagle3) {
            throw std::invalid_argument(
                "Inkling 2: --interleave-prompts supports --spec none or context lookup, not a "
                "drafter");
        }
        if (options.loop_depth.cd_omega.value_or(0.0F) != 0.0F) {
            throw std::invalid_argument(
                "Inkling 2: --interleave-prompts does not support LoopCD (--loop-cd-omega)");
        }
    }
    const auto& hybrid = options.hybrid_experts;
    if (hybrid.mapped_misses || hybrid.tail_skip_rank != 0 || hybrid.prefill_buffers != 0 ||
        hybrid.adaptive_cache) {
        throw std::invalid_argument("Inkling 2 has no mapped misses, tail skip, prefill buffers or "
                                    "adaptive expert cache (Qwen3.8-Flash-Next options)");
    }
    const bool hot = options.expert_placement == ExpertPlacement::Hot;
    if (options.expert_residency == ExpertResidency::Device &&
        (hybrid.dma_share || hybrid.cpu_threads != 0 ||
         (!hybrid.routing_profile.empty() && !hot) || !hybrid.record_profile.empty())) {
        throw std::invalid_argument("expert DMA shares, CPU threads and routing profiles require "
                                    "host or disk experts (--expert-residency host|disk), except "
                                    "a profile for --expert-placement hot");
    }
    if (hot && !options.tensor_parallel) {
        throw std::invalid_argument("--expert-placement needs --tensor-parallel");
    }
    check_expert_route_bias(options);
    if (options.tensor_parallel ? device.size() < 2 : device.size() != 1) {
        throw std::invalid_argument("Inkling 2 runs on one device, or divides its routed experts over "
                                    "several with --tensor-parallel");
    }
    StartupPhaseScope inspect(options.startup_observer, StartupPhase::ArtifactInspect);
    const artifact::Reader reader(options.artifact_path, {}, weight_source(options));
    if (options.enable_vision && !models::inkling2::has_vision(reader)) {
        throw std::invalid_argument("--vision: the artifact holds no Inkling 2 vision tower "
                                    "(convert with --components text,vision)");
    }
    if (dspark && !models::inkling2::has_dspark(reader)) {
        throw std::invalid_argument("--spec dspark: the artifact holds no Inkling 2 DSpark drafter "
                                    "(convert with --components text,dspark)");
    }
    if (dflash2 && !models::inkling2::has_dflash2(reader)) {
        throw std::invalid_argument("--spec dflash2: the artifact holds no Inkling 2 DFlash2 "
                                    "drafter (convert with --components text,dflash2)");
    }
    if (eagle3 && !models::inkling2::has_eagle3(reader)) {
        throw std::invalid_argument(
            "--spec eagle3: the artifact holds no Inkling 2 EAGLE-3 drafter "
            "(convert with --components text,eagle3)");
    }
    inspect.complete();
    const auto cache_rates = install_device_route_profile_for(
        options, device, reader.directory(), CacheProbe::Images);
    StartupPhaseScope materialize(options.startup_observer, StartupPhase::TargetPlan);
    models::inkling2::LoadOptions load{.artifact            = options.artifact_path,
                                       .experts_per_token   = hybrid.experts_per_token,
                                       .experts             = options.expert_residency,
                                       .expert_host_bytes   = options.hybrid_experts.host_bytes,
                                       .expert_locked_bytes = options.hybrid_experts.locked_bytes,
                                       .expert_pinning      = models::expert_pinning(options),
                                       .vision              = vision,
                                       .dspark              = dspark,
                                       .dflash2             = dflash2,
                                       .eagle3              = eagle3};
    if (dspine) { load.dspine = speculative.draft_model; }
    // Expert parallelism: the routed experts divided over the devices, everything else on the
    // first. Without --tensor-split each device takes a share of its speed that fits beside what
    // it holds.
    if (options.tensor_parallel) {
        load.expert_split = options.tensor_split;
        if (load.expert_split.empty()) {
            load.expert_split = models::inkling2::default_expert_split(
                reader, load, rank_free_bytes(device), rank_copy_bandwidth(device),
                options.first_device_reserve_bytes);
        }
        if (hot) {
            const auto config = models::inkling2::parse_text_config(
                reader.directory().component("text").config);
            const std::vector<std::size_t> widths(config.num_hidden_layers,
                                                  std::size_t(config.num_experts));
            load.expert_counts =
                models::placement_profile(hybrid.routing_profile, reader.base_artifact_id(), "inkling2",
                                          widths, reader.directory().expert_counts);
        }
    }
    auto model = models::inkling2::load_model(reader, load, device, &options.startup_observer);
    // An image takes the release's 4096 cells at most, fewer with --vision-max-merged.
    std::uint32_t vision_budget = 0;
    if (vision != models::inkling2::VisionPlacement::None) {
        vision_budget = model->vision_config()->max_image_tokens;
        if (options.vision_max_merged_tokens != 0) {
            vision_budget = std::min(vision_budget, options.vision_max_merged_tokens);
        }
    }
    device.synchronize();
    materialize.complete();
    const auto free_bytes = [&] {
        std::size_t free = 0, total = 0;
        CUDA_CHECK(cudaMemGetInfo(&free, &total));
        return free;
    };
    const std::size_t free_after_weights = free_bytes();

    auto steering        = std::make_shared<models::qwen3_5::Steering>();
    const auto& geometry = model->config();
    auto directions =
        models::load_directions(models::DirectionModel::Inkling2Mini, geometry.hidden_size,
                                geometry.num_hidden_layers, options.lora_adapters, *steering);
    StartupPhaseScope frontend_phase(options.startup_observer, StartupPhase::FrontendInitialize);
    auto instance = std::make_unique<Inkling2Instance>(Inkling2Instance{
        .cache_rates = cache_rates,
        .model    = nullptr,
        .frontend = models::qwen3_5::make_frontend(
            model->resources(), {.chat_template_path       = options.chat_template_path,
                                 .architecture             = models::Architecture::Inkling2,
                                 .vision_enabled           = options.enable_vision,
                                 .max_context              = options.max_context,
                                 .media_cache_bytes        = options.media_cache_bytes,
                                 .media_live_bytes         = options.media_live_bytes,
                                 .media_preprocess_threads = options.media_preprocess_threads,
                                 .vision_max_merged_tokens = options.vision_max_merged_tokens,
                                 .vision_min_merged_tokens = options.vision_min_merged_tokens,
                                 .thinking_budget_message  = options.thinking_budget_message,
                                 .steering                 = directions ? steering : nullptr}),
        .executor = nullptr,
        .capacity = options.max_context});
    frontend_phase.complete();
    StartupPhaseScope program(options.startup_observer, StartupPhase::ProgramInitialize);
    models::inkling2::ExecutorOptions executor;
    if (directions) {
        executor.directions    = std::move(directions);
        instance->default_lora = models::qwen3_5::resolve_lora_scales(*steering, std::nullopt);
        instance->default_lora_key =
            models::qwen3_5::lora_identity(*steering, instance->default_lora);
    }
    executor.image_blocks = options.context_cache.host_cache_sharing.value();
    executor.max_context   = options.max_context;
    executor.sequences     = std::clamp<std::uint32_t>(options.max_concurrency, 1, kMaximumConcurrency);
    executor.cuda_graphs           = resolve_cuda_graphs(options);
    executor.allow_eager_on_oom = options.cuda_graph_mode == CudaGraphMode::Auto;
    executor.kv_transforms = options.kv_transforms;
    executor.kv_cache      = options.kv_cache;
    executor.paged_kv_budget_bytes = std::uint64_t(options.kv_page_budget_mib) << 20;
    executor.interleave_prompts = options.interleave_prompts;
    executor.loop_kv       = options.loop_kv;
    executor.loop_cd_omega = options.loop_depth.cd_omega.value_or(0.0F);
    executor.loop_cd_mode  = options.loop_depth.cd_mode;
    executor.loop_cd_reference =
        options.loop_depth.cd_reference == LoopCdReference::Previous &&
                model->config().num_passes >= 2
            ? model->config().num_passes - 2
            : 0;
    executor.draft_tokens  = dspine ? speculative.draft_tokens : 0;
    executor.lookup_tokens = lookups.rows;
    // Several requests verify their drafts in one pass while its rows are few; the Engine plans how
    // many each request's drafts are worth.
    executor.shared_rows    = executor.sequences > 1 && (dspine || block || lookups.rows != 0)
                                  ? models::inkling2::Executor::kMaxSharedRows
                                  : 0;
    executor.dspine        = dspine;
    executor.dspark        = dspark;
    executor.dflash2       = dflash2;
    executor.eagle3         = eagle3;
    executor.draft_min_p    = eagle3 ? speculative.draft_min_p.value_or(0.0F) : 0.0F;
    executor.sampled_drafts = dspark && options.gumbel_sampling;
    if (block) {
        // The drafter's block less its anchor a round, or fewer with --draft-tokens.
        // An EAGLE-3 drafter's rounds are as wide as a verification.
        const std::uint32_t size   = dspark    ? model->dspark_config()->block_size
                                     : dflash2 ? model->dflash2_config()->block_size
                                               : models::inkling2::Executor::kMaxSharedRows;
        const std::uint32_t drafts = speculative.draft_tokens != 0 ? speculative.draft_tokens
                                                                   : size - 1;
        if (drafts > size - 1) {
            throw std::invalid_argument(std::string("Inkling 2: --spec ") +
                                        (dspark    ? "dspark"
                                         : dflash2 ? "dflash2"
                                                   : "eagle3") +
                                        " verifies 1 to " + std::to_string(size - 1) +
                                        " drafts a round (--draft-tokens)");
        }
        executor.draft_tokens = drafts;
    }
    executor.expert_cache_bytes = options.expert_cache_bytes;
    executor.expert_dma_share   = hybrid.dma_share;
    executor.nvfp4_a4                  = !options.nvfp4_w4a16 && !options.nvfp4_w4a8_int;
    executor.expert_cpu_threads = hybrid.cpu_threads;
    executor.expert_route_bias  = hybrid.route_bias;
    executor.expert_route_bias_prompts = hybrid.route_bias_prompts;
    executor.expert_disk        = {hybrid.mirror, hybrid.direct};
    executor.expert_map         = hybrid.map;
    // An image of `budget` cells has 2 x 2 patches each.
    executor.image_cells = vision_budget;
    // The full-attention blocks carry no rotation and the sliding ones never rotate a distance past
    // their window, so no position takes scaling.
    if (options.rope_yarn || options.rope_yarn_factor > 1.0F || options.rope_scaling_factor > 1.0F) {
        throw std::invalid_argument("Inkling 2 takes no rotation scaling: its full-attention blocks "
                                    "have no rotary positions");
    }
    runtime::RopeScalingPlan rope;
    rope.summary.native_context = model->config().max_position_embeddings;
    if (options.max_context > model->config().max_position_embeddings) {
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Warning,
                           "Inkling 2: --max-context %u is past the %u positions it was trained on",
                           options.max_context, model->config().max_position_embeddings);
    }
    if (options.expert_residency != ExpertResidency::Device) {
        const std::vector<std::size_t> widths(model->expert_banks().size(),
                                              std::size_t(model->config().num_experts));
        executor.expert_profile =
            models::expert_profile(hybrid.routing_profile, model->info().base_artifact_id, "inkling2",
                                   widths, model->info().expert_counts);
    }
    // Causal scoring keeps no context between requests.
    executor.checkpoints   = options.context_cache.enabled &&
                           options.purpose == EnginePurpose::Generation;
    // Prompt chunks of 2048 tokens whatever was requested: the routed
    // experts' matrix kernel fills its widest tile only at wide chunks, and larger chunks grow the
    // sliding-window rings (window + chunk). Where the device cache lacks experts, host and disk
    // experts' text prompt steps are spans of several chunks run visit by visit
    // (Executor::prompt_step), each chunk computing the bits it would alone. A device without room
    // for that chunk's workspace takes the widest of 1024 and 512 that fits.
    // Where the sequences' growing full visits' caches do not all reach max_context even at the
    // narrowest chunk, they share the room there is (ExecutorOptions::share_context): a request
    // waits for the rows of its prompt and output. Drafts the Engine chose go first
    // (Engine::construct); a KV page pool (--kv-page-budget) takes the place of the growing caches.
    const bool chosen_drafts =
        options.speculative.automatic && options.speculative.backend != SpeculativeBackend::None;
    std::string unshared;
    for (executor.share_context = false;; executor.share_context = true) {
        for (const std::uint32_t chunk : {2048u, 1024u, 512u}) {
            executor.prefill_chunk = chunk;
            try {
                instance->executor =
                    std::make_unique<models::inkling2::Executor>(*model, device, executor);
                break;
            } catch (const models::inkling2::InsufficientMemory& error) {
                if (chunk != 512) { continue; }
                if (executor.share_context || chosen_drafts || executor.sequences < 2 ||
                    options.interleave_prompts ||
                    model->expert_banks().empty() || executor.expert_cache_bytes ||
                    executor.paged_kv_budget_bytes) {
                    throw;
                }
                unshared = error.what();
            }
        }
        if (instance->executor) { break; }
    }
    device.synchronize();
    program.complete();
    {
        StartupPhaseScope warm(options.startup_observer, StartupPhase::CudaGraphPrepare);
        instance->executor->warm_up();
        warm.complete();
    }
    instance->free_after_weights = free_after_weights;
    instance->free_after_startup = free_bytes();
    const char* kv_name = models::kv_storage_name(executor.kv_cache);
    const std::string spans =
        instance->executor->prompt_step() > executor.prefill_chunk
            ? " visit by visit in spans of " + std::to_string(instance->executor->prompt_step()) +
                  " tokens"
            : std::string();
    publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                       "Inkling 2: %u sequence(s), prompt chunks of %u tokens%s, %s KV %.0f MiB%s, "
                       "workspace %.0f MiB",
                       executor.sequences, executor.prefill_chunk, spans.c_str(), kv_name,
                       double(instance->executor->memory().kv_bytes) / 1048576.0,
                       instance->executor->memory().kv_grows
                           ? " at most, growing with the sequences beside an elastic expert cache"
                           : "",
                       double(instance->executor->memory().workspace_bytes) / 1048576.0);
    if (instance->executor->shared_bytes()) {
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Warning,
                           "Inkling 2: %u sequences of %u positions do not fit (%s); they share "
                           "the full-attention caches of %u positions, and a request waits for "
                           "the rows of its prompt and output",
                           executor.sequences, executor.max_context, unshared.c_str(),
                           instance->executor->shared_positions());
    }
    if (executor.loop_cd_omega != 0.0F && executor.loop_cd_mode == LoopCdMode::Hidden) {
        publish_diagnostic(
            options.diagnostic_observer, DiagnosticLevel::Warning,
            "Inkling 2: LoopCD-Hidden with omega %g against pass %u of %u: the last pass's core "
            "output moves away from that pass's (the output differs from the model's)",
            double(executor.loop_cd_omega), executor.loop_cd_reference + 1,
            model->config().num_passes);
    } else if (executor.loop_cd_omega != 0.0F) {
        publish_diagnostic(
            options.diagnostic_observer, DiagnosticLevel::Warning,
            "Inkling 2: LoopCD-Logits (%s) with omega %g against pass %u of %u: every token runs "
            "the coda and head again from that pass's core output, with keys, values and "
            "histories of their own, and the logits move away from those (the output differs "
            "from the model's)",
            executor.loop_cd_mode == LoopCdMode::Adaptive ? "adaptive" : "fixed",
            double(executor.loop_cd_omega), executor.loop_cd_reference + 1,
            model->config().num_passes);
    }
    if (executor.loop_kv != LoopKvCache::PerPass) {
        publish_diagnostic(
            options.diagnostic_observer, DiagnosticLevel::Warning,
            "Inkling 2: --loop-kv %s: the core's earlier passes read the last pass's keys and "
            "values of %s, which only the last pass keeps (lossy: the output differs from the "
            "model's and with how the tokens are split into calls)",
            loop_kv_name(executor.loop_kv),
            executor.loop_kv == LoopKvCache::LastFull
                ? "its full-attention layers"
                : "its full-attention layers and the rings of its windowed layers");
    }
    if (model->expert_parallel()) {
        publish_diagnostic(
            options.diagnostic_observer, DiagnosticLevel::Info,
            "Inkling 2: expert parallelism, routed experts by device %s%s",
            models::describe_expert_owners(model->expert_owners(), load.expert_counts).c_str(),
            hot ? " a layer, the most routed first" : "");
    }
    if (options.expert_residency != ExpertResidency::Device) {
        const auto memory = instance->executor->memory().experts;
        const std::string pinned_end = pinned_block_end_note(model->storage_stats());
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
            "Inkling 2: experts in %s, cache %.0f MiB (%u slots), %u layer bank(s) %.0f MiB, "
            "metadata %.1f MiB, pinned delivery %.1f MiB, pinned expert sources %.0f MiB, "
            "expert sources in the files %.0f MiB%s",
            options.expert_residency == ExpertResidency::Disk ? "artifact files"
            : model->expert_file_bytes() > 0                 ? "pinned host memory and artifact files"
                                                             : "pinned host memory",
            double(memory.cache_bytes) / 1048576, memory.cache_slots, memory.banks,
            double(memory.bank_bytes) / 1048576, double(memory.metadata_bytes) / 1048576,
            double(memory.pinned_bytes) / 1048576, double(model->expert_pinned_bytes()) / 1048576,
            double(model->expert_file_bytes()) / 1048576, pinned_end.c_str());
        const auto cpu = instance->executor->expert_cpu_description();
        publish_diagnostic(
            options.diagnostic_observer, DiagnosticLevel::Info,
            "Inkling 2: missing experts %s; cache seeded %s",
            cpu.empty() ? "copied to the GPU"
                        : ("split between copies and " + cpu +
                           (hybrid.dma_share ? " (fixed share)" : " (by measured speeds)"))
                              .c_str(),
            executor.expert_profile ? (hybrid.routing_profile.empty() ? "from the model profile"
                                                                      : "from --expert-profile")
                                    : "by the first requests");
    }
    if (vision_budget != 0) {
        const auto memory = instance->executor->memory();
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "Inkling 2: vision tower %s (%.0f MiB of device memory beside the "
                           "weights, %.0f MiB of workspace an image), up to %u prompt positions "
                           "per image",
                           vision == models::inkling2::VisionPlacement::Pinned
                               ? "in pinned host memory through a window of two device slots"
                               : "on the device",
                           double(memory.vision_owned_bytes) / 1048576.0,
                           double(memory.vision_encode_bytes) / 1048576.0, vision_budget);
    }
    instance->record_profile = hybrid.record_profile;
    instance->state_form     = state_form(*model, executor);
    if (lookups.copies != 0) {
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "Inkling 2: context-lookup speculative decoding, %u-token match, up to %u "
                           "drafts a round for a copy and %u for a table's rows",
                           speculative.lookup_ngram, lookups.copies, lookups.rows);
    } else if (lookups.rows != 0) {
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "Inkling 2: speculative decoding of a table's rows, up to %u drafts a "
                           "round",
                           lookups.rows);
    }
    if (dspine) {
        const auto& drafter = *model->dspine();
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "Inkling 2: DSpine drafter %s, up to %u drafts a round%s, ring of %u "
                           "positions; weights %.0f MiB, ring, table and workspace %.0f MiB",
                           drafter.name().c_str(), speculative.draft_tokens,
                           lookups.copies != 0 ? " where no context lookup matches"
                           : lookups.rows != 0 ? " outside a table's rows"
                                               : "",
                           models::dspine::ring_capacity(drafter.config(), options.max_context),
                           double(drafter.device_bytes()) / 1048576.0,
                           double(instance->executor->memory().drafter_bytes) / 1048576.0);
    }
    if (dflash2 && speculative.ngram_draft_tokens != 0) {
        // --spec dflash2 turns n-gram copy proposals on by default (the Qwen3.5-core models');
        // Inkling 2 drafts with the drafter and context lookup only, as Gemma 4 does.
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "Inkling 2 drafts with its drafter and context lookup (--lookup-ngram); "
                           "n-gram copy proposals (--ngram-draft-tokens) are not available for it");
    }
    if (dflash2) {
        const auto& dc = *model->dflash2_config();
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "Inkling 2: DFlash2 drafter, %u layers over a block of %u, up to %u "
                           "drafts a round for one decoding request%s; ring of %u positions, "
                           "ring and workspace %.1f MiB",
                           dc.num_hidden_layers, dc.block_size,
                           speculative.draft_tokens != 0 ? speculative.draft_tokens
                                                         : dc.block_size - 1,
                           lookups.copies != 0 ? " where no context lookup matches"
                           : lookups.rows != 0 ? " outside a table's rows"
                                               : "",
                           dc.sliding_window,
                           double(instance->executor->memory().drafter_bytes) / 1048576.0);
    }
    if (eagle3) {
        const auto& dc = *model->eagle3_config();
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "Inkling 2: EAGLE-3 drafter, %u layers, up to %u drafts a round for one "
                           "decoding request%s; its contexts and workspace %.1f MiB",
                           dc.num_hidden_layers, instance->executor->draft_tokens(),
                           lookups.copies != 0 ? " where no context lookup matches"
                           : lookups.rows != 0 ? " outside a table's rows"
                                               : "",
                           double(instance->executor->memory().drafter_bytes) / 1048576.0);
    }
    if (dspark) {
        const auto& dc = *model->dspark_config();
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "Inkling 2: DSpark drafter, %u layers over a block of %u, up to %u "
                           "drafts a round for one decoding request%s; its contexts %.1f MiB",
                           dc.num_hidden_layers, dc.block_size,
                           speculative.draft_tokens != 0 ? speculative.draft_tokens
                                                         : dc.block_size - 1,
                           lookups.copies != 0 ? " where no context lookup matches"
                           : lookups.rows != 0 ? " outside a table's rows"
                                               : "",
                           double(instance->executor->memory().drafter_bytes) / 1048576.0);
    }
    ConstructedInkling2 out;
    const auto& stats              = model->storage_stats();
    out.load.architecture          = std::string(models::architecture_name(models::Architecture::Inkling2));
    out.load.model_name            = model->info().name;
    out.load.prefill_signature     = "inkling2";
    std::set<std::string> formats;
    for (const auto& weight : model->weight_data()) {
        for (const auto& part : weight.view.parts) {
            formats.emplace(artifact::format_name(part.parent->geometry.format));
        }
    }
    out.load.weight_formats.assign(formats.begin(), formats.end());
    out.load.load_seconds         = seconds(start, Clock::now());
    out.load.upload_seconds       = stats.upload_seconds;
    out.load.artifact_bytes_read  = stats.read_bytes;
    out.load.host_to_device_bytes = stats.h2d_bytes;
    out.load.peak_staging_bytes   = stats.peak_staging_bytes;
    out.load.pinned_weight_bytes  = stats.pinned_bytes;
    out.load.device_object_count  = stats.device_object_count;
    out.load.host_object_count    = stats.host_object_count;
    out.load.rope                 = rope.summary;
    const auto& config                = model->config();
    out.model_metadata.model_id       = out.load.model_name;
    out.model_metadata.vocab_size     = config.unpadded_vocab_size;
    out.model_metadata.embedding_size = config.hidden_size;
    out.model_metadata.native_context = config.max_position_embeddings;
    std::set<std::string> tensor_formats;
    for (const auto& object : reader.directory().objects) {
        const auto* tensor = std::get_if<artifact::TensorObject>(&object);
        if (tensor == nullptr) { continue; }
        std::uint64_t elements = 1;
        for (const auto dimension : tensor->shape) { elements *= dimension; }
        out.model_metadata.parameters += elements;
        out.model_metadata.weight_bytes += tensor->bytes;
        tensor_formats.emplace(tensor->format);
    }
    for (const auto& format : tensor_formats) {
        if (!out.model_metadata.weights_id.empty()) { out.model_metadata.weights_id += "+"; }
        out.model_metadata.weights_id += format;
    }
    instance->model = std::move(model);
    out.instance    = std::move(instance);
    return out;
}

} // namespace ninfer::runtime
