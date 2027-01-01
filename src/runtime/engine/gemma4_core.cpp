#include "runtime/engine/gemma4_core.h"

#include "artifact/formats.h"
#include "artifact/reader.h"
#include "core/device.h"
#include "core/startup.h"
#include "core/tensor_parallel.h"
#include "models/expert_profile.h"
#include "models/qwen3_5/frontend/prepared_prompt.h"
#include "models/qwen3_5/frontend/processor.h"
#include "models/qwen3_5/program/vision_embedding_key.h"
#include "runtime/contract/lookup_draft.h"
#include "runtime/contract/rope_scaling.h"
#include "runtime/engine/cuda_graph_mode.h"
#include "runtime/engine/diagnostics.h"
#include "runtime/engine/model_instance.h"
#include "runtime/engine/pinned_block.h"
#include "runtime/engine/weight_source.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <variant>
#include <vector>

namespace ninfer::runtime {
namespace {

using Clock = std::chrono::steady_clock;

double seconds(Clock::time_point from, Clock::time_point to) {
    return std::chrono::duration<double>(to - from).count();
}

} // namespace

bool is_gemma4_artifact(const std::filesystem::path& path) {
    if (path.extension() != ".ninfer") { return false; }
    std::error_code error;
    if (!std::filesystem::is_regular_file(path, error)) { return false; }
    try {
        const artifact::Reader reader(path);
        return models::gemma4::is_gemma4(reader);
    } catch (const std::exception&) { return false; }
}

ConstructedGemma4 construct_gemma4(const EngineOptions& options, DeviceContext& device) {
    const auto start = Clock::now();
    if (options.max_context == 0) {
        throw std::invalid_argument("Engine max_context must be nonzero");
    }
    if (options.prefill_stall_budget_ms != 0) {
        throw std::invalid_argument("Gemma 4 sizes its own prefill steps; --prefill-stall-budget-ms "
                                    "applies to Qwen3.5-family models");
    }
    if (options.interleave_prompts) {
        if (options.tensor_parallel || device.size() != 1) {
            throw std::invalid_argument("Gemma 4: --interleave-prompts runs on one device");
        }
        if (options.kv_page_budget_mib != 0) {
            throw std::invalid_argument(
                "Gemma 4: --interleave-prompts cannot use --kv-page-budget");
        }
        if (options.expert_residency == ExpertResidency::Device) {
            throw std::invalid_argument(
                "Gemma 4: --interleave-prompts requires --expert-residency host or disk");
        }
        if (options.expert_cache_bytes) {
            throw std::invalid_argument(
                "Gemma 4: --interleave-prompts needs an elastic expert cache, not "
                "--expert-cache-mib");
        }
        if (options.max_concurrency == 1) {
            throw std::invalid_argument(
                "Gemma 4: --interleave-prompts requires --max-concurrency at least 2");
        }
    }
    // The vision tower on the device or, with --vision-residency cpu, on CPU threads; its soft
    // tokens per image or video frame are bounded by --vision-max-merged (Gemma's budgets 70 to
    // 1120).
    auto vision = models::gemma4::VisionPlacement::None;
    std::uint32_t vision_budget = 0;
    if (options.enable_vision) {
        switch (options.vision_residency) {
        case VisionResidency::Resident:
            vision = models::gemma4::VisionPlacement::Device;
            break;
        case VisionResidency::Cpu:
            vision = models::gemma4::VisionPlacement::Host;
            break;
        case VisionResidency::Overlay:
            vision = models::gemma4::VisionPlacement::Pinned;
            break;
        }
        vision_budget = models::qwen3_5::frontend::gemma_budget_at_most(
            options.vision_max_merged_tokens);
    }
    // A speculative round verifies what the release's assistant proposes (--spec mtp), what a
    // standalone DSpine drafter does (--spec dspine --draft-model) or what the artifact's DFlash
    // or DSpark drafter does (--spec dflash, --spec dspark), where no context lookup matches
    // (--lookup-ngram). The last three are masked block drafters.
    const SpeculativeOptions& speculative = options.speculative;
    const bool mtp    = speculative.backend == SpeculativeBackend::Mtp;
    const bool dspine = speculative.backend == SpeculativeBackend::DSpine;
    const bool dflash = speculative.backend == SpeculativeBackend::DFlash ||
                        speculative.backend == SpeculativeBackend::DSpark;
    const bool block  = dspine || dflash;
    const char* spec  = mtp      ? "mtp"
                        : dspine ? "dspine"
                        : speculative.backend == SpeculativeBackend::DFlash ? "dflash"
                                                                            : "dspark";
    if (speculative.backend != SpeculativeBackend::None && !mtp && !block) {
        throw std::invalid_argument("Gemma 4 drafts with its assistant (--spec mtp), a DSpine "
                                    "drafter (--spec dspine --draft-model) or the artifact's "
                                    "DFlash or DSpark drafter (--spec dflash, --spec dspark)");
    }
    if (options.interleave_prompts && block) {
        throw std::invalid_argument(
            "Gemma 4: --interleave-prompts supports its assistant (--spec mtp) or --spec none, "
            "not a masked-block drafter");
    }
    if ((mtp || block) && (speculative.draft_tokens == 0 || speculative.draft_tokens > 7)) {
        throw std::invalid_argument(std::string("Gemma 4: --spec ") + spec +
                                    " requires --draft-tokens in [1,7]");
    }
    const float floor = speculative.draft_min_p.value_or(0.0F);
    if (!(floor >= 0.0F && floor <= 1.0F) || (floor > 0 && !block && !mtp)) {
        throw std::invalid_argument("Gemma 4: --draft-min-p requires a drafter and a value in [0,1]");
    }
    if (speculative.mtp_attention_window.value_or(0) != 0 || speculative.ngram_archive_bytes != 0 ||
        speculative.proposal_head == ProposalHead::Optimized ||
        (speculative.proposal_head != ProposalHead::Auto && !block)) {
        throw std::invalid_argument("Gemma 4 has no n-gram archive, --mtp-attention-window or "
                                    "proposal head");
    }
    if (speculative.draft_confidence || speculative.draft_experts) {
        throw std::invalid_argument("Gemma 4 has no --draft-confidence or --draft-experts; "
                                    "--draft-min-p sets the draft probability floor");
    }
    if (!mtp && !block && speculative.lookup_ngram != 0) {
        throw std::invalid_argument("--lookup-ngram requires --spec mtp, dspine, dflash or "
                                    "dspark");
    }
    // A context lookup's drafts a round, apart from the drafter's: a verification takes at most
    // eight rows, the anchor and seven drafts.
    const runtime::LookupWidths lookups = runtime::lookup_widths(
        speculative, 7, SpeculativeOptions::kAutomaticLookupDraftTokens, "Gemma 4");
    if (!mtp && !block && speculative.mtp_policy == MtpDraftPolicy::Adaptive) {
        throw std::invalid_argument(
            "--adaptive-mtp requires --spec mtp, dflash, dspark or dspine");
    }
    const auto& hybrid = options.hybrid_experts;
    if (hybrid.mapped_misses || hybrid.tail_skip_rank != 0 || hybrid.prefill_buffers != 0 ||
        hybrid.adaptive_cache) {
        throw std::invalid_argument("Gemma 4 has no mapped misses, tail skip, prefill buffers or "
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
        throw std::invalid_argument("Gemma 4 runs on one device, or divides its routed experts "
                                    "over several with --tensor-parallel");
    }
    StartupPhaseScope inspect(options.startup_observer, StartupPhase::ArtifactInspect);
    const artifact::Reader reader(options.artifact_path, {}, weight_source(options));
    inspect.complete();
    if (options.interleave_prompts) {
        const auto text_config = models::gemma4::parse_text_config(
            reader.directory().component("text").config);
        if (!text_config.moe) {
            throw std::invalid_argument(
                "Gemma 4: --interleave-prompts requires a routed-expert (MoE) artifact; dense "
                "Gemma 4 does not pause between layers");
        }
    }
    const auto cache_rates = install_device_route_profile_for(
        options, device, reader.directory(), CacheProbe::Images);
    StartupPhaseScope materialize(options.startup_observer, StartupPhase::TargetPlan);
    if (mtp && !models::gemma4::has_assistant(reader)) {
        throw std::invalid_argument("--spec mtp: the artifact holds no Gemma 4 assistant "
                                    "(convert with --components text,mtp)");
    }
    if (options.enable_vision && !models::gemma4::has_vision(reader)) {
        throw std::invalid_argument("--vision: the artifact holds no Gemma 4 vision tower "
                                    "(convert with --components text,vision)");
    }
    models::gemma4::LoadOptions load{.artifact  = options.artifact_path,
                                     .experts_per_token = hybrid.experts_per_token,
                                     .assistant = mtp,
                                     .vision    = vision,
                                     .experts   = options.expert_residency,
                                     .expert_host_bytes = options.hybrid_experts.host_bytes,
                                     .expert_locked_bytes = options.hybrid_experts.locked_bytes,
                                     .expert_pinning = models::expert_pinning(options)};
    if (dspine) { load.dspine = speculative.draft_model; }
    if (dflash) { load.dflash = spec; }
    // Expert parallelism: the routed experts divided over the devices, everything else on the
    // first. Without --tensor-split each device takes a share of its speed that fits beside what
    // it holds.
    if (options.tensor_parallel) {
        load.expert_split = options.tensor_split;
        if (load.expert_split.empty()) {
            load.expert_split = models::gemma4::default_expert_split(
                reader, load, rank_free_bytes(device), rank_copy_bandwidth(device),
                options.first_device_reserve_bytes);
        }
        if (hot) {
            const auto config = models::gemma4::parse_text_config(
                reader.directory().component("text").config);
            const std::vector<std::size_t> widths(config.num_hidden_layers, std::size_t(config.num_experts));
            load.expert_counts =
                models::placement_profile(hybrid.routing_profile, reader.base_artifact_id(), "gemma4",
                                          widths, reader.directory().expert_counts);
        }
    }
    auto model = models::gemma4::load_model(reader, load, device, &options.startup_observer);
    device.synchronize();
    materialize.complete();
    const auto free_bytes = [&] {
        std::size_t free = 0, total = 0;
        CUDA_CHECK(cudaMemGetInfo(&free, &total));
        return free;
    };
    const std::size_t free_after_weights = free_bytes();

    StartupPhaseScope frontend_phase(options.startup_observer, StartupPhase::FrontendInitialize);
    // Media units of at most `unit_tokens` soft tokens.
    const auto frontend = [&](std::uint32_t unit_tokens) {
        return models::qwen3_5::make_frontend(
            model->resources(), {.chat_template_path       = options.chat_template_path,
                                 .architecture             = models::Architecture::Gemma4,
                                 .vision_enabled           = options.enable_vision,
                                 .max_context              = options.max_context,
                                 .media_cache_bytes        = options.media_cache_bytes,
                                 .media_live_bytes         = options.media_live_bytes,
                                 .media_preprocess_threads = options.media_preprocess_threads,
                                 .vision_max_merged_tokens = unit_tokens,
                                 .vision_min_merged_tokens = options.vision_min_merged_tokens,
                                 .thinking_budget_message  = options.thinking_budget_message});
    };
    auto instance = std::make_unique<Gemma4Instance>(
        Gemma4Instance{.cache_rates = cache_rates,
                       .model    = nullptr,
                       .frontend = frontend(options.vision_max_merged_tokens),
                       .executor = nullptr,
                       .capacity = options.max_context});
    frontend_phase.complete();
    StartupPhaseScope program(options.startup_observer, StartupPhase::ProgramInitialize);
    models::gemma4::ExecutorOptions executor;
    // One more position than the Engine admits: scoring puts <bos> in front of a window.
    executor.image_blocks = options.context_cache.host_cache_sharing.value();
    executor.max_context   = options.max_context + 1;
    executor.sequences     = std::clamp<std::uint32_t>(options.max_concurrency, 1, kMaximumConcurrency);
    executor.cuda_graphs   = resolve_cuda_graphs(options);
    executor.allow_eager_on_oom = options.cuda_graph_mode == CudaGraphMode::Auto;
    executor.draft_tokens  = mtp || block ? speculative.draft_tokens : 0;
    executor.draft_min_p   = mtp ? floor : 0.0F;
    executor.lookup_tokens = lookups.rows;
    // Several requests verify their drafts in one pass while its rows are few; the Engine plans how
    // many each request's drafts are worth.
    executor.shared_rows               = executor.sequences > 1 && executor.draft_tokens != 0
                                             ? models::gemma4::Executor::kMaxSharedRows
                                             : 0;
    executor.dspine        = block;
    executor.kv_cache      = options.kv_cache;
    executor.kv_page_budget_bytes = std::uint64_t(options.kv_page_budget_mib) << 20;
    executor.expert_cache_bytes = options.expert_cache_bytes;
    executor.expert_dma_share   = hybrid.dma_share;
    executor.nvfp4_a4                  = !options.nvfp4_w4a16 && !options.nvfp4_w4a8_int;
    executor.expert_route_bias  = hybrid.route_bias;
    executor.expert_route_bias_prompts = hybrid.route_bias_prompts;
    executor.expert_cpu_threads = hybrid.cpu_threads;
    executor.expert_disk        = {hybrid.mirror, hybrid.direct};
    executor.expert_map         = hybrid.map;
    executor.sampled_drafts     = options.gumbel_sampling;
    executor.interleave_prompts = options.interleave_prompts;
    // The rotation past the native window, as every family resolves it (rope_scaling.h): YaRN
    // for the full-attention blocks, the assistant's included; linear position interpolation is
    // refused. Google publishes no extension of this model's 262,144-token window, so YaRN here is
    // the same mathematics without the vendor's measurement behind it.
    const runtime::RopeScalingPlan rope = runtime::resolve_rope_scaling(
        options, model->config().max_position_embeddings, runtime::kGemma4RopeScaling);
    executor.rope_yarn = rope.yarn;
    if (options.expert_residency != ExpertResidency::Device) {
        const std::vector<std::size_t> widths(model->expert_banks().size(),
                                              std::size_t(model->config().num_experts));
        executor.expert_profile =
            models::expert_profile(hybrid.routing_profile, model->info().base_artifact_id, "gemma4",
                                   widths, model->info().expert_counts);
    }
    // Causal scoring keeps no context between requests.
    executor.checkpoints   = options.context_cache.enabled &&
                           options.purpose == EnginePurpose::Generation;
    // Prompt chunks of 2048 tokens whatever was requested: the routed experts' matrix kernel fills
    // its widest (128-column) tile only at 2048 x 8 / 128 tokens per expert, which prefills ~20%
    // faster than 1024-token chunks; larger chunks grow the sliding-window rings (window + chunk).
    // Host and disk experts take the same chunks: 4096-token chunks changed 64 of 256 causal scores
    // of a 4,609-token prompt against resident execution. Where the device cache lacks experts,
    // their prompt steps are spans of several chunks run block by block (Executor::prompt_step),
    // each chunk computing the bits it would alone. A device without room for that chunk's
    // workspace (a 16 GB card) takes the widest of 1024 and 512 that fits, and its media units take
    // the largest budget that one chunk holds: the soft tokens of a unit see each other, so no
    // chunk splits one. Where the sequences' growing value planes do not all reach max_context even
    // at the narrowest chunk, they share the room there is (ExecutorOptions::share_context): a
    // request waits for the rows of its prompt and output. Drafts the Engine chose go first
    // (Engine::construct); a KV page pool (--kv-page-budget) takes the place of the growing caches.
    const bool chosen_drafts =
        options.speculative.automatic && options.speculative.backend != SpeculativeBackend::None;
    std::string unshared;
    for (executor.share_context = false;; executor.share_context = true) {
        for (const std::uint32_t chunk : {2048u, 1024u, 512u}) {
            executor.prefill_chunk = chunk;
            if (options.enable_vision) {
                executor.vision_max_patches = models::qwen3_5::frontend::gemma_budget_at_most(
                                                  std::min(vision_budget, chunk)) *
                                              model->vision_config()->patches_per_token();
            }
            try {
                instance->executor =
                    std::make_unique<models::gemma4::Executor>(*model, device, executor);
                break;
            } catch (const models::gemma4::InsufficientMemory& error) {
                if (chunk != 512) { continue; }
                if (executor.share_context || chosen_drafts || executor.sequences < 2 ||
                    options.interleave_prompts ||
                    model->expert_banks().empty() || executor.expert_cache_bytes ||
                    executor.kv_page_budget_bytes) {
                    throw;
                }
                unshared = error.what();
            }
        }
        if (instance->executor) { break; }
    }
    if (vision_budget > executor.prefill_chunk) {
        vision_budget = models::qwen3_5::frontend::gemma_budget_at_most(executor.prefill_chunk);
        instance->frontend = frontend(vision_budget);
    }
    if (vision == models::gemma4::VisionPlacement::Host) {
        instance->cpu_vision = std::make_unique<models::gemma4::CpuVisionTower>(*model);
    }
    device.synchronize();
    program.complete();
    {
        StartupPhaseScope warm(options.startup_observer, StartupPhase::CudaGraphPrepare);
        instance->executor->warm_up();
        warm.complete();
    }
    instance->free_after_weights = free_after_weights;
    instance->vision_budget      = vision_budget;
    instance->free_after_startup = free_bytes();
    const std::string spans =
        instance->executor->prompt_step() > executor.prefill_chunk
            ? " block by block in spans of " + std::to_string(instance->executor->prompt_step()) +
                  " tokens"
            : std::string();
    publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                       "Gemma 4: %u sequence(s), prompt chunks of %u tokens%s, KV %.0f MiB%s, "
                       "workspace %.0f MiB",
                       executor.sequences, executor.prefill_chunk, spans.c_str(),
                       double(instance->executor->memory().kv_bytes) / 1048576.0,
                       instance->executor->memory().kv_grows
                           ? " at most, growing with the sequences beside an elastic expert cache"
                           : "",
                       double(instance->executor->memory().workspace_bytes) / 1048576.0);
    if (instance->executor->shared_bytes()) {
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Warning,
                           "Gemma 4: %u sequences of %u positions do not fit (%s); they share the "
                           "full-attention caches of %u positions, and a request waits for the "
                           "rows of its prompt and output",
                           executor.sequences, executor.max_context, unshared.c_str(),
                           instance->executor->shared_positions());
    }
    if (model->expert_parallel()) {
        publish_diagnostic(
            options.diagnostic_observer, DiagnosticLevel::Info,
            "Gemma 4: expert parallelism, routed experts by device %s%s",
            models::describe_expert_owners(model->expert_owners(), load.expert_counts).c_str(),
            hot ? " a block, the most routed first" : "");
    }
    if (options.expert_residency != ExpertResidency::Device) {
        const auto memory = instance->executor->memory().experts;
        const std::string pinned_end = pinned_block_end_note(model->storage_stats());
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
            "Gemma 4: experts in %s, cache %.0f MiB (%u slots), %u layer bank(s) %.0f MiB, "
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
            "Gemma 4: missing experts %s; cache seeded %s",
            cpu.empty() ? "copied to the GPU"
                        : ("split between copies and " + cpu +
                           (hybrid.dma_share ? " (fixed share)" : " (by measured speeds)"))
                              .c_str(),
            executor.expert_profile ? (hybrid.routing_profile.empty() ? "from the model profile"
                                                                      : "from --expert-profile")
                                    : "by the first requests");
    }
    instance->record_profile = hybrid.record_profile;
    if (executor.rope_yarn.active()) {
        instance->rotation =
            "-yarn" + std::to_string(std::bit_cast<std::uint32_t>(executor.rope_yarn.factor));
    }
    if (options.enable_vision) {
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "Gemma 4: vision tower %s, up to %u soft tokens per image or video frame",
                           vision == models::gemma4::VisionPlacement::Host ? "on CPU threads"
                           : vision == models::gemma4::VisionPlacement::Pinned
                               ? "in pinned host memory, streamed through a two-block device window"
                               : "on the device",
                           vision_budget);
    }
    if (mtp) {
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "Gemma 4: assistant speculative decoding, up to %u drafts a round%s",
                           executor.draft_tokens,
                           speculative.mtp_policy == MtpDraftPolicy::Adaptive ? " (adaptive)" : "");
    }
    if (dspine) {
        const auto& drafter = *model->dspine();
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "Gemma 4: DSpine drafter %s, up to %u drafts a round%s, ring of %u "
                           "positions; weights %.0f MiB, ring, table and workspace %.0f MiB",
                           drafter.name().c_str(), executor.draft_tokens,
                           speculative.lookup_ngram != 0 ? " where no context lookup matches" : "",
                           models::dspine::ring_capacity(drafter.config(), executor.max_context),
                           double(drafter.device_bytes()) / 1048576.0,
                           double(instance->executor->memory().drafter_bytes) / 1048576.0);
    }
    if (dflash) {
        const auto& drafter = *model->dflash();
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "Gemma 4: the artifact's %s drafter (%u layers, %u query heads), up to "
                           "%u drafts a round%s; rings, features and workspace %.0f MiB",
                           drafter.component.c_str(), drafter.config.num_hidden_layers,
                           drafter.config.num_attention_heads, executor.draft_tokens,
                           speculative.lookup_ngram != 0 ? " where no context lookup matches" : "",
                           double(instance->executor->memory().drafter_bytes) / 1048576.0);
    }
    if (lookups.copies != 0) {
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "Gemma 4: context lookup, %u-token match, up to %u drafts a round for a copy "
                           "and %u for a table's rows",
                           speculative.lookup_ngram, lookups.copies, lookups.rows);
    }
    if ((mtp || block) && speculative.ngram_draft_tokens != 0) {
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "Gemma 4 drafts with its drafter and context lookup (--lookup-ngram); "
                           "n-gram copy proposals (--ngram-draft-tokens) are not available for it");
    }

    if (executor.rope_yarn.active()) {
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "Gemma 4: YaRN at factor %.4g past the native %u positions, on the "
                           "full-attention blocks; its quality past the window is not "
                           "published by Google and was not verified here",
                           double(executor.rope_yarn.factor), executor.rope_yarn.native_context);
    }
    ConstructedGemma4 out;
    const auto& stats              = model->storage_stats();
    out.load.architecture          = std::string(models::architecture_name(models::Architecture::Gemma4));
    out.load.model_name            = model->info().name;
    out.load.prefill_signature     = "gemma4";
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
    out.model_metadata.vocab_size     = config.vocab_size;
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

std::uint64_t Gemma4Instance::unit_key(const models::qwen3_5::VisionItem& item, std::size_t unit) {
    std::uint64_t key = 1469598103934665603ULL; // FNV-1a over the digest, grid and unit
    const auto mix    = [&](std::uint64_t value) {
        for (int i = 0; i < 8; ++i) {
            key ^= (value >> (8 * i)) & 0xFFu;
            key *= 1099511628211ULL;
        }
    };
    for (const std::uint8_t byte : item.content_digest) { mix(byte); }
    mix(std::uint64_t(item.grid.temporal));
    mix(std::uint64_t(item.grid.height));
    mix(std::uint64_t(item.grid.width));
    mix(unit);
    return key;
}

std::string Gemma4Instance::draft_identity() const {
    std::string out = rotation;
    if (model->dspine() != nullptr) { return out + "-dspine" + model->dspine()->artifact_hex(); }
    return model->dflash() != nullptr ? out + "-" + model->dflash()->component : out;
}

double Gemma4Instance::forward_units(std::uint32_t slot,
                                     const models::qwen3_5::PreparedPromptData& prompt,
                                     std::uint32_t begin, std::span<const TokenId> chunk,
                                     std::uint32_t logit_rows, std::uint32_t state_at,
                                     const models::qwen3_5::VisionEmbeddings& kept,
                                     const models::gemma4::Executor::Between* between) {
    const std::size_t end = begin + chunk.size();
    double encoding       = 0.0;
    std::vector<models::gemma4::ChunkMedia> media;
    // The soft tokens in host memory, those the cache holds and those the CPU tower computes.
    std::vector<VisionEmbeddingLease> host;
    for (std::size_t i = 0; i < prompt.vision_items.size(); ++i) {
        const auto& item    = prompt.vision_items[i];
        const auto& payload = *prompt.media_payloads.at(i);
        const int gw = item.grid.width, gh = item.grid.height;
        const std::size_t unit_values =
            std::size_t(gw) * gh * model->vision_config()->patch_features();
        const std::size_t hidden = model->config().hidden_size;
        // Consecutive units of the item, which the tower encodes together.
        std::optional<models::gemma4::ChunkMedia> run;
        std::size_t first_unit = 0;
        const auto flush       = [&] {
            if (!run) { return; }
            const std::size_t units = run->rows.size();
            run->patches = payload.span().subspan(first_unit * unit_values, units * unit_values);
            if (cpu_vision) {
                const auto start  = Clock::now();
                const auto tokens = std::make_shared<const std::vector<std::uint16_t>>(
                    cpu_vision->encode(run->patches, int(units), gw, gh));
                encoding += seconds(start, Clock::now());
                const std::size_t each = tokens->size() / units;
                for (std::size_t u = 0; kept.cache && u < units; ++u) {
                    if (run->keys[u].elements() != each) { continue; }
                    kept.cache->capture(run->keys[u], [&](std::span<std::uint16_t> unit) {
                        std::copy_n(tokens->data() + u * each, each, unit.data());
                    });
                }
                host.push_back({{tokens, tokens->data()}, tokens->size()});
                run->embeddings = host.back().span();
                run->patches    = {};
            }
            media.push_back(std::move(*run));
            run.reset();
        };
        for (std::size_t unit = 0; unit < item.token_spans.size(); ++unit) {
            const auto& span = item.token_spans[unit];
            if (span.begin < begin || span.begin + span.count > end) {
                if (span.begin < end && span.begin + span.count > begin) {
                    throw std::logic_error("gemma4: a prompt step splits a media unit");
                }
                flush();
                continue;
            }
            const auto row = static_cast<std::uint32_t>(span.begin - begin);
            const VisionEmbeddingKey key =
                kept.key(item, payload, unit * unit_values, span.count, hidden);
            if (key.elements() != 0) {
                if (auto rows = kept.cache->lookup(key)) {
                    flush();
                    media.push_back(
                        {.grid_w = gw, .grid_h = gh, .embeddings = rows.span(), .rows = {row}});
                    host.push_back(std::move(rows));
                    continue;
                }
            }
            if (!run) {
                run.emplace();
                run->grid_w = gw;
                run->grid_h = gh;
                first_unit  = unit;
            }
            run->rows.push_back(row);
            run->keys.push_back(key);
        }
        flush();
    }
    executor->forward(slot, chunk, logit_rows, media, state_at, kept.cache, between);
    if (std::any_of(media.begin(), media.end(),
                    [](const auto& item) { return item.embeddings.empty(); })) {
        encoding += executor->last_media_seconds();
    }
    return encoding;
}

std::optional<VisionWorkspaceMemorySummary>
Gemma4Instance::vision_memory(const models::gemma4::ExecutorMemory& memory) const {
    if (vision_budget == 0) { return std::nullopt; }
    VisionWorkspaceMemorySummary out{.aggregate_prompt_tokens = capacity,
                                     .max_item_tokens         = vision_budget,
                                     .encode_peak_bytes       = memory.vision_encode_bytes};
    switch (model->vision_placement()) {
    case models::gemma4::VisionPlacement::Host:
        out.residency = VisionResidency::Cpu;
        break;
    case models::gemma4::VisionPlacement::Pinned:
        out.residency             = VisionResidency::Overlay;
        out.window_capacity_bytes = memory.vision_owned_bytes;
        out.pinned_weight_bytes =
            model->storage_stats().pinned_bytes - model->expert_pinned_bytes();
        break;
    default:
        out.residency = VisionResidency::Resident;
    }
    return out;
}

} // namespace ninfer::runtime
