#include "runtime/engine/hy4_flash_core.h"
#include "runtime/engine/prefill_policy.h"

#include "artifact/formats.h"
#include "artifact/reader.h"
#include "core/startup.h"
#include "core/tensor_parallel.h"
#include "models/expert_profile.h"
#include "models/qwen3_5/frontend/prepared_prompt.h"
#include "models/qwen3_5/frontend/processor.h"
#include "runtime/contract/lookup_draft.h"
#include "runtime/contract/rope_scaling.h"
#include "runtime/engine/cuda_graph_mode.h"
#include "runtime/engine/effective_thinking_budget.h"
#include "runtime/engine/host_memory.h"
#include "runtime/engine/model_instance.h"
#include "runtime/engine/pinned_block.h"
#include "runtime/engine/score_window.h"
#include "runtime/engine/weight_source.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <optional>
#include <set>
#include <stdexcept>
#include <system_error>
#include <utility>

namespace ninfer::runtime {
namespace {

using Clock = std::chrono::steady_clock;

double seconds(Clock::time_point from, Clock::time_point to) {
    return std::chrono::duration<double>(to - from).count();
}

} // namespace

void Hy4FlashInstance::set_images(std::uint32_t sequence,
                                  const models::qwen3_5::PreparedPromptData& prompt) {
    if (!executor->vision()) { return; }
    const auto merge = std::int32_t(model->vision_config()->spatial_merge);
    std::vector<models::hy4_flash::ImageSpan> spans;
    for (const auto& item : prompt.vision_items) {
        const auto& span   = item.token_spans.at(0);
        const auto rows    = std::uint32_t(item.grid.height / merge);
        const auto columns = std::uint32_t(item.grid.width / merge) + 1; // and the newline
        if (span.count != std::size_t(rows) * columns) {
            throw std::logic_error("Hy4-Flash: an image's grid differs from its span");
        }
        spans.push_back({std::uint32_t(span.begin), rows, columns});
    }
    executor->set_images(sequence, std::move(spans));
}

bool is_hy4_flash_artifact(const std::filesystem::path& path) {
    if (path.extension() != ".ninfer") { return false; }
    std::error_code error;
    if (!std::filesystem::is_regular_file(path, error)) { return false; }
    std::optional<artifact::Reader> reader;
    try {
        reader.emplace(path);
    } catch (const std::exception&) { return false; }
    if (models::hy4_flash::is_engram_table_artifact(*reader)) {
        throw std::invalid_argument(path.string() +
                                    " is a Hy4-Flash Engram table, not a model; pass it with "
                                    "--ngram-table next to the model");
    }
    return models::hy4_flash::is_hy4_flash(*reader);
}

ConstructedHy4Flash construct_hy4_flash(const EngineOptions& options, DeviceContext& device) {
    const auto start = Clock::now();
    if (options.max_context == 0) {
        throw std::invalid_argument("Engine max_context must be nonzero");
    }
    if (options.prefill_stall_budget_ms != 0) {
        throw std::invalid_argument("Hy4-Flash sizes its own prefill steps; --prefill-stall-budget-ms "
                                    "applies to Qwen3.5-family models");
    }
    // The vision tower (the artifact's `vision` component) runs on the first device, its matrices
    // there or in pinned host memory (--vision-residency overlay).
    auto vision = models::hy4_flash::VisionPlacement::None;
    if (options.enable_vision) {
        if (options.vision_residency == VisionResidency::Cpu) {
            throw std::invalid_argument("Hy4-Flash's vision tower runs on the GPU "
                                        "(--vision-residency resident|overlay)");
        }
        vision = options.vision_residency == VisionResidency::Overlay
                     ? models::hy4_flash::VisionPlacement::Pinned
                     : models::hy4_flash::VisionPlacement::Device;
    }
    // A speculative round verifies what the artifact's DFly2 draft model proposes (--spec dfly2) or
    // what a context lookup does (--lookup-ngram), which proposes first where it matches.
    const SpeculativeOptions& speculative = options.speculative;
    const bool dfly2                      = speculative.backend == SpeculativeBackend::DFly2;
    if (speculative.backend != SpeculativeBackend::None && !dfly2) {
        throw std::invalid_argument("Hy4-Flash drafts with its DFly2 draft model (--spec dfly2) or by "
                                    "context lookup (--lookup-ngram)");
    }
    // A context lookup's drafts a round: a verification takes at most eight rows, the anchor and
    // seven drafts; three by default, as on the other families with experts in many layers whose
    // wider default is unmeasured.
    const runtime::LookupWidths lookups =
        runtime::lookup_widths(speculative, 7, Hy4FlashInstance::kCopyDrafts, "Hy4-Flash");
    if (!dfly2 && speculative.draft_tokens != 0) {
        throw std::invalid_argument("Hy4-Flash: --draft-tokens sizes the rounds of --spec dfly2; a "
                                    "context lookup's take --lookup-draft-tokens");
    }
    if (speculative.draft_min_p.value_or(0.0F) != 0 ||
        speculative.mtp_attention_window.value_or(0) != 0 || speculative.ngram_draft_tokens != 0 ||
        speculative.ngram_archive_bytes != 0 ||
        speculative.proposal_head != ProposalHead::Auto ||
        speculative.mtp_policy == MtpDraftPolicy::Adaptive) {
        throw std::invalid_argument("Hy4-Flash has no --adaptive-mtp, --draft-min-p, n-gram copy "
                                    "proposals or archive, --mtp-attention-window or proposal head");
    }
    if (options.kv_cache != KvCacheStorage::BFloat16 &&
        options.kv_cache != KvCacheStorage::Float16) {
        throw std::invalid_argument("Hy4-Flash stores its compressed MLA KV latents in F16 "
                                    "(--kv-dtype bf16 or fp16 only)");
    }
    if (options.interleave_prompts) {
        if (options.tensor_parallel || device.size() != 1) {
            throw std::invalid_argument(
                "Hy4-Flash: --interleave-prompts pauses prompt steps on one device");
        }
        if (options.kv_page_budget_mib != 0) {
            throw std::invalid_argument(
                "Hy4-Flash: --interleave-prompts cannot use --kv-page-budget");
        }
        if (options.expert_residency == ExpertResidency::Device) {
            throw std::invalid_argument(
                "Hy4-Flash: --interleave-prompts requires --expert-residency host or disk");
        }
        if (options.expert_cache_bytes) {
            throw std::invalid_argument(
                "Hy4-Flash: --interleave-prompts needs an elastic expert cache, not "
                "--expert-cache-mib");
        }
        if (options.max_concurrency == 1) {
            throw std::invalid_argument(
                "Hy4-Flash: --interleave-prompts requires --max-concurrency at least 2");
        }
        if (dfly2) {
            throw std::invalid_argument(
                "Hy4-Flash: --interleave-prompts supports --spec none or context lookup, not the "
                "DFly2 drafter");
        }
    }
    const auto& hybrid = options.hybrid_experts;
    if (hybrid.mapped_misses || hybrid.tail_skip_rank != 0 || hybrid.prefill_buffers != 0 ||
        hybrid.adaptive_cache) {
        throw std::invalid_argument("Hy4-Flash has no mapped misses, tail skip, prefill buffers or "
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
    const bool offload = options.expert_residency != ExpertResidency::Device;
    if (hot && (!options.tensor_parallel || offload)) {
        throw std::invalid_argument(
            "--expert-placement hot needs --tensor-parallel and the experts "
            "on the devices");
    }
    check_expert_route_bias(options);
    if (options.tensor_parallel ? device.size() < 2 : device.size() != 1) {
        throw std::invalid_argument("Hy4-Flash runs on one device, or divides its routed experts over "
                                    "several with --tensor-parallel");
    }
    const NgramTableOptions& table = options.ngram_table;
    const NgramTableOptions defaults;
    if (table.disabled &&
        (!table.path.empty() || table.residency != defaults.residency || table.io != defaults.io ||
         table.ram_budget_bytes || !table.hot_profile.empty() || table.lock ||
         table.io_depth != defaults.io_depth || table.dedupe != defaults.dedupe ||
         table.read_ahead != defaults.read_ahead)) {
        throw std::invalid_argument("--no-ngram-table excludes the other n-gram table options");
    }
    if (table.residency != NgramResidency::RamHot && !table.hot_profile.empty()) {
        throw std::invalid_argument(
            "--ngram-hot-profile belongs to --ngram-residency ram-hot");
    }
    if (table.residency == NgramResidency::Ram && table.ram_budget_bytes) {
        throw std::invalid_argument("--ngram-ram-mib needs --ngram-residency disk or ram-hot");
    }
    if (table.lock && table.residency == NgramResidency::Disk) {
        throw std::invalid_argument("--ngram-lock needs --ngram-residency ram or ram-hot");
    }
    if (table.io_depth == 0 || table.io_depth > 1024) {
        throw std::invalid_argument("--ngram-io-depth takes 1..1024 reads");
    }
    StartupPhaseScope inspect(options.startup_observer, StartupPhase::ArtifactInspect);
    const artifact::Reader reader(options.artifact_path, {}, weight_source(options));
    if (options.enable_vision && !models::hy4_flash::has_vision(reader)) {
        throw std::invalid_argument("--vision: the artifact holds no Hy4-Flash vision tower; "
                                    "convert the model with vision among its --components and "
                                    "--source vision=MMPROJ.gguf");
    }
    const auto text_cfg =
        models::hy4_flash::parse_text_config(reader.directory().component("text").config);
    std::optional<models::hy4_flash::EngramTableSource> engram_src;
    std::vector<std::uint32_t> hot_rows;
    if (text_cfg.engram.enabled() && !table.disabled) {
        const bool ram_hot = table.residency == NgramResidency::RamHot;
        engram_src         = models::hy4_flash::engram_table_source(
            reader, options.artifact_path, text_cfg, table.path,
            ram_hot && table.hot_profile.empty());
        if (ram_hot && !table.hot_profile.empty()) {
            hot_rows = models::qwen4_exp::read_ngram_profile(table.hot_profile).rows;
        } else if (ram_hot && engram_src->hot_profile) {
            hot_rows = std::move(engram_src->hot_profile->rows);
        } else if (ram_hot) {
            throw std::invalid_argument("--ngram-residency ram-hot needs a profile in the Engram "
                                        "table artifact or --ngram-hot-profile PATH");
        }
    }
    if (dfly2 && !models::hy4_flash::has_dfly2(reader)) {
        throw std::invalid_argument("Hy4-Flash: --spec dfly2 needs an artifact converted with the "
                                    "draft model (--source dfly2=FILE --components text,dfly2,engram)");
    }
    inspect.complete();
    const auto cache_rates = install_device_route_profile_for(
        options, device, reader.directory(), CacheProbe::Images);
    StartupPhaseScope materialize(options.startup_observer, StartupPhase::TargetPlan);
    models::hy4_flash::LoadOptions load{.artifact            = options.artifact_path,
                                        .experts_per_token   = hybrid.experts_per_token,
                                        .experts             = options.expert_residency,
                                        .expert_host_bytes   = options.hybrid_experts.host_bytes,
                                        .expert_locked_bytes = options.hybrid_experts.locked_bytes,
                                        .expert_pinning      = models::expert_pinning(options),
                                        .load_engram         = !table.disabled,
                                        .engram_table        = table.path,
                                        .host_embedding      = options.embedding_residency ==
                                                               EmbeddingResidency::Host,
                                        .dfly2               = dfly2,
                                        .vision              = vision};
    if (options.tensor_parallel && !offload) {
        load.expert_split = options.tensor_split;
        if (load.expert_split.empty()) {
            load.expert_split = models::hy4_flash::default_expert_split(
                reader, rank_free_bytes(device), rank_copy_bandwidth(device),
                options.first_device_reserve_bytes, load.host_embedding, dfly2,
                vision == models::hy4_flash::VisionPlacement::Device);
        }
        if (hot) {
            const std::vector<std::size_t> widths(text_cfg.moe_layer_count(),
                                                  std::size_t(text_cfg.num_experts));
            load.expert_counts =
                models::placement_profile(hybrid.routing_profile, reader.base_artifact_id(), "hy4-flash",
                                          widths, reader.directory().expert_counts);
        }
    }
    auto model = models::hy4_flash::load_model(reader, load, device, &options.startup_observer);
    device.synchronize();
    materialize.complete();
    const auto free_bytes = [&] {
        std::size_t free = 0, total = 0;
        CUDA_CHECK(cudaMemGetInfo(&free, &total));
        return free;
    };
    const std::size_t free_after_weights = free_bytes();

    StartupPhaseScope frontend_phase(options.startup_observer, StartupPhase::FrontendInitialize);
    auto instance = std::make_unique<Hy4FlashInstance>(Hy4FlashInstance{
        .cache_rates = cache_rates,
        .model    = nullptr,
        .frontend = models::qwen3_5::make_frontend(
            model->resources(),
            {.chat_template_path       = options.chat_template_path,
             .architecture             = models::Architecture::Hy4Flash,
             .vision_enabled           = options.enable_vision,
             .max_context              = options.max_context,
             .media_cache_bytes        = options.media_cache_bytes,
             .media_live_bytes         = options.media_live_bytes,
             .media_preprocess_threads = options.media_preprocess_threads,
             .vision_max_merged_tokens = options.vision_max_merged_tokens,
             .vision_min_merged_tokens = options.vision_min_merged_tokens,
             .thinking_budget_message  = options.thinking_budget_message}),
        .executor = nullptr,
        .capacity = options.max_context});
    frontend_phase.complete();
    StartupPhaseScope program(options.startup_observer, StartupPhase::ProgramInitialize);
    models::hy4_flash::ExecutorOptions executor;
    executor.image_blocks = options.context_cache.host_cache_sharing.value();
    if (options.enable_vision) {
        // The most positions of an image's span, fewer with --vision-max-merged.
        executor.image_cells = models::qwen3_5::frontend::HyMediaOptions{}.max_tokens;
        if (options.vision_max_merged_tokens != 0) {
            executor.image_cells = std::min(executor.image_cells, options.vision_max_merged_tokens);
        }
    }
    executor.max_context               = options.max_context;
    executor.sequences                 = std::clamp<std::uint32_t>(options.max_concurrency, 1, kMaximumConcurrency);
    executor.cuda_graphs = resolve_cuda_graphs(options);
    executor.allow_eager_on_oom = options.cuda_graph_mode == CudaGraphMode::Auto;
    // A round verifies up to the draft model's block, or fewer drafts with --draft-tokens.
    std::uint32_t drafter_drafts = 0;
    if (dfly2) {
        const std::uint32_t block = model->dfly2_config()->drafts;
        drafter_drafts            = speculative.draft_tokens != 0 ? speculative.draft_tokens : block;
        if (drafter_drafts > block) {
            throw std::invalid_argument("Hy4-Flash: the draft model proposes " +
                                        std::to_string(block) +
                                        " tokens a round at most (--draft-tokens)");
        }
    }
    executor.dfly2                     = dfly2;
    executor.sampled_drafts            = dfly2 && options.gumbel_sampling;
    executor.draft_tokens              = drafter_drafts;
    executor.lookup_tokens             = lookups.rows;
    // Several requests share a round of few rows: more route to too many experts.
    executor.shared_rows =
        executor.sequences > 1 && std::max(drafter_drafts, lookups.rows) != 0 ? 8 : 0;
    executor.kv_page_budget_bytes      = std::uint64_t(options.kv_page_budget_mib) << 20;
    executor.expert_cache_bytes        = options.expert_cache_bytes;
    executor.interleave_prompts        = options.interleave_prompts;
    executor.expert_dma_share          = hybrid.dma_share;
    if (offload) { executor.expert_split = options.tensor_split; }
    executor.nvfp4_a4                  = !options.nvfp4_w4a16 && !options.nvfp4_w4a8_int;
    executor.expert_cpu_threads        = hybrid.cpu_threads;
    executor.expert_route_bias         = hybrid.route_bias;
    executor.expert_route_bias_prompts = hybrid.route_bias_prompts;
    executor.expert_disk               = {hybrid.mirror, hybrid.direct};
    executor.expert_map                = hybrid.map;
    if (engram_src) {
        executor.engram_table  = engram_src->layout;
        executor.engram_format = engram_src->row_format;
        executor.engram_step_tables = engram_src->step_tables;
        executor.engram_read   = {
              .residency    = table.residency,
              .io           = table.io,
              .budget_bytes = table.ram_budget_bytes.value_or(
                table.residency == NgramResidency::RamHot ? std::uint64_t{4} << 30U : 0),
              .hot_rows  = std::move(hot_rows),
              .lock      = table.lock,
              .depth     = table.io_depth,
              .dedupe    = table.dedupe,
              .zero_rows = options.memory_plan};
    }
    if (options.rope_yarn || options.rope_yarn_factor > 1.0F || options.rope_scaling_factor > 1.0F) {
        throw std::invalid_argument("Hy4-Flash takes no runtime rotation scaling");
    }
    runtime::RopeScalingPlan rope;
    rope.summary.native_context = model->config().max_position_embeddings;
    if (options.max_context > model->config().max_position_embeddings) {
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Warning,
                           "Hy4-Flash: --max-context %u is past the %u positions it was trained on",
                           options.max_context, model->config().max_position_embeddings);
    }
    if (options.expert_residency != ExpertResidency::Device) {
        const std::vector<std::size_t> widths(model->expert_banks().size(),
                                              std::size_t(model->config().num_experts));
        executor.expert_profile =
            models::expert_profile(hybrid.routing_profile, model->info().base_artifact_id, "hy4-flash",
                                   widths, model->info().expert_counts);
    }
    executor.checkpoints = (options.context_cache.enabled || options.structured_output) &&
                           options.purpose == EnginePurpose::Generation;
    for (const std::uint32_t chunk : {2048u, 1024u, 512u}) {
        executor.prefill_chunk = chunk;
        try {
            instance->executor =
                std::make_unique<models::hy4_flash::Executor>(*model, device, executor);
            break;
        } catch (const DeviceMemoryExhausted&) {
            device.activate_rank(0); // the allocation may have failed on another device
            if (chunk == 512) { throw; }
        }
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
    const std::string spans      = instance->executor->prompt_step() > executor.prefill_chunk
                                       ? " block by block in spans of " +
                                             std::to_string(instance->executor->prompt_step()) +
                                             " tokens"
                                       : std::string();
    publish_diagnostic(
        options.diagnostic_observer, DiagnosticLevel::Info,
        "Hy4-Flash: %u sequence(s), prompt chunks of %u tokens%s, F16 MLA+indexer KV "
        "%.0f MiB, workspace %.0f MiB, Engram %s%s",
        executor.sequences, executor.prefill_chunk, spans.c_str(),
        double(instance->executor->memory().kv_bytes) / 1048576.0,
        double(instance->executor->memory().workspace_bytes) / 1048576.0,
        instance->executor->engram_description().c_str(),
        load.host_embedding ? ", token table in mapped host memory" : "");
    if (executor.image_cells != 0) {
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "Hy4-Flash: vision tower %s, encoding on the first device in the prompt "
                           "chunks' workspace (%.0f MiB beside it), up to %u prompt positions per "
                           "image",
                           vision == models::hy4_flash::VisionPlacement::Pinned
                               ? "in pinned host memory"
                               : "in device memory",
                           double(instance->executor->memory().vision_bytes) / 1048576.0,
                           executor.image_cells);
    }
    if (model->expert_parallel()) {
        publish_diagnostic(
            options.diagnostic_observer, DiagnosticLevel::Info,
            "Hy4-Flash: expert parallelism, routed experts by device %s%s",
            models::describe_expert_owners(model->expert_owners(), load.expert_counts).c_str(),
            hot ? " a block, the most routed first" : "");
    }
    if (const auto ends = instance->executor->expert_ends(); !ends.empty()) {
        std::string ranges;
        std::uint32_t first = 0;
        for (const std::uint32_t end : ends) {
            ranges +=
                (ranges.empty() ? "" : ", ") +
                (end == first ? "none" : std::to_string(first) + "-" + std::to_string(end - 1));
            first = end;
        }
        publish_diagnostic(
            options.diagnostic_observer, DiagnosticLevel::Info,
            "Hy4-Flash: expert parallelism, routed experts by device %s, each served "
            "by its own delivery and cache",
            ranges.c_str());
    }
    if (options.expert_residency != ExpertResidency::Device) {
        const auto memory = instance->executor->memory().experts;
        const std::string pinned_end = pinned_block_end_note(model->storage_stats());
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
            "Hy4-Flash: experts in %s, cache %.0f MiB (%u slots), %u layer bank(s) %.0f MiB, "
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
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
            "Hy4-Flash: missing experts %s; cache seeded %s",
            cpu.empty() ? "copied to the GPU"
                        : ("split between copies and " + cpu + (hybrid.dma_share
                               ? " (fixed share)" : " (by measured speeds)")).c_str(),
            executor.expert_profile ? "from --expert-profile" : "by the first requests");
    }
    instance->record_profile = hybrid.record_profile;
    instance->without_table  = table.disabled && text_cfg.engram.enabled();
    if (dfly2) {
        publish_diagnostic(
            options.diagnostic_observer, DiagnosticLevel::Info,
            "Hy4-Flash: DFly2 speculative decoding, up to %u drafts a round while "
            "their confidence is at least %.2f",
            drafter_drafts,
            double(speculative.draft_confidence.value_or(*Hy4FlashInstance::draft_confidence)));
    }
    if (lookups.copies != 0) {
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "Hy4-Flash: context-lookup speculative decoding, %u-token match, up to %u "
                           "drafts a round for a copy and %u for a table's rows",
                           speculative.lookup_ngram, lookups.copies, lookups.rows);
    } else if (lookups.rows != 0) {
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "Hy4-Flash: speculative decoding of a table's rows, up to %u drafts a "
                           "round",
                           lookups.rows);
    }
    ConstructedHy4Flash out;
    const auto& stats              = model->storage_stats();
    out.load.architecture          = std::string(models::architecture_name(models::Architecture::Hy4Flash));
    out.load.model_name            = model->info().name;
    out.load.prefill_signature     = "hy4-flash";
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

} // namespace ninfer::runtime
