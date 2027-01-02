#include "runtime/engine/muse_glimmer_core.h"
#include "models/muse_glimmer/lora.h"

#include "artifact/formats.h"
#include "artifact/reader.h"
#include "core/host_memory.h"
#include "core/startup.h"
#include "core/tensor_parallel.h"
#include "models/expert_parallel.h"
#include "models/kv_storage_name.h"
#include "models/muse_glimmer/kv_format.h"
#include "ninfer/ops/batch_rows.h"
#include "runtime/contract/draft_round.h"
#include "runtime/contract/lookup_draft.h"
#include "runtime/engine/cuda_graph_mode.h"
#include "runtime/engine/diagnostics.h"
#include "runtime/engine/model_instance.h"
#include "runtime/engine/weight_source.h"

#include <algorithm>
#include <chrono>
#include <set>
#include <span>
#include <stdexcept>
#include <variant>

namespace ninfer::runtime {
namespace {

using Clock = std::chrono::steady_clock;

} // namespace

bool is_muse_glimmer_artifact(const std::filesystem::path& path) {
    if (path.extension() != ".ninfer") { return false; }
    std::error_code error;
    if (!std::filesystem::is_regular_file(path, error)) { return false; }
    try {
        const artifact::Reader reader(path);
        return models::muse_glimmer::is_muse_glimmer(reader);
    } catch (const std::exception&) { return false; }
}

bool muse_glimmer_host_embedding(const std::filesystem::path& path) {
    const artifact::Reader reader(path);
    return models::muse_glimmer::host_embedding_suits(reader);
}

ConstructedMuseGlimmer construct_muse_glimmer(const EngineOptions& options, DeviceContext& device) {
    namespace mg     = models::muse_glimmer;
    const auto start = Clock::now();
    if (options.max_context == 0) {
        throw std::invalid_argument("Engine max_context must be nonzero");
    }
    if (options.prefill_stall_budget_ms != 0) {
        throw std::invalid_argument("Muse Glimmer sizes its own prefill steps; "
                                    "--prefill-stall-budget-ms applies to Qwen3.5-family models");
    }
    if (options.tensor_parallel ? device.size() < 2 : device.size() != 1) {
        throw std::invalid_argument("Muse Glimmer runs on one device, or divides its blocks over "
                                    "several with --tensor-parallel");
    }
    const auto& hybrid = options.hybrid_experts;
    if (options.expert_residency != ExpertResidency::Device ||
        options.expert_placement != ExpertPlacement::Contiguous || hybrid.dma_share ||
        hybrid.cpu_threads != 0 || !hybrid.routing_profile.empty() ||
        !hybrid.record_profile.empty() || hybrid.mapped_misses || hybrid.tail_skip_rank != 0 ||
        hybrid.prefill_buffers != 0 || hybrid.adaptive_cache || hybrid.experts_per_token ||
        hybrid.route_bias != 0 || options.expert_cache_bytes.has_value()) {
        throw std::invalid_argument("Muse Glimmer is dense: it takes no expert options");
    }
    // The release's drafter is the artifact's `dflash2` component; a context lookup verifies beside
    // it or alone.
    const SpeculativeOptions& speculative = options.speculative;
    const bool dflash2 = speculative.backend == SpeculativeBackend::DFlash2;
    if (speculative.backend != SpeculativeBackend::None && !dflash2) {
        throw std::invalid_argument("Muse Glimmer drafts with its DFlash2 drafter (--spec dflash2) "
                                    "or by context lookup (--lookup-ngram)");
    }
    const runtime::LookupWidths lookups = runtime::lookup_widths(speculative, mg::Executor::kMaxLookupDrafts,
                                    SpeculativeOptions::kAutomaticLookupDraftTokens, "Muse Glimmer");
    if (!dflash2 && speculative.draft_tokens != 0) {
        throw std::invalid_argument("Muse Glimmer: --draft-tokens sizes the DFlash2 drafter's "
                                    "rounds; a context lookup's take --lookup-draft-tokens");
    }
    if ((speculative.draft_min_p.value_or(0.0F) != 0 && !dflash2) ||
        speculative.mtp_attention_window.value_or(0) != 0 ||
        (speculative.ngram_draft_tokens != 0 && !dflash2) ||
        speculative.ngram_archive_bytes != 0 || speculative.draft_experts ||
        !speculative.draft_model.empty() ||
        speculative.proposal_head == ProposalHead::Optimized ||
        (speculative.mtp_policy == MtpDraftPolicy::Adaptive && !dflash2)) {
        throw std::invalid_argument("Muse Glimmer has no MTP block, n-gram copy proposals or "
                                    "archive, draft model or proposal head; --draft-min-p and "
                                    "--adaptive-mtp apply with --spec dflash2");
    }
    const float floor = speculative.draft_min_p.value_or(0.0F);
    if (!(floor >= 0.0F && floor <= 1.0F)) {
        throw std::invalid_argument("Muse Glimmer: --draft-min-p must lie in [0,1]");
    }
    // The full-attention blocks carry no rotation and the sliding ones never rotate a distance past
    // their window, so no position takes scaling.
    if (options.rope_yarn || options.rope_yarn_factor > 1.0F || options.rope_scaling_factor > 1.0F) {
        throw std::invalid_argument("Muse Glimmer takes no rotation scaling: its full-attention "
                                    "blocks have no rotary positions");
    }
    // The tower runs on the GPU, its block matrices on the device or streamed from pinned host
    // memory (--vision-residency overlay).
    if (options.enable_vision && options.vision_residency == VisionResidency::Cpu) {
        throw std::invalid_argument("Muse Glimmer's vision tower runs on the GPU "
                                    "(--vision-residency resident|overlay)");
    }
    const mg::KvFormat kv = mg::kv_format(options.kv_cache);
    if (speculative.draft_gemv_order &&
        (options.tensor_parallel || kv.quantized() || kv.sealed() ||
         (options.nvfp4_w4a8_int && !options.nvfp4_w4a16))) {
        throw std::invalid_argument(
            "--draft-gemv-order requires one GPU, unsealed F16 KV and W4A16 decode");
    }
    if (speculative.draft_tree && (options.tensor_parallel || kv.sealed() ||
                                   options.kv_transforms.center != KvCenter::Off)) {
        throw std::invalid_argument("--draft-tree requires one GPU and an unsealed KV format "
                                    "without --kv-center");
    }
    StartupPhaseScope inspect(options.startup_observer, StartupPhase::ArtifactInspect);
    const artifact::Reader reader(options.artifact_path, {}, weight_source(options));
    inspect.complete();
    if (!options.lora_adapters.empty() && mg::has_ablation(reader)) {
        throw std::invalid_argument(
            "Muse Glimmer: --lora requires a base artifact without embedded ablation");
    }
    if (dflash2 && !mg::has_dflash2(reader)) {
        throw std::invalid_argument("--spec dflash2: the artifact carries no DFlash2 drafter");
    }
    if (options.enable_vision && !mg::has_vision(reader)) {
        throw std::invalid_argument("--vision: the artifact carries no vision tower");
    }
    const bool rank_profiles = options.tensor_parallel && (options.device_profile == "auto" || options.device_profile == "startup");
    DeviceRates cache_rates;
    if (!rank_profiles) {
        cache_rates = install_device_route_profile_for(
            options, device, reader.directory(), CacheProbe::Images);
    }
    StartupPhaseScope materialize(options.startup_observer, StartupPhase::TargetPlan);
    mg::LoadOptions load{.artifact       = options.artifact_path,
                         .vision         = options.enable_vision,
                         .vision_overlay = options.enable_vision &&
                                           options.vision_residency == VisionResidency::Overlay,
                         .dflash2        = dflash2,
                         .host_embedding = options.embedding_residency == EmbeddingResidency::Host};
    // Tensor parallelism: each device's KV heads and run of the MLP rows. Without --tensor-split
    // each takes a share of its speed that fits beside what it holds (rank 0: the token table
    // unless host memory holds it, the vision tower, and the head and the drafter where the ranks
    // do not divide them).
    if (options.tensor_parallel) {
        const bool divided = mg::divides_head(device.size(), dflash2);
        load.tensor_split = options.tensor_split;
        if (load.tensor_split.empty()) {
            load.tensor_split = models::default_expert_split(
                reader,
                [&](std::string_view name) {
                    return (name.starts_with("text/") &&
                            !(load.host_embedding && name == "text/token_embedding")) ||
                           name.starts_with("ablation/") ||
                           (dflash2 && name.starts_with("dflash2/")) ||
                           (options.enable_vision && name.starts_with("vision/"));
                },
                [&](std::string_view name) {
                    return name.starts_with("text/layers/") ||
                           (divided &&
                            (name == "text/output_head" || name.starts_with("dflash2/layers/")));
                },
                rank_free_bytes(device), rank_copy_bandwidth(device));
        }
        if (load.tensor_split.size() != device.size()) {
            throw std::invalid_argument("--tensor-split: one share per device");
        }
    }
    auto model = mg::load_model(reader, load, device, &options.startup_observer);
    device.synchronize();
    if (rank_profiles || (options.tensor_parallel && options.device_profile == "calibrate")) {
        const auto rates = install_device_route_profile_for(
            options, device, reader.directory(), rank_profiles ? CacheProbe::Images : CacheProbe::None,
            model->weight_data());
        if (rank_profiles) { cache_rates = rates; }
    }
    materialize.complete();
    // A round's drafts: the drafter's whole block less its anchor (at most kMaxDrafts) unless
    // --draft-tokens asks for fewer.
    const std::uint32_t most_drafts =
        dflash2 ? std::min<std::uint32_t>(mg::Executor::kMaxDrafts,
                                          model->dflash2_config()->block_size - 1)
                : 0;
    const std::uint32_t draft_tokens =
        speculative.draft_tokens != 0 ? speculative.draft_tokens : most_drafts;
    if (dflash2 && draft_tokens > most_drafts) {
        throw std::invalid_argument("Muse Glimmer verifies 1 to " + std::to_string(most_drafts) +
                                    " DFlash2 drafts a round (--draft-tokens)");
    }
    // A round of several requests verifies up to as many rows as a decode call takes; the Engine
    // plans how many each request's drafts are worth, within --batch-draft-tokens.
    const std::uint32_t most_shared = std::max(draft_tokens, lookups.rows);
    const std::uint32_t shared_rows =
        options.max_concurrency > 1 && most_shared != 0
            ? std::min(std::min(options.max_concurrency, mg::Executor::kMaxDraftedSequences) *
                           (most_shared + 1),
                       std::uint32_t(ops::kMaximumDecodeRows))
            : 0;
    const auto free_bytes = [] {
        std::size_t free = 0, total = 0;
        CUDA_CHECK(cudaMemGetInfo(&free, &total));
        return free;
    };
    const std::size_t free_after_weights = free_bytes();
    // A binding spans logical elements. Count each packed device allocation once,
    // including the planes and padding shared by bindings of the same parent.
    std::uint64_t drafter_bytes = 0;
    std::set<const void*> counted;
    for (const auto& weight : model->weight_data()) {
        if (!weight.name.starts_with("dflash2/")) { continue; }
        for (const auto& part : weight.view.parts) {
            if (counted.insert(part.parent->data).second) {
                drafter_bytes += part.parent->geometry.bytes;
            }
        }
    }

    // The rows of the largest image and of a video's largest pair of frames: the release's cell
    // budgets (processor_config.json), within the context and --vision-max-merged-tokens, which
    // the frontend applies alike.
    const std::uint32_t media_bound =
        options.vision_max_merged_tokens
            ? std::min(options.vision_max_merged_tokens, options.max_context)
            : options.max_context;
    const models::qwen3_5::MuseMediaCells cells =
        options.enable_vision ? models::qwen3_5::muse_media_cells(model->resources(), media_bound)
                              : models::qwen3_5::MuseMediaCells{};
    const std::uint32_t image_cells = cells.image, frame_cells = cells.frame;
    std::shared_ptr<models::qwen3_5::Steering> steering;
    std::shared_ptr<const mg::Lora> lora;
    if (!options.lora_adapters.empty()) {
        steering = std::make_shared<models::qwen3_5::Steering>();
        lora     = std::make_shared<const mg::Lora>(
            mg::load_lora(options.lora_adapters, model->config(), *steering));
    }
    StartupPhaseScope frontend_phase(options.startup_observer, StartupPhase::FrontendInitialize);
    auto instance = std::make_unique<MuseGlimmerInstance>(MuseGlimmerInstance{
        .cache_rates = cache_rates,
        .model    = nullptr,
        .frontend = models::qwen3_5::make_frontend(
            model->resources(), {.chat_template_path       = options.chat_template_path,
                                 .architecture             = models::Architecture::MuseGlimmer,
                                 .vision_enabled           = options.enable_vision,
                                 .max_context              = options.max_context,
                                 .media_cache_bytes        = options.media_cache_bytes,
                                 .media_live_bytes         = options.media_live_bytes,
                                 .media_preprocess_threads = options.media_preprocess_threads,
                                 .vision_max_merged_tokens = media_bound,
                                 .vision_min_merged_tokens = options.vision_min_merged_tokens,
                                 .thinking_budget_message  = options.thinking_budget_message,
                                 .steering                 = steering}),
        .executor = nullptr,
        .capacity = options.max_context});
    frontend_phase.complete();
    StartupPhaseScope program(options.startup_observer, StartupPhase::ProgramInitialize);
    mg::ExecutorOptions executor;
    if (lora) {
        executor.lora          = std::move(lora);
        instance->default_lora = models::qwen3_5::resolve_lora_scales(*steering, std::nullopt);
        instance->default_lora_key =
            models::qwen3_5::lora_identity(*steering, instance->default_lora);
    }
    executor.image_blocks  = options.context_cache.host_cache_sharing.value();
    executor.max_context   = options.max_context;
    executor.sequences     = std::clamp<std::uint32_t>(options.max_concurrency, 1, kMaximumConcurrency);
    executor.cuda_graphs      = resolve_cuda_graphs(options);
    executor.allow_eager_on_oom = options.cuda_graph_mode == CudaGraphMode::Auto;
    executor.draft_tokens  = draft_tokens;
    executor.lookup_tokens = lookups.rows;
    executor.shared_rows      = shared_rows;
    executor.dflash2       = dflash2;
    executor.draft_tree    = speculative.draft_tree;
    executor.draft_gemv_order = speculative.draft_gemv_order;
    executor.nvfp4_a4      = !options.nvfp4_w4a16 && !options.nvfp4_w4a8_int;
    executor.nvfp4_int8    = options.nvfp4_w4a8_int && !options.nvfp4_w4a16;
    executor.int4_int8     = options.int4_w4a8 && mg::has_packed_int4_text(reader);
    // --fast-prefill, --prefill-cublas: the wide prompt passes' NVFP4 matrices as int8 through
    // cuBLAS (docs/muse-glimmer.md#fast-prefill), whatever route the other passes take, unless
    // --nvfp4-w4a16 asks for BF16 activations in all of them. On Ada --fast-prefill alone means the
    // int8 tensor cores, slower than cuBLAS (an RTX 4090: 3,020 tok/s against 4,890, the default
    // 2,500) at a quarter of its loss.
    const bool ada = device.compute_capability() == 89;
    executor.fast_prefill =
        (options.prefill_cublas || (options.fast_prefill && !ada)) && !options.nvfp4_w4a16;
    executor.fast_prefill_attention  = options.prefill_cublas_projections;
    const bool gguf_text             = mg::has_gguf_text(reader);
    executor.fast_prefill_int8_cores = options.fast_prefill && ada && !options.prefill_cublas &&
                                       !gguf_text && !mg::has_packed_int4_text(reader) &&
                                       !options.nvfp4_w4a16 && !options.nvfp4_w4a8_int;
    // Before Ada the vector kernels take six to eight rows of these blocks slower than the matrix
    // kernels take nine: with fixed widths of 4, 5, 7 and 8 drafts an RTX 3090 decoded code at
    // 102.1, 94.9, 92.1 and 105.1 tok/s and a story at 66.2, 57.5, 50.7 and 55.3.
    if (gguf_text && device.compute_capability() < 89) { instance->costly_drafts = {5, 7}; }
    executor.kv_transforms = options.kv_transforms;
    executor.kv_cache      = options.kv_cache;
    executor.tensor_transport       = options.tensor_parallel_transport;
    executor.tensor_prompt_partials = options.tensor_parallel_prompt_partials;
    executor.kv_page_budget_bytes = std::uint64_t(options.kv_page_budget_mib) << 20;
    executor.image_cells   = image_cells;
    executor.frame_cells   = frame_cells;
    executor.embeddings =
        models::qwen3_5::VisionEmbeddings(instance->frontend.vision_embedding_cache(), options);
    // Causal scoring keeps no context between requests.
    executor.checkpoints =
        options.context_cache.enabled && options.purpose == EnginePurpose::Generation;
    // Prompt chunks of 2048 tokens unless --prefill-chunk asks for fewer (at most 4096): a device
    // without room for the chunk's workspace takes the widest of 1024 and 512 that fits. The int8
    // matrices of fast_prefill go only where no chunk leaves them room, before the Engine gives up
    // an automatic drafter or a resident vision tower.
    const std::uint32_t widest =
        options.prefill_chunk != 0 ? std::clamp<std::uint32_t>(options.prefill_chunk, 512, 4096)
                                   : 2048U;
    bool int8_room = true;
    for (std::uint32_t chunk = widest;; chunk = std::max(512U, chunk / 2)) {
        executor.prefill_chunk = chunk;
        try {
            instance->executor = std::make_unique<mg::Executor>(*model, device, executor);
            break;
        } catch (const mg::InsufficientMemory&) {
            if (chunk > 512) { continue; }
            if (!executor.fast_prefill) { throw; }
            executor.fast_prefill = false;
            int8_room             = false;
            chunk                 = 2 * widest;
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
    const auto memory            = instance->executor->memory();
    publish_diagnostic(
        options.diagnostic_observer, DiagnosticLevel::Info,
        "Muse Glimmer: %u sequence(s), prompt chunks of %u tokens, %s KV %.0f MiB, "
        "workspace %.0f MiB%s%s",
        executor.sequences, executor.prefill_chunk,
        kv.quantized() || kv.sealed() ? models::kv_storage_name(options.kv_cache) : "F16",
        double(memory.kv_bytes) / 1048576.0, double(memory.workspace_bytes) / 1048576.0,
        load.host_embedding ? ", token table in mapped host memory" : "",
        model->ablation() ? ", the artifact's ablation applied"
        : steering        ? ", direction LoRA loaded"
                          : "");
    if (model->ranks() > 1) {
        std::string shares;
        for (std::size_t r = 0; r < model->ranks(); ++r) {
            const mg::TensorShare& share = model->share(r);
            shares += (r == 0 ? "" : "; ") + std::string("GPU ") +
                      std::to_string(device.rank(r).device) + ": KV heads " +
                      (share.attends() ? std::to_string(share.kv_head_begin) + "-" +
                                             std::to_string(share.kv_head_end - 1)
                                       : std::string("none")) +
                      ", MLP rows " + std::to_string(share.mlp_begin) + "-" +
                      std::to_string(share.mlp_end - 1);
            if (model->head_divided()) {
                shares += ", head rows " + std::to_string(share.head_begin) + "-" +
                          std::to_string(share.head_end - 1);
            }
        }
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "Muse Glimmer: tensor parallel over %zu devices (%s exchange); %s",
                           model->ranks(),
                           tensor_parallel_transport_name(options.tensor_parallel_transport),
                           shares.c_str());
    }
    if (memory.vision_encode_bytes != 0 && memory.vision_window_bytes != 0) {
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "Muse Glimmer: vision tower blocks in pinned memory (%.0f MiB), "
                           "streamed through a %.0f MiB window; images up to %u rows and video "
                           "frame pairs up to %u; encode workspace %.0f MiB",
                           double(memory.vision_pinned_bytes) / 1048576.0,
                           double(memory.vision_window_bytes) / 1048576.0, image_cells,
                           frame_cells, double(memory.vision_encode_bytes) / 1048576.0);
    } else if (memory.vision_encode_bytes != 0) {
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "Muse Glimmer: vision tower resident, images up to %u rows and video "
                           "frame pairs up to %u; encode workspace %.0f MiB",
                           image_cells, frame_cells, double(memory.vision_encode_bytes) / 1048576.0);
    }
    if (options.int4_w4a8) {
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           executor.int4_int8
                               ? "Muse Glimmer: INT8 activations for the packed INT4 weights "
                                 "(--int4-w4a8)"
                               : "Muse Glimmer: --int4-w4a8 does not apply: the text blocks are not "
                                 "packed INT4 in the tensor cores' order (fractional_q4_g256_mma)");
    }
    if (options.fast_prefill || options.prefill_cublas) {
        const char* outcome =
            instance->executor->int8_prompts() ? "wide prompt passes in int8 through cuBLAS"
            : executor.fast_prefill_int8_cores
                ? "prompt passes on the int8 tensor cores (--fast-prefill); --prefill-cublas is "
                  "faster and costs more quality"
            : !int8_room ? "--fast-prefill is off: its int8 matrices need more device memory than "
                           "is free; lower --max-context or --max-concurrency"
            : options.nvfp4_w4a16 ? "--fast-prefill does not apply beside --nvfp4-w4a16, which "
                                    "keeps every activation BF16"
            : gguf_text           ? "--fast-prefill does not apply to a GGUF's text blocks "
                                    "(--gguf-shared-scales does)"
            : mg::has_packed_int4_text(reader)
                ? "--fast-prefill does not apply to packed INT4 text blocks (--int4-w4a8 does)"
            : options.nvfp4_w4a8_int && ada
                ? "--fast-prefill adds nothing to --nvfp4-w4a8-int here; --prefill-cublas does"
                : "--fast-prefill does not apply: it takes NVFP4 text blocks on cards from Turing "
                  "to Ada";
        publish_diagnostic(options.diagnostic_observer,
                           int8_room ? DiagnosticLevel::Info : DiagnosticLevel::Warning,
                           "Muse Glimmer: %s", outcome);
    }
    if (lookups.copies != 0) {
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "Muse Glimmer: context-lookup speculative decoding, %u-token match, up "
                           "to %u drafts a round for a copy and %u for a table's rows",
                           speculative.lookup_ngram, lookups.copies, lookups.rows);
    }
    if (dflash2) {
        publish_diagnostic(
            options.diagnostic_observer, DiagnosticLevel::Info,
            "Muse Glimmer: DFlash2 drafter, up to %u drafts a round%s; weights "
            "%.0f MiB, ring, features and workspace %.0f MiB%s",
            draft_tokens, lookups.copies != 0 ? " where no context lookup matches" : "",
            double(drafter_bytes) / 1048576.0, double(memory.drafter_bytes) / 1048576.0,
            model->head_divided() ? ", divided over the devices" : "");
    }
    if (dflash2 && speculative.ngram_draft_tokens != 0) {
        // --spec dflash2 turns n-gram copy proposals on by default (the Qwen3.5-core models');
        // Muse Glimmer drafts with the drafter and context lookup only, as Inkling 2 does.
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "Muse Glimmer drafts with its drafter and context lookup "
                           "(--lookup-ngram); n-gram copy proposals (--ngram-draft-tokens) are "
                           "not available for it");
    }
    ConstructedMuseGlimmer out;
    const auto& stats         = model->storage_stats();
    out.load.architecture     = std::string(models::architecture_name(models::Architecture::MuseGlimmer));
    out.load.model_name       = model->info().name;
    out.load.prefill_signature = "muse_glimmer";
    std::set<std::string> formats;
    for (const auto& weight : model->weight_data()) {
        for (const auto& part : weight.view.parts) {
            formats.emplace(artifact::format_name(part.parent->geometry.format));
        }
    }
    out.load.weight_formats.assign(formats.begin(), formats.end());
    out.load.load_seconds         = std::chrono::duration<double>(Clock::now() - start).count();
    out.load.upload_seconds       = stats.upload_seconds;
    out.load.artifact_bytes_read  = stats.read_bytes;
    out.load.host_to_device_bytes = stats.h2d_bytes;
    out.load.peak_staging_bytes   = stats.peak_staging_bytes;
    out.load.pinned_weight_bytes  = stats.pinned_bytes;
    out.load.device_object_count  = stats.device_object_count;
    out.load.host_object_count    = stats.host_object_count;
    out.load.rope.native_context  = model->config().max_position_embeddings;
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
