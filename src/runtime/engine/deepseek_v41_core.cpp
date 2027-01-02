#include "runtime/engine/deepseek_v41_core.h"

#include "artifact/formats.h"
#include "artifact/reader.h"
#include "core/startup.h"
#include "core/tensor_split.h"
#include "models/direction.h"
#include "models/expert_profile.h"
#include "models/qwen3_5/frontend/steering.h"
#include "runtime/contract/lookup_draft.h"
#include "runtime/contract/rope_scaling.h"
#include "runtime/engine/cuda_graph_mode.h"
#include "runtime/engine/diagnostics.h"
#include "runtime/engine/host_memory.h"
#include "runtime/engine/model_instance.h"
#include "runtime/engine/pinned_block.h"
#include "runtime/engine/weight_source.h"

#include <algorithm>
#include <bit>
#include <cstdio>
#include <optional>
#include <set>
#include <stdexcept>
#include <string_view>

namespace ninfer::runtime {
namespace {

using Clock = std::chrono::steady_clock;

double seconds(Clock::time_point from, Clock::time_point to) {
    return std::chrono::duration<double>(to - from).count();
}

// The decoding requests DSpark drafts for at most: four at once decoded 206.7 tok/s together on an
// RTX PRO 6000 with rounds for all of them and 203.9 with the plain steps they take past two.
constexpr std::size_t kDSparkRequests = 2;

// A DSpark round verifies the drafts while each one's confidence is at least this, unless
// --draft-confidence sets another floor: Strata's default for the release's drafter, or a higher
// one where most routed experts are read from the artifact's files, whose reads a failed draft adds.
// Seven greedy answers of the 1214 GSQ-RCO IQ1_M: with host experts an RTX PRO 6000 decoded 1.6 to
// 17.6% and an RTX 5090 1.6 to 22.8% faster with 0.5 than with 0.7, and an RTX 4090 as fast (-6.8 to
// 7.8%); with disk experts the RTX PRO 6000, whose cache held 72% of them, up to 16.9% faster (-0.4%
// once) and the RTX 5090, whose cache held 13%, 3.0 to 10.6% slower.
float dspark_confidence_floor(const EngineOptions& options, const ExpertDeliveryMemory& experts) {
    constexpr float kFloor = 0.5F, kReadingFloor = 0.7F;
    const bool reads = options.expert_residency == ExpertResidency::Disk &&
                       2ULL * experts.cache_slots < experts.experts;
    return options.speculative.draft_confidence.value_or(reads ? kReadingFloor : kFloor);
}

// What the state of a run holds past the model and the KV format (DeepSeekV41Instance::state_form):
// a loop adapter (in the artifact's identity, an overlay's included) changes the states with its
// passes, LoopCD-Hidden's weight and reference, its halting threshold and the tokens it applies to.
// A state computed without the Engram table differs from one computed with it.
std::string state_form(const models::deepseek_v41::Model& model, const EngineOptions& options) {
    std::string form;
    if (model.dspine() != nullptr) { form += "-dspine" + model.dspine()->artifact_hex(); }
    if (const auto& run = model.config().loop; run && run->looping()) {
        form += "-loop" + std::to_string(run->passes) + "-cd" +
                std::to_string(std::bit_cast<std::uint32_t>(run->cd_omega)) +
                (run->cd_reference_first ? "f" : "p");
        if (run->halts()) {
            form += "-halt" + std::to_string(std::bit_cast<std::uint32_t>(run->halt_threshold)) +
                    (options.loop_depth.early_exit ? "-exit" : "");
        }
        if (options.loop_depth.scope == LoopScope::Thinking) { form += "-think"; }
    }
    if (options.first_token_expert_guard) { form += "-bosguard"; }
    if (options.ngram_table.disabled) { form += "-notable"; }
    return form;
}

// The tokens that open a reasoning and that end it: </think>, a user's turn and the end of a turn,
// as the adapters' releases follow them.
LoopScopeMarkers loop_scope_markers(const models::qwen3_5::Frontend& frontend) {
    const auto marker = [&](std::string_view text) {
        const std::vector<TokenId> ids = frontend.tokenize_text(text);
        if (ids.size() != 1) {
            throw std::invalid_argument("--loop-scope thinking: the tokenizer lacks " +
                                        std::string(text));
        }
        return ids.front();
    };
    return {.open  = marker("<think>"),
            .close = {marker("</think>"), marker("<｜User｜>"),
                      marker("<｜end▁of▁sentence｜>")}};
}

} // namespace

bool is_deepseek_v41_artifact(const std::filesystem::path& path) {
    if (path.extension() != ".ninfer") { return false; }
    std::error_code error;
    if (!std::filesystem::is_regular_file(path, error)) { return false; }
    std::optional<artifact::Reader> reader;
    try {
        reader.emplace(path);
    } catch (const std::exception&) { return false; }
    if (models::deepseek_v41::is_engram_table_artifact(*reader)) {
        throw std::invalid_argument(path.string() +
                                    " is a DeepSeek-V4.1 Engram table, not a model; pass it with "
                                    "--ngram-table next to the model");
    }
    return models::deepseek_v41::is_deepseek_v41(*reader);
}

ConstructedDeepSeekV41 construct_deepseek_v41(const EngineOptions& options, DeviceContext& device) {
    const auto start = Clock::now();
    if (options.max_context == 0) {
        throw std::invalid_argument("Engine max_context must be nonzero");
    }
    if (options.prefill_stall_budget_ms != 0) {
        throw std::invalid_argument("DeepSeek-V4.1-Flash sizes its own prefill steps; --prefill-stall-budget-ms "
                                    "applies to Qwen3.5-family models");
    }
    // The release's vision tower (the artifact's `vision` component, --vision): its matrices on the
    // device, or in pinned host memory through a window of two device slots (--vision-residency
    // overlay).
    auto vision = models::deepseek_v41::VisionPlacement::None;
    if (options.enable_vision) {
        switch (options.vision_residency) {
        case VisionResidency::Resident:
            vision = models::deepseek_v41::VisionPlacement::Device;
            break;
        case VisionResidency::Overlay:
            vision = models::deepseek_v41::VisionPlacement::Pinned;
            break;
        case VisionResidency::Cpu:
            throw std::invalid_argument("DeepSeek-V4.1's vision tower runs on the GPU "
                                        "(--vision-residency resident|overlay)");
        }
    }
    // A speculative round verifies what the release's DSpark drafter proposes (--spec dspark, an
    // artifact converted with it), what a standalone DSpine drafter does (--spec dspine
    // --draft-model) or what a context lookup does (--lookup-ngram), which proposes first where it
    // matches beside a drafter.
    const SpeculativeOptions& speculative = options.speculative;
    const bool dspark = speculative.backend == SpeculativeBackend::DSpark;
    const bool dspine = speculative.backend == SpeculativeBackend::DSpine;
    if (speculative.backend != SpeculativeBackend::None && !dspark && !dspine) {
        throw std::invalid_argument("DeepSeek-V4.1 drafts with its DSpark drafter (--spec dspark), a "
                                    "DSpine drafter (--spec dspine --draft-model) or by context "
                                    "lookup (--lookup-ngram)");
    }
    // A context lookup's drafts a round, apart from the drafter's: a verification takes at most
    // eight rows, the anchor and seven drafts. Three by default, the width measured on it.
    const runtime::LookupWidths lookups = runtime::lookup_widths(
        speculative, 7, SpeculativeOptions::kNarrowLookupDraftTokens, "DeepSeek-V4.1");
    if (dspine && (speculative.draft_tokens == 0 || speculative.draft_tokens > 7)) {
        throw std::invalid_argument("DeepSeek-V4.1 verifies 1 to 7 drafts a round (--draft-tokens)");
    }
    if (!dspine && !dspark && speculative.draft_tokens != 0) {
        throw std::invalid_argument("DeepSeek-V4.1: --draft-tokens sizes a drafter's rounds; a "
                                    "context lookup's take --lookup-draft-tokens");
    }
    if ((speculative.draft_min_p.value_or(0.0F) != 0 && !dspine) ||
        speculative.mtp_attention_window.value_or(0) != 0 || speculative.ngram_draft_tokens != 0 ||
        speculative.ngram_archive_bytes != 0 ||
        speculative.proposal_head == ProposalHead::Optimized ||
        (speculative.proposal_head != ProposalHead::Auto && !dspine) ||
        speculative.mtp_policy == MtpDraftPolicy::Adaptive) {
        throw std::invalid_argument("DeepSeek-V4.1 has no --adaptive-mtp, n-gram copy proposals or "
                                    "archive, --mtp-attention-window or proposal head, and "
                                    "--draft-min-p only with --spec dspine");
    }
    if (options.kv_cache != KvCacheStorage::BFloat16) {
        throw std::invalid_argument("DeepSeek-V4.1 keeps its attention caches in the release's "
                                    "FP8/FP4 codes, which its attention arithmetic defines "
                                    "(--kv-dtype bf16, the default, only)");
    }
    const auto& hybrid = options.hybrid_experts;
    if (hybrid.mapped_misses || hybrid.tail_skip_rank != 0 || hybrid.prefill_buffers != 0 ||
        hybrid.adaptive_cache) {
        throw std::invalid_argument("DeepSeek-V4.1 has no mapped misses, tail skip, prefill buffers "
                                    "or adaptive expert cache (Qwen3.8-Flash-Next options)");
    }
    if (options.expert_residency == ExpertResidency::Device &&
        (hybrid.dma_share || hybrid.cpu_threads != 0 || !hybrid.routing_profile.empty() ||
         !hybrid.record_profile.empty())) {
        throw std::invalid_argument("expert DMA shares, CPU threads and routing profiles require "
                                    "host or disk experts (--expert-residency host|disk)");
    }
    check_expert_route_bias(options);
    const bool interleaves = interleaves_prompts(options, device, "DeepSeek-V4.1",
                                                 dspine ? "the DSpine drafter" : "");
    if (options.tensor_parallel ? device.size() < 2 : device.size() != 1) {
        throw std::invalid_argument("DeepSeek-V4.1 runs on one device, or divides its routed "
                                    "experts over several with --tensor-parallel");
    }
    if (options.tensor_parallel && options.expert_residency == ExpertResidency::Device) {
        throw std::invalid_argument("--tensor-parallel divides DeepSeek-V4.1's experts over the "
                                    "devices from host memory or the files "
                                    "(--expert-residency host|disk)");
    }
    if (options.rope_yarn || options.rope_yarn_factor > 1.0F || options.rope_scaling_factor > 1.0F) {
        throw std::invalid_argument("DeepSeek-V4.1 takes no rotation scaling: its compressed "
                                    "blocks carry the release's own YaRN");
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
    // A loop adapter overlay joins the artifact's directory: its `loop` component replaces the
    // artifact's (artifact::Reader).
    std::vector<std::filesystem::path> overlays;
    if (!options.loop_depth.adapter.empty()) { overlays.push_back(options.loop_depth.adapter); }
    const artifact::Reader reader(options.artifact_path, overlays, weight_source(options));
    const auto text = models::deepseek_v41::parse_text_config(reader.directory(), options.loop_depth);
    if (dspark && !models::deepseek_v41::has_dspark(reader)) {
        throw std::invalid_argument("DeepSeek-V4.1: --spec dspark needs an artifact converted with "
                                    "the DSpark drafter (--components text,dspark)");
    }
    if (options.enable_vision && !models::deepseek_v41::has_vision(reader)) {
        throw std::invalid_argument("--vision: the artifact holds no DeepSeek-V4.1 vision tower "
                                    "(convert with --components text,dspark,vision)");
    }
    // The Engram table, and the hot-row profile of a ram-hot table, are located before anything
    // loads, so a model without them fails at once.
    std::optional<models::qwen4_exp::NgramTableLayout> engram;
    QType engram_format = QType::GGUF_IQ4_NL;
    std::vector<std::uint32_t> hot_rows;
    if (!table.disabled) {
        const bool ram_hot = table.residency == NgramResidency::RamHot;
        auto source        = models::deepseek_v41::engram_table_source(
            reader, options.artifact_path, text, table.path, ram_hot && table.hot_profile.empty());
        if (ram_hot && !table.hot_profile.empty()) {
            auto profile = models::qwen4_exp::read_ngram_profile(table.hot_profile);
            models::deepseek_v41::check_engram_profile(profile, reader, text, table.hot_profile);
            hot_rows = std::move(profile.rows);
        } else if (ram_hot && source.hot_profile) {
            hot_rows = std::move(source.hot_profile->rows);
        } else if (ram_hot) {
            throw std::invalid_argument("--ngram-residency ram-hot needs a profile in the Engram "
                                        "table artifact or --ngram-hot-profile PATH "
                                        "(ninfer-ngram-profile makes one)");
        }
        engram        = std::move(source.layout);
        engram_format = source.row_format;
    }
    inspect.complete();
    const auto cache_rates = install_device_route_profile_for(
        options, device, reader.directory(), CacheProbe::Images);
    StartupPhaseScope materialize(options.startup_observer, StartupPhase::TargetPlan);
    auto model = models::deepseek_v41::load_model(
        reader,
        {.artifact = options.artifact_path,
         .experts_per_token = hybrid.experts_per_token,
         .experts  = options.expert_residency,
         .expert_host_bytes = options.hybrid_experts.host_bytes,
         .expert_locked_bytes = options.hybrid_experts.locked_bytes,
         .expert_pinning = models::expert_pinning(options),
         .dspark   = dspark,
         .draft_experts = speculative.draft_experts,
         .vision   = vision,
         .dspine   = dspine ? std::filesystem::path(speculative.draft_model)
                            : std::filesystem::path(),
         .loop_depth = options.loop_depth},
        device, &options.startup_observer);
    // An image's span takes the release's 1024 prompt positions at most, fewer with
    // --vision-max-merged.
    std::uint32_t vision_budget = 0;
    if (vision != models::deepseek_v41::VisionPlacement::None) {
        vision_budget = model->vision_config()->max_image_tokens;
        if (options.vision_max_merged_tokens != 0) {
            vision_budget = std::min(vision_budget, options.vision_max_merged_tokens);
        }
    }
    // The drafter proposes its block's drafts a round, or fewer with --draft-tokens.
    std::uint32_t drafts = dspine ? speculative.draft_tokens : 0;
    if (dspark) {
        const std::uint32_t block = model->dspark_config()->block_size;
        drafts = speculative.draft_tokens != 0 ? speculative.draft_tokens : block;
        if (drafts > std::min<std::uint32_t>(block, 7)) {
            throw std::invalid_argument("DeepSeek-V4.1: --spec dspark verifies 1 to " +
                                        std::to_string(std::min<std::uint32_t>(block, 7)) +
                                        " drafts a round (--draft-tokens), the drafter's block");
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
    if (!options.lora_adapters.empty()) {
        // Both releases of the model share one geometry. The converter names the release.
        const std::string& name = model->info().name;
        if (name.find("1214") == std::string::npos) {
            const std::string what = "--lora: the adapter's directions were measured on "
                                     "DeepSeek-V4.1-Flash-1214, and the model is '" + name + "'";
            if (name.find("1017") != std::string::npos) { throw std::invalid_argument(what); }
            std::fprintf(stderr, "engine | %s; its output may be wrong\n", what.c_str());
        }
    }
    auto directions =
        models::load_directions(models::DirectionModel::DeepSeek1214, geometry.hidden_size,
                                geometry.num_hidden_layers, options.lora_adapters, *steering);
    StartupPhaseScope frontend_phase(options.startup_observer, StartupPhase::FrontendInitialize);
    auto instance = std::make_unique<DeepSeekV41Instance>(DeepSeekV41Instance{
        .cache_rates = cache_rates,
        .model    = nullptr,
        .frontend = models::qwen3_5::make_frontend(
            model->resources(),
            {.chat_template_path       = options.chat_template_path,
             .architecture             = models::Architecture::DeepSeekV41,
             .vision_enabled           = options.enable_vision,
             .max_context              = options.max_context,
             .media_cache_bytes        = options.media_cache_bytes,
             .media_live_bytes         = options.media_live_bytes,
             .media_preprocess_threads = options.media_preprocess_threads,
             .vision_max_merged_tokens = options.vision_max_merged_tokens,
             .vision_min_merged_tokens = options.vision_min_merged_tokens,
             .thinking_budget_message  = options.thinking_budget_message,
             .steering                 = directions ? steering : nullptr,
             .loop_cd = text.loop && text.loop->looping() && text.loop->cd_omega != 0}),
        .executor = nullptr,
        .capacity = options.max_context});
    frontend_phase.complete();
    StartupPhaseScope program(options.startup_observer, StartupPhase::ProgramInitialize);
    models::deepseek_v41::ExecutorOptions executor;
    if (directions) {
        executor.directions    = std::move(directions);
        instance->default_lora = models::qwen3_5::resolve_lora_scales(*steering, std::nullopt);
        instance->default_lora_key =
            models::qwen3_5::lora_identity(*steering, instance->default_lora);
    }
    // One more position than the Engine admits: scoring puts <bos> in front of a window.
    executor.image_blocks = options.context_cache.host_cache_sharing.value();
    executor.max_context        = options.max_context + 1;
    executor.sequences          = std::clamp<std::uint32_t>(options.max_concurrency, 1, kMaximumConcurrency);
    executor.cuda_graphs               = resolve_cuda_graphs(options);
    executor.allow_eager_on_oom = options.cuda_graph_mode == CudaGraphMode::Auto;
    executor.draft_tokens       = drafts;
    executor.lookup_tokens      = lookups.rows;
    executor.kv_page_budget_bytes = std::uint64_t(options.kv_page_budget_mib) << 20;
    executor.dspine             = dspine;
    executor.sampled_drafts     = dspark && options.gumbel_sampling;
    executor.shared_rows        = dspark ? models::deepseek_v41::Executor::kMaximumVerifiedRows : 0;
    executor.loop_early_exit    = options.loop_depth.early_exit;
    executor.loop_single_rows   = options.loop_depth.scope == LoopScope::Thinking;
    executor.expert_cache_bytes = options.expert_cache_bytes;
    executor.expert_dma_share   = hybrid.dma_share;
    executor.nvfp4_a4                  = !options.nvfp4_w4a16 && !options.nvfp4_w4a8_int;
    executor.expert_cpu_threads = hybrid.cpu_threads;
    executor.expert_route_bias  = hybrid.route_bias;
    executor.expert_route_bias_prompts = hybrid.route_bias_prompts;
    executor.record_expert_profile     = !hybrid.record_profile.empty();
    executor.expert_disk        = {hybrid.mirror, hybrid.direct};
    executor.expert_map         = hybrid.map;
    // Expert parallelism: every device serves a share of the routed experts from host memory or
    // the files over its own bus; without --tensor-split the executor sizes the shares by each
    // device's room for its expert cache and its bus speed.
    if (options.tensor_parallel) { executor.expert_split = options.tensor_split; }
    executor.engram_table       = std::move(engram);
    executor.engram_format      = engram_format;
    // ram-hot holds the profile's leading rows in 4 GiB unless --ngram-ram-mib says otherwise.
    executor.engram_read = {
        .residency    = table.residency,
        .io           = table.io,
        .budget_bytes = table.ram_budget_bytes.value_or(
            table.residency == NgramResidency::RamHot ? std::uint64_t{4} << 30U : 0),
        .hot_rows  = std::move(hot_rows),
        .lock      = table.lock,
        .depth     = table.io_depth,
        .dedupe    = table.dedupe,
        .zero_rows = options.memory_plan};
    executor.engram_read_ahead  = table.read_ahead;
    executor.prefill_tail       = options.prefill_tail;
    executor.prefill_tail_rows  = options.prefill_tail_rows;
    executor.iq1m_matrix        = options.iq1m_expert_matrix;
    executor.first_token_expert_guard = options.first_token_expert_guard;
    executor.image_cells              = vision_budget;
    runtime::RopeScalingPlan rope;
    rope.summary.native_context = model->config().max_position_embeddings;
    if (options.max_context > model->config().max_position_embeddings) {
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Warning,
                           "DeepSeek-V4.1: --max-context %u is past the %u positions it was "
                           "trained on",
                           options.max_context, model->config().max_position_embeddings);
    }
    if (options.expert_residency != ExpertResidency::Device) {
        const std::vector<std::size_t> widths(model->expert_banks().size(),
                                              std::size_t(model->config().num_experts));
        executor.expert_profile =
            models::expert_profile(hybrid.routing_profile, model->info().base_artifact_id,
                                   "deepseek-v4.1", widths, model->info().expert_counts);
    }
    // Causal scoring keeps no context between requests. A banned word's hold (structured output)
    // keeps its state as a stop string's does.
    const bool generates = options.purpose == EnginePurpose::Generation;
    executor.checkpoints = options.context_cache.enabled && generates;
    executor.holds       = executor.checkpoints || (options.structured_output && generates);
    // Prompt chunks of 2048 tokens unless --prefill-chunk asks for another count, at most 4096:
    // the routed experts' matrix kernel fills its widest tile only at wide chunks, and the staging
    // ring holds the window and one chunk. A device without room for that chunk's workspace takes
    // the widest of 2048, 1024 and 512 below it that fits.
    constexpr std::uint32_t kLargestChunk = 4096;
    const std::uint32_t asked =
        options.prefill_chunk != 0 ? std::min(options.prefill_chunk, kLargestChunk) : 2048u;
    std::vector<std::uint32_t> chunks{asked};
    for (const std::uint32_t smaller : {2048u, 1024u, 512u}) {
        if (smaller < asked) { chunks.push_back(smaller); }
    }
    // Where the sequences' growing compressed caches do not all reach max_context even at the
    // narrowest chunk, they share the room there is (ExecutorOptions::share_context): a request
    // waits for the rows of its prompt and output. Drafts the Engine chose go first
    // (Engine::construct); a KV page pool (--kv-page-budget) takes the place of the growing caches.
    const bool chosen_drafts =
        options.speculative.automatic && options.speculative.backend != SpeculativeBackend::None;
    std::string unshared;
    for (executor.share_context = false;; executor.share_context = true) {
        for (std::size_t i = 0; i < chunks.size(); ++i) {
            executor.prefill_chunk = chunks[i];
            try {
                build_interleaving<models::deepseek_v41::InsufficientMemory>(
                    options, executor, interleaves, [&] {
                        instance->executor = std::make_unique<models::deepseek_v41::Executor>(
                            *model, device, executor);
                    });
                break;
            } catch (const models::deepseek_v41::InsufficientMemory& error) {
                if (i + 1 != chunks.size()) { continue; }
                if (executor.share_context || chosen_drafts || executor.sequences < 2 ||
                    model->expert_banks().empty() || executor.expert_cache_bytes ||
                    executor.kv_page_budget_bytes) {
                    throw;
                }
                unshared = error.what();
            }
        }
        if (instance->executor) { break; }
    }
    const std::uint32_t chunk_tokens = instance->executor->options().prefill_chunk;
    if (options.prefill_chunk != 0 && chunk_tokens != options.prefill_chunk) {
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Warning,
                           "DeepSeek-V4.1: --prefill-chunk %u %s; prompt chunks of %u tokens",
                           options.prefill_chunk,
                           chunk_tokens == asked ? "is above the largest chunk"
                                                 : "has no room for its workspace",
                           chunk_tokens);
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
    instance->state_form         = state_form(*model, options);
    if (options.loop_depth.scope == LoopScope::Thinking) {
        instance->loop_scope = loop_scope_markers(instance->frontend);
    }
    const auto memory = instance->executor->rank_memory(0);
    if (dspark) {
        instance->draft_confidence =
            dspark_confidence_floor(options, instance->executor->memory().experts);
        instance->most_drafting = kDSparkRequests;
    }
    std::string spans;
    if (instance->executor->prompt_step() > chunk_tokens) {
        spans = " block by block in spans of " + std::to_string(instance->executor->prompt_step()) +
                " tokens";
        if (memory.span_borrow_bytes != 0) {
            spans += " (" + std::to_string(memory.span_borrow_bytes >> 20) +
                     " MiB borrowed from the expert cache while one runs)";
        }
    }
    publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                       "DeepSeek-V4.1: %u sequence(s), prompt chunks of %u tokens%s, FP8/FP4 "
                       "latent caches %.0f MiB%s, workspace %.0f MiB",
                       executor.sequences, chunk_tokens, spans.c_str(),
                       double(memory.kv_bytes) / 1048576.0,
                       memory.kv_grows
                           ? " at most, growing with the sequences beside an elastic expert cache"
                           : "",
                       double(memory.workspace_bytes) / 1048576.0);
    if (instance->executor->shared_bytes()) {
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Warning,
                           "DeepSeek-V4.1: %u sequences of %u positions do not fit (%s); they "
                           "share the compressed caches of %u positions, and a request waits for "
                           "the rows of its prompt and output",
                           executor.sequences, executor.max_context, unshared.c_str(),
                           instance->executor->shared_positions());
    }
    if (const auto& loop = model->config().loop) {
        std::string contrast;
        if (loop->looping() && loop->cd_omega != 0) {
            char line[160];
            std::snprintf(line, sizeof(line),
                          ", LoopCD-Hidden with omega %g against pass %u (off for prompts with "
                          "thinking off)",
                          double(loop->cd_omega),
                          loop->cd_reference_first && loop->passes >= 3 ? 1U : loop->passes - 1);
            contrast = line;
        }
        if (loop->halts()) {
            char line[96];
            std::snprintf(line, sizeof(line), ", halting head from pass %u with threshold %g",
                          loop->halt_min_depth, double(loop->halt_threshold));
            contrast += line;
            if (options.loop_depth.early_exit) {
                contrast += ", decode steps leave the core once every token has halted";
            }
        }
        if (options.loop_depth.scope == LoopScope::Thinking) {
            contrast += "; one pass for the tokens generated outside the reasoning";
        }
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "DeepSeek-V4.1: loop adapter, core blocks %u-%u in %u pass(es), %zu "
                           "block visits a token%s",
                           loop->core_begin, loop->core_end - 1, loop->passes,
                           loop->visits.size(), contrast.c_str());
    }
    {
        const auto& ex          = *instance->executor;
        const std::uint32_t all = ex.exact_tail_rows();
        if (ex.prefill_tail_rows() == 0) {
            publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                               "DeepSeek-V4.1: the blocks after the last key-value source run "
                               "every prompt row (--prefill-tail full)");
        } else if (executor.prefill_tail == PrefillTail::Exact) {
            publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                               "DeepSeek-V4.1: the blocks after the last key-value source run a "
                               "prompt step's last %u rows, from the prompt chunk at or below them "
                               "(--prefill-tail exact)",
                               all);
        } else {
            publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Warning,
                               "DeepSeek-V4.1: the blocks after the last key-value source run a "
                               "prompt step's last %u rows (--prefill-tail %u, lossy: the output "
                               "changes%s)",
                               ex.prefill_tail_rows(), ex.prefill_tail_rows(),
                               ex.prefill_tail_rows() < all ? "; fewer rows than the state depends on"
                                                            : "");
        }
    }
    if (!executor.expert_split.empty()) {
        const std::uint32_t experts = model->config().num_experts;
        const auto ends             = split_experts(experts, executor.expert_split);
        std::string ranges;
        for (std::size_t rank = 0; rank + 1 < ends.size(); ++rank) {
            if (rank != 0) { ranges += ", "; }
            ranges += ends[rank] == ends[rank + 1]
                          ? "none"
                          : std::to_string(ends[rank]) + "-" + std::to_string(ends[rank + 1] - 1);
        }
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "DeepSeek-V4.1: expert parallelism, routed experts by device %s, each "
                           "served by its own delivery and cache",
                           ranges.c_str());
    }
    if (table.disabled) {
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Warning,
                           "DeepSeek-V4.1 runs WITHOUT its Engram table (--no-ngram-table): a "
                           "non-standard experimental mode. The model was trained with the "
                           "table and its output degrades without it; use it only for "
                           "experiments");
    } else {
        const std::string file = table.path.empty() ? "the artifact" : "its table artifact";
        const std::string io   = table.io == NgramIo::Direct   ? " (direct I/O)"
                                 : table.io == NgramIo::Mapped ? " (mapped)"
                                                               : "";
        const std::string resident = std::to_string(memory.engram_resident_bytes >> 20U) + " MiB" +
                                     (table.lock ? ", locked" : "");
        const std::string place =
            table.residency == NgramResidency::Ram ? "in RAM (" + resident + ")"
            : table.residency == NgramResidency::RamHot
                ? "hot rows in RAM (" + resident + "), the rest read from " + file + io +
                      " through the page cache"
                : "read from " + file + io + " through the page cache, row cache " + resident;
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "DeepSeek-V4.1: Engram table %s, %s reads", place.c_str(),
                           instance->executor->engram_description().c_str());
    }
    if (options.expert_residency != ExpertResidency::Device) {
        const auto experts = memory.experts;
        const std::string pinned_end = pinned_block_end_note(model->storage_stats());
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
            "DeepSeek-V4.1: experts in %s, cache %.0f MiB (%u slots), %u layer bank(s) %.0f MiB, "
            "metadata %.1f MiB, pinned delivery %.1f MiB, pinned expert sources %.0f MiB, "
            "expert sources in the files %.0f MiB%s",
            options.expert_residency == ExpertResidency::Disk
                ? "the artifact's files, read into bounded buffers through the page cache"
            : model->expert_file_bytes() > 0 ? "pinned host memory and the artifact's files"
                                             : "pinned host memory",
            double(experts.cache_bytes) / 1048576, experts.cache_slots, experts.banks,
            double(experts.bank_bytes) / 1048576, double(experts.metadata_bytes) / 1048576,
            double(experts.pinned_bytes) / 1048576, double(model->expert_pinned_bytes()) / 1048576,
            double(model->expert_file_bytes()) / 1048576, pinned_end.c_str());
        const auto cpu = instance->executor->expert_cpu_description();
        publish_diagnostic(
            options.diagnostic_observer, DiagnosticLevel::Info,
            "DeepSeek-V4.1: missing experts %s; cache seeded %s",
            cpu.empty()
                ? (options.expert_residency == ExpertResidency::Disk && !hybrid.dma_share
                       ? "copied to the GPU (disk experts: a CPU share needs --expert-dma-share)"
                       : "copied to the GPU")
                : ("split between copies and " + cpu +
                   (hybrid.dma_share ? " (fixed share)" : " (by measured speeds)"))
                      .c_str(),
            executor.expert_profile ? (hybrid.routing_profile.empty() ? "from the model profile"
                                                                      : "from --expert-profile")
                                    : "by the first requests");
    }
    if (vision_budget != 0) {
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "DeepSeek-V4.1: vision tower %s (%.0f MiB of device memory beside the "
                           "weights, %.0f MiB of workspace an image), up to %u prompt positions "
                           "per image",
                           vision == models::deepseek_v41::VisionPlacement::Pinned
                               ? "in pinned host memory through a window of two device slots"
                               : "on the device",
                           double(memory.vision_owned_bytes) / 1048576.0,
                           double(memory.vision_encode_bytes) / 1048576.0, vision_budget);
    }
    instance->record_profile = hybrid.record_profile;
    if (lookups.copies != 0) {
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "DeepSeek-V4.1: context-lookup speculative decoding, %u-token match, up "
                           "to %u drafts a round for a copy and %u for a table's rows",
                           speculative.lookup_ngram, lookups.copies, lookups.rows);
    }
    const char* const where = lookups.copies != 0 ? " where no context lookup matches" : "";
    if (dspark) {
        const auto& kept = model->dspark_kept();
        const std::string experts =
            kept.empty() ? std::string("every expert on the GPU")
                         : std::to_string(kept.front().size()) + " of " +
                               std::to_string(model->dspark_config()->experts) +
                               " experts a block on the GPU (" +
                               std::to_string(memory.drafter_expert_bytes >> 20) +
                               " MiB), the rest in pinned memory";
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "DeepSeek-V4.1: DSpark speculative decoding%s, up to %u drafts a round "
                           "while their confidence is at least %.2f, for up to %u decoding "
                           "requests, %s",
                           where, drafts,
                           double(*instance->draft_confidence),
                           unsigned(kDSparkRequests), experts.c_str());
    }
    if (dspine) {
        const auto& drafter = *model->dspine();
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "DeepSeek-V4.1: DSpine drafter %s, up to %u drafts a round%s, ring of "
                           "%u positions; weights %.0f MiB, ring, table and workspace %.0f MiB",
                           drafter.name().c_str(), drafts, where,
                           models::dspine::ring_capacity(drafter.config(), options.max_context + 1),
                           double(drafter.device_bytes()) / 1048576.0,
                           double(memory.drafter_bytes) / 1048576.0);
    }
    ConstructedDeepSeekV41 out;
    const auto& stats         = model->storage_stats();
    out.load.architecture     = std::string(models::architecture_name(models::Architecture::DeepSeekV41));
    out.load.model_name       = model->info().name;
    out.load.prefill_signature = "deepseek_v41";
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
