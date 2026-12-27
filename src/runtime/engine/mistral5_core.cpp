#include "runtime/engine/mistral5_core.h"

#include "core/startup.h"
#include "core/tensor_parallel.h"
#include "core/vmm.h"
#include "models/expert_parallel.h"
#include "models/expert_profile.h"
#include "models/mistral5/host_kv_layout.h"
#include "runtime/contract/draft_round.h"
#include "runtime/contract/lookup_draft.h"
#include "runtime/engine/cuda_graph_mode.h"
#include "runtime/engine/diagnostics.h"
#include "runtime/engine/model_instance.h"
#include "runtime/engine/pinned_block.h"
#include "runtime/engine/weight_values.h"

#include <algorithm>
#include <iterator>
#include <limits>
#include <numeric>
#include <optional>
#include <set>
#include <string_view>

namespace ninfer::runtime {
namespace {

// The target layers' rows for a --kv-dtype (models/mistral5/kv_rows.h). The engine stores int8,
// mxfp8 and bf16p as the exact E4M3 rows and f16 as BF16 rows (engine.cpp).
models::mistral5::KvForm kv_form(KvCacheStorage storage) {
    using models::mistral5::KvForm;
    switch (storage) {
    case KvCacheStorage::BFloat16: return KvForm::Bf16;
    case KvCacheStorage::Fp8E4M3Row256: return KvForm::Exact;
    case KvCacheStorage::Fp8KeyNvfp4Value: return KvForm::K8v4;
    case KvCacheStorage::Nvfp4Group16: return KvForm::Nvfp4;
    case KvCacheStorage::RotatedInt8KeyInt4ValueGroup64: return KvForm::Rk8v4;
    case KvCacheStorage::RotatedLloyd4KeyInt4Value: return KvForm::Rk4v4;
    case KvCacheStorage::RotatedInt4KeyInt4ValueE8: return KvForm::Rk4v4E8;
    case KvCacheStorage::RotatedE8RootKeyInt4Value: return KvForm::Rk2v4E8;
    case KvCacheStorage::SealedK4V4:
    case KvCacheStorage::SealedK4V2:
    case KvCacheStorage::SealedK2V2: return KvForm::Index;
    default: break;
    }
    throw std::invalid_argument(
        "Mistral 5's caches: --kv-dtype fp8 (the default), bf16, f16, bf16p, int8, mxfp8, k8v4, "
        "nvfp4, rk8v4, rk4v4, rk4v4-e8, rk2v4-e8, sk4v4, sk4v2 or sk2v2");
}

} // namespace

bool is_mistral5_artifact(const std::filesystem::path& path) {
    if (path.extension() != ".ninfer") { return false; }
    try {
        return models::mistral5::is_mistral5(artifact::Reader(path));
    } catch (const std::exception&) { return false; }
}

ConstructedMistral5 construct_mistral5(const EngineOptions& options, DeviceContext& device) {
    using namespace models::mistral5;
    const auto start   = std::chrono::steady_clock::now();
    const auto& hybrid = options.hybrid_experts;
    const auto& spec   = options.speculative;
    const bool mtp     = spec.backend == SpeculativeBackend::Mtp;
    const bool pipeline = !options.tensor_parallel && options.devices.size() > 1;
    if (options.fused_verify_head && !pipeline) {
        throw std::invalid_argument("Mistral 5 fused verification head requires PP2");
    }
    const bool adaptive_context =
        pipeline && spec.mtp_policy == MtpDraftPolicy::Adaptive &&
        (spec.lookup_ngram != 0 || (mtp && spec.ngram_draft_tokens != 0));
    if (options.prefill_stall_budget_ms != 0) {
        throw std::invalid_argument("Mistral 5 sizes its own prefill steps; "
                                    "--prefill-stall-budget-ms applies to Qwen3.5-family models");
    }
    if (options.tensor_parallel ? device.size() < 2 : (!pipeline && device.size() != 1)) {
        throw std::invalid_argument("Mistral 5 runs on one GPU, divides its routed experts "
                                    "over several with --tensor-parallel, or uses two PP2 ranks");
    }
    if (pipeline && device.size() != 2) {
        throw std::invalid_argument("Mistral 5 PP2 requires exactly two pipeline devices");
    }
    const bool hot = options.expert_placement == ExpertPlacement::Hot;
    if (hot && (!options.tensor_parallel || options.expert_residency != ExpertResidency::Device)) {
        throw std::invalid_argument("--expert-placement hot deals Mistral 5's experts over the "
                                    "devices of --tensor-parallel with --expert-residency device");
    }
    if (options.enable_vision && options.vision_residency == VisionResidency::Cpu) {
        throw std::invalid_argument("Mistral 5's image encoder runs on the GPU: "
                                    "--vision-residency resident or overlay");
    }
    if ((!mtp && (spec.backend != SpeculativeBackend::None || spec.draft_tokens != 0)) ||
        (mtp && (spec.draft_tokens == 0 || spec.draft_tokens > 3)) ||
        (!mtp && spec.mtp_policy != MtpDraftPolicy::Fixed && !adaptive_context) ||
        spec.mtp_attention_window.value_or(0) ||
        (!mtp && spec.ngram_draft_tokens) || spec.ngram_archive_bytes || spec.draft_confidence ||
        spec.draft_experts || !spec.draft_model.empty() ||
        (!mtp && spec.proposal_head == ProposalHead::Optimized)) {
        throw std::invalid_argument(
            "Mistral 5 runs with context lookup or up to three MTP drafts");
    }
    const float floor = spec.draft_min_p.value_or(0.0F);
    if (!(floor >= 0.0F && floor <= 1.0F) || (!mtp && floor > 0.0F)) {
        throw std::invalid_argument(
            "Mistral 5 requires --spec mtp for --draft-min-p in [0,1]");
    }
    if (mtp && spec.ngram_draft_tokens && !pipeline) {
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "Mistral 5 uses MTP. For copy proposals, use --lookup-ngram. "
                           "This model ignores --ngram-draft-tokens without PP2.");
    }
    if (pipeline && spec.ngram_draft_tokens != 0 &&
        (spec.ngram_draft_tokens > 63 || spec.ngram_min_match < 4 ||
         spec.ngram_min_match > 64)) {
        throw std::invalid_argument(
            "Mistral 5 PP2 ngram drafting takes drafts 1..63 and match 4..64");
    }
    if (!options.max_context || options.max_context > context || options.rope_yarn ||
        options.rope_yarn_factor > 1 || options.rope_scaling_factor > 1) {
        throw std::invalid_argument("Mistral 5 uses NoPE with 1 to 1048576 positions");
    }
    const models::mistral5::KvForm form = kv_form(options.kv_cache);
    if (pipeline &&
        (spec.backend != SpeculativeBackend::None && spec.backend != SpeculativeBackend::Mtp)) {
        throw std::invalid_argument("Mistral 5 PP2 supports only MTP speculative decoding");
    }
    if (hybrid.mapped_misses || hybrid.tail_skip_rank || hybrid.prefill_buffers ||
        hybrid.adaptive_cache) {
        throw std::invalid_argument(
            "Mistral 5 runs without mapped misses, prefill buffers or an adaptive cache");
    }
    if (hybrid.experts_per_token.value_or(1) > std::uint32_t(most_selected)) {
        throw std::invalid_argument("Mistral 5 routes 1 to 16 experts a token");
    }
    check_expert_route_bias(options);
    if (options.expert_residency == ExpertResidency::Device &&
        (hybrid.dma_share || hybrid.cpu_threads || !hybrid.record_profile.empty() ||
         (!hybrid.routing_profile.empty() && !hot))) {
        throw std::invalid_argument("Expert DMA shares, CPU threads and routing profiles require "
                                    "host or disk experts (--expert-residency host|disk), except "
                                    "a profile for --expert-placement hot");
    }
    StartupPhaseScope inspect(options.startup_observer, StartupPhase::ArtifactInspect);
    const artifact::Reader reader(options.artifact_path, {}, weight_values(options));
    inspect.complete();
    const bool stq = reader.directory().component("text").config.contains("stq");
    if (stq && options.tensor_parallel) {
        throw std::invalid_argument("Mistral 5 STQ experts do not support tensor parallelism");
    }
    if (stq && ((hybrid.dma_share && *hybrid.dma_share < 1.0F) || hybrid.cpu_threads != 0)) {
        throw std::invalid_argument("Mistral 5 STQ experts use GPU copies, not the MXFP4 CPU share");
    }
    const auto& proposal = reader.directory().component("text").proposal;
    const bool draft_head =
        proposal && !proposal->indexed && spec.proposal_head != ProposalHead::Full;
    if (spec.proposal_head == ProposalHead::Optimized && !draft_head) {
        throw std::invalid_argument("--lm-head-draft: the artifact stores no draft head over the "
                                    "whole vocabulary");
    }
    install_device_route_profile_for(options, device);
    StartupPhaseScope materialize(options.startup_observer, StartupPhase::TargetPlan);
    const bool stream_vision =
        options.enable_vision && options.vision_residency == VisionResidency::Overlay;
    const bool host_embedding = options.embedding_residency == EmbeddingResidency::Host;
    // Expert parallelism with the experts on the devices: each device's share, by --tensor-split
    // or by speed within its free memory, and with a hot placement the routing profile that deals
    // each layer's experts by their routes.
    std::vector<double> split;
    models::ExpertRouteCounts counts;
    const auto loaded = [&](std::string_view name) {
        if (name.starts_with("vision/")) { return options.enable_vision && !stream_vision; }
        if (name.starts_with("mtp/")) { return mtp; }
        return name.starts_with("text/") &&
               !(host_embedding && name == "text/tok_embeddings/weight");
    };
    const auto routed = [](std::string_view name) {
        return name.ends_with("/experts/w1") || name.ends_with("/experts/w2");
    };
    const auto cells =
        options.enable_vision
            ? std::min(
                  {3025U, options.max_context,
                   options.vision_max_merged_tokens ? options.vision_max_merged_tokens : 3025U})
            : 0U;
    MatrixRanks ranks;
    if (options.tensor_parallel && options.expert_residency != ExpertResidency::Device) {
        const std::string layout =
            reader.directory().component("text").config.at("hybrid_layer_pattern");
        const auto attention = std::uint64_t(std::ranges::count(layout, '*'));
        // A sealed cache takes less than the exact rows.
        const int row = row_layout(form == KvForm::Index ? KvForm::Exact : form).bytes;
        // Beside an automatic expert cache the attention caches grow with their sequences, which
        // may share the room of one (Options::share_context).
        const std::uint64_t context =
            (attention * row + (mtp ? row_layout(KvForm::Bf16).bytes : 0)) * options.max_context;
        const std::uint64_t caches =
            (options.kv_page_budget_mib   ? std::uint64_t(options.kv_page_budget_mib) << 20
             : options.expert_cache_bytes ? options.max_concurrency * context
                                          : context) +
            options.expert_cache_bytes.value_or(0);
        // Every sequence's recurrent state, its checkpoint and the one a banned word returns to,
        // the branches' and a verification's.
        const std::uint64_t states = options.max_concurrency * (options.structured_output ? 3 : 2) +
                                     1 + (mtp || spec.lookup_ngram ? 8 : 0);
        // Images: the tower's activations and, streamed, two blocks' matrices at a time.
        const std::string tower = "vision/vision_encoder/transformer/layers/";
        std::uint64_t vision    = 0;
        if (options.enable_vision) {
            vision = vision_activation_bytes(cells);
            if (stream_vision) {
                vision += 2 * models::stored_bytes(reader, [&](std::string_view name) {
                              return name.starts_with(tower + "0/");
                          });
            }
        }
        const auto held = [&](std::string_view name) {
            if (name == "proposal/head") { return mtp && draft_head; }
            if (name.starts_with("vision/")) {
                return options.enable_vision && !(stream_vision && name.starts_with(tower));
            }
            return loaded(name) && !routed(name);
        };
        const std::vector<double>& shares = options.tensor_split;
        const double share = shares.empty() ? 1.0 / double(device.size())
                                            : shares[0] / std::accumulate(shares.begin(),
                                                                          shares.end(), 0.0);
        const std::uint64_t recurrent = states * recurrent_state_bytes(reader, mtp);
        ranks = place_matrices(reader, held, rank_free_bytes(device), caches + recurrent + vision,
                               share);
        // Flash's drafts do not pay where its first device is this short of memory: over two RTX
        // 4090, experts in host memory, without drafts and with two, prompts of 57,000 tokens took
        // 44.6 and 76.5 s (the MTP block takes the room of their spans), those of 3,700 6.5 and
        // 6.8 s, and replies ran at 12.0 to 12.7 and 11.5 to 13.3 tok/s. The Engine starts again
        // without the drafts it chose.
        if (mtp && options.speculative.automatic && ranks.moved() &&
            reader.directory().component("text").config.at("dim") == Flash::hidden) {
            throw DeviceMemoryExhausted("the first device lacks the memory for Flash's matrices");
        }
    }
    if (options.tensor_parallel && options.expert_residency == ExpertResidency::Device) {
        split = options.tensor_split;
        if (split.empty()) {
            split = models::default_expert_split(reader, loaded, routed, rank_free_bytes(device),
                                                 rank_copy_bandwidth(device),
                                                 options.first_device_reserve_bytes);
        }
        if (hot) {
            const std::string layout =
                reader.directory().component("text").config.at("hybrid_layer_pattern");
            const auto layers = std::size_t(std::count(layout.begin(), layout.end(), 'E'));
            const std::vector<std::size_t> widths(layers, experts);
            counts = models::placement_profile(hybrid.routing_profile, reader.base_artifact_id(),
                                               "mistral5", widths,
                                               reader.directory().expert_counts);
        }
    }
    const models::ExpertPinning pinning = models::expert_pinning(options);
    auto model = load(reader, options.artifact_path, options.expert_residency,
                      {.files_after_bytes  = hybrid.host_bytes,
                       .later_pins_bytes   = pinning.later_pins_bytes,
                       .locked_after_bytes = hybrid.locked_bytes},
                      pinning, mtp, draft_head, options.enable_vision, stream_vision,
                      host_embedding, device, &options.startup_observer, split, counts, ranks,
                      pipeline ? options.devices.size() : 1, options.stage_layers);
    device.synchronize();
    materialize.complete();
    // --lora: the adapters' directions for the executor, and what the frontend resolves a
    // request's `lora` scales and cache identity from.
    std::optional<models::mistral5::LoadedLora> lora;
    std::shared_ptr<const models::qwen3_5::Steering> steering;
    if (!options.lora_adapters.empty()) {
        lora.emplace(models::mistral5::load_lora(options.lora_adapters, *model));
        steering = std::make_shared<const models::qwen3_5::Steering>(lora->steering);
    }
    const auto free_bytes = [] {
        std::size_t free = 0, total = 0;
        CUDA_CHECK(cudaMemGetInfo(&free, &total));
        return free;
    };
    StartupPhaseScope front(options.startup_observer, StartupPhase::FrontendInitialize);
    auto instance = std::make_unique<Mistral5Instance>(Mistral5Instance{
        .model    = nullptr,
        .frontend = models::qwen3_5::make_frontend(
            model->resources(), {.chat_template_path       = options.chat_template_path,
                                 .architecture             = models::Architecture::Mistral5,
                                 .vision_enabled           = options.enable_vision,
                                 .max_context              = options.max_context,
                                 .media_cache_bytes        = options.media_cache_bytes,
                                 .media_live_bytes         = options.media_live_bytes,
                                 .media_preprocess_threads = options.media_preprocess_threads,
                                 .vision_max_merged_tokens = cells,
                                 .vision_min_merged_tokens = options.vision_min_merged_tokens,
                                 .thinking_budget_message  = options.thinking_budget_message,
                                 .ngram_sources_enabled = pipeline && spec.ngram_draft_tokens != 0,
                                 .steering                 = steering}),
        .executor           = nullptr,
        .capacity           = options.max_context,
        .free_after_weights = free_bytes(),
        .record_profile     = hybrid.record_profile});
    front.complete();
    StartupPhaseScope program(options.startup_observer, StartupPhase::ProgramInitialize);
    // PP2 table rows can use a wider verification than copies. The automatic copy width stays
    // seven; an explicit --lookup-draft-tokens may widen both within this bound.
    const auto lookup_width = lookup_widths(
        spec, pipeline ? kAutomaticRowDrafts : 7, SpeculativeOptions::kAutomaticLookupDraftTokens,
        "Mistral 5");
    Options run;
    run.max_context   = options.max_context;
    run.kv_form       = form;
    run.sealed_kv     = options.kv_cache;
    run.kv_page_budget_bytes = std::uint64_t(options.kv_page_budget_mib) << 20;
    run.host_numa_kv = options.mistral5_host_numa_kv && pipeline &&
                       host_kv_supported(form, options.kv_page_budget_mib != 0);
    if (options.mistral5_host_numa_kv && !run.host_numa_kv) {
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Warning,
                           "Mistral 5 host NUMA KV requested but unsupported for this configuration; "
                           "using combined device rows");
    }
    run.image_cells   = cells;
    run.sequences     = options.max_concurrency;
    run.mtp_tokens      = spec.draft_tokens;
    run.lookup_tokens   = std::max(lookup_width.copies, lookup_width.rows);
    run.ngram_tokens    = pipeline ? spec.ngram_draft_tokens : 0;
    run.ngram_min_match = spec.ngram_min_match;
    run.suffix_drafting = pipeline;
    // Include every proposal source when sizing the intermediate recurrent-state trail.
    const std::uint32_t widest =
        std::max({run.lookup_tokens, run.mtp_tokens, run.ngram_tokens});
    run.trail_rows = verification_rows(run.sequences, widest);
    if (run.sequences > 1 && widest != 0 &&
        !(pipeline && spec.mtp_policy == MtpDraftPolicy::Adaptive)) {
        // Several requests verify their drafts in one pass while its rows are few; the Engine plans
        // how many each request's drafts are worth. Adaptive context keeps its own proposal widths:
        // shared planning can truncate them before the acceptance controller observes them.
        // With device experts on four RTX 3090 rounds of sixteen rows decoded file edits at 485,
        // 513 and 547 tok/s for three, four and eight clients against 447, 456 and 458 with eight
        // rows, code of eight at 494 against 468 and the rest within 1.3%. Host and disk experts
        // keep eight: every row brings experts that the GPU's cache may lack.
        run.shared_rows = model->banks.empty() ? Executor::kMaxSharedRows : 8;
        run.trail_rows =
            std::max(run.trail_rows, std::min(run.shared_rows - 2, run.sequences * widest));
    }
    run.checkpoints = options.context_cache.enabled && options.purpose == EnginePurpose::Generation;
    run.image_blocks = options.context_cache.host_cache_sharing.value();
    run.cuda_graphs = resolve_cuda_graphs(options, !model->banks.empty());
    // The start that measures what the first device needs (Engine::Impl::first_device_need) counts
    // no memory that a prompt call takes only where it is free.
    run.wide_spans =
        options.first_device_reserve_bytes != std::numeric_limits<std::uint64_t>::max();
    run.experts_per_token = hybrid.experts_per_token.value_or(0);
    run.holds = options.structured_output;
    run.expert_cache_bytes = options.expert_cache_bytes;
    run.expert_dma_share   = hybrid.dma_share;
    run.expert_cpu_threads = hybrid.cpu_threads;
    run.disk               = {hybrid.mirror, hybrid.direct};
    run.expert_parallel    = options.tensor_parallel;
    run.expert_split       = options.tensor_split;
    run.embeddings = models::qwen3_5::VisionEmbeddings(instance->frontend.vision_embedding_cache(),
                                                       options);
    run.expert_route_bias  = hybrid.route_bias;
    run.expert_route_bias_prompts = hybrid.route_bias_prompts;
    run.fast_prefill              = options.fast_prefill;
    run.fused_verify_head         = options.fused_verify_head && pipeline;
    if (lora) {
        run.lora = std::make_shared<const models::mistral5::Lora>(std::move(lora->edits));
        instance->default_lora =
            models::qwen3_5::resolve_lora_scales(lora->steering, std::nullopt);
        instance->default_lora_key =
            models::qwen3_5::lora_identity(lora->steering, instance->default_lora);
    }
    if (!model->banks.empty()) {
        const std::vector<std::size_t> widths(model->banks.size(), experts);
        run.profile = models::expert_profile(hybrid.routing_profile, reader.base_artifact_id(),
                                             "mistral5", widths, reader.directory().expert_counts);
    }
    // A prompt takes chunks of up to 8192 tokens, so each expert multiplies four times the rows of a
    // 2048-token chunk a launch, and every expert placement computes the same bits. Beside an elastic
    // cache of host or disk experts, a chunk wider than 2048 tokens borrows its workspace from the
    // cache while it runs. RTX 5090, host experts, no drafts, a 64,000-token prompt: the first token
    // after 5.79 instead of 6.77 s. --prefill-chunk takes up to 8192.
    const auto ceiling = std::min({8192U, options.prefill_chunk ? options.prefill_chunk : 8192U,
                                   std::max(256U, options.max_context)});
    // Where the sequences' growing caches do not all reach max_context even at the narrowest
    // chunk, they share the room there is (Options::share_context), as Qwen3.8-Flash-Next's
    // sequences share their sparse-attention KV: a request waits for the rows of its prompt and
    // output. Drafts the Engine chose go first (Engine::construct). A KV page pool
    // (--kv-page-budget) takes the place of the growing caches, and its budget is the room.
    const bool chosen_drafts =
        options.speculative.automatic && options.speculative.backend != SpeculativeBackend::None;
    std::string unshared, host_fallback;
    for (;;) {
        bool host_failed = false;
        for (run.share_context = false;; run.share_context = true) {
            for (auto chunk = ceiling;; chunk = std::max(256U, chunk / 2)) {
                run.prefill_chunk = chunk;
                try {
                    instance->executor = std::make_unique<Executor>(*model, device, run);
                    break;
                } catch (const HostNumaAllocationFailed& error) {
                    if (!run.host_numa_kv) { throw; }
                    // A rank can fail after its peer was constructed. Retry the complete executor
                    // with the same combined-row layout on both ranks; no partial mode survives.
                    run.host_numa_kv = false;
                    host_fallback    = error.what();
                    host_failed      = true;
                    break;
                } catch (const DeviceMemoryExhausted& error) {
                    if (chunk > 256) { continue; }
                    // PP2 can retry with independent shared growing caches on both ranks. The second
                    // pass has run.share_context set and is not retried again.
                    const bool can_share = !run.share_context && !chosen_drafts &&
                                           run.sequences >= 2 && !model->banks.empty() &&
                                           !options.expert_cache_bytes && !options.kv_page_budget_mib;
                    if (!can_share) { throw; }
                    unshared = error.what();
                    break;
                }
            }
            if (instance->executor || host_failed) { break; }
        }
        if (instance->executor || !host_failed) { break; }
    }
    if (!host_fallback.empty()) {
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Warning,
                           "Mistral 5 host NUMA KV fell back to combined device rows: %s",
                           host_fallback.c_str());
    }
    program.complete();
    StartupPhaseScope warm(options.startup_observer, StartupPhase::CudaGraphPrepare);
    instance->executor->warm_up();
    device.synchronize();
    warm.complete();
    instance->free_after_startup = free_bytes();
    const auto memory            = instance->executor->memory();
    const auto step              = instance->executor->prompt_step();
    const std::string spans =
        step > run.prefill_chunk ? " layer by layer in spans of " + std::to_string(step) : "";
    publish_diagnostic(
        options.diagnostic_observer, DiagnosticLevel::Info,
        "Mistral 5, %u sequences, %u prompt rows%s, %.0f MiB state%s, %.0f MiB expert cache",
        run.sequences, run.prefill_chunk, spans.c_str(), double(memory.kv_bytes) / 1048576,
        memory.kv_grows ? " at most, growing with the sequences beside an elastic expert cache" : "",
        double(memory.experts.cache_bytes) / 1048576);
    if (memory.host_kv_bytes) {
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "Mistral 5 host NUMA K/V rows: %.0f MiB pinned across PP2 ranks; "
                           "indexer rows remain on the GPUs",
                           double(memory.host_kv_bytes) / 1048576);
    }
    if (run.trail_rows) {
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "Mistral 5 verification trail, %u rows shared across slots, %.1f MiB",
                           run.trail_rows, double(memory.trail_bytes) / 1048576);
    }
    if (instance->executor->shared_bytes()) {
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Warning,
                           "Mistral 5: %u sequences of %u positions do not fit (%s); they share "
                           "the attention caches of %u positions, and a request waits for the rows "
                           "of its prompt and output",
                           run.sequences, run.max_context, unshared.c_str(),
                           instance->executor->shared_positions());
    }
    if (const auto& stored = model->storage_stats(); stored.files_bytes > 0) {
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "Mistral 5: host experts %.0f MiB pinned, %.0f MiB outside the pinned block%s",
                           double(stored.pinned_or_files_bytes) / 1048576,
                           double(stored.files_bytes) / 1048576,
                           pinned_block_end_note(stored).c_str());
    }
    if (memory.vision_window_bytes) {
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "Mistral 5: image encoder blocks in pinned memory (%.0f MiB), "
                           "streamed through a %.0f MiB window",
                           double(memory.vision_pinned_bytes) / 1048576,
                           double(memory.vision_window_bytes) / 1048576);
    }
    if (const auto& lora = instance->executor->options().lora) {
        for (std::uint32_t id = 0; id < lora->adapters; ++id) {
            std::size_t directions = 0, sites = 0;
            for (const auto& layer : lora->sites) {
                for (const models::mistral5::LoraSite& site : layer) {
                    const auto count = std::size_t(std::count(
                        lora->owners.begin() + site.first,
                        lora->owners.begin() + site.first + site.count, std::int32_t(id)));
                    directions += count;
                    sites += count != 0 ? 1 : 0;
                }
            }
            publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                               "Mistral 5: LoRA adapter %u removes %zu directions at %zu sites, "
                               "scale %g unless a request chooses",
                               id, directions, sites, double(instance->default_lora[id]));
        }
    }
    if (const auto ranges = instance->executor->expert_ranges(); !ranges.empty()) {
        std::string list;
        for (const auto& [first, last] : ranges) {
            if (!list.empty()) { list += ", "; }
            list += first == last ? "none"
                                  : std::to_string(first) + "-" + std::to_string(last - 1);
        }
        if (!model->owners.empty()) {
            std::vector<std::vector<std::vector<std::uint32_t>>> owners(
                model->owners.begin(), model->owners.begin() + std::ptrdiff_t(counts.empty()
                                                                                  ? model->owners.size()
                                                                                  : counts.size()));
            list = models::describe_expert_owners(owners, counts);
        }
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "Mistral 5: expert parallelism, routed experts by device %s%s",
                           list.c_str(),
                           model->owners.empty() ? ", each served by its own delivery and cache"
                           : hot                 ? " a layer, the most routed first, each device's "
                                                   "on that device"
                                                 : ", each device's on that device");
        for (std::size_t r = 1; r < device.size(); ++r) {
            const auto mlps = std::ranges::count(ranks.mlp, int(r));
            if (!mlps && ranks.head != int(r)) { continue; }
            publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                               "Mistral 5: device %zu holds the MLP matrices of %zu blocks%s, for "
                               "which the first device lacks the memory",
                               r, std::size_t(mlps),
                               ranks.head == int(r) ? " and the output matrix" : "");
        }
    }
    if (!model->banks.empty()) {
        const auto cpu = instance->executor->expert_cpu_description();
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "Mistral 5: missing experts %s",
                           cpu.empty()
                               ? "copied to the GPU"
                               : ("split between copies and " + cpu +
                                  (hybrid.dma_share ? " (fixed share)" : " (by measured speeds)"))
                                     .c_str());
    }
    ConstructedMistral5 out;
    const auto& stats          = model->storage_stats();
    out.load.architecture      = "Mistral5ForCausalLM";
    out.load.model_name        = model->info().name;
    out.load.prefill_signature = "mistral5";
    out.load.load_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    out.load.upload_seconds           = stats.upload_seconds;
    out.load.artifact_bytes_read      = stats.read_bytes;
    out.load.host_to_device_bytes     = stats.h2d_bytes;
    out.load.peak_staging_bytes       = stats.peak_staging_bytes;
    out.load.pinned_weight_bytes      = stats.pinned_bytes;
    out.load.device_object_count      = stats.device_object_count;
    out.load.host_object_count        = stats.host_object_count;
    out.load.rope.native_context      = context;
    out.model_metadata.model_id       = out.load.model_name;
    out.model_metadata.vocab_size     = vocab;
    out.model_metadata.embedding_size = model->hidden();
    out.model_metadata.native_context = context;
    std::set<std::string> formats;
    for (const auto& object : reader.directory().objects) {
        const auto* tensor = std::get_if<artifact::TensorObject>(&object);
        if (!tensor) { continue; }
        std::uint64_t count = 1;
        for (auto dim : tensor->shape) { count *= dim; }
        out.model_metadata.parameters += count;
        out.model_metadata.weight_bytes += tensor->bytes;
        formats.emplace(tensor->format);
    }
    for (const auto& format : formats) {
        if (!out.model_metadata.weights_id.empty()) { out.model_metadata.weights_id += "+"; }
        out.model_metadata.weights_id += format;
    }
    out.load.weight_formats.assign(formats.begin(), formats.end());
    instance->model = std::move(model);
    out.instance    = std::move(instance);
    return out;
}

} // namespace ninfer::runtime
