#include "guarded_main.h"
#include "speculative_graft.h"
#include "ninfer/engine.h"
#include "runtime/engine/worker_fault.h"

#include <chrono>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <limits>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

ninfer::EngineOptions engine_options(const char* artifact) {
    ninfer::EngineOptions options;
    options.artifact_path                    = artifact;
    options.max_context                      = 4096;
    options.kv_capacity                      = ninfer::KvCapacityPolicy::explicit_capacity(4096);
    options.prefill_chunk                    = 1024;
    options.speculative.backend              = ninfer::SpeculativeBackend::Mtp;
    options.speculative.draft_tokens         = 3;
    options.speculative.proposal_head        = ninfer::ProposalHead::Optimized;
    options.enable_vision                    = true;
    options.max_concurrency                  = 1;
    options.max_pending_requests             = 1;
    options.context_cache.device_state_slots = 4;
    return options;
}

// The Vision scenario observes when the tower runs, so no embedding outlives its request.
ninfer::EngineOptions vision_engine_options(const char* artifact) {
    ninfer::EngineOptions options  = engine_options(artifact);
    options.vision_embedding_cache = false;
    return options;
}

ninfer::EngineOptions concurrent_engine_options(const char* artifact) {
    ninfer::EngineOptions options;
    options.artifact_path                    = artifact;
    options.max_context                      = 512;
    options.kv_capacity                      = ninfer::KvCapacityPolicy::explicit_capacity(4096);
    options.prefill_chunk                    = 256;
    options.speculative.backend              = ninfer::SpeculativeBackend::Mtp;
    options.speculative.draft_tokens         = 3;
    options.speculative.proposal_head        = ninfer::ProposalHead::Optimized;
    options.max_concurrency                  = 8;
    options.max_pending_requests             = 8;
    options.context_cache.device_state_slots = 16;
    options.context_cache.host_state_slots   = 0;
    options.context_cache.host_kv_capacity_bytes            = 0;
    options.context_cache.max_private_continuations         = 8;
    options.context_cache.max_shared_prefixes               = 0;
    options.context_cache.max_long_anchors_per_continuation = 0;
    return options;
}

std::vector<std::uint8_t> gradient_ppm(int width = 64, int height = 64) {
    std::vector<std::uint8_t> ppm;
    const std::string header =
        "P6\n" + std::to_string(width) + ' ' + std::to_string(height) + "\n255\n";
    ppm.insert(ppm.end(), header.begin(), header.end());
    for (int index = 0; index < width * height; ++index) {
        ppm.push_back(static_cast<std::uint8_t>(index & 0xff));
        ppm.push_back(static_cast<std::uint8_t>((index * 3) & 0xff));
        ppm.push_back(static_cast<std::uint8_t>((index * 7) & 0xff));
    }
    return ppm;
}

ninfer::PromptInput chinese_chat(bool enable_thinking) {
    ninfer::ChatMessage message;
    message.role = ninfer::ChatRole::User;
    message.parts.push_back(ninfer::MessagePart{
        .kind = ninfer::MessagePartKind::Text, .text = "你好，简单介绍一下你自己。", .media = {}});
    ninfer::PromptInput input;
    input.messages.push_back(std::move(message));
    input.options.enable_thinking = enable_thinking;
    return input;
}

struct RegisteredFrontendGoldens {
    std::uint32_t thinking_tokens;
    std::uint32_t no_thinking_tokens;
    ninfer::PrefixReusePath host_restore_path;
};

std::optional<RegisteredFrontendGoldens> registered_frontend_goldens(
    std::string_view model_name) {
    if (model_name == "qwen3.6-27b") {
        return RegisteredFrontendGoldens{16, 18, ninfer::PrefixReusePath::PrivateTurnClosure};
    }
    // The host-restore scenario edits the replayed reply so that it diverges from the endpoint;
    // Qwen3.8 then restores from the turn closure, as Qwen3.6 does. The -fp8 conversion carries
    // the same tokenizer and chat template, so it shares the goldens.
    if (model_name == "qwen3.8-27b" || model_name == "qwen3.8-27b-fp8") {
        return RegisteredFrontendGoldens{58, 18, ninfer::PrefixReusePath::PrivateTurnClosure};
    }
    return std::nullopt;
}

// ---------------------------------------------------------------------------
// Realistic agent-scenario helpers: long multi-turn OpenAI-chat conversations with a leading
// system prompt and a fixed tool set (the shared stable prefix), a growing conversation with tool
// calls, thinking enabled and preserved, streaming. These helpers build that shape with small
// caches so the caching fixes (shared replacement, #251 reclaim, recency-ordered retention,
// cost-scaled search budget, checkpoint eviction, stats publication) are exercised under
// contention.

ninfer::EngineOptions agent_engine_options(const char* artifact, std::uint32_t shared_prefixes,
                                           std::uint32_t private_continuations,
                                           std::uint32_t device_slots, std::uint32_t kv_capacity) {
    ninfer::EngineOptions options;
    options.artifact_path             = artifact;
    options.max_context               = 4096;
    options.kv_capacity               = ninfer::KvCapacityPolicy::explicit_capacity(kv_capacity);
    options.prefill_chunk             = 256;
    options.speculative.backend       = ninfer::SpeculativeBackend::Mtp;
    options.speculative.draft_tokens  = 3;
    options.speculative.proposal_head = ninfer::ProposalHead::Optimized;
    options.max_concurrency           = 2;
    options.max_pending_requests      = 2;
    options.context_cache.device_state_slots                = device_slots;
    options.context_cache.host_state_slots                  = 8;
    options.context_cache.host_kv_capacity_bytes            = 256ULL << 20;
    options.context_cache.max_private_continuations         = private_continuations;
    options.context_cache.max_shared_prefixes               = shared_prefixes;
    options.context_cache.max_long_anchors_per_continuation = 0;
    options.context_cache.recency_eviction          = true;
    options.context_cache.kv_lease_growth           = true;
    return options;
}

std::string agent_tool_json(std::string_view name, std::string_view description) {
    std::string json = "{\"type\":\"function\",\"function\":{\"name\":\"";
    json += name;
    json += "\",\"description\":\"";
    json += description;
    json += "\",\"parameters\":{\"type\":\"object\",\"properties\":{\"value\":{\"type\":\"string\"}"
            "},\"required\":[\"value\"]}}}";
    return json;
}

ninfer::ChatMessage agent_text_message(ninfer::ChatRole role, std::string text) {
    ninfer::ChatMessage message;
    message.role = role;
    message.parts.push_back(ninfer::MessagePart{
        .kind = ninfer::MessagePartKind::Text, .text = std::move(text), .media = {}});
    return message;
}

// Builds a realistic agent prompt: a leading System message + the tool definitions (the shared
// stable prefix, marked at the ToolBoundary after the last tool) + a multi-turn conversation.
// Thinking is on and preserved, mirroring the production agent.
ninfer::PromptInput agent_prompt(std::string system, std::vector<std::string> tools,
                                 std::vector<ninfer::ChatMessage> conversation,
                                 bool enable_thinking) {
    ninfer::PromptInput input;
    input.messages.push_back(agent_text_message(ninfer::ChatRole::System, std::move(system)));
    for (auto& turn : conversation) { input.messages.push_back(std::move(turn)); }
    input.options.enable_thinking   = enable_thinking;
    input.options.preserve_thinking = true;
    for (auto& tool : tools) { input.options.tool_jsons.push_back(std::move(tool)); }
    input.context_cache.markers.push_back(ninfer::PromptCacheMarker{
        .kind             = ninfer::PromptCacheMarkerKind::SharedStablePrefix,
        .evidence         = ninfer::SharedCandidateEvidence::ExplicitBoundary,
        .location         = ninfer::PromptCacheMarkerLocation::ToolBoundary,
        .after_tool_count = static_cast<std::uint32_t>(tools.size()),
    });
    input.context_cache.session_key = "agent-session";
    input.context_cache.retention   = ninfer::CacheRetentionHint::LiveSession;
    return input;
}

int exercise_registered_frontend(const ninfer::Engine& engine) {
    const auto thinking_tokens    = engine.count_tokens(chinese_chat(true));
    const auto no_thinking_tokens = engine.count_tokens(chinese_chat(false));
    const auto model_name         = engine.load_summary().model_name;
    const auto goldens            = registered_frontend_goldens(model_name);
    if (!goldens) {
        std::cerr << "registered tokenizer/chat template has no prompt golden: model="
                  << model_name << '\n';
        return 1;
    }
    if (thinking_tokens != goldens->thinking_tokens ||
        no_thinking_tokens != goldens->no_thinking_tokens) {
        std::cerr << "registered tokenizer/chat template changed a prompt golden: model="
                  << model_name << " thinking=" << thinking_tokens << "/"
                  << goldens->thinking_tokens << " no_thinking=" << no_thinking_tokens << "/"
                  << goldens->no_thinking_tokens << '\n';
        return 1;
    }
    return 0;
}

class ObservationSink final : public ninfer::OutputSink {
public:
    void start(ninfer::GenerationStart start) override {
        if (started_) { valid_ = false; }
        started_ = true;
        start_   = start;
    }

    void progress(ninfer::PromptProgress progress) override {
        if (!started_ || timing_seen_ ||
            progress.total_prompt_tokens != start_.prompt.prompt_tokens ||
            progress.reused_prompt_tokens != start_.reused_prompt_tokens ||
            progress.processed_prompt_tokens < last_processed_ ||
            progress.processed_prompt_tokens > progress.total_prompt_tokens ||
            progress.elapsed_ns < last_progress_elapsed_ns_) {
            valid_ = false;
        }
        last_processed_           = progress.processed_prompt_tokens;
        last_progress_elapsed_ns_ = progress.elapsed_ns;
    }

    void timing(ninfer::GenerationTimingObservation timing) override {
        if (!started_ || last_processed_ != start_.prompt.prompt_tokens ||
            (timing_seen_ && (timing.generated_tokens < last_timing_.generated_tokens ||
                              timing.prompt_elapsed_ns != last_timing_.prompt_elapsed_ns ||
                              timing.generation_elapsed_ns < last_timing_.generation_elapsed_ns))) {
            valid_ = false;
        }
        timing_seen_ = true;
        last_timing_ = timing;
    }

    void publish(ninfer::OutputDelta) override {
        if (!timing_seen_) { valid_ = false; }
    }

    [[nodiscard]] bool valid_for(const ninfer::GenerationResult& result) const {
        return valid_ && started_ && timing_seen_ && start_.reused_prompt_tokens == 0 &&
               last_processed_ == start_.prompt.prompt_tokens &&
               last_timing_.generated_tokens == result.generated_token_ids.size() &&
               result.timings.prompt_wall_seconds > 0.0 &&
               result.timings.generation_wall_seconds >= 0.0;
    }

private:
    ninfer::GenerationStart start_;
    ninfer::GenerationTimingObservation last_timing_;
    std::uint32_t last_processed_           = 0;
    std::uint64_t last_progress_elapsed_ns_ = 0;
    bool started_                           = false;
    bool timing_seen_                       = false;
    bool valid_                             = true;
};

int exercise_stream_observations(ninfer::Engine& engine) {
    std::vector<ninfer::TokenId> prompt(2050, 198);
    ninfer::RequestOptions request;
    request.execution.requested_output_tokens = 3;
    request.execution.sampling.temperature    = 0.0F;
    request.execution.allow_prefix_reuse      = false;
    request.stop.include_model_defaults       = false;
    const ninfer::GenerationObservationOptions observation{
        .phase_timings = true, .live_timings = true, .prompt_progress = true};

    ObservationSink sink;
    ninfer::GenerationHandle generation =
        engine.submit(engine.prepare_tokens(std::move(prompt)), std::move(request),
                      ninfer::OutputConsumerMode::Streaming, observation);
    const ninfer::GenerationResult result = generation.wait(&sink);
    if (result.generated_token_ids.size() != 3 || !sink.valid_for(result)) {
        std::cerr
            << "stream observations lost prompt progress, commit timing, or publication order\n";
        return 1;
    }
    return 0;
}

int exercise_full_prefill_chunk(ninfer::Engine& engine) {
    constexpr std::size_t kChunkTokens = 1024;
    std::vector<ninfer::TokenId> prompt(kChunkTokens, 198);
    ninfer::RequestOptions options;
    options.execution.requested_output_tokens = 1;
    options.execution.sampling.temperature    = 0.0F;
    options.execution.allow_prefix_reuse      = false;
    options.stop.include_model_defaults       = false;

    const ninfer::GenerationResult result =
        engine.generate(engine.prepare_tokens(std::move(prompt)), options);
    if (result.generated_token_ids.size() != 1 ||
        result.finish_reason != ninfer::FinishReason::OutputLimit) {
        std::cerr << "full-chunk prefill did not complete through the planned workspace\n";
        return 1;
    }
    return 0;
}

int exercise_abandoned_handle_capacity(ninfer::Engine& engine) {
    const std::vector<ninfer::TokenId> prompt{248045, 846, 198, 5834, 248046, 198};
    ninfer::RequestOptions request;
    request.execution.requested_output_tokens = 1;
    request.execution.sampling.temperature    = 0.0F;
    request.execution.allow_prefix_reuse      = false;
    request.stop.include_model_defaults       = false;

    {
        auto abandoned = engine.submit(engine.prepare_tokens(prompt), request);
        if (!abandoned) {
            std::cerr << "abandonment fixture did not create a generation handle\n";
            return 1;
        }
    }
    const auto crossed = engine.generate(engine.prepare_tokens(prompt), request);
    if (crossed.generated_token_ids.size() != 1) {
        std::cerr << "request after an abandoned handle did not complete\n";
        return 1;
    }

    auto first      = engine.submit(engine.prepare_tokens(prompt), request);
    auto second     = engine.submit(engine.prepare_tokens(prompt), request);
    bool overloaded = false;
    try {
        auto third = engine.submit(engine.prepare_tokens(prompt), request);
        (void)third;
    } catch (const ninfer::RequestError& error) {
        overloaded = error.kind() == ninfer::RequestErrorKind::Overloaded;
    }
    if (!overloaded) {
        std::cerr << "outstanding capacity was released twice or not enforced\n";
        return 1;
    }
    if (first.wait().generated_token_ids.size() != 1 ||
        second.wait().generated_token_ids.size() != 1) {
        std::cerr << "requests retained after the overload check did not complete\n";
        return 1;
    }
    return 0;
}

int exercise_zero_suffix_reuse(ninfer::Engine& engine, const std::vector<ninfer::TokenId>& prompt) {
    ninfer::RequestOptions baseline_options;
    baseline_options.execution.requested_output_tokens = 8;
    baseline_options.execution.sampling.temperature    = 0.0F;
    baseline_options.execution.allow_prefix_reuse      = true;
    baseline_options.stop.include_model_defaults       = false;
    const ninfer::GenerationResult baseline =
        engine.generate(engine.prepare_tokens(prompt), baseline_options);
    if (baseline.generated_token_ids.size() != 8) {
        std::cerr << "zero-suffix baseline did not generate eight tokens\n";
        return 1;
    }

    std::vector<ninfer::TokenId> exact_frontier = prompt;
    exact_frontier.insert(exact_frontier.end(), baseline.generated_token_ids.begin(),
                          baseline.generated_token_ids.end() - 1);

    ninfer::RequestOptions reuse_options;
    reuse_options.execution.requested_output_tokens = 2;
    reuse_options.execution.sampling.temperature    = 0.0F;
    reuse_options.execution.allow_prefix_reuse      = true;
    reuse_options.stop.include_model_defaults       = false;
    const ninfer::GenerationResult reused =
        engine.generate(engine.prepare_tokens(exact_frontier), reuse_options);
    if (reused.reused_prompt_tokens != exact_frontier.size()) {
        std::cerr << "zero-suffix reuse count is " << reused.reused_prompt_tokens << ", expected "
                  << exact_frontier.size() << '\n';
        return 1;
    }
    if (reused.generated_token_ids.size() != 2 ||
        reused.finish_reason != ninfer::FinishReason::OutputLimit) {
        std::cerr << "zero-suffix reuse did not resume from the retained target frontier\n";
        return 1;
    }
    return 0;
}

int exercise_prefix(ninfer::Engine& engine) {
    ninfer::RequestOptions first_options;
    first_options.execution.requested_output_tokens = 5;
    first_options.execution.sampling.temperature    = 0.0F;
    first_options.stop.include_model_defaults       = false;

    const std::vector<ninfer::TokenId> prompt{248045, 846, 198, 5834, 248046, 198};
    const ninfer::GenerationResult first =
        engine.generate(engine.prepare_tokens(prompt), first_options);
    if (first.generated_token_ids.size() != 5) {
        std::cerr << "first request did not generate five tokens\n";
        return 1;
    }

    std::vector<ninfer::TokenId> continuation = prompt;
    continuation.insert(continuation.end(), first.generated_token_ids.begin(),
                        first.generated_token_ids.end());
    continuation.push_back(198);

    ninfer::RequestOptions reuse_options;
    reuse_options.execution.requested_output_tokens = 5;
    reuse_options.execution.sampling.temperature    = 0.0F;
    reuse_options.execution.allow_prefix_reuse      = true;
    reuse_options.stop.include_model_defaults       = false;
    const ninfer::GenerationResult reused =
        engine.generate(engine.prepare_tokens(continuation), reuse_options);

    const std::uint32_t expected_reuse =
        static_cast<std::uint32_t>(prompt.size() + first.generated_token_ids.size() - 1);
    if (reused.reused_prompt_tokens != expected_reuse) {
        std::cerr << "append reuse count is " << reused.reused_prompt_tokens << ", expected "
                  << expected_reuse << '\n';
        return 1;
    }

    if (const int result = exercise_zero_suffix_reuse(engine, prompt); result != 0) {
        return result;
    }

    return 0;
}

// A conversation finished while resident must reach the disk tier at the orderly stop: the first
// Engine's teardown writes its retained endpoint. A second Engine with restore enabled
// must seed the follow-up from it instead of re-prefilling.
int exercise_disk_kv_shutdown_restore(const char* artifact) {
    const std::filesystem::path root =
        std::filesystem::temp_directory_path() /
        ("ninfer_disk_kv_shutdown_" + std::to_string(std::random_device{}()));
    struct Cleanup {
        std::filesystem::path path;
        ~Cleanup() {
            std::error_code error;
            std::filesystem::remove_all(path, error);
        }
    } cleanup{root};
    std::error_code create_error;
    std::filesystem::create_directories(root, create_error);
    if (create_error) {
        std::cerr << "disk KV shutdown: could not create the tier directory: "
                  << create_error.message() << '\n';
        return 1;
    }
    auto options = [&](bool restore) {
        ninfer::EngineOptions value;
        value.artifact_path                    = artifact;
        value.max_context                      = 512;
        value.kv_capacity                      = ninfer::KvCapacityPolicy::explicit_capacity(512);
        value.prefill_chunk                    = 256;
        value.speculative.backend              = ninfer::SpeculativeBackend::Mtp;
        value.speculative.draft_tokens         = 3;
        value.speculative.proposal_head        = ninfer::ProposalHead::Optimized;
        value.max_concurrency                  = 1;
        value.max_pending_requests             = 1;
        value.context_cache.device_state_slots = 1;
        value.context_cache.hybrid.session_files = true;
        value.context_cache.disk_kv_path       = root;
        value.context_cache.disk_kv_restore    = restore;
        return value;
    };
    auto request_options = [] {
        ninfer::RequestOptions value;
        value.execution.requested_output_tokens = 5;
        value.execution.sampling.temperature    = 0.0F;
        value.execution.allow_prefix_reuse      = true;
        value.stop.include_model_defaults       = false;
        return value;
    };

    const std::vector<ninfer::TokenId> prompt{248045, 846, 198, 5834, 248046, 198};
    std::vector<ninfer::TokenId> first_generated;
    std::uint32_t first_prompt_tokens = 0;
    {
        ninfer::Engine engine(options(false));
        const ninfer::GenerationResult first =
            engine.generate(engine.prepare_tokens(prompt), request_options());
        if (first.generated_token_ids.size() != 5) {
            std::cerr << "disk KV shutdown: source request did not generate five tokens\n";
            return 1;
        }
        first_generated     = first.generated_token_ids;
        first_prompt_tokens = first.prompt.prompt_tokens;
    }
    // The scope end is the orderly stop: the still-resident continuation must be written before
    // its memory is released, or the second Engine finds an empty tier.

    std::vector<ninfer::TokenId> continuation = prompt;
    continuation.insert(continuation.end(), first_generated.begin(), first_generated.end());
    continuation.push_back(198);

    {
        ninfer::Engine engine(options(true));
        const ninfer::GenerationResult restored =
            engine.generate(engine.prepare_tokens(continuation), request_options());
        // The final sampled token was never executed, so the stored continuation stops one
        // short of the full ledger: the follow-up re-executes that last token.
        const std::uint32_t expected_reuse = first_prompt_tokens + first_generated.size() - 1U;
        if (restored.reused_prompt_tokens != expected_reuse ||
            restored.generated_token_ids.size() != 5) {
            std::cerr << "disk KV shutdown: the resident continuation was not restorable after "
                         "restart: reused="
                      << restored.reused_prompt_tokens << '/' << expected_reuse << " path="
                      << static_cast<int>(restored.prefix_reuse_path) << " outputs="
                      << restored.generated_token_ids.size() << '\n';
            return 1;
        }
    }
    return 0;
}

ninfer::EngineOptions slot_engine_options(const char* artifact, bool auto_save,
                                           std::vector<ninfer::SlotAutoSaveEvent>* events,
                                           std::mutex* events_mutex) {
    ninfer::EngineOptions options;
    options.artifact_path                        = artifact;
    options.max_context                          = 1024;
    options.kv_capacity                          = ninfer::KvCapacityPolicy::explicit_capacity(1024);
    options.prefill_chunk                        = 256;
    options.speculative.backend                  = ninfer::SpeculativeBackend::Mtp;
    options.speculative.draft_tokens             = 3;
    options.speculative.proposal_head            = ninfer::ProposalHead::Optimized;
    options.max_concurrency                      = 1;
    options.max_pending_requests                 = 1;
    options.context_cache.hybrid.session_files = true;
    options.context_cache.host_cache_budget_bytes = std::size_t{768} << 20U;
    options.slot_auto_save.enabled                          = auto_save;
    if (events != nullptr) {
        options.slot_auto_save.listener = [events, events_mutex](const ninfer::SlotAutoSaveEvent& e) {
            std::scoped_lock lock(*events_mutex);
            events->push_back(e);
        };
    }
    return options;
}

ninfer::PromptInput slot_conversation(const std::vector<std::string>& turns) {
    ninfer::PromptInput prompt;
    for (std::size_t index = 0; index < turns.size(); ++index) {
        ninfer::ChatMessage message;
        message.role = index % 2 == 0 ? ninfer::ChatRole::User : ninfer::ChatRole::Assistant;
        message.parts.push_back(ninfer::MessagePart{
            .kind = ninfer::MessagePartKind::Text, .text = turns[index], .media = {}});
        prompt.messages.push_back(std::move(message));
    }
    prompt.options.enable_thinking = false;
    return prompt;
}

// A saved session restored into a fresh Engine must behave exactly like the warm session it was
// saved from: the continuation reuses the restored prefix, and greedy output matches a control
// Engine that never evicted it token for token. Digest preconditions, corrupt files, and the
// auto-save spill on involuntary eviction are checked on the same artifact.
int exercise_slot_persistence(const char* artifact) {
    auto options = [&](bool auto_save, std::vector<ninfer::SlotAutoSaveEvent>* events,
                       std::mutex* events_mutex) {
        return slot_engine_options(artifact, auto_save, events, events_mutex);
    };
    const std::filesystem::path directory =
        std::filesystem::temp_directory_path() / "ninfer-slot-persistence-test";
    std::filesystem::remove_all(directory);
    std::filesystem::create_directories(directory);
    const std::string file = (directory / "session.bin").string();

    ninfer::RequestOptions request;
    request.execution.requested_output_tokens = 12;
    request.execution.sampling.temperature    = 0.0F;
    request.execution.allow_prefix_reuse      = true;
    request.stop.include_model_defaults       = false;

    const std::vector<std::string> first{
        "List three uses for a lathe in a small workshop, one line each."};
    const auto second_turn = [&](const ninfer::GenerationResult& reply) {
        std::vector<std::string> turns = first;
        turns.push_back(reply.content);
        turns.push_back("Which of those needs the most care with tool speed?");
        return turns;
    };

    // Control: the warm session continues without ever leaving the device.
    std::vector<ninfer::TokenId> control_tokens;
    {
        ninfer::Engine control(options(false, nullptr, nullptr));
        const ninfer::GenerationResult reply =
            control.generate(control.prepare(slot_conversation(first)), request);
        const ninfer::GenerationResult next =
            control.generate(control.prepare(slot_conversation(second_turn(reply))), request);
        control_tokens = next.generated_token_ids;
        if (next.reused_prompt_tokens == 0) {
            std::cerr << "control continuation did not reuse its warm session\n";
            return 1;
        }
    }

    std::mutex events_mutex;
    std::vector<ninfer::SlotAutoSaveEvent> events;
    std::string saved_digest;
    std::uint32_t saved_tokens = 0;
    std::vector<std::string> continued;
    {
        ninfer::Engine engine(options(true, &events, &events_mutex));
        const ninfer::GenerationResult reply =
            engine.generate(engine.prepare(slot_conversation(first)), request);
        if (reply.slot < 0 || reply.session_digest.size() != 16) {
            std::cerr << "retained session reported no slot identity: slot=" << reply.slot << '\n';
            return 1;
        }
        const auto states = engine.slot_states();
        if (states.size() != 1 || !states[0].retained ||
            states[0].session_digest != reply.session_digest || states[0].checkpoints.empty() ||
            states[0].checkpoints.back().frontier + 1U != states[0].prompt_tokens) {
            std::cerr << "slot listing does not describe the retained session\n";
            return 1;
        }
        const auto previous = directory / "previous.bin";
        std::ofstream(previous, std::ios::binary) << "NINFSES1payload";
        for (bool writing : {false, true}) {
            try {
                if (writing) {
                    (void)engine.save_slot(0, previous.string());
                } else {
                    (void)engine.restore_slot(0, previous.string());
                }
                std::cerr << "old slot accepted\n";
                return 1;
            } catch (const std::invalid_argument&) {}
        }
        if (std::filesystem::file_size(previous) != 15 ||
            engine.slot_states().at(0).session_digest != reply.session_digest) {
            std::cerr << "old slot changed the file or the live session\n";
            return 1;
        }
        bool mismatch_refused = false;
        try {
            (void)engine.save_slot(static_cast<std::uint32_t>(reply.slot), file,
                                   "0000000000000000");
        } catch (const ninfer::SlotSessionMismatch&) { mismatch_refused = true; }
        if (!mismatch_refused) {
            std::cerr << "save accepted a mismatched if_digest\n";
            return 1;
        }
        const ninfer::SlotSaveResult saved = engine.save_slot(
            static_cast<std::uint32_t>(reply.slot), file, reply.session_digest);
        if (saved.session_digest != reply.session_digest || saved.tokens != states[0].prompt_tokens ||
            saved.bytes == 0 || std::filesystem::file_size(file) != saved.bytes) {
            std::cerr << "save reported an inconsistent snapshot\n";
            return 1;
        }
        saved_digest = saved.session_digest;
        saved_tokens = saved.tokens;
        continued    = second_turn(reply);

        // Grow the bound session one turn, then let an unrelated conversation evict it: the
        // auto-save must write the deeper session back to the bound file.
        const ninfer::GenerationResult grown =
            engine.generate(engine.prepare(slot_conversation(continued)), request);
        (void)engine.generate(
            engine.prepare(slot_conversation({"Name a hardwood that turns well on a lathe."})),
            request);
        const ninfer::SlotRestoreResult reread = engine.restore_slot(0, file);
        std::scoped_lock lock(events_mutex);
        if (events.size() != 1 || !events[0].error.empty() || events[0].skipped_behind_tokens ||
            events[0].tokens <= saved_tokens || reread.session_digest != grown.session_digest ||
            reread.tokens != events[0].tokens) {
            std::cerr << "eviction did not auto-save the grown session: events=" << events.size()
                      << " spilled=" << (events.empty() ? 0U : events[0].tokens)
                      << " saved=" << saved_tokens << '\n';
            return 1;
        }
    }

    // Restore the explicit first-turn snapshot into a fresh Engine and continue it.
    const std::string first_file = (directory / "first.bin").string();
    {
        ninfer::Engine writer(options(false, nullptr, nullptr));
        const ninfer::GenerationResult reply =
            writer.generate(writer.prepare(slot_conversation(first)), request);
        const ninfer::SlotSaveResult saved =
            writer.save_slot(static_cast<std::uint32_t>(reply.slot), first_file);
        if (saved.session_digest != saved_digest) {
            std::cerr << "the same first turn produced a different session digest\n";
            return 1;
        }
    }
    ninfer::Engine engine(options(false, nullptr, nullptr));
    {
        std::ofstream corrupt((directory / "corrupt.bin").string(), std::ios::binary);
        corrupt << "not a snapshot";
    }
    bool corrupt_refused = false;
    try {
        (void)engine.restore_slot(0, (directory / "corrupt.bin").string());
    } catch (const std::invalid_argument&) { corrupt_refused = true; }
    if (!corrupt_refused) {
        std::cerr << "restore accepted a corrupt snapshot\n";
        return 1;
    }
    {
        // One bit of the saved session is wrong.
        const std::string damaged = (directory / "damaged.bin").string();
        std::filesystem::copy_file(first_file, damaged);
        std::fstream file(damaged, std::ios::binary | std::ios::in | std::ios::out);
        const auto middle = static_cast<std::streamoff>(std::filesystem::file_size(damaged) / 2);
        file.seekg(middle);
        const char byte = static_cast<char>(file.get() ^ 1);
        file.seekp(middle);
        file.put(byte);
        file.close();
        bool damage_refused = false;
        try {
            (void)engine.restore_slot(0, damaged);
        } catch (const std::invalid_argument&) { damage_refused = true; }
        if (!damage_refused) {
            std::cerr << "restore accepted a damaged snapshot\n";
            return 1;
        }
    }
    const ninfer::SlotRestoreResult restored = engine.restore_slot(0, first_file);
    if (restored.session_digest != saved_digest || restored.tokens != saved_tokens) {
        std::cerr << "restore did not reproduce the saved session\n";
        return 1;
    }
    const ninfer::GenerationResult next =
        engine.generate(engine.prepare(slot_conversation(continued)), request);
    if (next.reused_prompt_tokens == 0 || next.generated_token_ids != control_tokens) {
        std::cerr << "restored continuation diverged from the warm control: reused="
                  << next.reused_prompt_tokens << " tokens=" << next.generated_token_ids.size()
                  << "/" << control_tokens.size() << '\n';
        return 1;
    }
    bool erase_refused = false;
    try {
        (void)engine.erase_slot(0, "0000000000000000");
    } catch (const ninfer::SlotSessionMismatch&) { erase_refused = true; }
    const std::uint32_t erased = engine.erase_slot(0, next.session_digest);
    if (!erase_refused || erased == 0 || engine.slot_states()[0].retained) {
        std::cerr << "erase did not honor its digest precondition or leave the slot vacant\n";
        return 1;
    }
    std::filesystem::remove_all(directory);
    return 0;
}

// A saved session returns into a pool that idle sessions and prefixes fill: the least recently used
// give up their room, and one that a file holds is written back first.
int exercise_slot_restore_pressure(const char* artifact) {
    const std::filesystem::path directory =
        std::filesystem::temp_directory_path() / "ninfer-slot-pressure-test";
    std::filesystem::remove_all(directory);
    std::filesystem::create_directories(directory);

    ninfer::EngineOptions options;
    options.artifact_path                        = artifact;
    options.max_context                          = 512;
    options.kv_capacity                          = ninfer::KvCapacityPolicy::explicit_capacity(512);
    options.prefill_chunk                        = 256;
    options.context_cache.device_state_slots     = 4;
    options.context_cache.hybrid.session_files   = true;
    options.context_cache.host_state_slots       = 4;
    options.context_cache.host_kv_capacity_bytes = std::size_t{64} << 20U;
    options.context_cache.max_private_continuations         = 4;
    options.context_cache.max_shared_prefixes               = 2;
    options.context_cache.max_long_anchors_per_continuation = 0;
    ninfer::RequestOptions request;
    request.execution.requested_output_tokens = 4;
    request.execution.sampling.temperature    = 0.0F;
    request.stop.include_model_defaults       = false;
    const auto conversation                   = [](const std::string& word) {
        std::string text = "Analyze:";
        for (int index = 0; index < 380; ++index) { text += ' ' + word; }
        return slot_conversation({text});
    };

    ninfer::Engine engine(std::move(options));
    const auto first       = engine.generate(engine.prepare(conversation("alpha")), request);
    const std::string file = (directory / "first.bin").string();
    if (first.slot < 0) {
        std::cerr << "slot pressure: the first session was not retained\n";
        return 1;
    }
    const auto saved = engine.save_slot(static_cast<std::uint32_t>(first.slot), file);
    for (const char* word : {"beta", "gamma", "delta"}) {
        (void)engine.generate(engine.prepare(conversation(word)), request);
    }
    const auto restored = engine.restore_slot(0, file);
    if (restored.session_digest != saved.session_digest || restored.tokens != saved.tokens ||
        engine.slot_states().at(0).session_digest != saved.session_digest) {
        std::cerr << "slot pressure: the session did not return in place of idle ones\n";
        return 1;
    }
    std::filesystem::remove_all(directory);
    return 0;
}

// A host-side failure in the worker must fail only the request it touched, keep the FIFO queue,
// and leave the Engine serving; the third consecutive failure latches it. Failures are armed
// through the worker-fault seam and thrown after a prefill unit has executed, so each recovery
// releases a lane holding live KV pages and state. The conversations share a system prompt and
// place long anchors on it under Host pressure, so the cache the recovery clears is non-trivial.
// With NINFER_TEST_GRAFT set, the startup-pinned graft the recovery also releases must be
// reinstalled: a grafted request after the failures starts from the graft, as before them.
int exercise_worker_failure_recovery(const char* artifact) {
    ninfer::EngineOptions options;
    options.artifact_path                        = artifact;
    options.max_context                          = 1024;
    options.kv_capacity                          = ninfer::KvCapacityPolicy::explicit_capacity(1024);
    options.prefill_chunk                        = 256;
    options.speculative.backend                  = ninfer::SpeculativeBackend::Mtp;
    options.speculative.draft_tokens             = 3;
    options.speculative.proposal_head            = ninfer::ProposalHead::Optimized;
    options.max_concurrency                      = 1;
    options.max_pending_requests                 = 1;
    options.context_cache.device_state_slots     = 1;
    options.context_cache.host_state_slots       = 4;
    options.context_cache.host_kv_capacity_bytes = std::size_t{64} << 20U;
    options.context_cache.max_private_continuations         = 2;
    options.context_cache.max_shared_prefixes               = 4;
    options.context_cache.max_long_anchors_per_continuation = 2;
    // The armed failure is an invariant failure; recovering from it is opt-in.
    options.recover_invariant_failures = true;
    ninfer::test::add_test_graft(options);
    ninfer::Engine engine(std::move(options));

    ninfer::RequestOptions request;
    request.execution.requested_output_tokens = 1;
    request.execution.sampling.temperature    = 0.0F;
    request.execution.allow_prefix_reuse      = true;
    request.stop.include_model_defaults       = false;

    const auto grafted = [&]() -> std::optional<ninfer::GenerationResult> {
        if (!ninfer::test::graft_configured()) { return std::nullopt; }
        ninfer::PromptInput input;
        input.messages.push_back(ninfer::ChatMessage{
            .role = ninfer::ChatRole::User, .parts = {ninfer::MessagePart{.text = "Who are you?"}}});
        input.options.graft = "g";
        ninfer::RequestOptions graft_request = request;
        graft_request.execution.requested_output_tokens = 8;
        return engine.generate(engine.prepare(std::move(input)), graft_request);
    };
    const std::optional<ninfer::GenerationResult> graft_before = grafted();
    if (graft_before && graft_before->reused_prompt_tokens == 0) {
        std::cerr << "grafted request did not start from the graft\n";
        return 1;
    }

    std::string system =
        "You are a careful engineering assistant. Follow the house style: short sentences, units "
        "on every number, and name the assumption behind every estimate.";
    for (int line = 0; line < 12; ++line) {
        system += " Rule " + std::to_string(line) +
                  ": prefer measured figures to recalled ones, and say which you used.";
    }
    const auto conversation = [&](const std::vector<std::string>& turns) {
        ninfer::PromptInput prompt;
        ninfer::ChatMessage head;
        head.role = ninfer::ChatRole::System;
        head.parts.push_back(ninfer::MessagePart{
            .kind = ninfer::MessagePartKind::Text, .text = system, .media = {}});
        prompt.messages.push_back(std::move(head));
        for (std::size_t index = 0; index < turns.size(); ++index) {
            ninfer::ChatMessage message;
            message.role = index % 2 == 0 ? ninfer::ChatRole::User : ninfer::ChatRole::Assistant;
            message.parts.push_back(ninfer::MessagePart{
                .kind = ninfer::MessagePartKind::Text, .text = turns[index], .media = {}});
            prompt.messages.push_back(std::move(message));
        }
        prompt.options.enable_thinking = false;
        prompt.context_cache.markers.push_back(ninfer::PromptCacheMarker{
            .after_message_count = 1,
            .kind                = ninfer::PromptCacheMarkerKind::PrivateLongAnchor,
            .location            = ninfer::PromptCacheMarkerLocation::MessageBoundary,
        });
        return prompt;
    };

    enum class Outcome { Served, Failed, Unavailable, Malformed };
    const auto wait_for = [](ninfer::GenerationHandle& handle) {
        try {
            const ninfer::GenerationResult result = handle.wait();
            return result.generated_token_ids.size() == 1 ? Outcome::Served : Outcome::Malformed;
        } catch (const ninfer::RequestError& error) {
            return error.kind() == ninfer::RequestErrorKind::Unavailable ? Outcome::Unavailable
                                                                         : Outcome::Failed;
        } catch (const std::exception&) { return Outcome::Failed; }
    };

    std::array<std::vector<std::string>, 2> turns{
        std::vector<std::string>{"Plan a three-day walking route through the lake district."},
        std::vector<std::string>{"Summarise the trade-offs between paged and contiguous KV."}};
    const auto grow = [&](std::uint32_t round) {
        for (std::size_t lineage = 0; lineage < turns.size(); ++lineage) {
            turns[lineage].push_back("Answer " + std::to_string(round) + " for lineage " +
                                     std::to_string(lineage) + ", with enough detail to fill a page.");
            turns[lineage].push_back("Continue with part " + std::to_string(round + 1) + ".");
        }
    };

    // Recovery: one failure per round, with the second conversation queued behind it. The rounds
    // outnumber the consecutive-failure limit and still recover, because each successful unit of
    // the served request resets the streak.
    constexpr std::uint32_t kConsecutiveRecoveries = 8; // EngineCore::kOomMaxRecoveries
    constexpr std::uint32_t kRecoveryRounds        = kConsecutiveRecoveries + 1U;
    for (std::uint32_t round = 0; round < kRecoveryRounds; ++round) {
        ninfer::runtime::arm_worker_failures(1);
        ninfer::GenerationHandle first =
            engine.submit(engine.prepare(conversation(turns[0])), request);
        ninfer::GenerationHandle second =
            engine.submit(engine.prepare(conversation(turns[1])), request);
        const Outcome first_outcome  = wait_for(first);
        const Outcome second_outcome = wait_for(second);
        if (first_outcome != Outcome::Failed || second_outcome != Outcome::Served ||
            !engine.is_available()) {
            ninfer::runtime::arm_worker_failures(0);
            std::cerr << "worker-recovery round " << round
                      << ": first=" << static_cast<int>(first_outcome)
                      << " second=" << static_cast<int>(second_outcome)
                      << " available=" << engine.is_available() << "\n";
            return 1;
        }
        grow(round);
    }
    const std::uint64_t recoveries = engine.runtime_stats().engine_recoveries;
    if (recoveries != kRecoveryRounds) {
        std::cerr << "worker recovery accounting is inconsistent: recoveries=" << recoveries
                  << "\n";
        return 1;
    }
    if (graft_before) {
        const std::optional<ninfer::GenerationResult> graft_after = grafted();
        if (graft_after->reused_prompt_tokens != graft_before->reused_prompt_tokens ||
            graft_after->generated_token_ids != graft_before->generated_token_ids) {
            std::cerr << "the pinned graft was not reinstalled by recovery: reused before="
                      << graft_before->reused_prompt_tokens
                      << " after=" << graft_after->reused_prompt_tokens << "\n";
            return 1;
        }
    }

    // Numerical failures (non-finite logits). During generation only the row's request ends: no
    // recovery runs and the prefix cache still serves the conversation. At the end of a prompt
    // nothing vouches for what the pass cached, so the Engine recovers and serves the next request.
    {
        const auto numerical = [](ninfer::GenerationHandle& handle) {
            try {
                (void)handle.wait();
                return false;
            } catch (const ninfer::RequestError& error) {
                return error.kind() == ninfer::RequestErrorKind::NumericalFailure;
            } catch (const std::exception&) { return false; }
        };
        ninfer::RequestOptions longer                = request;
        longer.execution.requested_output_tokens     = 8;
        const ninfer::GenerationResult warm =
            engine.generate(engine.prepare(conversation(turns[0])), longer);
        const ninfer::GenerationResult again =
            engine.generate(engine.prepare(conversation(turns[0])), longer);
        const std::uint64_t before_decode = engine.runtime_stats().engine_recoveries;
        ninfer::runtime::arm_decode_numerical_faults(1);
        ninfer::GenerationHandle decode_fault =
            engine.submit(engine.prepare(conversation(turns[0])), longer);
        const bool decode_failed = numerical(decode_fault);
        ninfer::runtime::arm_decode_numerical_faults(0);
        const bool decode_available = engine.is_available();
        const std::uint64_t after_decode = engine.runtime_stats().engine_recoveries;
        const ninfer::GenerationResult after =
            engine.generate(engine.prepare(conversation(turns[0])), longer);
        if (!decode_failed || !decode_available || after_decode != before_decode ||
            warm.generated_token_ids.size() != 8 ||
            again.generated_token_ids != warm.generated_token_ids ||
            after.generated_token_ids != warm.generated_token_ids ||
            again.reused_prompt_tokens == 0 ||
            after.reused_prompt_tokens < again.reused_prompt_tokens) {
            std::cerr << "a numerical failure while generating did not end one request only: "
                      << "failed=" << decode_failed << " available=" << decode_available
                      << " recoveries=" << (after_decode - before_decode)
                      << " reused again=" << again.reused_prompt_tokens
                      << " after=" << after.reused_prompt_tokens << " same="
                      << (after.generated_token_ids == warm.generated_token_ids) << "\n";
            return 1;
        }
        ninfer::runtime::arm_prefill_numerical_faults(1);
        ninfer::GenerationHandle prefill_fault =
            engine.submit(engine.prepare(conversation(turns[1])), request);
        const bool prefill_failed = numerical(prefill_fault);
        ninfer::runtime::arm_prefill_numerical_faults(0);
        const std::uint64_t after_prefill = engine.runtime_stats().engine_recoveries;
        ninfer::GenerationHandle served =
            engine.submit(engine.prepare(conversation(turns[0])), longer);
        ninfer::GenerationResult recovered;
        try {
            recovered = served.wait();
        } catch (const std::exception&) {}
        if (!prefill_failed || after_prefill != after_decode + 1U || !engine.is_available() ||
            recovered.generated_token_ids != warm.generated_token_ids ||
            recovered.reused_prompt_tokens >= again.reused_prompt_tokens) {
            std::cerr << "a numerical failure at the end of a prompt did not recover the Engine: "
                      << "failed=" << prefill_failed
                      << " recoveries=" << (after_prefill - after_decode)
                      << " available=" << engine.is_available()
                      << " reused=" << recovered.reused_prompt_tokens << " same="
                      << (recovered.generated_token_ids == warm.generated_token_ids) << "\n";
            return 1;
        }
        std::cout << "numerical-failure: decode ended one request (reused "
                  << after.reused_prompt_tokens << " after it), prompt fault recovered (reused "
                  << recovered.reused_prompt_tokens << ")\n";
    }
    const std::uint64_t before_streak = engine.runtime_stats().engine_recoveries;

    // Latch: consecutive failures with no successful unit between them. The first
    // kConsecutiveRecoveries recover; the next latches, and the Engine then refuses work.
    ninfer::runtime::arm_worker_failures(kConsecutiveRecoveries + 1U);
    std::array<Outcome, kConsecutiveRecoveries + 1U> streak{};
    for (std::size_t index = 0; index < streak.size(); ++index) {
        ninfer::GenerationHandle handle =
            engine.submit(engine.prepare(conversation(turns[index % 2])), request);
        streak[index] = wait_for(handle);
    }
    ninfer::runtime::arm_worker_failures(0);
    const std::uint64_t streak_recoveries =
        engine.runtime_stats().engine_recoveries - before_streak;
    bool recovered_prefix = true;
    for (std::size_t index = 0; index < kConsecutiveRecoveries; ++index) {
        recovered_prefix = recovered_prefix && streak[index] == Outcome::Failed;
    }
    if (!recovered_prefix || streak.back() == Outcome::Served ||
        streak_recoveries != kConsecutiveRecoveries || engine.is_available()) {
        std::cerr << "consecutive worker failures did not latch after the recovery limit: last="
                  << static_cast<int>(streak.back()) << " recoveries=" << streak_recoveries
                  << " available=" << engine.is_available() << "\n";
        return 1;
    }
    std::cout << "worker-failure-recovery: recoveries=" << recoveries
              << " queued_served=" << kRecoveryRounds
              << " latched_after=" << (kConsecutiveRecoveries + 1U)
              << " graft_reinstalled=" << (graft_before ? "yes" : "not configured") << "\n";
    return 0;
}

class CancelAtProgressSink final : public ninfer::OutputSink {
public:
    explicit CancelAtProgressSink(std::uint32_t cancel_at) : cancel_at_(cancel_at) {}

    void start(ninfer::GenerationStart) override {}

    void progress(ninfer::PromptProgress progress) override {
        if (progress.processed_prompt_tokens + progress.reused_prompt_tokens >= cancel_at_) {
            reached_.store(true, std::memory_order_release);
        }
    }

    void timing(ninfer::GenerationTimingObservation) override {}

    void publish(ninfer::OutputDelta) override {}

    [[nodiscard]] bool reached() const noexcept { return reached_.load(std::memory_order_acquire); }

private:
    std::uint32_t cancel_at_;
    std::atomic<bool> reached_{false};
};

ninfer::PromptInput progress_anchor_prompt() {
    // One long user message: no interior message boundary exists, so only the progress anchors
    // give the prefill anywhere to keep what it computed.
    std::string text = "Read the following log and answer the question at the end.";
    for (int line = 0; line < 160; ++line) {
        text += " Entry " + std::to_string(line) + ": the pump on line " +
                std::to_string(line % 17) + " reported " + std::to_string(line * 37 % 1013) +
                " kPa and the operator noted nothing unusual.";
    }
    text += " Question: which line reported the highest pressure?";
    ninfer::ChatMessage message;
    message.role = ninfer::ChatRole::User;
    message.parts.push_back(
        ninfer::MessagePart{.kind = ninfer::MessagePartKind::Text, .text = text, .media = {}});
    ninfer::PromptInput prompt;
    prompt.messages.push_back(std::move(message));
    prompt.options.enable_thinking = false;
    return prompt;
}

// A client that times out part way through a long prompt and retries must not start over. Under
// MTP a prefill cut before its last chunk cannot be salvaged as an endpoint, so the cancelled
// prefill publishes the progress anchors it captured, the identical retry restores the deepest
// one, and greedy output matches a request that was never cancelled. With progress anchors off
// the same cancel leaves nothing behind, which pins that the saving comes from them.
int exercise_cancelled_prefill_progress(const char* artifact) {
    constexpr std::uint32_t kStride = 512;
    ninfer::RequestOptions request;
    request.execution.requested_output_tokens = 8;
    request.execution.sampling.temperature    = 0.0F;
    request.execution.allow_prefix_reuse      = true;
    request.stop.include_model_defaults       = false;

    const auto options = [&](std::uint32_t stride) {
        auto engine_options = ::engine_options(artifact);
        engine_options.prefill_chunk = 1024;
        engine_options.context_cache.hybrid.max_new_taps = stride == 0 ? 0U : 8U;
        engine_options.max_context = 8192;
        engine_options.kv_capacity = ninfer::KvCapacityPolicy::explicit_capacity(8192);
        engine_options.context_cache.progress_anchor_tokens = stride;
        return engine_options;
    };

    ninfer::GenerationResult control;
    {
        ninfer::Engine engine(options(0));
        control = engine.generate(engine.prepare(progress_anchor_prompt()), request);
    }
    const std::uint32_t prompt_tokens = control.prompt.prompt_tokens;
    if (control.generated_token_ids.size() != 8 || prompt_tokens < 6U * kStride) {
        std::cerr << "progress-anchor prompt is too short or did not generate: tokens="
                  << prompt_tokens << '\n';
        return 1;
    }
    const std::uint32_t cancel_at = prompt_tokens * 2U / 5U;

    const auto cancel_then_retry = [&](std::uint32_t stride, ninfer::GenerationResult& retried,
                                       ninfer::FinishReason& cancelled_reason) {
        ninfer::Engine engine(options(stride));
        CancelAtProgressSink sink(cancel_at);
        ninfer::GenerationHandle handle =
            engine.submit(engine.prepare(progress_anchor_prompt()), request,
                          ninfer::OutputConsumerMode::Streaming,
                          ninfer::GenerationObservationOptions{.prompt_progress = true});
        const ninfer::GenerationResult cancelled =
            handle.wait(&sink, ninfer::CancellationView([&sink] { return sink.reached(); }));
        cancelled_reason = cancelled.finish_reason;
        retried          = engine.generate(engine.prepare(progress_anchor_prompt()), request);
        return engine.is_available();
    };

    ninfer::GenerationResult kept;
    ninfer::GenerationResult dropped;
    ninfer::FinishReason kept_reason    = ninfer::FinishReason::None;
    ninfer::FinishReason dropped_reason = ninfer::FinishReason::None;
    if (!cancel_then_retry(kStride, kept, kept_reason) ||
        !cancel_then_retry(0, dropped, dropped_reason)) {
        std::cerr << "engine latched unavailable after a cancelled prefill\n";
        return 1;
    }
    std::cout << "cancelled-prefill-progress: prompt=" << prompt_tokens
              << " cancel_at=" << cancel_at
              << " kept_path=" << static_cast<int>(kept.prefix_reuse_path)
              << " kept_reused=" << kept.reused_prompt_tokens
              << " dropped_reused=" << dropped.reused_prompt_tokens << '\n';
    if (kept_reason != ninfer::FinishReason::Cancelled ||
        dropped_reason != ninfer::FinishReason::Cancelled) {
        std::cerr << "prefill finished before the cancel landed; the prompt is too short for this "
                     "GPU\n";
        return 1;
    }
    if (kept.prefix_reuse_path == ninfer::PrefixReusePath::Root ||
        kept.reused_prompt_tokens < 2U * kStride || kept.reused_prompt_tokens % kStride != 0 ||
        kept.reused_prompt_tokens >= prompt_tokens ||
        kept.reused_prompt_tokens > cancel_at + 2048U) {
        std::cerr << "the retry did not resume from a progress anchor\n";
        return 1;
    }
    if (dropped.reused_prompt_tokens != 0) {
        std::cerr << "a cancelled prefill with no taps left reusable state\n";
        return 1;
    }
    if (kept.generated_token_ids != control.generated_token_ids ||
        dropped.generated_token_ids != control.generated_token_ids) {
        std::cerr << "output after a cancelled prefill differs from an uncancelled request\n";
        return 1;
    }
    return 0;
}

int exercise_vision_embedding_cache(const char* artifact) {
    ninfer::Engine engine(engine_options(artifact));
    const auto generate = [&engine] {
        ninfer::MessagePart image;
        image.kind              = ninfer::MessagePartKind::Media;
        image.media.kind        = ninfer::MediaKind::Image;
        image.media.bytes       = gradient_ppm();
        image.media.media_type  = "image/x-portable-pixmap";
        image.media.source_name = "inline.ppm";
        ninfer::ChatMessage message;
        message.role = ninfer::ChatRole::User;
        message.parts.push_back(std::move(image));
        message.parts.push_back(ninfer::MessagePart{
            .kind = ninfer::MessagePartKind::Text, .text = "What is visible?", .media = {}});
        ninfer::PromptInput input;
        input.messages.push_back(std::move(message));
        input.options.enable_thinking = false;
        ninfer::RequestOptions options;
        options.execution.requested_output_tokens = 8;
        options.execution.sampling.temperature    = 0.0F;
        options.execution.allow_prefix_reuse      = false;
        options.stop.include_model_defaults       = false;
        return engine.generate(engine.prepare(std::move(input)), options);
    };
    const ninfer::GenerationResult encoded = generate();
    const ninfer::GenerationResult cached  = generate();
    if (!(encoded.timings.vision_seconds > 0.0) || cached.timings.vision_seconds != 0.0 ||
        encoded.reused_prompt_tokens != 0 || cached.reused_prompt_tokens != 0 ||
        encoded.generated_token_ids.size() != 8 ||
        cached.generated_token_ids != encoded.generated_token_ids) {
        std::cerr << "a repeated image did not take its rows from the embedding cache: vision="
                  << encoded.timings.vision_seconds << ',' << cached.timings.vision_seconds
                  << " reused=" << encoded.reused_prompt_tokens << ','
                  << cached.reused_prompt_tokens << '\n';
        return 1;
    }
    return 0;
}

int exercise_vision(ninfer::Engine& engine) {
    const auto image_bytes = gradient_ppm();
    auto image_part        = [](const std::vector<std::uint8_t>& bytes, std::string name) {
        ninfer::MessagePart image;
        image.kind              = ninfer::MessagePartKind::Media;
        image.media.kind        = ninfer::MediaKind::Image;
        image.media.bytes       = bytes;
        image.media.media_type  = "image/x-portable-pixmap";
        image.media.source_name = std::move(name);
        return image;
    };
    auto assistant_message = [](const ninfer::GenerationResult& result) {
        ninfer::ChatMessage message;
        message.role              = ninfer::ChatRole::Assistant;
        message.reasoning_content = result.reasoning;
        message.parts.push_back(ninfer::MessagePart{
            .kind = ninfer::MessagePartKind::Text, .text = result.content, .media = {}});
        return message;
    };
    auto first_input = [&](const std::vector<std::uint8_t>& bytes) {
        ninfer::ChatMessage message;
        message.role = ninfer::ChatRole::User;
        message.parts.push_back(image_part(bytes, "inline.ppm"));
        message.parts.push_back(ninfer::MessagePart{
            .kind = ninfer::MessagePartKind::Text, .text = "What is visible?", .media = {}});
        ninfer::PromptInput input;
        input.messages.push_back(std::move(message));
        input.options.enable_thinking   = false;
        input.context_cache.session_key = "vision-prefix-real";
        input.context_cache.retention   = ninfer::CacheRetentionHint::LiveSession;
        return input;
    };
    auto followup_input = [&](const std::vector<std::uint8_t>& bytes,
                              const ninfer::GenerationResult& first) {
        ninfer::PromptInput input = first_input(bytes);
        input.messages.push_back(assistant_message(first));
        ninfer::ChatMessage followup;
        followup.role = ninfer::ChatRole::User;
        followup.parts.push_back(ninfer::MessagePart{
            .kind = ninfer::MessagePartKind::Text, .text = "Give one more detail.", .media = {}});
        input.messages.push_back(std::move(followup));
        return input;
    };
    auto appended_media_input =
        [&](const std::vector<std::uint8_t>& old_bytes, const ninfer::GenerationResult& first,
            const ninfer::GenerationResult& second, const std::vector<std::uint8_t>& new_bytes) {
            ninfer::PromptInput input = followup_input(old_bytes, first);
            input.messages.push_back(assistant_message(second));
            ninfer::ChatMessage followup;
            followup.role = ninfer::ChatRole::User;
            followup.parts.push_back(image_part(new_bytes, "second.ppm"));
            followup.parts.push_back(ninfer::MessagePart{
                .kind = ninfer::MessagePartKind::Text, .text = "Compare the images.", .media = {}});
            input.messages.push_back(std::move(followup));
            return input;
        };

    auto options = [](bool reuse) {
        ninfer::RequestOptions result;
        result.execution.requested_output_tokens = 2;
        result.execution.sampling.temperature    = 0.0F;
        result.execution.allow_prefix_reuse      = reuse;
        result.stop.include_model_defaults       = false;
        return result;
    };

    // The 1024 merged Vision columns begin after the chat prefix, so the same item necessarily
    // crosses a 1024-token prefill boundary. Its host payload may be released after the first
    // encode, while later chunks must continue to reuse the resident Vision transient.
    ninfer::RequestOptions cross_chunk_options            = options(false);
    cross_chunk_options.execution.requested_output_tokens = 1;
    const ninfer::GenerationResult cross_chunk =
        engine.generate(engine.prepare(first_input(gradient_ppm(1024, 1024))), cross_chunk_options);
    if (!cross_chunk.prompt.has_media || cross_chunk.generated_token_ids.size() != 1) {
        std::cerr << "cross-chunk Vision item did not complete after releasing its host payload\n";
        return 1;
    }

    const ninfer::GenerationResult first =
        engine.generate(engine.prepare(first_input(image_bytes)), options(true));
    if (!first.prompt.has_media || first.generated_token_ids.size() != 2 ||
        first.finish_reason != ninfer::FinishReason::OutputLimit) {
        std::cerr << "real Vision request did not complete through the public Engine\n";
        return 1;
    }

    const ninfer::GenerationResult reused =
        engine.generate(engine.prepare(followup_input(image_bytes, first)), options(true));
    if (reused.reused_prompt_tokens == 0 || reused.timings.vision_seconds != 0.0 ||
        reused.generated_token_ids.size() != 2) {
        std::cerr << "same-media continuation did not reuse the resident Vision prefix: reused="
                  << reused.reused_prompt_tokens << " vision=" << reused.timings.vision_seconds
                  << '\n';
        return 1;
    }

    std::vector<std::uint8_t> second_image = image_bytes;
    second_image.back() ^= 0x5aU;
    const ninfer::GenerationResult appended = engine.generate(
        engine.prepare(appended_media_input(image_bytes, first, reused, second_image)),
        options(true));
    if (appended.reused_prompt_tokens == 0 || !(appended.timings.vision_seconds > 0.0) ||
        appended.generated_token_ids.size() != 2) {
        std::cerr << "new-media suffix did not preserve the old multimodal prefix: reused="
                  << appended.reused_prompt_tokens << " vision=" << appended.timings.vision_seconds
                  << '\n';
        return 1;
    }

    const ninfer::GenerationResult baseline = engine.generate(
        engine.prepare(appended_media_input(image_bytes, first, reused, second_image)),
        options(false));
    if (baseline.generated_token_ids.size() != 2 || baseline.reused_prompt_tokens != 0 ||
        !(baseline.timings.vision_seconds > 0.0)) {
        std::cerr << "uncached multimodal prefill did not recompute its media\n";
        return 1;
    }

    std::vector<std::uint8_t> changed_prefix = image_bytes;
    changed_prefix[changed_prefix.size() - 2] ^= 0x33U;
    const ninfer::GenerationResult miss = engine.generate(
        engine.prepare(appended_media_input(changed_prefix, first, reused, second_image)),
        options(true));
    if (miss.reused_prompt_tokens != 0) {
        std::cerr << "changed media content incorrectly reused placeholder-token KV\n";
        return 1;
    }

    ninfer::RequestOptions mtp_options            = options(false);
    mtp_options.execution.requested_output_tokens = 5;
    const ninfer::GenerationResult mtp_baseline =
        engine.generate(engine.prepare(first_input(image_bytes)), mtp_options);
    if (mtp_baseline.generated_token_ids.size() != 5 ||
        mtp_baseline.generated_token_ids[0] == mtp_baseline.generated_token_ids[1]) {
        std::cerr << "multimodal stop fixture did not produce distinct leading tokens\n";
        return 1;
    }
    ninfer::RequestOptions stop_options       = mtp_options;
    stop_options.execution.allow_prefix_reuse = true;
    stop_options.stop.token_ids.push_back(mtp_baseline.generated_token_ids[1]);
    const ninfer::GenerationResult stopped =
        engine.generate(engine.prepare(first_input(image_bytes)), stop_options);
    if (stopped.finish_reason != ninfer::FinishReason::StopToken ||
        stopped.generated_token_ids.empty() || stopped.speculative.rounds == 0 ||
        stopped.generated_token_ids.back() != stop_options.stop.token_ids.front()) {
        std::cerr << "multimodal custom stop did not terminate at the selected token: finish="
                  << static_cast<int>(stopped.finish_reason)
                  << " rounds=" << stopped.speculative.rounds
                  << " reused=" << stopped.reused_prompt_tokens << " tokens";
        for (const auto token : stopped.generated_token_ids) { std::cerr << ' ' << token; }
        std::cerr << " baseline";
        for (const auto token : mtp_baseline.generated_token_ids) { std::cerr << ' ' << token; }
        std::cerr << '\n';
        return 1;
    }
    const ninfer::GenerationResult stopped_reuse =
        engine.generate(engine.prepare(followup_input(image_bytes, stopped)), options(true));
    if (stopped_reuse.reused_prompt_tokens == 0 || stopped_reuse.timings.vision_seconds != 0.0) {
        std::cerr << "multimodal stop discarded its reusable boundary: reused="
                  << stopped_reuse.reused_prompt_tokens
                  << " vision=" << stopped_reuse.timings.vision_seconds << '\n';
        return 1;
    }

    // Exact registered rendering prefix before the first image-pad column:
    // <|im_start|>user\n<|vision_start|>. Reusing it places the MTP bridge directly on the first
    // Vision merger column rather than on an ordinary token embedding.
    const std::vector<ninfer::TokenId> visual_prefix{248045, 846, 198, 248053};
    ninfer::RequestOptions source_options            = options(true);
    source_options.execution.requested_output_tokens = 1;
    const ninfer::GenerationResult bridge_source =
        engine.generate(engine.prepare_tokens(visual_prefix), source_options);
    ninfer::RequestOptions bridge_options            = options(true);
    bridge_options.execution.requested_output_tokens = 5;
    const ninfer::GenerationResult visual_bridge =
        engine.generate(engine.prepare(first_input(image_bytes)), bridge_options);
    if (bridge_source.generated_token_ids.size() != 1 ||
        visual_bridge.reused_prompt_tokens != visual_prefix.size() ||
        !(visual_bridge.timings.vision_seconds > 0.0) || visual_bridge.speculative.rounds == 0) {
        std::cerr << "visual MTP bridge did not append the prefix and enter speculative decode: "
                  << "source_outputs=" << bridge_source.generated_token_ids.size()
                  << " reused=" << visual_bridge.reused_prompt_tokens
                  << " vision=" << visual_bridge.timings.vision_seconds
                  << " rounds=" << visual_bridge.speculative.rounds
                  << " fallbacks=" << visual_bridge.speculative.fallback_steps << '\n';
        return 1;
    }
    if (visual_bridge.generated_token_ids.size() != 5 ||
        visual_bridge.finish_reason != ninfer::FinishReason::OutputLimit) {
        std::cerr << "visual MTP bridge did not commit the requested output budget\n";
        return 1;
    }
    const auto bridge_followup =
        engine.generate(engine.prepare(followup_input(image_bytes, visual_bridge)), options(true));
    if (bridge_followup.reused_prompt_tokens == 0 ||
        bridge_followup.timings.vision_seconds != 0.0 ||
        bridge_followup.generated_token_ids.size() != 2) {
        std::cerr << "visual MTP bridge lost its retained continuation\n";
        return 1;
    }
    return 0;
}

ninfer::PromptInput session_turn(std::string session, std::string question) {
    ninfer::PromptInput input;
    ninfer::ChatMessage user;
    user.role = ninfer::ChatRole::User;
    user.parts.push_back(ninfer::MessagePart{
        .kind = ninfer::MessagePartKind::Text, .text = std::move(question), .media = {}});
    input.messages.push_back(std::move(user));
    input.options.enable_thinking   = false;
    input.context_cache.session_key = std::move(session);
    input.context_cache.retention   = ninfer::CacheRetentionHint::LiveSession;
    return input;
}

ninfer::RequestOptions fixed_output(std::uint32_t tokens, bool reuse = true) {
    ninfer::RequestOptions options;
    options.execution.requested_output_tokens = tokens;
    options.execution.sampling.temperature    = 0.0F;
    options.execution.allow_prefix_reuse      = reuse;
    options.stop.include_model_defaults       = false;
    return options;
}

int exercise_concurrent_resource_settlement(const char* artifact) {
    ninfer::Engine engine(concurrent_engine_options(artifact));

    constexpr std::string_view kSession = "publication-order-real";
    constexpr std::string_view kOlderQuestion =
        "Describe deterministic scheduling using exactly one concise paragraph.";
    constexpr std::string_view kNewerQuestion =
        "Describe prefix caching using exactly one concise paragraph.";
    auto older = engine.submit(
        engine.prepare(session_turn(std::string(kSession), std::string(kOlderQuestion))),
        fixed_output(24));
    auto newer = engine.submit(
        engine.prepare(session_turn(std::string(kSession), std::string(kNewerQuestion))),
        fixed_output(2));
    const ninfer::GenerationResult newer_result = newer.wait();
    const ninfer::GenerationResult older_result = older.wait();
    if (newer_result.generated_token_ids.size() != 2 ||
        older_result.generated_token_ids.size() != 24) {
        std::cerr << "concurrent session requests did not reach staggered terminal boundaries\n";
        return 1;
    }

    for (std::uint32_t index = 0; index < 6; ++index) {
        const std::string suffix              = std::to_string(index);
        const ninfer::GenerationResult filler = engine.generate(
            engine.prepare(session_turn("publication-filler-" + suffix,
                                        "Give one deterministic token for filler " + suffix + '.')),
            fixed_output(1));
        if (filler.generated_token_ids.size() != 1) {
            std::cerr << "session-order request did not complete\n";
            return 1;
        }
    }
    const ninfer::GenerationResult pressure    = engine.generate(
        engine.prepare(session_turn("publication-pressure",
                                       "Give one deterministic token for the pressure request.")),
        fixed_output(1));
    if (pressure.generated_token_ids.size() != 1 || !engine.is_available()) {
        std::cerr << "cannot admit a new session at capacity\n";
        return 1;
    }

    const ninfer::GenerationResult replay = engine.generate(
        engine.prepare(session_turn(std::string(kSession), std::string(kNewerQuestion))),
        fixed_output(2));
    if (replay.generated_token_ids.size() != 2 || replay.reused_prompt_tokens == 0 ||
        replay.prefix_reuse_path == ninfer::PrefixReusePath::Root) {
        std::cerr << "late older finish exposed the newer session binding to pressure: path="
                  << static_cast<int>(replay.prefix_reuse_path)
                  << " reused=" << replay.reused_prompt_tokens << '\n';
        return 1;
    }

    {
        std::vector<ninfer::TokenId> long_prompt(400, 198);
        auto cancelled =
            engine.submit(engine.prepare_tokens(std::move(long_prompt)), fixed_output(32, false));
        if (!cancelled) {
            std::cerr << "materialization cancellation fixture did not create a handle\n";
            return 1;
        }
    }
    const ninfer::GenerationResult after_cancel = engine.generate(
        engine.prepare_tokens({248045, 846, 198, 5834, 248046, 198}), fixed_output(1, false));
    if (after_cancel.generated_token_ids.size() != 1) {
        std::cerr << "request after materialization cancellation did not complete\n";
        return 1;
    }

    std::vector<ninfer::GenerationHandle> handles;
    handles.reserve(8);
    for (std::uint32_t row = 0; row < 8; ++row) {
        std::vector<ninfer::TokenId> prompt{
            248045, 846, 198, static_cast<ninfer::TokenId>(1000 + row), 248046, 198};
        handles.push_back(
            engine.submit(engine.prepare_tokens(std::move(prompt)), fixed_output(row + 1, false)));
    }
    for (std::uint32_t row = 0; row < handles.size(); ++row) {
        const ninfer::GenerationResult result = handles[row].wait();
        if (result.generated_token_ids.size() != row + 1 ||
            result.finish_reason != ninfer::FinishReason::OutputLimit) {
            std::cerr << "C=8 staggered row " << row << " did not terminate independently\n";
            return 1;
        }
    }
    const ninfer::RuntimeStats settled = engine.runtime_stats();
    if (settled.running_requests != 0 || settled.materializing_requests != 0 ||
        settled.prefilling_requests != 0 || settled.decode_ready_requests != 0 ||
        settled.capture_pending_requests != 0 || settled.terminal_pending_requests != 0) {
        std::cerr << "C=8 terminal settlement left live logical membership: running="
                  << settled.running_requests << " materializing=" << settled.materializing_requests
                  << " prefill=" << settled.prefilling_requests
                  << " decode=" << settled.decode_ready_requests
                  << " capture=" << settled.capture_pending_requests
                  << " terminal=" << settled.terminal_pending_requests << '\n';
        return 1;
    }
    return 0;
}

int verify_loaded_product(const ninfer::Engine& engine) {
    const ninfer::LoadSummary load = engine.load_summary();
    if (load.architecture != "Qwen3_5ForCausalLM" || load.model_name.empty() ||
        load.weight_formats.empty() || load.host_to_device_bytes == 0 ||
        load.artifact_bytes_read < load.host_to_device_bytes) {
        std::cerr << "Engine construction has an invalid load summary: target=" << load.architecture
                  << " weights=" << load.prefill_signature << '\n';
        return 1;
    }
    const ninfer::MemorySummary memory = engine.memory_summary();
    const auto* vision = memory.vision_workspace ? &*memory.vision_workspace : nullptr;
    if (memory.weights.capacity_bytes == 0 || memory.weights.used_bytes == 0 ||
        memory.weights.used_bytes > memory.weights.capacity_bytes ||
        memory.sequence.capacity_bytes == 0 || memory.sequence.used_bytes == 0 ||
        memory.sequence.used_bytes > memory.sequence.capacity_bytes ||
        memory.workspace.capacity_bytes == 0 || vision == nullptr ||
        vision->aggregate_prompt_tokens != 4096 || vision->max_item_tokens != 4096 ||
        vision->general_capacity_bytes == 0 || vision->encode_peak_bytes == 0 ||
        vision->handoff_offset_bytes > memory.workspace.capacity_bytes ||
        vision->handoff_capacity_bytes == 0 ||
        vision->handoff_capacity_bytes >
            memory.workspace.capacity_bytes - vision->handoff_offset_bytes ||
        vision->handoff_active_bytes != 0 || memory.cuda_graph_allowance_bytes == 0) {
        std::cerr << "Engine construction has incomplete materialized backing\n";
        return 1;
    }
    return 0;
}

// With fewer spare snapshots than active lanes, each lane still needs a working state.
int exercise_lane_reserve(const char* artifact) {
    constexpr std::uint32_t kRequests     = 4;
    constexpr std::uint32_t kOutputTokens = 32;
    ninfer::EngineOptions options         = concurrent_engine_options(artifact);
    options.max_concurrency               = kRequests;
    options.max_pending_requests          = kRequests;
    options.kv_capacity =
        ninfer::KvCapacityPolicy::explicit_capacity(kRequests * options.max_context);
    options.speculative.backend                     = ninfer::SpeculativeBackend::None;
    options.speculative.draft_tokens                = 0;
    options.speculative.proposal_head               = ninfer::ProposalHead::Full;
    options.context_cache.device_state_slots        = 1;
    options.context_cache.max_private_continuations = 2 * kRequests;
    ninfer::Engine engine(std::move(options));

    const ninfer::RuntimeStats before = engine.runtime_stats();
    std::vector<ninfer::GenerationHandle> handles;
    handles.reserve(kRequests);
    for (std::uint32_t index = 0; index < kRequests; ++index) {
        const std::string suffix = std::to_string(index);
        handles.push_back(engine.submit(
            engine.prepare(session_turn("lane-reserve-" + suffix,
                                        "Count from one to forty, one number per line, for list " +
                                            suffix + '.')),
            fixed_output(kOutputTokens)));
    }
    for (ninfer::GenerationHandle& handle : handles) {
        if (handle.wait().generated_token_ids.size() != kOutputTokens) {
            std::cerr << "lane-reserve request did not reach its output length\n";
            return 1;
        }
    }
    const ninfer::RuntimeStats after = engine.runtime_stats();
    const std::uint64_t rounds       = after.decode_rounds - before.decode_rounds;
    const std::uint64_t rows         = after.decode_row_rounds - before.decode_row_rounds;
    if (rounds == 0 || 2U * rows < 5U * rounds) {
        std::cerr << "lane-reserve decode rounds carried " << rows << " rows in " << rounds
                  << " rounds: the requests did not run together\n";
        return 1;
    }
    std::cout << "lane-reserve: " << rows << " rows in " << rounds << " rounds\n";
    return 0;
}

int exercise_artifact(const char* artifact) {
    {
        ninfer::EngineOptions options             = engine_options(artifact);
        options.context_cache.device_state_slots  = 2;
        options.context_cache.max_shared_prefixes = 0;
        ninfer::Engine engine(std::move(options));
        if (const int result = verify_loaded_product(engine); result != 0) { return result; }
        if (const int result = exercise_registered_frontend(engine); result != 0) { return result; }
        if (const int result = exercise_stream_observations(engine); result != 0) { return result; }
        if (const int result = exercise_full_prefill_chunk(engine); result != 0) { return result; }
        if (const int result = exercise_prefix(engine); result != 0) { return result; }
        if (const int result = exercise_abandoned_handle_capacity(engine); result != 0) {
            return result;
        }
    }
    {
        ninfer::Engine engine(vision_engine_options(artifact));
        if (const int result = exercise_vision(engine); result != 0) { return result; }
    }
    if (const int result = exercise_vision_embedding_cache(artifact); result != 0) {
        return result;
    }
    if (const int result = exercise_disk_kv_shutdown_restore(artifact); result != 0) { return result; }
    if (const int result = exercise_concurrent_resource_settlement(artifact); result != 0) { return result; }
    if (const int result = exercise_lane_reserve(artifact); result != 0) { return result; }
    return 0;
}

// 1. A multi-turn agent conversation reuses its shared system + tools prefix on every turn after
//    the first. The released-lane snapshot is published before the caller wakes, so a fresh
//    runtime_stats() read after each completed turn must show zero active references.
//    prefix_reuse_path is the whole-prompt reuse path: for a growing conversation the shared
//    head is replayed under the private response-replay checkpoint, so assert the observable
//    guarantee (tokens actually reused, non-Root path) rather than a specific shared path.
int exercise_agent_multi_turn(const char* artifact) {
    std::cout << "agent-multi-turn: shared system+tools prefix across 4 tool-calling turns\n";
    ninfer::Engine engine(agent_engine_options(artifact, /*shared=*/4, /*private=*/4,
                                               /*device=*/2, /*kv=*/4096));
    const std::string system = "You are a concise weather assistant. Always call a tool first.";
    std::vector<std::string> tools = {
        agent_tool_json("get_current_weather", "Get the current weather for a city."),
        agent_tool_json("get_forecast", "Get the forecast for a city and a date."),
    };
    ninfer::RequestOptions request;
    request.execution.requested_output_tokens = 1;
    request.execution.sampling.temperature    = 0.0F;
    request.execution.allow_prefix_reuse      = true;
    request.stop.include_model_defaults       = false;

    std::vector<ninfer::ChatMessage> history;
    bool saw_shared_reuse = false;
    for (std::uint32_t turn = 1; turn <= 4; ++turn) {
        history.push_back(agent_text_message(
            ninfer::ChatRole::User, "What is the weather in city " + std::to_string(turn) + "?"));
        auto prepared     = engine.prepare(agent_prompt(system, tools, history, true));
        const auto result = engine.generate(std::move(prepared), request);
        if (result.generated_token_ids.size() != 1) {
            std::cerr << "agent-multi-turn: turn " << turn
                      << " did not produce its deterministic token\n";
            return 1;
        }
        history.push_back(agent_text_message(ninfer::ChatRole::Assistant,
                                             "Calling get_current_weather for city " +
                                                 std::to_string(turn) + "."));
        const auto stats = engine.runtime_stats();
        if (turn >= 2) {
            if (result.reused_prompt_tokens == 0 ||
                result.prefix_reuse_path == ninfer::PrefixReusePath::Root) {
                std::cerr << "agent-multi-turn: turn " << turn
                          << " did not reuse the shared stable prefix: path="
                          << static_cast<int>(result.prefix_reuse_path)
                          << " reused=" << result.reused_prompt_tokens << '\n';
                return 1;
            }
            saw_shared_reuse = true;
        }
        if (stats.shared_active_references != 0) {
            std::cerr << "agent-multi-turn: turn " << turn
                      << " leaked active references: " << stats.shared_active_references << '\n';
            return 1;
        }
    }
    if (!saw_shared_reuse) {
        std::cerr << "agent-multi-turn: no turn reused the shared stable prefix\n";
        return 1;
    }
    std::cout
        << "agent-multi-turn: OK -- shared prefix reused on turns 2-4, no leaked references\n";
    return 0;
}
// 3. Two concurrent agent requests (max_concurrency = 2, the production value) with a shared
//    system + tools prefix and distinct conversations settle at terminal boundaries. After both
//    complete, the published stats must show no live logical membership and zero leaked references
//    (the stats-publication fix under concurrent settlement).
int exercise_agent_concurrent(const char* artifact) {
    std::cout
        << "agent-concurrent: two concurrent agent requests settle without leaked references\n";
    ninfer::Engine engine(agent_engine_options(artifact, /*shared=*/4, /*private=*/4,
                                               /*device=*/2, /*kv=*/4096));
    const std::string system       = "You are a code-review assistant.";
    std::vector<std::string> tools = {
        agent_tool_json("read_file", "Read a file by path."),
    };
    ninfer::RequestOptions request;
    request.execution.requested_output_tokens = 1;
    request.execution.sampling.temperature    = 0.0F;
    request.execution.allow_prefix_reuse      = true;
    request.stop.include_model_defaults       = false;

    // Two concurrent requests share the same system + tools prefix (the shared stable prefix) but
    // have distinct conversations. Both are submitted before either completes.
    std::vector<ninfer::ChatMessage> alpha = {
        agent_text_message(ninfer::ChatRole::User, "Review this snippet:\nint a = 1;"),
    };
    std::vector<ninfer::ChatMessage> bravo = {
        agent_text_message(ninfer::ChatRole::User, "Review this snippet:\nint b = 2;"),
    };
    auto alpha_handle =
        engine.submit(engine.prepare(agent_prompt(system, tools, alpha, true)), request);
    auto bravo_handle =
        engine.submit(engine.prepare(agent_prompt(system, tools, bravo, true)), request);
    const auto alpha_result = alpha_handle.wait();
    const auto bravo_result = bravo_handle.wait();
    if (alpha_result.generated_token_ids.size() != 1 ||
        bravo_result.generated_token_ids.size() != 1) {
        std::cerr
            << "agent-concurrent: a concurrent request did not produce its deterministic token\n";
        return 1;
    }
    const auto settled = engine.runtime_stats();
    if (settled.running_requests != 0 || settled.prefilling_requests != 0 ||
        settled.decode_ready_requests != 0 || settled.terminal_pending_requests != 0) {
        std::cerr
            << "agent-concurrent: concurrent settlement left live logical membership: running="
            << settled.running_requests << " prefill=" << settled.prefilling_requests
            << " decode=" << settled.decode_ready_requests
            << " terminal=" << settled.terminal_pending_requests << '\n';
        return 1;
    }
    if (settled.shared_active_references != 0) {
        std::cerr << "agent-concurrent: concurrent settlement leaked active references: "
                  << settled.shared_active_references << '\n';
        return 1;
    }
    std::cout << "agent-concurrent: OK -- two concurrent agent requests settled cleanly\n";
    return 0;
}

int run() {
    const char* artifact = std::getenv("NINFER_TEST_ARTIFACT");
    if (!artifact || !*artifact) {
        std::cout << "skip: NINFER_TEST_ARTIFACT is not set\n";
        return 77;
    }
    const char* selected            = std::getenv("NINFER_PREFIX_REAL_SCENARIO");
    const std::string_view scenario = selected ? selected : "all";
    int result                      = 0;
    try {
        if (scenario == "vision") {
            ninfer::Engine engine(vision_engine_options(artifact));
            result = exercise_vision(engine);
        } else if (scenario == "vision-embedding-cache") {
            result = exercise_vision_embedding_cache(artifact);
        } else if (scenario == "all") {
            result = exercise_artifact(artifact);
        } else if (scenario == "disk-kv-shutdown") {
            result = exercise_disk_kv_shutdown_restore(artifact);
        } else if (scenario == "concurrent") {
            result = exercise_concurrent_resource_settlement(artifact);
        } else if (scenario == "lane-reserve") {
            result = exercise_lane_reserve(artifact);
        } else if (scenario == "cancelled-prefill-progress") {
            result = exercise_cancelled_prefill_progress(artifact);
        } else if (scenario == "stream-observations") {
            auto options          = engine_options(artifact);
            options.enable_vision = false;
            options.context_cache = ninfer::ContextCacheOptions{.enabled = false};
            ninfer::Engine engine(std::move(options));
            result = exercise_stream_observations(engine);
        } else if (scenario == "agent-multi-turn") {
            result = exercise_agent_multi_turn(artifact);
        } else if (scenario == "agent-concurrent") {
            result = exercise_agent_concurrent(artifact);
        } else if (scenario == "slot-persistence") {
            result = exercise_slot_persistence(artifact);
        } else if (scenario == "slot-restore-pressure") {
            result = exercise_slot_restore_pressure(artifact);
        } else if (scenario == "worker-failure-recovery") {
            result = exercise_worker_failure_recovery(artifact);
        } else {
            throw std::invalid_argument("unknown prefix integration scenario");
        }
    } catch (const std::exception& e) {
        std::cerr << "uncaught exception in scenario '" << scenario << "': " << e.what() << '\n';
        std::cerr.flush();
        return 1;
    }
    if (result == 0) { std::cout << "ok\n"; }
    return result;
}

} // namespace

NINFER_GUARDED_TEST_MAIN(run)
