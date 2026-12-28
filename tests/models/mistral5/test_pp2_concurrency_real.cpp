// Mistral 5 PP2 concurrent mixed-load regression on a real artifact (skipped without one):
//   NINFER_MISTRAL5_ARTIFACT       a .ninfer of the family
//   NINFER_MISTRAL5_PP2_DEVICES    two pipeline device ids (default 0,1)
//   NINFER_MISTRAL5_EXPERTS        device (the default), host or disk places the routed experts
//   NINFER_MISTRAL5_IMAGE          optional image file: adds a vision row when the artifact has one
//   NINFER_MISTRAL5_PP2_MTP        0 disables MTP; otherwise the artifact's mtp component is used
//   NINFER_MISTRAL5_PP2_TIMEOUT_MS watchdog after Engine startup (default 300000)
//   NINFER_MISTRAL5_PP2_MAX_CONTEXT optional logical context (default 8192)
//   NINFER_TEST_KV                 optional KV storage name
// --self-test runs only host-side fixture checks. The real test submits 19 rows in row order from
// separate threads and waits concurrently: three active lanes and a bounded queue of 16. One
// streaming row cancels after its first
// output. A watchdog cancels and stops the Engine, and exits 124 if the requests cannot finish;
// CTest also has an outer timeout. The follow-up request checks that cancellation leaves the
// Engine usable, and every text row runs again alone and must give the same greedy tokens.

#include "artifact/reader.h"
#include "guarded_main.h"
#include "../real_test_env.h"
#include "ninfer/engine.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace ninfer;
using Clock = std::chrono::steady_clock;

constexpr auto kDefaultTimeout  = std::chrono::milliseconds{300000};
constexpr auto kStopGrace       = std::chrono::seconds{2};
constexpr std::size_t kRowCount = 19;

int failures = 0;

void expect(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAIL " << what << '\n';
        ++failures;
    }
}

template <class Fn>
void expect_throws(Fn&& fn, const std::string& what) {
    try {
        std::forward<Fn>(fn)();
    } catch (...) { return; }
    expect(false, what);
}

std::string_view trimmed(std::string_view value) {
    while (!value.empty() && std::isspace(static_cast<unsigned char>(value.front()))) {
        value.remove_prefix(1);
    }
    while (!value.empty() && std::isspace(static_cast<unsigned char>(value.back()))) {
        value.remove_suffix(1);
    }
    return value;
}

std::vector<int> parse_devices(std::string_view text) {
    std::vector<int> out;
    std::size_t begin = 0;
    for (;;) {
        const std::size_t end       = text.find(',', begin);
        const std::string_view item = trimmed(text.substr(
            begin, end == std::string_view::npos ? std::string_view::npos : end - begin));
        if (item.empty()) { throw std::invalid_argument("empty pipeline device id"); }
        std::size_t used = 0;
        const std::string spelling(item);
        const int device = std::stoi(spelling, &used);
        if (used != spelling.size() || device < 0) {
            throw std::invalid_argument("invalid pipeline device id: " + spelling);
        }
        out.push_back(device);
        if (end == std::string_view::npos) { break; }
        begin = end + 1;
    }
    return out;
}

void require_pp2_devices(const std::vector<int>& devices) {
    if (devices.size() != 2 || devices[0] == devices[1]) {
        throw std::invalid_argument("Mistral PP2 needs exactly two distinct pipeline devices");
    }
}

std::uint32_t parse_positive(std::string_view text, std::string_view name) {
    const std::string_view value = trimmed(text);
    if (value.empty()) { throw std::invalid_argument(std::string(name) + ": empty value"); }
    std::size_t used = 0;
    const std::string spelling(value);
    const unsigned long parsed = std::stoul(spelling, &used);
    if (used != spelling.size() || parsed == 0 ||
        parsed > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument(std::string(name) + ": expected a positive 32-bit value");
    }
    return static_cast<std::uint32_t>(parsed);
}

bool parse_flag(std::string_view text, std::string_view name) {
    const std::string_view value = trimmed(text);
    if (value == "0") { return false; }
    if (value == "1") { return true; }
    throw std::invalid_argument(std::string(name) + ": expected 0 or 1");
}

std::chrono::milliseconds timeout_from_env() {
    if (const char* value = std::getenv("NINFER_MISTRAL5_PP2_TIMEOUT_MS")) {
        return std::chrono::milliseconds(parse_positive(value, "NINFER_MISTRAL5_PP2_TIMEOUT_MS"));
    }
    return kDefaultTimeout;
}

std::uint32_t max_context_from_env() {
    if (const char* value = std::getenv("NINFER_MISTRAL5_PP2_MAX_CONTEXT")) {
        return parse_positive(value, "NINFER_MISTRAL5_PP2_MAX_CONTEXT");
    }
    return 8192;
}

// <s> and deterministic ordinary token ids (Tekken's first 1000 ids are control tokens).
std::vector<TokenId> raw_prompt(std::size_t n, std::uint32_t seed) {
    if (n == 0) { throw std::invalid_argument("a raw prompt needs at least one token"); }
    std::vector<TokenId> out{1};
    std::uint32_t state = seed;
    while (out.size() < n) {
        state = state * 1664525u + 1013904223u;
        out.push_back(TokenId(1000 + (state >> 8) % 60000));
    }
    return out;
}

RequestOptions greedy_request(std::uint32_t tokens) {
    RequestOptions request;
    request.execution.requested_output_tokens = tokens;
    request.execution.sampling.temperature    = 0.0F;
    request.execution.allow_prefix_reuse      = false;
    request.stop.include_model_defaults       = false;
    request.output.raw                        = true;
    return request;
}

PromptInput vision_prompt(const std::vector<std::uint8_t>& image) {
    PromptInput input;
    ChatMessage user;
    user.role = ChatRole::User;
    MessagePart media;
    media.kind        = MessagePartKind::Media;
    media.media.kind  = MediaKind::Image;
    media.media.bytes = image;
    user.parts.push_back(std::move(media));
    MessagePart text;
    text.kind = MessagePartKind::Text;
    text.text = "Describe this image in one sentence.";
    user.parts.push_back(std::move(text));
    input.messages.push_back(std::move(user));
    input.options.continuation    = PromptContinuationMode::NewAssistantTurn;
    input.options.enable_thinking = false;
    return input;
}

std::vector<std::uint8_t> read_image(const char* path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error(std::string("cannot read NINFER_MISTRAL5_IMAGE: ") + path);
    }
    std::vector<std::uint8_t> image{std::istreambuf_iterator<char>(in),
                                    std::istreambuf_iterator<char>()};
    if (image.empty()) { throw std::runtime_error("NINFER_MISTRAL5_IMAGE is empty"); }
    return image;
}

struct ArtifactFeatures {
    bool mtp    = false;
    bool vision = false;
};

ArtifactFeatures artifact_features(const char* path) {
    const artifact::Reader reader(path);
    const auto& components = reader.directory().components;
    return {.mtp = components.contains("mtp"), .vision = components.contains("vision")};
}

enum class RowKind { LongPrefill, Decode, Mtp, Vision };

struct RowSpec {
    RowKind kind = RowKind::Decode;
    std::string name;
    std::size_t prompt_tokens     = 0;
    std::uint32_t output_tokens   = 0;
    bool cancel_after_first_token = false;
};

std::string kind_name(RowKind kind) {
    switch (kind) {
    case RowKind::LongPrefill:
        return "long-prefill";
    case RowKind::Decode:
        return "decode";
    case RowKind::Mtp:
        return "mtp";
    case RowKind::Vision:
        return "vision";
    }
    return "unknown";
}

// Keep the production-shaped queue at 19 submissions even when optional rows are absent: optional
// MTP/vision rows replace decode fillers rather than making the test smaller.
std::vector<RowSpec> row_plan(bool mtp, bool vision) {
    std::vector<RowSpec> rows{
        {.kind          = RowKind::LongPrefill,
         .name          = "long-2048",
         .prompt_tokens = 2048,
         .output_tokens = 24},
    };
    // Put the optional rows in the first active lanes, not behind all the long prompts.
    if (mtp) {
        rows.push_back(
            {.kind = RowKind::Mtp, .name = "mtp-512", .prompt_tokens = 512, .output_tokens = 64});
    }
    if (vision) {
        rows.push_back({.kind = RowKind::Vision, .name = "vision", .output_tokens = 32});
    }
    rows.push_back({.kind                     = RowKind::Decode,
                    .name                     = "decode-cancel",
                    .prompt_tokens            = 256,
                    .output_tokens            = 64,
                    .cancel_after_first_token = true});
    rows.push_back({.kind          = RowKind::LongPrefill,
                    .name          = "long-3072",
                    .prompt_tokens = 3072,
                    .output_tokens = 32});
    if (mtp) {
        rows.push_back(
            {.kind = RowKind::Mtp, .name = "mtp-1024", .prompt_tokens = 1024, .output_tokens = 64});
    }
    rows.push_back({.kind          = RowKind::LongPrefill,
                    .name          = "long-4096",
                    .prompt_tokens = 4096,
                    .output_tokens = 48});
    for (std::size_t i = 0; i < 12; ++i) {
        rows.push_back({.kind          = RowKind::Decode,
                        .name          = "decode-" + std::to_string(i),
                        .prompt_tokens = 24 + (i * 37) % 256,
                        .output_tokens = static_cast<std::uint32_t>(8 + (i % 4) * 4)});
    }
    for (std::size_t i = rows.size(); rows.size() < kRowCount; ++i) {
        rows.push_back({.kind          = RowKind::Decode,
                        .name          = "decode-filler-" + std::to_string(i),
                        .prompt_tokens = 64 + (i * 19) % 128,
                        .output_tokens = 8});
    }
    return rows;
}

struct Row {
    RowSpec spec;
    PreparedPrompt prompt;
    RequestOptions options;
    OutputConsumerMode consumer_mode = OutputConsumerMode::Aggregate;
    GenerationObservationOptions observation;
};

std::vector<Row> prepare_rows(Engine& engine, const std::vector<RowSpec>& specs,
                              const std::vector<std::uint8_t>* image) {
    std::vector<Row> rows;
    rows.reserve(specs.size());
    for (std::size_t i = 0; i < specs.size(); ++i) {
        Row row;
        row.spec    = specs[i];
        row.options = greedy_request(row.spec.output_tokens);
        if (row.spec.kind == RowKind::Vision) {
            if (image == nullptr) { throw std::logic_error("vision row without an image"); }
            row.prompt = engine.prepare(vision_prompt(*image));
        } else {
            row.prompt = engine.prepare_tokens(
                raw_prompt(row.spec.prompt_tokens, 0x1000U + static_cast<std::uint32_t>(i) * 97U),
                false, false, true);
        }
        if (row.spec.cancel_after_first_token) {
            row.consumer_mode            = OutputConsumerMode::Streaming;
            row.observation.live_timings = true;
        }
        rows.push_back(std::move(row));
    }
    return rows;
}

class CancelAfterTokens final : public OutputSink {
public:
    void start(GenerationStart) override {}

    void progress(PromptProgress) override {}

    void timing(GenerationTimingObservation event) override {
        generated.store(event.generated_tokens, std::memory_order_release);
    }

    void publish(OutputDelta) override { published.fetch_add(1, std::memory_order_acq_rel); }

    bool cancelled() const {
        return generated.load(std::memory_order_acquire) != 0 ||
               published.load(std::memory_order_acquire) != 0;
    }

    std::atomic<std::uint32_t> generated{0};
    std::atomic<std::uint32_t> published{0};
};

// A lost request can leave wait() and the Engine worker stuck even after cancellation. The stop
// request runs beside this watchdog because taking the Engine queue lock may itself be the
// deadlock. Once both the requests and stop have finished, the watchdog returns; otherwise it
// terminates only this test process, never the service or another test.
class Watchdog {
    struct State {
        std::mutex mutex;
        std::condition_variable changed;
        bool done      = false;
        bool stop_done = false;
    };

public:
    using Stop = std::function<void()>;

    Watchdog(Engine& engine, std::chrono::milliseconds timeout, std::atomic<bool>& cancel)
        : Watchdog([&engine] { engine.stop(); }, timeout, cancel, true) {}

    Watchdog(Stop stop, std::chrono::milliseconds timeout, std::atomic<bool>& cancel,
             bool force_exit)
        : timeout_(timeout), cancel_(cancel), stop_(std::move(stop)), force_exit_(force_exit),
          state_(std::make_shared<State>()), thread_([this] { watch(); }) {}

    ~Watchdog() { finish(); }

    Watchdog(const Watchdog&)            = delete;
    Watchdog& operator=(const Watchdog&) = delete;

    void finish() {
        {
            std::lock_guard lock(state_->mutex);
            state_->done = true;
        }
        state_->changed.notify_all();
        if (thread_.joinable()) { thread_.join(); }
    }

    bool timed_out() const { return timed_out_.load(std::memory_order_acquire); }

private:
    void watch() {
        const auto state = state_;
        const auto stop  = stop_;
        std::unique_lock lock(state->mutex);
        if (state->changed.wait_for(lock, timeout_, [&] { return state->done; })) { return; }
        timed_out_.store(true, std::memory_order_release);
        cancel_.store(true, std::memory_order_release);
        if (force_exit_) {
            std::cerr << "FAIL Mistral PP2 mixed load exceeded " << timeout_.count()
                      << " ms; cancelling requests and calling stop" << std::endl;
        }
        try {
            std::thread stopper([stop, state] {
                try {
                    stop();
                } catch (...) {}
                {
                    std::lock_guard stop_lock(state->mutex);
                    state->stop_done = true;
                }
                state->changed.notify_all();
            });
            stopper.detach();
        } catch (...) {
            if (force_exit_) { std::_Exit(124); }
            return;
        }
        if (!state->changed.wait_for(lock, kStopGrace,
                                     [&] { return state->done && state->stop_done; })) {
            if (force_exit_) {
                std::cerr << "FAIL Mistral PP2 cancellation did not unblock the test; exit 124"
                          << std::endl;
                std::_Exit(124);
            }
            std::cerr << "FAIL Mistral PP2 watchdog timeout in non-exiting test mode" << std::endl;
        }
    }

    std::chrono::milliseconds timeout_;
    std::atomic<bool>& cancel_;
    Stop stop_;
    bool force_exit_;
    std::atomic<bool> timed_out_{false};
    std::shared_ptr<State> state_;
    std::thread thread_; // last: the members it reads exist before it starts
};

EngineOptions pp2_options(const char* artifact, const std::vector<int>& devices,
                          std::chrono::milliseconds timeout, bool mtp, bool vision) {
    EngineOptions options;
    options.artifact_path             = artifact;
    options.devices                   = devices;
    options.max_context               = max_context_from_env();
    options.max_concurrency           = 3;
    options.max_pending_requests      = 16;
    options.pending_timeout_ms        = static_cast<std::uint32_t>(timeout.count());
    options.prefill_chunk             = 512;
    options.concurrent_prefill        = true;
    options.decode_rounds_per_prefill = 1;
    options.context_cache.enabled     = false;
    options.expert_residency          = test::experts_from_env("NINFER_MISTRAL5_EXPERTS");
    if (std::getenv("NINFER_TEST_KV") != nullptr) { options.kv_cache = test::kv_from_env(); }
    if (mtp) {
        options.speculative.backend      = SpeculativeBackend::Mtp;
        options.speculative.draft_tokens = 2;
        options.speculative.automatic    = false;
    }
    if (vision) {
        options.enable_vision            = true;
        options.vision_residency         = VisionResidency::Overlay;
        options.vision_max_merged_tokens = 1024;
    }
    return options;
}

std::string error_text(const std::exception_ptr& error) {
    try {
        std::rethrow_exception(error);
    } catch (const std::exception& exception) { return exception.what(); } catch (...) {
        return "unknown exception";
    }
    return "unknown exception";
}

bool is_cancel_error(const std::exception_ptr& error) {
    try {
        std::rethrow_exception(error);
    } catch (const RequestError& exception) {
        return exception.kind() == RequestErrorKind::Cancelled;
    } catch (...) { return false; }
    return false;
}

int run_real() {
    const char* artifact = std::getenv("NINFER_MISTRAL5_ARTIFACT");
    if (artifact == nullptr) {
        std::cout << "SKIP Mistral 5 PP2 concurrency: NINFER_MISTRAL5_ARTIFACT unset\n";
        return 77;
    }
    const auto timeout  = timeout_from_env();
    const auto features = artifact_features(artifact);
    const bool mtp =
        std::getenv("NINFER_MISTRAL5_PP2_MTP") != nullptr
            ? parse_flag(std::getenv("NINFER_MISTRAL5_PP2_MTP"), "NINFER_MISTRAL5_PP2_MTP")
            : features.mtp;
    if (mtp && !features.mtp) {
        throw std::invalid_argument(
            "NINFER_MISTRAL5_PP2_MTP=1 but the artifact has no mtp component");
    }
    const char* image_path = std::getenv("NINFER_MISTRAL5_IMAGE");
    const bool vision      = image_path != nullptr;
    if (vision && !features.vision) {
        throw std::invalid_argument(
            "NINFER_MISTRAL5_IMAGE was given but the artifact has no vision component");
    }
    const std::vector<int> devices =
        parse_devices(std::getenv("NINFER_MISTRAL5_PP2_DEVICES") != nullptr
                          ? std::getenv("NINFER_MISTRAL5_PP2_DEVICES")
                          : "0,1");
    require_pp2_devices(devices);
    const auto max_context = max_context_from_env();
    for (const RowSpec& spec : row_plan(mtp, vision)) {
        if (spec.kind != RowKind::Vision &&
            spec.prompt_tokens + spec.output_tokens + 3 > max_context) {
            throw std::invalid_argument("NINFER_MISTRAL5_PP2_MAX_CONTEXT is too small for " +
                                        spec.name);
        }
    }
    const std::optional<std::vector<std::uint8_t>> image =
        vision ? std::optional<std::vector<std::uint8_t>>(read_image(image_path)) : std::nullopt;

    Engine engine(pp2_options(artifact, devices, timeout, mtp, vision));
    const std::vector<RowSpec> specs = row_plan(mtp, vision);
    std::vector<Row> rows            = prepare_rows(engine, specs, image ? &*image : nullptr);
    std::atomic<bool> cancel{false};
    Watchdog watchdog(engine, timeout, cancel);
    CancelAfterTokens cancel_sink;
    std::vector<std::optional<GenerationResult>> results(rows.size());
    std::vector<std::exception_ptr> errors(rows.size());
    std::vector<GenerationHandle> handles(rows.size());
    std::atomic<std::size_t> next_submission{0};
    std::atomic<bool> submissions_done{false};
    std::atomic<bool> launch_failed{false};
    std::vector<std::thread> threads;
    threads.reserve(rows.size());
    try {
        for (std::size_t i = 0; i < rows.size(); ++i) {
            threads.emplace_back([&, i] {
                // Submit in row order, but do not wait for a result until every request is queued.
                // This keeps the first active lanes deterministic without serializing the waits.
                while (next_submission.load(std::memory_order_acquire) != i &&
                       !launch_failed.load(std::memory_order_acquire)) {
                    std::this_thread::yield();
                }
                if (launch_failed.load(std::memory_order_acquire)) { return; }
                try {
                    Row& row = rows[i];
                    handles[i] =
                        engine.submit(std::move(row.prompt), row.options, row.consumer_mode,
                                      row.observation, Clock::now() + timeout);
                } catch (...) { errors[i] = std::current_exception(); }
                next_submission.store(i + 1, std::memory_order_release);
                while (!submissions_done.load(std::memory_order_acquire) &&
                       !launch_failed.load(std::memory_order_acquire)) {
                    std::this_thread::yield();
                }
                if (launch_failed.load(std::memory_order_acquire) || errors[i]) { return; }
                try {
                    OutputSink* sink =
                        rows[i].spec.cancel_after_first_token ? &cancel_sink : nullptr;
                    results[i] =
                        handles[i].wait(sink, CancellationView([&, i] {
                                            return cancel.load(std::memory_order_acquire) ||
                                                   (rows[i].spec.cancel_after_first_token &&
                                                    cancel_sink.cancelled());
                                        }));
                } catch (...) { errors[i] = std::current_exception(); }
            });
        }
    } catch (...) {
        launch_failed.store(true, std::memory_order_release);
        submissions_done.store(true, std::memory_order_release);
        engine.stop();
        for (auto& thread : threads) {
            if (thread.joinable()) { thread.join(); }
        }
        throw;
    }
    while (next_submission.load(std::memory_order_acquire) != rows.size()) {
        std::this_thread::yield();
    }
    submissions_done.store(true, std::memory_order_release);
    for (auto& thread : threads) { thread.join(); }
    if (watchdog.timed_out()) {
        watchdog.finish();
        return 1;
    }

    std::uint64_t mtp_rounds = 0;
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const RowSpec& spec = rows[i].spec;
        if (spec.cancel_after_first_token) {
            expect(cancel_sink.cancelled(), spec.name + ": cancellation observed output");
            if (errors[i]) {
                expect(is_cancel_error(errors[i]), spec.name + ": " + error_text(errors[i]));
            } else {
                expect(results[i] && results[i]->finish_reason == FinishReason::Cancelled,
                       spec.name + ": streaming request ends as Cancelled");
            }
            continue;
        }
        if (errors[i]) {
            expect(false, spec.name + ": " + error_text(errors[i]));
            continue;
        }
        if (!results[i]) {
            expect(false, spec.name + ": missing result");
            continue;
        }
        const GenerationResult& result = *results[i];
        expect(result.finish_reason == FinishReason::OutputLimit,
               spec.name + ": reaches its output limit");
        expect(result.generated_token_ids.size() == spec.output_tokens,
               spec.name + ": consumes its requested output budget");
        if (spec.kind == RowKind::LongPrefill) {
            expect(result.prompt.prompt_tokens >= spec.prompt_tokens,
                   spec.name + ": executes the long prefill");
        }
        if (spec.kind == RowKind::Vision) {
            expect(result.prompt.has_media, spec.name + ": executes a media prompt");
        }
        if (spec.kind == RowKind::Mtp) { mtp_rounds += result.speculative.rounds; }
        std::cout << "PP2 " << spec.name << " kind=" << kind_name(spec.kind)
                  << " prompt=" << result.prompt.prompt_tokens
                  << " tokens=" << result.generated_token_ids.size()
                  << " rounds=" << result.speculative.rounds << '\n';
    }
    if (mtp) { expect(mtp_rounds > 0, "the mixed load runs at least one MTP round"); }
    expect(!engine.has_failed(), "the PP2 Engine has not failed");

    if (failures == 0) {
        auto followup = engine.generate(
            engine.prepare_tokens(raw_prompt(32, 0xabcdefU), false), greedy_request(4), nullptr,
            CancellationView([&] { return cancel.load(std::memory_order_acquire); }));
        expect(followup.finish_reason == FinishReason::OutputLimit &&
                   followup.generated_token_ids.size() == 4,
               "the Engine serves a follow-up after active cancellation");
        std::vector<Row> again = prepare_rows(engine, specs, image ? &*image : nullptr);
        for (std::size_t i = 0; i < again.size() && !watchdog.timed_out(); ++i) {
            if (!results[i] || again[i].spec.cancel_after_first_token) { continue; }
            const auto alone = engine.generate(
                std::move(again[i].prompt), again[i].options, nullptr,
                CancellationView([&] { return cancel.load(std::memory_order_acquire); }));
            expect(alone.generated_token_ids == results[i]->generated_token_ids,
                   again[i].spec.name + ": the tokens of the same request alone");
        }
    }
    watchdog.finish();
    if (watchdog.timed_out()) { return 1; }
    std::cout << (failures == 0 ? "PASS" : "FAILED") << " Mistral 5 PP2 concurrent mixed load\n";
    return failures == 0 ? 0 : 1;
}

int self_test() {
    expect(parse_devices("0, 1") == std::vector<int>({0, 1}), "host: parse two PP2 devices");
    expect_throws([] { (void)parse_devices(""); }, "host: empty device list is rejected");
    expect_throws([] { (void)parse_devices("0,"); }, "host: trailing device separator is rejected");
    expect_throws([] { (void)parse_devices("0,x"); }, "host: nonnumeric device is rejected");
    expect_throws([] { require_pp2_devices({0}); }, "host: one PP2 rank is rejected");
    expect_throws([] { require_pp2_devices({0, 0}); }, "host: duplicate PP2 ranks are rejected");
    expect(raw_prompt(4097, 7).size() == 4097 && raw_prompt(1, 7).front() == 1,
           "host: raw prompt geometry and BOS");
    expect_throws([] { (void)raw_prompt(0, 1); }, "host: empty raw prompt is rejected");
    const RequestOptions request = greedy_request(24);
    expect(request.execution.requested_output_tokens == 24 &&
               !request.execution.allow_prefix_reuse && !request.stop.include_model_defaults,
           "host: greedy request disables reuse and model stop defaults");
    std::atomic<bool> cancel{false};
    const CancellationView cancellation([&] { return cancel.load(std::memory_order_acquire); });
    expect(!cancellation.requested() && !CancellationView{}.requested(),
           "host: empty and unset cancellation views are false");
    cancel.store(true, std::memory_order_release);
    expect(cancellation.requested(), "host: cancellation view observes its flag");
    CancelAfterTokens sink;
    sink.timing(GenerationTimingObservation{.generated_tokens = 1});
    expect(sink.cancelled(), "host: first output arms active cancellation");
    std::atomic<bool> watchdog_cancel{false};
    std::atomic<bool> stop_called{false};
    {
        Watchdog watchdog([&] { stop_called.store(true, std::memory_order_release); },
                          std::chrono::milliseconds{10}, watchdog_cancel, false);
        const auto deadline = Clock::now() + std::chrono::seconds{1};
        while (!watchdog.timed_out() && Clock::now() < deadline) { std::this_thread::yield(); }
        watchdog.finish();
        expect(watchdog.timed_out() && watchdog_cancel.load(std::memory_order_acquire) &&
                   stop_called.load(std::memory_order_acquire),
               "host: watchdog times out, cancels and calls stop");
    }
    expect(parse_positive("120000", "test") == 120000, "host: positive timeout parsing");
    expect_throws([] { (void)parse_positive("0", "test"); }, "host: zero timeout is rejected");
    expect_throws([] { (void)parse_positive("12x", "test"); }, "host: partial timeout is rejected");
    expect(!parse_flag("0", "test") && parse_flag("1", "test"), "host: flag parsing");
    expect_throws([] { (void)parse_flag("yes", "test"); }, "host: invalid flag is rejected");

    const auto plain = row_plan(false, false);
    expect(plain.size() == kRowCount, "host: queue plan keeps 19 rows without optional features");
    expect(std::count_if(plain.begin(), plain.end(),
                         [](const RowSpec& row) { return row.kind == RowKind::LongPrefill; }) == 3,
           "host: queue plan has three long prefills");
    expect(std::count_if(plain.begin(), plain.end(),
                         [](const RowSpec& row) { return row.cancel_after_first_token; }) == 1,
           "host: queue plan has one active-cancellation row");
    const auto full = row_plan(true, true);
    expect(full.size() == kRowCount, "host: optional rows replace decode fillers");
    expect(std::count_if(full.begin(), full.end(),
                         [](const RowSpec& row) { return row.kind == RowKind::Mtp; }) == 2 &&
               std::count_if(full.begin(), full.end(),
                             [](const RowSpec& row) { return row.kind == RowKind::Vision; }) == 1,
           "host: queue plan includes MTP and vision rows");
    expect(full.size() >= 3 && full[0].kind == RowKind::LongPrefill &&
               full[1].kind == RowKind::Mtp && full[2].kind == RowKind::Vision,
           "host: optional rows enter the first active lanes");
    std::cout << (failures == 0 ? "PASS" : "FAILED") << " Mistral 5 PP2 host fixtures\n";
    return failures == 0 ? 0 : 1;
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--self-test") { return self_test(); }
        if (argc != 1) {
            std::cerr << "usage: " << argv[0] << " [--self-test]\n";
            return 2;
        }
        return run_real();
    } catch (const std::exception& error) {
        if (ninfer::test::is_capacity_shortfall(error.what())) {
            std::cout << "skip: insufficient free device memory -- " << error.what() << std::endl;
            return 77;
        }
        std::cerr << "FATAL: " << error.what() << std::endl;
        return 1;
    } catch (...) {
        std::cerr << "FATAL: unknown exception" << std::endl;
        return 1;
    }
}
