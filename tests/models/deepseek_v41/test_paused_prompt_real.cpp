// DeepSeek: a prompt call that pauses between its blocks (Executor::Between, --interleave-prompts)
// on a real artifact (skipped without one), its experts read from the artifact's files. At every
// pause another sequence decodes a token or verifies drafts, from its CUDA graphs, and at one of them
// a third reads its whole prompt. Every sequence gets the same bits as alone: the long prompt's
// logits, the decode step after it and, with the DSpark drafter when the artifact holds one, its
// drafts; the others' logits at every step. One prompt of a single chunk and one of a span.
//   NINFER_DEEPSEEK_ARTIFACT      a .ninfer of the family
//   NINFER_DEEPSEEK_ENGRAM_TABLE  the Engram table artifact, unless the model stores its rows
#include "artifact/reader.h"
#include "core/device.h"
#include "models/deepseek_v41/engram.h"
#include "models/deepseek_v41/executor.h"
#include "models/deepseek_v41/model.h"
#include "../shared_prompt_check.h"

#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <span>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
using Executor = models::deepseek_v41::Executor;
using Rows     = std::vector<std::vector<float>>;

constexpr std::uint32_t kReader = 0, kChat = 1, kLate = 2;

// The chat's step `i` after its prompt: a decoded token, or every other time a verification of an
// anchor and two drafts that keeps two rows.
Rows chat_step(Executor& executor, std::uint32_t i) {
    const auto tokens = test::wide_tokens(3, 4000 + i);
    if (i % 2 == 0 || executor.verify_tokens() < 2) {
        executor.decode({&kChat, 1}, std::span(tokens).first(1));
        return test::shared_logits(executor, 1);
    }
    executor.verify({&kChat, 1}, tokens);
    Rows rows = test::shared_logits(executor, 3);
    const std::uint32_t kept = 2;
    executor.commit({&kChat, 1}, {&kept, 1});
    return rows;
}

Rows read_prompt(Executor& executor, std::uint32_t sequence, std::span<const std::int32_t> tokens,
                 const Executor::Between* between = nullptr) {
    executor.reset(sequence);
    executor.forward(sequence, tokens, 1, {}, 0, {}, between);
    return test::shared_logits(executor, 1);
}

struct Drafts {
    std::vector<std::int32_t> tokens;
    std::vector<float> confidence;
    bool operator==(const Drafts&) const = default;
};

// What a sequence does next: its drafts and its next decode step.
struct After {
    Drafts drafts;
    Rows decoded;
    bool operator==(const After&) const = default;
};

After after_prompt(Executor& executor, std::uint32_t sequence) {
    const std::int32_t next = test::wide_tokens(1, 77)[0];
    After after;
    if (const std::uint32_t k = executor.draft_tokens(); k != 0) {
        after.drafts.tokens.resize(k);
        after.drafts.confidence.resize(k);
        executor.draft({&sequence, 1}, {&next, 1}, k, after.drafts.tokens, after.drafts.confidence);
    }
    executor.decode({&sequence, 1}, {&next, 1});
    after.decoded = test::shared_logits(executor, 1);
    return after;
}

void paused_prompt(Executor& executor, std::uint32_t length) {
    const std::string name = "a prompt of " + std::to_string(length) + " tokens";
    const auto prompt      = test::wide_tokens(length, 11);
    const auto chat        = test::wide_tokens(40, 12);
    const auto late        = test::wide_tokens(90, 13);
    const Rows alone       = read_prompt(executor, kReader, prompt);
    const After alone_then = after_prompt(executor, kReader);
    const Rows late_alone  = read_prompt(executor, kLate, late);
    const After late_then  = after_prompt(executor, kLate);

    std::vector<Rows> steps;
    Rows late_paused;
    double share = 0;
    (void)read_prompt(executor, kChat, chat);
    const Executor::Between between = [&](double part) {
        share += part;
        if (steps.size() == 3) { late_paused = read_prompt(executor, kLate, late); }
        steps.push_back(chat_step(executor, std::uint32_t(steps.size())));
    };
    const Rows paused       = read_prompt(executor, kReader, prompt, &between);
    const After paused_then = after_prompt(executor, kReader);
    std::cout << name << ": " << steps.size() << " pauses\n";
    test::shared_expect(steps.size() > 3, name + " pauses");
    test::shared_expect(std::fabs(share - 1.0) < 1e-6, name + ": the pauses' shares make one call");
    test::shared_expect(paused == alone, name + " gives the bits it gives alone");
    test::shared_expect(paused_then == alone_then, name + ": its next step and drafts as alone");
    test::shared_expect(late_paused == late_alone, name + ": a prompt read at a pause as alone");
    test::shared_expect(after_prompt(executor, kLate) == late_then,
                        name + ": the next step of the prompt read at a pause as alone");
    (void)read_prompt(executor, kChat, chat);
    for (std::uint32_t i = 0; i < steps.size(); ++i) {
        test::shared_expect(chat_step(executor, i) == steps[i],
                            name + ": step " + std::to_string(i) + " of the chat as alone");
    }
}

} // namespace

int main() {
    const char* artifact_path = std::getenv("NINFER_DEEPSEEK_ARTIFACT");
    if (artifact_path == nullptr) {
        std::cout << "SKIP DeepSeek paused prompt: NINFER_DEEPSEEK_ARTIFACT unset\n";
        return 77;
    }
    const char* table_path = std::getenv("NINFER_DEEPSEEK_ENGRAM_TABLE");
    DeviceContext device(0);
    device.bind_to_current_thread();
    const artifact::Reader reader(artifact_path);
    const bool dspark = models::deepseek_v41::has_dspark(reader);
    auto model        = models::deepseek_v41::load_model(
        reader, {.artifact = artifact_path, .experts = ExpertResidency::Disk, .dspark = dspark},
        device);
    models::deepseek_v41::ExecutorOptions options;
    options.max_context        = 4096;
    options.prefill_chunk      = 1024;
    options.sequences          = 3;
    options.prefill_tail       = PrefillTail::Exact;
    options.draft_tokens       = dspark ? model->dspark_config()->block_size : 0;
    options.lookup_tokens      = 2;
    options.interleave_prompts = true;
    options.engram_table       = models::deepseek_v41::engram_table_source(
                               reader, artifact_path, model->config(),
                               table_path != nullptr ? std::filesystem::path(table_path)
                                                           : std::filesystem::path())
                               .layout;
    Executor executor(*model, device, options);
    executor.warm_up();
    std::cout << "DSpark drafter " << (dspark ? "bound" : "absent") << ", prompt spans of "
              << executor.prompt_step() << " tokens\n";
    paused_prompt(executor, 700);
    paused_prompt(executor, std::min<std::uint32_t>(executor.prompt_step(), 3000));
    std::cout << (test::shared_failures == 0 ? "PASS" : "FAIL") << " DeepSeek paused prompt\n";
    return test::shared_failures == 0 ? 0 : 1;
}
