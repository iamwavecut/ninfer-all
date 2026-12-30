// Images on Hy4-Flash through the public Engine on a real artifact (skipped without one):
//   NINFER_HY4_FLASH_ARTIFACT         a .ninfer of the family with its vision tower
//   NINFER_HY4_FLASH_ENGRAM_ARTIFACT  optional, its Engram table where the artifact holds none
//   NINFER_HY4_FLASH_IMAGE            an image file
//   NINFER_HY4_FLASH_IMAGE_QUESTION   a question about it, and
//   NINFER_HY4_FLASH_IMAGE_ANSWER     text its answer holds
//   NINFER_HY4_FLASH_EXPERTS          host or disk places the routed experts
//   NINFER_HY4_FLASH_DRAFTS           0 for an artifact without the DFly2 draft model
//   NINFER_HY4_FLASH_DEVICES          optional, e.g. 0,1: divides the experts over these devices
//                                     (--tensor-parallel)
// Tower: the question gets the same greedy tokens with the tower streamed from pinned memory and
// resident, and again from the prepared-image cache, and an answer that holds the text.
// Positions behind the image: the answer holds the text too when it is asked again in the next
// turn, from the context cache's checkpoint, when a text request decodes beside it, and with drafts
// of the DFly2 model where the artifact has one. These calls round apart from the first's, so their
// tokens may differ.

#include "../real_test_env.h"
#include "ninfer/engine.h"

#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

using namespace ninfer;

namespace {

int failures = 0;

void expect(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAIL " << what << '\n';
        ++failures;
    }
}

std::string env(const char* name) {
    const char* value = std::getenv(name);
    return value == nullptr ? std::string() : std::string(value);
}

ChatMessage message(ChatRole role, std::string text,
                    const std::vector<std::uint8_t>* image = nullptr) {
    ChatMessage out;
    out.role = role;
    if (image != nullptr) {
        MessagePart part;
        part.kind        = MessagePartKind::Media;
        part.media.kind  = MediaKind::Image;
        part.media.bytes = *image;
        out.parts.push_back(std::move(part));
    }
    MessagePart part;
    part.kind = MessagePartKind::Text;
    part.text = std::move(text);
    out.parts.push_back(std::move(part));
    return out;
}

PromptInput chat(std::vector<ChatMessage> messages) {
    PromptInput input;
    input.messages                = std::move(messages);
    input.options.continuation    = PromptContinuationMode::NewAssistantTurn;
    input.options.enable_thinking = false;
    return input;
}

RequestOptions greedy(bool reuse) {
    RequestOptions request;
    request.execution.requested_output_tokens = 96;
    request.execution.sampling.temperature    = 0.0F;
    request.execution.allow_prefix_reuse      = reuse;
    return request;
}

EngineOptions base(VisionResidency tower) {
    EngineOptions options;
    options.artifact_path         = env("NINFER_HY4_FLASH_ARTIFACT");
    options.ngram_table.path      = env("NINFER_HY4_FLASH_ENGRAM_ARTIFACT");
    options.enable_vision         = true;
    options.vision_residency      = tower;
    options.max_context           = 8192;
    options.max_concurrency       = 2;
    options.expert_residency      = test::experts_from_env("NINFER_HY4_FLASH_EXPERTS");
    options.speculative.automatic = false;
    std::istringstream devices(env("NINFER_HY4_FLASH_DEVICES"));
    for (std::string device; std::getline(devices, device, ',');) {
        options.devices.push_back(std::stoi(device));
    }
    options.tensor_parallel = options.devices.size() > 1;
    return options;
}

} // namespace

int main() {
    const std::string image_path = env("NINFER_HY4_FLASH_IMAGE");
    const std::string question   = env("NINFER_HY4_FLASH_IMAGE_QUESTION");
    const std::string answer     = env("NINFER_HY4_FLASH_IMAGE_ANSWER");
    if (env("NINFER_HY4_FLASH_ARTIFACT").empty() || image_path.empty() || question.empty() ||
        answer.empty()) {
        std::cout << "SKIP Hy4-Flash Engine: NINFER_HY4_FLASH_ARTIFACT, _IMAGE, _IMAGE_QUESTION or "
                     "_IMAGE_ANSWER unset\n";
        return 77;
    }
    try {
        std::ifstream in(image_path, std::ios::binary);
        const std::vector<std::uint8_t> image{std::istreambuf_iterator<char>(in),
                                              std::istreambuf_iterator<char>()};
        expect(!image.empty(), "the image file reads");
        const PromptInput first = chat({message(ChatRole::User, question, &image)});
        const auto holds        = [&](const GenerationResult& result, const std::string& what) {
            std::cout << what << ": " << result.content << std::endl;
            expect(result.content.find(answer) != std::string::npos,
                          what + " answers the question");
        };

        std::vector<TokenId> tokens;
        for (const VisionResidency tower : {VisionResidency::Overlay, VisionResidency::Resident}) {
            const std::string name = tower == VisionResidency::Overlay ? "streamed" : "resident";
            Engine engine(base(tower));
            for (int repeat = 0; repeat < 2; ++repeat) {
                const auto result = engine.generate(engine.prepare(first), greedy(false));
                holds(result, name + " tower, pass " + std::to_string(repeat + 1));
                if (tokens.empty()) { tokens = result.generated_token_ids; }
                expect(result.generated_token_ids == tokens, name + " tower, pass " +
                                                                 std::to_string(repeat + 1) +
                                                                 " gives the first pass's tokens");
            }
            if (tower == VisionResidency::Resident) { continue; }

            const auto turn = engine.generate(engine.prepare(first), greedy(true));
            const auto next = engine.generate(
                engine.prepare(chat({message(ChatRole::User, question, &image),
                                     message(ChatRole::Assistant, turn.content),
                                     message(ChatRole::User, "Once more: " + question)})),
                greedy(true));
            holds(next, "the next turn");
            expect(next.reused_prompt_tokens > 0, "the next turn resumes behind the image");

            std::vector<GenerationSubmission> group;
            group.push_back({.prompt = engine.prepare(first), .options = greedy(false)});
            group.push_back({.prompt  = engine.prepare(chat({message(
                                 ChatRole::User, "Name the capital of France in a sentence.")})),
                             .options = greedy(false)});
            auto handles      = engine.submit_group(std::move(group));
            const auto beside = handles[0].wait();
            const auto text   = handles[1].wait();
            holds(beside, "beside a text request");
            std::cout << "the text request: " << text.content << std::endl;
            expect(text.content.find("Paris") != std::string::npos,
                   "a text request beside an image keeps its own positions");
            expect(!engine.has_failed(), "the Engine has not failed");
        }

        if (env("NINFER_HY4_FLASH_DRAFTS") != "0") {
            EngineOptions options       = base(VisionResidency::Overlay);
            options.speculative.backend = SpeculativeBackend::DFly2;
            Engine engine(options);
            const auto result = engine.generate(engine.prepare(first), greedy(false));
            holds(result, "with drafts");
            std::cout << result.speculative.accepted_tokens << " of "
                      << result.speculative.drafted_tokens << " drafts accepted in "
                      << result.speculative.rounds << " rounds" << std::endl;
            expect(result.speculative.rounds > 0, "the draft model drafts behind an image");
        }
    } catch (const std::exception& error) {
        std::cerr << "FAIL " << error.what() << '\n';
        return 1;
    }
    std::cout << (failures == 0 ? "PASS" : "FAILED") << " Hy4-Flash Engine\n";
    return failures == 0 ? 0 : 1;
}
