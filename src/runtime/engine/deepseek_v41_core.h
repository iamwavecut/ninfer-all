#pragma once

#include "core/device_probe.h"
// The Engine core of a DeepSeek-V4.1-Flash (DeepseekV41ForCausalLM) artifact. The model family has
// its own load and execution (models/deepseek_v41) and serves prompts through the shared frontend
// in its DeepSeek dialect. Its Engram rows are read from the table's files (or RAM) for each pass.
//
// Up to max_concurrency requests run at once, each on its own executor sequence, admitted in FIFO
// order. A prompt is prefilled in chunks, one request at a time; between its chunks every decoding
// request advances one token, all of them in one batched pass. With the context cache on, a
// sequence keeps its state when its request ends, and a snapshot of its window rings and compressor tails where
// the prompt's last user turn closes: a later prompt that starts with what the sequence holds, or
// with the prompt up to that point, resumes there instead of prefilling it again. What a sequence
// holds before another request takes it, and its state at the end of a prompt's shared prefixes
// (the leading system messages and tool declarations, a declared cache boundary), go to images in
// pinned host memory within --host-cache-mib; a prompt on any sequence resumes from the longest
// image it starts with, including one stored while it waited for its first prompt chunk.
//
// With --lookup-ngram, a request whose last tokens appeared earlier in its sequence verifies what
// followed them then. A drafter proposes where no lookup does: the artifact's DSpark drafter
// (--spec dspark) or a DSpine drafter (--spec dspine).
#include "core/device.h"
#include "models/deepseek_v41/executor.h"
#include "models/deepseek_v41/model.h"
#include "models/qwen3_5/frontend/frontend.h"
#include "ninfer/engine_options.h"
#include "ninfer/observability/resources.h"
#include "runtime/engine/context_image_store.h"
#include "runtime/engine/sequence_core.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace ninfer::runtime {

struct DeepSeekV41Instance {
    DeviceRates cache_rates{};
    static constexpr auto family = "deepseek_v41";
    using Executor               = models::deepseek_v41::Executor;
    using Snapshot               = models::deepseek_v41::SequenceSnapshot;
    using Image                  = models::deepseek_v41::SequenceImage;
    using ImageHeader            = HistoryImageHeader<Image>;
    using ImageRows              = models::deepseek_v41::ImageRows;
    using Piece                  = models::deepseek_v41::PromptPiece;
    using NextPromptCall         = models::deepseek_v41::NextPromptCall;

    static constexpr bool kImagesInSpans = true;
    // An image takes about 1 KB a position beside its rings.
    static constexpr bool kSmallImages = true;
    static constexpr TokenId kScoreBos = 0; // <｜begin▁of▁sentence｜>
    // A copy's width measured on the model: each verified row routes to its own experts.
    static constexpr std::uint32_t kCopyDrafts = SpeculativeOptions::kNarrowLookupDraftTokens;

    // What a state holds past the model and the KV format: a DSpine drafter's ring, and what a
    // loop adapter's depth, contrast and scope and --bos-expert-guard make of it.
    std::string draft_identity() const { return state_form; }

    // A DSpine drafter's weights load beside the model's.
    std::uint64_t draft_bytes() const {
        return model->dspine() != nullptr ? model->dspine()->device_bytes() : 0;
    }

    std::unique_ptr<models::deepseek_v41::Model> model;
    models::qwen3_5::Frontend frontend;
    std::unique_ptr<Executor> executor;
    std::string state_form;
    // The DSpark drafter's floor, and the decoding requests it drafts for.
    std::optional<float> draft_confidence;
    std::size_t most_drafting = std::numeric_limits<std::size_t>::max();
    std::optional<LoopScopeMarkers> loop_scope; // --loop-scope thinking
    std::vector<float> default_lora;
    std::array<std::uint64_t, 2> default_lora_key{};
    std::uint32_t capacity         = 0;
    std::size_t free_after_weights = 0;
    std::size_t free_after_startup = 0;
    // --expert-profile-out: the routing profile written at request boundaries.
    std::filesystem::path record_profile;
};

struct ConstructedDeepSeekV41 {
    std::unique_ptr<DeepSeekV41Instance> instance;
    LoadSummary load;
    ModelMetadata model_metadata;
};

[[nodiscard]] bool is_deepseek_v41_artifact(const std::filesystem::path& path);
[[nodiscard]] ConstructedDeepSeekV41 construct_deepseek_v41(const EngineOptions& options,
                                                 DeviceContext& device);

using DeepSeekV41Core = SequenceCore<DeepSeekV41Instance>;

} // namespace ninfer::runtime
