#pragma once

#include "core/device_probe.h"
// The Engine core of an Inkling 2 (Inkling2ForCausalLM) artifact. The model family has its own
// load and execution (models/inkling2) and serves prompts through the shared frontend in its
// Inkling dialect.
//
// Up to max_concurrency requests run at once, each on its own executor sequence, admitted in FIFO
// order. A prompt is prefilled in chunks, one request at a time; between its chunks every decoding
// request advances one token, all of them in one batched pass. With the context cache on, a
// sequence keeps its state when its request ends, and a snapshot of its sliding-window rings where
// the prompt's last user turn closes: a later prompt that starts with what the sequence holds, or
// with the prompt up to that point, resumes there instead of prefilling it again. What a sequence
// holds before another request takes it, and its state at the end of a prompt's shared prefixes
// (the leading system messages and tool declarations, a declared cache boundary), go to images in
// pinned host memory within --host-cache-mib; a prompt on any sequence resumes from the longest
// image it starts with, including one stored while it waited for its first prompt chunk.
//
// With --lookup-ngram, a request whose last tokens appeared earlier in its sequence verifies what
// followed them then. A drafter proposes where no lookup does: a DSpine drafter (--spec dspine),
// the artifact's DSpark drafter (--spec dspark, the Engine's choice without --spec when the
// artifact carries it and the Engine serves one request at a time) or its DFlash2 drafter
// (--spec dflash2).
#include "core/device.h"
#include "models/inkling2/executor.h"
#include "models/inkling2/model.h"
#include "models/qwen3_5/frontend/frontend.h"
#include "ninfer/engine_options.h"
#include "ninfer/observability/resources.h"
#include "runtime/engine/context_image_store.h"
#include "runtime/engine/sequence_core.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace ninfer::runtime {

struct Inkling2Instance {
    DeviceRates cache_rates{};
    static constexpr auto family = "inkling2";
    using Executor               = models::inkling2::Executor;
    using Snapshot               = models::inkling2::SequenceSnapshot;
    using Image                  = models::inkling2::SequenceImage;
    using ImageHeader            = LoraImageHeader<Image>;
    using ImageRows              = models::inkling2::ImageRows;
    using Piece                  = models::inkling2::PromptPiece;

    static constexpr bool kFloat16Cache = true;
    // A round's every visit verifies each row, and seven drafts of a copy decoded slower than three
    // where a match proposed text the output did not repeat.
    static constexpr std::uint32_t kCopyDrafts = SpeculativeOptions::kNarrowLookupDraftTokens;
    // With more requests, DSpark's pass and a wider verification cost more than their drafts give.
    // Four and five clients that chat decoded 226 and 253 tok/s in rounds the gate tried against
    // 237 and 264 without drafts on an RTX PRO 4000 Blackwell, 276 and 305 against 285 and 318 on
    // an RTX 3090.
    static constexpr std::size_t most_drafting = 3;

    // What a state holds past the model and the KV format: a DSpine drafter's ring, the caches
    // that the --loop-kv mode keeps and LoopCD's.
    std::string draft_identity() const { return state_form; }

    // A DSpine drafter's weights load beside the model's.
    std::uint64_t draft_bytes() const {
        return model->dspine() != nullptr ? model->dspine()->device_bytes() : 0;
    }

    std::unique_ptr<models::inkling2::Model> model;
    models::qwen3_5::Frontend frontend;
    std::unique_ptr<Executor> executor;
    std::string state_form;
    std::vector<float> default_lora;
    std::array<std::uint64_t, 2> default_lora_key{};
    std::uint32_t capacity         = 0;
    std::size_t free_after_weights = 0;
    std::size_t free_after_startup = 0;
    // --expert-profile-out: the routing profile written at request boundaries.
    std::filesystem::path record_profile;
};

struct ConstructedInkling2 {
    std::unique_ptr<Inkling2Instance> instance;
    LoadSummary load;
    ModelMetadata model_metadata;
};

[[nodiscard]] bool is_inkling2_artifact(const std::filesystem::path& path);
[[nodiscard]] ConstructedInkling2 construct_inkling2(const EngineOptions& options,
                                                 DeviceContext& device);

using Inkling2Core = SequenceCore<Inkling2Instance>;

} // namespace ninfer::runtime
