#pragma once

#include "core/device_probe.h"
// The Engine core of a Gemma 4 (Gemma4ForCausalLM) artifact. The model family has its own load and
// execution (models/gemma4) and serves prompts through the shared frontend in its Gemma dialect.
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
// Where a context lookup matches (--lookup-ngram), what followed it is verified; elsewhere a
// drafter proposes: the model's assistant (--spec mtp), a DSpine drafter (--spec dspine) or the
// artifact's DFlash or DSpark drafter. Requests that decode together divide a round of eight rows.
#include "core/device.h"
#include "models/gemma4/executor.h"
#include "models/gemma4/model.h"
#include "models/gemma4/vision_cpu.h"
#include "models/qwen3_5/frontend/frontend.h"
#include "ninfer/engine_options.h"
#include "ninfer/observability/resources.h"
#include "runtime/engine/sequence_core.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>

namespace ninfer::models::qwen3_5 {
struct PreparedPromptData;
struct VisionEmbeddings;
struct VisionItem;
} // namespace ninfer::models::qwen3_5

namespace ninfer::runtime {

struct Gemma4Instance {
    DeviceRates cache_rates{};
    static constexpr auto family = "gemma4";
    using Executor               = models::gemma4::Executor;
    using Snapshot               = models::gemma4::SequenceSnapshot;
    using Image                  = models::gemma4::SequenceImage;
    using Piece                  = models::gemma4::PromptPiece;

    static constexpr bool kFloat16Cache = true;
    static constexpr TokenId kScoreBos  = 2; // <bos>

    // An image, or a frame of a video: its item's digest and grid, and its place in it.
    static std::uint64_t unit_key(const models::qwen3_5::VisionItem& item, std::size_t unit);

    // Runs the prompt tokens `chunk` from position `begin` as Executor::forward does, with the
    // media units among them, whose soft tokens attend each other: each lies whole in the chunk.
    // `kept` serves the soft tokens it holds and takes the others'. The seconds that encoding took.
    double forward_units(std::uint32_t slot, const models::qwen3_5::PreparedPromptData& prompt,
                         std::uint32_t begin, std::span<const TokenId> chunk,
                         std::uint32_t logit_rows, std::uint32_t state_at,
                         const models::qwen3_5::VisionEmbeddings& kept,
                         const models::gemma4::Executor::Between* between = nullptr);

    [[nodiscard]] std::optional<VisionWorkspaceMemorySummary>
    vision_memory(const models::gemma4::ExecutorMemory& memory) const;

    // What a state holds past the model and the KV format: a block drafter's ring.
    [[nodiscard]] std::string draft_identity() const;

    // A DSpine drafter's weights load beside the model's.
    [[nodiscard]] std::uint64_t draft_bytes() const {
        return model->dspine() != nullptr ? model->dspine()->device_bytes() : 0;
    }

    std::unique_ptr<models::gemma4::Model> model;
    models::qwen3_5::Frontend frontend;
    std::unique_ptr<Executor> executor;
    // With --vision-residency cpu: the vision tower on CPU threads.
    std::unique_ptr<models::gemma4::CpuVisionTower> cpu_vision;
    // With --vision: the most soft tokens one image or video frame takes.
    std::uint32_t vision_budget    = 0;
    std::uint32_t capacity         = 0;
    std::size_t free_after_weights = 0;
    std::size_t free_after_startup = 0;
    // --expert-profile-out: the routing profile written at request boundaries.
    std::filesystem::path record_profile;
    // YaRN's factor in the name of the stored states, which it changes; empty without YaRN.
    std::string rotation;
};

struct ConstructedGemma4 {
    std::unique_ptr<Gemma4Instance> instance;
    LoadSummary load;
    ModelMetadata model_metadata;
};

[[nodiscard]] bool is_gemma4_artifact(const std::filesystem::path& path);
[[nodiscard]] ConstructedGemma4 construct_gemma4(const EngineOptions& options,
                                                 DeviceContext& device);

using Gemma4Core = SequenceCore<Gemma4Instance>;

} // namespace ninfer::runtime
