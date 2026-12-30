#pragma once

#include "core/device_probe.h"
// The Engine core of a Tencent Hy4-Flash (HYV4FlashForCausalLM) artifact. The model family has
// its own load and execution (models/hy4_flash) and serves prompts through the shared frontend in
// its Hy4 dialect.
//
// Up to max_concurrency requests run at once, each on its own executor sequence, admitted in FIFO
// order. A prompt is prefilled in chunks, one request at a time; between its chunks every decoding
// request advances one token, all of them in one batched pass. With the context cache on, a
// sequence keeps its state when its request ends, and a snapshot of its sliding-window rings and
// sparse indexer tails where the prompt's last user turn closes. Shared prefixes and evicted
// sequences go to pinned host images within --host-cache-mib.
//
// With --spec dfly2 the artifact's DFly2 draft model proposes up to --draft-tokens a round while
// its confidence holds; with --lookup-ngram a request whose last tokens appeared earlier in its
// sequence verifies what followed them then.
#include "core/device.h"
#include "models/hy4_flash/executor.h"
#include "models/hy4_flash/model.h"
#include "models/qwen3_5/frontend/frontend.h"
#include "ninfer/engine_options.h"
#include "ninfer/observability/resources.h"
#include "runtime/engine/context_image_store.h"
#include "runtime/engine/sequence_core.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>

namespace ninfer::runtime {

struct Hy4FlashInstance {
    DeviceRates cache_rates{};
    static constexpr auto family = "hy4-flash";
    using Executor               = models::hy4_flash::Executor;
    using Snapshot               = models::hy4_flash::SequenceSnapshot;
    using Image                  = models::hy4_flash::SequenceImage;
    using ImageHeader            = HistoryImageHeader<Image>;
    using Piece                  = models::hy4_flash::PromptPiece;
    using ImageRows              = models::hy4_flash::ImageRows;

    // A prompt step of several chunks places the rows of every image it reaches.
    static constexpr bool kImagesInSpans = true;

    static constexpr bool kFloat16Cache = true;
    // A context lookup's copy verifies this many drafts by default, as on the other families with
    // experts in many layers whose wider default is unmeasured.
    static constexpr std::uint32_t kCopyDrafts = SpeculativeOptions::kNarrowLookupDraftTokens;
    // With host experts on an RTX 4090 a round took 24 ms, 2.9 ms more for each draft and 2.5 ms
    // for the draft model; at these costs 0.7 gave the most tokens a second of the floors 0.3 to
    // 0.9 over 8,981 blocks of answers, 1.4% more than 0.5. Where a draft costs less, as with
    // device experts, 0.5 led by up to 1.7%.
    static constexpr std::optional<float> draft_confidence = 0.7F;
    // A pass of the draft model makes its whole block, however few of the drafts are asked for.
    static constexpr bool kDraftsWholeBlock = true;

    // A state computed without the Engram table differs from one computed with it.
    std::string draft_identity() const { return without_table ? "-notable" : ""; }

    // The draft model loads with the model, whose device bytes count it.
    std::uint64_t draft_bytes() const { return 0; }

    // A request's images, whose cells its tokens' rotary positions follow.
    void set_images(std::uint32_t sequence, const models::qwen3_5::PreparedPromptData& prompt);

    std::unique_ptr<models::hy4_flash::Model> model;
    models::qwen3_5::Frontend frontend;
    std::unique_ptr<Executor> executor;
    std::uint32_t capacity         = 0;
    std::size_t free_after_weights = 0;
    std::size_t free_after_startup = 0;
    // --expert-profile-out: the routing profile written at request boundaries.
    std::filesystem::path record_profile;
    // --no-ngram-table on a model that has an Engram table.
    bool without_table = false;
};

struct ConstructedHy4Flash {
    std::unique_ptr<Hy4FlashInstance> instance;
    LoadSummary load;
    ModelMetadata model_metadata;
};

[[nodiscard]] bool is_hy4_flash_artifact(const std::filesystem::path& path);
[[nodiscard]] ConstructedHy4Flash construct_hy4_flash(const EngineOptions& options,
                                                      DeviceContext& device);

using Hy4FlashCore = SequenceCore<Hy4FlashInstance>;

} // namespace ninfer::runtime
