#pragma once

// The forward pass of Tencent Hy4-Flash (HYV4FlashForCausalLM) over a loaded Model.
// Each sequence owns an F16 KV latent ring (`kv_lora + qk_rope`) per sliding-window block,
// an F16 full KV latent cache + compressed k-pool indexer cache (`[max_ctx/kpool][128]` F16)
// + kpool-slot FP32 tail per sparse block, and an EngramHasher::History. Supports 1..64
// sequences, prompt chunks up to 2048 tokens, CUDA graphs for decode and verification,
// host/disk expert delivery with CPU share, expert parallelism (--tensor-parallel),
// context-lookup verification/commit, checkpoints, and host context images.

#include "core/device.h"
#include "core/device_buffer.h"
#include "core/expert_delivery.h"
#include "core/expert_disk.h"
#include "core/tensor.h"
#include "models/expert_profile.h"
#include "models/hy4_flash/engram.h"
#include "models/hy4_flash/image_positions.h"
#include "models/hy4_flash/model.h"
#include "models/qwen4_exp/ngram_table.h"
#include "models/score_rows.h"
#include "ninfer/model_enums.h"
#include "ninfer/ops/sampling.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::models::hy4_flash {

struct InsufficientMemory : DeviceMemoryExhausted {
    using DeviceMemoryExhausted::DeviceMemoryExhausted;
};

struct ExecutorOptions {
    // Sequence images start with their whole blocks of positions (core/image_blocks.h), so later
    // images of a state can share them (--host-cache-sharing).
    bool image_blocks = false;
    bool nvfp4_a4               = true;
    std::uint32_t max_context   = 32768;
    std::uint32_t prefill_chunk = 2048;
    std::uint32_t sequences     = 1;
    bool cuda_graphs            = true;
    bool allow_eager_on_oom = false;
    // Drafts a round of the draft model and of a context lookup at most: a verification takes the
    // wider of the two per sequence.
    std::uint32_t draft_tokens  = 0;
    std::uint32_t lookup_tokens = 0;
    // Rows of a round that several sequences share, anchors included (0: none is planned).
    std::uint32_t shared_rows   = 0;
    bool dfly2                  = false; // draft() with the model's draft model (Model::dfly2)
    // --gumbel-sampling: draft() may take samplers, whose keyed draws then choose the drafts.
    bool sampled_drafts         = false;
    // Device bytes of the shared KV page pool (models/kv_page_pool.h) that holds every sequence's
    // sparse layers' latent and pool rows (0: none; --kv-page-budget).
    std::uint64_t kv_page_budget_bytes = 0;
    bool checkpoints            = true;
    std::optional<std::uint64_t> expert_cache_bytes;
    std::optional<ExpertRouteCounts> expert_profile;
    std::optional<float> expert_dma_share;
    // Host or disk experts on several devices: each one's share of every block's experts. Empty: by
    // the memory for its cache and its bus speed.
    std::vector<double> expert_split;
    std::uint32_t expert_cpu_threads = 0;
    float expert_route_bias          = 0.0F;
    bool expert_route_bias_prompts   = false;
    ExpertDiskReads expert_disk{};
    // --expert-map (ExpertDeliveryOptions::map).
    std::filesystem::path expert_map;
    std::optional<qwen4_exp::NgramTableLayout> engram_table;
    QType engram_format = QType::GGUF_Q4_0;
    std::vector<std::uint32_t> engram_step_tables; // EngramTableSource::step_tables
    qwen4_exp::NgramReadOptions engram_read;
    // The most prompt positions of an image (0: the vision tower is not used).
    std::uint32_t image_cells = 0;
    // --interleave-prompts: keep the paused prompt's residual streams and Engram rows outside the
    // shared workspace buffers, and disable prompt spans so a step stays in one chunk.
    bool interleave_prompts = false;
};

// Rows of a prompt call whose embeddings come from an image: the call's rows from `row` on (BF16
// [rows][hidden] in host memory, a slice of the rows encode_image() wrote).
struct ImageRows {
    std::uint32_t row = 0;
    std::span<const std::uint16_t> embeddings;
};

struct PromptPiece {
    std::uint32_t sequence = 0;
    std::span<const std::int32_t> tokens;
    bool logits = false;
};

struct ExecutorMemory {
    std::uint64_t kv_bytes              = 0;
    std::uint64_t kv_backed_bytes       = 0; // what the device backs of them: all
    std::uint64_t workspace_bytes       = 0;
    std::uint64_t drafter_bytes         = 0; // the draft model's buffers, beside the workspace
    std::uint64_t engram_resident_bytes = 0;
    // The shared KV page pool (0 pages: none): its pages, their size, and the positions one
    // sequence holds with the whole pool.
    std::uint32_t kv_pages          = 0;
    std::uint64_t kv_page_bytes     = 0;
    std::uint32_t kv_page_positions = 0;
    // What an image's rows and the rotary positions take of the workspace.
    std::uint64_t vision_bytes = 0;
    ExpertDeliveryMemory experts;
};

struct SequenceSnapshot {
    std::uint32_t position = 0;
    EngramHasher::History history;
};

struct SequenceImage {
    std::uint32_t position = 0;
    EngramHasher::History history;
};

class Executor {
public:
    static constexpr std::uint32_t kMaxLogitRows = 256;

    Executor(const Model& model, DeviceContext& device, ExecutorOptions options);
    ~Executor();
    Executor(const Executor&)            = delete;
    Executor& operator=(const Executor&) = delete;

    [[nodiscard]] const ExecutorOptions& options() const noexcept;
    // What every device holds, and what one of them does.
    [[nodiscard]] ExecutorMemory memory() const noexcept;
    [[nodiscard]] ExecutorMemory rank_memory(std::size_t rank) const noexcept;
    // Position 0; the shared KV page pool takes the sequence's pages back unless `keep_pages`.
    void reset(std::uint32_t sequence, bool keep_pages = false);
    // The shared KV page pool (ExecutorOptions::kv_page_budget_bytes, runtime/engine/kv_page_pool.h).
    // Admission runs on the engine thread and grants a request its positions before any work on its
    // sequence; reserve_pages() is false when the pool lacks the pages.
    [[nodiscard]] bool paged_kv() const noexcept;
    [[nodiscard]] std::uint32_t kv_pool_pages() const noexcept;
    [[nodiscard]] std::uint32_t pages_for(std::uint32_t sequence, std::uint32_t tokens) const;
    [[nodiscard]] std::uint32_t held_pages(std::uint32_t sequence) const;
    [[nodiscard]] bool reserve_pages(std::uint32_t sequence, std::uint32_t tokens);
    void trim_pages(std::uint32_t sequence, std::uint32_t tokens);
    [[nodiscard]] std::uint32_t position(std::uint32_t sequence) const;
    void warm_up();
    void check_experts() const;
    // After a pass that a failed read of the model's files ended (FileReadError): ends the work
    // under way and has the next pass read its experts again. The sequences of that pass need a
    // reset().
    void recover();
    [[nodiscard]] ExpertDeliveryStats expert_stats() const;
    [[nodiscard]] ExpertRouteCounts expert_totals() const;
    [[nodiscard]] std::optional<NgramTableStats> engram_stats() const;
    [[nodiscard]] std::string engram_description() const;
    [[nodiscard]] std::string expert_cpu_description() const;
    [[nodiscard]] std::uint32_t prompt_step() const noexcept;
    // Host or disk experts on several devices: the last expert of a block that each device serves,
    // plus one, by device. Empty otherwise.
    [[nodiscard]] std::vector<std::uint32_t> expert_ends() const;

    // `images` (in row order, apart) replace their rows' embeddings. Every row runs through every
    // block, so `state_at`, the next position whose state is kept, changes nothing here.
    //
    // `between`, when non-null, is called after each block of a plain-text prompt step (except the
    // last) with the share of the step's blocks that block completes. It may run other sequences'
    // work, of kept_tokens() tokens a call at most; not `sequence`'s. The prompt's residual streams
    // and Engram rows survive that work, and the step continues after the callback.
    using Between = std::function<void(double share)>;
    // The fewest tokens of a prompt step that pauses between its blocks.
    static constexpr std::uint32_t kLendTokens = 512;
    // The prompt tokens whose state stays reserved while the sequences decode.
    [[nodiscard]] std::uint32_t kept_tokens() const;
    // Hy4-Flash keeps its KV caches in fixed buffers (no growing caches), so no KV bytes need
    // mapping at pause boundaries.
    [[nodiscard]] std::size_t back_bytes(std::uint32_t sequence, std::uint32_t end) const;
    [[nodiscard]] bool can_map(std::size_t bytes) const;
    void forward(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                 std::uint32_t logit_rows, std::span<const ImageRows> images = {},
                 std::uint32_t state_at = 0, const Between* between = nullptr);

    // Whether encode_image() can run (ExecutorOptions::image_cells).
    [[nodiscard]] bool vision() const noexcept;
    // An image's patches (BF16 [grid_h * grid_w][patch features], whole cells) to its prompt rows,
    // BF16 [rows][hidden]; returns the number of rows. Touches no sequence.
    std::uint32_t encode_image(std::span<const std::uint16_t> patches, int grid_w, int grid_h,
                               std::span<std::uint16_t> rows);
    // Where the sequence's prompt holds images, by which its tokens' rotary positions go from here
    // on. For the whole prompt, before the first of its calls, whatever state it resumes from;
    // reset() forgets it.
    void set_images(std::uint32_t sequence, std::vector<ImageSpan> spans);
    // Runs `tokens`, of any count the sequence has room for, at its next positions, in chunks of up
    // to kMaxLogitRows, and hands `take` the logits of the rows from `first_row` on, in order.
    void score(std::uint32_t sequence, std::span<const std::int32_t> tokens, std::size_t first_row,
               const LogitRows& take);
    void forward_branches(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                          std::span<const std::uint32_t> lengths);
    void forward_prompt_branches(std::uint32_t sequence, std::span<const std::int32_t> prompt,
                                 std::span<const std::int32_t> tokens,
                                 std::span<const std::uint32_t> lengths);
    void forward_pieces(std::span<const PromptPiece> pieces);
    void decode(std::span<const std::uint32_t> sequences, std::span<const std::int32_t> tokens);
    [[nodiscard]] Tensor logits(std::uint32_t rows) const;

    [[nodiscard]] std::uint32_t draft_tokens() const noexcept;
    // The most drafts a verification takes per sequence.
    [[nodiscard]] std::uint32_t verify_tokens() const noexcept;
    void verify(std::span<const std::uint32_t> sequences, std::span<const std::int32_t> tokens,
                std::span<const std::uint32_t> widths = {});
    void commit(std::span<const std::uint32_t> sequences, std::span<const std::uint32_t> accepted);

    // The draft model (ExecutorOptions::dfly2): the drafts it proposes a round, 0 without it, and
    // the most sequences of one draft() call.
    static constexpr std::uint32_t kMaxDraftSequences = 8;
    [[nodiscard]] std::uint32_t model_drafts() const noexcept;
    // Whether draft() can run at the sequence's position: the target's last call on it kept that
    // position's state, so it computed logits of its last token (forward() and score() without
    // logit rows, restore(), rewind() and load_image() leave none).
    [[nodiscard]] bool can_draft(std::uint32_t sequence) const;
    // The first `count` drafts [sequence][count] of the block of model_drafts() that follows each
    // sequence's newest token `tokens`, which the target has not read, and the draft model's own
    // estimate of the chance that each is right, given those before it. Greedy, or with
    // sampled_drafts and one of `samplers` a row that samples, drawn with the keys of the target's
    // own draws: draft i of a sequence at position p with (seed, p + i + 1, kSamplePurposeDecode).
    // Changes no sequence.
    void draft(std::span<const std::uint32_t> sequences, std::span<const std::int32_t> tokens,
               std::uint32_t count, std::span<std::int32_t> drafts, std::span<float> confidence,
               std::span<const ops::SamplingConfig> samplers = {});

    // What draft() reads of the target at the sequence's position, on the host: its last hidden
    // state after the last norm and, for each layer of the draft model, the positions its target
    // layer chose and their rows [positions][kv_lora_rank + qk_rope_head_dim] in that layer's
    // cache. For checks against a reference.
    struct DraftState {
        struct Layer {
            std::vector<std::int32_t> positions;
            std::vector<float> rows;
        };
        std::vector<float> hidden;
        std::vector<Layer> layers;
    };
    [[nodiscard]] DraftState draft_state(std::uint32_t sequence) const;

    [[nodiscard]] SequenceSnapshot snapshot(std::uint32_t sequence);
    void snapshot(std::uint32_t sequence, SequenceSnapshot& out);
    void restore(std::uint32_t sequence, const SequenceSnapshot& snap);
    bool rewind(std::uint32_t sequence, std::uint32_t tokens);
    [[nodiscard]] std::uint32_t rewind_reach(std::uint32_t sequence, std::uint32_t position) const;

    [[nodiscard]] std::uint64_t image_bytes(std::uint32_t position) const;
    // The pages before `first_page` hold their bytes already.
    SequenceImage save_image(std::uint32_t sequence, const SequenceSnapshot* at,
                             std::span<std::byte* const> pages, std::size_t page_bytes,
                             std::size_t first_page = 0);
    // The bytes at an image's start that every later image of the same state repeats (none
    // without ExecutorOptions::image_blocks), and ImageFloors::take.
    [[nodiscard]] std::uint64_t image_stable_bytes(std::uint32_t position) const;
    std::uint32_t take_image_floor(std::uint32_t sequence);
    void load_image(std::uint32_t sequence, const SequenceImage& image,
                    std::span<std::byte* const> pages, std::size_t page_bytes, std::size_t first_page = 0);

    [[nodiscard]] cudaStream_t head_stream() const noexcept;

private:
    void warm_up_calls();

    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::models::hy4_flash
