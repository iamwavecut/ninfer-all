#pragma once

// A drafter beside a family whose engine keeps its own sequences (Gemma 4, Flint, DeepSeek-V4.1,
// Inkling 2; docs/maintainer/dspine.md): a standalone DSpine drafter, or a DFlash2 drafter
// (models/dflash2/drafter.h), a DFlash or DSpark drafter (models/dflash/drafter.h) or an EAGLE-3
// drafter (models/eagle3/drafter.h) the family's artifact carries. The runtime holds the context
// rings (one per capacity the drafter's layers read) with a lane per sequence and per state the
// family keeps of it (a checkpoint, a held state), DSpine's head-write table, the target features a
// pass leaves for the ring, a proposal's device operands and a workspace of its own. The family
// stores its taps after each pass, commits the kept columns into a lane, copies lanes with its own
// snapshots, and carries a lane in its context-cache images. Every call enqueues on the given
// stream, on the device that was current at construction (the target's head device).

#include "core/arena.h"
#include "core/decode_graph.h"
#include "core/device_buffer.h"
#include "core/cyclic_kv_cache.h"
#include "core/tensor.h"
#include "models/dflash/drafter.h"
#include "models/dflash2/drafter.h"
#include "models/dspine/drafter.h"
#include "models/eagle3/drafter.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <unordered_map>
#include <vector>

namespace ninfer::models::dspine {

struct ProposalTree;

struct RuntimeOptions {
    bool tree = false;
    std::uint32_t sequences = 1;
    // Lanes per sequence beside its live one: the states the family keeps of it.
    std::uint32_t kept_states = 0;
    std::uint32_t max_context = 0;
    // Drafts a proposal makes, 1..block_size - 1.
    std::uint32_t draft_tokens = 0;
    // Rows a draft() call proposes for at once, 1..8.
    std::uint32_t draft_rows = 1;
    // Rows a commit_rows() call commits at once (a column each), and a commit_round() context
    // call, 1..8.
    std::uint32_t commit_rows = 1;
    // The widest run of taps a pass leaves (feature columns).
    std::uint32_t feature_columns = 0;
    // The most columns one cast or context projection takes: a wider store or commit runs in
    // pieces, which bounds the workspace.
    std::uint32_t piece_columns = 2048;
    // The head's own workspace at up to draft_tokens * draft_rows columns.
    std::size_t head_bytes = 0;
    // The rows of the head this rank of a divided DFlash2 drafter projects (0: the whole head's).
    std::uint32_t head_rows = 0;
    // An EAGLE-3 drafter's proposal ends after its first pass that leaves every row at or below
    // this probability; 0 runs every pass.
    float draft_min_p = 0;
    // Capture and replay CUDA graphs for draft() and small column-0 commit() calls.
    bool cuda_graphs = true;
    bool allow_eager_on_oom = false;
};

class Runtime {
public:
    // A standalone DSpine drafter.
    Runtime(const Model& model, Target target, RuntimeOptions options);
    // A DFlash2 drafter of the family's artifact; `config` outlives the runtime. With `share` it is
    // one tensor-parallel rank's: every rank's runtime takes the same calls, the ranks' draft()s
    // run at once (they meet inside), and only the rank that selects writes drafts and
    // confidence. A divided drafter proposes no tree.
    Runtime(const dflash2::Config& config, dflash2::Operands operands, Target target,
            RuntimeOptions options, dflash2::Share share = {});
    // A DFlash or DSpark drafter of the family's artifact; `config` outlives the runtime. Its
    // sliding-window layers read a ring of their window, its full-attention layers one of
    // dflash::full_window(config, max_context, draft_tokens + 1).
    Runtime(const dflash::Config& config, dflash::Operands operands, Target target,
            RuntimeOptions options);
    // An EAGLE-3 drafter of the family's artifact; `config` outlives the runtime. Each layer reads
    // a ring of its own window.
    Runtime(const eagle3::Config& config, eagle3::Operands operands, Target target,
            RuntimeOptions options);
    ~Runtime();
    Runtime(const Runtime&)            = delete;
    Runtime& operator=(const Runtime&) = delete;

    [[nodiscard]] const RuntimeOptions& options() const noexcept { return options_; }

    // The widest ring's capacity: ring_capacity() of a DSpine drafter, a DFlash2 drafter's
    // trained window, a DFlash drafter's full window (its window without full-attention layers), an
    // EAGLE-3 drafter's widest window.
    [[nodiscard]] std::uint32_t window() const noexcept { return window_; }
    [[nodiscard]] std::uint32_t taps() const noexcept {
        return static_cast<std::uint32_t>(geometry_.target_layer_ids.size());
    }

    // The trained block: the anchor and block_size() - 1 masks (an EAGLE-3 drafter's: the anchor
    // and the most passes of a proposal).
    [[nodiscard]] std::uint32_t block_size() const noexcept { return geometry_.block_size; }
    [[nodiscard]] bool dflash2() const noexcept { return dflash2_ != nullptr; }
    [[nodiscard]] bool dflash() const noexcept { return dflash_ != nullptr; }
    // The tap index of target layer `layer`, or -1 when the drafter does not read it.
    [[nodiscard]] int tap_of(std::uint32_t layer) const noexcept;
    // The lane of `sequence`'s state `state` (0: live; 1..kept_states: the family's kept states).
    [[nodiscard]] std::uint32_t lane(std::uint32_t sequence, std::uint32_t state = 0) const;
    // Device bytes the runtime owns: the ring, the table, the features and operands, the
    // workspace.
    [[nodiscard]] std::uint64_t device_bytes() const noexcept;
    // The bytes the constructor allocates for these options (device_bytes() of the result).
    [[nodiscard]] static std::uint64_t planned_bytes(const Model& model, DType logits,
                                                     const RuntimeOptions& options);
    [[nodiscard]] static std::uint64_t planned_bytes(const dflash2::Config& config,
                                                     const dflash2::Operands& operands,
                                                     DType logits, const RuntimeOptions& options);
    [[nodiscard]] static std::uint64_t planned_bytes(const dflash::Config& config,
                                                     const dflash::Operands& operands,
                                                     DType logits, const RuntimeOptions& options);
    [[nodiscard]] static std::uint64_t planned_bytes(const eagle3::Config& config,
                                                     const eagle3::Operands& operands,
                                                     const RuntimeOptions& options);

    // Derives a DSpine drafter's head-write table from the head (Drafter::prepare): once, before
    // the first draft. A DFlash2 drafter has none.
    void prepare(cudaStream_t stream);

    // Stores tap `tap` of `rows` (FP32 or BF16 [H, n], contiguous) at feature columns
    // [column, column + n).
    void store_tap(std::uint32_t tap, const Tensor& rows, std::uint32_t column,
                   cudaStream_t stream);
    // The target's features of `count` committed positions from `position` on, held at feature
    // columns [column, column + count), into `lane`: a sequential run that continues the lane's
    // live interval (a commit wider than the ring keeps its last window, the only positions a
    // later block sees). Count 0 does nothing.
    void commit(std::uint32_t lane, std::uint32_t position, std::uint32_t column,
                std::uint32_t count, cudaStream_t stream);

    // The positions a verified round kept of each of its sequences: commit() of every row, whose
    // lanes differ and whose columns do not overlap, with the rows of up to kRoundColumns columns
    // in one context call.
    struct Kept {
        std::uint32_t lane = 0, position = 0, column = 0, count = 0;
    };

    void commit_round(std::span<const Kept> rows, cudaStream_t stream);
    // One committed position a row (a decode step's sequences, distinct lanes): row i's position
    // positions[i] continues lane lanes[i] (device I32 [n] each, n <= commit_rows) with feature
    // column column + i. Only device work, so a CUDA graph may capture it.
    void commit_rows(const Tensor& lanes, const Tensor& positions, std::uint32_t column,
                     cudaStream_t stream);
    // One proposal per row (lanes.size() rows, 1..draft_rows): the greedy drafts of the k
    // (1..draft_tokens) positions after the row's anchor, the token at its position, against the
    // context its lane holds before that position, and each draft's probability under the
    // drafter's refined law, k a row in `drafts` and `confidence`; returns once both are on the
    // host. With `samplers` (one a row, runtime/contract/draft_sampling.h), a DFlash2, DFlash or
    // DSpark drafter draws a Gumbel row's drafts instead: its own draws under the noise of the
    // target's decode keys at the positions they fill (candidate_selector_path's `coupled`). A
    // DSpine drafter's drafts stay greedy. A pass that an EAGLE-3 drafter did not run
    // (RuntimeOptions::draft_min_p) leaves token 0 with confidence 0. For a single greedy DFlash2
    // tree, leave
    // confidence empty. Pass k draft slots for a copy lookup on the greedy chain,
    // or an empty span if only the tree is needed.
    void draft(std::span<const std::uint32_t> lanes, std::span<const std::int32_t> anchors,
               std::span<const std::uint32_t> positions, std::uint32_t k,
               std::span<std::int32_t> drafts, std::span<float> confidence, cudaStream_t stream,
               std::span<const ops::SamplingConfig> samplers = {}, ProposalTree* tree = nullptr);
    void compact_features(std::span<const std::int32_t> path, cudaStream_t stream);
    // A DFlash2 drafter's codebooks on the device where they leave `reserve` bytes free
    // (dflash2::DeviceCodebooks): before the first draft(), once the family has allocated its rest.
    bool place_codebooks(std::size_t reserve) {
        return dflash2_ && selects_ && dflash2_->place_codebooks(reserve);
    }
    // Copies one lane's whole rings, and its input row, into another.
    void copy_lane(std::uint32_t from, std::uint32_t to, cudaStream_t stream);

    // A lane's part of a context-cache image at `position`: each ring's layers' K and V slots of
    // the positions before it that the ring holds, head by head, and past position 0 its input row.
    [[nodiscard]] std::uint64_t image_bytes(std::uint32_t position) const noexcept;
    // Calls copy(device, bytes) over the lane's image regions in the order image_bytes() counts
    // them; the family copies each one to or from its pages.
    template <class Copy>
    void copy_image(std::uint32_t lane, std::uint32_t position, Copy&& copy) const {
        if (position != 0 && lane_inputs_.bytes != 0) {
            const std::size_t row = std::size_t(geometry_.hidden) * sizeof(float);
            copy(static_cast<std::uint8_t*>(lane_inputs_.p) + std::size_t(lane) * row, row);
        }
        for (const auto& ring : rings_) {
            const std::size_t used =
                std::min<std::size_t>(position, std::size_t(ring->capacity()));
            if (used == 0) { return; }
            const std::size_t head_dim = static_cast<std::size_t>(ring->head_dim());
            const std::size_t pitch    = std::size_t(ring->padded_capacity()) * head_dim * 2;
            for (std::uint32_t layer = 0; layer < ring->layer_count(); ++layer) {
                const CyclicKVCacheLayerView view = ring->layer_view(layer);
                for (const Tensor* plane : {&view.k, &view.v}) {
                    auto* base = static_cast<std::uint8_t*>(plane->data) +
                                 std::size_t(lane) * std::size_t(ring->num_kv_heads()) * pitch;
                    for (std::int32_t h = 0; h < ring->num_kv_heads(); ++h) {
                        copy(base + std::size_t(h) * pitch, used * head_dim * 2);
                    }
                }
            }
        }
    }

    // What the runtime needs of its drafter: the features' and ring's geometry, and the
    // drafter's workspace and table sizes at these options.
    struct Geometry {
        std::uint32_t hidden = 0, vocab = 0, layers = 0, block_size = 0, num_target_layers = 0;
        std::int32_t kv_heads = 0, head_dim = 0;
        std::vector<std::uint32_t> target_layer_ids;
    };
    struct Plan {
        Geometry geometry;
        std::uint32_t window = 0;
        // Each layer's ring capacity when they differ (a DFlash drafter's); empty: every layer's
        // is the window.
        std::vector<std::uint32_t> layer_window;
        std::size_t table = 0, proposal = 0, prepare = 0;
        // An EAGLE-3 drafter's: an input row a lane (FP32 [hidden]) and the memory of its passes.
        bool lane_inputs   = false;
        std::size_t passes = 0;
        // Workspace of a commit's piece, of commit_rows() and of commit_round()'s context call.
        std::size_t context_piece = 0, context_rows = 0, context_round = 0;
    };

private:
    void allocate(const Plan& plan);
    void materialize(const ContextCall& call, cudaStream_t stream);
    // The lanes' input rows, FP32 [hidden, lanes].
    [[nodiscard]] Tensor lane_inputs() const;
    // draft() of an EAGLE-3 drafter: a graph and a look at the confidences a pass.
    void chain(const ProposalCall& call, std::uint32_t key, std::span<std::int32_t> drafts,
               std::span<float> confidence, cudaStream_t stream);

    Geometry geometry_;
    RuntimeOptions options_;
    std::uint32_t window_ = 0;
    // The widest row a round's context call takes (0: one row a commit).
    std::uint32_t round_columns_ = 0;
    std::vector<int> tap_of_;
    DeviceBuffer table_, features_, operands_, workspace_backing_;
    DeviceBuffer lane_inputs_, passes_;
    // One ring per capacity, in the order the layers first read them; views_ has a layer each.
    std::vector<DeviceBuffer> ring_backings_;
    std::vector<std::unique_ptr<CyclicKVCache>> rings_;
    std::vector<CyclicKVCacheLayerView> views_;
    std::unique_ptr<WorkspaceArena> work_;
    // A proposal's inputs on their way to the device, then its drafts and confidences back.
    std::unique_ptr<PinnedHostBuffer> staging_, tree_staging_;
    // A round's positions, counts and lanes on their way to the device, and past them.
    std::unique_ptr<PinnedHostBuffer> round_staging_;
    cudaEvent_t round_staged_ = nullptr;
    // The drafter: DSpine's, DFlash2's, DFlash's or EAGLE-3's.
    std::unique_ptr<Drafter> drafter_;
    std::unique_ptr<dflash2::Drafter> dflash2_;
    std::unique_ptr<dflash::Drafter> dflash_;
    std::unique_ptr<eagle3::Drafter> eagle3_;
    struct GraphSlot {
        bool eager = false;
        DecodeGraphExecutable exec;
        bool warmed = false;
    };
    std::unordered_map<std::uint32_t, GraphSlot> draft_graphs_;
    // A divided drafter's: its proposals' graphs span every rank's stream (dflash2::Share).
    std::function<void(std::uint32_t, const std::function<void()>&)> replay_;
    bool selects_ = true;
    // The operands hold a coupled call's sampling configs rather than greedy ones.
    bool sampled_configs_ = false;
    std::unordered_map<std::uint32_t, GraphSlot> commit_graphs_;
};

} // namespace ninfer::models::dspine
