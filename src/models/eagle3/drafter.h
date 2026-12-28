#pragma once

// A drafter of Fermion Research's EAGLE-3 form (models/eagle3/config.h) composed from the shared
// Ops and its own kernels (models/eagle3/kernels.h).
//
// The context: each committed position's tapped target states, normalized, mix per channel into one
// row per layer, whose key (normalized per head and rotated) and value go into that layer's ring,
// and into the lane's input row, that of the last committed position alone.
//
// A pass: the token's row of the target's table, plus the lane's input row (the first pass, whose
// token is the anchor) or the normalized last hidden state of the pass before, each through a gate
// per channel, plus a bias; the layers, whose attention sees the ring's positions before the
// anchor and the proposal's own passes; the final norm, the target's head under its soft cap and
// the token: the most probable one, or the row's own draw under the noise of the target's decode
// key at the position it fills.
//
// The family supplies the operands from its artifact's `eagle3` component; models/dspine/runtime.h
// holds the rings, the lanes' input rows, the features and the passes' memory. Every call enqueues
// on the given stream and allocates only from the given workspace, so a CUDA graph may capture it.

#include "core/arena.h"
#include "core/cyclic_kv_cache.h"
#include "core/tensor.h"
#include "models/dspine/drafter.h"
#include "models/eagle3/config.h"
#include "ninfer/ops/weight_input.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace ninfer::models::eagle3 {

struct LayerOperands {
    Tensor input_norm, post_attention_norm;        // BF16 [H]
    Tensor query_norm, key_norm, context_key_norm; // BF16 [D]
    ops::SingleProjectionWeight query, key, value, output;
    ops::SingleProjectionWeight context_key, context_value;
    ops::SingleProjectionWeight gate, up, down;
};

struct Operands {
    Tensor tap_norms;     // FP32 [H, taps]
    Tensor fusion;        // FP32 [H, taps, layers + 1]: a row per layer's context, then the input's
    Tensor context_norms; // FP32 [H, layers + 1]
    Tensor target_gate, draft_gate, draft_norm, step_bias; // FP32 [H]
    Tensor final_norm;                                     // BF16 [H]
    std::vector<LayerOperands> layers;
};

using Target       = dspine::Target;
using ContextCall  = dspine::ContextCall;
using ProposalCall = dspine::ProposalCall;

class Drafter {
public:
    // max_batch bounds every proposal's rows (a commit takes up to eight) and max_drafts its
    // passes.
    Drafter(const Config& config, Operands operands, Target target, std::int32_t max_batch,
            std::int32_t max_drafts);

    // `inputs` is FP32 [H, lanes], the lanes' input rows.
    void materialize(const ContextCall& call, std::span<const CyclicKVCacheLayerView> ring,
                     const Tensor& inputs, WorkspaceArena& work, cudaStream_t stream) const;
    // Pass `step` (0 .. width - 2, in order) of a proposal: draft and confidence `step` of every
    // row. `passes` is memory of passes_bytes() that lasts from pass 0 to the last.
    void pass(const ProposalCall& call, std::int32_t step,
              std::span<const CyclicKVCacheLayerView> ring, const Tensor& inputs, void* passes,
              WorkspaceArena& work, cudaStream_t stream) const;

    [[nodiscard]] static std::size_t passes_bytes(const Config& config, std::int32_t batch,
                                                  std::int32_t drafts);
    // Workspace of materialize() over calls of up to `width` columns in `batch` rows.
    [[nodiscard]] static std::size_t context_workspace_bytes(const Config& config,
                                                             const Operands& operands,
                                                             std::int32_t width,
                                                             std::int32_t batch);
    // Workspace of pass() over `batch` rows beside `head_bytes`, the head's own at that many
    // columns.
    [[nodiscard]] static std::size_t
    pass_workspace_bytes(const Config& config, const Operands& operands, std::uint32_t max_context,
                         std::int32_t batch, std::int32_t drafts, std::size_t head_bytes);

    [[nodiscard]] const Config& config() const noexcept { return config_; }

private:
    const Config& config_;
    Operands p_;
    Target target_;
    std::int32_t max_batch_ = 0, max_drafts_ = 0;
};

} // namespace ninfer::models::eagle3
