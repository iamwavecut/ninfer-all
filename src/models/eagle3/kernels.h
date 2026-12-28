#pragma once

// The EAGLE-3 drafter's own kernels (models/eagle3/drafter.h): the mix of the target's taps, the
// rows its heads store and read, their attention over a ring of context rows and the pass's own
// earlier rows, the next pass's input and the choice of its token. All arithmetic is FP32.

#include "core/cyclic_kv_cache.h"
#include "core/tensor.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::models::eagle3::kernels {

inline constexpr int kHeadDim = 128;

// Row `row` of the mix of a column's taps x_j [H]:
//   y = rms(sum_j fusion[row][j] * rms(x_j) * tap_norms[j]) * norms[row],  rms(v) = v /
//   sqrt(mean(v^2) + eps)
struct MixArgs {
    const __nv_bfloat16* features = nullptr; // [B][W][taps][H]
    const float* tap_norms        = nullptr; // [taps][H]
    const float* fusion           = nullptr; // [rows][taps][H]
    const float* norms            = nullptr; // [rows][H]
    int taps = 0, hidden = 0, row = 0;
    float eps = 0;
};

// Columns first .. first + columns of the features into out [columns][H].
void mix_columns(const MixArgs& a, int first, int columns, __nv_bfloat16* out, cudaStream_t stream);
// Of each batch row's last live column (counts[b] - 1; none for a row without one), times gate [H],
// into state [lanes[b]][H].
void mix_last(const MixArgs& a, const float* gate, const std::int32_t* counts,
              const std::int32_t* lanes, int width, int batch, float* state, cudaStream_t stream);

// Context rows into a ring: of each batch row's live columns, less those a later one overwrites,
// key k [B * W][kv][D] as rope(rms(k) * norm) at positions[b * W + i] and value v as it is.
void store_context(const __nv_bfloat16* k, const __nv_bfloat16* v, const __nv_bfloat16* norm,
                   float eps, float theta, const std::int32_t* positions,
                   const std::int32_t* counts, const std::int32_t* lanes, int width, int batch,
                   const CyclicKVCacheLayerView& ring, cudaStream_t stream);

// residual [B][H] = rows [B][H] + base + bias, with base the lane's state [lanes[b]][H], or, with
// `parent`, gate * rms(parent [B][H]) * norm. `parent` may be `residual`.
struct InputArgs {
    const __nv_bfloat16* rows   = nullptr;
    const float* bias           = nullptr;
    const float* state          = nullptr;
    const std::int32_t* lanes   = nullptr;
    const __nv_bfloat16* parent = nullptr;
    const float *gate = nullptr, *norm = nullptr;
    int hidden = 0, batch = 0;
    float eps = 0;
};

void pass_input(const InputArgs& a, __nv_bfloat16* residual, cudaStream_t stream);

// One pass of a layer's attention: q [B][heads][D], k and v [B][kv][D] in FP32 as projected. The
// queries become rope(rms(q) * query_norm) in place, the key and value row `step` of own_k and
// own_v [B][slots][kv][D], and out [B][heads][D] the attention over the ring's last positions
// before frontiers[b], as many as the ring holds, and the own rows 0 .. step.
struct AttentionArgs {
    float* q       = nullptr;
    const float *k = nullptr, *v = nullptr;
    const __nv_bfloat16 *query_norm = nullptr, *key_norm = nullptr;
    float *own_k = nullptr, *own_v = nullptr;
    const std::int32_t *frontiers = nullptr, *lanes = nullptr;
    CyclicKVCacheLayerView ring;
    float* partial     = nullptr; // attention_partial_floats()
    __nv_bfloat16* out = nullptr;
    int heads = 0, kv_heads = 0, batch = 0, slots = 0, step = 0;
    float eps = 0, theta = 0;
};

[[nodiscard]] std::size_t attention_partial_floats(int heads, int batch, std::uint32_t capacity,
                                                   int slots);
void attention(const AttentionArgs& a, cudaStream_t stream);

// The token of each row of the logits [B][stride] over its ids [0, domain): the largest one's, the
// lowest id on a tie, or with `drawn` [B] that row's. drafts[b * draft_stride] and tokens[b] take
// it, confidence[b * draft_stride] its probability under the softmax of cap * tanh(logit / cap), or
// of the logits when cap is 0. `scratch` holds pick_scratch_bytes(batch).
struct PickArgs {
    const float* logits = nullptr;
    std::int64_t stride = 0;
    int domain = 0, batch = 0, draft_stride = 0;
    float cap                 = 0;
    const std::int32_t* drawn = nullptr;
    std::int32_t *drafts = nullptr, *tokens = nullptr;
    float* confidence = nullptr;
    void* scratch     = nullptr;
};

[[nodiscard]] std::size_t pick_scratch_bytes(int batch);
void pick(const PickArgs& a, cudaStream_t stream);

} // namespace ninfer::models::eagle3::kernels
