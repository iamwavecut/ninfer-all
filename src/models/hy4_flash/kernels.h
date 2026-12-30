#pragma once

// Tencent Hy4-Flash (HYV4FlashForCausalLM) CUDA kernels: iHC hyper-connections, absorbed gated
// MLA with learnable sinks (sliding-window and sparse), compressed k-pool indexer, Engram
// (Q4_0/IQ4_NL/Q8_0 rows, lookup norm, kv bias, signed-sqrt gate + hc_scale), sigmoid+bias
// top-k routing, and clamped SwiGLU.

#include "core/expert_route_bias.h"
#include "core/qtype.h"
#include "core/weight.h"
#include "ops/linear/gguf/ggml_bridge.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace ninfer::models::hy4_flash::kernels {

// Reference Engram RMS epsilon (FP32 machine epsilon, matching llama.cpp HY_V4_FLASH_ENGRAM_EPS).
inline constexpr float kEngramEps = 1.1920929e-07F;

// FP32 matrix product: out[t][m] = sum_k w[m][k] * x[t][k].
void gemm_f32(int m, int n, int k, const float* w, const float* x, float* out, cudaStream_t stream);

// BF16 matrix products (row-major w[m][k], x[n][k] -> out[n][m]).
void gemm_bf16_f32(int m, int n, int k, const __nv_bfloat16* w, const __nv_bfloat16* x, float* out,
                   cudaStream_t stream);
void gemm_bf16_bf16(int m, int n, int k, const __nv_bfloat16* w, const __nv_bfloat16* x,
                    __nv_bfloat16* out, cudaStream_t stream);

// BF16 strided batched GEMM with FP32 output (row-major):
// out[h][t][n] = sum_k a[t][h][k] * b[h][n][k]
// (when a_token_stride == heads * k, b is [heads][n][k] row-major, out is [T][heads][n] row-major).
// `b_by_input`: b is [heads][k][n] instead. `b_head_stride`: the values from one head of b to the
// next, n * k if 0.
void batched_head_gemm_bf16_f32(int tokens, int heads, int n, int k, const __nv_bfloat16* a,
                                int a_head_stride, int a_token_stride, const __nv_bfloat16* b,
                                float* out, int out_head_stride, int out_token_stride,
                                cudaStream_t stream, bool b_by_input = false,
                                std::int64_t b_head_stride = 0);
// h[t * stride + i] = rows[t][i]: `count` image rows as FP32 embeddings, `stride` values apart.
void place_rows(const __nv_bfloat16* rows, int count, int hidden, float* h, std::int64_t stride,
                cudaStream_t stream);
// h[t][s] = h[t][0] for s = 1..streams-1.
void expand_streams(float* h, int tokens, int streams, int hidden, cudaStream_t stream);

// iHC mix + split:
//   m = (fn . flatten(h[t])) * rsqrt(mean(h[t]^2) + rms_eps)
//   pre[t][s]  = sigmoid(m[s] * scale[0] + base[s]) + hc_eps
//   post[t][s] = hc_mag * sigmoid(m[S + s] * scale[1] + base[S + s]) + hc_eps
struct IhcMixArgs {
    const float* h     = nullptr; // [T][S][H]
    const float* fn    = nullptr; // [2*S][S*H]
    float* scratch     = nullptr; // ihc_mix_scratch_floats(T, S)
    int tokens = 0, streams = 4, hidden = 0;
    const float* scale = nullptr; // [2]
    const float* base  = nullptr; // [2*S]
    float rms_eps = 1e-5F, hc_eps = 1e-6F, hc_mag = 2.0F;
    float* pre  = nullptr; // [T][S]
    float* post = nullptr; // [T][S]
};
[[nodiscard]] std::size_t ihc_mix_scratch_floats(int tokens, int streams);
void ihc_mix_split(const IhcMixArgs& args, cudaStream_t stream);

// Output head iHC collapse + final RMSNorm -> BF16 [T][H] (and optional FP32).
void ihc_head_norm(const float* h, const float* fn, const float* scale, const float* base,
                   const float* output_norm, float* scratch, int tokens, int streams, int hidden,
                   float rms_eps, float hc_eps, __nv_bfloat16* out, float* out_f32,
                   cudaStream_t stream);

// y = sum_s pre[t][s] * h[t][s]; out[t] = rms_norm(y, rms_eps) * w (BF16, optional FP32, optional
// f16-sum guard_scale).
void ihc_pre_norm(const float* h, const float* pre, const float* w, int tokens, int streams,
                  int hidden, float rms_eps, __nv_bfloat16* out, float* out_f32,
                  cudaStream_t stream, float* guard_scale = nullptr);

// Identity-comb iHC residual update: h[t][s][i] += post[t][s] * y[t][i].
void ihc_post(float* h, const float* y, const float* post, int tokens, int streams, int hidden,
              cudaStream_t stream);

// Row-wise RMSNorm: out[t] = rms_norm(x[t], eps) * w (rows of width `n`, `x_stride` apart).
void rms_rows(const float* x, std::int64_t x_stride, int n, int tokens, const float* w, float eps,
              __nv_bfloat16* out, float* out_f32, cudaStream_t stream);

// The rotary positions of a call's rows where a sequence may hold images (ImagePositions): I32
// [6][stride], each row's time, height and width, then those of its index pool's first token.
// Frequency pair p below kImageRopePairs turns by the axis p % 3, the pairs behind by time
// (interleaved M-RoPE, sections 12, 10 and 10). Without values every pair turns by the row's
// position. The cache slots, windows and pools go by the position either way.
inline constexpr int kImageRopePairs = 30;
inline constexpr int kRopeAxisRows   = 6;
struct RopeAxes {
    const std::int32_t* values = nullptr;
    int stride                 = 0;
};

// Adjacent-pair RoPE on the last `rope_dim` elements of [T][heads][dim].
void rotate_heads_f32(float* x, int tokens, int heads, int dim, int rope_dim,
                      const std::int32_t* positions, const float* freq, cudaStream_t stream,
                      RopeAxes axes = {});

// Split q [T][heads][qk_nope + qk_rope] FP32 into q_nope [T][heads][qk_nope] BF16 and rotated
// q_pe [T][heads][qk_rope] FP32.
void split_rotate_q(const float* q, int tokens, int heads, int qk_nope, int qk_rope,
                    const std::int32_t* positions, const float* freq, __nv_bfloat16* q_nope_bf16,
                    float* q_pe_out, cudaStream_t stream, RopeAxes axes = {});

// Assemble absorbed Q [T][heads][kv_lora + qk_rope] F16 from q_abs [T][heads][kv_lora] FP32 and
// q_pe [T][heads][qk_rope] FP32.
void pack_absorbed_q(const float* q_abs, const float* q_pe, int tokens, int heads, int kv_lora,
                     int qk_rope, __half* out_q, cudaStream_t stream);

// KV latent post: rms_norm(kv_pe[:, :kv_lora], eps) * kv_norm + rotate(kv_pe[:, kv_lora:], pos)
// written as F16 [kv_lora + qk_rope] into cache[seq][slot] (slot = pos % ring if ring > 0 else
// pos). With `basis` the normed latent is stored in that basis, where the rows of STQ key and value
// matrices lie. The turn is orthogonal, so the attention's products of two such vectors are the
// same.
struct MlaKvPostArgs {
    const float* kv_pe = nullptr; // [T][kv_lora + qk_rope]
    int tokens = 0, kv_lora = 512, qk_rope = 64;
    const float* kv_norm          = nullptr; // [kv_lora]
    float rms_eps                 = 1e-5F;
    const std::int32_t* positions = nullptr;
    const std::int32_t* slots     = nullptr; // optional override (e.g. verification)
    const float* freq             = nullptr; // [qk_rope / 2]
    __half* cache                 = nullptr;
    std::int64_t seq_stride       = 0;       // elements (__half) between sequences
    const std::int32_t* sequences = nullptr; // null -> single `sequence`
    int sequence = 0, ring = 0;              // ring == 0 -> direct index by pos/slot
    RpbhInput basis;                         // of kv_lora values; empty: as they are
    RopeAxes axes;
};
void mla_kv_post(const MlaKvPostArgs& args, cudaStream_t stream);

// Compressed k-pool indexer update:
// Writes iv/ig [T][index_dim] into per-sequence tail [kpool][2*index_dim] (F32); for every token
// whose position completes a pool (pos % kpool == kpool - 1), pools the kpool members using
// softmax(pg + ape) * pv, RMS-norms with comp_norm, rotates trailing rope_dim at pool start pos,
// and writes F16 [index_dim] into pool_cache[seq][pos / kpool].
struct IndexerPoolArgs {
    const float* iv               = nullptr; // [T][index_dim]
    const float* ig               = nullptr; // [T][index_dim]
    int tokens = 0, index_dim = 128, rope_dim = 64, kpool = 4, tail_ring = 4;
    const std::int32_t* positions = nullptr;
    const std::int32_t* sequences = nullptr;
    int sequence                  = 0;
    const float* comp_ape         = nullptr; // [kpool][index_dim]
    const float* comp_norm        = nullptr; // [index_dim]
    float rms_eps                 = 1e-5F;
    const float* freq             = nullptr; // [rope_dim / 2]
    float* tail_iv                = nullptr; // [S][tail_ring][index_dim]
    float* tail_ig                = nullptr; // [S][tail_ring][index_dim]
    std::int64_t tail_seq_stride  = 0;       // floats between sequences
    __half* pool_cache            = nullptr; // [S][max_pools][index_dim]
    std::int64_t pool_seq_stride  = 0;       // __half between sequences
    RopeAxes axes;
};
void indexer_pool_update(const IndexerPoolArgs& args, cudaStream_t stream);

// Score complete pools g < positions[t] / kpool:
//   scores[t][g] = sum_h relu(iq[t][h] . pool_cache[seq][g]) * weights[t][h] * weight_scale
struct IndexerScoreArgs {
    const float* iq               = nullptr; // [T][index_heads][index_dim]
    const float* weights          = nullptr; // [T][index_heads]
    float weight_scale            = 1.0F;
    int tokens = 0, index_heads = 16, index_dim = 128, kpool = 4, width = 0;
    const std::int32_t* positions = nullptr;
    const std::int32_t* sequences = nullptr;
    int sequence                  = 0;
    const __half* pool_cache      = nullptr;
    std::int64_t pool_seq_stride  = 0;
    float* scores                 = nullptr; // [T][width]
};
void indexer_scores(const IndexerScoreArgs& args, cudaStream_t stream);

// The same scores of a prompt's run, one sequence at positions first_position + t, as FP32 matrix
// products over tiles of tokens and pools; the rows of the tokens before `first_token`, whose
// attention reads every key, stay as they are.
[[nodiscard]] std::size_t indexer_prompt_scores_bytes(int index_heads, int index_dim);
void indexer_prompt_scores(const IndexerScoreArgs& args, int first_position, int first_token,
                           void* workspace, std::size_t workspace_bytes, cudaStream_t stream);

// Select top `n_top_pool` pools from scores[t][0 .. group), expand each pool g to kpool positions
// (sorted ascending), and append tail positions [group*kpool .. pos] when select_tail is true.
// Writes out_pos[t][0..top_k-1] and out_count[t]. When group <= n_top_pool, sets out_count[t] = 0
// to signal dense attention over [0 .. pos].
void indexer_select_pools(const float* scores, int width, int tokens, const std::int32_t* positions,
                          int kpool, int top_k, bool select_tail, std::int32_t* out_pos,
                          std::int32_t* out_count, cudaStream_t stream);

// Unified absorbed MLA attention over F16 KV latent [kv_lora + qk_rope] (1 KV head, V = first
// kv_lora elements), learnable sink per head, scale = 1 / sqrt(qk_dim).
// - Sliding-window mode (`window_size > 0`): attends over [max(0, pos - window_size + 1), pos]
//   indexed modulo `ring`.
// - Sparse mode (`window_size == 0`): if `vis_count[t] > 0`, attends over `vis_pos[t][0..count-1]`;
//   otherwise attends densely over [0 .. pos].
// - With `block`, the rows of a draft model behind those of the sparse mode: token t also reads the
//   rows t - t % block_rows .. t of `block`. Its cached keys are those its sequence chose:
//   vis_count[seq * selection_stride] of them at vis_pos + seq * selection_stride, or [0 .. pos].
struct MlaAttentionArgs {
    const __half* q               = nullptr; // [T][heads][kv_lora + qk_rope]
    int tokens = 0, heads = 32, kv_lora = 512, qk_rope = 64;
    const std::int32_t* positions = nullptr;
    const std::int32_t* sequences = nullptr;
    int sequence                  = 0;
    const __half* cache           = nullptr; // [S][slots][kv_lora + qk_rope]
    std::int64_t cache_seq_stride = 0;       // __half elements
    int ring                      = 0;       // >0 for SWA ring
    int window_size               = 0;       // >0 for SWA
    const std::int32_t* vis_pos   = nullptr; // [T][top_k] for sparse
    const std::int32_t* vis_count = nullptr; // [T] for sparse (0 => dense 0..pos)
    int top_k                     = 0;
    const float* sinks            = nullptr; // [heads]
    float scale                   = 0.0625F; // 1 / sqrt(256)
    int splits                    = 1;
    float* partial                = nullptr; // mla_attention_workspace_floats
    __nv_bfloat16* out            = nullptr; // [T][heads][kv_lora]
    const __half* block           = nullptr; // [T][kv_lora + qk_rope]
    int block_rows                = 0;
    std::int64_t selection_stride = 0;
};
[[nodiscard]] std::size_t mla_attention_workspace_floats(int tokens, int heads, int kv_lora,
                                                         int splits);
void mla_attention(const MlaAttentionArgs& args, cudaStream_t stream);

// The same attention of a prompt's run of tokens, one sequence at positions first_position + t, as
// matrix products over groups of tokens: a group's queries against the keys its tokens see, the
// softmax with FP16 weights, and the weighted values. Every head reads the same latent rows, so a
// group of a sliding window's or a dense prefix's tokens shares one run of keys, and a token of the
// sparse mode its selected rows, gathered. Weights are held at 2^15 their value, so that FP16
// keeps those down to 2^-39.
struct MlaPromptArgs {
    const __half* q = nullptr; // [T][heads][kv_lora + qk_rope]
    int tokens = 0, heads = 32, kv_lora = 512, qk_rope = 64;
    int first_position          = 0;
    const __half* cache         = nullptr; // the sequence's [slots][kv_lora + qk_rope]
    int ring                    = 0;       // > 0: a ring of so many slots, at least
                                           // window_size - 1 + tokens
    int window_size             = 0;       // > 0: a sliding window
    int dense_below             = 0;       // sparse mode: positions below it see every key
    const std::int32_t *vis_pos = nullptr, *vis_count = nullptr; // as in MlaAttentionArgs
    int top_k          = 0;
    const float* sinks = nullptr; // [heads]
    float scale        = 0.0625F;
    __nv_bfloat16* out = nullptr; // [T][heads][kv_lora]
};

// The workspace of any mla_prompt_attention() call of up to these sizes.
[[nodiscard]] std::size_t mla_prompt_attention_bytes(int heads, int kv_lora, int qk_rope, int keys);
void mla_prompt_attention(const MlaPromptArgs& args, void* workspace, std::size_t workspace_bytes,
                          cudaStream_t stream);

// out[t][i] = bf16(attn[t][i] * sigmoid(gate[t][i])).
void mla_gate_mul(const float* attn, const float* gate, int tokens, int width, __nv_bfloat16* out,
                  cudaStream_t stream);

// RMS-norm each decoded Engram table row (FP32 [T][n_cols][head_dim], eps = kEngramEps), multiply
// by lookup_norm[col][d] and valid[t], store BF16 [T][n_cols * head_dim].
void engram_norm(const float* rows, int tokens, int n_cols, int head_dim, const float* lookup_norm,
                 const std::uint8_t* valid, __nv_bfloat16* out, cudaStream_t stream);

// Apply Engram delta in place to residual streams h[T][S][H]:
//   kv_full = kv + kv_b  ([T][S+1][H]), key = kv_full[:S], value = kv_full[S]
//   dot = sum_d(rms(h[s]) * rms(key[s]) * gate_w[s]) / sqrt(H)
//   g   = sigmoid(copysign(sqrt(max(|dot|, 1e-6)), dot))
//   h[s] += (rms(value) * pre_gamma) * (g + hc_scale[s]) * valid[t]
struct EngramApplyArgs {
    float* h                 = nullptr; // [T][S][H]
    const float* kv          = nullptr; // [T][(S+1)*H]
    const float* kv_b        = nullptr; // [(S+1)*H]
    const float* gate_w      = nullptr; // [S*H]
    const float* pre_gamma   = nullptr; // [H]
    const float* hc_scale    = nullptr; // [S*H]
    const std::uint8_t* valid = nullptr; // [T], null => all valid
    int tokens = 0, streams = 4, hidden = 0;
};
void engram_apply(const EngramApplyArgs& args, cudaStream_t stream);

// The most experts a router ranks and gives a token.
inline constexpr int kMaxRoutedExperts = 1024, kMaxExpertsPerToken = 32;

// Sigmoid + optional bias top-k routing: scores = sigmoid(logits), pick top_k by scores + bias
// (+ held.bias when device-held), weights = scores[picked] / max(sum, 1e-20) * scale.
void route_sigmoid_bias(const float* logits, const float* bias, int tokens, int experts, int top_k,
                        float scale, std::int32_t* ids, float* weights, cudaStream_t stream,
                        const ExpertRouteBias& held = {});

// Unclamped SwiGLU (dense layer 0 & shared expert): out = bf16(silu(gate) * up).
void swiglu(const float* gate, const float* up, int rows, int width, __nv_bfloat16* out,
            cudaStream_t stream);

// Clamped SwiGLU (routed experts): out = bf16(silu(min(g, limit)) * clamp(u, -limit, limit)). With
// `split`, x holds the gate rows of every pair and then their up rows, [pairs][width] each
// (x_stride = width).
void clamped_swiglu(const float* x, std::int64_t x_stride, int rows, int width, float limit,
                    const float* scale, int per_token, __nv_bfloat16* out, std::int64_t out_stride,
                    cudaStream_t stream, bool split = false);

void clamped_swiglu_matrix(const float* x, int pairs, int width, float limit, const float* scale,
                           int per_token, const ops::gguf::MoeMatrixActivation& plan,
                           const ops::gguf::MoeRouting& routing, void* out, cudaStream_t stream,
                           bool split = false);

// y[t] = sum_k weights[t*top_k+k] * rows[t*top_k+k] (or from 2^-32 fixed-point sums).
void moe_combine_replace(float* y, int tokens, int width, const float* rows, const float* weights,
                         int top_k, const unsigned long long* fixed, cudaStream_t stream);

void add_fixed(unsigned long long* sums, const void* products, const std::int32_t* flag,
               std::int64_t n, cudaStream_t stream);

// dst[i] += src[i] for FP32 arrays.
void add_f32(float* dst, const float* src, std::int64_t n, cudaStream_t stream);

// F16-sum activation guard & unscale (matches deepseek_v41).
inline constexpr float kF16SumLimit = 16384.0F;
__host__ __device__ inline int f16_sum_exponent(float largest) {
    if (!(largest > kF16SumLimit) || !(largest <= 3.40282347e38F)) { return 0; }
    int k = 0;
    frexpf(largest / kF16SumLimit, &k);
    return k;
}
void guard_columns(__nv_bfloat16* x, int rows, int columns, float* scale, cudaStream_t stream);
void unscale_columns(float* out, std::int64_t out_stride, int out_rows, int columns,
                     const float* scale, cudaStream_t stream);
void f32_to_bf16(const float* in, __nv_bfloat16* out, std::int64_t n, cudaStream_t stream);

// The draft model's own steps (executor.cpp, draft_pass).
// out[t] = [rms_norm(a[t], eps) * wa, rms_norm(b[t], eps) * wb], rows of `width` values each.
void norm_pairs(const float* a, std::int64_t a_stride, const float* wa, const float* b,
                const float* wb, int rows, int width, float eps, __nv_bfloat16* out,
                cudaStream_t stream);
// h[t * block_rows + r] += gates[r] * rows[t] for r < gated, rows of `width` values.
void add_gated_rows(float* h, const float* rows, const float* gates, int gated, int block_rows,
                    int count, int width, cudaStream_t stream);
// low[t] = bf16(raw[t] * scale) and confidence[t] = sigmoid(weight . [hidden[t], raw[t] * scale] +
// bias), `hidden_stride` values between the hidden rows.
struct DraftConfidenceArgs {
    const float* hidden = nullptr;
    std::int64_t hidden_stride = 0;
    const float* raw           = nullptr; // [rows][rank]
    const float* scale         = nullptr; // one value
    const float* weight        = nullptr; // [width + rank]
    const float* bias          = nullptr;
    int rows = 0, width = 0, rank = 0;
    __nv_bfloat16* low = nullptr; // [rows][rank]
    float* confidence  = nullptr; // [rows]
};
void draft_confidence(const DraftConfidenceArgs& args, cudaStream_t stream);
// logits[t][v] += base[t * base_stride + v], rows of `width` values.
void add_base_logits(float* logits, const __nv_bfloat16* base, std::int64_t base_stride, int rows,
                     int width, cudaStream_t stream);

} // namespace ninfer::models::hy4_flash::kernels
