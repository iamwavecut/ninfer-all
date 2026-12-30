#pragma once

// The text config of Tencent Hy4-Flash (HYV4FlashForCausalLM) as tools/convert/hy4_flash.py
// writes it into the artifact. The residual stream is hc_mult copies mixed by independent
// hyper-connections (iHC: identity combination, learned pre/post sigmoid gates + output head
// reduction). Each block's attention is gated MLA over one shared key/value latent (kv_lora_rank
// + qk_rope_head_dim) with a learned sink per head and sandwich RMS norms: sparse blocks use a
// compressed k-pool indexer (kpool=4, top_k=2048, tail pool always kept) and sliding-window
// blocks attend over the last sliding_window positions. Layer 0 is dense SwiGLU; layers 1..N-1
// are latent MoE (sigmoid + bias router, top-16 of 512 renormalized and scaled, routed down/up
// projections around 512 clamped-SwiGLU experts at latent width, beside one unclamped shared
// expert). Engram blocks add n-gram hash table rows into the four residual streams before
// attention.

#include "artifact/schema.h"
#include "core/qtype.h"

#include <cstdint>
#include <vector>

namespace ninfer::models::hy4_flash {

struct EngramHash {
    std::vector<std::uint32_t> layers;     // 0-based blocks with an Engram
    std::vector<std::uint64_t> layer_rows; // rows per Engram block
    std::uint64_t total_rows = 0;          // total rows of the shared table
    std::uint32_t ngram_size = 0, heads = 0, head_dim = 0;
    std::int32_t pad_id      = 0;          // compressed id of the pad token
    // [engram block][...]
    std::vector<std::vector<std::uint64_t>> multipliers;
    std::vector<std::vector<std::uint64_t>> primes;
    std::vector<std::vector<std::uint64_t>> offsets; // global row offsets into the shared table

    [[nodiscard]] bool enabled() const noexcept { return !layers.empty(); }
    [[nodiscard]] std::uint32_t columns() const noexcept {
        return ngram_size >= 2 ? (ngram_size - 1) * heads : 0;
    }
    [[nodiscard]] int index(std::uint32_t layer) const noexcept {
        for (std::size_t i = 0; i < layers.size(); ++i) {
            if (layers[i] == layer) { return int(i); }
        }
        return -1;
    }
};

struct TextConfig {
    std::uint32_t hidden_size             = 0;
    std::uint32_t vocab_size              = 0;
    std::uint32_t num_hidden_layers       = 0;
    std::uint32_t max_position_embeddings = 0;
    std::uint32_t intermediate_size       = 0;
    float rms_norm_eps                    = 0;

    // iHC hyper-connections.
    std::uint32_t hc_mult = 4;
    float hc_eps          = 1e-6F;
    float hc_magnitude    = 2.0F;

    // Gated MLA + hybrid sparse/SWA.
    std::uint32_t num_attention_heads     = 0;
    std::uint32_t swa_num_attention_heads = 0;
    std::uint32_t q_lora_rank             = 0;
    std::uint32_t kv_lora_rank            = 0;
    std::uint32_t qk_nope_head_dim        = 0;
    std::uint32_t qk_rope_head_dim        = 0;
    std::uint32_t v_head_dim              = 0;
    std::uint32_t sliding_window          = 0;
    float rope_theta                      = 1e7F;
    float rope_theta_swa                  = 1e4F;
    std::vector<bool> sliding_window_pattern;
    std::vector<std::uint32_t> head_counts;

    // Compressed k-pool indexer (sparse layers).
    std::uint32_t index_heads = 0;
    std::uint32_t index_dim   = 0;
    std::uint32_t index_topk  = 0;
    std::uint32_t index_kpool = 4;
    bool index_select_tail    = true;

    // Dense + Latent MoE.
    std::uint32_t dense_layers         = 1;
    std::uint32_t num_experts          = 0;
    std::uint32_t top_k_experts        = 0;
    std::uint32_t moe_intermediate     = 0;
    std::uint32_t shared_experts       = 1;
    std::uint32_t expert_latent_size   = 0;
    float routed_scaling_factor        = 1.0F;
    float swiglu_limit                 = 10.0F;

    EngramHash engram;

    [[nodiscard]] std::uint32_t qk_head_dim() const noexcept {
        return qk_nope_head_dim + qk_rope_head_dim;
    }
    [[nodiscard]] std::uint32_t kv_latent_dim() const noexcept {
        return kv_lora_rank + qk_rope_head_dim;
    }
    [[nodiscard]] std::uint32_t max_attention_heads() const noexcept {
        return num_attention_heads > swa_num_attention_heads ? num_attention_heads
                                                             : swa_num_attention_heads;
    }
    [[nodiscard]] std::uint32_t shared_intermediate() const noexcept {
        return moe_intermediate * shared_experts;
    }
    [[nodiscard]] bool is_swa(std::uint32_t layer) const noexcept {
        return sliding_window_pattern[layer];
    }
    [[nodiscard]] std::uint32_t heads(std::uint32_t layer) const noexcept {
        return head_counts[layer];
    }
    [[nodiscard]] bool is_dense(std::uint32_t layer) const noexcept {
        return layer < dense_layers;
    }
    [[nodiscard]] std::uint32_t moe_layer_count() const noexcept {
        return num_hidden_layers > dense_layers ? num_hidden_layers - dense_layers : 0;
    }
    [[nodiscard]] std::uint32_t sparse_layer_count() const noexcept {
        std::uint32_t count = 0;
        for (const bool swa : sliding_window_pattern) {
            if (!swa) { ++count; }
        }
        return count;
    }
};

[[nodiscard]] TextConfig parse_text_config(const artifact::Json& value);

// The rows of the draft model's block that the target's hidden state enters, and the most rows.
inline constexpr std::uint32_t kDfly2FusedRows = 3, kDfly2MaxDrafts = 7;

// The DFly2.1 draft model of Hy4.1-flash (the artifact's `dfly2` component,
// tools/convert/hy4_flash_dfly2.py). Each of its layers reads the latents that one sparse layer of
// the target has cached, at the positions that layer's indexer chose for the last token read.
struct Dfly2Config {
    std::vector<std::uint32_t> target_layers; // of each draft layer
    std::uint32_t drafts = 0;                 // of a round, the rows of the draft model's block
    std::int32_t mask_token               = 0;
    std::uint32_t intermediate_size       = 0;
    std::uint32_t correction_rank         = 0;
    std::uint32_t correction_intermediate = 0;
    float rms_norm_eps                    = 0;
};

[[nodiscard]] Dfly2Config parse_dfly2_config(const artifact::Json& value, const TextConfig& target);

// The vision tower of Hy4.1-flash (the `vision` component, tools/convert/hy4_flash_vision.py):
// pre-LayerNorm blocks without rotary positions over patch_size x patch_size patches, a learned
// position_grid x position_grid grid of positions, and a projector over cells of spatial_merge x
// spatial_merge patches.
struct VisionConfig {
    std::uint32_t num_hidden_layers = 0, hidden_size = 0, num_attention_heads = 0,
                  intermediate_size = 0, patch_size = 0, spatial_merge = 0, position_grid = 0,
                  projection_dim = 0;
    std::uint64_t min_pixels = 0, max_pixels = 0;
    float layer_norm_eps = 0, rms_norm_eps = 0;
    std::int32_t image_token_id = 0;

    [[nodiscard]] std::uint32_t head_dim() const noexcept {
        return hidden_size / num_attention_heads;
    }

    [[nodiscard]] std::uint32_t patch_features() const noexcept {
        return 3 * patch_size * patch_size;
    }
    [[nodiscard]] std::uint32_t merged_features() const noexcept {
        return hidden_size * spatial_merge * spatial_merge;
    }
    // An image's prompt positions: each row of cells and its newline row.
    [[nodiscard]] static std::uint32_t span_tokens(std::uint32_t rows,
                                                   std::uint32_t columns) noexcept {
        return rows * (columns + 1);
    }
};

[[nodiscard]] VisionConfig parse_vision_config(const artifact::Json& value, const TextConfig& text);

} // namespace ninfer::models::hy4_flash
