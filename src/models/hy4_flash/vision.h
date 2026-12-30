#pragma once

// Hy4-Flash's vision tower on the device: an image's patches in, its prompt rows out. The patch
// projection adds its bias and the learned positions resampled to the image's grid; every block
// adds to an FP32 residual the attention of its LayerNormed input (the fused QKV projection with
// bias, softmax attention with scale 1/sqrt(72) over the image's patches without positions, the
// output projection with bias) and its tanh-GELU MLP. The projector RMS-norms the patches, merges
// 2 x 2 of them and maps each cell through an erf-GELU MLP into the text model's width. Matrices
// use BF16 products or STQ tiles with rotated INT8 inputs. Both write FP32 results.
// Wide products process up to kRows patches at a time.
//
// The rows: each row of cells, then the learned newline row, rounded to BF16. The image's start and
// end markers are the prompt's own tokens.
//
// The matrices are resident on the device, or (VisionPlacement::Pinned) stay in pinned host memory:
// the blocks' pass through two slots of the encode's workspace, a block's uploading on a copy
// stream while the block before it computes, and the patch projection's and projector's are copied
// into the workspace for their phase. The same products run on the same values, so the rows are the
// same.

#include "core/arena.h"
#include "core/weight.h"
#include "models/hy4_flash/model.h"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ninfer::models::hy4_flash {

class VisionTower {
public:
    // The rows of one widening product.
    static constexpr int kRows = 2048;

    // `max_patches`: the most patches one image may have, which sizes the scratch.
    VisionTower(const Model& model, std::uint32_t max_patches);
    ~VisionTower();
    VisionTower(const VisionTower&)            = delete;
    VisionTower& operator=(const VisionTower&) = delete;

    [[nodiscard]] const VisionConfig& config() const noexcept { return config_; }

    [[nodiscard]] std::uint32_t max_patches() const noexcept { return max_patches_; }

    [[nodiscard]] bool streamed() const noexcept { return streamed_; }

    // Scratch one encode() of up to max_patches patches takes from its workspace.
    [[nodiscard]] std::size_t workspace_bytes() const;

    // The patches (BF16 [grid_h * grid_w][patch features] on the device, a grid of whole cells) to
    // the image's rows, BF16 [span_tokens(rows of cells, columns of cells)][projection_dim] in
    // `out` on the device. The tower has read its input before it writes the rows, so both may
    // share a buffer.
    void encode(const __nv_bfloat16* patches, int grid_w, int grid_h, __nv_bfloat16* out,
                WorkspaceArena& workspace, cudaStream_t stream) const;

private:
    struct Layer {
        Weight qkv, output, up, down;
        const float *attention_norm = nullptr, *attention_norm_bias = nullptr, *qkv_bias = nullptr,
                    *output_bias = nullptr, *mlp_norm = nullptr, *mlp_norm_bias = nullptr,
                    *up_bias = nullptr, *down_bias = nullptr;
    };

    // out[t][j] = sum_k w[j][k] x[t][k] (FP32) for the w.n rows of w.
    void gemm(const __nv_bfloat16* x, int tokens, const Weight& w, float* out,
              WorkspaceArena& workspace, cudaStream_t stream) const;
    // Layer i with its matrices in `slot`, and their copy there on the copy stream.
    [[nodiscard]] Layer staged(std::size_t i, void* slot) const;
    void upload(std::size_t i, int slot, void* memory) const;
    // `w` on the device: itself, or a copy in the workspace.
    [[nodiscard]] Weight fetch(const Weight& w, WorkspaceArena& workspace,
                               cudaStream_t stream) const;

    VisionConfig config_;
    std::uint32_t max_patches_ = 0;
    bool streamed_             = false;
    Weight patch_embedding_, projector_up_, projector_out_;
    const float *patch_bias_ = nullptr, *positions_ = nullptr, *projector_norm_ = nullptr,
                *projector_up_bias_ = nullptr, *projector_out_bias_ = nullptr,
                *image_newline_ = nullptr;
    std::vector<Layer> layers_;
    cublasHandle_t blas_ = nullptr;
    // Streamed: a block's matrices, their copy stream, and each slot's last upload and last use.
    std::size_t slot_bytes_   = 0;
    cudaStream_t copy_stream_ = nullptr;
    cudaEvent_t copied_[2]    = {nullptr, nullptr};
    cudaEvent_t used_[2]      = {nullptr, nullptr};
};

} // namespace ninfer::models::hy4_flash
