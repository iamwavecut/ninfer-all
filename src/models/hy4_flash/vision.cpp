#include "models/hy4_flash/vision.h"

#include "core/device_launch.h"
#include "core/qtype.h"
#include "core/weight_view.h"
#include "models/hy4_flash/vision_kernels.h"
#include "models/tower_matrix.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/softmax_attention.h"
#include "ninfer/ops/weight_input.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace ninfer::models::hy4_flash {
namespace {

namespace vk = vision_kernels;

constexpr std::size_t kAlign = 256;

std::size_t round_up(std::size_t value) { return (value + kAlign - 1) / kAlign * kAlign; }

const float* fp32(const Model& model, WeightId id, std::int64_t count) {
    const Tensor tensor = weight_tensor(model.weight(id).view, {std::int32_t(count)});
    if (tensor.dtype != DType::FP32) {
        throw std::invalid_argument(model.weight(id).name + " must be stored as fp32");
    }
    return static_cast<const float*>(tensor.data);
}

void check_blas(cublasStatus_t status, const char* what) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string("Hy4-Flash vision: ") + what + " failed (" +
                                 std::to_string(int(status)) + ")");
    }
}

// Every row attends all n rows (the image's patches): the Q, K and V of a row lie side by side in
// its 3 * hidden values, read in place, 16 heads of 72.
void attention(__nv_bfloat16* qkv, int n, int h, __nv_bfloat16* attended, cudaStream_t stream) {
    constexpr int d = 72, heads = 16;
    const auto part = [&](int i) {
        Tensor t(qkv + std::size_t(i) * h, DType::BF16, {d, heads, n});
        t.nb[2] = std::int64_t(3) * h * std::int64_t(sizeof(__nv_bfloat16));
        return t;
    };
    Tensor out(attended, DType::BF16, {d, heads, n});
    ops::packed_softmax_attention(part(0), part(1), part(2), {d, heads, heads},
                                  0.11785113019775792f, n, out, stream);
}

// The scratch of one encode, as encode() allocates it: the residual and a block's input, then the
// largest of its phases (each in its own scope). With pinned matrices the blocks' phases have two
// slots of `slot` bytes beside them, and the others their own matrices.
std::size_t scratch_bytes(const VisionConfig& c, std::size_t n, std::size_t slot, std::size_t patch_bytes,
                          std::size_t up_bytes, std::size_t out_bytes) {
    const std::size_t h = c.hidden_size, w = c.intermediate_size, big = c.projection_dim;
    const std::size_t merged = c.merged_features(), cells = n / (c.spatial_merge * c.spatial_merge);
    const std::size_t rows = std::min<std::size_t>(n, VisionTower::kRows);
    const std::size_t embed = round_up(n * h * 4) + round_up(patch_bytes);
    const std::size_t attention =
        round_up(rows * 3 * h * 4) + round_up(n * 3 * h * 2) + round_up(n * h * 2);
    const std::size_t mlp       = round_up(rows * w * 4) + round_up(rows * w * 2);
    const std::size_t projector = round_up(cells * merged * 2) + round_up(cells * merged * 4) +
                                  round_up(cells * merged * 2) + round_up(cells * big * 4) +
                                  round_up(up_bytes) + round_up(out_bytes);
    return round_up(n * h * 4) + round_up(n * h * 2) +
           std::max({embed, 2 * round_up(slot) + std::max(attention, mlp), projector});
}

} // namespace

VisionTower::VisionTower(const Model& model, std::uint32_t max_patches)
    : max_patches_(max_patches), streamed_(model.vision_placement() == VisionPlacement::Pinned) {
    if (!model.vision() || !model.vision_config()) {
        throw std::invalid_argument("Hy4-Flash vision: the model holds no vision tower");
    }
    if (max_patches == 0) { throw std::invalid_argument("Hy4-Flash vision: no patch capacity"); }
    config_                = *model.vision_config();
    const VisionWeights& w = *model.vision();
    const int h = int(config_.hidden_size), big = int(config_.projection_dim);
    const int merged = int(config_.merged_features()), width = int(config_.intermediate_size);
    const auto matrix = [&](WeightId id, int n, int k) {
        const Weight weight = ops::prepare_linear_weight(model.input(id)).weight;
        if ((weight.qtype != QType::BF16 && !is_stq(weight.qtype)) || weight.n != n || weight.k != k) {
            throw std::invalid_argument(model.weight(id).name +
                                        ": the tower runs BF16 or STQ matrices of its geometry");
        }
        return weight;
    };
    patch_embedding_    = matrix(w.patch_embedding, h, int(config_.patch_features()));
    patch_bias_         = fp32(model, w.patch_bias, h);
    positions_          = fp32(model, w.position_embedding,
                               std::int64_t(config_.position_grid) * config_.position_grid * h);
    projector_norm_     = fp32(model, w.projector_norm, h);
    projector_up_       = matrix(w.projector_up, merged, merged);
    projector_up_bias_  = fp32(model, w.projector_up_bias, merged);
    projector_out_      = matrix(w.projector_out, big, merged);
    projector_out_bias_ = fp32(model, w.projector_out_bias, big);
    image_newline_      = fp32(model, w.image_newline, big);
    for (const VisionLayerWeights& lw : w.layers) {
        Layer layer;
        layer.attention_norm      = fp32(model, lw.attention_norm, h);
        layer.attention_norm_bias = fp32(model, lw.attention_norm_bias, h);
        layer.qkv                 = matrix(lw.qkv, 3 * h, h);
        layer.qkv_bias            = fp32(model, lw.qkv_bias, 3 * h);
        layer.output              = matrix(lw.output, h, h);
        layer.output_bias         = fp32(model, lw.output_bias, h);
        layer.mlp_norm            = fp32(model, lw.mlp_norm, h);
        layer.mlp_norm_bias       = fp32(model, lw.mlp_norm_bias, h);
        layer.up                  = matrix(lw.up, width, h);
        layer.up_bias             = fp32(model, lw.up_bias, width);
        layer.down                = matrix(lw.down, h, width);
        layer.down_bias           = fp32(model, lw.down_bias, h);
        layers_.push_back(layer);
    }
    if (streamed_) {
        // A later block can use more bits per row even when all shapes match.
        for (const Layer& layer : layers_) {
            std::size_t bytes = 0;
            for (const Weight* m : {&layer.qkv, &layer.output, &layer.up, &layer.down}) {
                bytes += round_up(staged_bytes(*m));
            }
            slot_bytes_ = std::max(slot_bytes_, bytes);
        }
        for (int i = 0; i < 2; ++i) {
            CUDA_CHECK(cudaEventCreateWithFlags(&copied_[i], cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&used_[i], cudaEventDisableTiming));
        }
        CUDA_CHECK(cudaStreamCreateWithFlags(&copy_stream_, cudaStreamNonBlocking));
    }
    check_blas(cublasCreate(&blas_), "cublasCreate");
}

VisionTower::~VisionTower() {
    for (int i = 0; i < 2; ++i) {
        if (copied_[i] != nullptr) { cudaEventDestroy(copied_[i]); }
        if (used_[i] != nullptr) { cudaEventDestroy(used_[i]); }
    }
    if (copy_stream_ != nullptr) { cudaStreamDestroy(copy_stream_); }
    if (blas_ != nullptr) { cublasDestroy(blas_); }
}

std::size_t VisionTower::workspace_bytes() const {
    const std::size_t cells = max_patches_ / (config_.spatial_merge * config_.spatial_merge);
    const auto bytes = [&](const Weight& w) { return streamed_ ? staged_bytes(w) : 0; };
    const auto scratch = scratch_bytes(config_, max_patches_, slot_bytes_, bytes(patch_embedding_),
                                       bytes(projector_up_), bytes(projector_out_));
    auto product = std::max({stq_product_bytes(patch_embedding_, max_patches_),
                             stq_product_bytes(projector_up_, cells),
                             stq_product_bytes(projector_out_, cells)});
    const auto rows = std::min<std::size_t>(max_patches_, kRows);
    for (const Layer& layer : layers_) {
        for (const Weight* m : {&layer.qkv, &layer.output, &layer.up, &layer.down}) {
            product = std::max(product, stq_product_bytes(*m, rows));
        }
    }
    return scratch + round_up(product) + (std::size_t(1) << 20);
}

VisionTower::Layer VisionTower::staged(std::size_t i, void* slot) const {
    Layer layer  = layers_[i];
    auto* cursor = static_cast<std::byte*>(slot);
    for (Weight* m : {&layer.qkv, &layer.output, &layer.up, &layer.down}) {
        *m = models::staged(*m, cursor);
        cursor += round_up(staged_bytes(*m));
    }
    return layer;
}

void VisionTower::upload(std::size_t i, int slot, void* memory) const {
    // The slot's last user must be done with it; its next user waits for the upload.
    CUDA_CHECK(cudaStreamWaitEvent(copy_stream_, used_[slot]));
    const Layer &from = layers_[i], to = staged(i, memory);
    const Weight* src[] = {&from.qkv, &from.output, &from.up, &from.down};
    const Weight* dst[] = {&to.qkv, &to.output, &to.up, &to.down};
    for (int m = 0; m < 4; ++m) { stage(*src[m], const_cast<void*>(dst[m]->qdata), copy_stream_); }
    CUDA_CHECK(cudaEventRecord(copied_[slot], copy_stream_));
}

Weight VisionTower::fetch(const Weight& w, WorkspaceArena& workspace, cudaStream_t stream) const {
    if (!streamed_) { return w; }
    void* memory = workspace.alloc_bytes(staged_bytes(w)).data;
    stage(w, memory, stream);
    return models::staged(w, memory);
}

void VisionTower::gemm(const __nv_bfloat16* x, int tokens, const Weight& w, float* out,
                       WorkspaceArena& workspace, cudaStream_t stream) const {
    if (is_stq(w.qtype)) {
        stq_product(x, tokens, w, out, w.n, workspace, stream);
        return;
    }
    check_blas(cublasSetStream(blas_, stream), "cublasSetStream");
    const float alpha = 1.0f, beta = 0.0f;
    check_blas(cublasGemmEx(blas_, CUBLAS_OP_T, CUBLAS_OP_N, w.n, tokens, w.k, &alpha, w.qdata,
                            CUDA_R_16BF, w.k, x, CUDA_R_16BF, w.k, &beta, out, CUDA_R_32F, w.n,
                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
               "cublasGemmEx");
}

void VisionTower::encode(const __nv_bfloat16* patches, int grid_w, int grid_h, __nv_bfloat16* out,
                         WorkspaceArena& workspace, cudaStream_t stream) const {
    const int m = int(config_.spatial_merge);
    if (grid_w <= 0 || grid_h <= 0 || grid_w % m != 0 || grid_h % m != 0 ||
        std::uint64_t(grid_w) * std::uint64_t(grid_h) > max_patches_) {
        throw std::invalid_argument("Hy4-Flash vision: invalid image grid");
    }
    const int n = grid_w * grid_h, h = int(config_.hidden_size);
    const int width = int(config_.intermediate_size), big = int(config_.projection_dim);
    const int merged = int(config_.merged_features());
    const int rows = grid_h / m, columns = grid_w / m, cells = rows * columns;
    const float eps = config_.layer_norm_eps;
    auto scope      = workspace.scope();
    const auto bf16 = [&](std::size_t count) {
        return static_cast<__nv_bfloat16*>(workspace.alloc_bytes(count * 2).data);
    };
    const auto f32 = [&](std::size_t count) {
        return static_cast<float*>(workspace.alloc_bytes(count * 4).data);
    };
    const int step   = std::min(n, kRows);
    const auto parts = [&](auto&& run) {
        for (int at = 0; at < n; at += step) { run(std::int64_t(at), std::min(step, n - at)); }
    };
    float* residual  = f32(std::size_t(n) * h);
    __nv_bfloat16* x = bf16(std::size_t(n) * h);
    {
        auto embed_scope = workspace.scope();
        float* projected = f32(std::size_t(n) * h);
        gemm(patches, n, fetch(patch_embedding_, workspace, stream), projected, workspace, stream);
        vk::embed(projected, patch_bias_, positions_, int(config_.position_grid), grid_w, grid_h, h,
                  residual, stream);
    }
    const auto block = [&](const Layer& layer) {
        vk::layer_norm(residual, n, h, layer.attention_norm, layer.attention_norm_bias, eps, x,
                       stream);
        {
            auto attention_scope = workspace.scope();
            float* wide          = f32(std::size_t(step) * 3 * h);
            __nv_bfloat16* qkv   = bf16(std::size_t(n) * 3 * h);
            parts([&](std::int64_t at, int count) {
                gemm(x + at * h, count, layer.qkv, wide, workspace, stream);
                vk::add_bias(wide, layer.qkv_bias, count, 3 * h, qkv + at * 3 * h, stream);
            });
            __nv_bfloat16* attended = bf16(std::size_t(n) * h);
            attention(qkv, n, h, attended, stream);
            parts([&](std::int64_t at, int count) {
                gemm(attended + at * h, count, layer.output, wide, workspace, stream);
                vk::accumulate(residual + at * h, wide, layer.output_bias, count, h, stream);
            });
        }
        vk::layer_norm(residual, n, h, layer.mlp_norm, layer.mlp_norm_bias, eps, x, stream);
        {
            auto mlp_scope     = workspace.scope();
            float* wide        = f32(std::size_t(step) * width);
            __nv_bfloat16* mid = bf16(std::size_t(step) * width);
            parts([&](std::int64_t at, int count) {
                gemm(x + at * h, count, layer.up, wide, workspace, stream);
                vk::gelu_tanh(wide, layer.up_bias, count, width, mid, stream);
                gemm(mid, count, layer.down, wide, workspace, stream);
                vk::accumulate(residual + at * h, wide, layer.down_bias, count, h, stream);
            });
        }
    };
    if (streamed_) {
        auto window_scope = workspace.scope();
        void* slots[2];
        for (int i = 0; i < 2; ++i) {
            slots[i] = workspace.alloc_bytes(slot_bytes_).data;
            // What ran in this memory before is done first.
            CUDA_CHECK(cudaEventRecord(used_[i], stream));
        }
        upload(0, 0, slots[0]);
        for (std::size_t li = 0; li < layers_.size(); ++li) {
            const int slot = int(li % 2);
            // The next block uploads while this one computes.
            if (li + 1 < layers_.size()) { upload(li + 1, 1 - slot, slots[1 - slot]); }
            CUDA_CHECK(cudaStreamWaitEvent(stream, copied_[slot]));
            block(staged(li, slots[slot]));
            CUDA_CHECK(cudaEventRecord(used_[slot], stream));
        }
    } else {
        for (const Layer& layer : layers_) { block(layer); }
    }
    vk::rms_norm(residual, n, h, projector_norm_, config_.rms_norm_eps, x, stream);
    __nv_bfloat16* merge = bf16(std::size_t(cells) * merged);
    vk::merge(x, grid_w, grid_h, h, m, merge, stream);
    float* up          = f32(std::size_t(cells) * merged);
    __nv_bfloat16* mid = bf16(std::size_t(cells) * merged);
    gemm(merge, cells, fetch(projector_up_, workspace, stream), up, workspace, stream);
    vk::gelu_erf(up, projector_up_bias_, cells, merged, mid, stream);
    float* projected = f32(std::size_t(cells) * big);
    gemm(mid, cells, fetch(projector_out_, workspace, stream), projected, workspace, stream);
    vk::span(projected, projector_out_bias_, image_newline_, rows, columns, big, out, stream);
}

} // namespace ninfer::models::hy4_flash
