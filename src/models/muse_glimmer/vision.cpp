#include "models/muse_glimmer/vision.h"

#include "core/qtype.h"
#include "core/weight.h"
#include "core/weight_view.h"
#include "models/muse_glimmer/kernels.h"
#include "models/muse_glimmer/vision_kernels.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/linear_policy.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace ninfer::models::muse_glimmer {
namespace {

namespace vk = vision_kernels;

constexpr std::size_t kAlign = 256;
// The attention's scores and probabilities of a slice of query rows, every head at once.
constexpr std::size_t kAttentionBytes = std::size_t(128) << 20;
// Rows per product call of a block's projections and MLP: the FP32 products of a chunk stay small
// while each call still fills the device.
constexpr int kChunkRows = 4096;

std::size_t round_up(std::size_t value) { return (value + kAlign - 1) / kAlign * kAlign; }

const float* fp32(const Model& model, WeightId id, std::int32_t count) {
    const Tensor tensor = weight_tensor(model.weight(id).view, {count});
    if (tensor.dtype != DType::FP32) {
        throw std::invalid_argument(model.weight(id).name + " must be stored as fp32");
    }
    return static_cast<const float*>(tensor.data);
}

void check_blas(cublasStatus_t status, const char* what) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string("muse_glimmer vision: ") + what + " failed (" +
                                 std::to_string(int(status)) + ")");
    }
}

// A contiguous BF16 matrix [n][k] on the device as ops::linear takes it.
Weight bf16_weight(const void* data, int n, int k) {
    Weight w;
    w.payload       = data;
    w.payload_bytes = std::uint64_t(n) * std::uint64_t(k) * 2;
    w.qtype         = QType::BF16;
    w.shape[0] = w.padded_shape[0] = w.n = n;
    w.shape[1] = w.padded_shape[1] = w.k = k;
    w.ndim                               = 2;
    w.qdata                              = data;
    w.layout                             = QuantLayout::Contiguous;
    return w;
}

// Query rows per attention slice over `keys` keys.
int attention_rows(std::size_t keys, std::size_t heads) {
    return int(std::clamp<std::size_t>(kAttentionBytes / (heads * keys * 6), 1, keys));
}

// The rows of a grid_h x grid_w group in window order: the windows of window_h x window_w patches
// of the grid (padded to whole windows) one after another, row by row, the patches of each in
// raster order; `bounds` the first row of each window and, last, the row count.
struct WindowLayout {
    std::vector<std::int32_t> order;
    std::vector<int> bounds;
};

WindowLayout window_layout(int grid_h, int grid_w, int window_h, int window_w) {
    WindowLayout out;
    out.order.reserve(std::size_t(grid_h) * std::size_t(grid_w));
    for (int wy = 0; wy < grid_h; wy += window_h) {
        for (int wx = 0; wx < grid_w; wx += window_w) {
            out.bounds.push_back(int(out.order.size()));
            for (int y = wy; y < std::min(grid_h, wy + window_h); ++y) {
                for (int x = wx; x < std::min(grid_w, wx + window_w); ++x) {
                    out.order.push_back(y * grid_w + x);
                }
            }
        }
    }
    out.bounds.push_back(int(out.order.size()));
    return out;
}

} // namespace

VisionTower::VisionTower(const Model& model, std::uint32_t max_patches, bool nvfp4_a4)
    : max_patches_(max_patches) {
    if (!model.vision() || !model.vision_config()) {
        throw std::invalid_argument("muse_glimmer vision: the model holds no vision tower");
    }
    if (max_patches == 0) { throw std::invalid_argument("muse_glimmer vision: no patch capacity"); }
    config_                = *model.vision_config();
    const VisionWeights& w = *model.vision();
    if (config_.merge_size != 2 || config_.head_dim() % 4 != 0 ||
        config_.out_hidden_size != 4 * config_.hidden_size) {
        throw std::invalid_argument("muse_glimmer vision: the tower merges 2 x 2 cells of heads "
                                    "of a multiple of 4 values");
    }
    const int h = int(config_.hidden_size), inner = int(config_.intermediate_size);
    const int patch = int(3 * config_.patch_temporal * config_.patch_size * config_.patch_size);
    const auto bf16 = [&](WeightId id, int n, int k) {
        ops::SingleProjectionWeight p = ops::prepare_linear_weight(model.input(id));
        if (p.weight.qtype != QType::BF16 || p.weight.n != n || p.weight.k != k) {
            throw std::invalid_argument(model.weight(id).name + ": expected BF16 [" +
                                        std::to_string(n) + ", " + std::to_string(k) + "]");
        }
        p.policy = ops::LinearPolicy::A16Only;
        return p;
    };
    const auto mxfp8 = [&](WeightId id, int n, int k) {
        const BoundWeight& bound = model.weight(id);
        const WeightRegion region = contiguous_weight_region(bound.view);
        const WeightGeometry& g   = region.parent->geometry;
        if (g.format != QType::MXFP8 || g.layout != QuantLayout::RowSplit || g.shape.size() != 2 ||
            g.shape[1] != std::uint64_t(k) || g.padded_columns != std::uint64_t(k)) {
            throw std::invalid_argument(bound.name + ": expected an MXFP8 RowSplit matrix of " +
                                        std::to_string(k) + " columns");
        }
        const WeightRowPlanes planes = weight_row_planes(region);
        if (planes.row_count != std::uint64_t(n) || planes.codes == nullptr ||
            planes.scales == nullptr) {
            throw std::invalid_argument(bound.name + ": expected " + std::to_string(n) + " rows");
        }
        Mxfp8 m;
        m.codes     = reinterpret_cast<const std::uint8_t*>(planes.codes);
        m.scales    = reinterpret_cast<const std::uint8_t*>(planes.scales);
        m.code_row  = std::int64_t(planes.code_row_bytes);
        m.scale_row = std::int64_t(planes.scale_row_bytes);
        m.n         = n;
        m.k         = k;
        return m;
    };
    patch_embedding_ = bf16(w.patch_embedding, h, patch);
    adapter_fc1_     = bf16(w.adapter_fc1, int(config_.projector_hidden_size),
                            int(config_.out_hidden_size));
    adapter_fc2_     = bf16(w.adapter_fc2, int(config_.projector_hidden_size),
                            int(config_.projector_hidden_size));
    projection_      = bf16(w.projection, int(config_.text_hidden_size),
                            int(config_.projector_hidden_size));
    {
        const std::int32_t cells =
            std::int32_t(config_.pos_emb_height) * std::int32_t(config_.pos_emb_width);
        const Tensor table = weight_tensor(model.weight(w.position_table).view, {h, cells});
        if (table.dtype != DType::BF16) {
            throw std::invalid_argument("muse_glimmer vision: the position table must be BF16");
        }
        position_table_ = static_cast<const __nv_bfloat16*>(table.data);
    }
    ln_pre_weight_  = fp32(model, w.ln_pre_weight, h);
    ln_pre_bias_    = fp32(model, w.ln_pre_bias, h);
    ln_post_weight_ = fp32(model, w.ln_post_weight, h);
    ln_post_bias_   = fp32(model, w.ln_post_bias, h);
    for (std::size_t i = 0; i < w.layers.size(); ++i) {
        const VisionLayerWeights& lw = w.layers[i];
        Layer layer;
        layer.full         = config_.full_attention.at(i);
        layer.query        = mxfp8(lw.query, h, h);
        layer.key          = mxfp8(lw.key, h, h);
        layer.value        = mxfp8(lw.value, h, h);
        layer.output       = mxfp8(lw.output, h, h);
        layer.fc2          = mxfp8(lw.fc2, h, inner);
        layer.fc1          = ops::prepare_linear_weight(model.input(lw.fc1));
        if (layer.fc1.weight.qtype != QType::NVFP4 || layer.fc1.weight.n != inner ||
            layer.fc1.weight.k != h) {
            throw std::invalid_argument(model.weight(lw.fc1).name + ": expected NVFP4 [" +
                                        std::to_string(inner) + ", " + std::to_string(h) + "]");
        }
        if (!nvfp4_a4) { layer.fc1.policy = ops::LinearPolicy::A16Only; }
        layer.norm1_weight = fp32(model, lw.norm1_weight, h);
        layer.norm1_bias   = fp32(model, lw.norm1_bias, h);
        layer.norm2_weight = fp32(model, lw.norm2_weight, h);
        layer.norm2_bias   = fp32(model, lw.norm2_bias, h);
        layer.query_bias   = fp32(model, lw.query_bias, h);
        layer.key_bias     = fp32(model, lw.key_bias, h);
        layer.value_bias   = fp32(model, lw.value_bias, h);
        layer.output_bias  = fp32(model, lw.output_bias, h);
        layer.fc1_bias     = fp32(model, lw.fc1_bias, inner);
        layer.fc2_bias     = fp32(model, lw.fc2_bias, h);
        layers_.push_back(layer);
    }
    text_eps_ = model.config().rms_norm_eps;
    check_blas(cublasCreate(&blas_), "cublasCreate");
    // The axial RoPE frequencies: theta^(-2i / (D/2)), i < D/4, as the release computes them.
    const int quarter = int(config_.head_dim() / 4);
    std::vector<float> freq(static_cast<std::size_t>(quarter));
    const float spatial = float(config_.head_dim() / 2);
    for (int i = 0; i < quarter; ++i) {
        freq[std::size_t(i)] =
            1.0f / std::pow(config_.rope_theta, float(2 * i) / spatial);
    }
    inv_freq_ = DeviceBuffer(freq.size() * sizeof(float));
    inv_freq_.copy_from_host(freq.data(), freq.size() * sizeof(float));
}

VisionTower::~VisionTower() {
    if (blas_ != nullptr) { cublasDestroy(blas_); }
}

std::size_t VisionTower::workspace_bytes() const {
    const std::size_t n = max_patches_, h = config_.hidden_size, inner = config_.intermediate_size;
    const std::size_t heads = config_.num_attention_heads;
    const std::size_t chunk = std::min<std::size_t>(n, kChunkRows);
    const std::size_t cells = n / 4;
    const std::size_t big   = config_.projector_hidden_size, text = config_.text_hidden_size;
    const auto linear       = [&](const ops::SingleProjectionWeight& w, std::size_t tokens) {
        return round_up(ops::linear_workspace_capacity_bytes(
            w.weight.qtype, w.weight.n, w.weight.k, w.policy, 1,
            std::int32_t(std::max<std::size_t>(tokens, 1))));
    };
    const auto bf16_linear = [&](std::size_t rows, std::size_t columns, std::size_t tokens) {
        return round_up(ops::linear_workspace_capacity_bytes(
            QType::BF16, std::int32_t(rows), std::int32_t(columns), ops::LinearPolicy::A16Only, 1,
            std::int32_t(std::max<std::size_t>(tokens, 1))));
    };
    const std::size_t persistent = round_up(n * 4) + round_up(n * h * 4) + round_up(n * h * 2);
    const std::size_t embed      = round_up(n * h * 4) + linear(patch_embedding_, n);
    const std::size_t slice      = std::size_t(attention_rows(n, heads));
    const std::size_t scores     = round_up(heads * slice * n * 4) + round_up(heads * slice * n * 2);
    const std::size_t attention =
        round_up(3 * h * h * 2) + round_up(n * 3 * h * 2) +
        std::max(round_up(chunk * 3 * h * 4) + bf16_linear(3 * h, h, chunk),
                 round_up(n * h * 2) +
                     std::max(scores, round_up(h * h * 2) + round_up(chunk * h * 4) +
                                          bf16_linear(h, h, chunk)));
    std::size_t fc1 = 0;
    for (const Layer& layer : layers_) { fc1 = std::max(fc1, linear(layer.fc1, chunk)); }
    const std::size_t mlp = round_up(h * inner * 2) + round_up(chunk * inner * 4) +
                            round_up(chunk * inner * 2) + round_up(chunk * h * 4) +
                            std::max(fc1, bf16_linear(h, inner, chunk));
    const std::size_t post = round_up(n * h * 4) + round_up(cells * 4 * h * 2) +
                             round_up(cells * std::max(big, text) * 4) + round_up(cells * big * 2) +
                             std::max({linear(adapter_fc1_, cells), linear(adapter_fc2_, cells),
                                       linear(projection_, cells)});
    return persistent + std::max({embed, attention, mlp, post}) + (std::size_t(4) << 20);
}

void VisionTower::linear(const __nv_bfloat16* x, int tokens, const ops::SingleProjectionWeight& w,
                         float* out, WorkspaceArena& workspace, cudaStream_t stream) const {
    const Tensor in(const_cast<__nv_bfloat16*>(x), DType::BF16, {w.weight.k, tokens});
    Tensor o(out, DType::FP32, {w.weight.n, tokens});
    ops::linear(in, w.weight, o, w.policy, workspace, stream);
}

void VisionTower::decode(const Mxfp8& w, __nv_bfloat16* out, cudaStream_t stream) {
    vk::decode_mxfp8(w.codes, w.code_row, w.scales, w.scale_row, w.n, w.k, out, stream);
}

void VisionTower::attend(const __nv_bfloat16* qkv, int begin, int end, __nv_bfloat16* out,
                         WorkspaceArena& workspace, cudaStream_t stream) const {
    const int h = int(config_.hidden_size), heads = int(config_.num_attention_heads);
    const int d = int(config_.head_dim());
    const int keys = end - begin;
    if (keys <= 0) { return; }
    const int slice   = attention_rows(std::size_t(keys), std::size_t(heads));
    const float scale = 1.0f / std::sqrt(float(d));
    const float one = 1.0f, zero = 0.0f;
    auto scope    = workspace.scope();
    auto* scores  = static_cast<float*>(
        workspace.alloc_bytes(std::size_t(heads) * slice * keys * 4).data);
    auto* p       = static_cast<__nv_bfloat16*>(
        workspace.alloc_bytes(std::size_t(heads) * slice * keys * 2).data);
    const __nv_bfloat16* q = qkv + std::int64_t(begin) * 3 * h;
    const __nv_bfloat16* k = q + h;
    const __nv_bfloat16* v = q + 2 * h;
    check_blas(cublasSetStream(blas_, stream), "cublasSetStream");
    for (int first = 0; first < keys; first += slice) {
        const int m = std::min(slice, keys - first);
        // scores[head][i][j] = scale q_i . k_j over the head's D values.
        check_blas(cublasGemmStridedBatchedEx(
                       blas_, CUBLAS_OP_T, CUBLAS_OP_N, keys, m, d, &scale, k, CUDA_R_16BF, 3 * h,
                       d, q + std::int64_t(first) * 3 * h, CUDA_R_16BF, 3 * h, d, &zero, scores,
                       CUDA_R_32F, keys, std::int64_t(m) * keys, heads, CUBLAS_COMPUTE_32F,
                       CUBLAS_GEMM_DEFAULT),
                   "cublasGemmStridedBatchedEx (scores)");
        vk::softmax_rows(scores, heads * m, keys, p, stream);
        // out[begin + first + i][head * D + c] = sum_j p[head][i][j] v_j[c].
        check_blas(cublasGemmStridedBatchedEx(
                       blas_, CUBLAS_OP_N, CUBLAS_OP_N, d, m, keys, &one, v, CUDA_R_16BF, 3 * h, d,
                       p, CUDA_R_16BF, keys, std::int64_t(m) * keys, &zero,
                       out + std::int64_t(begin + first) * h, CUDA_R_16BF, h, d, heads,
                       CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
                   "cublasGemmStridedBatchedEx (values)");
    }
}

void VisionTower::encode(const __nv_bfloat16* patches, int grid_h, int grid_w, int pool,
                         __nv_bfloat16* out, WorkspaceArena& workspace,
                         cudaStream_t stream) const {
    const int n = grid_h * grid_w;
    if (grid_h <= 0 || grid_w <= 0 || pool <= 0 || grid_h % (2 * pool) != 0 ||
        grid_w % (2 * pool) != 0 || std::uint32_t(n) > max_patches_) {
        throw std::invalid_argument("muse_glimmer vision: invalid group grid " +
                                    std::to_string(grid_h) + " x " + std::to_string(grid_w));
    }
    const int h = int(config_.hidden_size), inner = int(config_.intermediate_size);
    const int d = int(config_.head_dim());
    const int big = int(config_.projector_hidden_size), text = int(config_.text_hidden_size);
    const int cells = int(rows(grid_h, grid_w, pool));
    const int chunk = std::min(n, kChunkRows);
    const float eps = config_.layer_norm_eps;
    const WindowLayout layout =
        window_layout(grid_h, grid_w, int(config_.pos_emb_height), int(config_.pos_emb_width));
    auto scope      = workspace.scope();
    const auto bf16 = [&](std::size_t count) {
        return static_cast<__nv_bfloat16*>(workspace.alloc_bytes(count * 2).data);
    };
    const auto f32 = [&](std::size_t count) {
        return static_cast<float*>(workspace.alloc_bytes(count * 4).data);
    };
    auto* order = static_cast<std::int32_t*>(workspace.alloc_bytes(std::size_t(n) * 4).data);
    // A pageable source: the call returns once the bytes are staged.
    CUDA_CHECK(cudaMemcpyAsync(order, layout.order.data(), std::size_t(n) * 4,
                               cudaMemcpyHostToDevice, stream));
    float* residual  = f32(std::size_t(n) * h);
    __nv_bfloat16* x = bf16(std::size_t(n) * h);
    {
        auto embed_scope = workspace.scope();
        float* projected = f32(std::size_t(n) * h);
        linear(patches, n, patch_embedding_, projected, workspace, stream);
        vk::embed(projected, position_table_, order, grid_h, grid_w, int(config_.pos_emb_height),
                  int(config_.pos_emb_width), h, ln_pre_weight_, ln_pre_bias_, eps, residual,
                  stream);
    }
    const auto* inv_freq = static_cast<const float*>(inv_freq_.p);
    for (const Layer& layer : layers_) {
        {
            auto attention_scope = workspace.scope();
            vk::layer_norm(residual, layer.norm1_weight, layer.norm1_bias, n, h, eps, x, nullptr,
                           nullptr, stream);
            __nv_bfloat16* qkv_rows = bf16(std::size_t(3) * h * h);
            decode(layer.query, qkv_rows, stream);
            decode(layer.key, qkv_rows + std::int64_t(h) * h, stream);
            decode(layer.value, qkv_rows + 2 * std::int64_t(h) * h, stream);
            const ops::SingleProjectionWeight qkv_weight{bf16_weight(qkv_rows, 3 * h, h),
                                                         ops::LinearPolicy::A16Only};
            __nv_bfloat16* rotated = bf16(std::size_t(n) * 3 * h);
            {
                auto product_scope = workspace.scope();
                float* products    = f32(std::size_t(chunk) * 3 * h);
                for (int at = 0; at < n; at += chunk) {
                    const int m = std::min(chunk, n - at);
                    linear(x + std::int64_t(at) * h, m, qkv_weight, products, workspace, stream);
                    vk::qkv_rope(products, layer.query_bias, layer.key_bias, layer.value_bias,
                                 order, at, m, grid_w, h, d, inv_freq,
                                 rotated + std::int64_t(at) * 3 * h, stream);
                }
            }
            __nv_bfloat16* attended = bf16(std::size_t(n) * h);
            if (layer.full) {
                attend(rotated, 0, n, attended, workspace, stream);
            } else {
                for (std::size_t w = 0; w + 1 < layout.bounds.size(); ++w) {
                    attend(rotated, layout.bounds[w], layout.bounds[w + 1], attended, workspace,
                           stream);
                }
            }
            __nv_bfloat16* output_rows = bf16(std::size_t(h) * h);
            decode(layer.output, output_rows, stream);
            const ops::SingleProjectionWeight output_weight{bf16_weight(output_rows, h, h),
                                                            ops::LinearPolicy::A16Only};
            float* products = f32(std::size_t(chunk) * h);
            for (int at = 0; at < n; at += chunk) {
                const int m = std::min(chunk, n - at);
                linear(attended + std::int64_t(at) * h, m, output_weight, products, workspace,
                       stream);
                vk::residual(residual + std::int64_t(at) * h, products, layer.output_bias, m, h,
                             stream);
            }
        }
        {
            auto mlp_scope = workspace.scope();
            vk::layer_norm(residual, layer.norm2_weight, layer.norm2_bias, n, h, eps, x, nullptr,
                           nullptr, stream);
            __nv_bfloat16* fc2_rows = bf16(std::size_t(h) * inner);
            decode(layer.fc2, fc2_rows, stream);
            const ops::SingleProjectionWeight fc2_weight{bf16_weight(fc2_rows, h, inner),
                                                         ops::LinearPolicy::A16Only};
            float* up          = f32(std::size_t(chunk) * inner);
            __nv_bfloat16* mid = bf16(std::size_t(chunk) * inner);
            float* down        = f32(std::size_t(chunk) * h);
            for (int at = 0; at < n; at += chunk) {
                const int m = std::min(chunk, n - at);
                linear(x + std::int64_t(at) * h, m, layer.fc1, up, workspace, stream);
                vk::gelu(up, layer.fc1_bias, m, inner, mid, stream);
                linear(mid, m, fc2_weight, down, workspace, stream);
                vk::residual(residual + std::int64_t(at) * h, down, layer.fc2_bias, m, h, stream);
            }
        }
    }
    // Back to raster order through the post-norm, then the pooled 2 x 2 cells, the adapter and the
    // projection with its weightless norm.
    float* raster = f32(std::size_t(n) * h);
    vk::layer_norm(residual, ln_post_weight_, ln_post_bias_, n, h, eps, nullptr, raster, order,
                   stream);
    __nv_bfloat16* merged = bf16(std::size_t(cells) * 4 * h);
    vk::merge(raster, grid_h, grid_w, pool, h, merged, stream);
    float* wide        = f32(std::size_t(cells) * std::max(big, text));
    __nv_bfloat16* act = bf16(std::size_t(cells) * big);
    linear(merged, cells, adapter_fc1_, wide, workspace, stream);
    vk::gelu(wide, nullptr, cells, big, act, stream);
    linear(act, cells, adapter_fc2_, wide, workspace, stream);
    vk::gelu(wide, nullptr, cells, big, act, stream);
    linear(act, cells, projection_, wide, workspace, stream);
    kernels::rms_norm(wide, nullptr, text, cells, text_eps_, out, nullptr, stream);
}

} // namespace ninfer::models::muse_glimmer
