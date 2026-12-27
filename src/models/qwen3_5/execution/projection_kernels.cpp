#include "models/qwen3_5/execution/projection_kernels.h"

#include "core/device_launch.h"
#include "models/qwen3_5/execution/attention.h"
#include "models/qwen3_5/execution/ffn.h"
#include "models/qwen3_5/execution/gdn.h"
#include "models/qwen3_5/execution/linear.h"
#include "models/qwen3_5/execution/workspace.h"
#include "ops/sparse_moe/streamed.h"

namespace ninfer::models::qwen3_5::execution {
namespace {

Tensor zeros(WorkspaceArena& work, std::int32_t rows, std::int32_t columns, cudaStream_t stream) {
    Tensor out = workspace::matrix(work, DType::BF16, rows, columns);
    CUDA_CHECK(cudaMemsetAsync(out.data, 0, out.bytes(), stream));
    return out;
}

void launch_attention(const AttentionParameters& parameters, const TextConfig& config,
                      const Tensor& hidden, Tensor& residual, WorkspaceArena& work,
                      cudaStream_t stream) {
    const auto scope        = work.scope();
    const std::int32_t cols = hidden.ne[1];
    auto roots              = workspace::text_attention_projection(work, config, cols);
    attention_projection(hidden, parameters, roots.query, roots.gate, roots.key, roots.value, work,
                         stream, InputBasis::Primal, nullptr, nullptr);
    const Tensor mixed = zeros(work, dimension(config.attention->query_width()), cols, stream);
    project_add(mixed, parameters.output, residual, work, stream);
}

void launch_gdn(const GdnParameters& parameters, const TextConfig& config, const Tensor& hidden,
                Tensor& residual, WorkspaceArena& work, cudaStream_t stream) {
    const auto scope        = work.scope();
    const std::int32_t cols = hidden.ne[1];
    const auto width        = dimension(config.gdn->value_width());
    Tensor plane            = workspace::gdn_prefill_conv(work, config, cols);
    Tensor gate             = workspace::matrix(work, DType::BF16, width, cols);
    gdn_projection(hidden, parameters, plane, gate, work, stream);
    const Tensor mixed = zeros(work, width, cols, stream);
    project_add(mixed, parameters.output, residual, work, stream);
}

} // namespace

void launch_projection_kernels(const Parameters& parameters, std::int32_t last,
                               WorkspaceArena& work, cudaStream_t stream) {
    // A tensor-parallel rank's layers hold shares of the configured widths.
    if (parameters.text.tensor_parallel()) { return; }
    const TextConfig& config         = parameters.model.config().text;
    const BlockParameters* attention = nullptr;
    const BlockParameters* gdn       = nullptr;
    const BlockParameters* dense     = nullptr;
    bool routed                      = false;
    for (const BlockParameters& block : parameters.text.layers) {
        if (block.rank != 0) { continue; }
        if (std::holds_alternative<AttentionParameters>(block.mixer)) {
            if (attention == nullptr) { attention = &block; }
        } else if (gdn == nullptr) {
            gdn = &block;
        }
        if (!std::holds_alternative<DenseParameters>(block.ffn)) {
            routed = true;
        } else if (dense == nullptr) {
            dense = &block;
        }
    }
    if (routed) { ops::detail::sparse_moe_load_route_modules(last); }
    for (std::int32_t cols = 1; cols <= last; ++cols) {
        const auto scope    = work.scope();
        const Tensor hidden = zeros(work, dimension(config.hidden_size), cols, stream);
        Tensor residual     = zeros(work, dimension(config.hidden_size), cols, stream);
        if (attention != nullptr) {
            launch_attention(std::get<AttentionParameters>(attention->mixer), config, hidden,
                             residual, work, stream);
        }
        if (gdn != nullptr) {
            launch_gdn(std::get<GdnParameters>(gdn->mixer), config, hidden, residual, work, stream);
        }
        if (dense != nullptr) { ffn(hidden, dense->ffn, residual, {}, work, stream); }
    }
}

} // namespace ninfer::models::qwen3_5::execution
