// ninfer::ops - loop wrappers: implement the public api, validate parameters, carve workspace and
// dispatch to the launcher. Host-compiled; never includes the kernel header.
// See docs/op-development.md §2.
#include "ninfer/ops/loop.h"

#include "core/layout.h"
#include "ops/launcher/loop.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

constexpr std::int32_t kMaximumRank = 128;

void require(bool condition, const char* op, const char* message) {
    if (!condition) { throw std::invalid_argument(std::string(op) + ": " + message); }
}

bool matrix(const Tensor& t, DType dtype) {
    return t.data != nullptr && t.dtype == dtype && t.ne[2] == 1 && t.ne[3] == 1 &&
           t.is_contiguous();
}

bool vector(const Tensor& t, std::int64_t elements) {
    return t.data != nullptr && t.dtype == DType::FP32 && t.is_contiguous() &&
           t.numel() == elements;
}

bool optional_vector(const Tensor& t, std::int64_t elements) {
    return t.data == nullptr || vector(t, elements);
}

void require_gate(const LoopGateRow& row, std::int32_t hidden, const char* op) {
    require(optional_vector(row.base, hidden) && optional_vector(row.pass, hidden) &&
                optional_vector(row.remaining, hidden),
            op, "a gate row is FP32 [H] or empty");
}

// Split partials of a product at `columns` columns, in floats.
std::size_t partial_floats(std::int32_t inputs, std::int32_t rank, std::int32_t columns) {
    const std::int32_t per_split = detail::lowrank_inputs_per_split(inputs, columns);
    const std::int32_t splits    = (inputs + per_split - 1) / per_split;
    return splits > 1 ? static_cast<std::size_t>(splits) * rank * columns : 0;
}

std::size_t max_partial_floats(std::int32_t inputs, std::int32_t rank, std::int32_t first,
                               std::int32_t last) {
    std::size_t floats = 0;
    for (const std::int32_t columns : {first, std::min(last, 64)}) {
        if (columns >= first && columns <= last) {
            floats = std::max(floats, partial_floats(inputs, rank, columns));
        }
    }
    return floats;
}

void require_interval(std::int32_t first, std::int32_t last, const char* op) {
    require(first > 0 && last >= first, op, "invalid column interval");
}

template <class Layout>
void carve_block(Layout& layout, std::int32_t stats, std::int32_t inputs, std::int32_t rank,
                 std::int32_t columns) {
    (void)layout.alloc_bytes(static_cast<std::size_t>(stats) * columns * sizeof(float));
    (void)layout.alloc_bytes(static_cast<std::size_t>(rank) * columns * sizeof(float));
    const std::size_t partial = partial_floats(inputs, rank, columns);
    if (partial != 0) { (void)layout.alloc_bytes(partial * sizeof(float)); }
}

std::size_t block_bytes(std::int32_t stats, std::int32_t inputs, std::int32_t rank,
                        std::int32_t first, std::int32_t last) {
    std::size_t bytes = 0;
    for (const std::int32_t columns : {first, std::min(last, 64), last}) {
        if (columns < first || columns > last) { continue; }
        WorkspaceLayoutBuilder layout;
        carve_block(layout, stats, inputs, rank, columns);
        bytes = std::max(bytes, layout.peak_bytes(256));
    }
    return bytes;
}

} // namespace

std::size_t lowrank_project_workspace_bytes(std::int32_t inputs, std::int32_t rank,
                                            std::int32_t first, std::int32_t last) {
    require_interval(first, last, "lowrank_project");
    return max_partial_floats(inputs, rank, first, last) * sizeof(float);
}

void lowrank_project(const Tensor& x, std::span<const Tensor> downs, Tensor& u,
                     WorkspaceArena& workspace, cudaStream_t stream) {
    const char* op = "lowrank_project";
    require(matrix(x, DType::BF16) && x.ne[0] > 0 && x.ne[1] > 0, op,
            "x must be a contiguous BF16 [K, T] tensor");
    require(!downs.empty() && downs.size() <= kLowRankMaximumDowns, op,
            "a product reads one to four down matrices");
    std::int64_t rank = 0;
    for (const Tensor& down : downs) {
        require(matrix(down, DType::FP32) && down.ne[0] == x.ne[0] && down.ne[1] > 0, op,
                "each down must be a contiguous FP32 [K, R_i] tensor");
        rank += down.ne[1];
    }
    require(rank <= kMaximumRank, op, "the down matrices' ranks sum to at most 128");
    require(matrix(u, DType::FP32) && u.ne[0] == rank && u.ne[1] == x.ne[1], op,
            "u must be a contiguous FP32 [R, T] tensor");
    auto scope                = workspace.scope();
    const std::size_t partial = partial_floats(x.ne[0], static_cast<std::int32_t>(rank), x.ne[1]);
    float* partial_data       = partial == 0 ? nullptr
                                             : static_cast<float*>(
                                                   workspace.alloc_bytes(partial * sizeof(float)).data);
    detail::lowrank_project_launch(x, downs, u, partial_data, stream);
}

void lowrank_expand_add(const Tensor& u, std::int32_t rank_offset, const Tensor& up,
                        const LowRankGate& gate, Tensor& destination, cudaStream_t stream) {
    const char* op = "lowrank_expand_add";
    require(matrix(up, DType::FP32) && up.ne[0] > 0 && up.ne[0] <= kMaximumRank && up.ne[1] > 0,
            op, "up must be a contiguous FP32 [R, N] tensor, R <= 128");
    const std::int64_t element = 2;
    require(destination.data != nullptr && destination.dtype == DType::BF16 &&
                destination.ne[0] == up.ne[1] && destination.ne[1] > 0 && destination.ne[2] == 1 &&
                destination.ne[3] == 1 && destination.nb[0] == element &&
                destination.nb[1] >= destination.ne[0] * element &&
                destination.nb[1] % element == 0,
            op, "destination must be a BF16 [N, T] tensor with contiguous columns");
    require(matrix(u, DType::FP32) && rank_offset >= 0 && rank_offset + up.ne[0] <= u.ne[0] &&
                u.ne[1] == destination.ne[1],
            op, "u must be a contiguous FP32 [>= offset + R, T] tensor");
    require(optional_vector(gate.pass, up.ne[0]) && optional_vector(gate.remaining, up.ne[0]), op,
            "a gate row is FP32 [R] or empty");
    detail::lowrank_expand_add_launch(u, rank_offset, up, gate, destination, stream);
}

std::size_t loop_entry_workspace_bytes(std::int32_t hidden, std::int32_t rank, std::int32_t first,
                                       std::int32_t last) {
    require_interval(first, last, "loop_entry");
    return block_bytes(3, 2 * hidden, rank, first, last);
}

std::size_t loop_mix_workspace_bytes(std::int32_t hidden, std::int32_t rank, std::int32_t first,
                                     std::int32_t last) {
    require_interval(first, last, "loop_mix");
    return block_bytes(1, hidden, rank, first, last);
}

void loop_entry(const Tensor& anchor, const Tensor& previous, const Tensor& state_norm,
                const Tensor& anchor_norm, const Tensor& down, const Tensor& up,
                const LoopGateRow& state_gate, const LoopGateRow& mix_gate, Tensor& out,
                WorkspaceArena& workspace, cudaStream_t stream) {
    const char* op = "loop_entry";
    require(matrix(anchor, DType::BF16) && anchor.ne[0] > 0 && anchor.ne[1] > 0, op,
            "anchor must be a contiguous BF16 [H, T] tensor");
    const std::int32_t hidden = anchor.ne[0];
    const std::int32_t columns = anchor.ne[1];
    require(matrix(previous, DType::BF16) && previous.ne[0] == hidden && previous.ne[1] == columns &&
                matrix(out, DType::BF16) && out.ne[0] == hidden && out.ne[1] == columns,
            op, "previous and out must be contiguous BF16 [H, T] tensors");
    require(out.data != anchor.data && out.data != previous.data, op,
            "out must not alias anchor or previous");
    require(vector(state_norm, hidden) && vector(anchor_norm, hidden), op,
            "the norms must be FP32 [H]");
    require(matrix(down, DType::FP32) && down.ne[0] == 2 * hidden && down.ne[1] > 0 &&
                down.ne[1] <= kMaximumRank,
            op, "down must be a contiguous FP32 [2H, R] tensor, R <= 128");
    require(matrix(up, DType::FP32) && up.ne[0] == down.ne[1] && up.ne[1] == hidden, op,
            "up must be a contiguous FP32 [R, H] tensor");
    require_gate(state_gate, hidden, op);
    require_gate(mix_gate, hidden, op);
    auto scope = workspace.scope();
    const std::int32_t rank   = down.ne[1];
    auto* stats   = static_cast<float*>(workspace.alloc_bytes(std::size_t(3) * columns * 4).data);
    auto* u       = static_cast<float*>(workspace.alloc_bytes(std::size_t(rank) * columns * 4).data);
    const std::size_t partial = partial_floats(2 * hidden, rank, columns);
    auto* partial_data =
        partial == 0 ? nullptr
                     : static_cast<float*>(workspace.alloc_bytes(partial * sizeof(float)).data);
    detail::loop_entry_launch(anchor, previous, state_norm, anchor_norm, down, up, state_gate,
                              mix_gate, out, stats, u, partial_data, stream);
}

void loop_mix(Tensor& x, const Tensor& previous, const Tensor& norm, const Tensor& down,
              const Tensor& up, const LoopGateRow& kappa, const LoopGateRow& gamma,
              WorkspaceArena& workspace, cudaStream_t stream) {
    const char* op = "loop_mix";
    require(matrix(x, DType::BF16) && x.ne[0] > 0 && x.ne[1] > 0, op,
            "x must be a contiguous BF16 [H, T] tensor");
    const std::int32_t hidden  = x.ne[0];
    const std::int32_t columns = x.ne[1];
    require(matrix(previous, DType::BF16) && previous.ne[0] == hidden && previous.ne[1] == columns &&
                previous.data != x.data,
            op, "previous must be a contiguous BF16 [H, T] tensor apart from x");
    require(vector(norm, hidden), op, "norm must be FP32 [H]");
    require(matrix(down, DType::FP32) && down.ne[0] == hidden && down.ne[1] > 0 &&
                down.ne[1] <= kMaximumRank,
            op, "down must be a contiguous FP32 [H, R] tensor, R <= 128");
    require(matrix(up, DType::FP32) && up.ne[0] == down.ne[1] && up.ne[1] == hidden, op,
            "up must be a contiguous FP32 [R, H] tensor");
    require_gate(kappa, hidden, op);
    require_gate(gamma, hidden, op);
    auto scope = workspace.scope();
    const std::int32_t rank = down.ne[1];
    auto* stats = static_cast<float*>(workspace.alloc_bytes(std::size_t(columns) * 4).data);
    auto* u     = static_cast<float*>(workspace.alloc_bytes(std::size_t(rank) * columns * 4).data);
    const std::size_t partial = partial_floats(hidden, rank, columns);
    auto* partial_data =
        partial == 0 ? nullptr
                     : static_cast<float*>(workspace.alloc_bytes(partial * sizeof(float)).data);
    detail::loop_mix_launch(x, previous, norm, down, up, kappa, gamma, stats, u, partial_data,
                            stream);
}

void loop_cd_hidden(Tensor& m, const Tensor& reference, const LoopLaneOmega& omega, bool rms_match,
                    cudaStream_t stream) {
    const char* op = "loop_cd_hidden";
    require(matrix(m, DType::BF16) && m.ne[0] > 0 && m.ne[1] >= 0, op,
            "m must be a contiguous BF16 [H, T] tensor");
    require(matrix(reference, DType::BF16) && reference.ne[0] == m.ne[0] &&
                reference.ne[1] == m.ne[1] && reference.data != m.data,
            op, "reference must be a contiguous BF16 [H, T] tensor apart from m");
    require(omega.lane_omega.data != nullptr && omega.lane_omega.dtype == DType::FP32 &&
                omega.lane_omega.is_contiguous() && omega.lane_omega.numel() > 0,
            op, "lane_omega must be a contiguous FP32 [lanes] tensor");
    require(omega.row_width > 0, op, "row_width must be positive");
    const std::int64_t rows = (std::int64_t(m.ne[1]) + omega.row_width - 1) / omega.row_width;
    require(omega.rows.data != nullptr && omega.rows.dtype == DType::I32 &&
                omega.rows.is_contiguous() && omega.rows.numel() >= rows,
            op, "rows must be a contiguous I32 tensor with a lane for every row of columns");
    if (m.ne[1] == 0) { return; }
    detail::loop_cd_hidden_launch(m, reference, omega, rms_match, stream);
}

void norm_reweight(const Tensor& x, const Tensor& from_weight, const Tensor& to_weight,
                   bool unit_offset, Tensor& out, cudaStream_t stream) {
    const char* op = "norm_reweight";
    require(matrix(x, DType::BF16) && x.ne[0] > 0 && x.ne[1] >= 0, op,
            "x must be a contiguous BF16 [D, T] tensor");
    require(matrix(out, DType::BF16) && out.ne[0] == x.ne[0] && out.ne[1] == x.ne[1], op,
            "out must be a contiguous BF16 tensor of x's shape");
    for (const Tensor* weight : {&from_weight, &to_weight}) {
        require(weight->data != nullptr &&
                    (weight->dtype == DType::BF16 || weight->dtype == DType::FP32) &&
                    weight->is_contiguous() && weight->numel() == x.ne[0],
                op, "the weights must be contiguous BF16 or FP32 [D] tensors");
    }
    if (x.ne[1] == 0) { return; }
    detail::norm_reweight_launch(x, from_weight, to_weight, unit_offset, out, stream);
}

} // namespace ninfer::ops
