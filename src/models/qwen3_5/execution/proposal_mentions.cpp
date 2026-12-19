#include "models/qwen3_5/execution/proposal_mentions.h"

#include "core/device.h"
#include "core/dtype.h"
#include "models/qwen3_5/execution/linear.h"
#include "models/qwen3_5/execution/rotation.h"
#include "ninfer/ops/candidate_selector.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/speculative_round.h"

#include <algorithm>
#include <stdexcept>

namespace ninfer::models::qwen3_5::execution {
namespace {

constexpr std::int32_t kTop = 16;

std::size_t aligned(std::size_t bytes) { return (bytes + 255) / 256 * 256; }

std::int32_t domain(const Parameters& p) {
    return static_cast<std::int32_t>(p.model.resources().public_token_count);
}

std::size_t linear_bytes(const LinearParameters& p, std::int32_t columns) {
    return rotated_workspace_bytes(
        p.hadamard_signs, p.weight.k, columns,
        ops::linear_workspace_capacity_bytes(p.weight.qtype, p.weight.n, p.weight.k, p.policy,
                                             columns, columns));
}

// The table's matrix as its projections read it: BF16 [kRows, H] in the text head's input basis.
LinearParameters table_rows(const Parameters& p, const Weight& weight) {
    return LinearParameters{weight, ops::LinearPolicy::A16Only, p.text.output_head.hadamard_signs};
}

std::size_t table_bytes(const Parameters& p, std::int32_t columns) {
    Weight shape;
    shape.qtype = QType::BF16;
    shape.n     = DraftMentions::kRows;
    shape.k     = p.text.output_head.weight.k;
    return linear_bytes(table_rows(p, shape), columns);
}

} // namespace

bool ProposalMentions::applies(const Parameters& p, ProposalHead head) {
    if (head != ProposalHead::Optimized || !p.proposal || !p.proposal->token_ids ||
        p.proposal->head_shares.divided() || p.text.output_head_shares.divided()) {
        return false;
    }
    return DraftMentions::takes(p.text.output_head.weight,
                                static_cast<std::int32_t>(p.proposal->rows), domain(p));
}

std::size_t ProposalMentions::device_bytes(const Parameters& p) noexcept {
    return DraftMentions::device_bytes(static_cast<std::int32_t>(p.proposal->rows),
                                       p.text.output_head.weight.k);
}

ProposalMentions::ProposalMentions(const Parameters& p)
    : table_(p.text.output_head.weight,
             static_cast<const std::int32_t*>(p.proposal->token_ids->data),
             static_cast<std::int32_t>(p.proposal->rows), domain(p)),
      rows_(table_rows(p, table_.weight())), listed_(static_cast<std::int32_t>(p.proposal->rows)) {}

void ProposalMentions::logits(const Tensor& hidden, const LinearParameters& head, Tensor& out,
                              WorkspaceArena& work, cudaStream_t stream) const {
    const std::int32_t columns = hidden.ne[1];
    if (head.weight.n != listed_ || out.ne[0] != rows() || out.ne[1] != columns ||
        out.ne[2] != 1 || out.ne[3] != 1 || !out.is_contiguous() ||
        (out.dtype != DType::BF16 && out.dtype != DType::FP32)) {
        throw std::invalid_argument("proposal mentions: logits must be [listed + rows, T]");
    }
    auto scope                = work.scope();
    const std::size_t element = dtype_size(out.dtype);
    auto* said_rows = static_cast<std::byte*>(out.data) + std::size_t(listed_) * element;
    if (columns == 1) {
        // One column's two runs of rows lie one after the other in `out` itself.
        Tensor listed(out.data, out.dtype, {listed_, 1});
        Tensor said(said_rows, out.dtype, {DraftMentions::kRows, 1});
        project(hidden, head, listed, work, stream);
        project(hidden, rows_, said, work, stream);
        return;
    }
    Tensor listed = work.alloc(out.dtype, {listed_, columns});
    Tensor said   = work.alloc(out.dtype, {DraftMentions::kRows, columns});
    project(hidden, head, listed, work, stream);
    project(hidden, rows_, said, work, stream);
    const std::size_t pitch = std::size_t(rows()) * element;
    CUDA_CHECK(cudaMemcpy2DAsync(out.data, pitch, listed.data, std::size_t(listed_) * element,
                                 std::size_t(listed_) * element, std::size_t(columns),
                                 cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaMemcpy2DAsync(said_rows, pitch, said.data,
                                 std::size_t(DraftMentions::kRows) * element,
                                 std::size_t(DraftMentions::kRows) * element,
                                 std::size_t(columns), cudaMemcpyDeviceToDevice, stream));
}

void ProposalMentions::join(const Tensor& hidden, Tensor& ids, Tensor& scores,
                            WorkspaceArena& work, cudaStream_t stream) const {
    const std::int32_t columns = hidden.ne[1];
    auto scope                 = work.scope();
    Tensor said                = work.alloc(DType::FP32, {DraftMentions::kRows, columns});
    project(hidden, rows_, said, work, stream);
    Tensor said_ids    = work.alloc(DType::I32, {kTop, columns});
    Tensor said_scores = work.alloc(DType::FP32, {kTop, columns});
    ops::candidate_topk(said, DraftMentions::kRows, said_ids, said_scores, work, stream);
    Tensor every = said_ids.view({kTop * columns});
    ops::proposal_remap_token_ids(every, table_.ids() + listed_, DraftMentions::kRows, stream);
    Tensor flat_ids    = ids.view({kTop, columns});
    Tensor flat_scores = scores.view({kTop, columns});
    ops::candidate_topk_join(flat_ids, flat_scores, said_ids, said_scores, stream);
}

std::size_t ProposalMentions::logits_workspace(const Parameters& p, const LinearParameters& head,
                                               DType dtype, std::int32_t columns) {
    std::size_t bytes = std::max(linear_bytes(head, columns), table_bytes(p, columns)) + 256;
    if (columns > 1) {
        const std::size_t element = dtype_size(dtype);
        bytes += aligned(std::size_t(head.weight.n) * columns * element) +
                 aligned(std::size_t(DraftMentions::kRows) * columns * element);
    }
    return bytes;
}

std::size_t ProposalMentions::join_workspace(const Parameters& p, std::int32_t columns) {
    return aligned(std::size_t(DraftMentions::kRows) * columns * 4) +
           2 * aligned(std::size_t(kTop) * columns * 4) +
           std::max(table_bytes(p, columns), ops::candidate_topk_workspace_capacity_bytes(columns)) +
           256;
}

} // namespace ninfer::models::qwen3_5::execution
