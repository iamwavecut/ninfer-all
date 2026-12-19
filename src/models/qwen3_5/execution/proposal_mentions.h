#pragma once

// DraftMentions beside an indexed proposal head (docs/drafting.md): a draft scores the head's own
// rows, then the table's rows of the whole text head, and each joined row names its token through
// ids(). The table is Program state: it follows the running requests' texts.

#include "core/arena.h"
#include "core/tensor.h"
#include "models/draft_mentions.h"
#include "models/load_options.h"
#include "models/qwen3_5/execution/parameters.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::models::qwen3_5::execution {

class ProposalMentions {
public:
    // Whether drafts with the `head` proposal head add the table: an indexed proposal head that no
    // divided head serves, beside a text head whose rows DraftMentions reads.
    [[nodiscard]] static bool applies(const Parameters& p, ProposalHead head);

    // The device memory the table holds (DraftMentions::device_bytes).
    [[nodiscard]] static std::size_t device_bytes(const Parameters& p) noexcept;

    // On the head's device; requires applies(p, ProposalHead::Optimized).
    explicit ProposalMentions(const Parameters& p);

    [[nodiscard]] DraftMentions& table() noexcept { return table_; }
    // The proposal head's rows, then the table's: the rows logits() writes.
    [[nodiscard]] std::int32_t rows() const noexcept { return table_.rows(); }
    // I32 [rows()]: each joined row's token.
    [[nodiscard]] const std::int32_t* ids() const noexcept { return table_.ids(); }
    [[nodiscard]] std::size_t bytes() const noexcept { return table_.bytes(); }

    // `logits` (contiguous BF16 or FP32 [rows(), T]) <- the proposal head `head` over `hidden`
    // (BF16 [H, T]), then the table's rows.
    void logits(const Tensor& hidden, const LinearParameters& head, Tensor& logits,
                WorkspaceArena& work, cudaStream_t stream) const;
    // `ids` and `scores` (I32 and FP32 [16, T]) hold each column's 16 best tokens of the proposal
    // head's rows, by token ID; adds the table's rows over `hidden` and keeps the 16 best of both
    // (ops::candidate_topk_join).
    void join(const Tensor& hidden, Tensor& ids, Tensor& scores, WorkspaceArena& work,
              cudaStream_t stream) const;

    // The workspace logits() and join() take at `columns` columns beside their outputs.
    [[nodiscard]] static std::size_t logits_workspace(const Parameters& p,
                                                      const LinearParameters& head, DType dtype,
                                                      std::int32_t columns);
    [[nodiscard]] static std::size_t join_workspace(const Parameters& p, std::int32_t columns);

private:
    DraftMentions table_;
    LinearParameters rows_; // the table's matrix in the text head's input basis
    std::int32_t listed_ = 0;
};

} // namespace ninfer::models::qwen3_5::execution
