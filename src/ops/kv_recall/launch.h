#pragma once

#include "ninfer/ops/kv_recall.h"

namespace ninfer::ops::detail {

// The columns of a row that choose its pages: all of a short row, else this many spaced over it.
inline constexpr std::int32_t kKvRecallColumns = 4;

[[nodiscard]] constexpr std::int32_t kv_recall_columns(std::int32_t width) noexcept {
    return width < kKvRecallColumns ? width : kKvRecallColumns;
}

struct KvRecallScratch {
    float* estimates = nullptr; // [B][Hq * columns][P]
    float* totals    = nullptr; // [B][Hq * columns]
    float* scores    = nullptr; // [B][P]
};

void kv_recall_build_launch(const PagedKVBatchLayerView& cache, const std::int32_t* pages,
                            std::int32_t count, std::uint8_t* index, cudaStream_t stream);

void kv_recall_select_launch(const Tensor& q, const Tensor& positions, const Tensor& valid_columns,
                             const Tensor& table_rows, const PagedKVBatchLayerView& cache,
                             const std::uint8_t* index, float scale, std::int32_t recent_pages,
                             std::int32_t select_pages, const KvRecallScratch& scratch,
                             Tensor& tables, Tensor& rows, Tensor& shifted, cudaStream_t stream);

} // namespace ninfer::ops::detail
