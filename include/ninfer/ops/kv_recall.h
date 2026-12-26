#pragma once

#include "core/arena.h"
#include "core/paged_kv_view.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

/**
 * Selected-page attention (--kv-recall): a decode step's causal attention over a part of its cache,
 * the pages of the newest tokens and the older pages that fit the step's queries best.
 *
 * Page index. For a page of 64 stored keys k[i] of one KV head, five rows of 256 values: the means
 * of its four blocks of 16 keys, mean[b] = sum_{i in b} k[i] / 16, and
 * var = sum_b sum_{i in b} (k[i] - mean[b])^2 / 64. A row is signed INT8 codes times one FP32 scale,
 * absmax / 127 (codes and scale 0 for a zero row). The keys are the cache's represented values in
 * the model's basis: a format that stores keys rotated is decoded and rotated back.
 *
 * The index holds one record of kv_recall_page_bytes(kv_heads) bytes for each physical page of the
 * cache: the codes I8 [256, 5, kv_heads], then the scales FP32 [5, kv_heads].
 */
inline constexpr std::int32_t kKvRecallRows  = 5;
inline constexpr std::int32_t kKvRecallWidth = 256;

// The bytes of one page's record, a multiple of 256.
[[nodiscard]] constexpr std::size_t kv_recall_page_bytes(std::int32_t kv_heads) noexcept {
    const std::size_t rows = std::size_t(kv_heads) * kKvRecallRows;
    return rows * kKvRecallWidth + (rows * sizeof(float) + 255) / 256 * 256;
}

// Whether the cache format has keys kv_recall_build reads: every paged format but the sealed ones.
[[nodiscard]] bool kv_recall_supports(KvCacheStorage storage) noexcept;

/**
 * Op: kv_recall_build
 * Writes the index of the physical pages named by `pages`, contiguous device I32 [n], from the keys
 * the cache stores there. Every row of those pages must be written. Reads no other page.
 */
void kv_recall_build(const PagedKVBatchLayerView& cache, const Tensor& pages,
                     std::uint8_t* index, cudaStream_t stream);

/**
 * Op: kv_recall_select
 * For B rows of a decode or verification call, the compacted page table and positions that
 * causal_softmax_attention takes in place of the row's own.
 *
 * Row b has the table t = block_tables[:, table_rows[b]], live columns V = valid_columns[b] (W when
 * empty) and first position p0 = positions[0,b]; c = p0 >> 6 is its page and
 * old = max(0, c - recent_pages). When old <= select_pages, or V == 0, the row keeps its table and
 * positions. Otherwise pages [0, old) compete. With the query q of head h (KV head g = h / group) at
 * live column j, page a < c has the estimated log mass
 *   e(a) = log sum_b 16 exp((q . mean[a,g,b]) * scale + (q*q . var[a,g]) * scale^2 / 2),
 * the second term the second cumulant of a block's keys, and the share
 *   s(a) = exp(e(a) - log sum_{a' < c} exp e(a')).
 * A page's score is its largest share over the heads and live columns. The select_pages pages of the
 * largest scores, ties to the lower page, become pages 0.. of the compacted table in rising order,
 * then pages old, old + 1, .. of the row follow; positions fall by 64 * (old - select_pages).
 *
 * Every page a < c must be in the index. The attention that reads the outputs sees at most
 * kv_recall_visible_keys(select_pages, recent_pages, W) keys in a compacted row.
 *
 * Logical shapes: q BF16 [256, Hq, W, B]; positions I32 [W, B]; valid_columns I32 [B] or empty;
 * table_rows I32 [B]; tables I32 [P, B] with P = cache.block_tables.ne[0]; rows I32 [B];
 * shifted I32 [W, B]. All contiguous device tensors; outputs do not alias inputs.
 * Workspace: kv_recall_workspace_bytes.
 */
void kv_recall_select(const Tensor& q, const Tensor& positions, const Tensor& valid_columns,
                      const Tensor& table_rows, const PagedKVBatchLayerView& cache,
                      const std::uint8_t* index, float scale, std::int32_t recent_pages,
                      std::int32_t select_pages, WorkspaceArena& workspace, Tensor& tables,
                      Tensor& rows, Tensor& shifted, cudaStream_t stream);

[[nodiscard]] std::size_t kv_recall_workspace_bytes(std::int32_t pages, std::int32_t q_heads,
                                                    std::int32_t width, std::int32_t batch);

[[nodiscard]] constexpr std::uint32_t kv_recall_visible_keys(std::int32_t select_pages,
                                                             std::int32_t recent_pages,
                                                             std::int32_t width) noexcept {
    return static_cast<std::uint32_t>((select_pages + recent_pages + 1) * 64 + width);
}

} // namespace ninfer::ops
