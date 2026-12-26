#include "ninfer/ops/kv_recall.h"

#include "core/arena.h"
#include "core/sealed_kv.h"
#include "ops/kv_recall/launch.h"

#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

void require(bool condition, const char* what) {
    if (!condition) { throw std::invalid_argument(std::string("kv_recall: ") + what); }
}

void require_i32(const Tensor& tensor, std::int32_t ne0, std::int32_t ne1, const char* name) {
    if (tensor.dtype != DType::I32 || tensor.ne[0] != ne0 || tensor.ne[1] != ne1 ||
        tensor.ne[2] != 1 || tensor.ne[3] != 1 || !tensor.is_contiguous() ||
        tensor.data == nullptr) {
        throw std::invalid_argument(std::string("kv_recall: ") + name +
                                    " has the wrong shape or layout");
    }
}

void require_cache(const PagedKVBatchLayerView& cache) {
    require(kv_recall_supports(cache.storage), "the cache format has no page index");
    require(cache.head_dim == kKvRecallWidth && cache.num_kv_heads > 0 && cache.page_stride == 1,
            "heads of 256 values on one device");
}

constexpr std::size_t aligned(std::size_t bytes) { return (bytes + 255) / 256 * 256; }

} // namespace

bool kv_recall_supports(KvCacheStorage storage) noexcept {
    return !kv_storage_sealed(storage) && storage != KvCacheStorage::Mxfp8;
}

std::size_t kv_recall_workspace_bytes(std::int32_t pages, std::int32_t q_heads, std::int32_t width,
                                      std::int32_t batch) {
    const std::size_t queries =
        std::size_t(q_heads) * std::size_t(detail::kv_recall_columns(width)) * std::size_t(batch);
    return aligned(queries * std::size_t(pages) * sizeof(float)) +
           aligned(queries * sizeof(float)) +
           aligned(std::size_t(pages) * std::size_t(batch) * sizeof(float));
}

void kv_recall_build(const PagedKVBatchLayerView& cache, const Tensor& pages, std::uint8_t* index,
                     cudaStream_t stream) {
    require_cache(cache);
    require_i32(pages, pages.ne[0], 1, "pages");
    require(index != nullptr, "no index");
    if (pages.ne[0] <= 0) { return; }
    detail::kv_recall_build_launch(cache, static_cast<const std::int32_t*>(pages.data), pages.ne[0],
                                   index, stream);
}

void kv_recall_select(const Tensor& q, const Tensor& positions, const Tensor& valid_columns,
                      const Tensor& table_rows, const PagedKVBatchLayerView& cache,
                      const std::uint8_t* index, float scale, std::int32_t recent_pages,
                      std::int32_t select_pages, WorkspaceArena& workspace, Tensor& tables,
                      Tensor& rows, Tensor& shifted, cudaStream_t stream) {
    require_cache(cache);
    require(index != nullptr, "no index");
    require(recent_pages > 0 && select_pages > 0, "at least one recent and one selected page");
    const std::int32_t pages = cache.block_tables.ne[0], heads = q.ne[1], width = q.ne[2],
                       batch = q.ne[3];
    require(q.dtype == DType::BF16 && q.ne[0] == kKvRecallWidth && q.is_contiguous() &&
                q.data != nullptr && heads > 0 && heads % cache.num_kv_heads == 0 && width > 0 &&
                batch > 0,
            "q must be BF16 [256, Hq, W, B]");
    require_i32(cache.block_tables, pages, cache.block_tables.ne[1], "block_tables");
    require_i32(positions, width, batch, "positions");
    require_i32(table_rows, batch, 1, "table_rows");
    if (valid_columns.data != nullptr) { require_i32(valid_columns, batch, 1, "valid_columns"); }
    require_i32(tables, pages, batch, "tables");
    require_i32(rows, batch, 1, "rows");
    require_i32(shifted, width, batch, "shifted positions");

    const auto scope = workspace.scope();
    const std::size_t queries =
        std::size_t(heads) * std::size_t(detail::kv_recall_columns(width)) * std::size_t(batch);
    detail::KvRecallScratch scratch;
    scratch.estimates = static_cast<float*>(
        workspace.alloc_bytes(queries * std::size_t(pages) * sizeof(float)).data);
    scratch.totals = static_cast<float*>(workspace.alloc_bytes(queries * sizeof(float)).data);
    scratch.scores = static_cast<float*>(
        workspace.alloc_bytes(std::size_t(pages) * std::size_t(batch) * sizeof(float)).data);
    detail::kv_recall_select_launch(q, positions, valid_columns, table_rows, cache, index, scale,
                                    recent_pages, select_pages, scratch, tables, rows, shifted,
                                    stream);
}

} // namespace ninfer::ops
