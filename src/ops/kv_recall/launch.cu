#include "ops/kv_recall/launch.h"

#include "core/device_launch.h"
#include "ops/kv_recall/kernels.cuh"

#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

using kv_row::KvCoding;

template <class Keys>
void build(const PagedKVBatchLayerView& cache, const std::int32_t* pages, std::int32_t count,
           std::uint8_t* index, cudaStream_t stream) {
    constexpr std::int32_t kGrid = 65535;
    for (std::int32_t at = 0; at < count; at += kGrid) {
        const dim3 grid(static_cast<unsigned>(count - at < kGrid ? count - at : kGrid),
                        static_cast<unsigned>(cache.num_kv_heads));
        kv_recall::kv_recall_build_kernel<Keys><<<grid, 32 * kv_recall::kBlocks, 0, stream>>>(
            static_cast<const std::uint8_t*>(cache.k_pages.data),
            static_cast<const std::uint8_t*>(cache.k_scale_pages.data), pages + at,
            cache.num_kv_heads, index);
        CUDA_CHECK(cudaGetLastError());
    }
}

} // namespace

void kv_recall_build_launch(const PagedKVBatchLayerView& cache, const std::int32_t* pages,
                            std::int32_t count, std::uint8_t* index, cudaStream_t stream) {
    switch (cache.storage) {
    case KvCacheStorage::BFloat16:
        return build<kv_recall::Bf16Keys>(cache, pages, count, index, stream);
    case KvCacheStorage::Float16:
        return build<kv_recall::Fp16Keys>(cache, pages, count, index, stream);
    case KvCacheStorage::Bf16Packed:
        return build<kv_recall::Bf16pKeys>(cache, pages, count, index, stream);
    case KvCacheStorage::Int8Group64:
    case KvCacheStorage::RotatedInt8KeyInt4ValueGroup64:
        return build<kv_recall::CodedKeys<KvCoding::Int8G64>>(cache, pages, count, index, stream);
    case KvCacheStorage::RotatedLloyd4KeyInt4Value:
        return build<kv_recall::CodedKeys<KvCoding::Lloyd4>>(cache, pages, count, index, stream);
    case KvCacheStorage::RotatedInt4KeyInt4ValueE8:
        return build<kv_recall::CodedKeys<KvCoding::Int4E8>>(cache, pages, count, index, stream);
    case KvCacheStorage::RotatedE8RootKeyInt4Value:
        return build<kv_recall::CodedKeys<KvCoding::RootE8>>(cache, pages, count, index, stream);
    case KvCacheStorage::Fp8E4M3Row256:
    case KvCacheStorage::Fp8KeyNvfp4Value:
        return build<kv_recall::CodedKeys<KvCoding::Fp8Row>>(cache, pages, count, index, stream);
    case KvCacheStorage::Nvfp4Group16:
        return build<kv_recall::CodedKeys<KvCoding::Nvfp4G16>>(cache, pages, count, index, stream);
    default:
        throw std::invalid_argument("kv_recall: the cache format has no page index");
    }
}

void kv_recall_select_launch(const Tensor& q, const Tensor& positions, const Tensor& valid_columns,
                             const Tensor& table_rows, const PagedKVBatchLayerView& cache,
                             const std::uint8_t* index, float scale, std::int32_t recent_pages,
                             std::int32_t select_pages, const KvRecallScratch& scratch,
                             Tensor& tables, Tensor& rows, Tensor& shifted, cudaStream_t stream) {
    const auto i32 = [](const Tensor& t) { return static_cast<const std::int32_t*>(t.data); };
    const kv_recall::Rows view{i32(cache.block_tables),
                               i32(table_rows),
                               i32(positions),
                               valid_columns.data != nullptr ? i32(valid_columns) : nullptr,
                               cache.block_tables.ne[0],
                               q.ne[2],
                               recent_pages,
                               select_pages};
    const int columns = kv_recall_columns(view.width), queries = q.ne[1] * columns;
    const auto batch = static_cast<unsigned>(q.ne[3]);
    const auto blocks = [&](int unit) {
        return static_cast<unsigned>((view.pages + unit - 1) / unit);
    };
    const dim3 estimate_grid(blocks(kv_recall::kScoreWarps),
                             static_cast<unsigned>(cache.num_kv_heads), batch);
    kv_recall::kv_recall_estimate_kernel<<<estimate_grid, 32 * kv_recall::kScoreWarps, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(q.data), view, index,
        cache.num_kv_heads, q.ne[1], columns, scale, scratch.estimates);
    CUDA_CHECK(cudaGetLastError());
    kv_recall::kv_recall_total_kernel<<<dim3(static_cast<unsigned>(queries), batch), 128, 0,
                                        stream>>>(scratch.estimates, view, queries, scratch.totals);
    CUDA_CHECK(cudaGetLastError());
    kv_recall::kv_recall_score_kernel<<<dim3(blocks(128), batch), 128, 0, stream>>>(
        scratch.estimates, scratch.totals, view, queries, scratch.scores);
    CUDA_CHECK(cudaGetLastError());
    kv_recall::kv_recall_table_kernel<<<batch, kv_recall::kSelectThreads, 0, stream>>>(
        scratch.scores, view, static_cast<std::int32_t*>(tables.data),
        static_cast<std::int32_t*>(rows.data), static_cast<std::int32_t*>(shifted.data));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
