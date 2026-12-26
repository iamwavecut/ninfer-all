#include "models/qwen3_5/program/storage/kv_recall.h"

#include "ninfer/ops/kv_recall.h"

#include <algorithm>
#include <cstddef>
#include <stdexcept>

namespace ninfer::models::qwen3_5::detail {

KvRecallStore::KvRecallStore(const Tensor& index, const Tensor& build_pages, KvRecall pages)
    : view_{.index       = static_cast<std::uint8_t*>(index.data),
            .layer_bytes = static_cast<std::size_t>(index.ne[0]) *
                           static_cast<std::size_t>(index.ne[1]),
            .pages       = pages},
      index_bytes_(index.bytes()), build_pages_(build_pages), stamps_(static_cast<std::size_t>(index.ne[1])),
      pending_(static_cast<std::size_t>(index.ne[1]) * sizeof(std::int32_t)) {}

void KvRecallStore::require(const KVAddressSpaceStore& addresses, KVAddressSpaceHandle address,
                            const DeviceKVPagePool& pool, std::uint32_t pages) {
    auto* const pending = static_cast<std::int32_t*>(pending_.data());
    for (std::uint32_t page = 0; page < pages; ++page) {
        const std::int32_t physical = pool.physical_index(addresses.physical_page(address, page));
        const Stamp current{addresses.logical_page(address, page),
                            addresses.content_epoch(address, page)};
        Stamp& stamp = stamps_[static_cast<std::size_t>(physical)];
        if (stamp.page == current.page && stamp.epoch == current.epoch) { continue; }
        stamp                      = current;
        pending[pending_count_++] = physical;
    }
}

void KvRecallStore::reset() {
    std::ranges::fill(stamps_, Stamp{});
    pending_count_ = 0;
}

void KvRecallStore::build(const PagedKVCache& cache, cudaStream_t stream) {
    const auto* const pending = static_cast<const std::int32_t*>(pending_.data());
    for (std::uint32_t first = 0; first < pending_count_;) {
        const std::uint32_t count = std::min<std::uint32_t>(
            pending_count_ - first, static_cast<std::uint32_t>(build_pages_.ne[0]));
        Tensor pages = build_pages_.slice(0, 0, static_cast<std::int32_t>(count));
        CUDA_CHECK(cudaMemcpyAsync(pages.data, pending + first, pages.bytes(),
                                   cudaMemcpyHostToDevice, stream));
        for (std::uint32_t layer = 0; layer < cache.layers(); ++layer) {
            ops::kv_recall_build(cache.batch_layer_view(layer), pages, view_.layer(layer), stream);
        }
        first += count;
    }
    pending_count_ = 0;
}

} // namespace ninfer::models::qwen3_5::detail
