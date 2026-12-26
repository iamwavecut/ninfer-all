#pragma once

#include "core/device.h"
#include "core/paged_kv_cache.h"
#include "core/pinned_memory.h"
#include "core/tensor.h"
#include "models/qwen3_5/program/storage/kv_store.h"
#include "models/qwen3_5/state/decoder_state.h"
#include "models/qwen3_5/state/kv_recall_view.h"

#include <cstdint>
#include <vector>

namespace ninfer::models::qwen3_5::detail {

// Pages one launch of the index build takes.
inline constexpr std::int32_t kKvRecallBuildPages = 1024;

/**
 * The page index of --kv-recall (ninfer/ops/kv_recall.h) for the text cache: one record for every
 * physical page and attention layer, in the Program's persistent memory. A record describes the
 * content of the logical page that held the physical page when it was built, at that content's
 * epoch; a page whose owner or epoch has changed is built again before a round reads it.
 */
class KvRecallStore {
public:
    // `index` U8 [page bytes, pages, layers]; `build_pages` I32 [kKvRecallBuildPages].
    KvRecallStore(const Tensor& index, const Tensor& build_pages, KvRecall pages);

    [[nodiscard]] const KvRecallView& view() const noexcept { return view_; }

    [[nodiscard]] std::size_t index_bytes() const noexcept { return index_bytes_; }

    // Names the first `pages` pages of an address space, all complete, for the next build(). No
    // page may change its place before that build.
    void require(const KVAddressSpaceStore& addresses, KVAddressSpaceHandle address,
                 const DeviceKVPagePool& pool, std::uint32_t pages);

    // Forgets every record: the logical pages of the address spaces that wrote them are gone.
    void reset();

    // Enqueues the build of the named pages that have no current record. The caller synchronizes
    // the stream before the next require().
    void build(const PagedKVCache& cache, cudaStream_t stream);

private:
    struct Stamp {
        LogicalKVPageHandle page;
        std::uint64_t epoch = 0;
    };

    KvRecallView view_;
    std::size_t index_bytes_ = 0;
    Tensor build_pages_;
    std::vector<Stamp> stamps_; // by physical page
    PinnedHostBuffer pending_;  // physical pages, I32
    std::uint32_t pending_count_ = 0;
};

} // namespace ninfer::models::qwen3_5::detail
