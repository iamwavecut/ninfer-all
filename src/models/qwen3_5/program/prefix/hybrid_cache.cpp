#include "models/qwen3_5/program/prefix/hybrid_cache.h"

#include "core/device.h"
#include "core/device_wait.h"
#include "core/host_copy.h"
#include "core/paged_kv_view.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <thread>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::models::qwen3_5::detail {

using runtime::prefix_cache::CacheCostModel;
using runtime::prefix_cache::CopyState;
using runtime::prefix_cache::InsertResult;
using runtime::prefix_cache::kNoId;
using runtime::prefix_cache::NodeRef;
using runtime::prefix_cache::NodeView;
using runtime::prefix_cache::PrefixIndexConfig;
using runtime::prefix_cache::SnapshotRef;
using runtime::prefix_cache::SnapshotView;
using runtime::prefix_cache::TapPlannerConfig;

namespace {

constexpr auto kFullPage = static_cast<std::uint32_t>(kPagedKVPageSize);
// Largest single pinned allocation of the Host slab pool.
constexpr std::size_t kHostChunkBytes = std::size_t{128} << 20U;

std::span<const std::byte* const> const_records(const std::vector<std::byte*>& records) noexcept {
    return {reinterpret_cast<const std::byte* const*>(records.data()), records.size()};
}

// One stream for every rank's part of a state image. A copy may run on another device's stream,
// so a snapshot's write or restore stays one ordered sequence that one event marks, also when
// pipeline stages or tensor parallelism shard the image across devices.
RankStreams on_every_rank(cudaStream_t stream) {
    std::array<cudaStream_t, kMaxRanks> streams;
    streams.fill(stream);
    return RankStreams(std::span<const cudaStream_t>(streams));
}

} // namespace

// The worker owns allocation and unpinning in chunk order. A release store
// publishes the initialized address before the index can use any slab in the chunk.
// A refused allocation leaves the entire previously pinned prefix available.
struct HybridPrefixCache::Growth {
    std::mutex mutex;
    std::condition_variable wake;
    std::atomic<std::uint32_t> ready{0};
    std::uint32_t wanted = 0;
    bool stopped = false;
    std::thread worker;

    Growth(HybridPrefixCache& pool, const DeviceContext& device)
        : worker([this, &pool, &device] {
              try {
                  device.bind_to_current_thread();
                  std::unique_lock lock(mutex);
                  std::uint32_t allocated = 0;
                  while (true) {
                      wake.wait(lock, [&] {
                          return stopped || allocated > ready.load() || wanted > ready.load();
                      });
                      if (stopped) { return; }
                      const auto first = ready.load();
                      if (allocated > first) {
                          // The engine has unpublished every slab in this chunk.
                          const auto last = (allocated - 1U) / pool.slabs_per_chunk_;
                          lock.unlock();
                          pool.host_chunks_[last].reset();
                          lock.lock();
                          allocated = last * pool.slabs_per_chunk_;
                          continue;
                      }
                      const auto count = std::min(pool.slabs_per_chunk_, pool.config_.host_slabs - first);
                      lock.unlock();
                      auto chunk = std::make_unique<HostPages>(count * pool.host_layout_.slab_bytes);
                      chunk->pin();
                      pool.host_chunks_[first / pool.slabs_per_chunk_] = std::move(chunk);
                      lock.lock();
                      allocated = first + count;
                      ready.store(allocated);
                      wake.notify_all();
                  }
              } catch (...) {
                  std::lock_guard lock(mutex);
                  stopped = true;
                  wake.notify_all();
              }
          }) {}

    ~Growth() {
        {
            std::lock_guard lock(mutex);
            stopped = true;
        }
        wake.notify_all();
        worker.join();
    }
};

void HybridPrefixCache::anticipate_host_writes(std::uint32_t slabs) noexcept {
    if (!growth_ || growth_->ready.load() >= slabs) { return; }
    std::lock_guard lock(growth_->mutex);
    growth_->wanted = std::max(growth_->wanted, std::min(config_.host_slabs, slabs));
    growth_->wake.notify_all();
}

bool HybridPrefixCache::ensure_host_slabs(std::uint32_t end) noexcept {
    if (!growth_ || end > config_.host_slabs) { return false; }
    if (growth_->ready.load() >= end) { return true; }
    anticipate_host_writes(end);
    std::unique_lock lock(growth_->mutex);
    growth_->wake.wait(lock, [&] { return growth_->stopped || growth_->ready.load() >= end; });
    if (growth_->ready.load() >= end) { return true; }
    host_allocation_failed_ = true;
    ++counters_.host_copies_refused;
    return false;
}

std::uint64_t HybridPrefixCache::pinned_bytes() const noexcept {
    return growth_ ? std::uint64_t{growth_->ready.load()} * host_layout_.slab_bytes : 0U;
}

HybridPrefixCache::HybridPrefixCache(const DeviceContext& device, const PrefixIndexConfig& config,
                                     TapPlannerConfig taps, LogicalKVPageStore& text_pages,
                                     LogicalKVPageStore* backend_pages, StateImageStore& states,
                                     qwen3_5::StateImageDevicePool& state_pool,
                                     const HybridHostLayout& host,
                                     std::vector<HybridRestoreLayer> layers)
    : config_(config), taps_(taps), text_pages_(&text_pages), backend_pages_(backend_pages),
      states_(&states), state_pool_(&state_pool), host_layout_(host), images_(config.max_snapshots),
      layers_(std::move(layers)), produced_(device) {
    if (host.backend.has_value() != (backend_pages != nullptr)) {
        throw std::invalid_argument("hybrid Host layout does not match the backend KV pool");
    }
    const auto attention_layers   = static_cast<std::size_t>(std::count_if(
        layers_.begin(), layers_.end(), [](const HybridRestoreLayer& l) { return l.attention; }));
    const std::size_t text_planes = text_pages.physical_pool().plane_count();
    if (layers_.empty() || attention_layers == 0 || text_planes % attention_layers != 0) {
        throw std::invalid_argument("hybrid restore layers do not match the text KV planes");
    }
    planes_per_attention_layer_ = text_planes / attention_layers;
    // Pipeline stages shard the layers and tensor parallelism the heads, so the image's layers
    // end where its last shard's do.
    std::uint32_t linear_layers = 0;
    for (std::size_t shard = 0; shard < state_pool.shard_count(); ++shard) {
        linear_layers = std::max(linear_layers,
                                 state_pool.shard(shard).first_layer +
                                     static_cast<std::uint32_t>(state_pool.linear(shard).layer_count()));
    }
    for (const HybridRestoreLayer& layer : layers_) {
        if ((layer.attention && layer.index >= attention_layers) ||
            (!layer.attention && layer.index >= linear_layers)) {
            throw std::invalid_argument("hybrid restore layer index is out of range");
        }
    }
    if (config.host_slabs != 0) {
        if (host.slab_bytes == 0 || config.image_slabs != host.image_slabs) {
            throw std::invalid_argument("hybrid Host tier configuration is inconsistent");
        }
        slabs_per_chunk_ = static_cast<std::uint32_t>(
            std::max<std::size_t>(1U, kHostChunkBytes / host.slab_bytes));
        host_chunks_.resize(1U + (config.host_slabs - 1U) / slabs_per_chunk_);
        growth_ = std::make_unique<Growth>(*this, device);
        CUDA_CHECK(cudaStreamCreateWithFlags(&restore_stream_, cudaStreamNonBlocking));
    }
    blocks_.reserve(config.max_nodes);
    index_.emplace(config_, *this);
}

HybridPrefixCache::~HybridPrefixCache() {
    growth_.reset();
    // Stores referenced by the cache may already be gone; only CUDA objects are released here.
    if (restore_stream_ != nullptr) {
        (void)ninfer::wait_for_stream(restore_stream_);
        (void)cudaStreamDestroy(restore_stream_);
    }
    for (PendingWrite& write : pending_) {
        if (write.done != nullptr) {
            (void)ninfer::wait_for_event(write.done);
            (void)cudaEventDestroy(write.done);
        }
    }
    recycle_events(restore_);
    for (RestoreBatch& batch : landing_) { recycle_events(batch); }
    for (cudaEvent_t event : spare_events_) { (void)cudaEventDestroy(event); }
}

void HybridPrefixCache::set_cost(const CacheCostModel& cost) {
    config_.cost = cost;
    index_->set_cost(cost);
}

// ---- ids and references ------------------------------------------------------------------------

std::uint32_t HybridPrefixCache::allocate_block_id(HybridBlockPages pages) {
    if (!free_blocks_.empty()) {
        const std::uint32_t id = free_blocks_.back();
        free_blocks_.pop_back();
        blocks_[id] = pages;
        return id;
    }
    if (blocks_.size() >= kNoId - 1U) { throw std::overflow_error("hybrid block ids exhausted"); }
    blocks_.emplace_back(pages);
    return static_cast<std::uint32_t>(blocks_.size() - 1U);
}

void HybridPrefixCache::free_block_id(std::uint32_t id) noexcept {
    blocks_[id].reset();
    free_blocks_.push_back(id);
}

const HybridBlockPages& HybridPrefixCache::block(std::uint32_t device_id) const {
    if (device_id >= blocks_.size() || !blocks_[device_id]) {
        throw std::logic_error("hybrid block id is not registered");
    }
    return *blocks_[device_id];
}

void HybridPrefixCache::retain(const HybridBlockPages& pages, std::uint32_t text_columns,
                               std::uint32_t backend_columns) {
    const auto check = [&](LogicalKVPageStore& store, LogicalKVPageHandle page,
                           std::uint32_t columns) {
        if (!store.can_retain_reference(page, false) || !store.device_resident(page) ||
            store.committed_columns(page) < columns) {
            throw std::logic_error("hybrid cache page is not retainable");
        }
    };
    check(*text_pages_, pages.text, text_columns);
    if (pages.backend.has_value() != (backend_pages_ != nullptr)) {
        throw std::logic_error("hybrid block does not match the KV pools");
    }
    if (pages.backend) { check(*backend_pages_, *pages.backend, backend_columns); }
    const auto retain_one = [&](LogicalKVPageStore& store, LogicalKVPageHandle page,
                                std::uint32_t columns) {
        // A committed full page (or a finishing sequence's tail) receives no further writes.
        // Clearing the writer flag lets later readers pin it as an immutable source.
        if (store.writer_references(page) != 0) { store.set_writer(page, false); }
        store.retain_reference(page, false);
        if (columns != 0) { store.protect_coverage(page, columns); }
    };
    retain_one(*text_pages_, pages.text, text_columns);
    if (pages.backend) { retain_one(*backend_pages_, *pages.backend, backend_columns); }
}

void HybridPrefixCache::release(const HybridBlockPages& pages) noexcept {
    if (!text_pages_->release_reference(pages.text, false)) { std::terminate(); }
    if (pages.backend &&
        (backend_pages_ == nullptr || !backend_pages_->release_reference(*pages.backend, false))) {
        std::terminate();
    }
}

void HybridPrefixCache::adopt_destination(const HybridBlockPages& pages, std::uint32_t columns) {
    if (pages.backend.has_value() != (backend_pages_ != nullptr)) {
        throw std::logic_error("hybrid restore destination does not match the KV pools");
    }
    text_pages_->publish_transfer_destination(pages.text, false);
    text_pages_->protect_coverage(pages.text, columns);
    if (pages.backend) {
        backend_pages_->publish_transfer_destination(*pages.backend, false);
        backend_pages_->protect_coverage(*pages.backend, columns);
    }
}

// ---- blocks ------------------------------------------------------------------------------------

InsertResult HybridPrefixCache::insert_block(NodeRef parent, std::uint64_t lookup_hash,
                                             std::span<const TokenId> tokens, std::uint64_t extra,
                                             HybridBlockPages pages) {
    // Only a new node or a host-only node adopts the caller's page; a Device-resident duplicate
    // leaves it private to the caller.
    const std::optional<NodeRef> existing = index_->find_child(parent, lookup_hash, tokens, extra);
    const bool adopts      = !existing || index_->node(*existing).device == CopyState::Absent;
    const std::uint32_t id = allocate_block_id(pages);
    if (adopts) {
        try {
            retain(pages, kFullPage, kFullPage);
        } catch (...) {
            free_block_id(id);
            throw;
        }
    }
    InsertResult result;
    try {
        result = index_->insert_block(parent, lookup_hash, tokens, extra, id);
    } catch (...) {
        if (adopts) { release(pages); }
        free_block_id(id);
        throw;
    }
    if (!result.device_attached) {
        if (adopts) { release(pages); }
        free_block_id(id);
        ++counters_.blocks_duplicate;
    } else if (result.inserted) {
        ++counters_.blocks_inserted;
    } else {
        ++counters_.blocks_reattached;
    }
    return result;
}

std::uint32_t HybridPrefixCache::register_tail(HybridBlockPages pages, std::uint32_t text_columns,
                                               std::uint32_t backend_columns) {
    const std::uint32_t id = allocate_block_id(pages);
    try {
        retain(pages, text_columns, backend_columns);
    } catch (...) {
        free_block_id(id);
        throw;
    }
    return id;
}

std::uint32_t HybridPrefixCache::register_tail_copy(HybridBlockPages pages, std::uint32_t columns) {
    adopt_destination(pages, columns);
    try {
        return allocate_block_id(pages);
    } catch (...) {
        release(pages);
        throw;
    }
}

// ---- snapshot images ---------------------------------------------------------------------------

void HybridPrefixCache::attach_image(SnapshotRef snapshot, StateImageHandle image) {
    if (!index_->valid(snapshot) || snapshot.index >= images_.size() ||
        images_[snapshot.index].valid()) {
        throw std::logic_error("hybrid snapshot image binding is invalid");
    }
    images_[snapshot.index] = image;
}

StateImageHandle HybridPrefixCache::image(SnapshotRef snapshot) const {
    if (!index_->valid(snapshot) || !images_[snapshot.index].valid()) {
        throw std::logic_error("hybrid snapshot has no Device StateImage");
    }
    return images_[snapshot.index];
}

void HybridPrefixCache::take_idle_image(SnapshotRef snapshot) {
    const auto handle = image(snapshot);
    returning_image_ = snapshot;
    try {
        index_->release_idle_image(snapshot);
    } catch (...) {
        returning_image_ = {};
        throw;
    }
    returning_image_ = {};
    states_->thaw(handle);
}

bool HybridPrefixCache::reclaim_idle_image(RankStreams producers, cudaStream_t transfer) {
    const auto victim = index_->idle_victim();
    if (!victim.valid()) { return false; }
    const auto view = index_->snapshot(victim);
    if (!view.superseded && view.host == CopyState::Absent &&
        start_snapshot_host_write(victim, {}, producers, transfer)) {
        while (index_->snapshot(victim).host == CopyState::Filling && await_snapshot_write()) {}
    }
    index_->release_idle_image(victim);
    return true;
}

bool HybridPrefixCache::write_live_image(SnapshotRef snapshot, StateImageHandle source,
                                         SnapshotRef keep, RankStreams producers,
                                         cudaStream_t transfer) {
    // All producer streams precede this transfer. Wait before the lane can
    // mutate its image again. Neither the tap nor its cleanup owns the image.
    attach_image(snapshot, source);
    transient_image_ = snapshot;
    try {
        const bool started = start_snapshot_host_write(snapshot, keep, producers, transfer);
        if (started) {
            while (index_->snapshot(snapshot).host == CopyState::Filling && await_snapshot_write()) {}
        }
        index_->release_idle_image(snapshot);
        transient_image_ = {};
        return started;
    } catch (...) {
        images_[snapshot.index] = {};
        if (index_->valid(snapshot) && !index_->snapshot(snapshot).pins) {
            index_->release_idle_image(snapshot);
        }
        transient_image_ = {};
        throw;
    }
}

// ---- transfers ---------------------------------------------------------------------------------

std::byte* HybridPrefixCache::slab(std::uint32_t id) const noexcept {
    return static_cast<std::byte*>(host_chunks_[id / slabs_per_chunk_]->data()) +
           static_cast<std::size_t>(id % slabs_per_chunk_) * host_layout_.slab_bytes;
}

void HybridPrefixCache::add_copies(PageCopies& copies, const HybridBlockPages& pages,
                                   std::uint32_t slab_id) {
    std::byte* record         = slab(slab_id);
    const std::uint32_t chunk = slab_id / slabs_per_chunk_;
    copies.text_pages.push_back(text_pages_->physical(pages.text));
    copies.text_records.push_back(record);
    copies.text_groups.push_back(chunk);
    if (pages.backend) {
        copies.backend_pages.push_back(backend_pages_->physical(*pages.backend));
        copies.backend_records.push_back(record + host_layout_.backend_offset);
        copies.backend_groups.push_back(chunk);
    }
}

void HybridPrefixCache::enqueue_to_host(const PageCopies& copies, cudaStream_t stream) const {
    if (!copies.text_pages.empty()) {
        text_pages_->physical_pool().copy_to_host_records(
            copies.text_pages, copies.text_records, copies.text_groups, host_layout_.text,
            on_every_rank(stream));
    }
    if (!copies.backend_pages.empty()) {
        backend_pages_->physical_pool().copy_to_host_records(
            copies.backend_pages, copies.backend_records, copies.backend_groups,
            *host_layout_.backend, on_every_rank(stream));
    }
}

void HybridPrefixCache::enqueue_from_host(const PageCopies& copies, cudaStream_t stream) const {
    if (!copies.text_pages.empty()) {
        text_pages_->physical_pool().copy_from_host_records(const_records(copies.text_records),
                                                            copies.text_groups, copies.text_pages,
                                                            host_layout_.text,
                                                            on_every_rank(stream));
    }
    if (!copies.backend_pages.empty()) {
        backend_pages_->physical_pool().copy_from_host_records(
            const_records(copies.backend_records), copies.backend_groups, copies.backend_pages,
            *host_layout_.backend, on_every_rank(stream));
    }
}

cudaEvent_t HybridPrefixCache::take_event() {
    if (!spare_events_.empty()) {
        cudaEvent_t event = spare_events_.back();
        spare_events_.pop_back();
        return event;
    }
    cudaEvent_t event = nullptr;
    CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
    return event;
}

void HybridPrefixCache::order_after(RankStreams producers, cudaStream_t consumer) {
    // The waits capture the recorded work, so the next call may record the events again.
    produced_.record(producers);
    produced_.wait_all(consumer);
}

// ---- Host write-through ------------------------------------------------------------------------

std::optional<std::uint32_t> HybridPrefixCache::acquire_slot(
    RankStreams producers, cudaStream_t transfer, double claim) {
    // At a separate state limit, do not erase a unique Host copy just to mirror a
    // new Device copy. Compare the actual victim with Host residents on eviction.
    const auto victim = index_->spill_candidate(claim);
    if (victim.valid() && start_snapshot_host_write(victim, {}, producers, transfer)) {
        while (index_->snapshot(victim).host == CopyState::Filling && await_snapshot_write()) {}
    }
    return index_->acquire_device_slot(claim);
}

bool HybridPrefixCache::start_snapshot_host_write(SnapshotRef snapshot, SnapshotRef keep,
                                                  RankStreams producers, cudaStream_t transfer) {
    if (!host_tier() || !index_->valid(snapshot) || !images_[snapshot.index].valid()) {
        return false;
    }
    {
        const SnapshotView view = index_->snapshot(snapshot);
        if (view.host != CopyState::Absent || view.device_slot == kNoId ||
            (view.tail_len != 0 && view.tail_device_copy != CopyState::Resident)) {
            return false;
        }
    }
    index_->pin_snapshot(snapshot);
    try {
        if (!index_->begin_snapshot_host_fill(snapshot, keep)) {
            index_->unpin_snapshot(snapshot);
            return false;
        }
    } catch (...) {
        index_->unpin_snapshot(snapshot);
        throw;
    }
    const auto abandon = [&]() noexcept {
        // Copies may be in flight into the slabs; they return to the index only once idle.
        (void)ninfer::wait_for_stream(transfer);
        if (!pending_.empty() && pending_.back().snapshot == snapshot) {
            if (pending_.back().done != nullptr) { spare_events_.push_back(pending_.back().done); }
            pending_.pop_back();
        }
        index_->abort_snapshot_host_fill(snapshot);
        index_->unpin_snapshot(snapshot);
    };
    try {
        const SnapshotView view = index_->snapshot(snapshot);
        std::vector<std::byte*> segments;
        segments.reserve(host_layout_.image_slabs);
        for (std::uint32_t i = 0; i < host_layout_.image_slabs; ++i) {
            segments.push_back(slab(view.host_slabs[i]));
        }
        order_after(producers, transfer);
        state_pool_->copy_to_host_segments(states_->physical_slot(images_[snapshot.index]),
                                           segments, host_layout_.slab_bytes,
                                           on_every_rank(transfer));
        const bool write_tail = config_.host_blocks && view.tail_len != 0;
        if (write_tail) {
            write_scratch_.clear();
            add_copies(write_scratch_, block(view.tail_device),
                       view.host_slabs[host_layout_.image_slabs]);
            enqueue_to_host(write_scratch_, transfer);
        }
        PendingWrite write;
        write.snapshot = snapshot;
        write.tail     = write_tail;
        write.done     = take_event();
        pending_.push_back(std::move(write));
        CUDA_CHECK(cudaEventRecord(pending_.back().done, transfer));
        ++counters_.host_image_writes;
        counters_.host_tail_writes += write_tail ? 1U : 0U;
    } catch (const HostCopyRefused&) {
        // The snapshot stays on the Device alone.
        abandon();
        ++counters_.host_copies_refused;
        return false;
    } catch (...) {
        abandon();
        throw;
    }
    return true;
}

void HybridPrefixCache::start_block_host_writes(std::span<const NodeRef> nodes, SnapshotRef keep,
                                                double claim, RankStreams producers,
                                                cudaStream_t transfer) {
    if (!host_tier()) { return; }
    PendingWrite write;
    write_scratch_.clear();
    const auto abort_batch = [&]() noexcept {
        for (const NodeRef node : write.nodes) {
            index_->abort_host_fill(node);
            index_->unpin_node(node);
        }
        write.nodes.clear();
    };
    try {
        for (const NodeRef node : nodes) {
            if (!index_->valid(node)) { continue; }
            const NodeView view = index_->node(node);
            if (view.device != CopyState::Resident || view.host != CopyState::Absent) { continue; }
            index_->pin_node(node);
            const std::optional<std::uint32_t> slab_id = index_->begin_host_fill(node, keep, claim);
            if (!slab_id) {
                // Everything left on the Host tier is pinned or filling; retry at a later release.
                index_->unpin_node(node);
                break;
            }
            write.nodes.push_back(node);
            add_copies(write_scratch_, block(view.device_id), *slab_id);
        }
    } catch (...) {
        abort_batch();
        throw;
    }
    if (write.nodes.empty()) { return; }
    const auto abandon = [&]() noexcept {
        (void)ninfer::wait_for_stream(transfer);
        if (write.done != nullptr) { spare_events_.push_back(write.done); }
        abort_batch();
    };
    try {
        order_after(producers, transfer);
        enqueue_to_host(write_scratch_, transfer);
        write.done = take_event();
        CUDA_CHECK(cudaEventRecord(write.done, transfer));
    } catch (const HostCopyRefused&) {
        abandon();
        ++counters_.host_copies_refused;
        return;
    } catch (...) {
        abandon();
        throw;
    }
    counters_.host_block_writes += write.nodes.size();
    pending_.push_back(std::move(write));
}

void HybridPrefixCache::publish_write(PendingWrite& write) {
    for (const NodeRef node : write.nodes) {
        index_->complete_host_fill(node);
        index_->unpin_node(node);
    }
    if (write.snapshot) {
        index_->complete_snapshot_host_fill(*write.snapshot);
        index_->unpin_snapshot(*write.snapshot);
    }
    spare_events_.push_back(write.done);
    write.done = nullptr;
}

void HybridPrefixCache::poll() {
    // Every write shares the transfer stream and every restore the restore stream, so each list
    // completes in submission order.
    while (!pending_.empty()) {
        const cudaError_t status = cudaEventQuery(pending_.front().done);
        if (status == cudaErrorNotReady) { break; }
        CUDA_CHECK(status);
        publish_write(pending_.front());
        pending_.pop_front();
    }
    while (!landing_.empty()) {
        const cudaError_t status = cudaEventQuery(landing_.front().layers.back());
        if (status == cudaErrorNotReady) { break; }
        CUDA_CHECK(status);
        finish_landing(landing_.front());
        landing_.pop_front();
    }
    // Never unpublish a partially occupied chunk, including a pending copy.
    // Only the engine lowers ready. An outstanding growth request takes precedence.
    if (growth_ && index_ && config_.backup_slabs) {
        const auto keep = std::max(index_->backup_target(), index_->host_extent());
        const auto chunks = 1U + (keep - 1U) / slabs_per_chunk_;
        const auto end = std::uint64_t{chunks} * slabs_per_chunk_;
        if (end < growth_->ready.load()) {
            std::lock_guard lock(growth_->mutex);
            if (growth_->wanted <= growth_->ready.load()) {
                growth_->wanted = static_cast<std::uint32_t>(end);
                growth_->ready.store(growth_->wanted);
                growth_->wake.notify_all();
            }
        }
    }
}

bool HybridPrefixCache::await_snapshot_write() {
    // Writes complete in submission order: the blocks ahead of the snapshot come first.
    auto ahead = std::find_if(pending_.begin(), pending_.end(),
                              [](const PendingWrite& write) { return write.snapshot.has_value(); });
    if (ahead == pending_.end()) { return false; }
    for (auto count = ahead - pending_.begin() + 1; count != 0; --count) {
        CUDA_CHECK(ninfer::wait_for_event(pending_.front().done));
        publish_write(pending_.front());
        pending_.pop_front();
    }
    return true;
}

std::uint64_t HybridPrefixCache::transfer_bytes() const noexcept {
    std::uint64_t bytes = landing_bytes();
    for (const PendingWrite& write : pending_) {
        bytes += (write.nodes.size() + (write.tail ? 1U : 0U)) * host_layout_.block_payload() +
                 (write.snapshot ? host_layout_.image_payload : 0);
    }
    return bytes;
}

void HybridPrefixCache::drain() {
    while (!pending_.empty()) {
        CUDA_CHECK(ninfer::wait_for_event(pending_.front().done));
        publish_write(pending_.front());
        pending_.pop_front();
    }
    while (!landing_.empty()) {
        CUDA_CHECK(ninfer::wait_for_event(landing_.front().layers.back()));
        finish_landing(landing_.front());
        landing_.pop_front();
    }
}

// ---- Host restores -----------------------------------------------------------------------------

void HybridPrefixCache::open_restore(RankStreams producers) {
    if (!host_tier() || restore_.open) {
        throw std::logic_error("hybrid restore cannot be opened");
    }
    order_after(producers, restore_stream_);
    restore_.open = true;
}

void HybridPrefixCache::restore_block(NodeRef node, HybridBlockPages destination) {
    if (!restore_.open || restore_.submitted) {
        throw std::logic_error("hybrid restore is not open");
    }
    const NodeView view = index_->node(node);
    if (view.device != CopyState::Absent || view.host != CopyState::Resident) {
        throw std::logic_error("hybrid restore source block is not host-only");
    }
    adopt_destination(destination, kFullPage);
    const std::uint32_t id = allocate_block_id(destination);
    try {
        index_->begin_device_fill(node, id);
    } catch (...) {
        release(destination);
        free_block_id(id);
        throw;
    }
    restore_.nodes.push_back(node);
    add_copies(restore_.copies, destination, view.host_slab);
}

void HybridPrefixCache::restore_tail(SnapshotRef snapshot, HybridBlockPages destination) {
    if (!restore_.open || restore_.submitted || restore_.tail) {
        throw std::logic_error("hybrid restore is not open");
    }
    const SnapshotView view = index_->snapshot(snapshot);
    if (view.tail_len == 0 || view.tail_device_copy != CopyState::Absent ||
        view.host != CopyState::Resident) {
        throw std::logic_error("hybrid restore source tail is not host-only");
    }
    adopt_destination(destination, view.tail_len);
    const std::uint32_t id = allocate_block_id(destination);
    try {
        index_->begin_tail_device_fill(snapshot, id);
    } catch (...) {
        release(destination);
        free_block_id(id);
        throw;
    }
    restore_.tail = snapshot;
    add_copies(restore_.tail_copies, destination, view.host_slabs[host_layout_.image_slabs]);
}

void HybridPrefixCache::restore_image(SnapshotRef snapshot, std::int32_t device_slot) {
    if (!restore_.open || restore_.submitted || restore_.image) {
        throw std::logic_error("hybrid restore is not open");
    }
    if (index_->snapshot(snapshot).host != CopyState::Resident) {
        throw std::logic_error("hybrid restore source image is not on the Host tier");
    }
    if (restore_.tail && *restore_.tail != snapshot) {
        throw std::logic_error("hybrid restore mixes two snapshots");
    }
    restore_.image      = snapshot;
    restore_.image_slot = device_slot;
}

void HybridPrefixCache::submit_restore() {
    if (!restore_.open || restore_.submitted) {
        throw std::logic_error("hybrid restore is not open");
    }
    std::vector<const std::byte*> segments;
    if (restore_.image) {
        const SnapshotView view = index_->snapshot(*restore_.image);
        segments.reserve(host_layout_.image_slabs);
        for (std::uint32_t i = 0; i < host_layout_.image_slabs; ++i) {
            segments.push_back(slab(view.host_slabs[i]));
        }
    }
    const auto record = [&]() {
        cudaEvent_t event = take_event();
        try {
            CUDA_CHECK(cudaEventRecord(event, restore_stream_));
        } catch (...) {
            spare_events_.push_back(event);
            throw;
        }
        return event;
    };
    // Prelude: what activation reads (the snapshot tail) and what a pass reads outside the layer
    // stack (backend KV, the continuation hidden, DFlash local state).
    enqueue_from_host(restore_.tail_copies, restore_stream_);
    if (!restore_.copies.backend_pages.empty()) {
        backend_pages_->physical_pool().copy_from_host_records(
            const_records(restore_.copies.backend_records), restore_.copies.backend_groups,
            restore_.copies.backend_pages, *host_layout_.backend, on_every_rank(restore_stream_));
    }
    if (restore_.image) {
        state_pool_->copy_from_host_segments(
            segments, host_layout_.slab_bytes, restore_.image_slot,
            qwen3_5::StateImagePart{.kind = qwen3_5::StateImagePart::Kind::Rest},
            on_every_rank(restore_stream_));
    }
    restore_.prelude = record();
    // Then each layer's own state, in forward order, so a pass can start on the first layers
    // while later ones are still arriving.
    restore_.layers.reserve(layers_.size());
    for (const HybridRestoreLayer& layer : layers_) {
        if (layer.attention) {
            if (!restore_.copies.text_pages.empty()) {
                const std::size_t begin = layer.index * planes_per_attention_layer_;
                text_pages_->physical_pool().copy_from_host_records(
                    const_records(restore_.copies.text_records), restore_.copies.text_groups,
                    restore_.copies.text_pages, host_layout_.text, begin,
                    begin + planes_per_attention_layer_, on_every_rank(restore_stream_));
            }
        } else if (restore_.image) {
            state_pool_->copy_from_host_segments(
                segments, host_layout_.slab_bytes, restore_.image_slot,
                qwen3_5::StateImagePart{.kind  = qwen3_5::StateImagePart::Kind::LinearLayer,
                                        .layer = layer.index},
                on_every_rank(restore_stream_));
        }
        restore_.layers.push_back(record());
    }
    restore_.submitted = true;
    restore_.ticket    = next_ticket_++;
    for (const auto node : restore_.nodes) {
        if (index_->first_read(index_->node(node).host_slab)) {
            counters_.first_kv_read_bytes += host_layout_.block_payload();
        }
    }
    if (restore_.tail && index_->first_read(index_->snapshot(*restore_.tail).host_slabs.back())) {
        counters_.first_kv_read_bytes += host_layout_.block_payload();
    }
    if (restore_.image &&
        index_->first_read(index_->snapshot(*restore_.image).host_slabs.front(), config_.image_slabs)) {
        counters_.first_state_read_bytes += host_layout_.image_payload;
    }
    counters_.host_block_restores += restore_.nodes.size();
    counters_.host_tail_restores += restore_.tail ? 1U : 0U;
    counters_.host_image_restores += restore_.image ? 1U : 0U;
    restore_.bytes =
        (restore_.nodes.size() + (restore_.tail ? 1U : 0U)) * host_layout_.block_payload() +
        (restore_.image ? host_layout_.image_payload : 0U);
}

std::uint64_t HybridPrefixCache::land_restore(RankStreams consumers) {
    if (!restore_.submitted) { throw std::logic_error("hybrid restore was not submitted"); }
    for (std::size_t rank = 0; rank < consumers.size(); ++rank) {
        CUDA_CHECK(cudaStreamWaitEvent(consumers[rank], restore_.prelude, 0));
    }
    // The admission's own pins end at activation; the copies' sources and destinations stay
    // pinned by the batch until it lands.
    for (const NodeRef node : restore_.nodes) { index_->pin_node(node); }
    const std::optional<SnapshotRef> source = restore_.tail ? restore_.tail : restore_.image;
    if (source) {
        index_->pin_snapshot(*source);
        restore_.pinned_snapshot = source;
    }
    const std::uint64_t ticket = restore_.ticket;
    landing_.push_back(std::move(restore_));
    restore_ = RestoreBatch{};
    return ticket;
}

void HybridPrefixCache::detach_prefetch() {
    if (!restore_.submitted || restore_.image || restore_.tail) {
        throw std::logic_error("hybrid prefetch is not a submitted batch of blocks");
    }
    for (const NodeRef node : restore_.nodes) { index_->pin_node(node); }
    restore_.prefetch = true;
    counters_.prefetched_blocks += restore_.nodes.size();
    landing_.push_back(std::move(restore_));
    restore_ = RestoreBatch{};
}

bool HybridPrefixCache::prefetch_landing() const noexcept {
    return std::any_of(landing_.begin(), landing_.end(),
                       [](const RestoreBatch& batch) { return batch.prefetch; });
}

std::size_t HybridPrefixCache::batches_before(std::span<const NodeRef> path,
                                              SnapshotRef snapshot) const {
    for (std::size_t count = landing_.size(); count != 0; --count) {
        const RestoreBatch& batch = landing_[count - 1U];
        if (batch.tail == snapshot ||
            std::any_of(batch.nodes.begin(), batch.nodes.end(), [&](const NodeRef& node) {
                const std::uint32_t depth = index_->node(node).depth;
                return depth < path.size() && path[depth] == node;
            })) {
            return count;
        }
    }
    return 0;
}

std::uint64_t HybridPrefixCache::landing_bytes() const noexcept {
    std::uint64_t bytes = 0;
    for (const RestoreBatch& batch : landing_) { bytes += batch.bytes; }
    return bytes;
}

std::uint64_t HybridPrefixCache::landing_bytes(std::span<const NodeRef> path,
                                               SnapshotRef snapshot) const {
    const std::size_t count = batches_before(path, snapshot);
    std::uint64_t bytes     = 0;
    for (std::size_t i = 0; i < count; ++i) { bytes += landing_[i].bytes; }
    return bytes;
}

void HybridPrefixCache::settle_restores(std::span<const NodeRef> path, SnapshotRef snapshot) {
    // One restore stream completes batches in submission order: a batch's final event covers
    // every batch before it.
    if (const std::size_t count = batches_before(path, snapshot); count != 0) {
        CUDA_CHECK(ninfer::wait_for_event(landing_[count - 1U].layers.back()));
    }
    poll();
}

std::span<const cudaEvent_t>
HybridPrefixCache::restore_layer_events(std::uint64_t ticket) const noexcept {
    for (const RestoreBatch& batch : landing_) {
        if (batch.ticket == ticket) { return batch.layers; }
    }
    return {};
}

void HybridPrefixCache::order_after_restore(std::uint64_t ticket, RankStreams consumers) const {
    for (const RestoreBatch& batch : landing_) {
        if (batch.ticket != ticket) { continue; }
        for (std::size_t rank = 0; rank < consumers.size(); ++rank) {
            CUDA_CHECK(cudaStreamWaitEvent(consumers[rank], batch.layers.back(), 0));
        }
        return;
    }
}

void HybridPrefixCache::finish_landing(RestoreBatch& batch) {
    for (const NodeRef node : batch.nodes) {
        index_->complete_device_fill(node);
        index_->unpin_node(node);
    }
    if (batch.tail) { index_->complete_tail_device_fill(*batch.tail); }
    if (batch.pinned_snapshot) { index_->unpin_snapshot(*batch.pinned_snapshot); }
    recycle_events(batch);
}

void HybridPrefixCache::recycle_events(RestoreBatch& batch) noexcept {
    try {
        if (batch.prelude != nullptr) { spare_events_.push_back(batch.prelude); }
        spare_events_.insert(spare_events_.end(), batch.layers.begin(), batch.layers.end());
    } catch (...) {
        // Out of memory while recycling: release the events instead.
        if (batch.prelude != nullptr) { (void)cudaEventDestroy(batch.prelude); }
        for (cudaEvent_t event : batch.layers) { (void)cudaEventDestroy(event); }
    }
    batch.prelude = nullptr;
    batch.layers.clear();
}

void HybridPrefixCache::abort_restore() noexcept {
    if (!restore_.open) { return; }
    if (restore_stream_ != nullptr) { (void)ninfer::wait_for_stream(restore_stream_); }
    try {
        for (const NodeRef node : restore_.nodes) {
            if (index_->valid(node) && index_->node(node).device == CopyState::Filling) {
                index_->abort_device_fill(node);
            }
        }
        if (restore_.tail && index_->valid(*restore_.tail) &&
            index_->snapshot(*restore_.tail).tail_device_copy == CopyState::Filling) {
            index_->abort_tail_device_fill(*restore_.tail);
        }
    } catch (...) { std::terminate(); }
    reset_restore();
}

void HybridPrefixCache::reset_restore() noexcept {
    recycle_events(restore_);
    restore_ = RestoreBatch{};
}

// ---- recovery ----------------------------------------------------------------------------------

void HybridPrefixCache::clear() noexcept {
    branches.clear();
    // Engine-wide recovery: wait for every copy touching cache memory, then release every
    // reference so the stores end empty of cache ownership.
    if (restore_stream_ != nullptr) { (void)ninfer::wait_for_stream(restore_stream_); }
    for (PendingWrite& write : pending_) {
        if (write.done != nullptr) {
            (void)ninfer::wait_for_event(write.done);
            spare_events_.push_back(write.done);
        }
    }
    pending_.clear();
    // The index is rebuilt below, so landing batches only return their events.
    for (RestoreBatch& batch : landing_) { recycle_events(batch); }
    landing_.clear();
    reset_restore();
    for (std::optional<HybridBlockPages>& pages : blocks_) {
        if (!pages) { continue; }
        (void)text_pages_->release_reference(pages->text, false);
        if (pages->backend && backend_pages_ != nullptr) {
            (void)backend_pages_->release_reference(*pages->backend, false);
        }
        pages.reset();
    }
    blocks_.clear();
    free_blocks_.clear();
    for (StateImageHandle& image : images_) {
        if (image.valid() && states_->valid(image)) { (void)states_->release(image); }
        image = {};
    }
    index_.reset();
    try {
        index_.emplace(config_, *this);
    } catch (...) { std::terminate(); }
}

// ---- PrefixIndexBackend ------------------------------------------------------------------------

void HybridPrefixCache::release_device_block(std::uint32_t device_id) noexcept {
    if (device_id >= blocks_.size() || !blocks_[device_id]) { std::terminate(); }
    release(*blocks_[device_id]);
    free_block_id(device_id);
    ++counters_.evicted_blocks;
}

void HybridPrefixCache::release_snapshot(SnapshotRef snapshot) noexcept {
    if (on_remove && snapshot != transient_image_) { on_remove(snapshot); }
    drop_snapshot_device_image(snapshot);
}

void HybridPrefixCache::drop_snapshot_device_image(SnapshotRef snapshot) noexcept {
    if (snapshot.index >= images_.size()) { std::terminate(); }
    StateImageHandle& image = images_[snapshot.index];
    if (image.valid()) {
        if (snapshot != returning_image_ && snapshot != transient_image_ &&
            !states_->release(image)) { std::terminate(); }
        image = {};
    }
}

} // namespace ninfer::models::qwen3_5::detail
