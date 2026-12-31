#pragma once

#include "core/device.h"
#include "core/host_page_feeder.h"
#include "core/host_pages.h"
#include "core/startup.h"
#include "models/qwen3_5/program/prefix/hybrid_host_layout.h"
#include "models/qwen3_5/program/storage/kv_store.h"
#include "models/qwen3_5/program/storage/state_store.h"
#include "models/qwen3_5/state/state_image.h"
#include "ninfer/types_fwd.h"
#include "runtime/prefix_cache/branch_history.h"
#include "runtime/prefix_cache/prefix_index.h"
#include "runtime/prefix_cache/tap_planner.h"

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <deque>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::models::qwen3_5::detail {

// Physical binding of the hybrid prefix index (docs/maintainer/hybrid-prefix-cache-spec.md) to
// the Program's KV page stores, StateImage store and pinned Host slab pool. The index decides;
// this class holds the references behind its opaque ids and moves the bytes its decisions imply.
//
// - A block id owns one non-writer reference on a committed full Main page (and on the matching
//   backend page when a backend pool is enabled). Snapshot tails use the same id space.
// - A snapshot owns one immutable StateImage while its image is on the Device (the index reports a
//   device slot). Its Host copy lives in index-owned slabs, so dropping the Device copy releases
//   the StateImage and restoring it copies the slabs into a caller-reserved Device slot.
// - Host writes run on the transfer stream after every rank's queued work. Host restores run
//   on a dedicated restore stream so they overlap write-through traffic and compute.

// A snapshot inside the first block hangs from the root, whose key carries no block extra, so the
// adapter key cannot tell its prompts apart: only prompts without adapter scales keep or resume
// from one.
inline bool root_snapshot_allowed(const std::array<std::uint64_t, 2>& lora_key,
                           std::uint32_t anchor_blocks) noexcept {
    return anchor_blocks != 0 || lora_key == std::array<std::uint64_t, 2>{};
}

struct HybridBlockPages {
    LogicalKVPageHandle text;
    std::optional<LogicalKVPageHandle> backend;
};

struct HybridCacheCounters {
    std::uint64_t admissions          = 0;
    std::uint64_t snapshot_hits       = 0;
    std::uint64_t reused_tokens       = 0;
    std::uint64_t blocks_inserted     = 0;
    std::uint64_t blocks_reattached   = 0;
    std::uint64_t blocks_duplicate    = 0;
    std::uint64_t taps_created        = 0;
    std::uint64_t taps_skipped        = 0;
    std::uint64_t endpoints_created   = 0;
    std::uint64_t host_image_writes   = 0;
    std::uint64_t host_block_writes   = 0;
    std::uint64_t host_copies_refused = 0; // to or from the Host tier, for want of memory
    std::uint64_t host_pin_waits      = 0; // a copy waited for the Host tier to grow
    std::uint64_t host_image_restores = 0;
    std::uint64_t host_block_restores = 0; // prefetched blocks included
    std::uint64_t prefetched_blocks   = 0;
    std::uint64_t host_tail_restores  = 0;
    std::uint64_t host_tail_writes    = 0;
    std::uint64_t evicted_blocks      = 0;
};

// One layer of the model's forward pass, in execution order, as a restore sees it: whether it
// reads a full-attention layer's KV planes or a linear-attention layer's recurrent state, and its
// index among layers of that kind.
struct HybridRestoreLayer {
    bool attention      = false;
    std::uint32_t index = 0;
};

// Outcome of saving or loading the Host tier (--prefix-cache-file).
struct HybridPersistResult {
    bool ok = false;
    // Why nothing was saved or loaded (missing file, incompatible fingerprint, I/O error).
    std::string message;
    std::uint64_t blocks    = 0;
    std::uint64_t snapshots = 0;
    std::uint64_t bytes     = 0;
    double seconds          = 0.0;
    // Load only: the file's entries and the Host tier bytes they all take, against this tier.
    // A tier smaller than the file restores the snapshots it values most (plan_host_restore).
    std::uint64_t saved_blocks        = 0;
    std::uint64_t saved_snapshots     = 0;
    std::uint64_t required_host_bytes = 0;
    std::uint64_t host_bytes          = 0;
};

class HybridPrefixCache final : public runtime::prefix_cache::PrefixIndexBackend {
public:
    HybridPrefixCache(const DeviceContext& device,
                      const runtime::prefix_cache::PrefixIndexConfig& config,
                      runtime::prefix_cache::TapPlannerConfig taps, LogicalKVPageStore& text_pages,
                      LogicalKVPageStore* backend_pages, StateImageStore& states,
                      qwen3_5::StateImageDevicePool& state_pool, const HybridHostLayout& host,
                      std::vector<HybridRestoreLayer> layers,
                      const StartupObserver& observer = {});
    ~HybridPrefixCache() override;

    std::function<void(runtime::prefix_cache::SnapshotRef)> on_remove;

    HybridPrefixCache(const HybridPrefixCache&)            = delete;
    HybridPrefixCache& operator=(const HybridPrefixCache&) = delete;

    [[nodiscard]] runtime::prefix_cache::PrefixCacheIndex& index() noexcept { return *index_; }

    [[nodiscard]] const runtime::prefix_cache::PrefixCacheIndex& index() const noexcept {
        return *index_;
    }

    [[nodiscard]] const runtime::prefix_cache::TapPlannerConfig& taps() const noexcept {
        return taps_;
    }

    runtime::prefix_cache::BranchHistory branches;

    [[nodiscard]] HybridCacheCounters& counters() noexcept { return counters_; }

    [[nodiscard]] const HybridCacheCounters& counters() const noexcept { return counters_; }

    [[nodiscard]] bool host_tier() const noexcept { return !host_chunks_.empty(); }
    [[nodiscard]] bool host_import() const noexcept {
        return host_tier() && config_.host_blocks && config_.host_image_limit != 0U;
    }

    // Host memory the tier holds so far.
    [[nodiscard]] std::uint64_t pinned_bytes() const noexcept {
        return std::uint64_t{pinned_slabs_} * host_layout_.slab_bytes;
    }

    // Asks for the Host memory of `slabs` more slabs than are in use, without waiting for it.
    void prepare_host_slabs(std::uint64_t slabs);
    // Whether the next `count` slabs have memory, or the host has none for more; asks for it.
    [[nodiscard]] bool host_slabs_ready(std::uint32_t count);

    [[nodiscard]] const HybridHostLayout& host_layout() const noexcept { return host_layout_; }
    [[nodiscard]] std::byte* slab(std::uint32_t id) const noexcept;

    // Replaces the admission/eviction machine model (the Engine's calibrated context costs).
    void set_cost(const runtime::prefix_cache::CacheCostModel& cost);

    // ---- blocks -------------------------------------------------------------------------------
    // Inserts a committed full block. The cache takes references on `pages` only when the index
    // keeps them (a new node, or a host-only node regaining its Device copy); otherwise the caller
    // keeps its page private. The returned node is pinned once for the caller either way.
    [[nodiscard]] runtime::prefix_cache::InsertResult
    insert_block(runtime::prefix_cache::NodeRef parent, std::uint64_t lookup_hash,
                 std::span<const TokenId> tokens, std::uint64_t extra, HybridBlockPages pages);

    // Registers a snapshot tail bundle whose pages the caller hands over after its last write
    // (references taken now); returns its device id. `backend_columns` is the backend page's own
    // committed extent (MTP backend KV trails the text frontier by one token).
    [[nodiscard]] std::uint32_t register_tail(HybridBlockPages pages, std::uint32_t text_columns,
                                              std::uint32_t backend_columns);
    // Registers a snapshot tail bundle materialized as transfer destinations and filled by a
    // stream-ordered copy; the cache adopts the pages as its only references.
    [[nodiscard]] std::uint32_t register_tail_copy(HybridBlockPages pages, std::uint32_t columns);

    [[nodiscard]] const HybridBlockPages& block(std::uint32_t device_id) const;

    // ---- snapshot images ----------------------------------------------------------------------
    // Binds the immutable Device StateImage behind a published snapshot.
    void attach_image(runtime::prefix_cache::SnapshotRef snapshot, StateImageHandle image);
    [[nodiscard]] StateImageHandle image(runtime::prefix_cache::SnapshotRef snapshot) const;

    // A worker with no spare state images can lend an idle lane's endpoint to the
    // index and take it back at activation. A transient tap only borrows a read.
    void take_idle_image(runtime::prefix_cache::SnapshotRef snapshot);
    bool write_live_image(runtime::prefix_cache::SnapshotRef snapshot, StateImageHandle source,
                          runtime::prefix_cache::SnapshotRef keep, RankStreams producers,
                          cudaStream_t transfer);
    bool reclaim_idle_image(RankStreams producers, cudaStream_t transfer);

    // ---- Host write-through (§9.3) --------------------------------------------------------------
    [[nodiscard]] std::optional<std::uint32_t>
    acquire_slot(RankStreams producers, cudaStream_t transfer, double claim);
    // Copies a Device-resident snapshot (image and tail) to Host slabs, evicting nothing worth
    // more than it and never `keep` (the lane's newest superseded tap, §9.3). Returns false when
    // there is no Host tier, no slabs could be freed or the driver refused the copy
    // (HostCopyRefused). The snapshot is pinned until the copy completes.
    bool start_snapshot_host_write(runtime::prefix_cache::SnapshotRef snapshot,
                                   runtime::prefix_cache::SnapshotRef keep, RankStreams producers,
                                   cudaStream_t transfer);
    // Copies every Device-only node of `nodes` to a Host slab in one batch, evicting anything but
    // `keep` (the lane's newest superseded tap, §9.3) and no retained snapshot with a GDSF
    // priority above `claim` (the lane's snapshots, PrefixCacheIndex::retained_priority). Nodes
    // are pinned until the copy completes. Stops early when the Host tier cannot free a slab, and
    // copies none when the driver refuses the batch.
    void start_block_host_writes(std::span<const runtime::prefix_cache::NodeRef> nodes,
                                 runtime::prefix_cache::SnapshotRef keep, double claim,
                                 RankStreams producers, cudaStream_t transfer);
    // Publishes every completed Host write. Non-blocking.
    void poll();
    // Waits for the oldest snapshot on its way to Host memory and publishes it, with the blocks
    // submitted before it. False where no snapshot is on its way.
    [[nodiscard]] bool await_snapshot_write();

    // Nodes and snapshots stay pinned while a Host write or a landing restore is in flight. When
    // those pins are all that stands between the pools and a request, waiting a few milliseconds
    // for the copies is the right answer, not a blocked admission or a truncated lease.
    [[nodiscard]] bool transfers_pending() const noexcept {
        return !pending_.empty() || !landing_.empty();
    }

    // The bytes those copies move.
    [[nodiscard]] std::uint64_t transfer_bytes() const noexcept;

    // Waits for every Host write and landing restore and publishes them.
    void drain();

    // ---- Host restores (one admission staged at a time) --------------------------------------
    // Opens a restore batch ordered after every rank's queued work (Device destinations may have
    // been read by earlier kernels). Destination pages are materialized transfer destinations; the
    // cache publishes them as its own references immediately and the index keeps their nodes
    // Filling until the batch lands.
    void open_restore(RankStreams producers);
    void restore_block(runtime::prefix_cache::NodeRef node, HybridBlockPages destination);
    void restore_tail(runtime::prefix_cache::SnapshotRef snapshot, HybridBlockPages destination);
    void restore_image(runtime::prefix_cache::SnapshotRef snapshot, std::int32_t device_slot);
    // Enqueues the batch in the order a forward pass reads it: a prelude (the snapshot tail, every
    // backend page, and the image's continuation hidden and DFlash state), then each model layer's
    // KV planes or recurrent state, recording an event after the prelude and after every layer.
    // Throws HostCopyRefused (core/host_copy.h) where the driver has no memory for a copy; the
    // caller then calls abort_restore().
    void submit_restore();

    [[nodiscard]] bool restore_open() const noexcept { return restore_.open; }

    [[nodiscard]] bool restore_pending() const noexcept { return restore_.submitted; }

    // Hands the submitted batch to the admission that staged it without waiting for the copies:
    // every rank's stream waits for the prelude (activation's own Device work reads it), and the
    // returned ticket names the per-layer events the lane's first prefill pass waits on. The batch
    // keeps its nodes and snapshot pinned, and its nodes Filling, until poll() or drain() sees it
    // land.
    [[nodiscard]] std::uint64_t land_restore(RankStreams consumers);
    // Per-layer events of a landing batch, in model layer order; empty once it has landed.
    [[nodiscard]] std::span<const cudaEvent_t>
    restore_layer_events(std::uint64_t ticket) const noexcept;
    // Orders every rank's stream after every copy of a landing batch (a lane released before its
    // first prefill pass returns a state slot the batch may still be writing).
    void order_after_restore(std::uint64_t ticket, RankStreams consumers) const;
    // Waits for any submitted copies of the staged batch and returns every destination.
    void abort_restore() noexcept;

    void count_refused_restore() noexcept { ++counters_.host_copies_refused; }

    // Hands a submitted batch of blocks to the cache without a consumer: a prefetch for a request
    // still waiting (spec §6.6). Its nodes stay Filling and pinned until poll() sees it land.
    void detach_prefetch();
    // Whether a prefetch batch may still be landing.
    [[nodiscard]] bool prefetch_landing() const noexcept;
    // The bytes of every batch that is landing: what a new restore waits behind.
    [[nodiscard]] std::uint64_t landing_bytes() const noexcept;
    // The bytes that land up to the end of the last batch that copies a block of `path` or the
    // tail of `snapshot`: what a request that resumes from them waits for. 0 when none does.
    [[nodiscard]] std::uint64_t landing_bytes(std::span<const runtime::prefix_cache::NodeRef> path,
                                              runtime::prefix_cache::SnapshotRef snapshot) const;
    // Waits for those batches and publishes them.
    void settle_restores(std::span<const runtime::prefix_cache::NodeRef> path,
                         runtime::prefix_cache::SnapshotRef snapshot);

    // Releases every reference the cache holds. The index is rebuilt empty.
    void clear() noexcept;

    // ---- persistence (hybrid_persist.cpp) -------------------------------------------------------
    // Writes every Host-backed snapshot and the block paths it anchors on to `path` (through a
    // temporary file renamed into place). Requires no restore or write in flight. Once `abandoned`
    // reports a request, at the latest after the slab being written, the temporary file is
    // deleted and the previous file stays.
    [[nodiscard]] HybridPersistResult save(const std::filesystem::path& path,
                                           std::string_view fingerprint,
                                           const CancellationView& abandoned) const;
    // Rebuilds a saved Host tier into this empty cache when the file's fingerprint and geometry
    // match. A mismatch or damaged file loads nothing; a smaller Host tier restores the snapshots
    // it values most and only their paths, reading nothing else. Reading a file whose header
    // matches publishes StartupPhase::PrefixCacheLoad to `observer`.
    [[nodiscard]] HybridPersistResult load(const std::filesystem::path& path,
                                           std::string_view fingerprint,
                                           const StartupObserver& observer);

    // PrefixIndexBackend
    void release_device_block(std::uint32_t device_id) noexcept override;
    void release_snapshot(runtime::prefix_cache::SnapshotRef snapshot) noexcept override;
    void drop_snapshot_device_image(runtime::prefix_cache::SnapshotRef snapshot) noexcept override;
    std::uint32_t back_host_slabs(std::uint32_t end) override;

private:
    struct PendingWrite {
        std::vector<runtime::prefix_cache::NodeRef> nodes;
        std::optional<runtime::prefix_cache::SnapshotRef> snapshot;
        bool tail        = false;
        cudaEvent_t done = nullptr;
    };

    // Copies between pages and Host slab records. A record's group is the pinned chunk holding
    // its slab: a strided transfer never joins records of two chunks.
    struct PageCopies {
        std::vector<DeviceKVPageHandle> text_pages;
        std::vector<std::byte*> text_records;
        std::vector<std::uint32_t> text_groups;
        std::vector<DeviceKVPageHandle> backend_pages;
        std::vector<std::byte*> backend_records;
        std::vector<std::uint32_t> backend_groups;

        void clear() noexcept {
            text_pages.clear();
            text_records.clear();
            text_groups.clear();
            backend_pages.clear();
            backend_records.clear();
            backend_groups.clear();
        }
    };

    struct RestoreBatch {
        bool open            = false;
        bool submitted       = false;
        std::uint64_t ticket = 0;
        std::vector<runtime::prefix_cache::NodeRef> nodes;
        std::optional<runtime::prefix_cache::SnapshotRef> tail;
        // The snapshot whose Host image lands in `image_slot`.
        std::optional<runtime::prefix_cache::SnapshotRef> image;
        std::int32_t image_slot = -1;
        PageCopies copies;
        PageCopies tail_copies;
        cudaEvent_t prelude = nullptr;
        // One per model layer; the last marks the whole batch.
        std::vector<cudaEvent_t> layers;
        // Pins a landing batch holds on its snapshot (tail or image source) until it lands.
        std::optional<runtime::prefix_cache::SnapshotRef> pinned_snapshot;
        // Copies blocks for a waiting request; no lane waits on its events.
        bool prefetch       = false;
        std::uint64_t bytes = 0;
    };

    // How many batches of `landing_` have to land before `path` and the tail of `snapshot` are
    // on the Device.
    [[nodiscard]] std::size_t batches_before(std::span<const runtime::prefix_cache::NodeRef> path,
                                             runtime::prefix_cache::SnapshotRef snapshot) const;

    [[nodiscard]] std::uint32_t allocate_block_id(HybridBlockPages pages);
    void free_block_id(std::uint32_t id) noexcept;
    void retain(const HybridBlockPages& pages, std::uint32_t text_columns,
                std::uint32_t backend_columns);
    void release(const HybridBlockPages& pages) noexcept;
    void adopt_destination(const HybridBlockPages& pages, std::uint32_t columns);
    void add_copies(PageCopies& copies, const HybridBlockPages& pages, std::uint32_t slab_id);
    void enqueue_to_host(const PageCopies& copies, cudaStream_t stream) const;
    void enqueue_from_host(const PageCopies& copies, cudaStream_t stream) const;
    [[nodiscard]] cudaEvent_t take_event();
    void order_after(RankStreams producers, cudaStream_t consumer);
    void publish_write(PendingWrite& write);
    void recycle_events(RestoreBatch& batch) noexcept;
    void reset_restore() noexcept;
    // Marks a landed batch's copies resident and drops its pins.
    void finish_landing(RestoreBatch& batch);

    runtime::prefix_cache::PrefixIndexConfig config_;
    runtime::prefix_cache::TapPlannerConfig taps_;
    LogicalKVPageStore* text_pages_            = nullptr;
    LogicalKVPageStore* backend_pages_         = nullptr;
    StateImageStore* states_                   = nullptr;
    qwen3_5::StateImageDevicePool* state_pool_ = nullptr;
    HybridHostLayout host_layout_;
    [[nodiscard]] std::size_t chunk_bytes(std::size_t chunk) const noexcept;
    // Asks the feeder for the chunks that hold the slabs below `end` and are not under way.
    void ask_host_slabs(std::uint32_t end);
    // Takes the chunks the feeder pinned, waiting for `bytes` of them.
    void adopt_host_chunks(std::size_t bytes = 0);

    // The Host slab pool, in chunks of whole slabs. A slab never crosses chunks, and every copy
    // record carries its chunk as its group, so a strided copy run never spans two chunks (two
    // records of different chunks would otherwise form a run). On native Linux the pool pins a
    // reserve at startup and `feeder_` pins the next chunks before copies need them. Where the
    // driver queues every device copy behind the others (serialized_copy_queue), startup pins the
    // whole budget: pinned memory there counts against shared GPU memory, which the engine
    // divides at startup.
    std::vector<std::unique_ptr<HostPages>> host_chunks_;
    std::uint32_t slabs_per_chunk_ = 0;
    std::uint32_t pinned_slabs_    = 0; // the slabs below it have memory
    std::uint32_t asked_slabs_     = 0; // those the feeder has pinned or will
    std::uint32_t reserve_slabs_   = 0; // kept pinned beyond those in use
    std::unique_ptr<HostPageFeeder> feeder_;
    cudaStream_t restore_stream_   = nullptr;
    std::vector<std::optional<HybridBlockPages>> blocks_;
    std::vector<std::uint32_t> free_blocks_;
    std::vector<StateImageHandle> images_;
    runtime::prefix_cache::SnapshotRef returning_image_;
    runtime::prefix_cache::SnapshotRef transient_image_;
    std::deque<PendingWrite> pending_;
    // Restore order within one forward pass, and the text KV planes each attention layer owns.
    std::vector<HybridRestoreLayer> layers_;
    // Marks what each rank has queued before a Host write or a restore starts.
    RankFenceSet produced_;
    std::size_t planes_per_attention_layer_ = 0;
    RestoreBatch restore_;
    // Batches handed to their lanes whose copies may still be in flight, in submission order (one
    // restore stream).
    std::deque<RestoreBatch> landing_;
    std::uint64_t next_ticket_ = 1;
    std::vector<cudaEvent_t> spare_events_;
    PageCopies write_scratch_;
    HybridCacheCounters counters_;
    std::optional<runtime::prefix_cache::PrefixCacheIndex> index_;
};

} // namespace ninfer::models::qwen3_5::detail
