#pragma once

#include "ninfer/base.h"
#include "runtime/prefix_cache/block_hash.h"
#include "runtime/prefix_cache/cost.h"
#include "runtime/prefix_cache/retention.h"
#include "runtime/prefix_cache/session_history.h"

#include <array>
#include <cstddef>
#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>

namespace ninfer::runtime::prefix_cache {

// Hybrid prefix cache index (docs/maintainer/hybrid-prefix-cache-spec.md §5, §6, §9).
//
// The index is host-only bookkeeping. It owns exact identity (the block tree and snapshot tails),
// residency state, pins, host slab ids, device snapshot slot ids and every eviction decision.
// Device page bundles are opaque ids supplied by the caller and returned through
// PrefixIndexBackend when the index stops referencing them. The index performs no transfers; the
// caller moves bytes and reports completion.
//
// Pins are path-wide: pinning a node pins it and every ancestor, so an unpinned node always has an
// unpinned subtree. Every active sequence pins its whole mapped path, every in-flight transfer
// pins the path of the node it touches, and pinning a snapshot pins its anchor path.

inline constexpr std::uint32_t kNoId = std::numeric_limits<std::uint32_t>::max();

struct NodeRef {
    std::uint32_t index      = kNoId;
    std::uint32_t generation = 0;

    [[nodiscard]] bool valid() const noexcept { return index != kNoId; }

    [[nodiscard]] friend bool operator==(NodeRef, NodeRef) noexcept = default;
};

struct SnapshotRef {
    std::uint32_t index      = kNoId;
    std::uint32_t generation = 0;

    [[nodiscard]] bool valid() const noexcept { return index != kNoId; }

    [[nodiscard]] friend bool operator==(SnapshotRef, SnapshotRef) noexcept = default;
};

enum class CopyState : std::uint8_t {
    Absent,
    Filling,
    Resident,
};

enum class SnapshotKind : std::uint8_t {
    Tap,
    Endpoint,
    OutputBoundary,
    // A tap at a boundary that later prompts may share across conversations: a client-named
    // breakpoint, the end of the tools or leading System/Developer block, or the divergence of
    // concurrent requests. A lineage continuing past it supersedes it only while no other
    // conversation has continued from it.
    Boundary,
};

// What moved past a superseded snapshot (§9.3).
enum class Supersession : std::uint8_t {
    // A request that resumed from it publishes a deeper tap on its path.
    Resumed,
    // The request that captured it as a tap captures a later tap of the same prompt.
    NextTap,
    // A request that resumed from it publishes its endpoint. Only an endpoint is superseded this
    // way: a next turn whose template re-renders the reply diverges from the new endpoint before
    // its end, so it resumes from the tap or boundary this request resumed from.
    Endpoint,
};

struct PrefixIndexConfig {
    // Upper bound of simultaneously indexed nodes. Every indexed node holds a device page bundle
    // or a host slab, so device pages + host slabs is sufficient.
    std::uint32_t max_nodes     = 0;
    std::uint32_t max_snapshots = 0;
    std::uint32_t host_slabs    = 0;
    // Initial target for ordinary device backups. Imports and explicit tier
    // limits always use the physical budget. Zero disables demand sizing.
    std::uint32_t backup_slabs = 0;
    bool file_backing = false;
    // Slabs per snapshot image; a snapshot with a tail needs one more slab for the tail bundle.
    std::uint32_t image_slabs           = 0;
    std::uint32_t device_snapshot_slots = 0;
    std::uint64_t block_bytes           = 0; // one block bundle (all enabled pools)
    std::uint64_t image_bytes           = 0; // one state image
    // Whether the host tier backs KV block bundles and snapshot tails. Without it the host tier
    // holds state images only: tails and blocks are unbacked and their loss removes dependants.
    bool host_blocks = true;
    CacheCostModel cost;
    // Replace demand ranking with the last hit or publication in each tier.
    bool recency_eviction = false;
    bool value_aware_demote = false;
    bool release_diverged_checkpoints = false;
    bool endpoint_anchors = true;
    // With separate capacities the remaining slabs are for KV blocks and tails only.
    std::optional<std::uint32_t> host_image_limit;
    std::optional<std::uint32_t> private_limit;
    std::optional<std::uint32_t> shared_limit;

    [[nodiscard]] std::uint32_t kv_limit() const {
        return host_slabs - host_image_limit.value_or(0) * image_slabs;
    }
};

// Physical resources the index references but does not own.
class PrefixIndexBackend {
public:
    virtual ~PrefixIndexBackend() = default;
    // Slabs are taken in ascending order. Publish ownership only after physical backing exists.
    virtual bool ensure_host_slabs(std::uint32_t /*end*/) noexcept { return true; }
    // The index dropped its last reference to this device page bundle (block or snapshot tail).
    virtual void release_device_block(std::uint32_t device_id) noexcept = 0;

    // The snapshot is being removed: every copy of its image is released. Called before the
    // snapshot reference becomes stale.
    virtual void release_snapshot(SnapshotRef /*snapshot*/) noexcept {}

    // The snapshot keeps its host image but loses its device image copy.
    virtual void drop_snapshot_device_image(SnapshotRef /*snapshot*/) noexcept {}
};

struct MatchCandidate {
    SnapshotRef snapshot;
    std::uint32_t frontier         = 0;
    std::uint32_t path_blocks      = 0; // full blocks up to and including the anchor
    std::uint32_t host_only_blocks = 0; // path blocks without a device copy (needing H2D)
    std::uint32_t filling_blocks   = 0; // path blocks another restore is still copying
    // Pages removed from the admission's evictable pool when this path and tail are pinned.
    std::uint32_t evictable_on_path = 0;
    bool tail                      = false;
    bool tail_on_device            = false;
    bool tail_filling              = false; // another restore is still copying the tail
    bool image_on_device           = false;
    std::uint64_t restore_bytes    = 0; // what resuming from it copies from the Host tier
    // What other restores copy before its own copies run and before it can be resumed: its blocks
    // and tail among them, or those restores as a whole where the caller knows their size.
    std::uint64_t landing_bytes = 0;

    // Whether part of it still arrives: it can be resumed once that restore has landed.
    [[nodiscard]] bool filling() const noexcept { return filling_blocks != 0 || tail_filling; }
};

struct MatchResult {
    std::uint32_t divergence = 0; // token match, never a restore entitlement
    std::vector<NodeRef> path;              // matched full blocks in prompt order
    std::vector<MatchCandidate> candidates; // valid snapshots, deepest first
};

struct AdmissionChoice {
    std::optional<std::size_t> candidate; // absent: root
    double predicted_seconds = 0.0;
};

struct InsertResult {
    NodeRef node;
    bool inserted = false;
    // The supplied device id now belongs to the index: a new node, or an existing host-only node
    // whose Device copy is re-established from the inserting sequence's page.
    bool device_attached = false;
};

struct PublishResult {
    SnapshotRef snapshot;
    bool created = false;
};

struct NodeView {
    std::uint32_t depth = 0;
    NodeRef parent;
    std::uint32_t device_id            = kNoId;
    CopyState device                   = CopyState::Absent;
    std::uint32_t host_slab            = kNoId;
    CopyState host                     = CopyState::Absent;
    std::uint32_t pins                 = 0;
    std::uint32_t live_snapshots_below = 0;
};

struct SnapshotView {
    NodeRef anchor;
    std::uint32_t frontier     = 0;
    std::uint32_t tail_len     = 0;
    std::uint32_t tail_device  = kNoId;
    CopyState tail_device_copy = CopyState::Absent;
    std::uint32_t device_slot  = kNoId;
    CopyState host             = CopyState::Absent;
    std::span<const std::uint32_t> host_slabs; // image slabs, then the tail slab when tail_len>0
    std::uint32_t pins = 0;
    SnapshotKind kind  = SnapshotKind::Tap;
    // GDSF rounds the decayed restore weight for this view (§9.3).
    std::uint32_t hits = 0;
    bool superseded    = false;
    bool branch_point  = false;
    // A hit came at least half a hit window after the hit or publication before it (§9.3).
    bool periodic = false;
    std::span<const TokenId> tail;
};

// Exact identity of one block, for saving the Host tier.
struct BlockIdentity {
    NodeRef parent;
    std::uint64_t lookup_hash = 0;
    std::uint64_t extra       = 0;
    std::span<const TokenId> tokens;
};

struct RestoredBlock {
    NodeRef node;
    std::uint32_t slab = kNoId;
};

struct PrefixIndexStats {
    std::uint32_t nodes                   = 0;
    std::uint32_t snapshots               = 0;
    std::uint32_t device_resident_blocks  = 0;
    std::uint32_t device_evictable_blocks = 0;
    std::uint32_t host_free_slabs         = 0;
    std::uint32_t host_images             = 0;
    std::uint32_t host_kv_slabs           = 0;
    std::uint32_t free_device_slots       = 0;
    std::uint64_t device_block_evictions  = 0;
    std::uint64_t unbacked_node_losses    = 0;
    std::uint64_t host_dead_reclaims      = 0;
    std::uint64_t host_snapshot_evictions = 0;
    std::uint64_t superseded_evictions    = 0; // of host_snapshot_evictions
    std::uint64_t device_slot_evictions   = 0;
    std::uint64_t snapshot_hits           = 0;
    double gdsf_inflation                 = 0.0;
};

class PrefixCacheIndex {
public:
    PrefixCacheIndex(const PrefixIndexConfig& config, PrefixIndexBackend& backend);

    PrefixCacheIndex(const PrefixCacheIndex&)            = delete;
    PrefixCacheIndex& operator=(const PrefixCacheIndex&) = delete;

    [[nodiscard]] const PrefixIndexConfig& config() const noexcept { return config_; }

    // Replaces the machine model used by choose() and snapshot valuation. Existing priorities
    // are refreshed.
    void set_cost(const CacheCostModel& cost);

    // ---- lookup and choice (§6.1, §6.2) -------------------------------------------------------
    // `block_hashes[b]` is block_lookup_hashes(tokens)[b]; `block_extras` is empty or one extra key
    // per full block. An exact hit needs the final hidden state for sampling.
    [[nodiscard]] MatchResult match(std::span<const TokenId> tokens,
                                    std::span<const std::uint64_t> block_hashes,
                                    std::span<const std::uint64_t> block_extras,
                                    std::uint32_t prompt_tokens, bool allow_exact = false) const;
    // Rank feasible snapshots against replay from the root or a resident graft.
    // If replay cannot fit, an empty choice means admission must wait.
    [[nodiscard]] AdmissionChoice choose(const MatchResult& match, std::uint32_t prompt_tokens,
                                         std::uint32_t base = 0, bool base_fits = true) const;
    // Records a hit on the snapshot selected for an admission. The hit counts on top of the hits
    // still counted (§9.3). A hit on a superseded snapshot shows it still serves requests. A tap
    // that a later tap of its own prompt superseded, hit by a request that diverged from that
    // prompt after it (another question about the same document, an edit), is a branch point and
    // is never superseded again. Any other superseded snapshot is retained again until its new
    // lineage moves on.
    void note_hit(SnapshotRef snapshot);
    // The strongest demand on the exact restored path. A single request
    // can hit several ancestor frontiers, so their weights never add up.
    [[nodiscard]] ReuseHeat rolling_heat(SnapshotRef snapshot, std::string_view key) const;

    // A lineage that resumed from `snapshot`, or captured it as a tap, has published a deeper
    // snapshot on the same path, so its next request resumes from that one: `snapshot` now serves
    // only requests that diverge before it. Superseded snapshots are evicted before every retained
    // one, oldest supersession first, and retained snapshots are valued against their nearest
    // retained ancestor. A branch point is never superseded, a Boundary snapshot only while no
    // other conversation has continued from it (the tree below it is a single chain), and only an
    // endpoint by Supersession::Endpoint. Keep an endpoint with distinct continuations
    // in the first block after its saved tokens. Return the hits transferred to
    // the advancing lineage once, even when its old endpoint stays as an anchor.
    ReuseHeat supersede(SnapshotRef snapshot, Supersession cause,
                        std::string_view advancing = {}, std::uint64_t order = 0);
    void admitted() noexcept { sessions_.admitted(); }
    // A private history owns its entire chain. Count the tip of each live
    // request (an empty ref for a cold admission) in place of its last saved
    // point. Shared boundaries have their own budget. False means that a
    // reader or pending write still holds a necessary victim.
    [[nodiscard]] bool trim_owners(std::span<const SnapshotRef> active);
    void publish_session(std::string_view key, std::uint64_t order, SnapshotRef endpoint,
                         std::span<const SnapshotRef> taps,
                         std::span<const NodeRef> path = {}, std::span<const TokenId> ledger = {},
                         std::uint32_t prompt_tokens = 0);
    // When two captures are pending, the earlier one can still be unpublished
    // at the time of the second capture. Transfer its credit on publication.
    void inherit_heat(SnapshotRef successor, ReuseHeat carried);

    // ---- pins -----------------------------------------------------------------------------
    // `path` is a root path (path[i] is the parent of path[i+1], path[0] a root child).
    void acquire_path(std::span<const NodeRef> path);
    // Releases pins taken by acquire_path/insert_block; nodes that become unpinned join the device
    // LRU deepest first, so deeper blocks are evicted before shallower ones.
    void release_path(std::span<const NodeRef> path);
    // Pins one node and its ancestors (in-flight transfer of that node).
    void pin_node(NodeRef node);
    void unpin_node(NodeRef node);
    // Pins one snapshot and its anchor path, so neither is evicted while it is pinned.
    void pin_snapshot(SnapshotRef snapshot);
    void unpin_snapshot(SnapshotRef snapshot);

    // ---- tree mutation (§7.6) ------------------------------------------------------------------
    [[nodiscard]] std::optional<NodeRef> find_child(NodeRef parent, std::uint64_t lookup_hash,
                                                    std::span<const TokenId> block_tokens,
                                                    std::uint64_t extra) const;
    // Inserts a committed full block owning `device_id`, device Resident, pinned once for the
    // inserting sequence. When an identical child already exists `inserted` is false; a host-only
    // existing child adopts `device_id` as its Device copy (device_attached), otherwise the caller
    // keeps its page private.
    [[nodiscard]] InsertResult insert_block(NodeRef parent, std::uint64_t lookup_hash,
                                            std::span<const TokenId> block_tokens,
                                            std::uint64_t extra, std::uint32_t device_id);

    // ---- device residency of blocks (§6.4, §9.1)
    // ------------------------------------------------- Host-only pinned node receives a device
    // page being filled from its host slab.
    void begin_device_fill(NodeRef node, std::uint32_t device_id);
    void complete_device_fill(NodeRef node);
    // Returns the device id to the backend.
    void abort_device_fill(NodeRef node);
    // Releases up to `blocks` unpinned device copies, host-backed ones first. Returns the number
    // released. An unbacked release loses the node and its subtree (§9.4).
    std::uint32_t evict_device_blocks(std::uint32_t blocks);
    // The same, releasing only host-backed copies: nothing loses its last copy.
    std::uint32_t evict_backed_device_blocks(std::uint32_t blocks);
    [[nodiscard]] std::uint32_t device_evictable_blocks() const noexcept;
    [[nodiscard]] std::uint32_t device_backed_evictable_blocks() const noexcept;
    // In eviction order, select only live blocks at risk of losing their last copy.
    [[nodiscard]] std::vector<NodeRef> pending_evictions(std::uint32_t needed) const;
    [[nodiscard]] std::uint32_t used_host_slabs() const noexcept {
        return config_.host_slabs - static_cast<std::uint32_t>(free_slabs_.size());
    }
    // Admission may also reclaim a slot image together with its tail after the LRU runs out.
    // Opportunistic cache writes and prefetch keep those pairs intact.
    [[nodiscard]] std::uint32_t admission_reclaimable_blocks() const noexcept;
    [[nodiscard]] bool evict_slot_tail();

    // ---- host residency (§9.3)
    // ------------------------------------------------------------------- Allocates a slab for a
    // device-resident pinned node (write-through destination), evicting anything but `keep` (the
    // writing lane's newest superseded tap, §9.3) and no retained snapshot with a GDSF priority
    // above `claim` (the writing lane's, retained_priority). Absent when no slab can be freed.
    [[nodiscard]] std::optional<std::uint32_t>
    begin_host_fill(NodeRef node, SnapshotRef keep = {},
                    double claim = std::numeric_limits<double>::infinity());
    void complete_host_fill(NodeRef node);
    // Count each device-originated copy once, independently for image and KV tail.
    // Imported slabs have no corresponding write on this server.
    [[nodiscard]] std::uint32_t backup_target() const noexcept { return backup_target_; }
    // A real shortfall can require KV in addition to the state working set.
    // These pages and first reads earn temporary space for the next reuse window.
    void reserve_displaced(std::uint32_t count) noexcept {
        backup_target_ += std::min(count, config_.host_slabs - backup_target_);
    }
    [[nodiscard]] std::uint32_t host_extent() const noexcept { return host_extent_; }
    bool first_read(std::uint32_t slab, std::uint32_t count = 1U) noexcept {
        if (!unread_[slab]) { return false; }
        unread_[slab] = false;
        backup_target_ += std::min(count, config_.host_slabs - backup_target_);
        return true;
    }
    void abort_host_fill(NodeRef node);
    // Allocates image slabs (+1 tail slab) for a pinned snapshot, evicting nothing worth more than
    // it and never `keep` (the writing lane's newest superseded tap). Absent when they cannot be
    // freed.
    [[nodiscard]] bool begin_snapshot_host_fill(SnapshotRef snapshot, SnapshotRef keep = {});
    void complete_snapshot_host_fill(SnapshotRef snapshot);
    void abort_snapshot_host_fill(SnapshotRef snapshot);
    // A pinned host-backed snapshot whose tail lost its Device copy receives `device_id` being
    // filled from its tail slab.
    void begin_tail_device_fill(SnapshotRef snapshot, std::uint32_t device_id);
    void complete_tail_device_fill(SnapshotRef snapshot);
    // Returns the device id to the backend.
    void abort_tail_device_fill(SnapshotRef snapshot);

    // A separate state count bounds copies, including pending writes. Once full, keep
    // new states on the device until a real eviction needs their slots.
    [[nodiscard]] bool eager_backup() const noexcept {
        if (config_.host_image_limit) { return host_images_ < *config_.host_image_limit; }
        return config_.host_slabs && (config_.backup_slabs ? host_images_ < kDefaultHostStateSlots
                                                           : free_slots_ <= 1U);
    }
    [[nodiscard]] SnapshotRef spill_candidate(double claim) const;
    // Idle lanes can lend their images to completed turns at a low explicit limit.
    // Return a physical slot for admission, keeping a complete host copy if present.
    [[nodiscard]] SnapshotRef idle_victim() const;
    void release_idle_image(SnapshotRef snapshot);

    // ---- snapshots (§5.3, §7.4, §7.7, §9.2)
    // ------------------------------------------------------- Returns a device snapshot slot for a
    // tap/endpoint destination (staging): a free one, else a superseded owner's, else the least
    // valuable Device-only owner's when the new snapshot's `claim` priority is at least its GDSF
    // priority (that snapshot is lost), else the least recently hit Host-backed owner's (which
    // keeps its Host copy). Separate state limits, recency and rebuild cost prefer redundant copies.
    [[nodiscard]] std::optional<std::uint32_t>
    acquire_device_slot(double claim = std::numeric_limits<double>::infinity());
    // GDSF priority of a new snapshot at `frontier` whose nearest retained snapshot on its path
    // is at `base_frontier` and which alone keeps the blocks between them, carrying `hits` of its
    // lineage (§9.3).
    [[nodiscard]] double estimate_priority(std::uint32_t base_frontier, std::uint32_t frontier,
                                           bool tail, ReuseHeat heat = {}) const noexcept;
    // Highest GDSF priority among the valid retained (not superseded) snapshots in `snapshots`,
    // -infinity when there is none: the claim a lane's block write-through makes for the
    // snapshots it published (begin_host_fill).
    [[nodiscard]] double retained_priority(std::span<const SnapshotRef> snapshots) const noexcept;
    // Only checkpoints created by this lane can salvage new work. A superseded
    // checkpoint still serves retries until pressure removes its last copy.
    // For a decode cancellation, pass zero to allow progress beyond the prompt.
    [[nodiscard]] bool kept_progress(std::span<const SnapshotRef> published,
                                     std::uint32_t resumed, std::uint32_t prompt_tokens) const noexcept;
    void release_device_slot(std::uint32_t slot);
    // Publishes a snapshot whose image is in staging slot `device_slot`. frontier must equal
    // 64 * (anchor depth + 1) + tail.size() (tail.size() for the root anchor). A tail requires
    // `tail_device_id`. A new snapshot starts with `hits`: those its lineage carries on from the
    // snapshot it superseded (§9.3). For a duplicate (same anchor and tail) the staging slot is
    // freed, the tail device id is released and the existing snapshot is returned with
    // created=false.
    [[nodiscard]] PublishResult publish_snapshot(NodeRef anchor, std::uint32_t frontier,
                                                 std::span<const TokenId> tail,
                                                 std::optional<std::uint32_t> tail_device_id,
                                                 std::uint32_t device_slot, SnapshotKind kind,
                                                 ReuseHeat heat = {}, bool final_hidden = false);

    // A freshly imported image starts aging on this cache's clock.
    void restore_metadata(SnapshotRef ref, std::uint32_t hits, bool branch_point, bool periodic);

    // ---- persistence ---------------------------------------------------------------------------
    // What a saved Host tier keeps: every Host-resident snapshot whose anchor path is Host-resident
    // throughout, and exactly those paths, parents before children. Other Host content is dead
    // (no snapshot can resume through it) or unreachable after a restart.
    void collect_persistable(std::vector<NodeRef>& nodes,
                             std::vector<SnapshotRef>& snapshots) const;
    [[nodiscard]] BlockIdentity block_identity(NodeRef node) const;
    // Rebuild a saved Host tier into a fresh index, parents before children and anchors before
    // their snapshots, in the selection plan_host_restore made. Nothing is evicted to make room;
    // absent means no slab, node or snapshot entry was free, or the entry already exists.
    // A single outstanding disk read can borrow free pages. They count
    // against capacity and stay invisible to lookup until verified.
    [[nodiscard]] std::span<const std::uint32_t> stage_read(std::uint32_t blocks);
    void release_read() noexcept;
    [[nodiscard]] std::optional<RestoredBlock> restore_host_block(NodeRef parent,
                                                                  std::uint64_t lookup_hash,
                                                                  std::span<const TokenId> tokens,
                                                                  std::uint64_t extra,
                                                                  std::size_t staged = kNoId);
    [[nodiscard]] std::optional<SnapshotRef>
    restore_host_snapshot(NodeRef anchor, std::uint32_t frontier, std::span<const TokenId> tail,
                          SnapshotKind kind, std::uint32_t hits, bool branch_point,
                          bool periodic, std::optional<std::uint32_t> device_tail = std::nullopt);

    // A live import pins its shared path and any snapshots it already holds while making
    // room for the rest. No unrelated active branch or transfer can be reclaimed.
    [[nodiscard]] bool reserve_import(std::uint32_t blocks, std::uint32_t snapshots,
                                      std::uint32_t tails);
    void erase_snapshot(SnapshotRef snapshot);
    void abort_import_block(NodeRef block);
    [[nodiscard]] std::vector<SnapshotRef> live_snapshots() const;

    // ---- views
    // ------------------------------------------------------------------------------------
    [[nodiscard]] bool valid(NodeRef node) const noexcept;
    [[nodiscard]] bool valid(SnapshotRef snapshot) const noexcept;
    [[nodiscard]] NodeView node(NodeRef node) const;
    [[nodiscard]] SnapshotView snapshot(SnapshotRef snapshot) const;
    [[nodiscard]] std::optional<SnapshotRef> slot_owner(std::uint32_t slot) const;
    [[nodiscard]] PrefixIndexStats stats() const noexcept;
    // Structural self-check for tests: throws std::logic_error on any invariant violation.
    void check_invariants() const;

private:
    struct Node {
        std::uint32_t generation = 0;
        bool occupied            = false;
        std::uint32_t parent     = kNoId;
        std::uint32_t depth      = 0;
        std::uint64_t hash       = 0;
        std::uint64_t extra      = 0;
        std::array<TokenId, kBlockTokens> tokens{};
        std::vector<std::uint32_t> children;
        std::vector<std::uint32_t> snapshots;
        std::uint32_t device_id  = kNoId;
        CopyState device         = CopyState::Absent;
        std::uint32_t host_slab  = kNoId;
        CopyState host           = CopyState::Absent;
        std::uint32_t pins       = 0;
        std::uint32_t live_below = 0;
        // Retained (not superseded) snapshots anchored at or below this node.
        std::uint32_t retained_below = 0;
        std::uint32_t dead_prev      = kNoId;
        std::uint32_t dead_next      = kNoId;
        bool in_dead                 = false;
    };

    struct Snapshot {
        std::uint32_t generation = 0;
        bool occupied            = false;
        std::uint32_t anchor     = kNoId; // node index, kNoId for the root
        std::uint32_t frontier   = 0;
        std::uint32_t tail_len   = 0;
        std::array<TokenId, kBlockTokens - 1> tail{};
        std::uint32_t tail_device  = kNoId;
        CopyState tail_device_copy = CopyState::Absent;
        std::uint32_t device_slot  = kNoId;
        std::vector<std::uint32_t> host_slabs;
        CopyState host                = CopyState::Absent;
        std::uint32_t pins            = 0;
        SnapshotKind kind             = SnapshotKind::Tap;
        bool final_hidden             = false;
        ReuseHeat heat;
        SessionTarget session;
        double value                  = 0.0; // GDSF C / Z
        double priority_base          = 0.0; // GDSF inflation at the last publication or hit
        std::uint64_t last_hit_tick   = 0;
        bool superseded               = false;
        std::uint64_t superseded_tick = 0;
        // Superseded by a later tap of the prompt that captured it: no request has resumed from
        // it since, so a hit comes from a request that diverged from that prompt after it.
        bool superseded_by_next_tap = false;
        // Such a hit happened: requests branch here, so it is never superseded again.
        bool branch_point = false;
        // A hit came at least half of hit_window_ after the hit or publication before it:
        // requests return to it after a pause instead of asking in one burst.
        bool periodic = false;
        // Nearest snapshot above this one on its path (kNoId: none), whatever its state, and the
        // snapshots whose nearest one this is.
        std::uint32_t ancestor = kNoId;
        std::vector<std::uint32_t> dependents;
    };

    enum class SlotState : std::uint8_t { Free, Staging, Owned };

    // Device LRU entries: node i is entry i, snapshot tail j is entry max_nodes + j.
    struct LruLink {
        std::uint32_t prev = kNoId;
        std::uint32_t next = kNoId;
        std::uint8_t list  = 0xff; // 0 backed, 1 unbacked, 0xff absent
    };

    struct LruList {
        std::uint32_t head  = kNoId;
        std::uint32_t tail  = kNoId;
        std::uint32_t count = 0;
    };

    [[nodiscard]] Node& require(NodeRef node);
    [[nodiscard]] const Node& require(NodeRef node) const;
    [[nodiscard]] Snapshot& require(SnapshotRef snapshot);
    [[nodiscard]] const Snapshot& require(SnapshotRef snapshot) const;
    [[nodiscard]] NodeRef ref_of_node(std::uint32_t index) const noexcept;
    [[nodiscard]] SnapshotRef ref_of_snapshot(std::uint32_t index) const noexcept;
    [[nodiscard]] static std::uint64_t child_key(std::uint32_t parent,
                                                 std::uint64_t lookup_hash) noexcept;

    [[nodiscard]] bool snapshot_valid(const Snapshot& snapshot) const noexcept;
    [[nodiscard]] bool tail_matches(const Snapshot& snapshot,
                                    std::span<const TokenId> prompt) const noexcept;

    void pin_path_from(std::uint32_t node);
    void unpin_path_from(std::uint32_t node, bool deepest_first_order);
    void refresh_node(std::uint32_t node);
    void refresh_tail(std::uint32_t snapshot);

    struct SlotVictims {
        std::uint32_t superseded = kNoId;
        std::uint32_t backed     = kNoId;
        std::uint32_t unbacked   = kNoId;
    };
    [[nodiscard]] bool reclaimable_tail(std::uint32_t slot) const noexcept;
    [[nodiscard]] SlotVictims slot_victims(bool tails_only) const;
    void drop_device_image(std::uint32_t slot);
    std::uint32_t evict_device_entries(std::uint32_t blocks, bool unbacked);
    void lru_remove(std::uint32_t entry);
    void lru_append(std::uint32_t entry, std::uint8_t list);
    [[nodiscard]] std::uint32_t lru_pop(std::uint8_t list);

    void dead_remove(std::uint32_t node);
    void dead_append(std::uint32_t node);

    [[nodiscard]] bool host_fits(std::uint32_t count, std::uint32_t images) const;
    void release_host_image(Snapshot& snapshot);
    [[nodiscard]] bool make_host_room(std::uint32_t count, std::uint32_t images,
                                       std::uint32_t protect_snapshot,
                                      std::uint32_t keep_snapshot, double claim);
    [[nodiscard]] bool take_free_slabs(std::uint32_t count, std::vector<std::uint32_t>& out,
                                       std::uint32_t images = 0);
    // Evicts dead KV, superseded snapshots, then retained snapshots in GDSF order until `count`
    // slabs are free, but neither protected snapshot and no retained snapshot with a priority
    // above `claim`. A snapshot still complete on the Device gives up only its Host copy.
    [[nodiscard]] bool allocate_slabs(std::uint32_t count, std::vector<std::uint32_t>& out,
                                      std::uint32_t protect_snapshot, std::uint32_t keep_snapshot,
                                      double claim);
    void free_slab(std::uint32_t slab);

    void remove_snapshot(std::uint32_t snapshot);
    // Snapshot ancestry: `above` lies on `below`'s path at a smaller frontier.
    [[nodiscard]] bool on_path(const Snapshot& above, const Snapshot& below) const noexcept;
    // Whether the tree branches below the snapshot's frontier (another conversation continued
    // from its prefix).
    [[nodiscard]] bool shared_below(const Snapshot& snapshot) const noexcept;
    [[nodiscard]] std::uint32_t find_ancestor(std::uint32_t snapshot) const noexcept;
    void link_snapshot(std::uint32_t snapshot);
    void unlink_snapshot(std::uint32_t snapshot);
    [[nodiscard]] std::vector<std::uint32_t>& dependents_of(std::uint32_t snapshot) noexcept;
    [[nodiscard]] std::uint32_t retained_ancestor(std::uint32_t snapshot) const noexcept;
    // Retained snapshots whose nearest retained ancestor is `snapshot` (through superseded ones).
    void collect_retained_dependents(std::uint32_t snapshot, std::vector<std::uint32_t>& out) const;
    void adjust_retained(std::uint32_t anchor, int delta);
    // Revalues the snapshots whose value depends on `snapshot` being retained.
    void revalue_around(std::uint32_t snapshot, std::span<const std::uint32_t> dependents);
    // Next snapshot to give up its Host slabs (host_only) or its index entry: the oldest
    // superseded one, otherwise the GDSF minimum, never `protect` or `keep`. kNoId when every
    // candidate is protected.
    [[nodiscard]] std::uint32_t pick_victim(bool host_resident, std::uint32_t protect,
                                            std::uint32_t keep = kNoId, bool need_kv = false) const;
    void remove_subtree(std::uint32_t node);
    void release_node_storage(std::uint32_t node);
    void drop_node_device_copy(std::uint32_t node);
    void drop_node_host_copy(std::uint32_t node);
    void adjust_live(std::uint32_t anchor, int delta);
    // Every Device residency and slot-state change goes through these so the gauges stats()
    // reports stay O(1): the Engine publishes statistics after every decode round.
    void set_device(Node& node, CopyState state) noexcept;
    void set_slot(std::uint32_t slot, SlotState state) noexcept;
    // Recomputes the snapshot's GDSF value C / Z.
    [[nodiscard]] double footprint(const Snapshot& snapshot) const noexcept;
    void update_priority(std::uint32_t snapshot);
    // Whole restore equivalents after exponential decay.
    [[nodiscard]] std::uint32_t counted_hits(const Snapshot& snapshot) const noexcept;
    // GDSF H = L at the last publication or hit + (1 + counted hits) * C / Z.
    [[nodiscard]] double priority(const Snapshot& snapshot) const noexcept;
    [[nodiscard]] double retention_value(double saved, double bytes) const noexcept;

    SessionHistory sessions_;
    PrefixIndexConfig config_;
    PrefixIndexBackend* backend_ = nullptr;

    std::vector<Node> nodes_;
    std::vector<std::uint32_t> free_nodes_;
    std::unordered_multimap<std::uint64_t, std::uint32_t> children_;
    std::vector<std::uint32_t> root_children_;
    std::vector<std::uint32_t> root_snapshots_;
    // Snapshots with no snapshot above them.
    std::vector<std::uint32_t> top_snapshots_;

    std::vector<Snapshot> snapshots_;
    std::vector<std::uint32_t> free_snapshots_;

    std::vector<LruLink> lru_links_;
    std::array<LruList, 2> lru_{};

    std::uint32_t dead_head_ = kNoId;
    std::uint32_t dead_tail_ = kNoId;

    std::vector<std::uint32_t> free_slabs_;
    std::vector<std::uint32_t> staged_;
    std::vector<bool> unread_;
    std::vector<bool> allocated_;
    std::uint32_t host_extent_ = 0;
    std::uint32_t backup_target_ = 0;
    std::uint32_t backup_floor_ = 0;
    std::uint64_t next_decay_ = 0;
    void advance_clock(std::uint32_t work) noexcept;
    std::uint32_t host_images_ = 0;
    std::vector<SlotState> slot_state_;
    std::vector<std::uint32_t> slot_owner_;

    std::uint32_t node_count_      = 0;
    std::uint32_t snapshot_count_  = 0;
    // Only explicit owner limits need the compact set of occupied entries.
    // The host tier may have space for many more images than the limit.
    struct Owner {
        std::uint32_t position = 0;
        std::uint32_t children = 0;
    };
    void add_owner(std::uint32_t index);
    void drop_owner(std::uint32_t index);
    std::vector<Owner> owners_;
    std::vector<std::uint32_t> occupied_;
    std::uint32_t boundaries_ = 0;
    std::uint32_t device_resident_ = 0;
    std::uint32_t free_slots_      = 0;
    std::uint64_t tick_            = 0;
    // Each published block costs one tick and each image costs image_slabs.
    // The decay window covers a third of the combined block capacity.
    std::uint64_t clock_           = 0;
    std::uint64_t hit_window_      = 1;
    double inflation_              = 0.0;
    PrefixIndexStats counters_;
};

// ---- restore planning (§5.5) -------------------------------------------------------------------
// A saved snapshot as the restore plan sees it.
struct SavedSnapshotShape {
    // Index of its anchor among the saved blocks; -1 for the root.
    std::int32_t anchor    = -1;
    std::uint32_t frontier = 0;
    // Host slabs it takes: the image's, plus one for a tail.
    std::uint32_t slabs = 0;
    std::uint32_t hits  = 0;
};

struct HostRestorePlan {
    std::vector<bool> blocks;
    std::vector<bool> snapshots;
    // Host slabs the chosen entries take.
    std::uint64_t slabs = 0;
};

// Chooses what an empty Host tier of `host_slabs` restores from a saved one: everything when it
// fits. Otherwise snapshots are taken greedily by the GDSF density of §9.3 without its
// time-dependent base — (1 + hits) times the prefill a restore saves from the root, per byte of
// image, tail and the unselected part of its path. Skip candidates that do not fit.
// In recency mode the last fitting record wins. Save in increasing order of last use.
// Each selected block is on a retained snapshot's path. `block_parents` lists every saved
// block's parent index (-1 for the root), parents first.
[[nodiscard]] HostRestorePlan plan_host_restore(std::span<const std::int32_t> block_parents,
                                                std::span<const SavedSnapshotShape> snapshots,
                                                std::uint64_t host_slabs,
                                                const PrefixIndexConfig& config);

} // namespace ninfer::runtime::prefix_cache
