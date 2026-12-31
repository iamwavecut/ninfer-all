#include "runtime/prefix_cache/branch_history.h"
#include "runtime/prefix_cache/block_hash.h"
#include "runtime/prefix_cache/prefix_index.h"
#include "runtime/prefix_cache/branch_record.h"
#include "runtime/prefix_cache/tap_planner.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <limits>
#include <optional>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace ninfer;
using namespace ninfer::runtime::prefix_cache;

namespace {

void require(bool value, const std::string& message) {
    if (!value) { throw std::runtime_error(message); }
}

template <class F>
void require_throws(F&& f, const std::string& message) {
    try {
        f();
    } catch (const std::exception&) { return; }
    throw std::runtime_error("expected an exception: " + message);
}

class RecordingBackend final : public PrefixIndexBackend {
public:
    std::uint32_t pin_limit = kNoId;
    bool ensure_host_slabs(std::uint32_t end) noexcept override { return end <= pin_limit; }

    void release_device_block(std::uint32_t id) noexcept override {
        released.push_back(id);
        live.erase(id);
    }

    std::uint32_t allocate() {
        const std::uint32_t id = next++;
        live.insert(id);
        return id;
    }

    std::vector<std::uint32_t> released;
    std::set<std::uint32_t> live;
    std::uint32_t next = 1;
};

PrefixIndexConfig small_config(std::uint32_t host_slabs = 64, std::uint32_t slots = 2) {
    PrefixIndexConfig config;
    config.max_nodes                 = 256;
    config.max_snapshots             = 32;
    config.host_slabs                = host_slabs;
    config.image_slabs               = 4;
    config.device_snapshot_slots     = slots;
    config.block_bytes               = 1U << 20U;
    config.image_bytes               = 4U << 20U;
    config.cost.token_seconds        = 1.0e-4;
    config.cost.h2d_bytes_per_second = 50.0e9;
    return config;
}

std::vector<TokenId> make_tokens(std::uint32_t count, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<TokenId> tokens(count);
    for (TokenId& token : tokens) { token = static_cast<TokenId>(rng() % 50000U); }
    return tokens;
}

// Inserts every full block of `tokens` below the root as one sequence would, returning its path.
std::vector<NodeRef> insert_sequence(PrefixCacheIndex& index, RecordingBackend& backend,
                                     const std::vector<TokenId>& tokens) {
    const auto hashes = block_lookup_hashes(tokens, {});
    std::vector<NodeRef> path;
    NodeRef parent;
    for (std::size_t b = 0; b < hashes.size(); ++b) {
        const std::span<const TokenId> block(tokens.data() + b * kBlockTokens, kBlockTokens);
        const std::uint32_t id    = backend.allocate();
        const InsertResult result = index.insert_block(parent, hashes[b], block, 0, id);
        require(result.inserted == result.device_attached || !result.inserted,
                "a new node must own its device id");
        if (!result.device_attached) { backend.release_device_block(id); }
        path.push_back(result.node);
        parent = result.node;
    }
    index.check_invariants();
    return path;
}

SnapshotRef publish_tap(PrefixCacheIndex& index, NodeRef anchor) {
    const auto slot = index.acquire_device_slot();
    require(slot.has_value(), "no device slot for a tap");
    const std::uint32_t frontier = (index.node(anchor).depth + 1U) * kBlockTokens;
    const PublishResult result =
        index.publish_snapshot(anchor, frontier, {}, std::nullopt, *slot, SnapshotKind::Tap);
    require(result.created, "tap snapshot not created");
    index.check_invariants();
    return result.snapshot;
}

// Publishes a snapshot at `frontier` of `tokens`, whose full blocks are `path`; a frontier inside
// a block takes its tail from that block's tokens.
SnapshotRef publish_at(PrefixCacheIndex& index, RecordingBackend& backend,
                       const std::vector<NodeRef>& path, const std::vector<TokenId>& tokens,
                       std::uint32_t frontier, SnapshotKind kind, bool final_hidden = false) {
    const std::uint32_t full = frontier / kBlockTokens;
    const std::uint32_t tail = frontier % kBlockTokens;
    const auto slot          = index.acquire_device_slot();
    require(slot.has_value(), "no device slot for a snapshot");
    std::optional<std::uint32_t> tail_id;
    if (tail != 0) { tail_id = backend.allocate(); }
    const PublishResult result = index.publish_snapshot(
        full == 0 ? NodeRef{} : path[full - 1], frontier,
        std::span<const TokenId>(tokens.data() + static_cast<std::size_t>(full) * kBlockTokens,
                                 tail),
        tail_id, *slot, kind, {}, final_hidden);
    require(result.created, "snapshot not created");
    index.check_invariants();
    return result.snapshot;
}

void backup_node(PrefixCacheIndex& index, NodeRef node) {
    index.pin_node(node);
    const auto slab = index.begin_host_fill(node);
    require(slab.has_value(), "no slab for a block backup");
    index.complete_host_fill(node);
    index.unpin_node(node);
    index.check_invariants();
}

void backup_snapshot(PrefixCacheIndex& index, SnapshotRef snapshot) {
    index.pin_snapshot(snapshot);
    require(index.begin_snapshot_host_fill(snapshot), "no slabs for a snapshot backup");
    index.complete_snapshot_host_fill(snapshot);
    index.unpin_snapshot(snapshot);
    index.check_invariants();
}

void test_staged_read() {
    RecordingBackend backend;
    auto config = small_config(7);
    config.host_image_limit = 1;
    PrefixCacheIndex index(config, backend);
    require(index.stage_read(4).empty(), "a read must respect the split state reserve");
    const auto pages = index.stage_read(3);
    require(pages.size() == 3 && index.stats().host_free_slabs == 4,
            "a disk read must occupy real free host pages");
    index.check_invariants();
    const auto tokens = make_tokens(kBlockTokens, 82);
    const auto hash = block_lookup_hashes(tokens, {}).front();
    require(!index.restore_host_block({}, hash, tokens, 0), "unverified pages cannot be reused");
    const auto id = pages[1];
    const auto block = index.restore_host_block({}, hash, tokens, 0, 1);
    require(block && block->slab == id, "the verified page must transfer without a second copy");
    index.release_read();
    require(index.stats().host_free_slabs == 6 && index.node(block->node).host_slab == id,
            "short fallback must return only the unused pages");
    require(index.stage_read(2).size() == 2, "cancelled pages must be reusable");
    index.release_read();
    index.release_read();
    require(index.stats().host_free_slabs == 6, "cancellation must return each page once");
    index.check_invariants();
}

void test_disk_replay_cost() {
    CacheCostModel cost;
    cost.chunk_tokens          = 128;
    cost.token_seconds         = 0.001;
    cost.h2d_bytes_per_second  = 1.0e6;
    cost.transfer_batch_seconds = 0;
    require(cost.disk_read_budget(0, 100, 120, 20000) > 0.079 &&
                cost.disk_read_budget(0, 100, 120, 20000) < 0.081,
            "disk time must exclude the time to transfer restored data");
    require(cost.disk_read_budget(95, 100, 120, 20000) == 0 &&
                cost.disk_read_budget(100, 100, 120, 0) == 0 &&
                cost.disk_read_budget(120, 100, 120, 0) == 0 &&
                cost.disk_read_budget(0, 120, 120, 0) == 0,
            "a disk restore cannot pay for work already covered by a resident prefix");
    require(cost.disk_read_budget(0, 100, 120, 20000, 0.081) == 0 &&
                cost.disk_read_budget(0, 100, 120, 20000, 0.03) < 0.051,
            "host import and device transfer must both fit the gain");
    const auto long_read = cost.disk_read_budget(0, 30000, 31000, 20000);
    cost.chunk_tokens = 4096;
    require(long_read > 29.97 && long_read < 29.99 &&
                long_read == cost.disk_read_budget(0, 30000, 31000, 20000),
            "the replay gain must span all saved chunks on long prompts");
}

void test_deferred_backups() {
    RecordingBackend backend;
    PrefixCacheIndex index(small_config(32, 4), backend);
    const auto tokens = make_tokens(193, 81);
    const auto path = insert_sequence(index, backend, tokens);
    const auto s = publish_at(index, backend, path, tokens, 193, SnapshotKind::Endpoint);
    require(!index.eager_backup() && index.pending_evictions(3).empty(),
            "a pinned path or a spare state triggered an early transfer");
    index.release_path(path);
    require(index.pending_evictions(0).empty() &&
                index.pending_evictions(1) == std::vector<NodeRef>{path.back()},
            "one missing block must not duplicate a full conversation");
    backend.pin_limit = 1;
    backup_node(index, path.back());
    require(index.pending_evictions(1).empty(), "a backed page already covers this demand");
    index.pin_snapshot(s);
    require(!index.begin_snapshot_host_fill(s), "physical pin refusal must prevent publication");
    index.unpin_snapshot(s);
    require(index.used_host_slabs() == 1 && index.snapshot(s).host == CopyState::Absent,
            "refused state leaked storage or became visible");
    index.check_invariants();
    require(index.host_extent() == 1, "failed pin left an occupied chunk");
    backend.pin_limit = 32;
    backup_snapshot(index, s);
    const auto state = index.snapshot(s);
    const auto block = index.node(path.back()).host_slab;
    require(index.first_read(block) && !index.first_read(block) &&
                index.first_read(state.host_slabs.front()) &&
                !index.first_read(state.host_slabs.front()) &&
                index.first_read(state.host_slabs.back()) &&
                !index.first_read(state.host_slabs.back()),
            "repeated restores counted the same host copy twice");
    require(index.evict_backed_device_blocks(1) == 1 && index.valid(s) &&
                index.node(path.back()).device == CopyState::Absent,
            "a staged eviction broke the checkpoint");
    index.check_invariants();
}

void test_unread_state_budget() {
    RecordingBackend backend;
    auto config = small_config(64, 1);
    config.backup_slabs = 2 * config.image_slabs;
    PrefixCacheIndex index(config, backend);
    for (unsigned i = 0; i < 10; ++i) {
        const auto tokens = make_tokens(128, i);
        const auto path = insert_sequence(index, backend, tokens);
        if (const auto victim = index.spill_candidate(1.0); victim.valid()) {
            index.pin_snapshot(victim);
            if (index.begin_snapshot_host_fill(victim)) {
                index.complete_snapshot_host_fill(victim);
            }
            index.unpin_snapshot(victim);
        }
        (void)publish_tap(index, path.back());
        index.release_path(path);
        require(index.used_host_slabs() == std::min(i, 2U) * config.image_slabs,
                "unread checkpoints grew past the device working set");
        index.check_invariants();
    }
}

void test_deferred_interior_state() {
    RecordingBackend backend;
    auto config = small_config(32, 2);
    config.backup_slabs = 8;
    PrefixCacheIndex index(config, backend);
    const auto tokens = make_tokens(256, 91);
    const auto path = insert_sequence(index, backend, tokens);
    const auto early = publish_at(index, backend, path, tokens, 64, SnapshotKind::Tap);
    const auto late = publish_at(index, backend, path, tokens, 192, SnapshotKind::Tap);
    (void)index.supersede(early, Supersession::NextTap);
    index.release_path(path);
    require(index.spill_candidate(1.0) == early, "a later tap hid an unbacked edit point");
    backup_snapshot(index, early);
    const auto slot = index.acquire_device_slot(1.0);
    require(slot && index.valid(early) && index.valid(late) &&
                index.snapshot(early).device_slot == kNoId &&
                index.snapshot(early).host == CopyState::Resident,
            "taking a slot destroyed the earlier checkpoint");
    index.release_device_slot(*slot);
    auto slab = index.snapshot(early).host_slabs.front();
    require(index.backup_target() == 8 && index.first_read(slab, config.image_slabs) &&
                !index.first_read(slab, config.image_slabs) && index.backup_target() == 12,
            "a readback must extend the working set only once per copy");
    index.reserve_displaced(2);
    require(index.backup_target() == 14, "displaced pages consumed the state reserve");
    const auto window = (config.max_nodes - 1U) / 3U;
    for (unsigned round = 0; round < 4; ++round) {
        const auto other = insert_sequence(index, backend, make_tokens(window * kBlockTokens, round));
        index.release_path(other);
        require(index.evict_device_blocks(window) >= window, "cannot rotate the working set");
        require(index.backup_target() == 8U + (6U >> (round + 1U)),
                "cold work must age host demand down to its original target");
        index.check_invariants();
    }
}

void test_history_limits() {
    RecordingBackend backend;
    auto config = small_config(32, 12);
    config.private_limit = 2;
    config.shared_limit = 1;
    PrefixCacheIndex index(config, backend);
    const auto left = make_tokens(321, 71);
    auto right = left;
    right[196] += 1;
    const auto a = insert_sequence(index, backend, left);
    const auto b = insert_sequence(index, backend, right);
    const auto common = publish_at(index, backend, a, left, 129, SnapshotKind::Tap);
    const auto shared = publish_at(index, backend, b, right, 191, SnapshotKind::Boundary);
    const auto old = publish_at(index, backend, a, left, 210, SnapshotKind::Tap);
    const auto end = publish_at(index, backend, a, left, 321, SnapshotKind::Endpoint);
    const auto branch = publish_at(index, backend, b, right, 321, SnapshotKind::Endpoint);
    require(index.trim_owners({}) && index.valid(common) && index.valid(old) &&
                index.valid(end) && index.valid(branch),
            "intermediate checkpoints must not consume extra private owners");
    require(index.trim_owners(std::array{end, branch}) && index.valid(old),
            "a continuation counted twice when its request became active");
    index.pin_snapshot(old);
    require(!index.trim_owners(std::array{branch, SnapshotRef{}}) &&
                index.valid(old) && index.valid(end), "a reader lost part of its branch");
    index.unpin_snapshot(old);
    require(index.trim_owners(std::array{branch, SnapshotRef{}}) &&
                !index.valid(old) && !index.valid(end) && index.valid(common) &&
                index.valid(shared) && index.valid(branch),
            "cold admission did not release exactly one private history");
    const auto other = publish_at(index, backend, b, right, 255, SnapshotKind::Boundary);
    index.pin_snapshot(shared);
    require(index.trim_owners(std::array{branch, branch}) && index.valid(shared) &&
                !index.valid(other) && index.valid(branch),
            "a shared limit evicted a pinned boundary or a private history");
    index.unpin_snapshot(shared);
    require(index.trim_owners(std::array{SnapshotRef{}, SnapshotRef{}}) &&
                index.valid(shared) && !index.valid(common) && !index.valid(branch),
            "cold lanes must leave only the separately budgeted shared boundary");
    index.check_invariants();
}

void test_idle_restore_under_pressure() {
    RecordingBackend backend;
    // One large state occupies a dedicated slot. Advancing a shared
    // KV clock by its byte size would expire the hit in two captures.
    auto config = small_config(37, 2);
    config.image_slabs = 37;
    config.image_bytes = 37U << 20U;
    config.host_image_limit = 1;
    config.host_blocks = false;
    PrefixCacheIndex index(config, backend);
    const auto tokens = make_tokens(640, 45);
    const auto path = insert_sequence(index, backend, tokens);
    const auto base = publish_at(index, backend, path, tokens, 512, SnapshotKind::Boundary);
    backup_snapshot(index, base);
    index.release_idle_image(base);
    const auto tip = publish_at(index, backend, path, tokens, 528, SnapshotKind::Endpoint);
    index.note_hit(tip);
    index.release_idle_image(tip);
    require(!index.valid(tip) && index.snapshot(base).hits == 1,
            "taking an idle state lost the demand for the remaining prefix");

    // Neither a copy retry nor a second short extension is another restore.
    const auto next = publish_at(index, backend, path, tokens, 560, SnapshotKind::Tap);
    index.pin_snapshot(next);
    for (unsigned i = 0; i < 8; ++i) {
        require(!index.begin_snapshot_host_fill(next), "a retry displaced its only fallback");
    }
    index.unpin_snapshot(next);
    index.release_idle_image(next);
    const auto other = make_tokens(576, 71);
    const auto branch = insert_sequence(index, backend, other);
    const auto cold = publish_at(index, backend, branch, other, 576, SnapshotKind::Boundary);
    index.pin_snapshot(cold);
    require(!index.begin_snapshot_host_fill(cold) && index.snapshot(base).hits == 1,
            "a cold prompt displaced a recently restored conversation");
    index.unpin_snapshot(cold);

    // Advance the clock by processing unrelated content. The cold prompt
    // can now replace the older, shorter checkpoint.
    const auto work = insert_sequence(index, backend, make_tokens(64 * 64, 42));
    require(index.snapshot(base).hits == 0, "idle demand did not decay with work");
    backup_snapshot(index, cold);
    require(!index.valid(base), "the cold conversation could never enter the host tier");
    index.release_path(work);
    index.release_path(branch);
    index.release_path(path);
    index.check_invariants();
}

void test_idle_image_handoff() {
    RecordingBackend backend;
    auto config = small_config(4, 1);
    config.host_image_limit = 1;
    config.host_blocks = false;
    PrefixCacheIndex index(config, backend);
    const auto tokens = make_tokens(193, 24);
    const auto path = insert_sequence(index, backend, tokens);
    const auto publish = [&](unsigned at) {
        return publish_at(index, backend, path, tokens, at, SnapshotKind::Endpoint);
    };
    const auto first = publish(129);
    index.pin_snapshot(first);
    require(!index.idle_victim().valid(), "a staged admission lost its source");
    require_throws([&] { index.release_idle_image(first); }, "hand off a pinned image");
    index.unpin_snapshot(first);
    require(index.idle_victim() == first, "cancellation leaked a pin");
    const auto page = index.snapshot(first).tail_device;
    index.release_idle_image(first);
    require(!index.valid(first) && !backend.live.contains(page),
            "an unbacked idle endpoint must release its partial page");

    const auto next = publish(130);
    backup_snapshot(index, next);
    const auto tail = index.snapshot(next).tail_device;
    index.release_idle_image(next);
    require(index.snapshot(next).host == CopyState::Resident &&
                index.snapshot(next).device_slot == kNoId && backend.live.contains(tail),
            "taking a backed state lost its device tail");
    const auto last = publish(193);
    require(index.idle_victim() == last, "state-only backup consumed an idle lane");
    index.erase_snapshot(next);
    require(!backend.live.contains(tail), "a device tail outlived its host image");
    const auto ids = std::span<const TokenId>(tokens).subspan(128, 2);
    require_throws([&] {
        (void)index.restore_host_snapshot(path[1], 130, ids, SnapshotKind::Tap, 1, false, false);
    }, "a state-only import must supply its partial page");
    const auto restored_tail = backend.allocate();
    const auto restored = index.restore_host_snapshot(path[1], 130, ids, SnapshotKind::Tap,
                                                      1, false, false, restored_tail);
    require(restored && index.snapshot(*restored).tail_device == restored_tail &&
                index.snapshot(*restored).host_slabs.size() == config.image_slabs,
            "restoring a host checkpoint duplicated its device tail");
    index.check_invariants();
    index.erase_snapshot(*restored);
    require(!backend.live.contains(restored_tail), "a restored device tail leaked");
    index.check_invariants();
}

void test_split_pressure() {
    RecordingBackend backend;
    auto config = small_config(8, 2);
    config.host_image_limit = 2;
    config.host_blocks = false;
    PrefixCacheIndex index(config, backend);
    const auto publish = [&](unsigned seed) {
        const auto tokens = make_tokens(129, seed);
        const auto path = insert_sequence(index, backend, tokens);
        return publish_at(index, backend, path, tokens, 129, SnapshotKind::Endpoint);
    };
    const auto first = publish(1);
    backup_snapshot(index, first);
    const auto second = publish(2);
    require(index.eager_backup(), "the second host slot should be usable");
    backup_snapshot(index, second);
    require(!index.eager_backup() && !index.spill_candidate(1.0).valid(),
            "a redundant device copy does not require another host write");
    const auto third = publish(3);
    const auto fourth = publish(4);
    require(index.valid(first) && index.valid(second) && index.valid(third) && index.valid(fourth),
            "an eager backup displaced a unique state before both tiers filled");
    require(!index.spill_candidate(0.0).valid() && !index.acquire_device_slot(0.0),
            "a zero-value tap evicted an image or forced an unnecessary spill");
    index.pin_snapshot(third);
    require(!index.spill_candidate(1.0).valid(),
            "equal replay value cannot pay for a blocking host write");
    index.note_hit(fourth);
    const auto candidate = index.spill_candidate(1.0);
    require(candidate == fourth, "spill selected a pinned image");
    auto slow = config.cost;
    slow.d2h_bytes_per_second = 1000;
    index.set_cost(slow);
    require(!index.spill_candidate(1.0).valid(), "a slow host write costs more than replay");
    index.set_cost(config.cost);
    backup_snapshot(index, candidate);
    const auto fifth = publish(5);
    require(index.valid(third) && index.valid(fourth) && index.valid(fifth) &&
                (index.valid(first) != index.valid(second)),
            "spill must release exactly one state across the two tiers");
    index.unpin_snapshot(third);
    index.check_invariants();
}

void test_separate_host_capacities() {
    RecordingBackend backend;
    auto config = small_config(6, 3);
    config.host_image_limit = 1;
    PrefixCacheIndex index(config, backend);
    const auto tokens = make_tokens(193, 91);
    const auto path = insert_sequence(index, backend, tokens);
    const auto first = publish_tap(index, path[0]);
    const auto second = publish_tap(index, path[1]);
    backup_node(index, path[0]);
    backup_node(index, path[1]);
    require(!index.begin_host_fill(path[2]), "a block borrowed an empty image slot");
    index.pin_snapshot(first);
    require(index.begin_snapshot_host_fill(first), "image cannot use its reserved space");
    require(index.stats().host_images == 1 && index.stats().host_kv_slabs == 2,
            "a pending image was charged against the block budget");
    index.abort_snapshot_host_fill(first);
    require(index.stats().host_images == 0 && index.stats().host_kv_slabs == 2,
            "an aborted image changed the block budget or leaked a slot");
    backup_snapshot(index, first);
    index.note_hit(second);
    index.pin_snapshot(second);
    require(!index.begin_snapshot_host_fill(second), "a pinned image yielded its slot");
    index.unpin_snapshot(first);
    require(index.begin_snapshot_host_fill(second), "a reused image could not replace the first");
    index.complete_snapshot_host_fill(second);
    index.unpin_snapshot(second);
    require(index.snapshot(first).host == CopyState::Absent &&
                index.snapshot(second).host == CopyState::Resident,
            "a replaced image stayed on the host");
    require(!index.begin_host_fill(path[2]) &&
                index.snapshot(second).host == CopyState::Resident,
            "a block evicted an image without freeing KV");
    require(!index.reserve_import(0, 2, 0) && !index.reserve_import(1, 1, 2) &&
                index.snapshot(second).host == CopyState::Resident,
            "an impossible import displaced live state");
    index.check_invariants();

    PrefixCacheIndex restored(config, backend);
    const auto tail = std::span<const TokenId>(tokens).first(1);
    require(restored.restore_host_snapshot({}, 1, tail, SnapshotKind::Tap, 0, false, false).has_value(),
            "a short state did not fit");
    require(!restored.restore_host_snapshot({}, 2, std::span<const TokenId>(tokens).first(2),
                                             SnapshotKind::Tap, 0, false, false),
            "a restore borrowed a second state slot");
    require(!restored.reserve_import(3, 0, 0), "import borrowed KV beyond its cap");
    restored.check_invariants();
}

void test_endpoint_anchor() {
    const auto tokens = make_tokens(2048, 29);
    const auto run = [&](bool enabled, std::uint32_t gain, bool spare, bool backup) {
        RecordingBackend backend;
        const auto slots = spare ? 3U : 2U;
        auto config = small_config(64, slots);
        config.endpoint_anchors = enabled;
        PrefixCacheIndex index(config, backend);
        const auto path = insert_sequence(index, backend, tokens);
        const auto base = publish_at(index, backend, path, tokens, 1024, SnapshotKind::Boundary);
        const auto end = publish_at(index, backend, path, tokens, 1024 + gain,
                                    SnapshotKind::Endpoint);
        if (backup) { backup_snapshot(index, end); }
        index.note_hit(end);
        const auto carried = index.supersede(end, Supersession::Endpoint);
        const bool kept = enabled && gain == 1024 && (spare || backup);
        require(index.snapshot(end).superseded != kept && !index.snapshot(base).superseded,
                "only keep a useful endpoint with room for its successor");
        require(carried.weight == 1 && !index.snapshot(end).hits &&
                    !index.supersede(end, Supersession::Endpoint).weight,
                "carry demand once even when the previous endpoint remains available");
        require(index.stats().free_device_slots == slots - 2,
                "keeping a resumed endpoint must not allocate a copy");
        index.check_invariants();
    };
    run(true, 1023, true, true);
    run(true, 1024, true, false);
    run(true, 1024, false, false);
    run(true, 1024, false, true);
    run(false, 1024, true, true);
}

void test_hashes() {
    const auto tokens = make_tokens(256, 1);
    const auto a      = block_lookup_hashes(tokens, {});
    const auto b      = block_lookup_hashes(tokens, {});
    require(a.size() == 4 && a == b, "block hashes are not deterministic");
    auto changed = tokens;
    changed[130] ^= 1;
    const auto c = block_lookup_hashes(changed, {});
    require(c[0] == a[0] && c[1] == a[1] && c[2] != a[2] && c[3] != a[3],
            "a token change must change its block hash and every later chained hash");
    const std::vector<std::uint64_t> extras{0, 7, 0, 0};
    const auto d = block_lookup_hashes(tokens, extras);
    for (unsigned end = 0; end <= tokens.size(); ++end) {
        auto parent = kRootLookupHash;
        auto remaining = std::span(tokens).first(end);
        unsigned next = 0;
        while (remaining.size() >= kBlockTokens) {
            parent = block_lookup_hash(parent, remaining.first(kBlockTokens), extras[next++]);
            remaining = remaining.subspan(kBlockTokens);
        }
        require(prefix_lookup_hash(tokens, d, end, 99) == block_lookup_hash(parent, remaining, 99),
                "a prepared prefix key must match a scan through its partial block");
    }
    require_throws([&] { (void)prefix_lookup_hash(tokens, d, tokens.size() + 1, 0); },
                   "a prefix cannot run past the prepared tokens");
    require_throws([&] { (void)prefix_lookup_hash(tokens, {}, kBlockTokens, 0); },
                   "a complete block must have a prepared key");
    require(d[0] == a[0] && d[1] != a[1], "the extra key must change the block hash");
    require_throws([&] { (void)block_lookup_hashes(tokens, std::vector<std::uint64_t>{1}); },
                   "short extras");
}

void test_match_and_choice() {
    RecordingBackend backend;
    PrefixCacheIndex index(small_config(), backend);
    const auto tokens = make_tokens(64 * 8 + 10, 2);
    const std::vector<TokenId> first(tokens.begin(), tokens.begin() + 64 * 6);
    const auto path        = insert_sequence(index, backend, first);
    const SnapshotRef tap2 = publish_tap(index, path[1]); // frontier 128
    const SnapshotRef tap5 = publish_tap(index, path[4]); // frontier 320
    index.release_path(path);
    index.check_invariants();

    const auto hashes = block_lookup_hashes(tokens, {});
    const MatchResult match =
        index.match(tokens, hashes, {}, static_cast<std::uint32_t>(tokens.size()));
    require(match.path.size() == 6, "match did not follow every cached block");
    require(match.candidates.size() == 2 && match.candidates[0].snapshot == tap5 &&
                match.candidates[1].snapshot == tap2,
            "candidates are not deepest first");
    require(match.candidates[0].restore_bytes == 0 && match.candidates[0].image_on_device,
            "device-resident candidate should need no restore");
    const AdmissionChoice choice = index.choose(match, static_cast<std::uint32_t>(tokens.size()));
    require(choice.candidate == 0U, "the deepest device-resident snapshot should be chosen");

    require(match.candidates[0].evictable_on_path == 5 && match.candidates[1].evictable_on_path == 2,
            "each candidate must count its own evictable path");
    index.acquire_path(std::span(path).first(3));
    const auto busy = index.match(tokens, hashes, {}, tokens.size());
    require(busy.candidates[0].evictable_on_path == 2 && !busy.candidates[1].evictable_on_path,
            "an active sibling already pins its shared pages");
    index.release_path(std::span(path).first(3));

    MatchResult costly = match;
    costly.candidates[0].restore_bytes = std::uint64_t{1} << 40U;
    require(index.choose(costly, tokens.size()).candidate == 1U,
            "a shorter on-device path can beat a deeper restore");
    require(!index.choose(costly, tokens.size(), 128).candidate,
            "a pinned graft must not pay to restore the same frontier");
    require(index.choose(costly, tokens.size(), 192, false).candidate == 0U,
            "when the graft alone cannot fit, use the feasible restore beyond it");
    costly.candidates[1].restore_bytes = std::uint64_t{1} << 41U;
    require(!index.choose(costly, tokens.size()).candidate &&
                index.choose(costly, tokens.size(), 0, false).candidate == 0U,
            "replay competes only when it fits");

    // A prompt that ends exactly at the tap frontier cannot use it (at least one token prefills).
    const MatchResult exact = index.match(tokens, hashes, {}, 320);
    require(exact.candidates.size() == 1 && exact.candidates[0].snapshot == tap2,
            "a snapshot at the prompt end must not be offered");
    require(index.match(tokens, hashes, {}, 321).candidates[0].snapshot == tap5,
            "a snapshot one token before the prompt end must be offered");

    // A different token in block 3 stops the path at block 2 and hides tap5.
    auto edited = tokens;
    edited[64 * 3 + 5] += 1;
    const auto edited_hashes = block_lookup_hashes(edited, {});
    const MatchResult partial =
        index.match(edited, edited_hashes, {}, static_cast<std::uint32_t>(edited.size()));
    require(partial.path.size() == 3 && partial.candidates.size() == 1 &&
                partial.candidates[0].snapshot == tap2,
            "an edit must fall back to the snapshot before it");

    // The extra key (media identity) distinguishes identical tokens.
    std::vector<std::uint64_t> extras(hashes.size(), 0);
    extras[0]               = 99;
    const auto media_hashes = block_lookup_hashes(tokens, extras);
    require(index.match(tokens, media_hashes, extras, static_cast<std::uint32_t>(tokens.size()))
                .path.empty(),
            "different media must not match");
}

void test_collisions_and_tails() {
    RecordingBackend backend;
    PrefixCacheIndex index(small_config(), backend);
    const auto a = make_tokens(64, 3);
    const auto b = make_tokens(64, 4);
    // Force the same lookup hash for two different blocks: exact comparison must separate them.
    const InsertResult first  = index.insert_block({}, 42, a, 0, backend.allocate());
    const InsertResult second = index.insert_block({}, 42, b, 0, backend.allocate());
    require(first.inserted && second.inserted && !(first.node == second.node),
            "colliding blocks must be distinct nodes");
    require(index.find_child({}, 42, a, 0) == first.node &&
                index.find_child({}, 42, b, 0) == second.node,
            "collision lookup returned the wrong node");
    require(!index.find_child({}, 42, a, 1).has_value(), "extra key mismatch must miss");
    index.check_invariants();

    // Endpoint with a tail: frontier 64 + 10 anchored at `first`.
    std::vector<TokenId> prompt = a;
    const auto tail_tokens      = make_tokens(10, 5);
    prompt.insert(prompt.end(), tail_tokens.begin(), tail_tokens.end());
    prompt.push_back(7);
    prompt.push_back(8);
    const auto slot             = index.acquire_device_slot();
    const std::uint32_t tail_id = backend.allocate();
    const PublishResult endpoint =
        index.publish_snapshot(first.node, 74, tail_tokens, tail_id, *slot, SnapshotKind::Endpoint);
    require(endpoint.created, "endpoint snapshot not created");
    index.check_invariants();

    std::vector<std::uint64_t> hashes{42};
    const MatchResult match =
        index.match(prompt, hashes, {}, static_cast<std::uint32_t>(prompt.size()));
    require(match.candidates.size() == 1 && match.candidates[0].frontier == 74 &&
                match.candidates[0].tail && match.candidates[0].tail_on_device,
            "tail snapshot did not match its exact tail");
    auto other_tail = prompt;
    other_tail[70] += 1;
    require(index.match(other_tail, hashes, {}, static_cast<std::uint32_t>(prompt.size()))
                .candidates.empty(),
            "a different tail token must not match");

    // Duplicate publication frees the new slot and tail and returns the existing snapshot.
    const auto slot2              = index.acquire_device_slot();
    const std::uint32_t tail_copy = backend.allocate();
    const PublishResult duplicate = index.publish_snapshot(first.node, 74, tail_tokens, tail_copy,
                                                           *slot2, SnapshotKind::Endpoint);
    require(!duplicate.created && duplicate.snapshot == endpoint.snapshot,
            "duplicate snapshot publication was not deduplicated");
    require(backend.released.back() == tail_copy, "duplicate tail was not released");
    require(index.stats().free_device_slots == 1, "duplicate staging slot was not freed");
    require_throws(
        [&] {
            const auto s = index.acquire_device_slot();
            (void)index.publish_snapshot(first.node, 75, tail_tokens, backend.allocate(), *s,
                                         SnapshotKind::Tap);
        },
        "frontier mismatch");
    index.check_invariants();
}

void test_device_lru_order() {
    RecordingBackend backend;
    PrefixCacheIndex index(small_config(0), backend);
    const auto tokens = make_tokens(64 * 4, 6);
    const auto path   = insert_sequence(index, backend, tokens);
    (void)publish_tap(index, path[3]);
    require(index.device_evictable_blocks() == 0, "pinned blocks must not be evictable");
    index.release_path(path);
    index.check_invariants();
    require(index.device_evictable_blocks() == 4, "released blocks must become evictable");

    // Unbacked: evicting the deepest block first loses only that node and its snapshot.
    const std::uint32_t deepest = index.node(path[3]).device_id;
    require(index.evict_device_blocks(1) == 1, "one block should be released");
    require(backend.released.back() == deepest, "deepest block must be evicted first");
    require(!index.valid(path[3]) && index.valid(path[2]), "only the deepest node is lost");
    require(index.stats().snapshots == 0, "the snapshot on a lost node must be removed");
    index.check_invariants();

    // Re-pinning a path protects it.
    const std::vector<NodeRef> prefix(path.begin(), path.begin() + 3);
    index.acquire_path(prefix);
    require(index.evict_device_blocks(10) == 0, "pinned path must not be evicted");
    index.release_path(prefix);
    require(index.evict_device_blocks(10) == 3, "whole released path must be evictable");
    require(index.stats().nodes == 0 && backend.live.empty(), "every page must be released");
    index.check_invariants();
}

void test_backed_before_unbacked() {
    RecordingBackend backend;
    PrefixCacheIndex index(small_config(64), backend);
    const auto a             = make_tokens(64 * 2, 7);
    const auto b             = make_tokens(64 * 2, 8);
    const auto path_a        = insert_sequence(index, backend, a);
    const auto path_b        = insert_sequence(index, backend, b);
    const SnapshotRef snap_a = publish_tap(index, path_a[1]);
    const SnapshotRef snap_b = publish_tap(index, path_b[1]);
    backup_node(index, path_b[0]);
    backup_node(index, path_b[1]);
    backup_snapshot(index, snap_b);
    index.release_path(path_a); // older: unbacked
    index.release_path(path_b); // newer: backed
    index.check_invariants();
    require(index.evict_device_blocks(2) == 2, "two backed blocks should be released");
    require(index.valid(path_b[0]) && index.node(path_b[0]).device == CopyState::Absent &&
                index.node(path_b[0]).host == CopyState::Resident,
            "backed block must survive as host-only");
    require(index.node(path_a[0]).device == CopyState::Resident,
            "unbacked blocks must be evicted only after backed ones");
    require(index.valid(snap_a) && index.valid(snap_b), "no snapshot should be lost");

    // The host-only path is still a candidate and reports its restore bytes.
    const auto hashes = block_lookup_hashes(b, {});
    auto prompt       = b;
    prompt.push_back(1);
    const MatchResult match =
        index.match(prompt, hashes, {}, static_cast<std::uint32_t>(prompt.size()));
    require(match.candidates.size() == 1 && match.candidates[0].host_only_blocks == 2,
            "host-only path blocks must be counted");
    require(match.candidates[0].restore_bytes == 2U * (1U << 20U),
            "restore bytes must cover host-only blocks (image still on device)");

    // Restore one block to device.
    index.acquire_path(match.path);
    const std::uint32_t id = backend.allocate();
    index.begin_device_fill(match.path[0], id);
    const MatchCandidate filling =
        index.match(prompt, hashes, {}, static_cast<std::uint32_t>(prompt.size())).candidates[0];
    require(filling.filling_blocks == 1 && filling.filling() && !filling.tail_filling,
            "a filling block must be reported");
    // Waiting for the copy costs no more than making it: the prediction stays what it was when
    // both blocks were on the Host only.
    const auto prompt_tokens = static_cast<std::uint32_t>(prompt.size());
    require(index.choose(index.match(prompt, hashes, {}, prompt_tokens), prompt_tokens)
                    .predicted_seconds == index.choose(match, prompt_tokens).predicted_seconds,
            "a filling block must count as one to copy");
    // The copies ahead of that block on the restore stream delay it: past the time to compute the
    // prompt, the root is faster.
    MatchResult delayed = index.match(prompt, hashes, {}, prompt_tokens);
    require(delayed.candidates[0].landing_bytes == index.config().block_bytes &&
                index.choose(delayed, prompt_tokens).candidate.has_value(),
            "a filling block alone is worth the wait");
    delayed.candidates[0].landing_bytes = std::uint64_t{1} << 40U;
    require(!index.choose(delayed, prompt_tokens).candidate.has_value(),
            "a restore longer than the prompt's prefill must not be waited for");
    index.complete_device_fill(match.path[0]);
    require(!index.match(prompt, hashes, {}, static_cast<std::uint32_t>(prompt.size()))
                 .candidates[0]
                 .filling(),
            "a landed block must not be reported as filling");
    index.release_path(match.path);
    index.check_invariants();
}

void test_host_dead_and_gdsf() {
    RecordingBackend backend;
    // 12 slabs: images need 4 slabs each.
    PrefixCacheIndex index(small_config(12, 3), backend);
    const auto dead_tokens = make_tokens(64 * 4, 9);
    const auto dead_path   = insert_sequence(index, backend, dead_tokens);
    for (const NodeRef node : dead_path) { backup_node(index, node); }
    index.release_path(dead_path); // no snapshot: dead KV
    index.check_invariants();

    const auto a             = make_tokens(64 * 1, 10);
    const auto path_a        = insert_sequence(index, backend, a);
    const SnapshotRef snap_a = publish_tap(index, path_a[0]);
    // Allocating 4 slabs (8 free) needs no reclaim; the next ones reclaim dead blocks first.
    backup_snapshot(index, snap_a);
    require(index.stats().host_dead_reclaims == 0, "no reclaim needed yet");
    index.release_path(path_a);

    const auto b             = make_tokens(64 * 1, 11);
    const auto path_b        = insert_sequence(index, backend, b);
    const SnapshotRef snap_b = publish_tap(index, path_b[0]);
    backup_snapshot(index, snap_b);
    require(index.stats().host_dead_reclaims == 0, "4 slabs were still free");
    backup_node(index, path_b[0]);
    require(index.stats().host_dead_reclaims == 1, "dead KV must be reclaimed before snapshots");
    require(index.valid(snap_a) && index.valid(snap_b),
            "no snapshot should be evicted for dead KV");
    index.release_path(path_b);

    // Hit b so it is more valuable; a new snapshot must evict a (the GDSF minimum).
    index.note_hit(snap_b);
    const auto c             = make_tokens(64 * 1, 12);
    const auto path_c        = insert_sequence(index, backend, c);
    const SnapshotRef snap_c = publish_tap(index, path_c[0]);
    const double before      = index.stats().gdsf_inflation;
    // Consume the remaining dead nodes first, then a snapshot's host copy must go.
    backup_snapshot(index, snap_c);
    require(index.stats().host_dead_reclaims == 4, "all dead nodes must go before snapshots");
    require(index.stats().host_snapshot_evictions == 1, "one snapshot host copy must be evicted");
    // a is the GDSF minimum; it is still complete on the Device, so only its host copy goes.
    require(index.valid(snap_a) && index.snapshot(snap_a).host == CopyState::Absent &&
                index.snapshot(snap_a).device_slot != kNoId,
            "the least valuable snapshot must yield its host copy and keep its device image");
    require(index.valid(snap_b) && index.snapshot(snap_b).host == CopyState::Resident &&
                index.valid(snap_c) && index.snapshot(snap_c).host == CopyState::Resident,
            "more valuable snapshots keep their host copies");
    require(index.stats().gdsf_inflation >= before, "GDSF inflation must be monotonic");

    // Host pressure left a Device-only: it is lost when its slot is taken, so it goes before a
    // backed owner gives up its Device copy, for a snapshot worth as much.
    const auto slot = index.acquire_device_slot();
    require(slot.has_value() && !index.valid(snap_a) && index.valid(snap_b) &&
                index.snapshot(snap_b).device_slot != kNoId &&
                index.snapshot(snap_c).device_slot != kNoId,
            "the Device-only snapshot must lose its slot before a backed one");
    // With no free or Device-only slot left, the least recently hit backed owner keeps only its
    // Host copy.
    const auto backed_slot = index.acquire_device_slot(0.0);
    require(backed_slot.has_value() && index.valid(snap_b) && index.valid(snap_c) &&
                (index.snapshot(snap_b).device_slot == kNoId ||
                 index.snapshot(snap_c).device_slot == kNoId),
            "a backed device slot must be reclaimable whatever the claim");
    index.release_device_slot(*slot);
    index.release_device_slot(*backed_slot);
    index.release_path(path_c);
    index.check_invariants();
}

void test_host_only_reattach() {
    RecordingBackend backend;
    PrefixCacheIndex index(small_config(64, 2), backend);
    const auto tokens      = make_tokens(64 * 3, 30);
    const auto path        = insert_sequence(index, backend, tokens);
    const SnapshotRef snap = publish_tap(index, path[2]);
    for (const NodeRef node : path) { backup_node(index, node); }
    backup_snapshot(index, snap);
    index.release_path(path);
    require(index.evict_device_blocks(3) == 3, "backed blocks must be released");
    for (const NodeRef node : path) {
        require(index.node(node).device == CopyState::Absent, "block must be host-only");
    }
    const std::size_t live_before = backend.live.size();

    // A sequence recomputing the same blocks re-establishes their Device copies.
    const auto again = insert_sequence(index, backend, tokens);
    require(again == path, "recomputed blocks must resolve to the existing nodes");
    require(backend.live.size() == live_before + 3, "the index must keep the recomputed pages");
    for (const NodeRef node : path) {
        const NodeView view = index.node(node);
        require(view.device == CopyState::Resident && view.host == CopyState::Resident,
                "a reattached block is resident on both tiers");
    }
    // Device-resident duplicates stay private to the inserting sequence.
    const auto twice = insert_sequence(index, backend, tokens);
    require(backend.live.size() == live_before + 3, "a resident duplicate must not be retained");
    index.release_path(twice);
    index.release_path(again);
    index.check_invariants();
    require(index.evict_device_blocks(3) == 3, "reattached backed blocks are evictable again");
    index.check_invariants();
}

void test_live_import() {
    RecordingBackend backend;
    PrefixCacheIndex index(small_config(13, 2), backend);
    BranchRecord source;
    source.tokens = make_tokens(193, 13);
    source.extras = {7, 7, 7};
    source.points = {{128, SnapshotKind::Boundary, 7, true, true}, {192, SnapshotKind::Endpoint}};
    const auto backed = [](const auto&, const auto&) {};
    std::vector<std::uint32_t> reads;
    const auto load = [&](std::uint32_t, std::size_t offset) { reads.push_back(offset); };
    for (const auto failure : {1U, 5U}) {
        PrefixCacheIndex interrupted(small_config(13, 2), backend);
        try {
            (void)source.adopt(interrupted, 4, backed, [&](std::uint32_t, std::size_t offset) {
                if (offset == failure) { throw std::runtime_error("short read"); }
            });
        } catch (const std::runtime_error&) {}
        interrupted.check_invariants();
        require(interrupted.live_snapshots().empty(), "an incomplete image survived a failed read");
        reads.clear();
        const auto retried = source.adopt(interrupted, 4, backed, load);
        require(retried.state(interrupted).retained &&
                    std::find(reads.begin(), reads.end(), failure) != reads.end(),
                "retry used an incomplete page or state image");
    }
    reads.clear();
    const auto one = source.adopt(index, 4, backed, load);
    require(reads.size() == 11 && one.state(index).retained, "first session did not restore");
    std::vector<std::uint32_t> slabs;
    std::vector<BranchRecord::DevicePart> device;
    const auto saved = BranchRecord::collect(index, one, slabs, 4, device);
    require(device.empty(), "host export requested a device transfer");
    require(saved.points.front().hits == 7 && saved.points.front().periodic &&
                saved.points.front().branch_point, "session lost branch point protection");
    require(saved.tokens == source.tokens && saved.extras == source.extras &&
                saved.points.size() == 2 && slabs.size() == reads.size(),
            "export lost the last token, a checkpoint or the execution identity");
    reads.clear();
    const auto same = saved.adopt(index, 4, backed, load);
    require(same.endpoint() == one.endpoint() && reads.empty(),
            "restoring a live endpoint must not copy its path");
    index.pin_snapshot(one.endpoint());
    auto sibling = source;
    sibling.tokens[160] ^= 1;
    bool refused = false;
    try {
        (void)sibling.adopt(index, 4, backed, load);
    } catch (const RequestError& error) {
        refused = error.kind() == RequestErrorKind::Overloaded;
    }
    require(refused && one.state(index).retained && reads.empty(),
            "restore displaced an active reader or partially wrote a refused branch");
    index.unpin_snapshot(one.endpoint());
    const auto two = sibling.adopt(index, 4, backed, load);
    require(!one.state(index).retained && two.state(index).retained &&
                reads == std::vector<std::uint32_t>{2, 7, 8, 9, 10},
            "live restore must read only the private suffix and the new state");
    index.check_invariants();
    reads.clear();
    auto invalid = sibling;
    invalid.points.back().frontier = 127;
    bool rejected = false;
    try {
        (void)invalid.adopt(index, 4, backed, load);
    } catch (const std::invalid_argument&) { rejected = true; }
    require(rejected && two.state(index).retained && reads.empty(),
            "invalid directory changed a live branch");
    index.erase_snapshot(two.endpoint());
    require(!two.state(index).retained, "erased endpoint still appears in a slot");
    // A shared block can have only its active device owner left.
    PrefixCacheIndex active(small_config(11, 2), backend);
    const auto hashes = block_lookup_hashes(source.tokens, source.extras);
    const auto root = active.insert_block({}, hashes[0], std::span(source.tokens).first(64),
                                          source.extras[0], backend.allocate());
    reads.clear();
    refused = false;
    try {
        (void)source.adopt(active, 4, backed, load);
    } catch (const RequestError& error) {
        refused = error.kind() == RequestErrorKind::Overloaded;
    }
    require(refused && reads.empty(), "import accepted an unbacked ancestor");
    const auto back = [&](const auto& path, const auto&) {
        require(path.size() == 1 && path.front() == root.node &&
                    active.begin_host_fill(root.node).has_value(), "cannot back shared root");
        active.complete_host_fill(root.node);
    };
    const auto live = source.adopt(active, 4, back, load);
    require(live.state(active).retained && reads.size() == 10 && reads.front() == 1,
            "a live device prefix must not consume a second host slab");
    active.unpin_node(root.node);
    require(active.evict_device_blocks(1) == 1 && live.state(active).retained,
            "device pressure dropped a restored branch");
    active.check_invariants();
    index.check_invariants();
}

void test_host_state_device_tail() {
    RecordingBackend backend;
    auto config = small_config(4, 1);
    config.host_image_limit = 1;
    config.host_blocks = false;
    PrefixCacheIndex index(config, backend);
    const auto tokens = make_tokens(130, 113);
    const auto path = insert_sequence(index, backend, tokens);
    const auto end = publish_at(index, backend, path, tokens, 129, SnapshotKind::Endpoint);
    backup_snapshot(index, end);
    const auto slot = index.acquire_device_slot();
    require(slot.has_value() && index.snapshot(end).device_slot == kNoId,
            "a host state should release its device slot");
    Session session;
    session.capture(index, end, std::array{end}, tokens);
    std::vector<std::uint32_t> slabs;
    std::vector<BranchRecord::DevicePart> parts;
    const auto record = BranchRecord::collect(index, session, slabs, 4, parts);
    require(record.tokens == tokens && parts.size() == 3 && slabs.size() == 7 &&
                parts.back().offset == 6 && parts.back().block == index.snapshot(end).tail_device &&
                slabs[2] != kNoId && slabs.back() == kNoId,
            "a state-only host backup must export the device tail after its state");
    index.release_device_slot(*slot);
    index.check_invariants();
}

void test_session_view() {
    RecordingBackend backend;
    PrefixCacheIndex index(small_config(0, 2), backend);
    auto tokens     = make_tokens(192, 49);
    const auto path = insert_sequence(index, backend, tokens);
    const auto tap  = publish_at(index, backend, path, tokens, 64, SnapshotKind::Tap);
    const auto end  = publish_at(index, backend, path, tokens, 191, SnapshotKind::Endpoint);
    const std::array<SnapshotRef, 2> refs{tap, end};
    Session session;
    session.capture(index, end, refs, tokens);
    const auto state = session.state(index);
    std::vector<std::uint32_t> slabs;
    std::vector<BranchRecord::DevicePart> parts;
    index.restore_metadata(tap, 3, true, true);
    const auto record = BranchRecord::collect(index, session, slabs, 4, parts);
    require(record.points.front().hits == 3 && record.points.front().branch_point &&
                record.points.front().periodic, "device import lost checkpoint demand");
    const auto duplicate = record.adopt_path(index, 4,
        [&](const auto& shared, const auto&, const auto&, const auto& retained,
            auto missing, auto tails) {
            require(shared.size() == 2 && retained.size() == 2 && !missing && !tails &&
                        !index.acquire_device_slot(),
                    "a device-only import must protect every matched checkpoint");
            return slabs.size();
        });
    require(duplicate.endpoint() == end, "duplicate device import lost its endpoint");
    require(record.tokens == tokens && parts.size() == 5 && slabs.size() == 11 &&
                parts[2].image == tap && parts[2].offset == 2 &&
                parts[3].image == end && parts[3].offset == 6 &&
                parts[4].block == index.snapshot(end).tail_device && parts[4].offset == 10,
            "device-only export lost a page, image or private tail");
    require(state.retained && state.prompt_tokens == 192 && state.cached_tokens == 192 &&
                state.session_digest == runtime::session_digest(tokens),
            "a completed session includes the last sampled token");
    const auto ids = std::span<const TokenId>(tokens);
    require(state.checkpoints.size() == 2 && state.checkpoints[0].frontier == 64 &&
                state.checkpoints[0].session_digest == runtime::session_digest(ids.first(64)) &&
                state.checkpoints[1].frontier == 191 &&
                state.checkpoints[1].session_digest == runtime::session_digest(ids.first(191)),
            "each checkpoint reports only executed tokens");
    index.pin_snapshot(end);
    const auto other = publish_at(index, backend, path, tokens, 128, SnapshotKind::Tap);
    index.unpin_snapshot(end);
    require(!index.valid(tap) && session.state(index).checkpoints.size() == 1,
            "a slot reader must not keep an old tap alive");
    index.pin_snapshot(other);
    (void)publish_at(index, backend, path, tokens, 192, SnapshotKind::Endpoint);
    index.unpin_snapshot(other);
    require(!index.valid(end) && !session.state(index).retained,
            "a recycled endpoint must not identify an unrelated session");
    index.release_path(path);
    index.check_invariants();
}

// A saved Host tier keeps exactly the Host-backed snapshots whose paths are Host-resident, and a
// fresh index rebuilt from it matches the same prompts through host-only blocks.
void test_persistence_roundtrip() {
    RecordingBackend backend;
    auto config = small_config(64, 2);
    config.recency_eviction = true;
    PrefixCacheIndex source(config, backend);
    const auto tokens = make_tokens(64 * 3, 40);
    const auto path   = insert_sequence(source, backend, tokens);
    for (const NodeRef node : path) { backup_node(source, node); }
    const SnapshotRef backed = publish_tap(source, path[1]);
    backup_snapshot(source, backed);
    // A branch point stays one across a restart.
    source.supersede(backed, Supersession::NextTap);
    source.note_hit(backed);
    const auto tail_tokens      = make_tokens(10, 41);
    const auto slot             = source.acquire_device_slot();
    const std::uint32_t tail_id = backend.allocate();
    const PublishResult endpoint =
        source.publish_snapshot(path[2], 202, tail_tokens, tail_id, *slot, SnapshotKind::Endpoint);
    backup_snapshot(source, endpoint.snapshot);
    // A Device-only snapshot on an unbacked path is not persistable.
    const auto other      = make_tokens(64, 42);
    const auto other_path = insert_sequence(source, backend, other);
    const auto other_slot = source.acquire_device_slot();
    require(other_slot.has_value(), "no slot for an unbacked snapshot");
    (void)source.publish_snapshot(other_path[0], 64, {}, std::nullopt, *other_slot,
                                  SnapshotKind::Tap);
    source.release_path(path);
    source.release_path(other_path);

    std::vector<NodeRef> nodes;
    std::vector<SnapshotRef> snapshots;
    source.note_hit(backed);
    source.collect_persistable(nodes, snapshots);
    require(snapshots.size() == 2 && snapshots.back() == backed,
            "a late restore must survive restart as the newest saved state");
    require(nodes.size() == 3 && snapshots.size() == 2,
            "only Host-backed snapshots and their paths are persistable");

    PrefixCacheIndex restored(config, backend);
    const auto root = source.block_identity(nodes.front());
    backend.pin_limit = 0;
    require(!restored.restore_host_block({}, root.lookup_hash, root.tokens, root.extra) &&
                !restored.used_host_slabs() && !restored.stats().nodes,
            "a rejected import left a partial block");
    restored.check_invariants();
    backend.pin_limit = config.host_slabs;
    std::vector<std::pair<NodeRef, NodeRef>> mapping;
    const auto mapped = [&](NodeRef ref) {
        for (const auto& [from, to] : mapping) {
            if (from == ref) { return to; }
        }
        return NodeRef{};
    };
    for (const NodeRef node : nodes) {
        const BlockIdentity identity = source.block_identity(node);
        const auto block             = restored.restore_host_block(
            mapped(identity.parent), identity.lookup_hash, identity.tokens, identity.extra);
        require(block.has_value(), "a persisted block did not restore");
        require(!restored.first_read(block->slab), "an import was counted as a device backup");
        mapping.emplace_back(node, block->node);
    }
    for (const SnapshotRef snapshot : snapshots) {
        const SnapshotView view = source.snapshot(snapshot);
        const auto used = restored.used_host_slabs();
        backend.pin_limit = used;
        require(!restored.restore_host_snapshot(mapped(view.anchor), view.frontier, view.tail,
                                                 view.kind, view.hits, view.branch_point,
                                                 view.periodic) &&
                    restored.used_host_slabs() == used,
                "a refused snapshot import did not roll back its slabs");
        restored.check_invariants();
        backend.pin_limit = config.host_slabs;
        const auto copy = restored.restore_host_snapshot(
            mapped(view.anchor), view.frontier, view.tail, view.kind, view.hits, view.branch_point,
            view.periodic);
        require(copy.has_value(), "a persisted snapshot did not restore");
        for (auto slab : restored.snapshot(*copy).host_slabs) {
            require(!restored.first_read(slab), "a file restore counted as a device write");
        }
        require(restored.snapshot(*copy).branch_point == (snapshot == backed),
                "a restored snapshot must keep its branch point flag");
        restored.supersede(*copy, Supersession::Resumed);
        require(restored.snapshot(*copy).superseded == (snapshot != backed),
                "a restored branch point must not be superseded");
    }
    restored.check_invariants();

    auto prompt = tokens;
    prompt.insert(prompt.end(), tail_tokens.begin(), tail_tokens.end());
    prompt.push_back(3);
    const auto hashes = block_lookup_hashes(prompt, {});
    const MatchResult match =
        restored.match(prompt, hashes, {}, static_cast<std::uint32_t>(prompt.size()));
    require(match.candidates.size() == 2 && match.candidates[0].frontier == 202 &&
                match.candidates[0].host_only_blocks == 3 && !match.candidates[0].image_on_device,
            "a restored Host tier must match through host-only blocks and images");

    // A full Host tier restores what fits and nothing else.
    PrefixCacheIndex tiny(small_config(1, 2), backend);
    const BlockIdentity first = source.block_identity(nodes.front());
    require(tiny.restore_host_block(NodeRef{}, first.lookup_hash, first.tokens, first.extra)
                .has_value(),
            "one slab must hold one block");
    const BlockIdentity second = source.block_identity(nodes[1]);
    require(!tiny.restore_host_block(NodeRef{}, second.lookup_hash, second.tokens, second.extra)
                 .has_value(),
            "restoring must not evict to make room");
    tiny.check_invariants();
}

void test_tail_device_fill() {
    RecordingBackend backend;
    PrefixCacheIndex index(small_config(64, 2), backend);
    const auto tokens = make_tokens(64, 31);
    const auto path   = insert_sequence(index, backend, tokens);
    backup_node(index, path[0]);
    const auto tail_tokens      = make_tokens(10, 32);
    const auto slot             = index.acquire_device_slot();
    const std::uint32_t tail_id = backend.allocate();
    const PublishResult endpoint =
        index.publish_snapshot(path[0], 74, tail_tokens, tail_id, *slot, SnapshotKind::Endpoint);
    require(endpoint.created, "endpoint not created");
    backup_snapshot(index, endpoint.snapshot);
    require(index.snapshot(endpoint.snapshot).host_slabs.size() == 5,
            "a host-backed tail needs its own slab");
    index.release_path(path);
    // While its image holds a Device slot, the snapshot keeps its tail on the Device: only the
    // block goes.
    require(index.evict_device_blocks(2) == 1 && backend.live.count(tail_id) == 1 &&
                index.snapshot(endpoint.snapshot).tail_device_copy == CopyState::Resident,
            "a snapshot holding a Device slot must keep its tail on the Device");
    // Its slot goes to another snapshot once the free one is taken (it keeps its Host copy); then
    // the tail can go too, and the host-backed snapshot survives.
    const auto free_slot = index.acquire_device_slot();
    const auto taken     = index.acquire_device_slot();
    require(free_slot.has_value() && taken.has_value() &&
                index.snapshot(endpoint.snapshot).device_slot == kNoId,
            "a backed owner gives up its Device slot");
    index.release_device_slot(*free_slot);
    index.release_device_slot(*taken);
    require(index.evict_device_blocks(1) == 1, "the tail must be evictable once the slot is gone");
    require(backend.live.count(tail_id) == 0, "the tail's device page must be released");
    const SnapshotView evicted = index.snapshot(endpoint.snapshot);
    require(index.valid(endpoint.snapshot) && evicted.tail_device_copy == CopyState::Absent,
            "a backed tail survives host-only");

    auto prompt = tokens;
    prompt.insert(prompt.end(), tail_tokens.begin(), tail_tokens.end());
    prompt.push_back(7);
    const auto hashes = block_lookup_hashes(prompt, {});
    const MatchResult match =
        index.match(prompt, hashes, {}, static_cast<std::uint32_t>(prompt.size()));
    require(match.candidates.size() == 1 && match.candidates[0].tail &&
                !match.candidates[0].tail_on_device,
            "a host-only tail must be reported");

    // Abort then complete a restore of the tail.
    index.pin_snapshot(endpoint.snapshot);
    require_throws([&] { index.complete_tail_device_fill(endpoint.snapshot); }, "no fill open");
    const std::uint32_t first = backend.allocate();
    index.begin_tail_device_fill(endpoint.snapshot, first);
    index.abort_tail_device_fill(endpoint.snapshot);
    require(backend.live.count(first) == 0, "an aborted tail fill must return its page");
    const std::uint32_t second = backend.allocate();
    index.begin_tail_device_fill(endpoint.snapshot, second);
    // Another request that would resume here sees the copy under way: it can neither read the
    // tail nor start a second copy of it.
    const auto candidate = [&] {
        return index.match(prompt, hashes, {}, static_cast<std::uint32_t>(prompt.size()))
            .candidates.at(0);
    };
    const std::uint64_t others = candidate().host_only_blocks * index.config().block_bytes +
                                 (candidate().image_on_device ? 0U : index.config().image_bytes);
    require(candidate().tail_filling && candidate().filling() && !candidate().tail_on_device &&
                candidate().landing_bytes == index.config().block_bytes &&
                candidate().restore_bytes == others,
            "a filling tail must be reported, and counted once");
    require_throws([&] { index.begin_tail_device_fill(endpoint.snapshot, second); },
                   "a second fill of a filling tail");
    index.complete_tail_device_fill(endpoint.snapshot);
    require(!candidate().filling() && candidate().tail_on_device,
            "a landed tail must be resumable");
    index.unpin_snapshot(endpoint.snapshot);
    index.check_invariants();
    const SnapshotView restored = index.snapshot(endpoint.snapshot);
    require(restored.tail_device_copy == CopyState::Resident && restored.tail_device == second,
            "a completed tail fill is resident");
    require(index.evict_device_blocks(1) == 1 && backend.live.count(second) == 0,
            "a restored tail is evictable again");
    index.check_invariants();
}

void test_device_slots() {
    RecordingBackend backend;
    PrefixCacheIndex index(small_config(64, 1), backend);
    const auto a             = make_tokens(64, 13);
    const auto path_a        = insert_sequence(index, backend, a);
    const SnapshotRef snap_a = publish_tap(index, path_a[0]);
    require(!index.acquire_device_slot(0.0).has_value(),
            "an unbacked slot must not be taken for a snapshot worth less");
    backup_snapshot(index, snap_a);
    const auto slot = index.acquire_device_slot();
    require(slot.has_value(), "a backed slot must be reusable");
    require(index.valid(snap_a) && index.snapshot(snap_a).device_slot == kNoId,
            "the evicted slot's snapshot must survive host-only");
    index.release_device_slot(*slot);

    // Unbacked with permission: the owner is lost.
    const auto b             = make_tokens(64, 14);
    const auto path_b        = insert_sequence(index, backend, b);
    const SnapshotRef snap_b = publish_tap(index, path_b[0]);
    const auto forced        = index.acquire_device_slot();
    require(forced.has_value() && !index.valid(snap_b), "unbacked slot eviction loses its owner");
    index.release_device_slot(*forced);
    index.release_path(path_a);
    index.release_path(path_b);
    index.check_invariants();
}

void test_supersession() {
    RecordingBackend backend;
    // 20 slabs: a tail-less image takes 4, an image with a tail 5. Five Device slots, one per
    // snapshot below.
    PrefixCacheIndex index(small_config(20, 5), backend);
    const auto tokens = make_tokens(64 * 12 + 1, 30);
    const auto path   = insert_sequence(index, backend, tokens);
    const SnapshotRef shared =
        publish_at(index, backend, path, tokens, 64 * 2, SnapshotKind::Boundary);
    const SnapshotRef first =
        publish_at(index, backend, path, tokens, 64 * 3 + 10, SnapshotKind::Endpoint);
    const SnapshotRef second =
        publish_at(index, backend, path, tokens, 64 * 7 + 20, SnapshotKind::Endpoint);
    // A second branch sharing five blocks continues past the boundary differently: from here on
    // it serves two conversations.
    std::vector<TokenId> other(tokens.begin(), tokens.begin() + 64 * 5);
    const auto suffix = make_tokens(64 * 4 + 1, 31);
    other.insert(other.end(), suffix.begin(), suffix.end());
    const auto other_path = insert_sequence(index, backend, other);
    index.supersede(shared, Supersession::Resumed);
    require(!index.snapshot(shared).superseded,
            "a boundary another conversation continued from must not be superseded");
    index.supersede(first, Supersession::Resumed);
    require(index.snapshot(first).superseded, "the resumed snapshot must be superseded");
    index.note_hit(first);
    require(!index.snapshot(first).superseded && !index.snapshot(first).branch_point,
            "a hit must retain a superseded snapshot again, until its new lineage moves on");
    // Hits make `first` the most valuable snapshot by GDSF; superseding it must still put it first.
    for (int hit = 0; hit < 4; ++hit) { index.note_hit(first); }
    index.supersede(first, Supersession::Resumed);
    require(index.snapshot(first).superseded, "the new lineage moving on must supersede it again");
    index.check_invariants();

    // The second branch hangs below `first`, whose tail lies in a shared block.
    const SnapshotRef branch =
        publish_at(index, backend, other_path, other, 64 * 6 + 3, SnapshotKind::Endpoint);

    for (const SnapshotRef snapshot : {shared, first, second, branch}) {
        backup_snapshot(index, snapshot);
    }
    require(index.stats().host_free_slabs == 1, "the Host tier must be nearly full");
    const SnapshotRef tip = publish_at(index, backend, path, tokens, 64 * 11, SnapshotKind::Tap);
    backup_snapshot(index, tip);
    require(index.valid(first) && index.snapshot(first).host == CopyState::Absent &&
                index.snapshot(first).device_slot != kNoId,
            "the superseded snapshot must give up its Host copy first, and only that while it is "
            "complete on the Device");
    require(index.stats().superseded_evictions == 1 && index.stats().host_snapshot_evictions == 1,
            "exactly one superseded eviction");
    for (const SnapshotRef snapshot : {shared, second, branch, tip}) {
        require(index.valid(snapshot) && index.snapshot(snapshot).host == CopyState::Resident,
                "retained snapshots must keep their Host copies");
    }
    // A new snapshot takes the superseded owner's Device slot first, and without a Host copy the
    // superseded snapshot is gone.
    const auto slot = index.acquire_device_slot();
    require(slot.has_value() && !index.valid(first),
            "the superseded snapshot must give up its Device slot first");
    index.release_device_slot(*slot);

    // A tap that only its own prompt's next tap moved past, hit by a request that diverged from
    // that prompt after it, is a branch point: nothing supersedes it again.
    index.supersede(tip, Supersession::NextTap);
    index.note_hit(tip);
    require(index.snapshot(tip).branch_point && !index.snapshot(tip).superseded,
            "a hit on a tap its prompt's next tap superseded must make it a branch point");
    index.supersede(tip, Supersession::Resumed);
    index.supersede(tip, Supersession::NextTap);
    require(!index.snapshot(tip).superseded, "a branch point must never be superseded");
    index.release_path(path);
    index.release_path(other_path);
    index.check_invariants();
}

// Without a Host tier a slot's owner is lost when the slot is taken, so value decides (§9.2): a
// short request's snapshot must not push out the one a long conversation resumes from, and a
// snapshot worth less than every owner takes no slot.
void test_rebuild_cost() {
    for (bool rebuild : {false, true}) {
        RecordingBackend backend;
        auto config = small_config(0, 2);
        config.value_aware_demote = rebuild;
        PrefixCacheIndex index(config, backend);
        const auto a = make_tokens(65, 1), b = make_tokens(64, 2);
        const auto path_a = insert_sequence(index, backend, a);
        const auto path_b = insert_sequence(index, backend, b);
        const auto longer = publish_at(index, backend, path_a, a, 65, SnapshotKind::Endpoint);
        const auto shorter = publish_at(index, backend, path_b, b, 64, SnapshotKind::Endpoint);
        // An extra token costs another page. It increases replay time but
        // lowers the saved time per byte.
        require((index.estimate_priority(0, 65, true) > index.estimate_priority(0, 64, false)) == rebuild,
                "claim and victim must use the same units");
        const auto slot = index.acquire_device_slot();
        require(slot && index.valid(longer) == rebuild && index.valid(shorter) != rebuild,
                "the rebuild policy protects the more expensive tail");
        index.release_device_slot(*slot);
        index.release_path(path_a);
        index.release_path(path_b);
        index.check_invariants();
    }
}

void test_unbacked_slot_values() {
    RecordingBackend backend;
    PrefixCacheIndex index(small_config(0, 2), backend);
    const auto long_tokens = make_tokens(64 * 20, 50);
    const auto long_path   = insert_sequence(index, backend, long_tokens);
    const SnapshotRef long_end =
        publish_at(index, backend, long_path, long_tokens, 64 * 20, SnapshotKind::Endpoint);
    const auto short_tokens = make_tokens(64 * 2, 51);
    const auto short_path   = insert_sequence(index, backend, short_tokens);
    const SnapshotRef short_end =
        publish_at(index, backend, short_path, short_tokens, 64 * 2, SnapshotKind::Endpoint);

    // Another short request's endpoint may take the short endpoint's slot, never the long one's.
    const auto other      = make_tokens(64 * 2, 52);
    const auto other_path = insert_sequence(index, backend, other);
    const auto slot       = index.acquire_device_slot(index.estimate_priority(0, 128, false));
    require(slot.has_value() && index.valid(long_end) && !index.valid(short_end),
            "the least valuable unbacked snapshot must lose its slot first");
    const SnapshotRef other_end =
        index.publish_snapshot(other_path[1], 128, {}, std::nullopt, *slot, SnapshotKind::Endpoint)
            .snapshot;
    require(!index.acquire_device_slot(0.0).has_value() && index.valid(long_end) &&
                index.valid(other_end),
            "a snapshot worth less than every owner must not displace one");
    index.release_path(long_path);
    index.release_path(short_path);
    index.release_path(other_path);
    index.check_invariants();
}

// A refused snapshot advances GDSF time as if it had been inserted and evicted (§9.2, §9.3):
// owners that nothing hits again age, and a later snapshot of the same value displaces the least
// valuable of them instead of every new snapshot being refused for good. Decision reads about new
// states hit each state's snapshot two or three times and then never again.
void test_refusals_age_owners() {
    RecordingBackend backend;
    PrefixCacheIndex index(small_config(0, 2), backend);
    std::vector<std::vector<NodeRef>> paths;
    std::vector<SnapshotRef> owners;
    for (std::uint32_t seed = 60; seed < 62; ++seed) {
        const auto tokens = make_tokens(64 * 2, seed);
        paths.push_back(insert_sequence(index, backend, tokens));
        owners.push_back(
            publish_at(index, backend, paths.back(), tokens, 64 * 2, SnapshotKind::Boundary));
        index.note_hit(owners.back());
        index.note_hit(owners.back());
    }
    const auto tokens = make_tokens(64 * 2, 62);
    paths.push_back(insert_sequence(index, backend, tokens));
    const double before = index.stats().gdsf_inflation;
    require(!index.acquire_device_slot(index.estimate_priority(0, 128, false)).has_value(),
            "a snapshot worth less than every owner must not displace one");
    require(index.stats().gdsf_inflation > before, "a refusal must advance GDSF time");
    std::optional<std::uint32_t> slot;
    int attempts = 1;
    while (!slot && attempts < 6) {
        slot = index.acquire_device_slot(index.estimate_priority(0, 128, false));
        ++attempts;
    }
    require(slot.has_value() && attempts >= 3,
            "owners hit twice must yield to a snapshot of their value after two refusals");
    require(index.valid(owners[0]) != index.valid(owners[1]),
            "exactly one aged owner must lose its slot");
    const SnapshotRef fresh =
        index.publish_snapshot(paths.back()[1], 128, {}, std::nullopt, *slot, SnapshotKind::Boundary)
            .snapshot;
    require(index.valid(fresh), "the new snapshot must be published");
    for (const auto& path : paths) { index.release_path(path); }
    index.check_invariants();
}

// A snapshot's Host write only displaces snapshots worth no more than itself (§9.3): a tap just
// past a conversation's boundary must not push another conversation's boundary out of the Host
// tier. Rejected, it stays Device-only.
void test_host_write_admission() {
    RecordingBackend backend;
    // 4 slabs: one tail-less image.
    PrefixCacheIndex index(small_config(4, 4), backend);
    const auto a      = make_tokens(64 * 8, 56);
    const auto path_a = insert_sequence(index, backend, a);
    const SnapshotRef valuable =
        publish_at(index, backend, path_a, a, 64 * 8, SnapshotKind::Boundary);
    backup_snapshot(index, valuable);
    const auto b            = make_tokens(64 * 1, 57);
    const auto path_b       = insert_sequence(index, backend, b);
    const SnapshotRef cheap = publish_tap(index, path_b[0]);
    index.pin_snapshot(cheap);
    require(!index.begin_snapshot_host_fill(cheap),
            "a snapshot worth less must not displace a Host snapshot worth more");
    index.unpin_snapshot(cheap);
    require(index.snapshot(valuable).host == CopyState::Resident &&
                index.snapshot(cheap).host == CopyState::Absent,
            "the rejected snapshot stays Device-only and the valuable one keeps its Host copy");
    index.release_path(path_a);
    index.release_path(path_b);
    index.check_invariants();
}

// A boundary no other conversation continued from is just its lineage's snapshot: superseded
// when the lineage moves past it, and retained again by a later hit.
// Two prompts part inside a block. While both paths exist, finishing one of them
// must not nominate the common state for immediate eviction.
void test_shared_endpoint() {
    RecordingBackend backend;
    PrefixCacheIndex index(small_config(0, 3), backend);
    auto first = make_tokens(8 * kBlockTokens, 1521);
    auto second = first;
    const auto at = 5 * kBlockTokens + 7;
    second[at] += 1;
    const auto a = insert_sequence(index, backend, first);
    const auto base = publish_at(index, backend, a, first, at, SnapshotKind::Endpoint);
    index.release_path(a);
    const auto b = insert_sequence(index, backend, second);
    index.release_path(b);
    require(index.stats().nodes == 11, "the five common blocks must be stored once");
    index.note_hit(base);
    index.supersede(base, Supersession::Endpoint);
    require(!index.snapshot(base).superseded, "a sibling still needs the old endpoint");
    for (const auto& prompt : {first, second}) {
        const auto match = index.match(prompt, block_lookup_hashes(prompt, {}), {},
                                       static_cast<std::uint32_t>(prompt.size()));
        require(match.candidates.size() == 1 && match.candidates.front().frontier == at,
                "both suffixes must resume from the unaligned endpoint");
    }
    index.check_invariants();
}

void test_endpoint_tails() {
    for (bool split : {false, true}) {
        RecordingBackend backend;
        PrefixCacheIndex index(small_config(0, 3), backend);
        auto tokens = make_tokens(2 * kBlockTokens + 31, 1522);
        const auto path = insert_sequence(index, backend, tokens);
        const auto at = 2 * kBlockTokens + 10;
        const auto base = publish_at(index, backend, path, tokens, at, SnapshotKind::Endpoint);
        publish_at(index, backend, path, tokens, at + 5, SnapshotKind::Endpoint);
        if (split) { tokens[at] += 1; }
        publish_at(index, backend, path, tokens, at + 15, SnapshotKind::Endpoint);
        index.release_path(path);
        index.supersede(base, Supersession::Endpoint);
        require(index.snapshot(base).superseded != split,
                "only different partial tails protect the old endpoint");
        index.check_invariants();
    }
}

void test_unshared_boundary() {
    RecordingBackend backend;
    PrefixCacheIndex index(small_config(20, 4), backend);
    const auto tokens = make_tokens(64 * 6, 58);
    const auto path   = insert_sequence(index, backend, tokens);
    const SnapshotRef boundary =
        publish_at(index, backend, path, tokens, 64 * 2 + 5, SnapshotKind::Boundary);
    index.supersede(boundary, Supersession::Resumed);
    require(index.snapshot(boundary).superseded,
            "a boundary no other conversation shares must be superseded like any snapshot");
    index.note_hit(boundary);
    require(!index.snapshot(boundary).superseded, "a hit must retain it again");
    index.release_path(path);
    index.check_invariants();
}

// A short pause retains evidence. Sustained turnover must eventually displace
// both a one-time burst (#222) and a periodically reused document (#248).
void test_exact_retry() {
    require(private_retry_tail(64, 65) && private_retry_tail(65, 127) &&
                !private_retry_tail(0, 7) && !private_retry_tail(64, 64) &&
                !private_retry_tail(127, 128) && !private_retry_tail(127, 129),
            "an exact retry must not complete or cross a shared block");

    for (const auto count : {64U, 65U, 127U, 128U}) {
        RecordingBackend backend;
        PrefixCacheIndex index(small_config(0, 1), backend);
        auto tokens = make_tokens(count, 67);
        const auto hashes = block_lookup_hashes(tokens, {});
        const auto path = insert_sequence(index, backend, tokens);
        const auto hit = [&](bool exact) {
            return !index.match(tokens, hashes, {}, count, exact).candidates.empty();
        };
        (void)publish_at(index, backend, path, tokens, count, SnapshotKind::Tap, true);
        require(hit(true) && !hit(false), "sampling needs an exact-capable lookup");
        ++tokens.back();
        require(!hit(true), "an edited last token cannot reuse the hidden state");
        --tokens.back();
        (void)publish_at(index, backend, path, tokens, count, SnapshotKind::Tap);
        require(!hit(true), "a recycled snapshot cannot inherit sampling eligibility");
        index.release_path(path);
    }
}

void test_shared_grid() {
    BranchHistory history;
    const auto request = [&](std::string_view owner, PrefixGrid grid, unsigned edit = 0,
                             unsigned from = 0, unsigned observed = 0) {
        grid.identify(owner);
        unsigned cursor = 0;
        return history.predict(observed, from, 4096,
            [&](unsigned at) {
                require(at >= cursor, "compute the prefix keys in a single forward pass");
                cursor = at;
                return at + (edit && at > edit ? 1U : 0U);
            },
            [&](unsigned at, double votes) -> BranchHistory::Candidate {
                return {at, (at - from) * votes};
            }, grid);
    };
    const PrefixGrid fine{{512, 1024, 1536, 2048, 2560, 3072, 3584, 4096}};
    const PrefixGrid coarse{{1024, 2048, 3072}};
    require(!request("a", fine) && !request("a", coarse),
            "one session cannot earn a shared checkpoint by retrying");
    require(request("b", coarse, 2300) == 2048,
            "pick the deepest common grid point preceding the edit");
    require(!request("a", coarse, 0, 2048), "a covered grid point earns no split");
    require(!request("c", {}), "a request without the grid cannot spend a grid slot");
    history.clear();
    require(!request("", fine) && request("", coarse) == 3072,
            "independent anonymous requests can agree across two strides");
    require(request("b", fine, 0, 0, 1457) == 1457,
            "a precise observed divergence takes priority over grid demand");
    require(request("a", fine) == 1457, "the grid must not erase a learned divergence");
    history.clear();
    require(!request("a", coarse), "clear grid demand with the branch history");
    for (unsigned i = 0; i < 40; ++i) { (void)request("", {}); }
    require(!request("b", coarse), "old grid proposals expire even without grid traffic");
}

void test_message_spacing() {
    const TapHint turns[] = {{1024}, {2048}, {4096}, {5900}, {6144}, {7168}, {7800}};
    TapPlannerConfig config{.max_new_taps = 3, .message_spacing = 1024, .message_limit = 4};
    const auto plan = plan_taps(8192, 0, turns, {}, {}, config);
    require(plan.size() == 3 && plan[0].position == 4096 && plan[1].position == 7168 &&
                plan[0].placement == TapPlacement::Exact && !plan[0].boundary &&
                plan[1].placement == TapPlacement::Exact && !plan[1].boundary,
            "double the gap walking back from each selected message");
    config.message_spacing = 0;
    const TapExclusion media[] = {{7140, 7200}};
    const std::uint32_t resident[] = {6144};
    const auto after = plan_taps(8192, 4000, turns, resident, media, config);
    require(after.size() == 3 && after[0].position == 5900 && after[1].position == 7800,
            "zero considers the latest four turns without duplicating media or a retained state");
    MessageGrid grid{UINT32_MAX, 1ULL << 31};
    require(grid.take(1024) && !grid.take(1), "doubling a long message gap must not wrap");
}

void test_progress_points() {
    TapPlannerConfig config{.max_new_taps = 2, .progress_tokens = 1024};
    const std::array<TapExclusion, 1> media{{{2000, 2500}}};
    const auto plan = plan_taps(8192, 900, {}, {}, media, config);
    require(plan.size() == 2 && plan[0].position == 1024 && plan[1].position == 3072 &&
                plan[0].placement == TapPlacement::Exact && plan[1].placement == TapPlacement::Exact &&
                !plan[0].boundary && !plan[1].boundary,
            "keep the first affordable private progress checkpoints after a resume");
    const std::array<TapHint, 1> explicit_tap{{{3050, TapHintKind::Explicit}}};
    const auto near_cut = plan_taps(4096, 2017, explicit_tap, {}, {}, config);
    require(near_cut.size() == 2 && near_cut[0].position == 3050 &&
                near_cut[1].placement == TapPlacement::Flexible,
            "progress must not duplicate a nearby named checkpoint or resume");
    config.max_new_taps = 8;
    config.message_spacing = 512;
    config.message_limit = 4;
    config.history_limit = 1;
    const TapHint mix[] = {{512, TapHintKind::Explicit}, {4096}, {6144}};
    const auto bounded = plan_taps(8192, 0, mix, {}, {}, config);
    require(bounded.size() == 3 && bounded[0].position == 512 && bounded[1].position == 6144 &&
                bounded[2].position == 8191, "messages and intervals share one private budget");
    config.history_limit = 0;
    const auto none = plan_taps(8192, 0, mix, {}, {}, config);
    require(none.size() == 2 && none[0].position == 512 && none[1].position == 8191,
            "zero keeps an explicit marker and the prompt tail without automatic history");
    unsigned hits = 0;
    progress_points(UINT32_MAX - 260, UINT32_MAX, 256, [&](auto at) {
        require(at == UINT32_MAX - 255, "absolute progress overflow");
        return ++hits < 2;
    });
    require(hits == 1, "stop at the end of the token space");
}

void test_branch_history() {
    BranchHistory history;
    const auto tokens = make_tokens(15674, 145);
    const auto lookup = [&](std::uint32_t cut, std::uint32_t from, bool allow = true) {
        return history.predict(cut, from, tokens.size(),
            [&](auto at) { return block_lookup_hash(0, std::span(tokens).first(at), 0); },
            [&](auto at, double votes) -> BranchHistory::Candidate {
                if (!allow) { return {}; }
                return {at, (at - from) * votes};
            });
    };
    require(!lookup(7794, 0, false), "a refused capture is not a cache hit");
    require(lookup(0, 0) == 7794, "the next traversal can rebuild an evicted cut");
    require(lookup(7794, 0) == 7794 && lookup(14059, 0) == 7794,
            "recent repeated demand can outweigh one deeper match");
    require(lookup(0, 8192) == 14059 && !lookup(0, 15000),
            "ignore evidence covered by a better resident state");
    for (int i = 0; i < 300; ++i) { (void)lookup(0, 0); }
    require(!lookup(0, 0), "probing a prediction must not renew demand");
    require(lookup(4097, 0) == 4097, "remember a partial block");
    history.clear();
    require(!lookup(0, 0), "clearing the cache forgets observations");

    const TapPlannerConfig config{.ladder_tokens = 4096, .min_gap_tokens = 2048,
                                  .chunk_tokens = 2048};
    const std::array<TapHint, 3> hints{{{15667, TapHintKind::GenerationOpener},
                                         {15648, TapHintKind::MessageBoundary},
                                         {15667, TapHintKind::MessageBoundary}}};
    const auto planned = plan_taps(tokens.size(), 0, hints, {}, {}, config);
    require(planned.size() == 4 && planned.front().position == 6144 &&
                planned[1].position == 7482 &&
                planned.front().placement == TapPlacement::Flexible,
            "bound the first uncovered interval without losing the next checkpoint");
    auto shared = planned;
    prioritize_peer(shared, 0, 2048, 15616);
    require(shared.size() + 1 == planned.size() &&
                std::equal(shared.begin(), shared.end(), planned.begin() + 1),
            "a known peer takes priority over a speculative gap point");
    auto issued = planned;
    prioritize_peer(issued, 1, 6144, 15616);
    require(issued == planned, "a peer cannot remove an issued capture");
    prioritize_peer(issued, 0, 0, 4096);
    require(issued == planned, "a later tap cannot delay the requested branch");
    const std::array<std::uint32_t, 1> existing{5400};
    const auto covered = plan_taps(tokens.size(), 0, hints, existing, {}, config);
    require(covered.size() == 3 && covered.front().position >= existing.front() + 2048,
            "a balanced checkpoint must keep its distance from a retained frontier");
    require(publishes_in_prefill(15616, 15635) && !publishes_in_prefill(15617, 15635) &&
                publishes_in_prefill(15617, 15680),
            "a live peer can only wait for a tail if prefill completes its block");
    require(preceding_message(hints, 14059, tokens.size()) == 15648 &&
                preceding_message(hints, 15660, tokens.size()) == 0,
            "move the opener only before a short question after an edit");
    auto capped = config;
    capped.max_new_taps = 3;
    require(plan_taps(tokens.size(), 0, hints, {}, {}, capped).front().position == 7482,
            "a full tap budget must preserve the geometric ladder");
    const std::array<TapExclusion, 1> media{{{6100, 6200}}};
    require(plan_taps(tokens.size(), 0, hints, {}, media, config).front().position != 6144,
            "a balanced checkpoint cannot split an image");
}

void test_divergence() {
    RecordingBackend backend;
    PrefixCacheIndex index(small_config(64, 6), backend);
    const auto tokens = make_tokens(6 * 64, 91);
    const auto path = insert_sequence(index, backend, tokens);
    for (std::uint32_t cut = 64; cut < tokens.size(); ++cut) {
        auto edited = tokens;
        ++edited[cut];
        const auto result = index.match(edited, block_lookup_hashes(edited, {}), {}, edited.size());
        require(result.divergence == cut && result.path.size() == cut / 64 &&
                    result.candidates.empty(),
                "a partial block predicts the cut but cannot restore a running state");
    }
    index.release_path(path);
    index.check_invariants();

    std::vector<std::uint64_t> extras(tokens.size() / kBlockTokens, 17);
    const auto hashes = block_lookup_hashes(tokens, extras);
    std::vector<NodeRef> tagged;
    NodeRef parent;
    for (std::size_t i = 0; i < hashes.size(); ++i) {
        parent = index.insert_block(parent, hashes[i], std::span(tokens).subspan(i * 64, 64),
                                    extras[i], backend.allocate()).node;
        tagged.push_back(parent);
    }
    auto edit = tokens;
    ++edit[199];
    require(index.match(edit, block_lookup_hashes(edit, extras), extras, edit.size()).divergence == 199,
            "an adapter must allow a cut inside a block of the same identity");
    std::fill(extras.begin(), extras.end(), 23);
    require(!index.match(edit, block_lookup_hashes(edit, extras), extras, edit.size()).divergence,
            "other adapter keys must not contribute a match");
    index.release_path(tagged);
    index.check_invariants();

    auto source = publish_at(index, backend, path, tokens, 128, SnapshotKind::Tap);
    index.note_hit(source);
    const auto carried = index.supersede(source, Supersession::Resumed);
    require(!index.snapshot(source).hits, "a transferred hit must not stay on the ancestor");
    auto pressure = insert_sequence(index, backend, make_tokens(64 * 64, 92));
    const auto slot = index.acquire_device_slot();
    require(slot.has_value(), "no slot for the aged successor");
    auto successor = index.publish_snapshot(path[3], 256, {}, std::nullopt, *slot,
                                             SnapshotKind::Tap, carried);
    require(!index.snapshot(successor.snapshot).hits, "a delayed write must not revive stale credit");
    index.release_path(pressure);
    index.note_hit(successor.snapshot);
    const auto pending = index.supersede(successor.snapshot, Supersession::NextTap);
    auto next = publish_at(index, backend, path, tokens, 320, SnapshotKind::Tap);
    index.inherit_heat(next, pending);
    index.inherit_heat(next, carried);
    require(!index.snapshot(successor.snapshot).hits && index.snapshot(next).hits == 1,
            "a late predecessor transfers its credit once to the published child");
    index.check_invariants();

    ReuseHeat old, fresh;
    for (int i = 0; i < 16; ++i) { old.restored(0, 8); }
    require(old.at(4, 8) == 8 && old.at(8, 8) == 4 && old.at(0, 8) == 16,
            "a probe must neither consume nor warm a hit");
    fresh.restored(16, 8);
    fresh.restored(17, 8);
    require(fresh.hits(17, 8) > old.hits(17, 8) && !old.hits(UINT64_MAX, 8),
            "old demand must yield to the new working set");
    require(!predicted_tap(0, 16, 0, 1) &&
                predicted_tap(2048, 2060, 0, 1024) == 1984 &&
                predicted_tap(2049, 2060, 0, 1024) == 2048 &&
                predicted_tap(2049, 2060, 1025, 1024) == 2049 &&
                predicted_tap(2049, 2200, 0, 1024) == 2049 &&
                predicted_tap(2049, 2050, 0, 1024) == 2049 &&
                !predicted_tap(2049, 2049, 0, 1024),
            "allow a nearby edit without losing a deep split or moving a retry");
    require(branch_frontier(1027, 0, 64) == 1027 &&
                branch_frontier(1027, 0, 64, 256) == 1024 &&
                !branch_frontier(1027, 1024, 64) &&
                !branch_frontier(1027, UINT32_MAX, 64),
            "fixed-shape and exact frontiers must both advance beyond the ancestor");
}

void test_hits_expire() {
    enum class Age { Recent, OneWindow, TwoWindows };
    // Plain: a conversation's own snapshot hit right after its publication. Burst: a branch point
    // asked about in one burst right after its publication. Periodic: a branch point first asked
    // about after a pause. Returning: a conversation's own snapshot first hit after a pause.
    enum class Kind { Plain, Burst, Periodic, Returning };
    for (const Kind kind : {Kind::Plain, Kind::Burst, Kind::Periodic, Kind::Returning}) {
        const bool paused = kind == Kind::Periodic || kind == Kind::Returning;
        const bool branch = kind == Kind::Burst || kind == Kind::Periodic;
        for (const Age age : {Age::Recent, Age::OneWindow, Age::TwoWindows}) {
            RecordingBackend backend;
            // 8 slabs: two tail-less images. max_nodes 256: the window is 85 published blocks.
            PrefixCacheIndex index(small_config(8, 4), backend);
            // 48 blocks of other content, published before the document or between its
            // publication and its first hit: either way the hits happen at clock 56.
            const auto pause = make_tokens(64 * 48, 79);
            std::vector<NodeRef> pause_path;
            if (!paused) { pause_path = insert_sequence(index, backend, pause); }
            const auto doc      = make_tokens(64 * 4, 80);
            const auto doc_path = insert_sequence(index, backend, doc);
            const SnapshotRef document =
                publish_at(index, backend, doc_path, doc, 64 * 4, SnapshotKind::Tap);
            if (paused) { pause_path = insert_sequence(index, backend, pause); }
            if (branch) {
                // Its own prompt moved past it, then another request resumed from it: the questions
                // about a document branch here.
                index.supersede(document, Supersession::NextTap);
            }
            for (int hit = 0; hit < 9; ++hit) { index.note_hit(document); }
            require(index.snapshot(document).hits == 9 &&
                        index.snapshot(document).branch_point == branch &&
                        index.snapshot(document).periodic == paused,
                    "hits count while recent; a hit after half a window marks a periodic one");
            const auto chat      = make_tokens(64 * 4, 81);
            const auto chat_path = insert_sequence(index, backend, chat);
            const SnapshotRef conversation =
                publish_at(index, backend, chat_path, chat, 64 * 4, SnapshotKind::Endpoint);
            backup_snapshot(index, document);
            backup_snapshot(index, conversation);
            if (age != Age::Recent) {
                // Nine hits at block 56. Clock 136 leaves 2.44 hits, clock
                // 239 leaves 0.46. Only whole hits enter the density ranking.
                const std::uint32_t blocks = age == Age::OneWindow ? 72U : 175U;
                const auto other           = make_tokens(64 * blocks, 82);
                const auto other_path      = insert_sequence(index, backend, other);
                require(index.snapshot(document).hits == (age == Age::OneWindow ? 2U : 0U),
                        "the burst must decay even for a periodic branch");
                index.release_path(other_path);
            }
            const auto next      = make_tokens(64 * 4, 83);
            const auto next_path = insert_sequence(index, backend, next);
            const SnapshotRef fresh =
                publish_at(index, backend, next_path, next, 64 * 4, SnapshotKind::Endpoint);
            const std::uint32_t counted = age == Age::Recent ? 7U : age == Age::OneWindow ? 2U : 0U;
            require(index.snapshot(document).hits == counted,
                    "restore weights follow the published block clock");
            backup_snapshot(index, fresh);
            // Equal C / Z: the counted hits decide while there are any, and recency once they expired.
            const bool kept = counted > 0;
            require(index.snapshot(document).host == (kept ? CopyState::Resident : CopyState::Absent) &&
                        index.snapshot(conversation).host ==
                            (kept ? CopyState::Absent : CopyState::Resident),
                    kept ? "a document asked about within its counted hits must keep its Host copy"
                         : "a snapshot whose hits expired must yield its Host copy");
            index.note_hit(document);
            require(index.snapshot(document).hits == counted + 1U,
                    "a hit counts on top of the hits still counted");
            require(index.snapshot(document).periodic ==
                        (paused || age != Age::Recent),
                    "a hit after a window's pause marks a document asked about periodically");
            index.release_path(pause_path);
            index.release_path(doc_path);
            index.release_path(chat_path);
            index.release_path(next_path);
            index.check_invariants();
        }
    }
}

void test_recency_eviction() {
    for (const bool host : {false, true}) {
        RecordingBackend backend;
        auto config = small_config(host ? 8 : 0, host ? 3 : 2);
        config.recency_eviction = true;
        PrefixCacheIndex index(config, backend);
        const auto first  = insert_sequence(index, backend, make_tokens(128, 1));
        const auto second = insert_sequence(index, backend, make_tokens(128, 2));
        const auto a = publish_tap(index, first.back());
        const auto b = publish_tap(index, second.back());
        if (host) {
            backup_snapshot(index, a);
            backup_snapshot(index, b);
        }
        for (int i = 0; i < 10; ++i) { index.note_hit(b); }
        index.note_hit(a);
        index.publish_session("agent", 1, b, {});
        if (host) {
            const auto third = insert_sequence(index, backend, make_tokens(64, 3));
            const auto c = publish_tap(index, third.back());
            backup_snapshot(index, c);
            require(index.snapshot(a).host == CopyState::Resident &&
                        index.snapshot(b).host == CopyState::Absent,
                    "the last restore determines which host copy stays");
            const auto slot = index.acquire_device_slot();
            require(slot && index.valid(b) && index.snapshot(a).device_slot == kNoId,
                    "device pressure drops a redundant copy before the last copy");
            index.release_device_slot(*slot);
            index.release_path(third);
        } else {
            const auto slot = index.acquire_device_slot(index.estimate_priority(0, 64, false, {}));
            require(slot && index.valid(a) && !index.valid(b),
                    "the latest restore outranks prior demand, a name and publication order");
            index.release_device_slot(*slot);
        }
        index.release_path(first);
        index.release_path(second);
        index.check_invariants();
    }
}

void test_rolling_demand() {
    RecordingBackend backend;
    PrefixCacheIndex index(small_config(0, 5), backend);
    const auto tokens = make_tokens(256, 91);
    const auto path = insert_sequence(index, backend, tokens);
    const auto root = publish_tap(index, path[0]);
    const auto exact = publish_tap(index, path[1]);
    const auto deeper = publish_tap(index, path[2]);
    for (int i = 0; i < 4; ++i) { index.note_hit(root); }
    index.note_hit(exact);
    for (int i = 0; i < 9; ++i) { index.note_hit(deeper); }
    index.publish_session("one", 1, root, {});
    require(index.rolling_heat(exact, "two").weight == 1,
            "a different owner cannot inherit a named ancestor's demand");
    const auto credit = index.rolling_heat(exact, "one");
    require(credit.weight == 4, "only exact ancestors count and one request counts once");
    const auto slot = index.acquire_device_slot();
    const auto next = index.publish_snapshot(path[3], 256, {}, std::nullopt, *slot,
                                             SnapshotKind::Endpoint, credit);
    require(next.created && index.snapshot(next.snapshot).hits == 4 &&
                index.snapshot(root).hits == 4 && index.snapshot(exact).hits == 1,
            "a rolling extension keeps the strongest demand without touching the old path");
    const auto other = insert_sequence(index, backend, make_tokens(128, 99));
    const auto unrelated = publish_tap(index, other[1]);
    require(!index.rolling_heat(unrelated, "one").weight, "a different token path inherits no demand");
    index.release_path(other);
    index.release_path(path);
    index.check_invariants();
}

void test_cancelled_progress() {
    RecordingBackend backend;
    PrefixCacheIndex index(small_config(0, 1), backend);
    const auto tokens = make_tokens(192, 7);
    const auto path = insert_sequence(index, backend, tokens);
    const auto tap = publish_tap(index, path[1]);
    const std::span taps(&tap, 1);
    require(!index.kept_progress({}, 64, 192) && !index.kept_progress(taps, 128, 192),
            "an existing match or the resumed frontier cannot salvage new work");
    require(index.kept_progress(taps, 64, 192), "a surviving prefill tap salvages a cancelled request");
    index.supersede(tap, Supersession::NextTap);
    require(index.kept_progress(taps, 64, 192), "a superseded but readable tap still serves a retry");
    const auto endpoint = publish_at(index, backend, path, tokens, 171, SnapshotKind::Endpoint);
    require(!index.kept_progress(taps, 64, 192), "a recycled slot must not credit another request");
    require(index.kept_progress(std::span(&endpoint, 1), 128, 192),
            "a newly published endpoint keeps progress inside a block");
    require(!index.kept_progress(std::span(&endpoint, 1), 128, 171) &&
                index.kept_progress(std::span(&endpoint, 1), 128, 0),
            "an exact prompt retry needs final hidden state, an extension does not");
    const auto full = publish_at(index, backend, path, tokens, 192, SnapshotKind::Tap, true);
    require(index.kept_progress(std::span(&full, 1), 128, 192),
            "a complete prompt with final hidden state can be retried");
    index.release_path(path);
    index.check_invariants();
}

void test_edited_session_pressure() {
    enum class Turn { Edit, Short, Same, Shared, Late, Expired, Return, Disabled };
    for (const auto turn : {Turn::Edit, Turn::Short, Turn::Same, Turn::Shared, Turn::Late,
                            Turn::Expired, Turn::Return, Turn::Disabled}) {
        RecordingBackend backend;
        auto config = small_config(0, 3);
        config.release_diverged_checkpoints = turn != Turn::Disabled;
        PrefixCacheIndex index(config, backend);
        auto before = make_tokens(128, 1);
        auto after = before;
        after[turn == Turn::Same ? 108 : 88] += 1;
        const auto spare = insert_sequence(index, backend, make_tokens(128, 3));
        const auto a = insert_sequence(index, backend, before);
        const auto b = insert_sequence(index, backend, after);
        const auto cold = publish_at(index, backend, spare, make_tokens(128, 3), 100, SnapshotKind::Endpoint);
        const auto old = publish_at(index, backend, a, before, 100, SnapshotKind::Endpoint);
        const auto next = publish_at(index, backend, b, after, 120, SnapshotKind::Endpoint);
        index.note_hit(old);
        index.publish_session("one", 3, old, {}, a, before, 96);
        if (turn == Turn::Shared) { index.publish_session("two", 4, old, {}, a, before, 96); }
        if (turn == Turn::Expired) {
            for (int i = 0; i < 8; ++i) { index.admitted(); }
        }
        index.publish_session("one", turn == Turn::Late ? 2 : 5, next, {}, b, after,
                              turn == Turn::Short ? 90 : 118);
        require(index.valid(old), "an edit alone cannot free the old endpoint");
        if (turn == Turn::Return) { index.note_hit(old); }
        const auto slot = index.acquire_device_slot();
        require(slot && index.valid(old) != (turn == Turn::Edit) &&
                    (turn != Turn::Edit || (index.valid(cold) && index.valid(next))),
                "only a newer exclusive edit can release a hot endpoint");
        index.release_device_slot(*slot);
        index.release_path(spare);
        index.release_path(a);
        index.release_path(b);
        index.check_invariants();
    }
}

void test_named_sessions() {
    // Equal value and no hits. A named endpoint outlives a newer anonymous
    // one, until it moves to another branch or its last completion expires.
    for (const bool expired : {false, true}) {
        RecordingBackend backend;
        PrefixCacheIndex index(small_config(0, 2), backend);
        const auto first = insert_sequence(index, backend, make_tokens(128, 1));
        const auto second = insert_sequence(index, backend, make_tokens(128, 2));
        const auto a = publish_tap(index, first.back());
        const auto b = publish_tap(index, second.back());
        index.publish_session("agent", 9, {}, std::span(&a, 1));
        index.publish_session("agent", 8, b, {}); // a late result
        require(!index.snapshot(a).hits, "a name must not count as a restore");
        for (int i = 0; i < (expired ? 8 : 7); ++i) { index.admitted(); }
        const auto slot = index.acquire_device_slot();
        require(slot && index.valid(a) != expired && index.valid(b) == expired,
                "live session protection must expire even when no new image fits");
        index.release_device_slot(*slot);
        index.release_path(first);
        index.release_path(second);
        index.check_invariants();
    }
    RecordingBackend backend;
    PrefixCacheIndex index(small_config(0, 3), backend);
    const auto tokens = make_tokens(128, 7);
    const auto path = insert_sequence(index, backend, tokens);
    const auto a = publish_at(index, backend, path, tokens, 64, SnapshotKind::Endpoint);
    const auto b = publish_at(index, backend, path, tokens, 128, SnapshotKind::Endpoint);
    const std::string other("A\0B", 3);
    index.publish_session("A", 10, a, {});
    index.publish_session(other, 11, a, {});
    index.supersede(a, Supersession::Endpoint, "A", 12);
    require(!index.snapshot(a).superseded, "a different owner still needs the branch");
    index.publish_session(other, 13, b, {});
    index.supersede(a, Supersession::Endpoint, "A", 9);
    require(!index.snapshot(a).superseded, "a late completion cannot displace its successor");
    index.supersede(a, Supersession::Endpoint, "A", 12);
    require(index.snapshot(a).superseded, "the last owner can move past its own endpoint");
    index.publish_session(other, 15, {}, {});
    index.publish_session(other, 14, b, {});
    index.supersede(b, Supersession::Endpoint);
    require(index.snapshot(b).superseded, "a turn without a snapshot fences a late completion");
    index.release_path(path);
    index.check_invariants();

    // With only one slot the same owner must be able to advance during
    // prefill. Otherwise a cheaper successor cannot displace its own base.
    PrefixCacheIndex single(small_config(0, 1), backend);
    const auto only = insert_sequence(single, backend, tokens);
    const auto base = publish_at(single, backend, only, tokens, 64, SnapshotKind::Endpoint);
    single.publish_session("agent", 1, base, {});
    single.supersede(base, Supersession::Resumed, "agent", 2);
    const auto available = single.acquire_device_slot(0.0);
    require(available && !single.valid(base), "one device slot must be able to move forward");
    single.release_device_slot(*available);
    single.release_path(only);
    single.check_invariants();

    SessionHistory history;
    SessionTarget oldest, newest, late;
    history.publish("first", 2, oldest);
    for (std::size_t i = 0; i < SessionHistory::kCapacity; ++i) {
        newest.reset();
        history.publish(std::to_string(i), i + 3, newest);
    }
    history.publish("first", 1, late);
    require(!late && !history.live(oldest, 8) && history.live(newest, 8),
            "metadata replacement must fence delayed completions without holding the image");
}

// A conversation is resumed once per turn, and each turn publishes new snapshots: they carry the
// hits the snapshot they superseded still counted, so the lineage keeps its rank turn after turn
// (§9.3). Only an endpoint gives way to an endpoint: a client that re-renders the reply resumes
// its next turn from the tap again.
void test_lineage_hits() {
    RecordingBackend backend;
    PrefixCacheIndex index(small_config(64, 6), backend);
    const auto tokens = make_tokens(64 * 12 + 1, 90);
    const auto path   = insert_sequence(index, backend, tokens);
    SnapshotRef resume = publish_at(index, backend, path, tokens, 64 * 2, SnapshotKind::Tap);
    for (std::uint32_t turn = 1; turn <= 3; ++turn) {
        index.note_hit(resume);
        const auto carried = index.supersede(resume, Supersession::Resumed);
        require(std::uint32_t(carried.weight + 0.5) == turn, "a superseded snapshot passes on the hits it counted");
        require(index.estimate_priority(64 * 2 * turn, 64 * 2 * (turn + 1), false, carried) >
                    index.estimate_priority(64 * 2 * turn, 64 * 2 * (turn + 1), false),
                "a lineage's hits raise the claim of its next snapshot");
        const auto slot = index.acquire_device_slot();
        require(slot.has_value(), "no slot for the next turn's tap");
        resume = index
                     .publish_snapshot(path[2 * (turn + 1) - 1], 64 * 2 * (turn + 1), {},
                                       std::nullopt, *slot, SnapshotKind::Tap, carried)
                     .snapshot;
        require(index.snapshot(resume).hits == turn, "the next turn's tap starts with them");
    }
    // A turn that publishes only its endpoint leaves the tap it resumed from retained.
    index.note_hit(resume);
    const SnapshotRef endpoint =
        publish_at(index, backend, path, tokens, 64 * 9 + 7, SnapshotKind::Endpoint);
    require(index.supersede(resume, Supersession::Endpoint).weight == 0 &&
                !index.snapshot(resume).superseded,
            "an endpoint must not supersede the tap a re-rendering client resumes from");
    // An echoing client resumes from the endpoint, and its next endpoint moves past it.
    index.note_hit(endpoint);
    require(index.supersede(endpoint, Supersession::Endpoint).weight == 1 &&
                index.snapshot(endpoint).superseded,
            "an endpoint must supersede the endpoint its lineage resumed from");
    require(index.supersede(endpoint, Supersession::Endpoint).weight == 0,
            "a superseded snapshot passes on nothing again");
    index.release_path(path);
    index.check_invariants();
}

// The production failure: a conversation resuming turn after turn under Host pressure, next to a
// deep stale conversation. Each turn resumes from the previous turn's endpoint and publishes a
// deeper one; the new endpoint must always survive to serve the next turn.
void test_lineage_under_pressure() {
    RecordingBackend backend;
    PrefixCacheIndex index(small_config(16, 4), backend);
    const auto stale_tokens = make_tokens(64 * 40 + 1, 40);
    const auto stale_path   = insert_sequence(index, backend, stale_tokens);
    const SnapshotRef stale =
        publish_at(index, backend, stale_path, stale_tokens, 64 * 40 - 7, SnapshotKind::Endpoint);
    backup_snapshot(index, stale);
    index.release_path(stale_path);

    const auto tokens = make_tokens(64 * 30 + 1, 41);
    const auto path   = insert_sequence(index, backend, tokens);
    // An aligned tap early in the conversation (the Legacy valuation anchored every later
    // endpoint to it and kept evicting them).
    SnapshotRef resume = publish_at(index, backend, path, tokens, 64 * 4, SnapshotKind::Tap);
    backup_snapshot(index, resume);
    for (std::uint32_t turn = 1; turn <= 8; ++turn) {
        const std::uint32_t frontier = 64 * 4 + turn * 200 + 13;
        index.note_hit(resume);
        const SnapshotRef tip =
            publish_at(index, backend, path, tokens, frontier, SnapshotKind::Endpoint);
        index.supersede(resume, Supersession::Resumed);
        backup_snapshot(index, tip);
        // Other traffic writes to the Host tier before this conversation's next turn arrives (a
        // short new conversation here): that allocation used to evict the newest endpoint.
        const auto noise_tokens = make_tokens(64 * 2 + 1, 100 + turn);
        const auto noise_path   = insert_sequence(index, backend, noise_tokens);
        backup_snapshot(index, publish_at(index, backend, noise_path, noise_tokens, 64 * 2 - 5,
                                          SnapshotKind::Endpoint));
        index.release_path(noise_path);
        require(index.valid(tip) && index.snapshot(tip).host == CopyState::Resident,
                "the newest endpoint must keep its Host copy");
        const std::vector<TokenId> next(tokens.begin(), tokens.begin() + frontier + 50);
        const auto hashes = block_lookup_hashes(next, {});
        const MatchResult match =
            index.match(next, hashes, {}, static_cast<std::uint32_t>(next.size()));
        require(!match.candidates.empty() && match.candidates.front().snapshot == tip,
                "the next turn must resume from the newest endpoint");
        resume = tip;
    }
    require(index.stats().superseded_evictions >= 6, "superseded endpoints must make the room");
    index.release_path(path);
    index.check_invariants();
}

// Questions about one long document (issue #222): every request sends the document with a
// different short question, one request at a time. The first request's deepest ladder tap serves
// every later question; each question's own tap holds the question in its tail and serves nobody
// else. The tap must survive the first request's block write-through into a Host tier too small
// for its blocks, and then stay a branch point however many questions resume from it.
void test_questions_about_one_document() {
    RecordingBackend backend;
    // 20 slabs hold four tail-less images and one with a tail (21) only after one is evicted, and
    // the 14 blocks need more than is left. Three Device slots.
    PrefixCacheIndex index(small_config(20, 3), backend);
    const auto document                     = make_tokens(64 * 14 + 10, 70);
    const std::vector<std::uint32_t> ladder = {64 * 4, 64 * 8, 64 * 10, 64 * 12};
    const std::uint32_t question_tap        = 64 * 14 + 20;
    std::vector<SnapshotRef> first_taps;
    // One request as the hybrid program serves it: resume from the chosen snapshot, capture the
    // planned taps past it (each superseding the snapshot it resumed from and the lane's previous
    // tap), write each image through to the Host tier when it fits, then at release the lane's
    // blocks, and unpin its path. Returns the tokens reused.
    const auto serve = [&](std::uint32_t question) {
        auto prompt      = document;
        const auto words = make_tokens(30, 1000 + question);
        prompt.insert(prompt.end(), words.begin(), words.end());
        const auto hashes            = block_lookup_hashes(prompt, {});
        const auto n                 = static_cast<std::uint32_t>(prompt.size());
        const MatchResult match      = index.match(prompt, hashes, {}, n);
        const AdmissionChoice choice = index.choose(match, n);
        SnapshotRef resume;
        std::uint32_t reused = 0;
        if (choice.candidate) {
            resume = match.candidates[*choice.candidate].snapshot;
            reused = match.candidates[*choice.candidate].frontier;
            index.note_hit(resume);
        }
        const auto path = insert_sequence(index, backend, prompt);
        SnapshotRef previous;
        std::uint32_t base                   = reused;
        std::vector<std::uint32_t> frontiers = ladder;
        frontiers.push_back(question_tap);
        for (const std::uint32_t frontier : frontiers) {
            if (frontier <= reused) { continue; }
            if (resume.valid()) {
                index.supersede(resume, Supersession::Resumed);
                resume = {};
            }
            if (previous.valid()) { index.supersede(previous, Supersession::NextTap); }
            const std::uint32_t tail = frontier % kBlockTokens;
            const auto slot =
                index.acquire_device_slot(index.estimate_priority(base, frontier, tail != 0));
            if (!slot) { continue; }
            std::optional<std::uint32_t> tail_id;
            if (tail != 0) { tail_id = backend.allocate(); }
            const PublishResult published = index.publish_snapshot(
                path[frontier / kBlockTokens - 1], frontier,
                std::span<const TokenId>(prompt.data() + frontier - tail, tail), tail_id, *slot,
                SnapshotKind::Tap);
            require(published.created, "a tap of a new question must be new");
            index.pin_snapshot(published.snapshot);
            if (index.begin_snapshot_host_fill(published.snapshot)) {
                index.complete_snapshot_host_fill(published.snapshot);
            }
            index.unpin_snapshot(published.snapshot);
            if (question == 0) { first_taps.push_back(published.snapshot); }
            previous = published.snapshot;
            base     = frontier;
        }
        for (const NodeRef node : path) {
            if (index.node(node).host != CopyState::Absent) { continue; }
            index.pin_node(node);
            const bool written = index.begin_host_fill(node).has_value();
            if (written) { index.complete_host_fill(node); }
            index.unpin_node(node);
            if (!written) { break; }
        }
        index.release_path(path);
        index.check_invariants();
        return reused;
    };
    require(serve(0) == 0, "the first question has nothing to resume from");
    require(index.stats().host_free_slabs < 4, "the blocks must fill the Host tier");
    require(!index.valid(first_taps[0]) && !index.valid(first_taps[1]),
            "superseded taps without a Device copy must make the room");
    require(index.valid(first_taps[3]) && index.snapshot(first_taps[3]).device_slot != kNoId,
            "the deepest ladder tap keeps its Device copy");
    for (std::uint32_t question = 1; question <= 8; ++question) {
        require(serve(question) == 64 * 12,
                "question " + std::to_string(question) + " must resume from the ladder tap");
        require(!index.snapshot(first_taps[3]).superseded,
                "a tap that later questions resume from must stay retained");
    }
}

// The first question about a new document when other conversations hold the Device slots (here
// one slot): each tap of the prompt takes the slot of the tap before it, which keeps only its Host
// copy. The lane's block write-through at release evicts superseded taps first, but not the newest
// one: the next question resumes from it, and the blocks being written are its own (§9.3).
void test_write_through_keeps_superseded_tap() {
    RecordingBackend backend;
    // 20 slabs: three images and the question tap's tail (13) leave 7 for the 14 blocks.
    PrefixCacheIndex index(small_config(20, 1), backend);
    const auto document = make_tokens(64 * 14 + 10, 71);
    SnapshotRef early_tap;
    SnapshotRef ladder_tap;
    const auto serve = [&](std::uint32_t question) {
        auto prompt      = document;
        const auto words = make_tokens(30, 2000 + question);
        prompt.insert(prompt.end(), words.begin(), words.end());
        const auto hashes            = block_lookup_hashes(prompt, {});
        const auto n                 = static_cast<std::uint32_t>(prompt.size());
        const MatchResult match      = index.match(prompt, hashes, {}, n);
        const AdmissionChoice choice = index.choose(match, n);
        SnapshotRef resume;
        std::uint32_t reused = 0;
        if (choice.candidate) {
            resume = match.candidates[*choice.candidate].snapshot;
            reused = match.candidates[*choice.candidate].frontier;
            index.note_hit(resume);
        }
        const auto path = insert_sequence(index, backend, prompt);
        SnapshotRef previous;
        SnapshotRef superseded;
        for (const std::uint32_t frontier : {64U * 8U, 64U * 12U, 64U * 14U + 20U}) {
            if (frontier <= reused) { continue; }
            if (resume.valid()) {
                index.supersede(resume, Supersession::Resumed);
                resume = {};
            }
            if (previous.valid()) {
                index.supersede(previous, Supersession::NextTap);
                superseded = previous;
            }
            const std::uint32_t tail = frontier % kBlockTokens;
            const auto slot          = index.acquire_device_slot();
            require(slot.has_value(), "a tap takes the slot of the tap before it");
            std::optional<std::uint32_t> tail_id;
            if (tail != 0) { tail_id = backend.allocate(); }
            const SnapshotRef tap =
                index
                    .publish_snapshot(
                        path[frontier / kBlockTokens - 1], frontier,
                        std::span<const TokenId>(prompt.data() + frontier - tail, tail), tail_id,
                        *slot, SnapshotKind::Tap)
                    .snapshot;
            index.pin_snapshot(tap);
            const bool backed = index.begin_snapshot_host_fill(tap);
            if (backed) { index.complete_snapshot_host_fill(tap); }
            index.unpin_snapshot(tap);
            require(backed || question != 0, "the first question's taps fit the Host tier");
            if (question == 0 && frontier == 64U * 8U) { early_tap = tap; }
            if (question == 0 && frontier == 64U * 12U) { ladder_tap = tap; }
            previous = tap;
        }
        for (const NodeRef node : path) {
            if (index.node(node).host != CopyState::Absent) { continue; }
            index.pin_node(node);
            const bool written = index.begin_host_fill(node, superseded).has_value();
            if (written) { index.complete_host_fill(node); }
            index.unpin_node(node);
            if (!written) { break; }
        }
        index.release_path(path);
        index.check_invariants();
        return reused;
    };
    require(serve(0) == 0, "the first question has nothing to resume from");
    require(!index.valid(early_tap), "an older superseded tap must make room for the blocks");
    require(index.valid(ladder_tap) && index.snapshot(ladder_tap).device_slot == kNoId &&
                index.snapshot(ladder_tap).host == CopyState::Resident,
            "the write-through must keep the Host copy of the lane's newest superseded tap");
    require(serve(1) == 64 * 12, "the next question must resume from the ladder tap");
}

// A snapshot whose image holds a Device slot keeps its tail on the Device, so a Host eviction
// takes only its Host copy. Before, Device pressure evicted the tail first, and a lane's block
// write-through then removed the snapshot whole: another conversation's resume point, whose image
// was still on the Device. A 4 GiB Host tier served issue #222's rotation less than 2 GiB did.
void test_slot_snapshot_keeps_tail() {
    RecordingBackend backend;
    // 5 slabs: one image with its tail.
    PrefixCacheIndex index(small_config(5, 2), backend);
    const auto chat      = make_tokens(64 * 2 + 10, 90);
    const auto chat_path = insert_sequence(index, backend, chat);
    for (const NodeRef node : chat_path) { index.pin_node(node); }
    const SnapshotRef resume =
        publish_at(index, backend, chat_path, chat, 64 * 2 + 10, SnapshotKind::Endpoint);
    for (const NodeRef node : chat_path) { index.unpin_node(node); }
    backup_snapshot(index, resume);
    index.release_path(chat_path);
    // Device pressure takes the unbacked blocks' only copies last; the tail is not offered.
    require(index.device_evictable_blocks() == 2,
            "a Device-slot snapshot's tail must not be a Device eviction candidate");
    const auto other      = make_tokens(64, 91);
    const auto other_path = insert_sequence(index, backend, other);
    index.pin_node(other_path[0]);
    const auto slab = index.begin_host_fill(other_path[0]);
    require(slab.has_value(), "the write-through takes the Host copy of a snapshot whole on the Device");
    index.complete_host_fill(other_path[0]);
    index.unpin_node(other_path[0]);
    const SnapshotView view = index.snapshot(resume);
    require(index.valid(resume) && view.host == CopyState::Absent && view.device_slot != kNoId &&
                view.tail_device_copy == CopyState::Resident,
            "the snapshot must stay whole on the Device after its Host copy yields");
    index.release_path(other_path);
    index.check_invariants();
}

// A full-pool admission can reclaim the last pages from slot images. Its own pinned source
// stays intact. A Host image alone cannot restore a tail if the Host stores no blocks.
void test_admission_reclaims_slot_tails() {
    for (bool host_blocks : {false, true}) {
        RecordingBackend backend;
        auto config        = small_config(32, 3);
        config.host_blocks = host_blocks;
        PrefixCacheIndex index(config, backend);
        const auto chat = make_tokens(64 + 12, 91);
        const auto path = insert_sequence(index, backend, chat);
        const auto tap  = publish_tap(index, path[0]);
        const auto sole = publish_at(index, backend, path, chat, 69, SnapshotKind::Endpoint);
        const auto copy = publish_at(index, backend, path, chat, 76, SnapshotKind::Endpoint);
        backup_snapshot(index, copy);
        index.release_path(path);
        require(index.device_evictable_blocks() == 1 && index.admission_reclaimable_blocks() == 3,
                "admission counts one path block and both protected tails");
        index.pin_snapshot(sole);
        require(index.admission_reclaimable_blocks() == 1 && index.evict_device_blocks(1) == 0,
                "only the other tail is available to admission");
        index.pin_snapshot(copy);
        require(index.admission_reclaimable_blocks() == 0 && !index.evict_slot_tail(),
                "pinned sources and a slot without a tail cannot supply a page");
        index.unpin_snapshot(copy);
        require(index.evict_slot_tail() && backend.live.size() == 2 && index.valid(sole) &&
                    index.valid(tap) && index.valid(copy) == host_blocks,
                "the image survives exactly when its tail can be restored");
        index.check_invariants();
        index.pin_node(path[0]);
        index.unpin_snapshot(sole);
        require(index.admission_reclaimable_blocks() == 1 && index.evict_slot_tail() &&
                    !index.valid(sole) && backend.live.size() == 1 && index.valid(tap),
                "a Device-only image yields its page but a whole-block tap keeps its slot");
        index.unpin_node(path[0]);
        index.check_invariants();
    }
}

// A lane's blocks serve the snapshots it published: their write-through displaces no retained
// snapshot worth more than the most valuable of those.
void test_write_through_claim() {
    RecordingBackend backend;
    // 4 slabs: one tail-less image.
    PrefixCacheIndex index(small_config(4, 4), backend);
    const auto a      = make_tokens(64 * 8, 92);
    const auto path_a = insert_sequence(index, backend, a);
    const SnapshotRef valuable =
        publish_at(index, backend, path_a, a, 64 * 8, SnapshotKind::Boundary);
    backup_snapshot(index, valuable);
    index.release_path(path_a);
    const auto b            = make_tokens(64 * 2, 93);
    const auto path_b       = insert_sequence(index, backend, b);
    const SnapshotRef cheap = publish_tap(index, path_b[1]);
    const SnapshotRef published[] = {cheap, valuable};
    require(index.retained_priority(std::span<const SnapshotRef>(published, 1)) <
                index.retained_priority(std::span<const SnapshotRef>(published, 2)),
            "the claim is the most valuable retained snapshot");
    require(index.retained_priority({}) == -std::numeric_limits<double>::infinity(),
            "a lane that published nothing claims nothing");
    const double claim = index.retained_priority(std::span<const SnapshotRef>(published, 1));
    index.pin_node(path_b[0]);
    require(!index.begin_host_fill(path_b[0], {}, claim).has_value(),
            "a lane's blocks must not displace a retained snapshot worth more than its own");
    require(index.snapshot(valuable).host == CopyState::Resident,
            "the more valuable snapshot keeps its Host copy");
    index.supersede(cheap, Supersession::NextTap);
    require(index.retained_priority(std::span<const SnapshotRef>(published, 1)) ==
                -std::numeric_limits<double>::infinity(),
            "a superseded snapshot claims nothing");
    const auto slab = index.begin_host_fill(path_b[0]);
    require(slab.has_value() && index.snapshot(valuable).host == CopyState::Absent,
            "without a claim the write-through takes the Host copy of a snapshot whole on the Device");
    index.complete_host_fill(path_b[0]);
    index.unpin_node(path_b[0]);
    index.release_path(path_b);
    index.check_invariants();
}

// The image a lane writes to the Host never displaces the lane's newest superseded tap, as its
// block write-through does not: the next question about the same document resumes from it.
void test_image_write_keeps_superseded_tap() {
    for (const bool keep : {true, false}) {
        RecordingBackend backend;
        // 8 slabs: two tail-less images.
        PrefixCacheIndex index(small_config(8, 4), backend);
        const auto other      = make_tokens(64 * 8, 94);
        const auto other_path = insert_sequence(index, backend, other);
        const SnapshotRef valuable =
            publish_at(index, backend, other_path, other, 64 * 8, SnapshotKind::Boundary);
        backup_snapshot(index, valuable);
        index.release_path(other_path);
        const auto doc      = make_tokens(64 * 3, 95);
        const auto doc_path = insert_sequence(index, backend, doc);
        const SnapshotRef ladder = publish_tap(index, doc_path[1]);
        backup_snapshot(index, ladder);
        const SnapshotRef opener = publish_tap(index, doc_path[2]);
        index.supersede(ladder, Supersession::NextTap);
        index.pin_snapshot(opener);
        const bool written = index.begin_snapshot_host_fill(opener, keep ? ladder : SnapshotRef{});
        if (written) { index.complete_snapshot_host_fill(opener); }
        index.unpin_snapshot(opener);
        if (keep) {
            require(!written && index.valid(ladder) &&
                        index.snapshot(ladder).host == CopyState::Resident,
                    "the lane's own image must not displace its newest superseded tap");
        } else {
            require(written && (!index.valid(ladder) || index.snapshot(ladder).host ==
                                                            CopyState::Absent),
                    "without the keep a superseded tap yields its slabs first");
        }
        require(index.snapshot(valuable).host == CopyState::Resident,
                "the more valuable snapshot keeps its Host copy");
        index.release_path(doc_path);
        index.check_invariants();
    }
}

void test_image_only_host_tier() {
    RecordingBackend backend;
    PrefixIndexConfig config = small_config(8, 1);
    config.image_slabs       = 1;
    config.host_blocks       = false;
    PrefixCacheIndex index(config, backend);
    const auto a      = make_tokens(64, 15);
    const auto path_a = insert_sequence(index, backend, a);
    index.pin_node(path_a[0]);
    require(!index.begin_host_fill(path_a[0]).has_value(),
            "an image-only host tier must not back KV blocks");
    index.unpin_node(path_a[0]);

    // Endpoint with a tail; its host copy holds the image only.
    const auto tail_tokens      = make_tokens(10, 16);
    const auto slot             = index.acquire_device_slot();
    const std::uint32_t tail_id = backend.allocate();
    const PublishResult endpoint =
        index.publish_snapshot(path_a[0], 74, tail_tokens, tail_id, *slot, SnapshotKind::Endpoint);
    backup_snapshot(index, endpoint.snapshot);
    require(index.snapshot(endpoint.snapshot).host_slabs.size() == 1,
            "an image-only host copy must not reserve a tail slab");
    index.release_path(path_a);
    index.check_invariants();

    // The tail is unbacked: once its image leaves the Device slot, evicting the tail loses the
    // snapshot even though its image is on host.
    const auto taken = index.acquire_device_slot();
    require(taken.has_value() && index.valid(endpoint.snapshot) &&
                index.snapshot(endpoint.snapshot).device_slot == kNoId,
            "an image-backed owner gives up its Device slot");
    index.release_device_slot(*taken);
    std::uint32_t released = 0;
    while (index.valid(endpoint.snapshot) && released < 4) {
        released += index.evict_device_blocks(1);
        index.check_invariants();
    }
    require(!index.valid(endpoint.snapshot), "a snapshot without its tail KV must be removed");
    require(index.stats().host_free_slabs == 8, "the removed snapshot's image slab was leaked");
}

// A pinned snapshot keeps its anchor path: evicting an unbacked path block would lose the node
// and every snapshot anchored below it, the pinned one included.
void test_snapshot_pin_holds_anchor_path() {
    {
        // A snapshot Host write in flight after its sequence released the path.
        RecordingBackend backend;
        PrefixCacheIndex index(small_config(64), backend);
        const auto tokens     = make_tokens(64 * 4, 11);
        const auto path       = insert_sequence(index, backend, tokens);
        const SnapshotRef tap = publish_tap(index, path[3]);
        index.release_path(path);
        index.pin_snapshot(tap);
        index.check_invariants();
        require(index.device_evictable_blocks() == 0, "a pinned snapshot's path is not evictable");
        require(index.begin_snapshot_host_fill(tap), "no slabs for the snapshot write");
        require(index.evict_device_blocks(10) == 0, "eviction took a pinned snapshot's path");
        require(index.valid(tap), "the pinned snapshot was lost");
        index.complete_snapshot_host_fill(tap);
        index.unpin_snapshot(tap);
        index.check_invariants();
        require(index.evict_device_blocks(10) == 4, "an unpinned path is evictable again");
        require(!index.valid(tap), "a snapshot whose path lost its last copy is removed");
        index.check_invariants();
    }
    {
        // An aborted write returns the path to the LRU.
        RecordingBackend backend;
        PrefixCacheIndex index(small_config(64), backend);
        const auto path       = insert_sequence(index, backend, make_tokens(64 * 2, 12));
        const SnapshotRef tap = publish_tap(index, path[1]);
        index.release_path(path);
        index.pin_snapshot(tap);
        require(index.begin_snapshot_host_fill(tap), "no slabs for the snapshot write");
        index.abort_snapshot_host_fill(tap);
        index.unpin_snapshot(tap);
        index.check_invariants();
        require(index.device_evictable_blocks() == 2, "an aborted write keeps no pins");
    }
    {
        // Pins on snapshots sharing ancestors add up, and so do repeated pins of one snapshot.
        RecordingBackend backend;
        PrefixCacheIndex index(small_config(64, 3), backend);
        const auto path         = insert_sequence(index, backend, make_tokens(64 * 4, 13));
        const SnapshotRef upper = publish_tap(index, path[1]);
        const SnapshotRef lower = publish_tap(index, path[3]);
        index.release_path(path);
        index.pin_snapshot(upper);
        index.pin_snapshot(lower);
        index.pin_snapshot(lower);
        index.check_invariants();
        index.unpin_snapshot(lower);
        require(index.evict_device_blocks(10) == 0, "a twice pinned snapshot lost its path");
        index.unpin_snapshot(lower);
        index.check_invariants();
        require(index.evict_device_blocks(10) == 2, "only the blocks below the pinned one go");
        require(index.valid(upper) && !index.valid(lower), "the pinned snapshot must survive");
        index.unpin_snapshot(upper);
        index.check_invariants();
        require(index.evict_device_blocks(10) == 2 && !index.valid(upper),
                "the rest of the path is evictable once unpinned");
    }
    {
        // A root-anchored snapshot pins no node.
        RecordingBackend backend;
        PrefixCacheIndex index(small_config(64), backend);
        const auto tokens = make_tokens(64 * 2, 14);
        const auto path   = insert_sequence(index, backend, tokens);
        const SnapshotRef rooted =
            publish_at(index, backend, path, tokens, 10, SnapshotKind::Endpoint);
        index.release_path(path);
        index.pin_snapshot(rooted);
        index.check_invariants();
        require(index.evict_device_blocks(10) == 2, "a root snapshot pins no block");
        require(index.valid(rooted), "a pinned root snapshot must survive");
        index.unpin_snapshot(rooted);
        index.check_invariants();
    }
    {
        // A Host restore in flight pins its restored blocks and its snapshot; the Device-only
        // anchor below the restored block stays with the snapshot.
        RecordingBackend backend;
        PrefixCacheIndex index(small_config(64), backend);
        const auto tokens     = make_tokens(64 * 3, 15);
        const auto path       = insert_sequence(index, backend, tokens);
        const SnapshotRef tap = publish_tap(index, path[2]);
        backup_node(index, path[1]);
        backup_snapshot(index, tap);
        index.release_path(path);
        require(index.evict_backed_device_blocks(10) == 1, "only the backed block is evicted");
        require(index.node(path[1]).device == CopyState::Absent, "the backed block is Host-only");
        const std::uint32_t page = backend.allocate();
        index.pin_node(path[1]);
        index.begin_device_fill(path[1], page);
        index.pin_snapshot(tap);
        index.check_invariants();
        require(index.evict_device_blocks(10) == 0,
                "eviction took the restoring snapshot's anchor");
        require(index.valid(tap), "the restoring snapshot was lost");
        index.complete_device_fill(path[1]);
        index.unpin_node(path[1]);
        index.unpin_snapshot(tap);
        index.check_invariants();
        require(index.evict_device_blocks(10) == 3, "the restored path is evictable again");
        index.check_invariants();
    }
}

void test_random_stress() {
    std::mt19937 rng(1234);
    for (int round = 0; round < 20; ++round) {
        RecordingBackend backend;
        PrefixIndexConfig config = small_config(40, 3);
        config.max_nodes         = 128;
        config.max_snapshots     = 16;
        PrefixCacheIndex index(config, backend);
        // A small vocabulary of shared prefixes so paths overlap.
        std::vector<std::vector<TokenId>> prompts;
        for (int p = 0; p < 6; ++p) {
            auto tokens = make_tokens(64 * (2 + p % 4), 100 + round);
            auto suffix = make_tokens(64 * 3, 200 + p + round * 10);
            tokens.insert(tokens.end(), suffix.begin(), suffix.end());
            tokens.push_back(1);
            prompts.push_back(std::move(tokens));
        }
        std::vector<std::vector<NodeRef>> held;
        std::vector<SnapshotRef> published_snapshots;
        // Snapshot Host writes still in flight: pinned across later releases and evictions.
        std::vector<SnapshotRef> writing;
        const auto finish_write = [&](std::size_t which) {
            const SnapshotRef snapshot = writing[which];
            if (rng() % 4U == 0) {
                index.abort_snapshot_host_fill(snapshot);
            } else {
                index.complete_snapshot_host_fill(snapshot);
            }
            index.unpin_snapshot(snapshot);
            writing.erase(writing.begin() + static_cast<std::ptrdiff_t>(which));
        };
        for (int step = 0; step < 300; ++step) {
            const int op = static_cast<int>(rng() % 6U);
            if (op <= 1 && held.size() < 3) {
                const auto& prompt           = prompts[rng() % prompts.size()];
                const auto hashes            = block_lookup_hashes(prompt, {});
                const auto n                 = static_cast<std::uint32_t>(prompt.size());
                MatchResult match            = index.match(prompt, hashes, {}, n);
                const AdmissionChoice choice = index.choose(match, n);
                std::uint32_t reuse_blocks   = 0;
                if (choice.candidate) {
                    const MatchCandidate& candidate = match.candidates[*choice.candidate];
                    reuse_blocks                    = candidate.path_blocks;
                    index.note_hit(candidate.snapshot);
                }
                std::vector<NodeRef> path(match.path.begin(), match.path.begin() + reuse_blocks);
                index.acquire_path(path);
                for (const NodeRef node : path) {
                    if (index.node(node).device == CopyState::Absent) {
                        index.begin_device_fill(node, backend.allocate());
                        index.complete_device_fill(node);
                    }
                }
                NodeRef parent = path.empty() ? NodeRef{} : path.back();
                for (std::uint32_t b = reuse_blocks; b < hashes.size(); ++b) {
                    if (index.stats().nodes + 2 >= config.max_nodes) {
                        (void)index.evict_device_blocks(4);
                    }
                    const std::span<const TokenId> block(prompt.data() + b * kBlockTokens,
                                                         kBlockTokens);
                    const std::uint32_t id    = backend.allocate();
                    const InsertResult result = index.insert_block(parent, hashes[b], block, 0, id);
                    if (!result.device_attached) { backend.release_device_block(id); }
                    path.push_back(result.node);
                    parent = result.node;
                    if (index.node(result.node).host == CopyState::Absent &&
                        index.node(result.node).device == CopyState::Resident && rng() % 2U) {
                        index.pin_node(result.node);
                        if (index.begin_host_fill(result.node)) {
                            index.complete_host_fill(result.node);
                        }
                        index.unpin_node(result.node);
                    }
                    if (rng() % 3U == 0) {
                        if (const auto slot = index.acquire_device_slot(
                                rng() % 2U ? std::numeric_limits<double>::infinity() : 0.0)) {
                            const PublishResult published = index.publish_snapshot(
                                result.node, (index.node(result.node).depth + 1U) * kBlockTokens,
                                {}, std::nullopt, *slot,
                                rng() % 4U == 0 ? SnapshotKind::Boundary : SnapshotKind::Tap);
                            if (published.created) {
                                published_snapshots.push_back(published.snapshot);
                            }
                            if (published.created && rng() % 2U) {
                                index.pin_snapshot(published.snapshot);
                                if (!index.begin_snapshot_host_fill(published.snapshot)) {
                                    index.unpin_snapshot(published.snapshot);
                                } else if (writing.size() < 3 && rng() % 2U) {
                                    writing.push_back(published.snapshot);
                                } else {
                                    index.complete_snapshot_host_fill(published.snapshot);
                                    index.unpin_snapshot(published.snapshot);
                                }
                            }
                        }
                    }
                    index.check_invariants();
                }
                held.push_back(std::move(path));
            } else if (op <= 3 && !held.empty()) {
                const std::size_t which = rng() % held.size();
                index.release_path(held[which]);
                held.erase(held.begin() + static_cast<std::ptrdiff_t>(which));
            } else if (op == 4 && !published_snapshots.empty()) {
                const SnapshotRef snapshot =
                    published_snapshots[rng() % published_snapshots.size()];
                if (index.valid(snapshot)) {
                    if (rng() % 2U) {
                        index.supersede(snapshot,
                                        rng() % 2U ? Supersession::Resumed : Supersession::NextTap);
                    } else {
                        index.note_hit(snapshot);
                    }
                }
            } else {
                (void)index.evict_device_blocks(1 + rng() % 8U);
                for (const SnapshotRef snapshot : writing) {
                    require(index.valid(snapshot), "a snapshot was lost during its Host write");
                }
                if (!writing.empty() && rng() % 2U) { finish_write(rng() % writing.size()); }
            }
            index.check_invariants();
        }
        while (!writing.empty()) { finish_write(writing.size() - 1); }
        for (const auto& path : held) { index.release_path(path); }
        (void)index.evict_device_blocks(1000);
        index.check_invariants();
        // Every device page not held by an index node was released exactly once.
        std::uint32_t resident = 0;
        for (std::uint32_t id : backend.live) {
            (void)id;
            ++resident;
        }
        require(resident == index.stats().device_resident_blocks +
                                0U /* tails are never used in this test */,
                "device pages leaked or double-released");
    }
}

void test_pipeline_taps() {
    // Resume at a non-aligned checkpoint. A later exact tap must keep the
    // same input columns as it has when each pass is submitted separately.
    constexpr auto base = 131U;
    const auto span = [&](std::uint32_t at, TapPlacement placement) {
        return pipeline_span(base, 8300, 2048, {base + at, placement});
    };
    require(span(6151, TapPlacement::Exact) == 6144, "overlap up to a tapped chunk");
    require(span(7, TapPlacement::Exact) == 2048, "capture inside the first chunk");
    require(span(6144, TapPlacement::Exact) == 6144, "drain at an exact chunk end");
    require(span(6151, TapPlacement::Flexible) == 8192, "reach the next complete chunk");
    require(span(8299, TapPlacement::Flexible) == 8192, "retain a short tail's starting state");
    require(pipeline_span(0, 8192, 2048, {8191, TapPlacement::Flexible}) == 6144,
            "retain a full tail's starting state");
    require(pipeline_span(base, 120, 2048, {base + 7, TapPlacement::Exact}) == 120,
            "never extend a final chunk");
    std::array<PlannedTap, 2> taps{{{3100, TapPlacement::Flexible},
                                     {6200, TapPlacement::Exact}}};
    const auto step = pipeline_step(0, 9000, 2048, taps, true);
    require(step.tokens == 6144 && step.stream_copy && !step.last_chunk_taps,
            "a history checkpoint does not cross an interior exact tap");
    require(pipeline_step(0, 9000, 2048, taps, false).tokens == 4096 &&
                !pipeline_step(1, 9000, 2048, taps, true).stream_copy,
            "drain when a tail or a draft needs the checkpoint");
    taps[1].position = 8990;
    const auto last = pipeline_step(0, 9000, 2048, taps, true);
    require(last.tokens == 9000 && last.last_chunk_taps &&
                pipeline_history(taps, 2048, 9000, 2048) == 0 &&
                pipeline_history(taps, 4096, 9000, 2048) == 1 &&
                pipeline_history(taps, 8192, 9000, 2048) == 1,
            "only the final head can own the late exact tap");
    taps[1].placement = TapPlacement::Flexible;
    require(pipeline_history(taps, 8192, 9000, 2048) == 2 &&
                pipeline_history(taps, 6144, 9000, 2048) == 1,
            "coalesce history hints and retain the final chunk's starting state");
    taps[0].placement = TapPlacement::Exact;
    require(pipeline_step(0, 9000, 2048, taps, true).tokens == 2048,
            "never turn an exact tap into a stream copy");
}

void test_tap_planner() {
    TapPlannerConfig config;
    config.max_new_taps   = 8;
    config.ladder_tokens  = 4096;
    config.min_gap_tokens = 1024;
    const std::vector<TapHint> hints{
        {100, TapHintKind::Structural},        {5000, TapHintKind::MessageBoundary},
        {9000, TapHintKind::MessageBoundary},  {21800, TapHintKind::MessageBoundary},
        {29990, TapHintKind::MessageBoundary}, {30010, TapHintKind::GenerationOpener},
        {12345, TapHintKind::Explicit},
    };
    const auto taps = plan_taps(30020, 0, hints, {}, {}, config);
    require(std::is_sorted(
                taps.begin(), taps.end(),
                [](const PlannedTap& a, const PlannedTap& b) { return a.position < b.position; }),
            "taps must be sorted");
    for (const PlannedTap& tap : taps) {
        require(tap.position > 0 && tap.position <= 30019, "tap outside the legal domain");
    }
    auto find = [&](const std::vector<PlannedTap>& planned,
                    std::uint32_t position) -> std::optional<PlannedTap> {
        for (const PlannedTap& tap : planned) {
            if (tap.position == position) { return tap; }
        }
        return std::nullopt;
    };
    require(find(taps, 12345) && find(taps, 12345)->placement == TapPlacement::Exact,
            "an explicit hint must be tapped exactly");
    require(find(taps, 30010) && find(taps, 30010)->placement == TapPlacement::Exact,
            "the generation opener must be tapped exactly");
    require(find(taps, 100) && find(taps, 100)->placement == TapPlacement::Exact,
            "a structural hint must be tapped exactly");
    require(find(taps, 100)->boundary && find(taps, 12345)->boundary &&
                !find(taps, 30010)->boundary,
            "structural and explicit taps are boundaries, the generation opener is not");
    require(!find(taps, 30019),
            "the prompt tail next to the generation opener covers nothing and must be dropped");
    // A protocol-automatic marker is planned like a structural boundary but marks the latest turn,
    // so its snapshot is supersedable; clustered with a shared boundary it stays shared.
    const std::vector<TapHint> automatic{{3000, TapHintKind::Automatic},
                                         {5000, TapHintKind::Automatic},
                                         {5030, TapHintKind::Structural}};
    const auto automatic_taps = plan_taps(8000, 0, automatic, {}, {}, config);
    require(find(automatic_taps, 3000) &&
                find(automatic_taps, 3000)->placement == TapPlacement::Exact &&
                !find(automatic_taps, 3000)->boundary,
            "an automatic marker must be tapped exactly and stay supersedable");
    require(find(automatic_taps, 5000) && find(automatic_taps, 5000)->boundary &&
                !find(automatic_taps, 5030),
            "a cluster keeps its earliest position, shared when any member is");
    // n - 8192 = 21828: the boundary 28 tokens below is within the gap, so the ladder snaps.
    require(find(taps, 21800) && find(taps, 21800)->placement == TapPlacement::Flexible,
            "the ladder must snap to a nearby message boundary and stay flexible");
    // n - 4096 = 25924 has no boundary within the gap: the ladder keeps its target.
    require(find(taps, 25924) && find(taps, 25924)->placement == TapPlacement::Flexible,
            "the ladder must keep its target without a nearby boundary");

    // A short user turn puts the system-block end and the generation opener in one cluster: the
    // earlier boundary is kept because a new conversation sharing the system block diverges
    // there, and the prompt tail next to it is dropped.
    const std::vector<TapHint> short_turn{{1085, TapHintKind::Structural},
                                          {1098, TapHintKind::GenerationOpener}};
    const auto clustered = plan_taps(1104, 0, short_turn, {}, {}, config);
    require(clustered.size() == 1 && clustered[0].position == 1085 &&
                clustered[0].placement == TapPlacement::Exact,
            "a semantic cluster must keep its earliest boundary alone");

    // An explicit breakpoint right after the system-block end does not replace it: only the
    // earlier snapshot serves a new conversation diverging between the two.
    const std::vector<TapHint> marked{{2109, TapHintKind::Structural},
                                      {2115, TapHintKind::Explicit},
                                      {2117, TapHintKind::GenerationOpener}};
    const auto both = plan_taps(2124, 0, marked, {}, {}, config);
    require(both.size() == 2 && both[0].position == 2109 && both[1].position == 2115,
            "an explicit breakpoint must not displace an earlier semantic boundary");

    // Without an opener near the end the prompt tail is a flexible tap.
    const std::vector<TapHint> plain{{100, TapHintKind::Structural}};
    const auto tail = plan_taps(3000, 0, plain, {}, {}, config);
    require(find(tail, 2999) && find(tail, 2999)->placement == TapPlacement::Flexible,
            "the prompt tail must be a flexible tap");

    // Resume base and existing snapshots suppress taps at or near them.
    const std::vector<std::uint32_t> existing{12345};
    const auto resumed = plan_taps(30020, 10000, hints, existing, {}, config);
    for (const PlannedTap& tap : resumed) {
        require(tap.position > 10000 && tap.position != 12345,
                "tap below base or duplicating an existing snapshot");
    }
    const std::vector<std::uint32_t> near_opener{30000};
    require(!find(plan_taps(30020, 0, hints, near_opener, {}, config), 30010),
            "a tap within the minimum separation of an existing snapshot must be dropped");

    // Exclusions move taps to the start of the excluded span.
    const std::vector<TapExclusion> exclusions{{12000, 13000}};
    const auto excluded = plan_taps(30020, 0, hints, {}, exclusions, config);
    for (const PlannedTap& tap : excluded) {
        require(!(tap.position > 12000 && tap.position < 13000), "tap inside a Vision span");
    }
    require(find(excluded, 12000).has_value(), "an excluded explicit tap moves to the span start");

    // A media item's exclusion reaches the end of the block the item begins in: a frontier inside
    // that block would have the item in no block key. Items that end past it keep their own end.
    require(media_exclusion(970, 990).begin == 970 && media_exclusion(970, 990).end == 1024,
            "a media item inside one block excludes the rest of that block");
    require(media_exclusion(960, 1024).end == 1024 && media_exclusion(1000, 1300).end == 1300 &&
                media_exclusion(1023, 1024).end == 1024 && media_exclusion(0, 4).end == 64,
            "a media item's exclusion ends at its own end or its first block's end");
    const std::vector<TapExclusion> media{media_exclusion(970, 990)};
    require(!inside_exclusion(970, media) && inside_exclusion(971, media) &&
                inside_exclusion(990, media) && inside_exclusion(1023, media) &&
                !inside_exclusion(1024, media) && !inside_exclusion(960, media),
            "a frontier past a media item waits for the end of the item's first block");
    // The generation opener 20 tokens past a 20-token item moves to the item's start.
    const std::vector<TapHint> after_media{{1010, TapHintKind::GenerationOpener}};
    const auto short_media = plan_taps(1013, 0, after_media, {}, media, config);
    for (const PlannedTap& tap : short_media) {
        require(!inside_exclusion(tap.position, media), "tap in a media item's first block");
    }
    require(find(short_media, 970).has_value(), "the opener past a short media item moves before it");

    // Budget: the highest-priority tap survives.
    TapPlannerConfig one = config;
    one.max_new_taps     = 1;
    const auto single    = plan_taps(30020, 0, hints, {}, {}, one);
    require(single.size() == 1 && single[0].position == 12345, "tap budget or priority ignored");

    // Ladder size is logarithmic for a long prompt without hints.
    const auto ladder = plan_taps(240000, 0, {}, {}, {}, config);
    require(ladder.size() <= 7, "ladder must be logarithmic");
    require(plan_taps(1, 0, hints, {}, {}, config).empty(), "no taps for a 1-token prompt");
}

// A prompt whose steps hold several pieces leaves the snapshots of steps of one piece.
void test_settled_taps() {
    constexpr std::uint32_t width = 4096;
    const auto snapshots = [](std::vector<PlannedTap> taps, std::uint32_t prompt, auto&& pieces) {
        std::vector<std::uint32_t> taken;
        std::size_t next     = 0;
        std::uint32_t cursor = 0, last = 0;
        const auto take = [&](std::uint32_t position) { taken.push_back(last = position); };
        while (cursor < prompt) {
            const std::uint32_t end =
                cursor + std::min(prompt - cursor, width * static_cast<std::uint32_t>(pieces()));
            settle_flexible_taps(taps, next, {.origin = cursor, .width = width}, cursor, end,
                                 prompt, last, {});
            for (std::size_t tap = next; tap < taps.size(); ++tap) {
                if (taps[tap].placement == TapPlacement::Exact && taps[tap].position < end) {
                    take(taps[tap].position);
                }
            }
            cursor = end;
            if (cursor == prompt) { break; }
            bool exact = false, flexible = false;
            for (; next < taps.size(); ++next) {
                const PlannedTap& tap = taps[next];
                const bool here =
                    tap.placement == TapPlacement::Flexible && prompt - cursor <= width;
                if (tap.position > cursor && !here) { break; }
                exact = exact || (tap.placement == TapPlacement::Exact && tap.position == cursor);
                flexible = flexible || tap.placement == TapPlacement::Flexible;
            }
            if (exact || (flexible && cursor - last >= kMinimumTapSeparation)) { take(cursor); }
        }
        return taken;
    };
    std::mt19937 random(7);
    bool same = true, any = false;
    for (int round = 0; same && round < 4000; ++round) {
        const std::uint32_t prompt = 1U + random() % 90'000U;
        std::vector<PlannedTap> taps;
        for (std::uint32_t position = random() % 9'000U; position != 0 && position < prompt;
             position += 1U + random() % 9'000U) {
            const bool exact = random() % 3U == 0U;
            // Half of the exact ones lie at a piece's end.
            if (exact && random() % 2U == 0U) { position = (position / width + 1U) * width; }
            if (position >= prompt) { break; }
            taps.push_back({.position  = position,
                            .placement = exact ? TapPlacement::Exact : TapPlacement::Flexible});
        }
        const auto single = snapshots(taps, prompt, [] { return 1U; });
        const auto wide   = snapshots(taps, prompt, [&] { return 1U + random() % 4U; });
        same              = single == wide;
        any               = any || single.size() > 3;
    }
    require(same && any, "steps of several pieces must leave the snapshots of single ones");
}

// A Host tier smaller than a saved one restores whole snapshots with their paths, most valuable
// first, and never a block no chosen snapshot resumes through.
void test_restore_plan() {
    const PrefixIndexConfig config = small_config();
    // Two lineages sharing blocks 0-1: 0-1-2-3-4 and 0-1-5-6-7-8-9.
    const std::vector<std::int32_t> parents         = {-1, 0, 1, 2, 3, 1, 5, 6, 7, 8};
    const std::vector<SavedSnapshotShape> snapshots = {
        {.anchor = 4, .frontier = 5 * 64, .slabs = 4, .hits = 0},
        {.anchor = 9, .frontier = 7 * 64 + 10, .slabs = 5, .hits = 5},
        {.anchor = 1, .frontier = 2 * 64, .slabs = 4, .hits = 0},
    };
    const auto chosen_blocks = [](const HostRestorePlan& plan) {
        std::vector<std::uint32_t> out;
        for (std::uint32_t index = 0; index < plan.blocks.size(); ++index) {
            if (plan.blocks[index]) { out.push_back(index); }
        }
        return out;
    };

    auto split = config;
    split.host_slabs = 23;
    split.host_image_limit = 1;
    const auto one_state = plan_host_restore(parents, snapshots, 23, split);
    require(std::count(one_state.snapshots.begin(), one_state.snapshots.end(), true) == 1 &&
                one_state.snapshots[1], "the restore plan exceeded its state limit");
    split.host_image_limit = 5;
    const auto few_blocks = plan_host_restore(parents, snapshots, 23, split);
    require(few_blocks.slabs == 6 && few_blocks.snapshots[2],
            "the restore plan exceeded its separate KV limit");

    const HostRestorePlan all = plan_host_restore(parents, snapshots, 23, config);
    require(all.slabs == 23 && chosen_blocks(all).size() == parents.size() &&
                std::all_of(all.snapshots.begin(), all.snapshots.end(), [](bool b) { return b; }),
            "a tier that holds the whole file must restore all of it");

    // The blocks alone would fill 10 of these 12 slabs and leave no room for any image: the plan
    // instead takes the most used snapshot and exactly its path.
    const HostRestorePlan one = plan_host_restore(parents, snapshots, 12, config);
    require(!one.snapshots[0] && one.snapshots[1] && !one.snapshots[2] && one.slabs == 12,
            "a small tier must keep the most valuable snapshot");
    require(chosen_blocks(one) == std::vector<std::uint32_t>{0, 1, 5, 6, 7, 8, 9},
            "a small tier must restore exactly the kept snapshot's path");

    // Shared path blocks are paid for once, and a snapshot that does not fit is passed over for a
    // later one that does.
    const HostRestorePlan two = plan_host_restore(parents, snapshots, 16, config);
    require(!two.snapshots[0] && two.snapshots[1] && two.snapshots[2] && two.slabs == 16,
            "a snapshot sharing a kept path must cost only its own slabs");

    // Two branches share five blocks. After choosing the hot branch, its sibling
    // needs just one more block. Pricing its whole path would instead choose an
    // unrelated, slightly more popular two-block prompt and strand the branch.
    const std::vector<std::int32_t> fork = {-1, 0, 1, 2, 3, 4, 4, -1, 7};
    const std::vector<SavedSnapshotShape> branches = {
        {.anchor = 5, .frontier = 384, .slabs = 4, .hits = 7},
        {.anchor = 6, .frontier = 384, .slabs = 4, .hits = 0},
        {.anchor = 8, .frontier = 128, .slabs = 4, .hits = 2},
    };
    const auto joined = plan_host_restore(fork, branches, 16, config);
    require(joined.snapshots == std::vector<bool>({true, true, false}) && joined.slabs == 15 &&
                chosen_blocks(joined) == std::vector<std::uint32_t>{0, 1, 2, 3, 4, 5, 6},
            "an already selected shared path must not lower a sibling's restore priority");

    // Between otherwise equal snapshots, use decides.
    const std::vector<std::int32_t> roots        = {-1, -1};
    const std::vector<SavedSnapshotShape> equals = {
        {.anchor = 0, .frontier = 64, .slabs = 4, .hits = 0},
        {.anchor = 1, .frontier = 64, .slabs = 4, .hits = 3},
    };
    const HostRestorePlan used = plan_host_restore(roots, equals, 5, config);
    require(!used.snapshots[0] && used.snapshots[1] && !used.blocks[0] && used.blocks[1],
            "the more used of two equal snapshots must be kept");

    auto recent = config;
    recent.recency_eviction = true;
    const auto latest = plan_host_restore(parents, snapshots, 12, recent);
    require(latest.snapshots == std::vector<bool>({false, false, true}) && latest.slabs == 6,
            "a smaller cache restores the latest state before an older popular one");

    require_throws([&] { (void)plan_host_restore(std::vector<std::int32_t>{0}, {}, 8, config); },
                   "a block that is its own parent must be rejected");
}

} // namespace

int main() {
    try {
        test_disk_replay_cost();
        test_staged_read();
        test_deferred_backups();
        test_unread_state_budget();
        test_deferred_interior_state();
        test_history_limits();
        test_idle_image_handoff();
        test_idle_restore_under_pressure();
        test_split_pressure();
        test_separate_host_capacities();
        test_endpoint_anchor();
        test_hashes();
        test_match_and_choice();
        test_collisions_and_tails();
        test_device_lru_order();
        test_backed_before_unbacked();
        test_host_dead_and_gdsf();
        test_device_slots();
        test_supersession();
        test_lineage_under_pressure();
        test_questions_about_one_document();
        test_write_through_keeps_superseded_tap();
        test_rebuild_cost();
        test_unbacked_slot_values();
        test_refusals_age_owners();
        test_host_write_admission();
        test_endpoint_tails();
        test_shared_endpoint();
        test_unshared_boundary();
        test_exact_retry();
        test_shared_grid();
        test_message_spacing();
        test_progress_points();
        test_branch_history();
        test_divergence();
        test_hits_expire();
        test_recency_eviction();
        test_rolling_demand();
        test_cancelled_progress();
        test_edited_session_pressure();
        test_named_sessions();
        test_lineage_hits();
        test_host_only_reattach();
        test_tail_device_fill();
        test_snapshot_pin_holds_anchor_path();
        test_session_view();
        test_host_state_device_tail();
        test_live_import();
        test_persistence_roundtrip();
        test_restore_plan();
        test_image_only_host_tier();
        test_slot_snapshot_keeps_tail();
        test_admission_reclaims_slot_tails();
        test_write_through_claim();
        test_image_write_keeps_superseded_tap();
        test_random_stress();
        test_pipeline_taps();
        test_tap_planner();
        test_settled_taps();
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    std::cout << "prefix cache index tests passed\n";
    return 0;
}
