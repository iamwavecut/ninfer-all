#pragma once

#include "ninfer/request.h"
#include "runtime/prefix_cache/session.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace ninfer::runtime::prefix_cache {

// One path in the tree. A record stores full blocks once, followed by each checkpoint's
// recurrent image and optional private tail. Its ledger includes the last sampled token.
struct BranchRecord {
    struct Point {
        std::uint32_t frontier;
        SnapshotKind kind;
        std::uint32_t hits = 0;
        bool branch_point = false;
        bool periodic = false;
    };
    std::vector<TokenId> tokens;
    std::vector<std::uint64_t> extras;
    std::vector<Point> points;

    [[nodiscard]] std::uint64_t validate(std::uint32_t image_slabs) const {
        if (points.empty() || tokens.size() >= std::numeric_limits<std::uint32_t>::max() ||
            tokens.size() < points.back().frontier || tokens.size() - points.back().frontier > 1 ||
            extras.size() != points.back().frontier / kBlockTokens) {
            throw std::invalid_argument("invalid session frontier");
        }
        std::uint32_t last = 0;
        std::uint64_t slabs = extras.size();
        for (const auto& point : points) {
            if (point.frontier <= last || point.kind > SnapshotKind::Boundary) {
                throw std::invalid_argument("invalid session checkpoint");
            }
            last = point.frontier;
            slabs += std::uint64_t{image_slabs} + (point.frontier % kBlockTokens != 0);
        }
        return slabs;
    }

    struct DevicePart {
        std::size_t offset;
        SnapshotRef image;
        std::uint32_t block = kNoId;
    };

    [[nodiscard]] static BranchRecord collect(const PrefixCacheIndex& index, const Session& session,
                                               std::vector<std::uint32_t>& slabs,
                                               std::uint32_t image_slabs,
                                               std::vector<DevicePart>& device) {
        const auto refs = session.snapshots(index);
        if (refs.empty()) { throw std::invalid_argument("slot holds no retained session"); }
        BranchRecord record;
        const auto end = index.snapshot(refs.back());
        const auto full = end.frontier / kBlockTokens;
        record.tokens.resize(end.frontier);
        record.extras.resize(full);
        slabs.resize(full);
        auto node = end.anchor;
        for (std::size_t n = full; n > 0; --n) {
            const auto view = index.node(node);
            if (view.host != CopyState::Resident) {
                if (view.device != CopyState::Resident) {
                    throw RequestError(RequestErrorKind::Overloaded, "session page is in flight");
                }
                device.push_back({n - 1, {}, view.device_id});
            }
            const auto id = index.block_identity(node);
            record.extras[n - 1] = id.extra;
            slabs[n - 1] = view.host == CopyState::Resident ? view.host_slab : kNoId;
            std::copy(id.tokens.begin(), id.tokens.end(), record.tokens.begin() + (n - 1) * kBlockTokens);
            node = id.parent;
        }
        std::copy(end.tail.begin(), end.tail.end(), record.tokens.begin() + full * kBlockTokens);
        if (session.sampled()) { record.tokens.push_back(*session.sampled()); }
        for (const SnapshotRef ref : refs) {
            const auto view = index.snapshot(ref);
            record.points.push_back({view.frontier, view.kind, view.hits, view.branch_point, view.periodic});
            if (view.host == CopyState::Resident) {
                slabs.insert(slabs.end(), view.host_slabs.begin(), view.host_slabs.end());
                if (view.tail_len && !index.config().host_blocks) {
                    if (view.tail_device_copy != CopyState::Resident) {
                        throw RequestError(RequestErrorKind::Overloaded, "session tail is in flight");
                    }
                    device.push_back({slabs.size(), {}, view.tail_device});
                    slabs.push_back(kNoId);
                }
                continue;
            }
            if (view.device_slot == kNoId ||
                (view.tail_len && view.tail_device_copy != CopyState::Resident)) {
                throw RequestError(RequestErrorKind::Overloaded, "session image is in flight");
            }
            device.push_back({slabs.size(), ref});
            slabs.insert(slabs.end(), image_slabs, kNoId);
            if (view.tail_len) {
                device.push_back({slabs.size(), {}, view.tail_device});
                slabs.push_back(kNoId);
            }
        }
        return record;
    }

    // The caller has validated the file and drained transfers. load fills a new slab from
    // a checked range of the input. No payload belonging to a live reader is overwritten.
    // A matched Device-only prefix must survive subsequent Device eviction. Write through
    // the live pages (which can have a different prefill partition), never overwrite them
    // with an image from the file.
    template <class Back, class Load>
    [[nodiscard]] Session adopt(PrefixCacheIndex& index, std::uint32_t image_slabs, Back back,
                                Load load, std::size_t staged_from = kNoId) const {
        return adopt_path(index, image_slabs, [&](auto& path, const auto& hashes, auto& refs,
                                              const auto& retained, auto missing, auto tails) {
            const auto ids = std::span<const TokenId>(tokens);
            auto parent = path.empty() ? NodeRef{} : path.back();
            back(path, retained);
            for (const auto node : path) {
                if (index.node(node).host != CopyState::Resident) {
                    throw RequestError(RequestErrorKind::Overloaded, "session path exceeds host cache");
                }
            }
            for (const auto ref : retained) {
                if (index.snapshot(ref).host != CopyState::Resident) {
                    throw RequestError(RequestErrorKind::Overloaded, "session image exceeds host cache");
                }
            }
            const bool staged = staged_from != kNoId;
            if (staged && path.size() < staged_from) {
                throw RequestError(RequestErrorKind::Overloaded, "resident disk prefix changed");
            }
            if (!index.reserve_import(staged ? 0U : static_cast<std::uint32_t>(extras.size() - path.size()),
                                      missing, tails)) {
                throw RequestError(RequestErrorKind::Overloaded, "session does not fit the free host cache");
            }
            for (std::size_t n = path.size(); n < extras.size(); ++n) {
                const auto block = index.restore_host_block(
                    parent, hashes[n], ids.subspan(n * kBlockTokens, kBlockTokens), extras[n],
                    staged ? n - staged_from : kNoId);
                if (!block) { throw std::logic_error("reserved session block was unavailable"); }
                try {
                    if (!staged) { load(block->slab, n); }
                } catch (...) {
                    // A failed read must never leave a searchable, partially filled page.
                    index.abort_import_block(block->node);
                    throw;
                }
                path.push_back(block->node);
                parent = block->node;
            }
            std::size_t cursor = extras.size();
            for (std::size_t i = 0; i < points.size(); ++i) {
                const auto at = points[i].frontier;
                const auto full = at / kBlockTokens;
                const auto tail = at % kBlockTokens;
                if (refs[i].valid()) {
                    cursor += image_slabs + (tail != 0);
                    continue;
                }
                const auto ref = index.restore_host_snapshot(
                    full ? path[full - 1] : NodeRef{}, at, ids.subspan(full * kBlockTokens, tail),
                    points[i].kind, points[i].hits, points[i].branch_point, points[i].periodic);
                if (!ref) { throw std::logic_error("reserved session image was unavailable"); }
                refs[i] = *ref;
                try {
                    for (const auto id : index.snapshot(*ref).host_slabs) { load(id, cursor++); }
                } catch (...) {
                    index.erase_snapshot(*ref);
                    throw;
                }
            }
            return cursor;
        });
    }

    // Keep all matched readers pinned while the destination reserves the missing
    // pages and images. Both tiers import only the suffix absent from this tree.
    template <class Fill>
    [[nodiscard]] Session adopt_path(PrefixCacheIndex& index, std::uint32_t image_slabs,
                                     Fill fill) const {
        const auto payload = validate(image_slabs);
        const auto ids = std::span<const TokenId>(tokens);
        const auto hashes = block_lookup_hashes(ids.first(extras.size() * kBlockTokens), extras);
        std::vector<NodeRef> path;
        path.reserve(extras.size());
        NodeRef parent;
        for (std::size_t n = 0; n < extras.size(); ++n) {
            const auto node = index.find_child(parent, hashes[n],
                                               ids.subspan(n * kBlockTokens, kBlockTokens), extras[n]);
            if (!node) { break; }
            path.push_back(*node);
            parent = *node;
        }

        // Match also considers a snapshot whose frontier is the entire executed ledger.
        auto prompt = tokens;
        if (prompt.size() == points.back().frontier) { prompt.push_back(0); }
        const auto match = index.match(prompt, hashes, extras, points.back().frontier + 1U);
        std::vector<SnapshotRef> refs(points.size());
        std::uint32_t missing = 0, tails = 0;
        struct Pins {
            PrefixCacheIndex& index;
            NodeRef parent;
            std::vector<SnapshotRef> snapshots;
            ~Pins() {
                for (auto ref : snapshots) { index.unpin_snapshot(ref); }
                if (parent.valid()) { index.unpin_node(parent); }
            }
        } pins{index, parent, {}};
        if (parent.valid()) { index.pin_node(parent); }
        pins.snapshots.reserve(points.size());
        for (std::size_t i = 0; i < points.size(); ++i) {
            const auto at = points[i].frontier;
            const auto hit = std::find_if(match.candidates.begin(), match.candidates.end(),
                                          [&](const MatchCandidate& c) { return c.frontier == at; });
            if (hit != match.candidates.end()) {
                refs[i] = hit->snapshot;
                index.pin_snapshot(refs[i]);
                pins.snapshots.push_back(refs[i]);
            } else {
                ++missing;
                tails += at % kBlockTokens != 0;
            }
        }
        const auto cursor = fill(path, hashes, refs, pins.snapshots, missing, tails);
        if (cursor != payload) { throw std::logic_error("session payload length mismatch"); }
        Session session;
        session.capture(index, refs.back(), refs, tokens);
        return session;
    }
};

} // namespace ninfer::runtime::prefix_cache
