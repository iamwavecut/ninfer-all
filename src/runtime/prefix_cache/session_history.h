#pragma once

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::runtime::prefix_cache {

// A target is a committed endpoint or the last useful snapshot on its path.
// Its tag can follow it between memory tiers. It never identifies reusable bytes.
struct SessionVote {
    std::uint64_t latest = 0;
    // Age at the edit, plus one. Slot and image copies have different windows.
    std::uint64_t edit_age = 0;
};
using SessionTarget = std::shared_ptr<SessionVote>;

class SessionHistory {
public:
    // Independent of the number of blocks and snapshots. No session owns pages,
    // a lane, a state image or a file. Publication order is unique per Engine.
    static constexpr std::size_t kCapacity = 256;

    void admitted() noexcept { ++turn_; }

    // A named turn can give up its old checkpoint only after a newer turn
    // completes. Compare at the old frontier, never inside the new answer.
    // The fingerprint can only lower eviction priority. A collision keeps
    // the old priority and never authorizes reuse.
    template<class Fingerprint>
    void publish_edit(std::string_view key, std::uint64_t order, SessionTarget* target,
                      std::uint32_t prompt, std::uint32_t frontier,
                      Fingerprint fingerprint) {
        if (key.empty() || !order) { return; }
        auto prior = std::find_if(entries_.begin(), entries_.end(),
                                  [&](const Entry& entry) { return entry.key == key; });
        SessionTarget drop;
        std::uint64_t age = 0;
        if (prior != entries_.end() && order > prior->order && prior->frontier &&
            prompt >= prior->frontier && prior->target && turn_ - prior->turn < kCapacity &&
            fingerprint(prior->frontier) != prior->fingerprint) {
            drop = prior->target;
            age = turn_ - prior->turn + 1;
        }
        const auto mark = frontier ? fingerprint(frontier) : 0;
        if (auto* entry = bind(key, order, target)) {
            entry->frontier = frontier;
            entry->fingerprint = mark;
            // Do not demote a shared target when its other owners later leave.
            if (drop && drop != entry->target && !live(drop, kCapacity)) { drop->edit_age = age; }
        }
    }

    [[nodiscard]] bool diverged(const SessionTarget& target, std::size_t slots) const noexcept {
        return target && target->edit_age &&
               target->edit_age <= std::clamp<std::size_t>(slots, 8, kCapacity) &&
               !live(target, slots);
    }

    void publish(std::string_view key, std::uint64_t order, SessionTarget* target) {
        bind(key, order, target);
    }

private:
    struct Entry {
        std::string key;
        SessionTarget target;
        std::uint64_t order = 0;
        std::uint64_t turn = 0;
        std::uint32_t frontier = 0;
        std::uint64_t fingerprint = 0;
    };

    // Only the worker publishes. An older request may still be in the queue
    // when a newer one finishes. Keep its ordering fence even if the target
    // has already gone. At capacity, forget the lowest order and reject any
    // untracked completion that could predate a forgotten binding.
    Entry* bind(std::string_view key, std::uint64_t order, SessionTarget* target) {
        if (key.empty() || !order) { return nullptr; }
        auto it = std::find_if(entries_.begin(), entries_.end(),
                               [&](const Entry& entry) { return entry.key == key; });
        if (it != entries_.end() ? order <= it->order : order <= floor_) { return nullptr; }
        // A successful turn without a snapshot still fences older turns.
        SessionTarget vote;
        if (target) { vote = *target ? *target : std::make_shared<SessionVote>(); }
        if (it == entries_.end()) {
            if (entries_.size() < kCapacity) {
                entries_.push_back({std::string(key), {}, 0, 0});
                it = entries_.end() - 1;
            } else {
                it = std::min_element(entries_.begin(), entries_.end(),
                                      [](const Entry& a, const Entry& b) { return a.order < b.order; });
                if (order <= it->order) { return nullptr; }
                it->key = key;
                floor_ = it->order;
            }
        }
        auto previous = std::move(it->target);
        it->order  = order;
        it->target = vote;
        it->turn   = turn_;
        it->frontier = 0;
        if (vote) {
            *target = vote;
            vote->latest = turn_;
            vote->edit_age = 0;
        }
        // Moving one of several bindings must restore the remaining owners'
        // original ages. Do the scan here, never in the victim comparison.
        if (previous && previous != vote) {
            previous->latest = 0;
            for (const auto& entry : entries_) {
                if (entry.target == previous) {
                    previous->latest = std::max(previous->latest, entry.turn);
                }
            }
        }
        return &*it;
    }

public:
    void publish(std::string_view key, std::uint64_t order, SessionTarget& target) {
        publish(key, order, &target);
    }

    // Only after the store has checked the exact tokens, media and execution
    // identity. Merging copies must never reset a session's age.
    void coalesce(SessionTarget& resident, const SessionTarget& incoming) noexcept {
        if (!incoming || incoming == resident) { return; }
        if (!resident) {
            resident = incoming;
            return;
        }
        resident->latest = std::max(resident->latest, incoming->latest);
        resident->edit_age = 0;
        incoming->latest = 0;
        for (auto& entry : entries_) {
            if (entry.target == incoming) { entry.target = resident; }
        }
    }

    // A named checkpoint gives demand to its own conversation only.
    // Once its last owner leaves, only anonymous content reuse remains.
    [[nodiscard]] bool may_inherit(const SessionTarget& target, std::string_view key,
                                   std::size_t slots) const noexcept {
        if (!target) { return true; }
        if (!live(target, slots)) { return false; }
        const auto window = std::clamp<std::size_t>(slots, 8, kCapacity);
        return std::any_of(entries_.begin(), entries_.end(), [&](const Entry& entry) {
            return entry.target == target && turn_ - entry.turn < window && entry.key == key;
        });
    }

    // At most one extra vote, even when many sessions reached the same bytes.
    // Time advances on admissions, including when a full cache refuses every
    // new snapshot. Looking up content, copying it or probing victims earns none.
    [[nodiscard]] bool live(const SessionTarget& target, std::size_t slots,
                            std::string_view advancing = {}, std::uint64_t order = 0) const noexcept {
        if (!target || !target->latest) { return false; }
        const auto window = std::clamp<std::size_t>(slots, 8, kCapacity);
        if (turn_ - target->latest >= window) { return false; }
        if (!order || advancing.empty()) { return true; }
        return std::any_of(entries_.begin(), entries_.end(), [&](const Entry& entry) {
            return entry.target == target && turn_ - entry.turn < window &&
                   (order <= entry.order || entry.key != advancing);
        });
    }

private:
    std::vector<Entry> entries_;
    std::uint64_t turn_ = 1;
    std::uint64_t floor_ = 0;
};

} // namespace ninfer::runtime::prefix_cache
