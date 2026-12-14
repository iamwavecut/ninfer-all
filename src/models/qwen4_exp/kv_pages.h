#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace ninfer::models::qwen4_exp {

// One page number addresses the target KV and scales in every layer and rank.
// A saved image names immutable pages weakly. Reusing the same physical address
// after a rewind cannot revive an old name, even in a different executor.
using KvPrefix = std::vector<std::weak_ptr<const std::int32_t>>;

class KvPages {
public:
    void allocate(std::uint32_t slots, std::uint32_t pages) {
        rows_.resize(slots);
        physical_.resize(std::size_t(slots) * pages);
        free_.reserve(physical_.size());
        std::int32_t next = 0;
        for (auto& row : rows_) {
            row.resize(pages);
            for (auto& page : row) { page = next++; }
        }
    }

    bool enabled() const { return !rows_.empty(); }
    const auto& row(std::uint32_t slot) const { return rows_[slot]; }
    std::size_t shared() const { return free_.size(); }

    KvPrefix capture(std::uint32_t slot, std::size_t count) {
        KvPrefix prefix;
        if (!enabled()) { return prefix; }
        prefix.reserve(count);
        for (std::size_t i = 0; i < count; ++i) {
            const auto page = row(slot)[i];
            auto& name = physical_[page].name;
            if (!name) { name = std::make_shared<const std::int32_t>(page); }
            prefix.emplace_back(name);
        }
        return prefix;
    }

    // The longest run still resident in this pool. A miss restores from the
    // image and gives the next reader new names for the restored pages.
    std::size_t resident(const KvPrefix& prefix) const {
        std::size_t count = 0;
        for (const auto& weak : prefix) {
            auto name = weak.lock();
            if (!name || std::size_t(*name) >= physical_.size() ||
                physical_[*name].name != name) { break; }
            ++count;
        }
        return count;
    }

    // Keep the first 'keep' pages as they are on rewind, or take them from
    // the image. Every other page becomes writable. Only a rewind into the
    // middle of a shared page needs a copy, before its first new write.
    template <class Copy>
    bool remap(std::uint32_t slot, std::size_t keep, const KvPrefix* prefix,
               bool partial, Copy copy) {
        bool changed = false;
        auto& table = rows_[slot];
        // Release contiguous ranges in reverse order so a subsequent detachment
        // takes them in ascending order and can stage them with one copy per plane.
        if (prefix) {
            for (std::size_t i = keep; i-- > 0;) {
                auto& page = table[i];
                const auto source = *(*prefix)[i].lock();
                if (source == page) { continue; }
                auto& old = physical_[page];
                if (--old.refs == 0) {
                    old.name.reset();
                    free_.push_back(page);
                }
                page = source;
                ++physical_[page].refs;
                changed = true;
            }
        }
        for (std::size_t i = keep; i < table.size(); ++i) {
            auto& page = table[i];
            auto& old = physical_[page];
            if (old.refs == 1) {
                old.name.reset();
                continue;
            }
            const auto next = free_.back();
            if (partial && i == keep) { copy(page, next); }
            free_.pop_back();
            --old.refs;
            page = next;
            ++physical_[page].refs;
            changed = true;
        }
        return changed;
    }

private:
    struct Physical {
        std::uint32_t refs = 1;
        std::shared_ptr<const std::int32_t> name;
    };
    std::vector<Physical> physical_;
    std::vector<std::int32_t> free_;
    std::vector<std::vector<std::int32_t>> rows_;
};

} // namespace ninfer::models::qwen4_exp
