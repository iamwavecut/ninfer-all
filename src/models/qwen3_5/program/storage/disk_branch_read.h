#pragma once

#include "core/disk_kv_bridge.h"
#include "runtime/prefix_cache/block_hash.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stop_token>
#include <vector>

namespace ninfer::models::qwen3_5::detail {

// One queued request owns the candidate list and the missing suffix. Failed
// longer candidates leave verified pages available to their shorter ancestors.
struct DiskBranchRead {
    using Clock = std::chrono::steady_clock;
    struct Candidate {
        DiskKVIdentity key;
        Clock::time_point deadline;
    };
    struct Batch {
        std::size_t count;
        std::unique_ptr<std::byte[]> data;
    };
    std::vector<DiskKVIdentity> keys;
    std::vector<Candidate> candidates;
    std::vector<Batch> pages;
    std::unique_ptr<std::byte[]> image;
    std::unique_ptr<std::byte[]> tail;
    std::size_t first = 0;
    std::size_t next = 0;
    std::size_t main = 0;
    std::size_t backend = 0;
    std::size_t image_bytes = 0;
    std::uint32_t frontier = 0;
    Clock::time_point expires{};
    std::atomic<bool> cancelled{false};

    // Only the worker touches the result until the future is ready.
    void run(DiskKVBridge& bridge, std::stop_token stop = {}) {
        const auto stride = main + backend;
        const auto expired = [&](Clock::time_point end) {
            return stop.stop_requested() || cancelled.load(std::memory_order_relaxed) ||
                   Clock::now() >= end;
        };
        const auto read = [&](std::span<const DiskKVIdentity> ids, std::byte* dst,
                              Clock::time_point deadline) {
            const auto size = ids.size() * main;
            return !expired(deadline) &&
                   bridge.restore_pages(ids, DiskKVKind::MainKV, {dst, size}) &&
                   (!backend || (!expired(deadline) && bridge.restore_pages(
                       ids, DiskKVKind::BackendKV, {dst + size, ids.size() * backend})));
        };
        Clock::duration io{};
        std::size_t transferred = 0;
        std::size_t complete = first;
        for (const auto& batch : pages) { complete += batch.count; }
        frontier = 0;
        while (next < candidates.size() && !expired(expires)) {
            const auto [key, deadline] = candidates[next++];
            const std::size_t blocks = key.frontier / runtime::prefix_cache::kBlockTokens;
            const bool partial = key.frontier % runtime::prefix_cache::kBlockTokens != 0;
            if (expired(deadline) || !bridge.contains(key, DiskKVKind::StateImage)) { continue; }
            const auto affordable = [&] {
                const auto remaining = (blocks - std::min(blocks, complete) + partial) * stride +
                                       image_bytes;
                const auto left = std::chrono::duration<double>(deadline - Clock::now()).count();
                return left > 0 && (!transferred ||
                       std::chrono::duration<double>(io).count() * remaining <= left * transferred);
            };
            while (complete < blocks && affordable() && !expired(deadline)) {
                const auto count = std::min(DiskKVBridge::kReaders, blocks - complete);
                const auto ids = std::span(keys).subspan(complete + 1U, count);
                auto data = std::make_unique_for_overwrite<std::byte[]>(count * stride);
                const auto start = Clock::now();
                if (!read(ids, data.get(), deadline)) { break; }
                io += Clock::now() - start;
                transferred += count * stride;
                pages.push_back({count, std::move(data)});
                complete += count;
            }
            if (complete < blocks || !affordable() || expired(deadline)) { continue; }
            if (partial) {
                if (!tail) { tail = std::make_unique_for_overwrite<std::byte[]>(stride); }
                if (!read({&key, 1}, tail.get(), deadline)) { continue; }
            }
            if (!image) { image = std::make_unique_for_overwrite<std::byte[]>(image_bytes); }
            if (expired(deadline) || !bridge.restore_pages({&key, 1}, DiskKVKind::StateImage,
                {image.get(), image_bytes}) || expired(deadline)) { continue; }
            frontier = key.frontier;
            return;
        }
    }
};

} // namespace ninfer::models::qwen3_5::detail
