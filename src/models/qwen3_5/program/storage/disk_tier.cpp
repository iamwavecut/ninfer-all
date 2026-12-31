#include "models/qwen3_5/program/context_work.h"
#include "models/qwen3_5/program/storage/disk_branch_read.h"
#include "models/qwen3_5/program/program_impl.h"

#include "core/device.h"
#include "core/device_wait.h"
#include "runtime/prefix_cache/branch_record.h"
#include "runtime/prefix_cache/retention.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <utility>

namespace ninfer::models::qwen3_5::detail {
namespace {

// Pages staged per disk transfer, for each KV family.
constexpr std::uint32_t kDiskStagingPages = 1;
constexpr auto kReleaseSpillBudget = std::chrono::seconds(20);

void synchronize(const RankStreams& streams) {
    for (std::size_t rank = 0; rank < streams.size(); ++rank) {
        CUDA_CHECK(ninfer::wait_for_stream(streams[rank]));
    }
}

std::string disk_profile_directory(KvCacheStorage storage, std::size_t main_stride,
                                   std::size_t backend_stride, std::size_t state_bytes,
                                   const ops::RopeYarn& yarn) {
    std::string name = "kv" + std::to_string(static_cast<int>(storage)) + "_main" +
                       std::to_string(main_stride) + "_backend" + std::to_string(backend_stride) +
                       "_state" + std::to_string(state_bytes);
    // YaRN changes every rotated key, so its KV must never meet an unscaled run's.
    if (yarn.factor > 1.0F) {
        name += "_yarn" + std::to_string(std::lround(yarn.factor * 1000.0F)) + "_" +
                std::to_string(yarn.native_context);
    }
    if (yarn.interpolation_factor > 1.0F) {
        name += "_pi" + std::to_string(std::lround(yarn.interpolation_factor * 1000.0F)) + "_" +
                std::to_string(yarn.interpolation_threshold);
    }
    return name;
}

} // namespace

void ProgramImpl::open_disk_tier(const SequencePlanImpl& plan) {
    if (plan.context_cache.disk_kv_path.empty() || !context_cache.enabled) { return; }
    const HostKVPageLayout main_layout =
        plan_host_kv_page_layout(text_kv_pages->physical_pool().geometry());
    std::vector<HostKVPageLayout> layouts{main_layout};
    std::optional<HostKVPageLayout> backend_layout;
    if (backend_kv_pages) {
        backend_layout = plan_host_kv_page_layout(backend_kv_pages->physical_pool().geometry());
        if (*backend_layout != main_layout) { layouts.push_back(*backend_layout); }
    }
    const std::size_t staging_bytes =
        (main_layout.page_stride + (backend_layout ? backend_layout->page_stride : 0U)) *
        kDiskStagingPages;
    disk_staging_arena = std::make_unique<HostKVArena>(staging_bytes, layouts);
    disk_main_staging  = disk_staging_arena->allocate(main_layout, kDiskStagingPages);
    if (backend_layout) {
        disk_backend_staging = disk_staging_arena->allocate(*backend_layout, kDiskStagingPages);
    }
    disk_state_staging_pool =
        std::make_unique<qwen3_5::HostStatePool>(state_images->host_layout(), 1U);
    disk_state_staging = disk_state_staging_pool->allocate();
    if (!disk_main_staging || (backend_layout && !disk_backend_staging) || !disk_state_staging) {
        throw std::runtime_error("disk KV tier staging could not be reserved");
    }

    const std::size_t backend_stride = backend_layout ? backend_layout->page_stride : 0U;
    const std::size_t state_bytes    = state_images->host_layout().image_bytes;
    const std::uint64_t capacity     = plan.context_cache.disk_kv_capacity_bytes != 0
                                           ? plan.context_cache.disk_kv_capacity_bytes
                                           : 64ULL << 30U;
    DiskKVBridge::Options options{
        .base_path = (plan.context_cache.disk_kv_path /
                      disk_profile_directory(kv_storage, main_layout.page_stride, backend_stride,
                                             state_bytes, rope_yarn))
                         .string(),
        .main_page_stride    = main_layout.page_stride,
        .backend_page_stride = backend_stride,
        .state_page_stride   = state_bytes,
        .capacity_bytes      = static_cast<std::size_t>(capacity),
        .bundles_per_image   = runtime::prefix_cache::kEndpointAnchorMinimumGainTokens /
                               runtime::prefix_cache::kBlockTokens,
        .read_only           = !plan.context_cache.disk_kv_write,
        .direct_storage      = plan.context_cache.disk_kv_directstorage,
    };
    options.base_path += "_branches_balanced";
    try {
        disk_kv = std::make_unique<DiskKVBridge>(std::move(options));
    } catch (const std::exception& error) {
        throw std::runtime_error(std::string("disk KV tier failed to open: ") + error.what());
    }
    if (disk_kv->slot_count(DiskKVKind::StateImage) == 0) {
        throw std::runtime_error("disk KV tier budget holds no StateImage; raise --disk-kv-gib");
    }
    disk_kv_restore = plan.context_cache.disk_kv_restore;
    disk_kv_write   = plan.context_cache.disk_kv_write;
    if (disk_kv_restore) {
        // Price the CPU landing and checksum on the actual staging buffers.
        // The machine profile independently measures the H2D leg.
        const auto n = std::min(state_bytes, main_layout.page_stride);
        auto* src = disk_staging_arena->writable_view(*disk_main_staging).data();
        auto* dst = disk_state_staging_pool->writable_view(*disk_state_staging).data;
        std::memset(src, 0, n);
        std::memset(dst, 0, n);
        using Clock = DiskBranchRead::Clock;
        const auto start = Clock::now();
        std::memcpy(dst, src, n);
        const auto copied = Clock::now();
        const volatile auto checksum = DiskKVStore::crc32({dst, n});
        (void)checksum;
        disk_copy_seconds_per_byte = std::chrono::duration<double>(copied - start).count() / n;
        disk_check_seconds_per_byte = std::chrono::duration<double>(Clock::now() - copied).count() / n;
    }
}

namespace pc = runtime::prefix_cache;

namespace {

// Use exactly the block identity of the in-memory tree, including semantic extras.
// The disk namespace separates bundles from the catalog's shifted backend keys.
DiskKVIdentity extend_key(DiskKVIdentity parent, std::span<const TokenId> tokens,
                          std::uint64_t extra) {
    return {.lo = pc::block_lookup_hash(parent.lo, tokens, extra),
            .hi = pc::block_lookup_hash(parent.hi, tokens, extra),
            .tag = parent.tag,
            .frontier = parent.frontier + static_cast<std::uint32_t>(tokens.size())};
}

DiskKVIdentity branch_root(std::uint32_t tag, std::uint64_t key) {
    return {.lo = key, .hi = ~key, .tag = tag};
}

} // namespace

// Called before the last image reference disappears. Never reserve a cache entry here.
// The existing disk arena stages at most one bundle and one recurrent image at a time.
void ProgramImpl::spill_branch(pc::SnapshotRef ref) noexcept {
    reap_disk_read();
    if (!disk_kv_write || !hybrid_ || !disk_kv || hybrid_disk_paused_ || disk_read.valid()) {
        return;
    }
    try {
        const auto& index = hybrid_->index();
        const auto snapshot = index.snapshot(ref);
        const auto& layout = hybrid_->host_layout();
        std::vector<pc::NodeRef> path(snapshot.frontier / pc::kBlockTokens);
        auto node = snapshot.anchor;
        for (auto it = path.rbegin(); it != path.rend(); ++it) {
            *it = node;
            node = index.node(node).parent;
        }
        const auto deadline = std::chrono::steady_clock::now() + kReleaseSpillBudget;
        auto id = branch_root(capture_identity_tag(), hybrid_disk_seed_);
        const auto bundle = [&](pc::CopyState host, std::uint32_t slab, std::uint32_t block) {
            const auto one = [&](DiskKVKind kind, LogicalKVPageStore& pages,
                                 HostKVAllocation& allocation, std::size_t offset,
                                 std::size_t stride) {
                if (disk_kv->contains(id, kind)) { return true; }
                const std::byte* bytes;
                if (host == pc::CopyState::Resident) {
                    bytes = hybrid_->slab(slab) + offset;
                } else {
                    if (block == pc::kNoId) { return false; }
                    const auto& pair = hybrid_->block(block);
                    auto page = pages.physical(kind == DiskKVKind::MainKV ? pair.text : *pair.backend);
                    auto view = disk_staging_arena->writable_view(allocation).subview(0, 1);
                    pages.physical_pool().copy_to_host(std::span(&page, 1), view, compute_streams);
                    synchronize(compute_streams);
                    bytes = view.data();
                }
                return disk_kv->spill_page_wait(id, kind, {bytes, stride},
                                                std::chrono::milliseconds(0));
            };
            return one(DiskKVKind::MainKV, *text_kv_pages, *disk_main_staging, 0,
                       layout.text.page_stride) &&
                   (!layout.backend || one(DiskKVKind::BackendKV, *backend_kv_pages,
                                           *disk_backend_staging, layout.backend_offset,
                                           layout.backend->page_stride));
        };
        for (const auto block : path) {
            const auto word = index.block_identity(block);
            id = extend_key(id, word.tokens, word.extra);
            const auto view = index.node(block);
            if (std::chrono::steady_clock::now() > deadline ||
                !bundle(view.host, view.host_slab, view.device_id)) { return; }
        }
        if (snapshot.tail_len) {
            id = extend_key(id, snapshot.tail, 0);
            const bool backed = snapshot.host_slabs.size() > layout.image_slabs;
            if (!bundle(backed ? snapshot.host : pc::CopyState::Absent,
                        backed ? snapshot.host_slabs.back() : pc::kNoId, snapshot.tail_device)) {
                return;
            }
        }
        if (disk_kv->contains(id, DiskKVKind::StateImage)) { return; }
        auto image = disk_state_staging_pool->writable_view(*disk_state_staging);
        if (snapshot.host == pc::CopyState::Resident) {
            for (std::size_t i = 0; i < layout.image_slabs; ++i) {
                const auto at = i * layout.slab_bytes;
                std::memcpy(image.data + at, hybrid_->slab(snapshot.host_slabs[i]),
                            std::min(layout.image_bytes - at, layout.slab_bytes));
            }
        } else {
            state_images->copy_to_host(state_store->physical_slot(hybrid_->image(ref)), image,
                                        compute_streams);
            synchronize(compute_streams);
        }
        (void)disk_kv->spill_page_sync(id, DiskKVKind::StateImage, {image.data, layout.image_bytes});
    } catch (...) {
        // Eviction is best effort. A missing page forces a fresh prefill.
        try { synchronize(compute_streams); } catch (...) {}
    }
}

void ProgramImpl::reap_disk_read() noexcept {
    // The head can time out or disconnect without another disk lookup.
    // The worker drops its reference before publishing completion.
    if (disk_read.valid() && pending_disk_branch.expired() &&
        disk_read.wait_for(DiskBranchRead::Clock::duration::zero()) == std::future_status::ready) {
        finish_disk_reads();
    }
}

void ProgramImpl::finish_disk_reads() noexcept {
    if (auto job = pending_disk_branch.lock()) { job->cancelled.store(true); }
    if (disk_read.valid()) {
        disk_read.wait();
        disk_read = {};
    }
    if (hybrid_) { hybrid_->index().release_read(); }
    pending_disk_branch.reset();
}

ProgramImpl::DiskLookup ProgramImpl::load_disk_branch(const PreparedPromptData& prompt,
                                                       const RequestBasePlanImpl& plan,
                                                       std::uint32_t resident,
                                                       std::size_t matched_blocks) noexcept {
    using Clock = DiskBranchRead::Clock;
    if (!disk_kv_restore || !disk_kv || !hybrid_ || has_context_transaction() ||
        hybrid_->restore_open() || prompt.has_media() || prompt.graft_frontier) {
        return DiskLookup::Miss;
    }
    const auto ids = std::span<const TokenId>(prompt.token_ids);
    const auto& layout = hybrid_->host_layout();
    const auto extra = [&](std::size_t i) {
        return prompt.block_extras.empty() ? std::uint64_t{0} : prompt.block_extras.at(i);
    };
    try {
        if (!plan.disk_branch) {
            if (plan.disk_checked || ids.size() <= resident + 1U) { return DiskLookup::Miss; }
            plan.disk_checked = true;
            if (disk_read.valid()) {
                if (disk_read.wait_for(Clock::duration::zero()) != std::future_status::ready) {
                    return DiskLookup::Miss;
                }
                finish_disk_reads();
            }
            const auto start = Clock::now();
            auto frontiers = disk_kv->live_state_frontiers();
            std::sort(frontiers.begin(), frontiers.end(), std::greater<>());
            frontiers.erase(std::unique(frontiers.begin(), frontiers.end()), frontiers.end());
            auto job = std::make_shared<DiskBranchRead>();
            job->main = layout.text.page_stride;
            job->backend = layout.backend ? layout.backend->page_stride : 0U;
            job->image_bytes = layout.image_bytes;
            job->first = matched_blocks;
            job->backend_offset = layout.backend_offset;
            job->state_check_seconds = disk_check_seconds_per_byte * layout.image_bytes;
            job->tail = disk_staging_arena->writable_view(*disk_main_staging).data();
            if (job->backend) {
                job->backend_tail = disk_staging_arena->writable_view(*disk_backend_staging).data();
            }
            job->image = disk_state_staging_pool->writable_view(*disk_state_staging).data;
            job->keys.push_back(branch_root(capture_identity_tag(), hybrid_disk_seed_));
            const auto& pool = hybrid_->index().config();
            const auto stats = hybrid_->index().stats();
            const bool direct = hybrid_->host_import();
            for (const auto at : frontiers) {
                const auto blocks = at / pc::kBlockTokens;
                const auto tail = at % pc::kBlockTokens;
                if (at <= resident || at >= ids.size() ||
                    !root_snapshot_allowed(prompt.lora_key, blocks)) { continue; }
                const auto pages = blocks + (tail != 0);
                if (hybrid_->host_import() &&
                    (pages > pool.kv_limit() || pages + layout.image_slabs > pool.host_slabs)) {
                    continue;
                }
                const auto missing = blocks - std::min<std::size_t>(blocks, matched_blocks);
                const auto bytes = layout.image_bytes + (missing + (tail != 0)) *
                                                          (job->main + job->backend);
                // Do not evict a live entry to stage a speculative disk read.
                if (direct && (missing + (tail != 0) + layout.image_slabs > stats.host_free_slabs ||
                               missing + (tail != 0) + stats.host_kv_slabs > pool.kv_limit())) {
                    continue;
                }
                if (!direct && missing > layout.image_bytes / layout.slab_bytes) { continue; }
                const auto copied = direct ? bytes - missing * (job->main + job->backend) : bytes;
                const auto budget = hybrid_cost_.disk_read_budget(
                    resident, at, static_cast<std::uint32_t>(ids.size()), bytes,
                    disk_copy_seconds_per_byte * copied);
                if (budget <= job->state_check_seconds) { continue; }
                while (job->keys.size() <= blocks) {
                    const auto n = job->keys.size() - 1U;
                    job->keys.push_back(extend_key(job->keys.back(),
                        ids.subspan(n * pc::kBlockTokens, pc::kBlockTokens), extra(n)));
                }
                const auto key = tail ? extend_key(job->keys[blocks], ids.subspan(at - tail, tail), 0)
                                      : job->keys[blocks];
                if (!disk_kv->contains(key, DiskKVKind::StateImage)) { continue; }
                const auto deadline = start + std::chrono::duration_cast<Clock::duration>(
                                                  std::chrono::duration<double>(budget));
                job->candidates.push_back({key, deadline});
                job->expires = std::max(job->expires, deadline);
            }
            if (job->candidates.empty()) { return DiskLookup::Miss; }
            const std::size_t n = job->candidates.front().key.frontier / pc::kBlockTokens;
            const auto count = static_cast<std::uint32_t>(n - std::min(n, matched_blocks));
            job->pages.reserve(count);
            if (direct) {
                if (!hybrid_->host_slabs_ready(count)) {
                    // The Host tier grows for them meanwhile; the next pass looks again.
                    plan.disk_checked = false;
                    return DiskLookup::Pending;
                }
                const auto staged = hybrid_->index().stage_read(count);
                if (staged.size() != count) { return DiskLookup::Miss; }
                for (auto id : staged) { job->pages.push_back(hybrid_->slab(id)); }
            } else if (count) {
                for (std::size_t j = 0; j < count; ++j) {
                    job->pages.push_back(job->image + j * layout.slab_bytes);
                }
                job->device_image = std::make_unique_for_overwrite<std::byte[]>(layout.image_bytes);
                job->image = job->device_image.get();
            }
            plan.disk_branch = job;
            plan.disk_cancel.emplace();
        } else {
            auto job = plan.disk_branch;
            if (job != pending_disk_branch.lock() || !disk_read.valid()) {
                plan.disk_branch.reset();
                return DiskLookup::Miss;
            }
            if (disk_read.wait_for(Clock::duration::zero()) != std::future_status::ready) {
                if (Clock::now() < job->expires) { return DiskLookup::Pending; }
                job->cancelled.store(true);
                plan.disk_branch.reset();
                return DiskLookup::Miss;
            }
            disk_read.get();
            struct Release {
                pc::PrefixCacheIndex& index;
                ~Release() { index.release_read(); }
            } release{hybrid_->index()};
            plan.disk_branch.reset();
            const auto at = job->frontier;
            if (at <= resident) { return DiskLookup::Miss; }
            const auto blocks = at / pc::kBlockTokens;
            if (matched_blocks < std::min<std::size_t>(job->first, blocks)) { return DiskLookup::Miss; }
            pc::BranchRecord record;
            record.tokens.assign(ids.begin(), ids.begin() + at);
            for (std::size_t i = 0; i < blocks; ++i) { record.extras.push_back(extra(i)); }
            record.points.push_back({at, pc::SnapshotKind::Endpoint});
            // Only completed bytes cross into the engine-owned index. A concurrent
            // lane can have filled more of this path while the worker was reading.
            struct Pause {
                bool& flag;
                ~Pause() { flag = false; }
            } pause{hybrid_disk_paused_};
            hybrid_disk_paused_ = true;
            hybrid_->drain();
            const auto load = [&](std::byte* dest, std::size_t offset) {
                if (offset >= blocks && offset < blocks + layout.image_slabs) {
                    const auto start = (offset - blocks) * layout.slab_bytes;
                    const auto count = std::min(layout.image_bytes - start, layout.slab_bytes);
                    std::memcpy(dest, job->image + start, count);
                    std::memset(dest + count, 0, layout.slab_bytes - count);
                    return;
                }
                const std::byte* main = job->tail;
                const std::byte* backend = job->backend_tail;
                if (offset < blocks) {
                    main = job->pages.at(offset - job->first);
                    if (job->backend) { backend = main + job->backend_offset; }
                }
                std::memcpy(dest, main, job->main);
                if (job->backend) { std::memcpy(dest + layout.backend_offset, backend, job->backend); }
            };
            (void)import_branch(record, load, hybrid_->host_import() ? job->first : pc::kNoId);
            return DiskLookup::Imported;
        }
        pending_disk_branch = plan.disk_branch;
        disk_read = std::async(std::launch::async,
            [owner = plan.disk_branch, bridge = disk_kv.get(),
             stop = plan.disk_cancel->source.get_token()]() mutable {
                auto job = std::move(owner);
                job->run(*bridge, stop);
            });
        return DiskLookup::Pending;
    } catch (...) {
        if (!disk_read.valid()) { hybrid_->index().release_read(); }
        plan.disk_branch.reset();
        return DiskLookup::Miss;
    }
}

} // namespace ninfer::models::qwen3_5::detail
