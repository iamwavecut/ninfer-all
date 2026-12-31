#include "models/qwen3_5/program/context_work.h"
#include "models/qwen3_5/program/program_impl.h"

#include "core/device.h"
#include "core/device_wait.h"
#include "runtime/prefix_cache/branch_record.h"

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
        .read_only           = !plan.context_cache.disk_kv_write,
        .direct_storage      = plan.context_cache.disk_kv_directstorage,
    };
    options.base_path += "_branches";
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
    if (!disk_kv_write || !hybrid_ || !disk_kv || hybrid_disk_paused_ || disk_read_busy()) {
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

bool ProgramImpl::load_disk_branch(const PreparedPromptData& prompt,
                                   std::uint32_t resident, std::size_t matched_blocks) noexcept {
    if (!disk_kv_restore || !disk_kv || !hybrid_ || disk_read_busy() ||
        has_context_transaction() || hybrid_->restore_open() || prompt.has_media() ||
        prompt.graft_frontier || prompt.token_ids.size() <= resident + 1U) {
        return false;
    }
    try {
        using Clock = std::chrono::steady_clock;
        const auto start = Clock::now();
        auto frontiers = disk_kv->live_state_frontiers();
        std::erase_if(frontiers, [&](auto at) {
            return at <= resident || at >= prompt.token_ids.size() ||
                   !root_snapshot_allowed(prompt.lora_key, at / pc::kBlockTokens);
        });
        if (frontiers.empty()) { return false; }
        std::sort(frontiers.begin(), frontiers.end(), std::greater<>());
        const auto ids = std::span<const TokenId>(prompt.token_ids);
        const auto& layout = hybrid_->host_layout();
        const auto extra = [&](std::size_t i) {
            return prompt.block_extras.empty() ? std::uint64_t{0} : prompt.block_extras.at(i);
        };
        std::vector<DiskKVIdentity> keys{branch_root(capture_identity_tag(), hybrid_disk_seed_)};
        for (std::size_t i = 0; i < frontiers.front() / pc::kBlockTokens; ++i) {
            keys.push_back(extend_key(keys.back(), ids.subspan(i * pc::kBlockTokens,
                                                               pc::kBlockTokens), extra(i)));
        }
        const std::size_t main = layout.text.page_stride;
        const std::size_t extra_bytes = layout.backend ? layout.backend->page_stride : 0U;
        const auto stride = main + extra_bytes;
        auto image = disk_state_staging_pool->writable_view(*disk_state_staging);
        // Full blocks arrive before the state. Until then its staging area is free
        // for parallel KV reads. The tail has its own single-page buffers.
        const auto window = std::min<std::size_t>(DiskKVBridge::kReaders, layout.image_bytes / stride);
        for (const auto frontier : frontiers) {
            const auto blocks = frontier / pc::kBlockTokens;
            const auto tail = frontier % pc::kBlockTokens;
            const auto missing = blocks - std::min<std::size_t>(blocks, matched_blocks);
            const auto bytes = layout.image_bytes + (missing + (tail != 0)) * stride;
            const auto budget = hybrid_cost_.disk_read_budget(resident, frontier,
                static_cast<std::uint32_t>(ids.size()), bytes);
            if (budget <= 0.0) { continue; }
            const auto deadline = start + std::chrono::duration_cast<Clock::duration>(
                                              std::chrono::duration<double>(budget));
            if (Clock::now() >= deadline) { continue; }
            const auto id = tail ? extend_key(keys[blocks], ids.subspan(frontier - tail, tail), 0)
                                 : keys[blocks];
            if (!disk_kv->contains(id, DiskKVKind::StateImage)) { continue; }
            const auto present = [&](const DiskKVIdentity& key) {
                return disk_kv->contains(key, DiskKVKind::MainKV) &&
                       (!layout.backend || disk_kv->contains(key, DiskKVKind::BackendKV));
            };
            if ((tail && !present(id)) ||
                !std::all_of(keys.begin() + 1, keys.begin() + 1 + blocks, present)) { continue; }
            const auto& pool = hybrid_->index().config();
            if (hybrid_->host_import() &&
                (blocks + (tail != 0) > pool.kv_limit() ||
                 blocks + layout.image_slabs + (tail != 0) > pool.host_slabs)) {
                continue;
            }
            pc::BranchRecord record;
            record.tokens.assign(ids.begin(), ids.begin() + frontier);
            for (std::size_t i = 0; i < blocks; ++i) { record.extras.push_back(extra(i)); }
            record.points.push_back({frontier, pc::SnapshotKind::Endpoint});
            hybrid_->drain();
            struct Pause {
                bool& flag;
                ~Pause() { flag = false; }
            } pause{hybrid_disk_paused_};
            const auto read = [&](std::span<const DiskKVIdentity> keys_to_read, DiskKVKind kind,
                                  std::byte* target, std::size_t size) {
                if (Clock::now() >= deadline) { throw std::runtime_error("disk replay is cheaper"); }
                // Never pass the worker a tree slab, an import record or a request pointer.
                disk_read = std::async(std::launch::async,
                    [bridge = disk_kv.get(), batch = std::vector<DiskKVIdentity>(
                         keys_to_read.begin(), keys_to_read.end()), kind, target, size] {
                        return bridge->restore_pages(batch, kind, {target, size});
                    });
                if (disk_read.wait_until(deadline) != std::future_status::ready || !disk_read.get()) {
                    throw std::runtime_error("incomplete disk branch");
                }
            };
            std::size_t first = 0, count = 0;
            Clock::duration io{};
            const auto load = [&](std::byte* dest, std::size_t offset) {
                hybrid_disk_paused_ = true;
                if (offset >= blocks && offset < blocks + layout.image_slabs) {
                    if (offset == blocks) {
                        read(std::span(&id, 1), DiskKVKind::StateImage, image.data, layout.image_bytes);
                    }
                    const auto at = (offset - blocks) * layout.slab_bytes;
                    const auto part = std::min(layout.image_bytes - at, layout.slab_bytes);
                    std::memcpy(dest, image.data + at, part);
                    std::memset(dest + part, 0, layout.slab_bytes - part);
                    return;
                }
                if (offset < blocks && window) {
                    if (offset < first || offset >= first + count) {
                        first = offset;
                        count = std::min(window, blocks - first);
                        const auto batch = std::span(keys).subspan(first + 1, count);
                        const auto began = Clock::now();
                        read(batch, DiskKVKind::MainKV, image.data, count * main);
                        if (extra_bytes) {
                            read(batch, DiskKVKind::BackendKV, image.data + count * main,
                                 count * extra_bytes);
                        }
                        // Price the remaining bytes at the observed rate, including checksum work.
                        const auto now = Clock::now();
                        io += now - began;
                        const auto remaining = (blocks - first - count + (tail != 0)) * stride +
                                               layout.image_bytes;
                        const auto loaded = (first + count) * stride;
                        const auto skipped = (blocks - missing) * stride;
                        if (loaded > skipped &&
                            std::chrono::duration<double>(io).count() * remaining >
                                std::chrono::duration<double>(deadline - now).count() *
                                    (loaded - skipped)) {
                            throw std::runtime_error("disk read exceeds replay budget");
                        }
                    }
                    const auto index = offset - first;
                    std::memcpy(dest, image.data + index * main, main);
                    if (extra_bytes) {
                        std::memcpy(dest + layout.backend_offset,
                                    image.data + count * main + index * extra_bytes, extra_bytes);
                    }
                    return;
                }
                const auto& key = offset < blocks ? keys[offset + 1] : id;
                const auto one = [&](DiskKVKind kind, HostKVAllocation& allocation,
                                     std::byte* to, std::size_t size) {
                    auto page = disk_staging_arena->writable_view(allocation).subview(0, 1);
                    read(std::span(&key, 1), kind, page.data(), size);
                    std::memcpy(to, page.data(), size);
                };
                one(DiskKVKind::MainKV, *disk_main_staging, dest, main);
                if (extra_bytes) {
                    one(DiskKVKind::BackendKV, *disk_backend_staging,
                        dest + layout.backend_offset, extra_bytes);
                }
            };
            (void)import_branch(record, load);
            return true;
        }
    } catch (...) {}
    return false;
}

} // namespace ninfer::models::qwen3_5::detail
