#include "core/device_wait.h"
#include "models/qwen3_5/program/program_impl.h"
#include "models/qwen3_5/program/context_work.h"
#include "core/device.h"
#include "core/device_readback.h"
#include "core/host_kv_arena.h"
#include "core/snapshot_file.h"
#include "models/load_options.h"
#include "runtime/contract/session_digest.h"
#include "runtime/prefix_cache/branch_record.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

// A branch file binds its KV pages and recurrent state to the model and execution layout.
namespace ninfer::models::qwen3_5::detail {
namespace {

// The device copies of a save move through page-locked pieces of this size, or of one KV page
// where that is larger.
constexpr std::size_t kSnapshotPieceBytes = std::size_t{16} << 20U;

class SnapshotWriter {
public:
    explicit SnapshotWriter(std::vector<std::uint8_t>& out) : out_(out) {}

    void bytes(const void* data, std::size_t count) {
        const auto* begin = static_cast<const std::uint8_t*>(data);
        out_.insert(out_.end(), begin, begin + count);
    }

    template <class T>
    void pod(T value) {
        static_assert(std::is_trivially_copyable_v<T>);
        bytes(&value, sizeof(T));
    }

private:
    std::vector<std::uint8_t>& out_;
};

class SnapshotReader {
public:
    explicit SnapshotReader(std::span<const std::uint8_t> data) : data_(data) {}

    void bytes(void* out, std::size_t count) {
        if (count > data_.size() - cursor_) {
            throw std::invalid_argument("session snapshot is truncated");
        }
        std::memcpy(out, data_.data() + cursor_, count);
        cursor_ += count;
    }

    template <class T>
    [[nodiscard]] T pod() {
        static_assert(std::is_trivially_copyable_v<T>);
        T value{};
        bytes(&value, sizeof(T));
        return value;
    }

    // Borrows a payload region without copying; valid for the snapshot's lifetime.
    [[nodiscard]] const std::uint8_t* payload(std::size_t count) {
        if (count > data_.size() - cursor_) {
            throw std::invalid_argument("session snapshot is truncated");
        }
        const std::uint8_t* region = data_.data() + cursor_;
        cursor_ += count;
        return region;
    }

    [[nodiscard]] std::size_t remaining() const noexcept { return data_.size() - cursor_; }

private:
    std::span<const std::uint8_t> data_;
    std::size_t cursor_ = 0;
};

template <class T>
void write_vector(SnapshotWriter& writer, const std::vector<T>& values) {
    static_assert(std::is_trivially_copyable_v<T>);
    writer.pod<std::uint64_t>(values.size());
    writer.bytes(values.data(), values.size() * sizeof(T));
}

template <class T>
std::vector<T> read_vector(SnapshotReader& reader, std::size_t maximum_count, const char* label) {
    const std::uint64_t count = reader.pod<std::uint64_t>();
    if (count > maximum_count) {
        throw std::invalid_argument(std::string("session snapshot ") + label +
                                    " count is out of range");
    }
    std::vector<T> values(static_cast<std::size_t>(count));
    reader.bytes(values.data(), values.size() * sizeof(T));
    return values;
}

// Everything a restoring server must match exactly for the payload bytes to mean the same thing.
struct SnapshotConfig {
    std::uint32_t kv_storage          = 0;
    std::uint32_t speculative_backend = 0;
    std::uint32_t proposal_head       = 0;
    std::uint32_t draft_window        = 0;
    std::uint32_t page_tokens         = 0;
    std::uint64_t state_image_bytes   = 0;
    std::uint32_t text_plane_count    = 0;
    std::uint64_t text_page_stride    = 0;
    std::uint64_t text_plane_digest   = 0;
    std::uint32_t backend_plane_count = 0;
    std::uint64_t backend_page_stride = 0;
    // RoPE scaling, floats as their bit patterns so equality is exact.
    std::uint32_t yarn_factor_bits             = 0;
    std::uint32_t yarn_native_context          = 0;
    std::uint32_t interpolation_factor_bits    = 0;
    std::uint32_t interpolation_threshold      = 0;

    [[nodiscard]] friend bool operator==(const SnapshotConfig&,
                                         const SnapshotConfig&) noexcept = default;
};

void write_config(SnapshotWriter& writer, const SnapshotConfig& config) {
    writer.pod(config.kv_storage);
    writer.pod(config.speculative_backend);
    writer.pod(config.proposal_head);
    writer.pod(config.draft_window);
    writer.pod(config.page_tokens);
    writer.pod(config.state_image_bytes);
    writer.pod(config.text_plane_count);
    writer.pod(config.text_page_stride);
    writer.pod(config.text_plane_digest);
    writer.pod(config.backend_plane_count);
    writer.pod(config.backend_page_stride);
    writer.pod(config.yarn_factor_bits);
    writer.pod(config.yarn_native_context);
    writer.pod(config.interpolation_factor_bits);
    writer.pod(config.interpolation_threshold);
}

// The planes' payload sizes: two divisions of the KV heads over tensor-parallel ranks can have the
// same plane count and page stride.
std::uint64_t plane_digest(const HostKVPageLayout& layout) {
    std::uint64_t digest = 14695981039346656037ULL;
    for (const HostKVPlaneLayout& plane : layout.planes) {
        digest = (digest ^ plane.page_payload_bytes) * 1099511628211ULL;
    }
    return digest;
}

SnapshotConfig read_config(SnapshotReader& reader) {
    SnapshotConfig config;
    config.kv_storage          = reader.pod<std::uint32_t>();
    config.speculative_backend = reader.pod<std::uint32_t>();
    config.proposal_head       = reader.pod<std::uint32_t>();
    config.draft_window        = reader.pod<std::uint32_t>();
    config.page_tokens         = reader.pod<std::uint32_t>();
    config.state_image_bytes   = reader.pod<std::uint64_t>();
    config.text_plane_count    = reader.pod<std::uint32_t>();
    config.text_page_stride    = reader.pod<std::uint64_t>();
    config.text_plane_digest         = reader.pod<std::uint64_t>();
    config.backend_plane_count = reader.pod<std::uint32_t>();
    config.backend_page_stride       = reader.pod<std::uint64_t>();
    config.yarn_factor_bits          = reader.pod<std::uint32_t>();
    config.yarn_native_context       = reader.pod<std::uint32_t>();
    config.interpolation_factor_bits = reader.pod<std::uint32_t>();
    config.interpolation_threshold   = reader.pod<std::uint32_t>();
    return config;
}

void synchronize_streams(RankStreams streams) {
    for (std::size_t rank = 0; rank < streams.size(); ++rank) {
        CUDA_CHECK(ninfer::wait_for_stream(streams[rank]));
    }
}

void bind_rope_scaling(SnapshotConfig& config, const ops::RopeYarn& yarn) noexcept {
    config.yarn_factor_bits          = std::bit_cast<std::uint32_t>(yarn.factor);
    config.yarn_native_context       = yarn.native_context;
    config.interpolation_factor_bits = std::bit_cast<std::uint32_t>(yarn.interpolation_factor);
    config.interpolation_threshold   = yarn.interpolation_threshold;
}

SnapshotConfig snapshot_config(const ProgramImpl& program, std::uint64_t image_bytes,
                               const HostKVPageLayout& text_layout,
                               const std::optional<HostKVPageLayout>& backend_layout) {
    SnapshotConfig config;
    config.kv_storage          = static_cast<std::uint32_t>(program.kv_storage);
    config.speculative_backend = static_cast<std::uint32_t>(program.speculative_backend);
    config.proposal_head       = static_cast<std::uint32_t>(program.proposal_head);
    config.draft_window        = program.draft_window;
    config.page_tokens         = static_cast<std::uint32_t>(kPagedKVPageSize);
    config.state_image_bytes   = image_bytes;
    config.text_plane_count    = static_cast<std::uint32_t>(text_layout.planes.size());
    config.text_page_stride    = text_layout.page_stride;
    config.text_plane_digest   = plane_digest(text_layout);
    if (backend_layout) {
        config.backend_plane_count = static_cast<std::uint32_t>(backend_layout->planes.size());
        config.backend_page_stride = backend_layout->page_stride;
    }
    bind_rope_scaling(config, program.rope_yarn);
    return config;
}

} // namespace

namespace pc = runtime::prefix_cache;

constexpr char kBranchMagic[] = "NINFBRS1";

void ProgramImpl::require_branch_files(std::uint32_t lane) const {
    if (!hybrid_ || lane >= hybrid_sessions_.size()) {
        throw std::invalid_argument("branch files require a valid slot");
    }
    if (is_masked_draft_backend(speculative_backend)) {
        throw std::invalid_argument("session persistence does not support block drafters");
    }
}

// The caller pins all checkpoints and their shared path. Finish any writes before
// attaching restored children to a Device-only prefix.
void ProgramImpl::back_session(std::span<const pc::NodeRef> path,
                               std::span<const pc::SnapshotRef> refs) {
    auto& cache = *hybrid_;
    auto& index = cache.index();
    std::vector<pc::NodeRef> missing;
    for (const auto node : path) {
        if (index.node(node).host != pc::CopyState::Resident) { missing.push_back(node); }
    }
    for (const auto ref : refs) {
        if (index.snapshot(ref).host != pc::CopyState::Resident) {
            (void)cache.start_snapshot_host_write(ref, {}, compute_streams,
                                                  device.transfer_stream);
        }
    }
    cache.start_block_host_writes(missing, {}, std::numeric_limits<double>::infinity(),
                                  compute_streams, device.transfer_stream);
    cache.drain();
}

SessionSnapshot ProgramImpl::save_branch(std::uint32_t lane, std::string_view binding) {
    require_branch_files(lane);
    hybrid_->drain();
    return resident_branch(lane, binding);
}

SessionSnapshot ProgramImpl::resident_branch(std::uint32_t lane, std::string_view binding) {
    require_branch_files(lane);
    auto& index = hybrid_->index();
    const auto& session = hybrid_sessions_[lane];
    const auto& layout = hybrid_->host_layout();
    std::vector<std::uint32_t> slabs;
    std::vector<pc::BranchRecord::DevicePart> parts;
    const auto record = pc::BranchRecord::collect(index, session, slabs, layout.image_slabs, parts);
    if (record.validate(layout.image_slabs) != slabs.size()) {
        throw std::logic_error("inconsistent session host page count");
    }

    std::vector<std::uint8_t> metadata;
    SnapshotWriter writer(metadata);
    writer.bytes(kBranchMagic, sizeof(kBranchMagic));
    writer.pod<std::uint64_t>(binding.size());
    writer.bytes(binding.data(), binding.size());
    writer.pod<std::uint64_t>(hybrid_fingerprint_.size());
    writer.bytes(hybrid_fingerprint_.data(), hybrid_fingerprint_.size());
    write_config(writer, snapshot_config(*this, layout.image_bytes, layout.text, layout.backend));
    writer.pod<std::uint64_t>(layout.slab_bytes);
    writer.pod<std::uint64_t>(layout.backend_offset);
    write_vector(writer, record.tokens);
    write_vector(writer, record.extras);
    writer.pod<std::uint32_t>(static_cast<std::uint32_t>(record.points.size()));
    for (const auto& point : record.points) {
        writer.pod(point.frontier);
        writer.pod(point.kind);
        writer.pod(point.hits);
        writer.pod<std::uint8_t>(point.branch_point);
        writer.pod<std::uint8_t>(point.periodic);
    }
    SessionSnapshot out;
    out.tokens         = static_cast<std::uint32_t>(record.tokens.size());
    out.session_digest = session.state(index).session_digest;
    out.bytes.append(std::move(metadata));
    // The slot writer runs outside the execution mutex. Give it a stable file image so
    // neither eviction nor a cache clear can change bytes under an outstanding write.
    HostBytes data(slabs.size() * layout.slab_bytes);
    for_each_block(slabs.size(), host_copy_threads(data.size()), [&](std::size_t n) {
        auto* dest = data.data() + n * layout.slab_bytes;
        if (slabs[n] == pc::kNoId) {
            std::memset(dest, 0, layout.slab_bytes);
        } else {
            std::memcpy(dest, hybrid_->slab(slabs[n]), layout.slab_bytes);
        }
    });
    if (!parts.empty()) {
        // A write-through may have lost admission to a hotter branch. Read those
        // immutable pages directly without reserving or evicting any cache entry.
        const RankStreams streams = compute_streams;
        DeviceReadback readback(device, streams,
                                std::max({kSnapshotPieceBytes, layout.text.page_stride,
                                          layout.backend ? layout.backend->page_stride : 0}),
                                data.size());
        for (const auto& part : parts) {
            auto* dest = reinterpret_cast<std::byte*>(data.data()) + part.offset * layout.slab_bytes;
            if (part.image.valid()) {
                const auto slot = state_store->physical_slot(hybrid_->image(part.image));
                for (std::size_t at = 0; at < layout.image_bytes;) {
                    const auto n = std::min(readback.piece_bytes(), layout.image_bytes - at);
                    readback.read(dest + at, n, [&](std::byte* staging) {
                        state_images->copy_to_host_range(slot, at, n, staging, streams);
                    });
                    at += n;
                }
                continue;
            }
            const auto& pages = hybrid_->block(part.block);
            const auto copy = [&](const LogicalKVPageStore& store, LogicalKVPageHandle page,
                                  const HostKVPageLayout& format, std::size_t offset) {
                const auto physical = store.physical(page);
                readback.read(dest + offset, format.page_stride, [&](std::byte* staging) {
                    store.physical_pool().copy_to_host(std::span(&physical, 1), staging, format,
                                                       streams);
                });
            };
            copy(*text_kv_pages, pages.text, layout.text, 0);
            if (pages.backend) {
                copy(*backend_kv_pages, *pages.backend, *layout.backend, layout.backend_offset);
            }
        }
        readback.finish();
    }
    out.bytes.append(data.share(0), data.size());
    return out;
}

// Slot files and disk branches have the same layout. A device-only cache stages
// one page or state at a time, never a second copy of the full path.
pc::Session ProgramImpl::import_branch(
    const pc::BranchRecord& record,
    const std::function<void(std::byte*, std::size_t)>& load, std::size_t staged_from) {
    auto& index = hybrid_->index();
    if (!index.config().private_limit && !index.config().shared_limit) {
        return load_branch(record, load, staged_from);
    }
    pc::Session session;
    try {
        session = load_branch(record, load, staged_from);
    } catch (...) {
        hybrid_trim_owners();
        throw;
    }
    // Both slot and disk imports use this path. Protect the requested
    // endpoint while trimming optional history to the receiving limits.
    const auto endpoint = session.endpoint();
    index.pin_snapshot(endpoint);
    bool fits;
    try {
        fits = hybrid_trim_owners();
    } catch (...) {
        index.unpin_snapshot(endpoint);
        throw;
    }
    index.unpin_snapshot(endpoint);
    if (!fits) {
        hybrid_trim_owners();
        throw RequestError(RequestErrorKind::Overloaded, "session exceeds cache owner limits");
    }
    return session;
}

pc::Session ProgramImpl::load_branch(
    const pc::BranchRecord& record,
    const std::function<void(std::byte*, std::size_t)>& load, std::size_t staged_from) {
    auto& cache = *hybrid_;
    auto& index = cache.index();
    const auto& layout = cache.host_layout();
    if (cache.host_import()) {
        return record.adopt(index, layout.image_slabs,
            [&](const auto& path, const auto& refs) { back_session(path, refs); },
            [&](std::uint32_t slab, std::size_t offset) { load(cache.slab(slab), offset); }, staged_from);
    }

    return record.adopt_path(index, layout.image_slabs,
        [&](auto& path, const auto& hashes, auto& refs, const auto&, auto missing, auto tails) {
        const auto refuse = [] {
            return RequestError(RequestErrorKind::Overloaded, "session exceeds device cache");
        };
        const auto blocks = static_cast<std::uint32_t>(record.extras.size() - path.size());
        const auto needed = blocks + tails;
        // The matched path already holds its own resources. In a split pool,
        // keep the newest missing images on the device and older ones on the
        // host. The accompanying KV pages all stay on the device.
        auto device_count = std::min(missing, index.config().device_snapshot_slots);
        const auto host_limit = index.config().host_image_limit.value_or(0);
        if (missing - device_count > host_limit ||
            needed > text_kv_pages->physical_pool().capacity_pages() ||
            (backend_kv_pages && needed > backend_kv_pages->physical_pool().capacity_pages())) {
            throw refuse();
        }
        // The shared matcher holds pins on the existing path and images. Reserve
        // every slot before reading so one imported checkpoint cannot evict another.
        struct Reservation {
            pc::PrefixCacheIndex& index;
            std::vector<pc::NodeRef>& path;
            std::vector<std::uint32_t> slots;
            ~Reservation() {
                for (auto slot : slots) { index.release_device_slot(slot); }
                index.release_path(path);
            }
        } reserved{index, path, {}};
        index.acquire_path(path);
        if (index.config().device_snapshot_slots > *context_cache.hybrid.device_snapshot_slots) {
            cache.drain();
            const auto free_images = [&] {
                return state_store->device_capacity() - state_store->device_occupied();
            };
            while (free_images() < device_count &&
                   cache.reclaim_idle_image(compute_streams, device.transfer_stream)) {}
            // Active lanes and pinned matches can leave fewer than C images.
            device_count = std::min(device_count, free_images());
        }
        reserved.slots.reserve(device_count);
        while (reserved.slots.size() < device_count) {
            const auto slot = hybrid_->acquire_slot(compute_streams, device.transfer_stream,
                                                    std::numeric_limits<double>::infinity());
            if (!slot) { break; }
            reserved.slots.push_back(*slot);
        }
        auto host_count = missing - static_cast<std::uint32_t>(reserved.slots.size());
        if (host_count > host_limit || !hybrid_make_room(needed, needed, true) ||
            (host_count && !index.reserve_import(0, host_count, 0))) { throw refuse(); }
        const RankStreams streams = compute_streams;
        std::vector<std::byte> stage;
        const auto read_page = [&](std::size_t offset, std::uint32_t columns) {
            stage.resize(layout.slab_bytes);
            load(stage.data(), offset);
            auto text = text_kv_pages->physical_pool().reserve(1U);
            std::optional<DeviceKVPageReservation> backend;
            if (backend_kv_pages) { backend = backend_kv_pages->physical_pool().reserve(1U); }
            if (!text || (backend_kv_pages && !backend)) { throw refuse(); }
            HybridBlockPages pages{.text = text_kv_pages->materialize_transfer_destination(
                *text, columns)};
            try {
                const auto copy = [&](LogicalKVPageStore& store, LogicalKVPageHandle page,
                                      const HostKVPageLayout& format, std::size_t start) {
                    const auto physical = store.physical(page);
                    store.physical_pool().copy_from_host(stage.data() + start, format,
                                                         std::span(&physical, 1), streams);
                };
                copy(*text_kv_pages, pages.text, layout.text, 0);
                if (backend) {
                    pages.backend = backend_kv_pages->materialize_transfer_destination(*backend, columns);
                    copy(*backend_kv_pages, *pages.backend, *layout.backend, layout.backend_offset);
                }
                synchronize_streams(streams);
            } catch (...) {
                try { synchronize_streams(streams); } catch (...) {}
                text_kv_pages->abort_transfer_destination(pages.text, *text);
                if (pages.backend) {
                    backend_kv_pages->abort_transfer_destination(*pages.backend, *backend);
                }
                throw;
            }
            return cache.register_tail_copy(pages, columns);
        };
        const auto ids = std::span<const TokenId>(record.tokens);
        for (auto n = path.size(); n < record.extras.size(); ++n) {
            const auto parent = path.empty() ? pc::NodeRef{} : path.back();
            const auto page = read_page(n, pc::kBlockTokens);
            const auto added = index.insert_block(parent, hashes[n],
                ids.subspan(n * pc::kBlockTokens, pc::kBlockTokens), record.extras[n], page);
            path.push_back(added.node);
        }
        std::size_t cursor = record.extras.size();
        for (std::size_t i = 0; i < refs.size(); ++i) {
            const auto& point = record.points[i];
            const auto full = point.frontier / pc::kBlockTokens;
            const auto tail = point.frontier % pc::kBlockTokens;
            if (refs[i].valid()) {
                cursor += layout.image_slabs + (tail != 0);
                continue;
            }
            if (host_count) {
                std::optional<std::uint32_t> page;
                if (tail) { page = read_page(cursor + layout.image_slabs, tail); }
                const auto ref = index.restore_host_snapshot(
                    full ? path[full - 1] : pc::NodeRef{}, point.frontier,
                    ids.subspan(full * pc::kBlockTokens, tail), point.kind, point.hits,
                    point.branch_point, point.periodic, page);
                if (!ref) {
                    if (page) { cache.release_device_block(*page); }
                    throw refuse();
                }
                try {
                    for (auto slab : index.snapshot(*ref).host_slabs) {
                        load(cache.slab(slab), cursor++);
                    }
                } catch (...) {
                    index.erase_snapshot(*ref);
                    throw;
                }
                cursor += tail != 0;
                refs[i] = *ref;
                --host_count;
                continue;
            }
            stage.resize(layout.slab_bytes * layout.image_slabs);
            for (std::size_t j = 0; j < layout.image_slabs; ++j) {
                load(stage.data() + j * layout.slab_bytes, cursor++);
            }
            auto image = state_store->reserve_reset(streams);
            if (!image) { throw refuse(); }
            try {
                const qwen3_5::HostStateImageConstView view{stage.data(), &state_images->host_layout()};
                state_images->copy_from_host(view, state_store->physical_slot(*image), streams);
                synchronize_streams(streams);
                state_store->freeze(*image);
                std::optional<std::uint32_t> page;
                if (tail) { page = read_page(cursor++, tail); }
                const auto result = index.publish_snapshot(
                    full ? path[full - 1] : pc::NodeRef{}, point.frontier,
                    ids.subspan(full * pc::kBlockTokens, tail), page, reserved.slots.back(), point.kind);
                reserved.slots.pop_back();
                if (!result.created) { throw refuse(); }
                cache.attach_image(result.snapshot, *image);
                image.reset();
                index.restore_metadata(result.snapshot, point.hits, point.branch_point, point.periodic);
                refs[i] = result.snapshot;
            } catch (...) {
                try { synchronize_streams(streams); } catch (...) {}
                if (image) { (void)state_store->release(*image); }
                throw;
            }
        }
        return cursor;
    });
}

SlotState ProgramImpl::restore_branch(std::uint32_t lane, std::span<const std::uint8_t> bytes,
                                     std::string_view binding) {
    require_branch_files(lane);
    const auto& layout = hybrid_->host_layout();
    SnapshotReader reader(bytes);
    if (std::memcmp(reader.payload(sizeof(kBranchMagic)), kBranchMagic, sizeof(kBranchMagic)) ||
        reader.pod<std::uint64_t>() != binding.size() ||
        std::memcmp(reader.payload(binding.size()), binding.data(), binding.size()) ||
        reader.pod<std::uint64_t>() != hybrid_fingerprint_.size() ||
        std::memcmp(reader.payload(hybrid_fingerprint_.size()), hybrid_fingerprint_.data(),
                    hybrid_fingerprint_.size()) ||
        read_config(reader) != snapshot_config(*this, layout.image_bytes, layout.text, layout.backend) ||
        reader.pod<std::uint64_t>() != layout.slab_bytes ||
        reader.pod<std::uint64_t>() != layout.backend_offset) {
        throw std::invalid_argument("branch file does not match the model or cache layout");
    }
    pc::BranchRecord record;
    record.tokens = read_vector<TokenId>(reader, capacity, "tokens");
    record.extras = read_vector<std::uint64_t>(reader, record.tokens.size() / pc::kBlockTokens,
                                               "block identities");
    const auto count = reader.pod<std::uint32_t>();
    if (count > record.tokens.size()) { throw std::invalid_argument("invalid checkpoint count"); }
    for (std::uint32_t i = 0; i < count; ++i) {
        record.points.push_back({reader.pod<std::uint32_t>(), reader.pod<pc::SnapshotKind>(),
                                 reader.pod<std::uint32_t>(), reader.pod<std::uint8_t>() != 0,
                                 reader.pod<std::uint8_t>() != 0});
    }
    const auto slabs = record.validate(layout.image_slabs);
    if (reader.remaining() % layout.slab_bytes || slabs != reader.remaining() / layout.slab_bytes) {
        throw std::invalid_argument("invalid branch payload size");
    }
    const auto* payload = reader.payload(reader.remaining());
    hybrid_->drain();
    auto& index = hybrid_->index();
    auto restored = import_branch(record, [&](std::byte* dest, std::size_t offset) {
        std::memcpy(dest, payload + offset * layout.slab_bytes, layout.slab_bytes);
    });
    if (branch_handoff_) { branch_handoff_(lane, {}); }
    hybrid_sessions_[lane] = std::move(restored);
    advance_resource_revision();
    return hybrid_sessions_[lane].state(index);
}

void ProgramImpl::erase_branch(std::uint32_t lane) {
    require_branch_files(lane);
    hybrid_->drain();
    auto& index = hybrid_->index();
    const auto refs = hybrid_sessions_[lane].snapshots(index);
    for (const auto ref : refs) {
        if (index.snapshot(ref).pins) {
            throw RequestError(RequestErrorKind::Overloaded, "session checkpoint is in use");
        }
    }
    hybrid_sessions_[lane] = {};
    for (const auto ref : refs) {
        const bool shared = std::any_of(hybrid_sessions_.begin(), hybrid_sessions_.end(),
                                        [&](const auto& other) {
            return index.valid(other.endpoint()) && other.references(ref);
        });
        if (!shared && index.valid(ref)) {
            // Explicit erasure does not publish an evicted copy on disk.
            hybrid_disk_paused_ = true;
            try {
                index.erase_snapshot(ref);
            } catch (...) {
                hybrid_disk_paused_ = false;
                throw;
            }
            hybrid_disk_paused_ = false;
        }
    }
    advance_resource_revision();
}

} // namespace ninfer::models::qwen3_5::detail
