#pragma once

// The context cache of the families with an Engine core of their own (Gemma 4, Flint,
// DeepSeek-V4.1, Hy4-Flash, Inkling 2 and Qwen3.8-Flash-Next's) past their sequences: images of
// the prefixes the sequences give up and of the prompt frontiers worth keeping, in pinned host
// pages within a budget. With a disk tier (--disk-kv-path) cold images go first to
// files there, where a restart finds them (--disk-kv-restore); without one they are dropped. A
// thread of the store's own writes those files before the images are evicted (write_ahead). The
// executor copies a sequence's state into an image's pages and back (image_bytes, save_image,
// load_image); the core decides what to keep and which image serves a prompt; the store owns the
// pages, the files and the order of use.
//
// Images share host pages. An image starts with its stable bytes: the append-only caches of its
// whole blocks of positions, block after block, which every later image of the same state repeats
// at the same place (image_stable_bytes). A sequence's lineage names the host pages whose bytes its
// device state still holds, from the last image saved from it or loaded into it; its next image
// takes those pages as they are and copies only the rest. Sharing follows the state, never equal
// tokens, so an image always loads the bytes it was saved from.
//
// One record layout serves the disk tier's files, the prefix cache file (--prefix-cache-file:
// every image, written at a clean stop and read at startup) and session slot files: a header, the
// profile the image was written for (the artifact, KV storage and whatever else gives the state
// its layout and meaning), the family's header fields past the position, the prompt's tokens and
// media units, then the image's bytes. In the prefix cache file, a record whose leading pages an
// earlier record of the file holds names that record instead of repeating them.

#include "core/device_probe.h"
#include "core/host_copy.h"
#include "core/host_memory.h"
#include "core/host_pages.h"
#include "core/snapshot_file.h"
#include "ninfer/base.h"
#include "ninfer/engine_options.h"
#include "ninfer/kv_cache_storage.h"
#include "ninfer/kv_transforms.h"
#include "ninfer/observability/execution.h"
#include "ninfer/request.h"
#include "runtime/engine/diagnostics.h"
#include "runtime/contract/session_digest.h"
#include "runtime/prefix_cache/branch_history.h"
#include "runtime/prefix_cache/cost.h"
#include "runtime/prefix_cache/prefix_tree.h"
#include "runtime/prefix_cache/retention.h"
#include "runtime/prefix_cache/session_history.h"
#include "runtime/prefix_cache/tap_planner.h"
#include "runtime/session_file.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ninfer::runtime {

// A prompt's media unit: its soft tokens [begin, begin + count) and a key of the unit's content.
struct ContextMediaMark {
    std::uint32_t begin = 0, count = 0;
    std::uint64_t key   = 0;

    friend bool operator==(const ContextMediaMark&, const ContextMediaMark&) = default;
};
static_assert(sizeof(ContextMediaMark) == 16);

// The checkpoint of a prompt's last messages: a later prompt that shares a long span with this
// one but goes on in other words (a document followed by another question, in the same message or
// the next) resumes there. Images copy a sequence's whole state, so a prompt gets at most one, and
// only past a long message: a chat of short turns resumes from its anchors and endpoints instead.
// With the last message (between the last two message boundaries at or below `end`, the request's
// anchor; the whole prompt without boundaries) at least kLong tokens, the checkpoint lies inside
// it, at the last multiple of kGrain kSlack tokens before its end, which a question of up to
// kSlack tokens after the shared span leaves shared. Otherwise, with the message before it that
// long, at the boundary between them. Moved to a media unit's start rather than inside one; none
// (0) within kSeparation of `frontiers` (the request's other image frontiers). The caller checks
// that an image there pays.
struct MessageCheckpoint {
    static constexpr std::uint32_t kGrain = 256, kSlack = 512, kLong = 768;
    static constexpr std::uint32_t kSeparation = prefix_cache::kMinimumTapSeparation;

    [[nodiscard]] static std::uint32_t at(std::span<const prefix_cache::TapHint> hints,
                                          std::uint32_t end,
                                          std::span<const std::uint32_t> frontiers,
                                          std::span<const ContextMediaMark> media) {
        std::vector<std::uint32_t> bounds{0};
        for (const prefix_cache::TapHint& hint : hints) {
            if (hint.kind == prefix_cache::TapHintKind::MessageBoundary && hint.position <= end) {
                bounds.push_back(hint.position);
            }
        }
        std::sort(bounds.begin(), bounds.end());
        bounds.erase(std::unique(bounds.begin(), bounds.end()), bounds.end());
        const std::size_t k     = bounds.size();
        const std::uint32_t top = k > 1 ? bounds[k - 1] : end;
        const std::uint32_t low = k > 1 ? bounds[k - 2] : 0;
        std::uint32_t frontier  = 0;
        if (top - low >= kLong) {
            frontier = (top - kSlack) / kGrain * kGrain;
        } else if (k > 2 && low - bounds[k - 3] >= kLong) {
            frontier = low;
        }
        for (const ContextMediaMark& mark : media) {
            if (frontier > mark.begin && frontier < mark.begin + mark.count) {
                frontier = mark.begin;
            }
        }
        if (frontier < kSeparation || frontier >= end) { return 0; }
        for (const std::uint32_t other : frontiers) {
            if (other + kSeparation > frontier && frontier + kSeparation > other) { return 0; }
        }
        return frontier;
    }

    // The checkpoint `at` moved down to the end of a prompt step, for an Engine whose prompt steps
    // each copy or read the experts the step routes to (experts off the GPU): a checkpoint
    // between two step ends would add a step, and a pass of the experts, to every prompt that
    // keeps one. Steps run from `from` (where the prompt resumes), end at each of `frontiers`
    // (sorted, the request's other kept states) and every `step` tokens after the last end. 0
    // when no step end other than a frontier lies above `from` and at or below `at`, or when that
    // end lies inside a media unit.
    [[nodiscard]] static std::uint32_t on_steps(std::uint32_t at,
                                                std::span<const std::uint32_t> frontiers,
                                                std::span<const ContextMediaMark> media,
                                                std::uint32_t step, std::uint32_t from = 0) {
        if (at <= from || step == 0) { return 0; }
        std::uint32_t position = from, last = 0;
        auto next = frontiers.begin();
        for (;;) {
            while (next != frontiers.end() && *next <= position) { ++next; }
            const std::uint32_t end =
                next != frontiers.end() ? std::min(position + step, *next) : position + step;
            if (end > at) { break; }
            last     = end;
            position = end;
        }
        if (last < from + kSeparation) { return 0; }
        for (const std::uint32_t other : frontiers) {
            if (other + kSeparation > last && last + kSeparation > other) { return 0; }
        }
        for (const ContextMediaMark& mark : media) {
            if (last > mark.begin && last < mark.begin + mark.count) { return 0; }
        }
        return last;
    }
};

// What an image's state was computed with beside its tokens and media (a family's LoRA scales):
// images of the same tokens and media with another identity hold other states. Zero for none.
using ContextImageIdentity = std::array<std::uint64_t, 2>;

// An image's LoRA identity (Snapshot::lora) crosses a record beside its position: its 16 bytes
// when the state ran with a nonzero scale, none when it did not. It is the image's identity in the
// store: images of one prompt at other scales hold other states.
template <class Header>
struct LoraImageHeader {
    static void write(const Header& header, std::vector<std::byte>& extra) {
        extra.clear();
        if (header.lora == std::array<std::uint64_t, 2>{}) { return; }
        extra.resize(sizeof(header.lora));
        std::memcpy(extra.data(), header.lora.data(), sizeof(header.lora));
    }

    static bool read(std::span<const std::byte> extra, Header& header) {
        header.lora = {};
        if (extra.empty()) { return true; }
        if (extra.size() != sizeof(header.lora)) { return false; }
        std::memcpy(header.lora.data(), extra.data(), sizeof(header.lora));
        return header.lora != std::array<std::uint64_t, 2>{};
    }

    static ContextImageIdentity identity(const Header& header) { return header.lora; }
};

// An image's header fields past `position` in a record: none by default. A codec may also give
// an image's identity (`static ContextImageIdentity identity(const Header&)`); without one, none.
struct PositionOnlyImageHeader {
    template <class Header>
    static void write(const Header&, std::vector<std::byte>&) {}

    template <class Header>
    static bool read(std::span<const std::byte> extra, Header&) {
        return extra.empty();
    }
};

enum class ImageAdmission { BestEffort, Required };

struct ContextImageStoreOptions {
    std::optional<std::uint32_t> image_limit;
    bool rolling_retention = false;
    bool recency_eviction = false;
    bool value_aware_demote = false;
    bool release_diverged_checkpoints = false;
    bool endpoint_anchors = true;
    std::uint32_t progress_tokens = 0;
    std::optional<std::uint32_t> message_spacing;
    std::optional<std::uint32_t> history_limit;
    // Host pages the images may hold, rounded down to whole pages; zero disables the store.
    std::uint64_t host_budget = 0;
    // Of those, the pages pin_reserve() pins at startup, and that pin_behind()'s thread pins back
    // as images take them; the store pins the rest as images need them, and pin_ahead() while the
    // worker idles, up to peak occupancy plus the reserve within the budget.
    std::uint64_t host_reserve = 0;
    // What shared GPU memory can still lock for the engine's devices (pinnable_host_memory_bytes),
    // read before each pin: the store pins only what leaves kPinnedRoomBytes of it for what the
    // process pins later. Without a function or a value, it pins until the host refuses.
    std::function<std::optional<std::uint64_t>()> pinnable;
    // The disk tier's directory for this profile; empty: none.
    std::filesystem::path disk_dir;
    std::uint64_t disk_budget = 0;
    // Prompts may resume from images only on disk (those a previous run left included); off
    // leaves the tier write-only.
    bool disk_restore = false;
    // Evicted images go to the disk tier, and a clean stop writes the rest there; off drops them
    // and leaves the tier read-only.
    bool disk_write = true;
    // The stable bytes at the start of an image at a position (see above), in which images of one
    // state share pages; without a function, each image has pages of its own.
    std::function<std::uint64_t(std::uint32_t)> stable_bytes;
    // Told of a copy the driver refused (HostCopyRefused), with the budget the store keeps.
    std::function<void(std::uint64_t host_budget)> copy_refused;
};

// One record: this header, the profile, the family's fields, the tokens, the media units, the
// bytes.
struct ContextImageRecordHeader {
    char magic[8]               = {'N', 'I', 'N', 'F', 'I', 'M', 'G', '3'};
    std::uint32_t position      = 0;
    std::uint32_t path          = 0;
    std::uint32_t prompt_tokens = 0;
    std::uint32_t media_units   = 0;
    std::uint32_t extra_bytes   = 0;
    std::uint32_t profile_bytes = 0;
    std::uint64_t bytes         = 0;
    // The image's first `shared_pages` pages are those of the file's record `shared_record`, and
    // the record leaves them out.
    std::uint32_t shared_record = 0;
    std::uint32_t shared_pages  = 0;
};
static_assert(sizeof(ContextImageRecordHeader) == 48);

// The prefix cache file: this header, the build identity it was written by, then `images`
// records, the hottest first.
struct ContextImageFileHeader {
    char magic[8]                = {'N', 'I', 'N', 'F', 'C', 'C', 'H', '3'};
    std::uint32_t images         = 0;
    std::uint32_t identity_bytes = 0;
};
static_assert(sizeof(ContextImageFileHeader) == 16);

// The store's options for a family's cache on `device`, which outlives the store: the disk tier,
// when --disk-kv-path names one, in the directory of `profile` beneath it, and the executor's
// `stable_bytes`, which are none without --host-cache-sharing.
[[nodiscard]] inline ContextImageStoreOptions
context_image_store_options(const ContextCacheOptions& cache, std::uint64_t host_budget,
                            std::uint64_t host_reserve, const std::string& profile,
                            const DeviceContext& device, const DiagnosticObserver& diagnostics,
                            std::function<std::uint64_t(std::uint32_t)> stable_bytes) {
    ContextImageStoreOptions out;
    if (cache.host_limits) { out.image_limit = cache.host_limits->images; }
    out.rolling_retention = cache.rolling_retention;
    out.recency_eviction = cache.recency_eviction;
    out.value_aware_demote = cache.value_aware_demote;
    out.release_diverged_checkpoints = cache.release_diverged_checkpoints;
    out.endpoint_anchors = cache.endpoint_anchors;
    out.progress_tokens = cache.progress_anchor_tokens.value_or(0U);
    out.message_spacing = cache.long_anchor_min_spacing_tokens;
    out.history_limit = cache.max_long_anchors_per_continuation;
    out.host_budget  = host_budget;
    out.host_reserve = host_reserve;
    out.stable_bytes = std::move(stable_bytes);
    out.pinnable     = [held = &device] { return pinnable_host_memory_bytes(*held); };
    out.copy_refused = [diagnostics](std::uint64_t budget) {
        publish_diagnostic(
            diagnostics, DiagnosticLevel::Warning,
            "context cache: the driver had no memory for the copy of a prefix, which "
            "the cache drops; the cache unpins what it does not use and keeps at "
            "most %.0f MiB of host memory. A smaller --host-cache-mib or "
            "--expert-cache-mib leaves room",
            double(budget) / 1048576);
    };
    if (!cache.disk_kv_path.empty()) {
        out.disk_dir     = cache.disk_kv_path / profile;
        out.disk_budget  = cache.disk_kv_capacity_bytes != 0 ? cache.disk_kv_capacity_bytes
                                                             : (std::uint64_t(64) << 30);
        out.disk_restore = cache.disk_kv_restore;
        out.disk_write   = cache.disk_kv_write;
    }
    return out;
}

// A family's image profile: the family, its artifact, the KV storage and the image's size at
// positions 0 and 1 (which differ wherever the cache's rows, the rings or a drafter's state do),
// then `extra` (a drafter artifact, whatever else gives the state its meaning). `blocks`: images
// start with whole blocks (--host-cache-sharing).
template <class ArtifactId>
[[nodiscard]] std::string context_image_profile(std::string_view family, const ArtifactId& id,
                                                KvCacheStorage kv, KvTransforms transforms,
                                                std::uint64_t bytes_at_0,
                                                std::uint64_t bytes_at_1, std::string_view extra,
                                                bool blocks) {
    std::string out(family);
    out += blocks ? "-image3-blocks-" : "-image3-";
    for (const auto b : id) {
        char hex[3];
        std::snprintf(hex, sizeof(hex), "%02x", static_cast<unsigned>(b));
        out += hex;
    }
    out += "-kv" + std::to_string(static_cast<int>(kv)) + "-" + std::to_string(bytes_at_0) + "-" +
           std::to_string(bytes_at_1 - bytes_at_0);
    // Transforms preserve plane sizes but change the interpretation of their bytes.
    if (transforms.hadamard) { out += "-h" + std::to_string(transforms.hadamard); }
    if (transforms.keys()) { out += "-kc32"; }
    if (transforms.values()) { out += "-vc64"; }
    out += extra;
    return out;
}

// The identity of a state that a loop adapter computed without LoopCD-Hidden: that of its LoRA
// scales, `lora`, told apart from the state computed with it.
[[nodiscard]] constexpr ContextImageIdentity without_loop_cd(ContextImageIdentity lora) {
    return {lora[0] ^ 0x9E3779B97F4A7C15ULL, lora[1] ^ 0xC2B2AE3D27D4EB4FULL};
}

// The codec of an image that keeps the n-gram history before its next token (`history`: ids and how
// many of them count), which an Engram table's rows are hashed from; then whether it ran without
// LoopCD-Hidden (`loop_cd_off`), where a loop adapter can, and the cache identity of its LoRA
// scales (`lora`), unless every scale was zero.
template <class Image>
struct HistoryImageHeader {
    static constexpr bool kLoopCd = requires(const Image& image) { image.loop_cd_off; };
    static constexpr bool kLora   = requires(const Image& image) { image.lora; };
    static constexpr std::size_t kFields = sizeof(Image::history) + (kLoopCd ? 1 : 0);

    static void write(const Image& image, std::vector<std::byte>& extra) {
        static_assert(std::is_trivially_copyable_v<decltype(image.history)>);
        extra.resize(kFields);
        std::memcpy(extra.data(), &image.history, sizeof(image.history));
        if constexpr (kLoopCd) { extra.back() = std::byte{std::uint8_t(image.loop_cd_off)}; }
        if constexpr (kLora) {
            if (image.lora != ContextImageIdentity{}) {
                extra.resize(kFields + sizeof(image.lora));
                std::memcpy(extra.data() + kFields, image.lora.data(), sizeof(image.lora));
            }
        }
    }

    static bool read(std::span<const std::byte> extra, Image& image) {
        if constexpr (kLora) {
            image.lora = {};
            if (extra.size() == kFields + sizeof(image.lora)) {
                std::memcpy(image.lora.data(), extra.data() + kFields, sizeof(image.lora));
                extra = extra.first(kFields);
            }
        }
        if (extra.size() != kFields) { return false; }
        if constexpr (kLoopCd) {
            if (std::to_integer<unsigned>(extra.back()) > 1) { return false; }
            image.loop_cd_off = std::to_integer<unsigned>(extra.back()) == 1;
        }
        std::memcpy(&image.history, extra.data(), sizeof(image.history));
        return image.history.count <= std::size(image.history.ids);
    }

    static ContextImageIdentity identity(const Image& image) {
        ContextImageIdentity out{};
        if constexpr (kLora) { out = image.lora; }
        if constexpr (kLoopCd) {
            if (image.loop_cd_off) { out = without_loop_cd(out); }
        }
        return out;
    }
};

template <class Header, class Codec = PositionOnlyImageHeader>
class ContextImageStore {
public:
    static constexpr std::size_t kPageBytes = std::size_t(8) << 20;

    // A pinned host page, which goes back to the free pages with the last image that holds it.
    using Page = std::shared_ptr<std::byte>;

    // A branch holds one vote per checkpoint it extends. Successive images on that branch
    // share the vote. The last image or live sequence releases it. Votes own no cache pages.
    struct Vote;
    struct Anchor {
        explicit Anchor(std::uint32_t at) : position(at) {}
        std::uint32_t position;
        std::vector<std::weak_ptr<Vote>> branches;
        std::uint64_t last_child = 0;
    };
    struct Vote {
        std::weak_ptr<Anchor> anchor;
        std::uint64_t used = 0;
    };
    using Votes = std::vector<std::shared_ptr<Vote>>;

    struct Lineage {
        std::vector<std::weak_ptr<std::byte>> pages;
        Votes votes;
        prefix_cache::ReuseHeat rolling;
        std::uint32_t rolling_from = 0;
        std::uint64_t rolling_window = 1;
    };

    // The codec's identity of an image's state (ContextImageIdentity), or none.
    [[nodiscard]] static ContextImageIdentity identity_of(const Header& header) {
        if constexpr (requires { Codec::identity(header); }) {
            return Codec::identity(header);
        } else {
            return {};
        }
    }

    ContextImageStore()                                    = default;
    ContextImageStore(const ContextImageStore&)            = delete;
    ContextImageStore& operator=(const ContextImageStore&) = delete;

    ~ContextImageStore() {
        if (writer_) {
            {
                std::lock_guard lock(writer_->mutex);
                writer_->stop = true;
            }
            writer_->changed.notify_all();
            writer_->thread.join();
        }
        if (!behind_) { return; }
        {
            std::lock_guard lock(behind_->mutex);
            behind_->stop = true;
        }
        behind_->changed.notify_all();
        behind_->thread.join();
    }

    // An image's file on its way to the disk tier. The writer's thread reads the image's pages, so
    // the image keeps them until the write is over (finish_write).
    struct FileWrite {
        std::vector<std::uint8_t> fields; // the record up to the image's bytes
        std::vector<const std::byte*> pages;
        std::filesystem::path path;
        std::uint64_t bytes = 0; // the image's
        std::uint64_t size  = 0; // the record's, part of disk_used_ from the start
        std::atomic<std::uint64_t> done{0};
        std::atomic<bool> cancelled{false};
        // The writer's thread's alone.
        std::ofstream out;
        double spent = 0; // seconds
        // Under Writer::mutex.
        bool begun   = false;
        bool over    = false;
        bool written = false;
    };

    struct Image {
        std::vector<TokenId> tokens;
        std::vector<ContextMediaMark> media;
        Header header{};
        PrefixReusePath path = PrefixReusePath::PrivateEndpoint;
        std::vector<Page> pages;    // empty while only on disk
        // References to the exact stable bytes written to this file, never to a token match.
        std::vector<std::weak_ptr<std::byte>> spilled_prefix;
        std::filesystem::path file; // empty unless on disk
        std::shared_ptr<FileWrite> write; // while its file is being written
        std::uint64_t bytes     = 0;
        std::uint64_t last_used = 0;
        prefix_cache::ReuseHeat reuse;
        prefix_cache::SessionTarget session;
        std::uint64_t publisher = 0; // request that saved this image, never persisted
        std::shared_ptr<Anchor> anchor;
        Votes ancestors;
    };

    // `profile` names what an image's bytes mean; `image_bytes` is the executor's image size at a
    // position; `sync` waits for the copies the executor queued into or out of the pages, before
    // the host reads or writes them.
    void configure(const ContextImageStoreOptions& options, std::string profile,
                   std::function<std::uint64_t(std::uint32_t)> image_bytes,
                   std::function<void()> sync) {
        rolling_ = options.rolling_retention;
        recency_ = options.recency_eviction;
        rebuild_ = options.value_aware_demote;
        release_diverged_ = options.release_diverged_checkpoints;
        endpoint_anchors_ = options.endpoint_anchors;
        progress_ = options.progress_tokens;
        message_spacing_ = options.message_spacing;
        history_limit_ = options.history_limit;
        image_limit_ = options.image_limit;
        host_budget_ = image_limit_ == 0U ? 0U : options.host_budget / kPageBytes * kPageBytes;
        host_reserve_ = std::min(options.host_reserve / kPageBytes * kPageBytes, host_budget_);
        pinnable_     = options.pinnable;
        profile_      = std::move(profile);
        image_bytes_  = std::move(image_bytes);
        sync_         = std::move(sync);
        copy_refused_ = options.copy_refused;
        stable_bytes_ = options.stable_bytes;
        if (host_budget_ == 0 || options.disk_dir.empty()) { return; }
        disk_dir_     = options.disk_dir;
        disk_budget_  = options.disk_budget;
        disk_restore_ = options.disk_restore;
        disk_write_   = options.disk_write;
        if (disk_write_) { std::filesystem::create_directories(disk_dir_); }
        if (disk_restore_) { scan_disk(); }
    }

    [[nodiscard]] bool enabled() const noexcept { return host_budget_ != 0; }
    // The scheduler worker owns these samples. Submission threads only collect candidate
    // boundaries. A queued copy is asynchronous, so timing its host call would overstate
    // bandwidth. Use the startup transfer probe, then learn prefill from finished prompts.
    void set_transfer_rates(const DeviceRates& rates) { cost_.set_transfer_rates(rates); }

    // Exclude restores, scoring, media and batches. Short tails include fixed
    // handoff overhead and are a poor estimate for a full prompt step.
    template <class Request>
    void observe_prefill(const Request& r, std::uint32_t rows, std::uint32_t chunk,
                         std::uint64_t clock) {
        const auto n = r.prompt_tokens.size();
        if (enabled() && r.solo_since && clock == r.solo_since && rows == 1 && r.reusable &&
            !r.reused && !r.branches && !r.scores_prompt && r.media.empty() && n >= chunk) {
            cost_.observe_prefill(static_cast<std::uint32_t>(n),
                std::chrono::duration<double>(r.prefill_end - r.prefill_start).count());
        }
    }

    [[nodiscard]] bool pays(std::uint32_t at, std::uint32_t from,
                            bool common_checkpoint = false) const {
        if (!enabled() || at <= from) { return false; }
        const auto bytes = image_bytes_(at);
        if (page_rounded(bytes) > host_budget_) { return false; }
        // A live sibling already needs the common checkpoint. A later one replaces its
        // read and writes only the private state and pages beyond the shared prefix.
        // For a speculative cut, from alone does not guarantee a retained ancestor.
        if (common_checkpoint && from) {
            const auto stable = std::min(stable_pages(from), stable_pages(at)) * kPageBytes;
            return cost_.pays(at, from, bytes, stable, image_bytes_(from));
        }
        return cost_.pays(at, from, bytes);
    }

    // A resumed request can take the same incremental path as two live siblings.
    // A matching depth alone is insufficient: the parent may have been evicted
    // or the lane may have rewound and overwritten some of its stable rows.
    [[nodiscard]] bool pays_after_resume(std::uint32_t at, std::uint32_t from,
                                         const Lineage* lineage) const {
        return savings_after_resume(at, from, lineage) > 0;
    }

    [[nodiscard]] double savings_after_resume(std::uint32_t at, std::uint32_t from,
                                              const Lineage* lineage) const {
        if (!enabled() || at <= from) { return 0; }
        const auto bytes = image_bytes_(at);
        if (page_rounded(bytes) > host_budget_) { return 0; }
        const bool retained = lineage && from && std::any_of(lineage->votes.begin(), lineage->votes.end(),
            [from](const auto& vote) {
                const auto anchor = vote->anchor.lock();
                return anchor && anchor->position == from;
            });
        if (!retained) { return cost_.savings(at, from, bytes); }
        const auto limit = std::min({stable_pages(at), stable_pages(from), lineage->pages.size()});
        std::size_t shared = 0;
        while (shared < limit && !lineage->pages[shared].expired()) { ++shared; }
        return cost_.savings(at, from, bytes, shared * kPageBytes, image_bytes_(from));
    }

    void filter_candidates(std::vector<std::uint32_t>& cuts, std::uint32_t reused,
                           const Lineage* lineage) const {
        auto from = reused;
        std::erase_if(cuts, [&](std::uint32_t cut) {
            if (!pays_after_resume(cut, from, from == reused ? lineage : nullptr)) { return true; }
            from = cut;
            return false;
        });
    }

    // A request admitted before a new image arrived can now have a longer match.
    // Looking up or evicting an image cannot improve that match.
    [[nodiscard]] std::uint64_t publication() const noexcept { return publication_; }

    // Before extending a live prefix, keep the state that the next suffix will overwrite.
    // The chosen image, if any, already owns this state. A disposable endpoint belongs to
    // this request alone, but its prompt checkpoint can still serve another continuation.
    [[nodiscard]] bool keep_branch_base(std::uint32_t resumed, std::uint32_t stored,
                                        bool disposable, bool at_anchor) const {
        return enabled() && resumed > stored && (at_anchor || (endpoint_anchors_ && !disposable));
    }

    // An unequal media identity ends the common prefix at its first token,
    // even if all placeholder tokens compare equal. Either stream may end
    // inside the media unit. No cut may include part of a media embedding.
    [[nodiscard]] static std::uint32_t common_prefix(
        std::span<const TokenId> held, std::span<const ContextMediaMark> old_media,
        std::span<const TokenId> prompt, std::span<const ContextMediaMark> media, bool whole) {
        if (held.empty() || prompt.empty()) { return 0; }
        const auto limit = std::min(held.size(), prompt.size() - (whole ? 0U : 1U));
        const auto end = std::mismatch(held.begin(), held.begin() + limit, prompt.begin()).first;
        return media_prefix(static_cast<std::uint32_t>(end - held.begin()), old_media, media);
    }

    static std::uint32_t media_prefix(std::uint32_t at, std::span<const ContextMediaMark> old_media,
                                      std::span<const ContextMediaMark> media) {
        for (std::size_t i = 0; i < old_media.size() || i < media.size(); ++i) {
            const auto left = i < old_media.size() ? old_media[i].begin : at;
            const auto right = i < media.size() ? media[i].begin : at;
            const auto begin = std::min(left, right);
            if (begin >= at) { break; }
            if (left != right || old_media[i] != media[i] || at - begin < old_media[i].count) {
                return begin;
            }
        }
        return at;
    }

    void clear_history() noexcept {
        branches_.clear();
        sessions_ = {};
    }

    void admitted() noexcept { sessions_.admitted(); }

    void publish_session(std::string_view key, std::uint64_t order,
                         prefix_cache::SessionTarget& target, bool retained = true,
                         std::span<const TokenId> tokens = {},
                         std::span<const std::uint64_t> hashes = {},
                         std::uint32_t prompt = 0, std::uint64_t trailing_extra = 0) noexcept {
        try {
            if (!release_diverged_ || !retained || tokens.empty()) {
                sessions_.publish(key, order, retained ? &target : nullptr);
                return;
            }
            // Only the generated suffix can extend past the prepared block index.
            const auto fingerprint = [&](std::uint32_t at) {
                namespace pc = prefix_cache;
                const auto n = std::min<std::size_t>(at / pc::kBlockTokens, hashes.size());
                auto hash = n ? hashes[n - 1] : pc::kRootLookupHash;
                auto tail = tokens.subspan(n * pc::kBlockTokens, at - n * pc::kBlockTokens);
                while (tail.size() >= pc::kBlockTokens) {
                    hash = pc::block_lookup_hash(hash, tail.first(pc::kBlockTokens), trailing_extra);
                    tail = tail.subspan(pc::kBlockTokens);
                }
                return pc::block_lookup_hash(hash, tail, 0);
            };
            const auto at = static_cast<std::uint32_t>(tokens.size());
            sessions_.publish_edit(key, order, &target, std::min(prompt, at), at, fingerprint);
        } catch (const std::bad_alloc&) {
            // A completed request does not depend on retaining its key.
        }
    }

    template<class Slot>
    [[nodiscard]] bool colder_slot(const Slot& a, const Slot& b, std::size_t slots) const {
        const bool old_a = sessions_.diverged(a.session, slots);
        const bool old_b = sessions_.diverged(b.session, slots);
        if (old_a != old_b) {
            // An edit reduces priority under pressure only. An unused slot
            // can still accept this request without destroying any state.
            const auto empty = [](const Slot& s) { return s.fed.empty() && s.anchor.empty(); };
            return old_a ? !empty(b) : empty(a);
        }
        if (recency_) { return a.last_used < b.last_used; }
        const bool left = sessions_.live(a.session, slots), right = sessions_.live(b.session, slots);
        if (left != right) { return !left; }
        if (rebuild_) {
            const auto frontier = [](const Slot& s) {
                return s.disposable ? s.anchor.size() : std::max(s.fed.size(), s.anchor.size());
            };
            if (frontier(a) != frontier(b)) { return frontier(a) < frontier(b); }
        }
        return a.last_used < b.last_used;
    }

    // Visit media in order. Reuse the frontend index for full blocks and
    // include any media inside the partial block in the prediction.
    [[nodiscard]] std::uint32_t remember_departure(
        std::span<const TokenId> tokens, std::span<const std::uint64_t> hashes,
        std::span<const ContextMediaMark> media, ContextImageIdentity identity, std::uint32_t observed, std::uint32_t from,
        std::uint32_t end, std::uint32_t minimum, std::uint32_t grid,
        std::span<const std::uint32_t> kept, const Lineage& lineage,
        const prefix_cache::PrefixGrid& proposals = {}) {
        namespace pc = prefix_cache;
        if (!enabled() || from >= end || end > tokens.size()) { return observed; }
        std::uint64_t extra = pc::block_lookup_hash(identity[0], {}, identity[1]);
        std::size_t item = 0;
        const auto key = [&](std::uint32_t at) {
            while (item < media.size() && media[item].begin < at) {
                const auto& m = media[item++];
                extra = pc::block_lookup_hash(extra, {}, m.key);
                extra = pc::block_lookup_hash(extra, {}, (std::uint64_t{m.begin} << 32) | m.count);
            }
            return pc::prefix_lookup_hash(tokens, hashes, at, extra);
        };
        const auto value = [&](std::uint32_t at, double votes) -> pc::BranchHistory::Candidate {
            const auto cut = predicted_departure(at, from, end, minimum, grid, media, kept);
            if (!cut) { return {}; }
            return {at, savings_after_resume(cut, from, &lineage) * votes};
        };
        const auto predicted = branches_.predict(observed, from, end, key, value, proposals);
        return predicted ? predicted : observed;
    }

    // Two known peers can share right up to their first difference. A fixed
    // grid is a constraint of the executor, even for known peers.
    [[nodiscard]] static std::uint32_t departure_point(
        std::uint32_t matched, std::uint32_t from, std::uint32_t end, std::uint32_t minimum,
        std::uint32_t grid, std::span<const ContextMediaMark> media,
        std::span<const std::uint32_t> kept) {
        for (const auto& mark : media) {
            if (mark.begin < matched && matched - mark.begin < mark.count) { matched = mark.begin; }
        }
        const auto at = prefix_cache::branch_frontier(matched, from, MessageCheckpoint::kSeparation, grid);
        if (!at || at < minimum || at >= end) { return 0; }
        for (const auto& mark : media) {
            if (mark.begin < at && at - mark.begin < mark.count) { return 0; }
        }
        for (const auto other : kept) {
            if (std::max(at, other) - std::min(at, other) < MessageCheckpoint::kSeparation) { return 0; }
        }
        return at;
    }

    // Two past prompts may agree on part of the word or number the next
    // request edits. Keep the last message grain before that difference.
    // If it would add no useful checkpoint, try the exact match instead.
    [[nodiscard]] static std::uint32_t predicted_departure(
        std::uint32_t matched, std::uint32_t from, std::uint32_t end, std::uint32_t minimum,
        std::uint32_t grid, std::span<const ContextMediaMark> media,
        std::span<const std::uint32_t> kept) {
        if (!grid && matched < end) {
            const auto prior = matched - matched % MessageCheckpoint::kGrain;
            const auto at = departure_point(prior, from, end, minimum, 0, media, kept);
            if (at) { return at; }
        }
        return departure_point(matched, from, end, minimum, grid, media, kept);
    }

    // A peer may already have the desired cut. Add it only to the missing
    // side, and price the extra work above any common checkpoint.
    template <class Request, class Pays>
    static void plan_peer(Request& r, Request& peer, std::uint32_t matched,
                          std::uint32_t minimum, std::uint32_t grid, Pays pays) {
        auto from = std::max(r.prefilled, peer.prefilled);
        for (const auto cut : r.shared_at) {
            if (cut > matched) { break; }
            if (cut > from && std::binary_search(peer.shared_at.begin(), peer.shared_at.end(), cut)) {
                from = cut;
            }
        }
        const auto at = departure_point(matched, from, std::min(r.anchor_at, peer.anchor_at),
                                        minimum, grid, r.media, {});
        if (!at || !pays(at, from)) { return; }
        for (const auto* q : {&r, &peer}) {
            for (const auto cut : q->shared_at) {
                if (cut != at && std::max(cut, at) - std::min(cut, at) <
                                     MessageCheckpoint::kSeparation) { return; }
            }
        }
        for (auto* q : {&r, &peer}) {
            auto& cuts = q->shared_at;
            const auto where = std::lower_bound(cuts.begin(), cuts.end(), at);
            if (where == cuts.end() || *where != at) { cuts.insert(where, at); }
        }
    }

    // Explicit spacing replaces the single automatic last-message point.
    // Only the shared grid can then spend the message budget.
    [[nodiscard]] bool automatic_message_checkpoint() const {
        return history_limit_ != 0U && !message_spacing_;
    }

    // A prompt call can span many chunks, and a tail executor may omit rows unless
    // it knows its next checkpoint in advance. Choose existing chunk ends before the
    // first call. For offloaded experts stay on whole steps to avoid extra transfers.
    // Charge each additional private state against the space left by the full image.
    void plan_branch_steps(std::uint32_t from, std::uint32_t end, std::uint32_t step,
                           std::vector<std::uint32_t>& planned,
                           std::span<const ContextMediaMark> media,
                           std::uint32_t fixed_chunk = 0,
                           std::span<const prefix_cache::TapHint> hints = {},
                           std::uint32_t prompt_tokens = 0, bool message_reserved = false) const {
        if (!enabled() || !step || from >= end) { return; }
        // The last message checkpoint can move when another request publishes
        // a better resume point. Reserve its place across that replan.
        auto remaining = history_limit_.value_or(UINT32_MAX);
        if (remaining <= message_reserved) { return; }
        remaining -= message_reserved;
        if (progress_ || (message_spacing_ && !hints.empty())) {
            const auto prior_count = planned.size();
            // Reserve the endpoint first. Account for the private bytes of
            // each additional image. Some executors cannot share any pages.
            const auto whole = page_rounded(image_bytes_(end));
            auto left = host_budget_ - std::min(host_budget_, whole);
            const auto offer = [&](std::uint32_t at) {
                if (at <= from || at >= end) { return true; }
                if (!remaining || !left) { return false; }
                if ((fixed_chunk && at % fixed_chunk) || end - at < MessageCheckpoint::kSeparation ||
                    media_prefix(at, media, media) != at) { return true; }
                const auto next = std::lower_bound(planned.begin(), planned.end(), at);
                const auto prior = next == planned.begin() ? from : std::max(from, *(next - 1));
                if (at - prior < MessageCheckpoint::kSeparation ||
                    (next != planned.end() && *next - at < MessageCheckpoint::kSeparation)) {
                    return true;
                }
                const auto extra = page_rounded(image_bytes_(at)) - stable_pages(at) * kPageBytes;
                if (extra <= left && pays(at, prior)) {
                    left -= extra;
                    planned.insert(next, at);
                    --remaining;
                }
                return true;
            };
            if (message_spacing_) {
                const auto count = history_limit_.value_or(ContextCacheOptions::kDefaultLongAnchors);
                prefix_cache::message_points(hints, prompt_tokens, *message_spacing_, count, offer);
            }
            prefix_cache::progress_points(from, end, progress_, offer);
            // A single large message can have no usable earlier boundary.
            // Keep the normal chunk checkpoints when no interval took its place.
            if (progress_ || planned.size() != prior_count) { return; }
        }
        if (!stable_bytes_) { return; }
        const auto length = std::uint64_t{end - from};
        const auto stride = std::max<std::uint64_t>({4096, step, (length + 7) / 8});
        if (stride >= length) { return; }
        const auto whole = page_rounded(image_bytes_(end));
        if (whole >= host_budget_) { return; }
        auto left = host_budget_ - whole;
        const auto gap = std::min(step, 2048U);
        for (auto target = from + stride; remaining && target < end; target += stride) {
            const auto at = MessageCheckpoint::on_steps(static_cast<std::uint32_t>(target),
                                                        planned, media, step, from);
            if (!at || end - at < gap) { continue; }
            const auto next = std::lower_bound(planned.begin(), planned.end(), at);
            if ((next != planned.end() && *next - at < gap) ||
                (next != planned.begin() && at - *(next - 1) < gap)) {
                continue;
            }
            const auto shared = stable_pages(at) * kPageBytes;
            if (!shared) { continue; }
            const auto extra = page_rounded(image_bytes_(at)) - shared;
            const auto prior = next == planned.begin() ? from : std::max(from, *(next - 1));
            if (extra > left || !pays(at, prior)) { continue; }
            left -= extra;
            planned.insert(next, at);
            --remaining;
        }
    }

    // Only an untouched suffix can wait. A peer can have passed the first checkpoint
    // and still be computing a longer shared one. Both prompts have sorted frontiers.
    template <class Request>
    [[nodiscard]] bool waiting_for_prefix(const Request& r, const Request& peer) const {
        if (!enabled() || r.prefilled != r.reused) { return false; }
        const auto after = std::max(r.prefilled, peer.prefilled);
        for (const auto cut : r.shared_at) {
            if (cut > after && std::binary_search(peer.shared_at.begin(), peer.shared_at.end(), cut)) {
                return common_prefix(std::span<const TokenId>(r.prompt_tokens).first(cut), r.media,
                                     peer.prompt_tokens, peer.media, true) == cut;
            }
        }
        return false;
    }

    [[nodiscard]] std::uint64_t host_budget() const noexcept { return host_budget_; }
    [[nodiscard]] std::uint64_t host_used() const noexcept { return host_used_; }

    // The copies of images the driver refused so far.
    [[nodiscard]] std::uint64_t copies_refused() const noexcept { return copies_refused_; }
    // The pinned pages: those the images hold and the free ones.
    [[nodiscard]] std::uint64_t host_pinned() const noexcept {
        return std::uint64_t(free_pages_.size()) * kPageBytes + host_used_;
    }
    [[nodiscard]] std::uint64_t disk_used() const noexcept { return disk_used_; }
    [[nodiscard]] const std::string& profile() const noexcept { return profile_; }
    [[nodiscard]] const std::vector<Image>& images() const noexcept { return images_; }

    [[nodiscard]] static std::uint64_t page_rounded(std::uint64_t bytes) noexcept {
        return (bytes + kPageBytes - 1) / kPageBytes * kPageBytes;
    }

    // Pins the reserve now, in parts of up to kReservePartPages pages (pin_within_room: Windows
    // and WSL2 charge page-locked memory to every GPU's shared memory segment, about half of
    // Windows' memory), and keeps of the budget past the reserve only what shared GPU memory has
    // room for. Returns the budget's bytes that went: 0 when the reserve pinned whole and the rest
    // has room.
    std::uint64_t pin_reserve() {
        const std::uint64_t asked = host_budget_;
        while (host_reserve_ > host_pinned()) {
            const auto count = static_cast<std::size_t>(std::min<std::uint64_t>(
                kReservePartPages, (host_reserve_ - host_pinned()) / kPageBytes));
            if (!pin_within_room(count)) { break; }
        }
        const auto rest = static_cast<std::size_t>((host_budget_ - host_pinned()) / kPageBytes);
        if (const std::size_t room = pinnable_pages(rest); room < rest) {
            host_budget_ = host_pinned() + room * kPageBytes;
        }
        return asked - host_budget_;
    }

    // The part of a budget that a start pins: the pages of two images of a whole context (`image`
    // bytes each: where a prompt's turn closed and where its sequence ended, what a new request
    // stores first), within a quarter of the budget.
    [[nodiscard]] static std::uint64_t start_reserve(std::uint64_t budget, std::uint64_t image) {
        return std::min<std::uint64_t>(budget / 4, 2 * page_rounded(image));
    }

    // Raises the reserve to two such images for each of `sequences` running requests, each of
    // which can displace a turn's end and a sequence's, within the same quarter.
    void grow_for(std::size_t sequences, std::uint64_t image) {
        if (sequences > 1) {
            grow_reserve(
                std::min<std::uint64_t>(host_budget_ / 4, 2 * sequences * page_rounded(image)));
        }
    }

    // How long the worker is without work before it pins ahead.
    static constexpr auto kPinAheadGrace = std::chrono::milliseconds(50);

    // Idle chunks prepare for the largest set of live pages seen so far plus the reserve.
    // pin_ahead drains the refill thread before it recalculates how many pages to pin.
    [[nodiscard]] bool pins_ahead() const noexcept { return pages_ahead() != 0; }

    void pin_ahead() {
        drain_behind();
        (void)pin_within_room(pages_ahead());
    }

    // Pins pages back to the reserve as images take them, on a thread of the store's own, one
    // 8 MiB page at a time (`bind` makes the engine's device current there), so that an image
    // stored while requests run takes pinned pages instead of pinning its own while its request
    // waits. Registering a page holds the driver's lock for about 1 ms; faulting in the next page
    // between two registrations (about 5 ms on one thread) lets the engine's launches through,
    // where back-to-back registrations held them for up to 47 ms (RTX 3090). A refused page ends
    // pinning as pin_within_room does.
    void pin_behind(std::function<void()> bind) {
        if (behind_ || pinning_stopped_ || host_reserve_ == 0) { return; }
        behind_        = std::make_unique<Behind>();
        Behind& behind = *behind_;
        behind.thread  = std::thread([&behind, bind = std::move(bind)] { run_behind(behind, bind); });
        refill_behind();
    }

    // Raise the free-page target without making the engine wait for the extra pages.
    void grow_reserve(std::uint64_t bytes) {
        if (!behind_ || pinning_stopped_) { return; }
        const auto target = std::min(bytes / kPageBytes * kPageBytes, host_budget_);
        if (target <= host_reserve_) { return; }
        host_reserve_ = target;
        refill_behind();
    }

    // Waits for the pages asked of pin_behind()'s thread and takes them.
    void settle_pins() {
        if (!behind_) { return; }
        {
            std::unique_lock lock(behind_->mutex);
            behind_->changed.wait(lock, [&] { return behind_->wanted == 0 && !behind_->busy; });
        }
        adopt_behind();
    }

    // The image of exactly these tokens and media.
    [[nodiscard]] std::optional<std::size_t>
    index(std::span<const TokenId> tokens, std::span<const ContextMediaMark> media,
          const ContextImageIdentity& identity = {}) const {
        std::optional<std::size_t> found;
        tree_.match(images_, tokens, false, [&](std::size_t i, std::uint32_t at) {
            if (at == tokens.size() && std::ranges::equal(images_[i].media, media) &&
                identity_of(images_[i].header) == identity) {
                found = i;
            }
        });
        return found;
    }

    // Only complete checkpoints can resume. A longer token match can inform
    // the next cut even if its recurrent state cannot be rewound there.
    template <class Accept>
    [[nodiscard]] std::pair<std::size_t, std::uint32_t> best(
        std::span<const TokenId> prompt, std::span<const ContextMediaMark> media, bool whole,
        Accept accept, std::uint64_t publisher = 0) const {
        std::pair<std::size_t, std::uint32_t> out{0, 0};
        if (prompt.empty()) { return out; }
        const auto limit = prompt.size() - (whole ? 0U : 1U);
        tree_.match(images_, prompt.first(limit), false, [&](std::size_t i, std::uint32_t at) {
            const auto& image = images_[i];
            if (publisher && image.publisher != publisher) { return; }
            if (at <= out.second || !accept(image)) { return; }
            if (image.pages.empty() && (!disk_restore_ || page_rounded(image.bytes) > host_budget_)) {
                return;
            }
            if (media_prefix(at, image.media, media) == at) { out = {i, at}; }
        });
        return out;
    }

    template <class Accept>
    [[nodiscard]] std::uint32_t matched(std::span<const TokenId> prompt,
                                        std::span<const ContextMediaMark> media, bool whole,
                                        std::uint32_t most, Accept accept) const {
        if (prompt.empty()) { return most; }
        const auto limit = prompt.size() - (whole ? 0U : 1U);
        if (most >= limit) { return most; }
        tree_.match(images_, prompt.first(limit), true, [&](std::size_t i, std::uint32_t at) {
            if (at > most && accept(images_[i])) {
                most = std::max(most, media_prefix(at, images_[i].media, media));
            }
        });
        return most;
    }

    // Keep an already selected source through the outgoing slot's best-effort saves.
    // The guard follows the image across vector moves. It owns no KV pages.
    [[nodiscard]] std::shared_ptr<const Anchor> protect(std::size_t i) {
        Image& image = images_.at(i);
        if (!image.anchor) { image.anchor = std::make_shared<Anchor>(image.header.position); }
        return image.anchor;
    }

    // Leaves a sequence the pages its state still holds after it moved back to `position` and
    // wrote on from there.
    void trim(Lineage& lineage, std::uint32_t position) const {
        if (position < lineage.rolling_from) { lineage.rolling = {}; }
        lineage.pages.resize(std::min(lineage.pages.size(), stable_pages(position)));
        std::erase_if(lineage.votes, [position](const auto& vote) {
            const auto at = vote->anchor.lock();
            return !at || at->position > position;
        });
    }

    // A hit in a live sequence does not pass through load(). Only the
    // matched prefix can give demand to a strict extension. A rewind past
    // the previous hit discards it, even when the new branch grows longer.
    void continued(Lineage& lineage, std::uint32_t position,
                   const prefix_cache::SessionTarget& source, std::string_view key, std::size_t slots) {
        if (source && position) { source->edit_age = 0; }
        if (!rolling_ || !position) { return; }
        if (!sessions_.may_inherit(source, key, slots)) {
            lineage.rolling = {};
            return;
        }
        ++demand_;
        const auto weight = position < lineage.rolling_from ? 0.0 :
                            lineage.rolling.at(demand_, lineage.rolling_window);
        lineage.rolling = {weight + 1.0, demand_};
        lineage.rolling_from = position;
        lineage.rolling_window = turnover_bytes(image_bytes_(position));
    }

    // Keeps an image of the state at `position` of the sequence of `lineage`, unless the store
    // holds that prefix already or cannot make room. `save(pages, page_bytes, first)` copies the
    // image into its pages from page `first` on (those before it hold their bytes already) and
    // returns its header. Returns the bytes copied, or nothing, also when the driver refuses the
    // copy (HostCopyRefused).
    template <class Save>
    std::optional<std::uint64_t> put(std::vector<TokenId> tokens,
                                     std::vector<ContextMediaMark> media, PrefixReusePath path,
                                     std::uint32_t position, Lineage& lineage, Save&& save,
                                     ImageAdmission admission = ImageAdmission::BestEffort,
                                     const ContextImageIdentity& identity = {},
                                     const prefix_cache::SessionTarget& session = {},
                                     std::uint64_t publisher = 0) {
        if (!enabled()) { return std::nullopt; }
        if (const auto known = index(tokens, media, identity)) {
            sessions_.coalesce(images_[*known].session, session);
            return std::nullopt;
        }
        const std::uint64_t bytes = image_bytes_(position);
        if (page_rounded(bytes) > host_budget_) { return std::nullopt; }
        // Held from here on, so making room leaves them.
        const std::size_t stable = stable_pages(position);
        std::vector<Page> held;
        for (const auto& page : lineage.pages) {
            if (held.size() == stable) { break; }
            Page locked = page.lock();
            if (!locked) { break; }
            held.push_back(std::move(locked));
        }
        const std::size_t first          = held.size();
        const std::uint64_t shared_bytes = std::uint64_t(first) * kPageBytes;
        const std::uint64_t own_bytes    = page_rounded(bytes) - shared_bytes;
        ++demand_;
        // Rebase the fraction on the successor's image size without
        // renewing it. The parent can be the very image make_room evicts.
        const auto inherited = rolling_ && position > lineage.rolling_from
            ? lineage.rolling.at(demand_, lineage.rolling_window) : 0.0;
        const auto credit = prefix_cache::ReuseHeat{inherited, demand_};
        if (!make_room(own_bytes, admission, credit.hits(demand_, turnover_bytes(bytes)))) { return std::nullopt; }
        Image image;
        image.reuse = credit;
        image.session = session;
        image.publisher = publisher;
        image.tokens = std::move(tokens);
        image.media  = std::move(media);
        image.path   = path;
        image.bytes  = bytes;
        image.pages  = take_pages(bytes, std::move(held));
        if (image.pages.empty()) { return std::nullopt; }
        // Before this image's copies are queued, so that nothing waits for them. The next image is
        // taken to need as much room as this one did past the pages it shares.
        write_ahead(own_bytes, admission);
        const auto pages = addresses(image);
        try {
            image.header = save(std::span<std::byte* const>(pages), kPageBytes, first);
        } catch (const HostCopyRefused&) {
            if (sync_) { sync_(); }
            give_back(image);
            give_back_pinned();
            return std::nullopt;
        }
        if (stable > first) { follow(lineage, image, stable); }
        image.anchor = std::make_shared<Anchor>(position);
        std::shared_ptr<Anchor> parent;
        for (const auto& vote : lineage.votes) {
            if (auto at = vote->anchor.lock(); at && at->position < position) {
                image.ancestors.push_back(vote);
                if (!parent || parent->position < at->position) { parent = std::move(at); }
            }
        }
        lineage.votes.push_back(branch(image.anchor));
        image.last_used = ++clock_;
        // The next sibling can arrive after this first child has retired. In the host
        // pool break an LRU tie in favour of the immediate parent. A linear conversation
        // does not refresh the whole chain or count this publication as a cache hit.
        if (parent) { parent->last_child = ++clock_; }
        images_.push_back(std::move(image));
        ++publication_;
        return bytes - shared_bytes;
    }

    // Copies the image of `tokens` and `media` back through `load(header, pages, page_bytes, first)`,
    // reading it from its file first when it is only on disk; the sequence of `lineage`, which it
    // is loaded into, holds its stable pages then. Returns the bytes past that shared part, or
    // nothing when the store no longer holds it. When the driver refuses the copy (HostCopyRefused), the image leaves the
    // host pages (for its file, with a disk tier), the sequence holds nothing of use and the
    // request error says to try again.
    template <class Load>
    std::optional<std::uint64_t> load(std::span<const TokenId> tokens,
                                      std::span<const ContextMediaMark> media, Lineage& lineage,
                                      Load&& load, const ContextImageIdentity& identity = {},
                                      std::string_view session_key = {}) {
        auto at = index(tokens, media, identity);
        if (!at) { return std::nullopt; }
        if (images_[*at].pages.empty()) {
            const auto guard = protect(*at);
            const auto added = read_file(*at);
            if (!added) { return std::nullopt; }
            write_ahead(*added, ImageAdmission::Required);
            at = index(tokens, media, identity);
        }
        Image& image     = images_[*at];
        const auto pages = addresses(image);
        // The executor clipped the lineage to its lowest position since the last save.
        // Only identical, still-owned pages prove byte identity. A disk reload, a reused
        // allocation or a matching token path alone cannot establish residency.
        const auto limit = std::min(lineage.pages.size(), stable_pages(image.header.position));
        std::size_t first = 0;
        while (first < limit && lineage.pages[first].lock() == image.pages[first]) { ++first; }
        lineage = {};
        try {
            load(static_cast<const Header&>(image.header), std::span<std::byte* const>(pages),
                 kPageBytes, first);
        } catch (const HostCopyRefused& refused) {
            if (sync_) { sync_(); }
            evict({*at});
            give_back_pinned();
            throw RequestError(RequestErrorKind::Unavailable,
                               std::string("the prompt's stored prefix could not return to the "
                                           "GPU, send the request again: ") +
                                   refused.what());
        }
        ++demand_;
        follow(lineage, image, stable_pages(image.header.position));
        if (!image.anchor) { image.anchor = std::make_shared<Anchor>(image.header.position); }
        // Resuming a descendant continues the same branch of each ancestor. Only this
        // image gains another child. Repeated reads of one leaf must not manufacture
        // siblings at every level of the tree.
        for (const auto& vote : image.ancestors) {
            if (!vote->anchor.expired()) {
                vote->used = demand_;
                lineage.votes.push_back(vote);
            }
        }
        lineage.votes.push_back(branch(image.anchor));
        if (image.session) { image.session->edit_age = 0; }
        image.reuse.restored(demand_, turnover(image));
        if (rolling_ && sessions_.may_inherit(image.session, session_key, turnover(image))) {
            lineage.rolling = image.reuse;
            lineage.rolling_from = image.header.position;
            lineage.rolling_window = turnover(image);
        }
        image.last_used = ++clock_;
        return image.bytes - first * kPageBytes;
    }

    // Drops the images `drop(image)` names, and their files where the tier is written.
    template <class Drop>
    void drop_if(Drop&& drop) {
        for (std::size_t i = images_.size(); i-- > 0;) {
            Image& image = images_[i];
            if (!drop(static_cast<const Image&>(image))) { continue; }
            finish_write(image, Clock::now());
            remove_file(image);
            give_back(image);
            tree_.clear();
            images_.erase(images_.begin() + static_cast<std::ptrdiff_t>(i));
        }
    }

    [[nodiscard]] bool writes_to_disk() const noexcept { return disk_write_; }

    // Waits for the files being written.
    void settle_writes() {
        for (Image& image : images_) { finish_write(image); }
    }

    struct Spill {
        std::uint32_t written = 0, limited = 0, failed = 0;
        std::uint64_t bytes = 0;
    };

    // A clean stop writes host-only images, coldest first so the disk budget keeps the hottest.
    // Count only new writes here. Files written ahead are already in disk_used().
    Spill spill_to_disk() {
        Spill result;
        if (!disk_write_) { return result; }
        settle_writes();
        std::vector<std::size_t> order;
        for (std::size_t i = 0; i < images_.size(); ++i) {
            if (!images_[i].pages.empty() && images_[i].file.empty()) { order.push_back(i); }
        }
        std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
            return colder(images_[b], images_[a]);
        });
        std::uint64_t apart = 0;
        const auto past     = std::ranges::find_if(order, [&](std::size_t i) {
            apart += page_rounded(images_[i].bytes);
            return apart > host_budget_;
        });
        // Each file needs a full copy of any shared pages. Keep as many images as the host
        // budget would hold apart.
        result.limited = static_cast<std::uint32_t>(order.end() - past);
        order.erase(past, order.end());
        std::ranges::reverse(order);
        if (sync_) { sync_(); }
        for (const std::size_t i : order) {
            const auto start = begin_write(images_[i], order);
            if (start == WriteStart::Limited) {
                ++result.limited;
            } else if (start == WriteStart::Failed || !finish_write(images_[i])) {
                ++result.failed;
            } else {
                ++result.written;
                result.bytes += record_bytes(images_[i]);
            }
        }
        return result;
    }

    // ---- Records: session slot files and the prefix cache file ---------------------------------

    // The image of `tokens` and `media` as one record (a session slot's file), its bytes in the
    // host pages that hold them. The pages stay the record's until it is gone; a later make_room
    // or take_pages on the worker takes them back (collect_lent), so the record may go on any
    // thread.
    SnapshotBytes record(std::span<const TokenId> tokens, std::span<const ContextMediaMark> media,
                         const ContextImageIdentity& identity = {}) {
        auto at = index(tokens, media, identity);
        if (!at) { throw std::invalid_argument("the host cache cannot hold the session"); }
        const auto guard = protect(*at);
        if (images_[*at].pages.empty() && !read_file(*at)) {
            throw std::invalid_argument("the session's image file is unreadable");
        }
        if (sync_) { sync_(); }
        const Image& image = images_[*at];
        SnapshotBytes out;
        out.append(record_fields(image));
        const auto& held =
            lent_.emplace_back(std::make_shared<const std::vector<Page>>(image.pages));
        for (std::uint64_t at_byte = 0; at_byte < image.bytes; at_byte += kPageBytes) {
            const std::byte* page = (*held)[at_byte / kPageBytes].get();
            out.append({held, reinterpret_cast<const std::uint8_t*>(page)},
                       static_cast<std::size_t>(
                           std::min<std::uint64_t>(kPageBytes, image.bytes - at_byte)));
        }
        return out;
    }

    // Adopts the records of a session slot's file into host pages, each the most recently used
    // image as it comes, replacing an image of the same prefix; returns the last one's index. A
    // record of another profile, or not a record, throws std::invalid_argument.
    std::size_t adopt(std::span<const std::uint8_t> records) {
        RecordView view(records);
        std::istream in(&view);
        const auto fill = [&](Image& image) {
            const std::span<const std::uint8_t> bytes = view.take(image.bytes);
            if (bytes.size() != image.bytes) { return false; }
            for_each_block(image.pages.size(), host_copy_threads(bytes.size()), [&](std::size_t k) {
                const std::size_t at = k * kPageBytes;
                std::memcpy(image.pages[k].get(), bytes.data() + at,
                            std::min(kPageBytes, bytes.size() - at));
            });
            return true;
        };
        std::size_t last = 0;
        do { last = adopt_record(in, fill); } while (view.left() != 0);
        return last;
    }

    // Writes every image, the hottest first, to the prefix cache file for builds of
    // `identity`; returns how many, or nothing when the save failed or `control` abandoned it,
    // which leaves the previous file.
    std::optional<std::uint32_t> save_file(const std::filesystem::path& file,
                                           std::string_view identity,
                                           const PrefixCacheSaveControl& control) {
        if (!control.begin()) { return std::nullopt; }
        const auto temporary = std::filesystem::path(file).concat(".tmp");
        try {
            require_current_session_path(file);
            require_current_session_path(temporary);
        } catch (const std::exception&) {
            control.end(false);
            return std::nullopt;
        }
        std::vector<std::size_t> order(images_.size());
        for (std::size_t i = 0; i < order.size(); ++i) { order[i] = i; }
        std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
            return colder(images_[b], images_[a]);
        });
        if (sync_) { sync_(); }
        ContextImageFileHeader head;
        head.identity_bytes = static_cast<std::uint32_t>(identity.size());
        bool saved          = false;
        {
            std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
            out.write(reinterpret_cast<const char*>(&head), sizeof(head));
            out.write(identity.data(), std::streamsize(identity.size()));
            std::vector<const Image*> records; // those in host pages, null for a copied file
            for (const std::size_t i : order) {
                if (control.abandoned()) { break; }
                Image& image = images_[i];
                if (image.pages.empty()) {
                    // Copied from its disk file as it lies.
                    std::ifstream in(image.file, std::ios::binary);
                    if (!in) { continue; }
                    out << in.rdbuf();
                    records.push_back(nullptr);
                } else {
                    // The earlier record with the most of its leading pages.
                    std::uint32_t record = 0, shared = 0;
                    for (std::size_t k = 0; k < records.size(); ++k) {
                        if (records[k] == nullptr) { continue; }
                        const auto run = std::ranges::mismatch(image.pages, records[k]->pages);
                        const auto n   = static_cast<std::uint32_t>(run.in1 - image.pages.begin());
                        if (n > shared) {
                            record = static_cast<std::uint32_t>(k);
                            shared = n;
                        }
                    }
                    write_record(out, image, record, shared);
                    records.push_back(&image);
                }
                ++head.images;
            }
            out.seekp(0);
            out.write(reinterpret_cast<const char*>(&head), sizeof(head));
            saved = static_cast<bool>(out) && !control.abandoned();
        }
        std::error_code failed;
        if (saved) { std::filesystem::rename(temporary, file, failed); }
        if (!saved || failed) {
            std::filesystem::remove(temporary, failed);
            control.end(false);
            return std::nullopt;
        }
        control.end(true);
        return head.images;
    }

    // Read the highest-priority images first, including those the disk scan found.
    // A different build or profile, or a missing file, ends the read. Return the number kept.
    std::uint32_t load_file(const std::filesystem::path& file, std::string_view identity) {
        std::ifstream in(file, std::ios::binary);
        ContextImageFileHeader head;
        if (!in || !in.read(reinterpret_cast<char*>(&head), sizeof(head)) ||
            std::memcmp(head.magic, ContextImageFileHeader{}.magic, 8) != 0 ||
            head.identity_bytes != identity.size()) {
            return 0;
        }
        std::string written(head.identity_bytes, '\0');
        if (!in.read(written.data(), std::streamsize(written.size())) || written != identity) {
            return 0;
        }
        std::uint32_t kept = 0;
        std::vector<std::vector<Page>> records; // the pages of each record kept, for later ones
        for (std::uint32_t n = 0; n < head.images; ++n) {
            Image image;
            ContextImageRecordHeader record;
            if (!read_record_head(in, image, record)) { break; }
            records.emplace_back();
            const std::uint64_t shared_bytes = std::uint64_t(record.shared_pages) * kPageBytes;
            std::vector<Page> held;
            if (record.shared_pages != 0 && record.shared_record < n &&
                records[record.shared_record].size() >= record.shared_pages) {
                const auto& pages = records[record.shared_record];
                held.assign(pages.begin(), pages.begin() + std::ptrdiff_t(record.shared_pages));
            }
            const std::uint64_t rounded = page_rounded(image.bytes) - shared_bytes;
            const auto known = index(image.tokens, image.media, identity_of(image.header));
            if ((known && !images_[*known].pages.empty()) || held.size() != record.shared_pages ||
                !image_room() || host_used_ + rounded > host_budget_) {
                in.seekg(std::streamoff(image.bytes - shared_bytes), std::ios::cur);
                continue;
            }
            // An image the scan found on disk keeps its file and gets its bytes from this one.
            Image& into = known ? images_[*known] : image;
            into.pages  = take_pages(into.bytes, std::move(held));
            if (into.pages.empty()) { break; }
            if (!read_bytes(in, into, record.shared_pages)) {
                give_back(into);
                break;
            }
            records.back() = into.pages;
            into.last_used = head.images - n; // the file's order of use
            if (!known) { images_.push_back(std::move(image)); }
            ++kept;
        }
        clock_ = std::max<std::uint64_t>(clock_, head.images);
        return kept;
    }

private:
    using Clock = std::chrono::steady_clock;

    static constexpr std::size_t kPinAheadPages = 8;
    // 1 GiB.
    static constexpr std::size_t kReservePartPages = 128;
    // Of what shared GPU memory can still lock, what the store's pins leave for the process's
    // later ones; also what a refused pin gives back at least.
    static constexpr std::uint64_t kPinnedRoomBytes = std::uint64_t(kReservePartPages) * kPageBytes;

    [[nodiscard]] std::size_t pages_ahead() const noexcept {
        if (pinning_stopped_) { return 0; }
        const auto pinned = host_pinned();
        const auto target = host_reserve_ + std::min(peak_used_, host_budget_ - host_reserve_);
        if (pinned >= target) { return 0; }
        return static_cast<std::size_t>(
            std::min<std::uint64_t>(kPinAheadPages, (target - pinned) / kPageBytes));
    }

    // Of `count` more pages, those the store may pin now: all of them, or those that leave
    // kPinnedRoomBytes of what shared GPU memory can still lock where the platform reports it.
    [[nodiscard]] std::size_t pinnable_pages(std::size_t count) const {
        const std::optional<std::uint64_t> room = pinnable_ ? pinnable_() : std::nullopt;
        if (!room) { return count; }
        const std::uint64_t spare = *room > kPinnedRoomBytes ? *room - kPinnedRoomBytes : 0;
        return static_cast<std::size_t>(std::min<std::uint64_t>(count, spare / kPageBytes));
    }

    // Pins `count` more free pages, or those pinnable_pages allows. When fewer pin, the budget
    // shrinks to the pages pinned, which the images then share, and the store pins no more ahead
    // of need. When the host refused them, pinned chunks no image holds a page of go back first,
    // the most recent first, until at least kReservePartPages pages went back or none is left, so
    // what the process pins later finds memory the host still locks. Returns whether all pinned.
    bool pin_within_room(std::size_t count) {
        const std::size_t allowed = pinnable_pages(count);
        bool refused              = false;
        try {
            pin_pages(allowed);
        } catch (const std::exception&) { refused = true; }
        if (!refused && allowed == count) { return true; }
        if (refused) { give_back_free_chunks(); }
        stop_pinning();
        return false;
    }

    void give_back_free_chunks() {
        std::vector<std::uintptr_t> free(free_pages_.size());
        std::ranges::transform(free_pages_, free.begin(), [](const std::byte* page) {
            return reinterpret_cast<std::uintptr_t>(page);
        });
        std::ranges::sort(free);
        std::size_t returned = 0;
        for (std::size_t c = chunks_.size(); c-- > 0 && returned < kReservePartPages;) {
            const auto begin = reinterpret_cast<std::uintptr_t>(chunks_[c]->data());
            const auto end   = begin + chunks_[c]->size();
            const std::size_t pages = chunks_[c]->size() / kPageBytes;
            const auto first = std::ranges::lower_bound(free, begin);
            if (std::size_t(std::lower_bound(first, free.end(), end) - first) != pages) {
                continue;
            }
            std::erase_if(free_pages_, [&](const std::byte* page) {
                const auto at = reinterpret_cast<std::uintptr_t>(page);
                return at >= begin && at < end;
            });
            chunks_.erase(chunks_.begin() + std::ptrdiff_t(c));
            returned += pages;
        }
    }

    // Pins `count` more free pages in one allocation.
    void pin_pages(std::size_t count) {
        if (count == 0) { return; }
        auto chunk = std::make_unique<HostPages>(count * kPageBytes);
        chunk->pin();
        add_chunk(std::move(chunk));
    }

    // Makes a pinned chunk's pages free pages.
    void add_chunk(std::unique_ptr<HostPages> chunk) {
        const std::size_t count = chunk->size() / kPageBytes;
        // Room for every page, so that one an image gives back never allocates.
        free_pages_.reserve(static_cast<std::size_t>(host_pinned() / kPageBytes) + count);
        auto* base = static_cast<std::byte*>(chunk->data());
        for (std::size_t i = count; i-- > 0;) { free_pages_.push_back(base + i * kPageBytes); }
        chunks_.push_back(std::move(chunk));
    }

    // pin_behind()'s thread and what it shares with the worker. Its pages count against the
    // budget from when they are asked for; the worker takes them (adopt_behind) before it pins
    // or takes pages itself.
    struct Behind {
        std::mutex mutex;
        std::condition_variable changed;
        std::size_t wanted = 0; // pages asked for and not begun
        bool busy          = false;
        bool refused       = false;
        bool stop          = false;
        std::vector<std::unique_ptr<HostPages>> ready; // pinned, not yet the store's
        std::thread thread;
    };

    static void run_behind(Behind& behind, const std::function<void()>& bind) {
        bool bound = true;
        try {
            if (bind) { bind(); }
        } catch (const std::exception&) { bound = false; }
        std::unique_lock lock(behind.mutex);
        for (;;) {
            behind.changed.wait(lock, [&] { return behind.stop || behind.wanted != 0; });
            if (behind.stop) { return; }
            std::unique_ptr<HostPages> page;
            if (bound) {
                --behind.wanted;
                behind.busy = true;
                lock.unlock();
                try {
                    page = std::make_unique<HostPages>(kPageBytes);
                    page->pin();
                } catch (const std::exception&) { page.reset(); }
                lock.lock();
                behind.busy = false;
            }
            if (page) {
                behind.ready.push_back(std::move(page));
            } else {
                behind.refused = true;
                behind.wanted  = 0;
            }
            behind.changed.notify_all();
        }
    }

    // Takes the pages pin_behind()'s thread pinned; after a refusal, ends pinning as
    // pin_within_room does.
    void adopt_behind() {
        if (!behind_) { return; }
        std::vector<std::unique_ptr<HostPages>> ready;
        bool refused = false;
        {
            std::lock_guard lock(behind_->mutex);
            ready.swap(behind_->ready);
            refused = std::exchange(behind_->refused, false);
        }
        for (auto& page : ready) { add_chunk(std::move(page)); }
        if (refused) {
            give_back_free_chunks();
            stop_pinning();
        }
    }

    // Asks pin_behind()'s thread for no more pages and takes those it pinned, waiting for the one
    // in progress.
    void drain_behind() {
        if (!behind_) { return; }
        {
            std::unique_lock lock(behind_->mutex);
            behind_->wanted = 0;
            behind_->changed.wait(lock, [&] { return !behind_->busy; });
        }
        adopt_behind();
    }

    // Asks pin_behind()'s thread for the pages that bring the free ones back to the reserve,
    // within the budget and what pinnable_pages allows; with less room than that, the budget
    // shrinks as in pin_within_room.
    void refill_behind() {
        if (!behind_ || pinning_stopped_) { return; }
        std::lock_guard lock(behind_->mutex);
        const std::size_t asked =
            behind_->wanted + (behind_->busy ? 1U : 0U) + behind_->ready.size();
        const std::size_t free    = free_pages_.size() + asked;
        const std::size_t pinned  = static_cast<std::size_t>(host_pinned() / kPageBytes) + asked;
        const auto reserve        = static_cast<std::size_t>(host_reserve_ / kPageBytes);
        const auto budget         = static_cast<std::size_t>(host_budget_ / kPageBytes);
        if (free >= reserve || pinned >= budget) { return; }
        const std::size_t count   = std::min(reserve - free, budget - pinned);
        const std::size_t allowed = pinnable_pages(count);
        if (allowed < count) {
            host_budget_     = std::uint64_t(pinned + allowed) * kPageBytes;
            host_reserve_    = std::min(host_reserve_, host_budget_);
            pinning_stopped_ = true;
        }
        if (allowed == 0) { return; }
        behind_->wanted += allowed;
        behind_->changed.notify_all();
    }

    // After a copy the driver refused: Windows and WSL2 charge pinned memory to the card, so the
    // free pages go back as after a refused pin, and the store pins no more.
    void give_back_pinned() {
        ++copies_refused_;
        drain_behind();
        give_back_free_chunks();
        stop_pinning();
        if (copy_refused_) { copy_refused_(host_budget_); }
    }

    void stop_pinning() {
        host_budget_     = std::min(host_budget_, host_pinned());
        host_reserve_    = std::min(host_reserve_, host_budget_);
        pinning_stopped_ = true;
    }

    // Pages for an image of `bytes` after the shared ones in `pages`, pinning more when the free
    // ones fall short; the caller has made room for them (make_room), so the pages stay within the
    // budget. Empty when more pages cannot be pinned (pin_within_room).
    std::vector<Page> take_pages(std::uint64_t bytes, std::vector<Page> pages = {}) {
        const auto count       = static_cast<std::size_t>(page_rounded(bytes) / kPageBytes);
        const std::size_t more = count - pages.size();
        collect_lent();
        adopt_behind();
        if (free_pages_.size() < more) { drain_behind(); }
        if (free_pages_.size() < more && !pin_within_room(more - free_pages_.size())) {
            return {};
        }
        pages.reserve(count);
        while (pages.size() < count) {
            std::byte* page = free_pages_.back();
            free_pages_.pop_back();
            host_used_ += kPageBytes;
            pages.emplace_back(page, [this](std::byte* returned) {
                host_used_ -= kPageBytes;
                free_pages_.push_back(returned);
            });
        }
        // Shared pages already count in host_used_. A refill never raises this peak.
        peak_used_ = std::max(peak_used_, host_used_);
        refill_behind();
        return pages;
    }

    static void give_back(Image& image) { image.pages.clear(); }

    [[nodiscard]] static std::vector<std::byte*> addresses(const Image& image) {
        std::vector<std::byte*> out(image.pages.size());
        std::ranges::transform(image.pages, out.begin(),
                               [](const Page& page) { return page.get(); });
        return out;
    }

    // One record of `in` into host pages as the most recently used image, replacing an image of
    // the same prefix; `fill(image)` puts the record's bytes into its pages, false when they are
    // not all there. Returns the image's index. A record of another profile, or not a record,
    // throws std::invalid_argument.
    template <class Fill>
    std::size_t adopt_record(std::istream& in, Fill&& fill) {
        Image image;
        ContextImageRecordHeader head;
        if (!read_record_head(in, image, head) || head.shared_pages != 0) {
            throw std::invalid_argument(
                "session snapshot file was not written for this model and configuration");
        }
        drop_if([&](const Image& held) {
            return held.tokens == image.tokens && held.media == image.media;
        });
        if (!make_room(page_rounded(image.bytes))) {
            throw std::invalid_argument("session snapshot does not fit the host cache budget");
        }
        image.pages = take_pages(image.bytes);
        if (image.pages.empty()) {
            throw std::runtime_error("context image: cannot pin host pages for the session");
        }
        if (sync_) { sync_(); }
        if (!fill(image)) {
            give_back(image);
            throw std::invalid_argument("session snapshot file is truncated");
        }
        image.last_used = ++clock_;
        images_.push_back(std::move(image));
        ++publication_;
        return images_.size() - 1;
    }

    // Records in memory, read as a stream up to each one's bytes, which are taken as they lie.
    class RecordView : public std::streambuf {
    public:
        explicit RecordView(std::span<const std::uint8_t> bytes) {
            auto* begin = reinterpret_cast<char*>(const_cast<std::uint8_t*>(bytes.data()));
            setg(begin, begin, begin + bytes.size());
        }

        [[nodiscard]] std::size_t left() const noexcept {
            return static_cast<std::size_t>(egptr() - gptr());
        }

        // The next `bytes`, or what is left of them.
        std::span<const std::uint8_t> take(std::uint64_t bytes) noexcept {
            const std::size_t count = std::min<std::uint64_t>(bytes, left());
            char* const at          = gptr();
            setg(eback(), at + count, egptr());
            return {reinterpret_cast<const std::uint8_t*>(at), count};
        }
    };

    // Takes back the pages of records that are gone (record()).
    void collect_lent() {
        std::erase_if(lent_, [](const auto& held) {
            if (held.use_count() != 1) { return false; }
            // After the last reader of the pages, whose release of the record the count shows.
            std::atomic_thread_fence(std::memory_order_acquire);
            return true;
        });
    }

    // The whole pages of an image's stable bytes at `position`.
    [[nodiscard]] std::size_t stable_pages(std::uint32_t position) const {
        return stable_bytes_ ? static_cast<std::size_t>(stable_bytes_(position) / kPageBytes) : 0;
    }

    static void follow(Lineage& lineage, const Image& image, std::size_t stable) {
        lineage.pages.assign(image.pages.begin(), image.pages.begin() + std::ptrdiff_t(stable));
    }

    std::shared_ptr<Vote> branch(const std::shared_ptr<Anchor>& at) const {
        std::erase_if(at->branches, [](const auto& weak) { return weak.expired(); });
        auto vote = std::make_shared<Vote>(Vote{at, demand_});
        at->branches.emplace_back(vote);
        return vote;
    }

    // Age by cache demand, not by idle time. An unrelated miss puts pressure on
    // every old branch once, not once per candidate examined during the lookup.
    [[nodiscard]] std::uint64_t turnover(const Image& image) const {
        return turnover_bytes(image.bytes);
    }

    [[nodiscard]] std::uint64_t turnover_bytes(std::uint64_t bytes) const {
        return std::max<std::uint64_t>(8, host_budget_ / std::max<std::uint64_t>(kPageBytes, page_rounded(bytes)));
    }

    [[nodiscard]] std::uint32_t heat(const Image& image) const {
        return image.reuse.hits(demand_, turnover(image));
    }

    // One writer alone is not evidence of reuse. Count extra branches before recent hits.
    [[nodiscard]] std::size_t forks(const Image& image) const {
        if (!image.anchor) { return 0; }
        std::size_t active = 0;
        for (const auto& weak : image.anchor->branches) {
            if (const auto vote = weak.lock(); vote && demand_ - vote->used < turnover(image)) { ++active; }
        }
        return active > 1 ? active - 1 : 0;
    }

    // Resolve equal demand by the work that would be lost per reclaimable
    // byte. The nearest surviving checkpoint bounds the replay. A shared
    // page cannot fund a new allocation until its last owner releases it.
    [[nodiscard]] double value(const Image& image, bool host) const {
        std::uint32_t base = 0;
        for (const auto& vote : image.ancestors) {
            if (auto ancestor = vote->anchor.lock()) { base = std::max(base, ancestor->position); }
        }
        if (rebuild_) {
            // The image already exists. Only the read and replay from the
            // nearest surviving ancestor affect the cost of losing it.
            return cost_.savings(image.header.position, base, image.bytes, image.bytes,
                                 base ? image_bytes_(base) : 0U);
        }
        const auto bytes = host ? kPageBytes * std::count_if(image.pages.begin(), image.pages.end(),
                                  [](const Page& page) { return page.use_count() == 1; })
                                : image.bytes;
        const auto replay = image.header.position - std::min(base, image.header.position);
        return double(replay) / double(std::max<std::uint64_t>(1, bytes));
    }

    [[nodiscard]] bool diverged(const Image& image) const {
        return image.session && sessions_.diverged(image.session, turnover(image)) && !forks(image);
    }

    [[nodiscard]] bool colder(const Image& a, const Image& b, bool host = false) const {
        if (diverged(a) != diverged(b)) { return diverged(a); }
        if (recency_) { return a.last_used < b.last_used; }
        const auto left = forks(a), right = forks(b);
        if (left != right) { return left < right; }
        const auto x = heat(a), y = heat(b);
        if (x != y) { return x < y; }
        // Break ties after real demand. A name alone never bars an admission.
        const bool live_a = sessions_.live(a.session, turnover(a));
        const bool live_b = sessions_.live(b.session, turnover(b));
        if (live_a != live_b) { return live_b; }
        if (rebuild_ || x || left) {
            const auto first = value(a, host), second = value(b, host);
            if (first != second) { return first < second; }
        }
        const auto recent = [host](const Image& image) {
            return host && image.anchor ? std::max(image.last_used, image.anchor->last_child)
                                        : image.last_used;
        };
        return recent(a) < recent(b);
    }

    [[nodiscard]] bool image_room() const {
        return !image_limit_ || std::count_if(images_.begin(), images_.end(),
            [](const Image& image) { return !image.pages.empty(); }) < *image_limit_;
    }

    // Makes room for `bytes` more in host memory; false when the images that may go do not free
    // enough.
    bool make_room(std::uint64_t bytes, ImageAdmission admission = ImageAdmission::Required,
                   std::uint32_t credit = 0) {
        collect_lent();
        const auto order = victims(bytes, admission, credit);
        if (!order) { return false; }
        evict(*order);
        return true;
    }

    // The images that leave host memory for `bytes` more, the coldest first: none while they fit,
    // and nothing when no images make enough room. A speculative save can replace cold images
    // or match their hits under rolling retention. A page counts only at its last owner,
    // including pages held by the incoming branch. A restore already has a reader and may displace
    // a hot image when necessary.
    [[nodiscard]] std::optional<std::vector<std::size_t>>
    victims(std::uint64_t bytes, ImageAdmission admission, std::uint32_t credit = 0) const {
        if (bytes > host_budget_) { return std::nullopt; }
        std::vector<std::size_t> order;
        const bool full = !image_room();
        if (host_used_ + bytes <= host_budget_ && !full) { return order; }
        for (std::size_t i = 0; i < images_.size(); ++i) {
            const auto& image = images_[i];
            if (image.pages.empty() || image.anchor.use_count() > 1) { continue; }
            if (!recency_ && admission == ImageAdmission::BestEffort && !diverged(image) &&
                (forks(image) || heat(image) > credit)) {
                continue;
            }
            order.push_back(i);
        }
        std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
            return colder(images_[a], images_[b], /*host=*/true);
        });
        std::unordered_map<const std::byte*, long> owners;
        std::uint64_t available = host_budget_ - host_used_;
        std::size_t count = 0;
        while (available < bytes || (full && count == 0)) {
            if (count == order.size()) { return std::nullopt; }
            for (const Page& page : images_[order[count++]].pages) {
                if (page.use_count() == 1 || ++owners[page.get()] == page.use_count()) {
                    available += kPageBytes;
                }
            }
        }
        order.resize(count);
        return order;
    }

    // Takes images out of host memory. With a disk tier each keeps its file, which write_ahead()
    // has usually written. One whose file is not ready is waited for a second, or a second a GiB,
    // which a write into the system's file cache keeps to; past that the drive holds the write
    // back, and the image goes without a file rather than hold the worker.
    void evict(const std::vector<std::size_t>& order) {
        std::uint64_t left = 0;
        for (const std::size_t i : order) {
            if (disk_write_ && images_[i].file.empty()) { left += record_bytes(images_[i]); }
        }
        const std::chrono::duration<double> wait(std::max(1.0, double(left) / double(1U << 30)));
        const auto deadline = Clock::now() + std::chrono::duration_cast<Clock::duration>(wait);
        begin_writes(order, wait.count());
        hurry(order);
        for (const std::size_t i : order) {
            Image& image = images_[i];
            finish_write(image, deadline);
            if (!image.file.empty()) {
                const auto stable = std::min(stable_pages(image.header.position), image.pages.size());
                image.spilled_prefix.clear();
                for (std::size_t n = 0; n < stable && image.pages[n].use_count() > 1; ++n) {
                    image.spilled_prefix.emplace_back(image.pages[n]);
                }
            }
            give_back(image);
        }
        drop_dead();
    }

    // Starts the files of the images that `bytes` more would evict now, so that the next image of
    // that size only frees their pages.
    void write_ahead(std::uint64_t bytes, ImageAdmission admission) {
        if (!disk_write_) { return; }
        if (const auto order = victims(bytes, admission)) {
            begin_writes(*order);
            drop_dead();
        }
    }

    // Starts the files that the images of `order` still lack. With `seconds`, one that would not be
    // over by then at the last file's rate is not started, so that no older file goes for it.
    void begin_writes(const std::vector<std::size_t>& order,
                      std::optional<double> seconds = std::nullopt) {
        if (!disk_write_) { return; }
        double room = std::numeric_limits<double>::infinity(); // bytes
        if (seconds && writer_) {
            std::lock_guard lock(writer_->mutex);
            if (writer_->rate > 0) { room = writer_->rate * *seconds; }
        }
        bool synced = false;
        for (const std::size_t i : order) {
            Image& image = images_[i];
            if (!image.file.empty()) { continue; }
            const std::uint64_t done = image.write ? image.write->done.load() : 0;
            room -= double(record_bytes(image) - done);
            if (image.write || room < 0) { continue; }
            if (!std::exchange(synced, true) && sync_) { sync_(); }
            begin_write(image, order);
        }
    }

    // Puts the files of the images of `order` before the others that wait for the writer.
    void hurry(const std::vector<std::size_t>& order) {
        if (!writer_) { return; }
        std::lock_guard lock(writer_->mutex);
        auto& queue = writer_->queue;
        auto next   = queue.begin();
        for (const std::size_t i : order) {
            if (!images_[i].write) { continue; }
            const auto at = std::find(next, queue.end(), images_[i].write);
            if (at != queue.end()) { std::rotate(next++, at, at + 1); }
        }
    }

    void drop_dead() {
        if (std::erase_if(images_, [](const Image& image) {
                return image.pages.empty() && image.file.empty();
            })) {
            tree_.clear();
        }
    }

    [[nodiscard]] std::uint64_t record_bytes(const Image& image) const {
        std::vector<std::byte> extra;
        Codec::write(image.header, extra);
        return sizeof(ContextImageRecordHeader) + profile_.size() + extra.size() +
               4 * image.tokens.size() + sizeof(ContextMediaMark) * image.media.size() +
               image.bytes;
    }

    // A whole record's header, and the family's fields into `extra`.
    ContextImageRecordHeader record_head(const Image& image, std::vector<std::byte>& extra) const {
        Codec::write(image.header, extra);
        ContextImageRecordHeader head;
        head.position      = image.header.position;
        head.path          = static_cast<std::uint32_t>(image.path);
        head.prompt_tokens = static_cast<std::uint32_t>(image.tokens.size());
        head.media_units   = static_cast<std::uint32_t>(image.media.size());
        head.extra_bytes   = static_cast<std::uint32_t>(extra.size());
        head.profile_bytes = static_cast<std::uint32_t>(profile_.size());
        head.bytes         = image.bytes;
        return head;
    }

    // A record up to its image's bytes; the file's record `record` holds the first `shared` pages.
    [[nodiscard]] std::vector<std::uint8_t>
    record_fields(const Image& image, std::uint32_t record = 0, std::uint32_t shared = 0) const {
        std::vector<std::byte> extra;
        ContextImageRecordHeader head = record_head(image, extra);
        head.shared_record            = record;
        head.shared_pages             = shared;
        std::vector<std::uint8_t> fields;
        fields.reserve(static_cast<std::size_t>(record_bytes(image) - image.bytes));
        const auto put = [&](const void* data, std::size_t bytes) {
            const auto* begin = static_cast<const std::uint8_t*>(data);
            fields.insert(fields.end(), begin, begin + bytes);
        };
        put(&head, sizeof(head));
        put(profile_.data(), profile_.size());
        put(extra.data(), extra.size());
        put(image.tokens.data(), 4 * image.tokens.size());
        put(image.media.data(), sizeof(ContextMediaMark) * image.media.size());
        return fields;
    }

    // One record of an image in host pages, whose copies have completed, without the first
    // `shared` pages, which the file's record `record` holds.
    void write_record(std::ostream& out, const Image& image, std::uint32_t record,
                      std::uint32_t shared) const {
        const std::vector<std::uint8_t> fields = record_fields(image, record, shared);
        out.write(reinterpret_cast<const char*>(fields.data()), std::streamsize(fields.size()));
        for (std::uint64_t at = std::uint64_t(shared) * kPageBytes; at < image.bytes;
             at += kPageBytes) {
            out.write(reinterpret_cast<const char*>(image.pages[at / kPageBytes].get()),
                      std::streamsize(std::min<std::uint64_t>(kPageBytes, image.bytes - at)));
        }
    }

    // A record's head up to the codec's fields. False when it is not a whole head of this
    // profile's.
    bool read_record_start(std::istream& in, ContextImageRecordHeader& head,
                           std::vector<std::byte>& extra) const {
        if (!in.read(reinterpret_cast<char*>(&head), sizeof(head)) ||
            std::memcmp(head.magic, ContextImageRecordHeader{}.magic, 8) != 0 ||
            head.profile_bytes != profile_.size() || head.extra_bytes > (1U << 20)) {
            return false;
        }
        std::string profile(head.profile_bytes, '\0');
        if (!in.read(profile.data(), std::streamsize(profile.size())) || profile != profile_) {
            return false;
        }
        extra.resize(head.extra_bytes);
        return static_cast<bool>(
            in.read(reinterpret_cast<char*>(extra.data()), std::streamsize(extra.size())));
    }

    // The codec's fields into the image. False when this version writes others.
    static bool read_record_fields(const ContextImageRecordHeader& head,
                                   std::span<const std::byte> extra, Image& image) {
        image.header.position = head.position;
        return Codec::read(extra, image.header);
    }

    // The rest of the head, up to the image's bytes, checked against the executor's image size,
    // which can depend on the run's context.
    bool read_record_prompt(std::istream& in, const ContextImageRecordHeader& head,
                            Image& image) const {
        if (head.bytes != image_bytes_(head.position) ||
            std::uint64_t(head.shared_pages) * kPageBytes > head.bytes) {
            return false;
        }
        image.tokens.resize(head.prompt_tokens);
        image.media.resize(head.media_units);
        if (!in.read(reinterpret_cast<char*>(image.tokens.data()),
                     std::streamsize(4 * image.tokens.size())) ||
            !in.read(reinterpret_cast<char*>(image.media.data()),
                     std::streamsize(sizeof(ContextMediaMark) * image.media.size()))) {
            return false;
        }
        image.path  = static_cast<PrefixReusePath>(head.path);
        image.bytes = head.bytes;
        return true;
    }

    bool read_record_head(std::istream& in, Image& image, ContextImageRecordHeader& head) const {
        std::vector<std::byte> extra;
        return read_record_start(in, head, extra) && read_record_fields(head, extra, image) &&
               read_record_prompt(in, head, image);
    }

    // A record's bytes into the image's pages from page `first` on, which no copy uses.
    static bool read_bytes(std::istream& in, Image& image, std::size_t first = 0) {
        for (std::uint64_t at = std::uint64_t(first) * kPageBytes; in && at < image.bytes;
             at += kPageBytes) {
            in.read(reinterpret_cast<char*>(image.pages[at / kPageBytes].get()),
                    std::streamsize(std::min<std::uint64_t>(kPageBytes, image.bytes - at)));
        }
        return static_cast<bool>(in);
    }

    [[nodiscard]] static std::string file_name(const Image& image) {
        // FNV-1a over the token ids, the media units and an identity the image has: images of
        // one prompt with other identities are other files, and those without keep their names.
        std::uint64_t hash = 1469598103934665603ULL;
        const auto mix     = [&](std::uint64_t value, int bytes) {
            for (int i = 0; i < bytes; ++i) {
                hash ^= (value >> (8 * i)) & 0xffU;
                hash *= 1099511628211ULL;
            }
        };
        for (const TokenId token : image.tokens) { mix(std::uint32_t(token), 4); }
        for (const ContextMediaMark& mark : image.media) {
            mix(mark.begin, 4);
            mix(mark.count, 4);
            mix(mark.key, 8);
        }
        if (const ContextImageIdentity identity = identity_of(image.header);
            identity != ContextImageIdentity{}) {
            mix(identity[0], 8);
            mix(identity[1], 8);
        }
        char name[40];
        std::snprintf(name, sizeof(name), "%016llx-%u.img", static_cast<unsigned long long>(hash),
                      static_cast<unsigned>(image.tokens.size()));
        return name;
    }

    // Reads the heads of the images a previous run left in the disk tier. A file of this profile
    // with fields of another version is removed: nothing would read it or count its bytes again.
    // Files of other profiles stay, those a run with another context can still read, and every
    // file of a read-only tier.
    void scan_disk() {
        std::vector<std::filesystem::path> outdated;
        std::error_code missing;
        for (const auto& entry : std::filesystem::directory_iterator(disk_dir_, missing)) {
            if (entry.path().extension() != ".img") { continue; }
            std::ifstream in(entry.path(), std::ios::binary);
            Image image;
            ContextImageRecordHeader head;
            std::vector<std::byte> extra;
            if (!read_record_start(in, head, extra)) { continue; }
            if (!read_record_fields(head, extra, image)) {
                if (disk_write_) { outdated.push_back(entry.path()); }
                continue;
            }
            if (!read_record_prompt(in, head, image) || head.shared_pages != 0) { continue; }
            if (index(image.tokens, image.media, identity_of(image.header))) { continue; }
            image.file      = entry.path();
            image.last_used = ++clock_;
            disk_used_ += entry.file_size();
            images_.push_back(std::move(image));
        }
        for (const auto& file : outdated) {
            std::error_code ignored;
            std::filesystem::remove(file, ignored);
        }
    }

    // The thread that writes the files and what it shares with the worker. It writes a page of the
    // queue's first file at a time, so a file put before the others is the next one it goes on
    // with.
    struct Writer {
        std::mutex mutex;
        std::condition_variable changed;
        std::deque<std::shared_ptr<FileWrite>> queue;
        double rate = 0; // the last file's bytes a second, 0 before the first
        bool stop   = false;
        std::thread thread;
    };

    static void run_writer(Writer& writer) {
        std::unique_lock lock(writer.mutex);
        for (;;) {
            writer.changed.wait(lock, [&] { return writer.stop || !writer.queue.empty(); });
            if (writer.stop) { break; }
            const std::shared_ptr<FileWrite> write = writer.queue.front();
            write->begun                           = true;
            lock.unlock();
            const auto began = Clock::now();
            std::optional<bool> written;
            try {
                written = write_page(*write);
            } catch (const std::exception&) { written = false; }
            write->spent += std::chrono::duration<double>(Clock::now() - began).count();
            lock.lock();
            if (!written) { continue; }
            std::erase(writer.queue, write);
            if (write->done != 0 && write->spent > 0) {
                writer.rate = double(write->done) / write->spent;
            }
            write->written = *written;
            write->over    = true;
            writer.changed.notify_all();
        }
        for (const auto& write : writer.queue) {
            write->cancelled = true;
            if (write->begun) { write_page(*write); }
        }
    }

    // Writes the next page of a file. Once that ends the write, whether the whole file is there; a
    // cancelled one leaves nothing.
    static std::optional<bool> write_page(FileWrite& write) {
        const auto temporary = std::filesystem::path(write.path).concat(".tmp");
        if (!write.out.is_open()) {
            write.out.open(temporary, std::ios::binary | std::ios::trunc);
            write.out.write(reinterpret_cast<const char*>(write.fields.data()),
                            std::streamsize(write.fields.size()));
        }
        if (const std::uint64_t at = write.done;
            write.out && !write.cancelled && at < write.bytes) {
            const std::uint64_t run = std::min<std::uint64_t>(kPageBytes, write.bytes - at);
            write.out.write(reinterpret_cast<const char*>(write.pages[at / kPageBytes]),
                            std::streamsize(run));
            write.done += run;
            if (write.out && !write.cancelled && write.done < write.bytes) { return std::nullopt; }
        }
        write.out.close();
        std::error_code failed;
        if (write.out && !write.cancelled) {
            std::filesystem::rename(temporary, write.path, failed);
            if (!failed) { return true; }
        }
        std::filesystem::remove(temporary, failed);
        return false;
    }

    // The image whose file makes room for that of `image`, or none: one that host memory keeps too,
    // since nothing is lost with its file, and otherwise the coldest one unless it is worth more
    // than `image`. The images of `leaving` are about to leave host memory, so their files count as
    // the only copies.
    [[nodiscard]] Image* gives_way(const Image& image, const std::vector<std::size_t>& leaving) {
        Image* first = nullptr;
        bool spare   = false;
        for (std::size_t i = 0; i < images_.size(); ++i) {
            Image& other = images_[i];
            if (&other == &image || (other.file.empty() && !other.write) ||
                other.anchor.use_count() > 1) {
                continue;
            }
            const bool kept =
                !other.pages.empty() && std::ranges::find(leaving, i) == leaving.end();
            if (first == nullptr || (kept != spare ? kept : colder(other, *first))) {
                first = &other;
                spare = kept;
            }
        }
        if (first == nullptr || spare) { return first; }
        if (diverged(image) != diverged(*first)) { return diverged(image) ? nullptr : first; }
        if (recency_) { return image.last_used < first->last_used ? nullptr : first; }
        if (rebuild_) { return colder(image, *first) ? nullptr : first; }
        const bool worth_more = forks(*first) > forks(image) ||
                                (forks(*first) == forks(image) && heat(*first) > heat(image));
        return worth_more ? nullptr : first;
    }

    // Queues the file of an image in host pages, whose copies have completed, one of `leaving`
    // (gives_way). Other files go where the tier has no room; the caller drops images left with
    // neither copy.
    enum class WriteStart { Queued, Limited, Failed };
    WriteStart begin_write(Image& image, const std::vector<std::size_t>& leaving) {
        const std::uint64_t size = record_bytes(image);
        if (size > disk_budget_) { return WriteStart::Limited; }
        while (disk_used_ + size > disk_budget_) {
            Image* const other = gives_way(image, leaving);
            if (other == nullptr) { return WriteStart::Limited; }
            finish_write(*other, Clock::now());
            remove_file(*other);
        }
        auto write    = std::make_shared<FileWrite>();
        write->fields = record_fields(image);
        write->path   = disk_dir_ / file_name(image);
        write->bytes  = image.bytes;
        write->size   = size;
        for (const Page& page : image.pages) { write->pages.push_back(page.get()); }
        if (!writer_) {
            auto writer = std::make_unique<Writer>();
            try {
                writer->thread = std::thread([&shared = *writer] { run_writer(shared); });
            } catch (const std::system_error&) { return WriteStart::Failed; }
            writer_ = std::move(writer);
        }
        {
            std::lock_guard lock(writer_->mutex);
            writer_->queue.push_back(write);
        }
        image.write = std::move(write);
        disk_used_ += size;
        writer_->changed.notify_all();
        return WriteStart::Queued;
    }

    // Ends the write of an image's file, if there is one, and returns whether it left the file.
    // With a deadline, a write still going then is abandoned, and one that would not be over by
    // then at the last file's rate at once.
    bool finish_write(Image& image, std::optional<Clock::time_point> deadline = std::nullopt) {
        if (!image.write) { return false; }
        FileWrite& write = *image.write;
        {
            std::unique_lock lock(writer_->mutex);
            auto& queue     = writer_->queue;
            const auto over = [&] { return write.over; };
            const auto late = [&] {
                std::uint64_t left = 0;
                for (const auto& queued : queue) {
                    left += queued->size - std::min(queued->size, queued->done.load());
                    if (queued == image.write) { break; }
                }
                const std::chrono::duration<double> time = *deadline - Clock::now();
                return double(left) > writer_->rate * time.count() && writer_->rate > 0;
            };
            if (deadline && !over() &&
                (late() || !writer_->changed.wait_until(lock, *deadline, over))) {
                // The writer takes away what it began; the next page it turns to is this file's.
                write.cancelled = true;
                const auto at   = std::ranges::find(queue, image.write);
                if (write.begun) {
                    std::rotate(queue.begin(), at, at + 1);
                } else {
                    queue.erase(at);
                    write.over = true;
                }
            }
            writer_->changed.wait(lock, over);
        }
        const bool written = write.written;
        if (written) {
            image.file = write.path;
        } else {
            disk_used_ -= write.size;
        }
        image.write.reset();
        return written;
    }

    // Takes an image's file from the tier. A tier that is only read keeps the file itself, which
    // may be another server's too.
    void remove_file(Image& image) {
        if (image.file.empty()) { return; }
        std::error_code ignored;
        const auto bytes = std::filesystem::file_size(image.file, ignored);
        disk_used_ -= std::min<std::uint64_t>(disk_used_, ignored ? 0 : bytes);
        if (disk_write_) { std::filesystem::remove(image.file, ignored); }
        image.file.clear();
    }

    // The caller protects the disk image. Pin still-shared prefix pages before selecting
    // victims so that even an evicted sibling can pass those pages to this reader.
    // make_room may compact images_, so recover the protected entry by its stable anchor.
    std::optional<std::uint64_t> read_file(std::size_t& at) {
        const auto anchor = images_[at].anchor;
        std::vector<Page> held;
        for (const auto& weak : images_[at].spilled_prefix) {
            auto page = weak.lock();
            if (!page) { break; }
            held.push_back(std::move(page));
        }
        const auto first = held.size();
        const auto skip = first * kPageBytes;
        const auto added = page_rounded(images_[at].bytes) - skip;
        if (!make_room(added)) { return std::nullopt; }
        const auto found = std::ranges::find(images_, anchor, &Image::anchor);
        if (found == images_.end()) { return std::nullopt; }
        at = static_cast<std::size_t>(found - images_.begin());
        Image& image = *found;
        if (sync_) { sync_(); }
        std::ifstream in(image.file, std::ios::binary);
        Image head;
        ContextImageRecordHeader record;
        if (!read_record_head(in, head, record) || record.shared_pages != 0 ||
            head.tokens != image.tokens || head.media != image.media ||
            head.header.position != image.header.position || head.bytes != image.bytes ||
            identity_of(head.header) != identity_of(image.header)) {
            return std::nullopt;
        }
        if (skip) { in.seekg(static_cast<std::streamoff>(skip), std::ios::cur); }
        image.pages = take_pages(image.bytes, std::move(held));
        if (image.pages.empty() || !read_bytes(in, image, first)) {
            give_back(image);
            return std::nullopt;
        }
        image.spilled_prefix.clear();
        return added;
    }

    std::optional<std::uint32_t> image_limit_;
    std::uint64_t host_budget_ = 0, host_reserve_ = 0, host_used_ = 0;
    std::uint64_t peak_used_ = 0;
    std::uint64_t disk_budget_ = 0, disk_used_ = 0;
    bool disk_restore_      = false;
    bool disk_write_           = false; // set with a disk tier
    bool pinning_stopped_   = false;
    std::uint64_t publication_ = 0;
    prefix_cache::BranchHistory branches_;
    prefix_cache::ImageCost cost_;
    std::uint64_t clock_       = 0;
    bool rolling_ = false;
    bool recency_ = false;
    bool rebuild_ = false;
    bool release_diverged_ = false;
    bool endpoint_anchors_ = true;
    std::uint32_t progress_ = 0;
    std::optional<std::uint32_t> message_spacing_;
    std::optional<std::uint32_t> history_limit_;
    prefix_cache::SessionHistory sessions_;
    std::uint64_t demand_      = 0;
    std::string profile_;
    std::filesystem::path disk_dir_;
    std::function<std::uint64_t(std::uint32_t)> image_bytes_, stable_bytes_;
    std::function<void()> sync_;
    std::function<void(std::uint64_t)> copy_refused_;
    std::uint64_t copies_refused_ = 0;
    std::function<std::optional<std::uint64_t>()> pinnable_;
    std::unique_ptr<Behind> behind_; // joined in the destructor, before any page goes
    std::vector<std::unique_ptr<HostPages>> chunks_;
    std::vector<std::byte*> free_pages_;
    // Last, since their pages go back to the free ones: the pages of records not yet written
    // (record()), and the images.
    std::vector<std::shared_ptr<const std::vector<Page>>> lent_;
    std::vector<Image> images_;
    mutable prefix_cache::PrefixTree tree_; // Worker only. Edges refer to indices in images_.
    std::unique_ptr<Writer> writer_;
};

// The prefix cache file (--prefix-cache-file) of a family's store: read at startup and written at
// a clean stop, each reported through the Engine's diagnostics.
template <class Store>
void restore_prefix_cache(Store& store, const std::filesystem::path& file,
                          std::string_view identity, const DiagnosticObserver& diagnostics) {
    if (file.empty() || !store.enabled()) { return; }
    std::error_code missing;
    if (!std::filesystem::exists(file, missing)) {
        publish_diagnostic(diagnostics, DiagnosticLevel::Info,
                           "prefix cache: %s does not exist yet; it is written at a clean stop",
                           file.string().c_str());
        return;
    }
    const auto started       = std::chrono::steady_clock::now();
    const std::uint32_t kept = store.load_file(file, identity);
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    if (kept == 0) {
        publish_diagnostic(diagnostics, DiagnosticLevel::Warning,
                           "prefix cache not restored: %s holds no image of this build, model and "
                           "configuration",
                           file.string().c_str());
        return;
    }
    std::error_code unknown;
    const auto bytes = std::filesystem::file_size(file, unknown);
    publish_diagnostic(diagnostics, DiagnosticLevel::Info,
                       "prefix cache restored: %u image%s from %.1f MiB in %.1f s", kept,
                       kept == 1 ? "" : "s",
                       unknown ? 0.0 : static_cast<double>(bytes) / 1048576.0, seconds);
}

template <class Store>
void save_prefix_cache(Store& store, const std::filesystem::path& file, std::string_view identity,
                       const PrefixCacheSaveControl& control,
                       const DiagnosticObserver& diagnostics) {
    const auto started                       = std::chrono::steady_clock::now();
    const std::optional<std::uint32_t> saved = store.save_file(file, identity, control);
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    if (!saved) {
        publish_diagnostic(diagnostics, DiagnosticLevel::Warning,
                           "prefix cache not saved: the save failed or was abandoned");
        return;
    }
    std::error_code unknown;
    const auto bytes = std::filesystem::file_size(file, unknown);
    publish_diagnostic(diagnostics, DiagnosticLevel::Info,
                       "prefix cache saved: %u image%s, %.1f MiB in %.1f s", *saved,
                       *saved == 1 ? "" : "s",
                       unknown ? 0.0 : static_cast<double>(bytes) / 1048576.0, seconds);
}

// Each retirement touches the image or saves a new one. Under pressure the last
// sequences retired have the best chance to survive, irrespective of lane number.
template <class Slots, class Retire>
void retire_in_use_order(const Slots& slots, Retire retire) {
    std::vector<std::uint32_t> order;
    order.reserve(slots.size());
    for (std::uint32_t s = 0; s < slots.size(); ++s) { order.push_back(s); }
    std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) {
        return slots[a].last_used < slots[b].last_used;
    });
    for (auto s : order) { retire(s); }
}

// A clean stop retires live sequences before writing either cache. No exception may escape
// the worker at shutdown. A read-only disk tier alone needs neither the copies nor the writes.
template <class Store, class Retire>
void persist_context_cache(Store& store, const std::filesystem::path& file,
                           std::string_view identity, const PrefixCacheSaveControl& control,
                           const DiagnosticObserver& diagnostics, Retire retire) noexcept {
    if (file.empty() && !store.writes_to_disk()) { return; }
    if (!store.enabled()) {
        publish_diagnostic(diagnostics, DiagnosticLevel::Warning,
                           "context cache not saved at the stop: no host pages available");
        return;
    }
    try {
        retire();
        if (!file.empty()) { save_prefix_cache(store, file, identity, control, diagnostics); }
        if (!store.writes_to_disk()) { return; }
        const auto result = store.spill_to_disk();
        publish_diagnostic(diagnostics, DiagnosticLevel::Info,
                           "disk tier: %u image%s, %.1f MiB written at the stop, "
                           "%u skipped by cache budgets, %.1f MiB on disk",
                           result.written, result.written == 1 ? "" : "s",
                           double(result.bytes) / 1048576, result.limited,
                           double(store.disk_used()) / 1048576);
        if (result.failed != 0) {
            publish_diagnostic(diagnostics, DiagnosticLevel::Warning,
                               "disk tier: %u image write%s failed at the stop. Check free space "
                               "and write access under --disk-kv-path",
                               result.failed, result.failed == 1 ? "" : "s");
        }
    } catch (const std::exception& error) {
        publish_diagnostic(diagnostics, DiagnosticLevel::Warning,
                           "context cache save interrupted at the stop: %s", error.what());
    } catch (...) {
        publish_diagnostic(diagnostics, DiagnosticLevel::Warning,
                           "context cache save interrupted at the stop");
    }
}

} // namespace ninfer::runtime
