// The own families' context cache (runtime/engine/context_image_store.h): the host budget and its
// retention order, the disk tier's spill, read-back and startup scan, session slot
// records, the prefix cache file and its build identity, and where a prompt's message checkpoint
// lies. Images here are byte patterns of a fake executor; the families' probes check real state.

#include "core/host_copy.h"
#include "core/host_page_feeder.h"
#include "core/mapped_host_copy.h"
#include "core/vmm.h"
#include "cuda_availability.h"
#include "ninfer/request.h"
#include "runtime/engine/context_image_store.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <future>
#include <iostream>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>
#ifndef _WIN32
#    include <fcntl.h>
#    include <sys/stat.h>
#    include <unistd.h>
#endif

namespace {

using ninfer::HostCopyRefused;
using ninfer::PrefixCacheSaveControl;
using ninfer::PrefixReusePath;
using ninfer::TokenId;
using ninfer::runtime::prefix_cache::TapHint;
using ninfer::runtime::prefix_cache::TapHintKind;
using ninfer::runtime::ContextImageIdentity;
using ninfer::runtime::ContextImageStore;
using ninfer::runtime::ContextImageStoreOptions;
using ninfer::runtime::ContextMediaMark;
using ninfer::runtime::ImageAdmission;
using ninfer::runtime::MessageCheckpoint;

int failures = 0;

void check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        ++failures;
    }
}

struct Header {
    std::uint32_t position = 0;
};
using Store = ContextImageStore<Header>;
constexpr std::uint64_t kPage = Store::kPageBytes;

// Three and a half pages plus a position's worth: an image spans four pages, the last one partly.
std::uint64_t image_bytes(std::uint32_t position) { return 3 * kPage + kPage / 2 + position; }

std::vector<TokenId> prompt(std::uint32_t count, TokenId first = 1) {
    std::vector<TokenId> out(count);
    for (std::uint32_t i = 0; i < count; ++i) { out[i] = first + TokenId(i); }
    return out;
}

std::byte pattern(std::uint32_t seed, std::uint64_t at) {
    return static_cast<std::byte>((at * 2654435761ULL + seed) >> 7);
}

// The lineage of a sequence that has saved and loaded nothing before.
Store::Lineage& own() {
    static Store::Lineage lineage;
    lineage = {};
    return lineage;
}

// The fake executor's save of a sequence at `position`: its bytes follow `seed`.
auto save(std::uint32_t position, std::uint32_t seed) {
    return [=](std::span<std::byte* const> pages, std::size_t page_bytes, std::size_t first) {
        const std::uint64_t bytes = image_bytes(position);
        for (std::uint64_t at = first * page_bytes; at < bytes; ++at) {
            pages[at / page_bytes][at % page_bytes] = pattern(seed, at);
        }
        return Header{.position = position};
    };
}

// Whether the store loads the image of `tokens` back with `seed`'s bytes at `position`.
bool loads(Store& store, const std::vector<TokenId>& tokens, std::uint32_t position,
           std::uint32_t seed) {
    bool same        = true;
    const auto bytes = store.load(
        tokens, {}, own(),
        [&](const Header& header, std::span<std::byte* const> pages, std::size_t pb, std::size_t) {
            same = header.position == position;
            for (std::uint64_t at = 0; same && at < image_bytes(position); ++at) {
                same = pages[at / pb][at % pb] == pattern(seed, at);
            }
        });
    return bytes && *bytes == image_bytes(position) && same;
}

std::filesystem::path scratch() {
    const auto root = std::filesystem::temp_directory_path() /
                      ("ninfer_context_image_store_" + std::to_string(std::random_device{}()));
    std::filesystem::remove_all(root);
    std::filesystem::create_directories(root);
    return root;
}

void configure(Store& store, std::uint64_t pages, const std::filesystem::path& disk,
               bool restore, const std::string& profile = "test-image3-profile") {
    ContextImageStoreOptions options;
    options.host_budget  = pages * kPage;
    options.host_reserve = 4 * kPage;
    options.disk_dir     = disk;
    options.disk_budget  = disk.empty() ? 0 : 64 * kPage;
    options.disk_restore = restore;
    store.configure(options, profile, image_bytes, {});
    store.pin_reserve();
}

std::size_t on_disk(const std::filesystem::path& dir) {
    std::size_t n = 0;
    for (const auto& entry : std::filesystem::directory_iterator(dir)) {
        n += entry.path().extension() == ".img";
    }
    return n;
}

// Every file in the tier belongs to an image the store still holds, and the accounting matches
// the files. Call after settle_writes(): while a write is in flight its file may not exist yet.
void check_disk_files_match(Store& store, const std::filesystem::path& dir) {
    std::unordered_set<std::filesystem::path> referenced;
    std::uint64_t bytes = 0;
    for (const auto& image : store.images()) {
        if (image.file.empty()) { continue; }
        referenced.insert(image.file);
        std::error_code ec;
        const auto size = std::filesystem::file_size(image.file, ec);
        if (!ec) { bytes += size; }
    }
    std::unordered_set<std::filesystem::path> files;
    for (const auto& entry : std::filesystem::directory_iterator(dir)) {
        if (entry.path().extension() == ".img") { files.insert(entry.path()); }
    }
    check(files == referenced, "no disk file is left without an image");
    check(store.disk_used() == bytes, "disk accounting matches the files on disk");
}

void check_prefix_paths() {
    Store store;
    configure(store, 20, {}, false);
    const auto any = [](const auto&) { return true; };
    const auto add = [&](const std::vector<TokenId>& tokens, std::vector<ContextMediaMark> media) {
        const auto n = static_cast<std::uint32_t>(tokens.size());
        check(store.put(tokens, media, PrefixReusePath::PrivateEndpoint, n, own(), save(n, n))
                  .has_value(), "store a distinct branch");
    };
    auto a = prompt(207);
    auto b = a;
    b[203] = -1;
    const auto base = prompt(72);
    const std::vector<ContextMediaMark> left{{90, 8, 41}}, right{{90, 8, 42}};
    add(a, left);
    add(b, left);
    check(store.put(base, {}, PrefixReusePath::PrivateLongAnchor, 72, own(), save(72, 72),
                    ImageAdmission::BestEffort, {}, {}, 11).has_value(),
          "save an anchor for a request that later disconnects");
    check(!store.put(base, {}, PrefixReusePath::PrivateLongAnchor, 72, own(), save(72, 72),
                     ImageAdmission::BestEffort, {}, {}, 12) &&
              store.best(a, left, true, any, 11).second == 72 &&
              store.best(a, left, true, any, 12).second == 0,
          "an existing or deeper sibling image must not count as a new save on cancellation");
    add(b, right);
    check(store.best(b, left, false, any).second == 72 &&
              store.matched(b, left, false, 0, any) == 206,
          "an exact match up to logits is longer than its resumable image");
    check(store.best(b, right, true, any).second == b.size(),
          "a branched read can resume at the end of its matching media path");
    check(store.best(a, right, true, any).second == 72 &&
              store.matched(a, right, true, 0, any) == 203,
          "a media mismatch does not hide a different branch with compatible media");
    store.drop_if([&](const auto& image) { return image.tokens == b; });
    check(store.matched(b, right, true, 0, any) == 90 && store.index(base, {}) &&
              store.best(a, left, true, any).second == a.size(),
          "compaction removes stale edges and preserves surviving checkpoints");
    add(b, right);
    check(store.matched(b, right, true, 0, any) == b.size(),
          "a new branch can split a surviving path again");
}

void check_image_cost() {
    ninfer::runtime::prefix_cache::ImageCost price;
    constexpr auto bytes = 120000000U;
    check(price.pays(110, 0, bytes) && !price.pays(110, 20, bytes),
          "a branch saves only the work after the previous checkpoint");
    price.set_transfer_rates({.h2d = 24, .d2h = 4, .spread = 0.1});
    check(!price.pays(110, 0, bytes) && price.pays(180, 0, bytes),
          "a slower save raises the break-even point");
    check(price.pays(110, 20, bytes, 60000000, 100000000) &&
              !price.pays(110, 20, bytes, 0, 100000000),
          "a waiting reader replaces a shorter restore but still pays for private state");
    price.set_transfer_rates({.h2d = 48, .d2h = 48, .spread = 0.5});
    price.observe_prefill(0, 100);
    price.observe_prefill(4096, 0);
    check(!price.pays(110, 0, bytes), "ignore noisy probes and empty samples");
    price.observe_prefill(2048, 2.048);
    check(price.pays(36, 0, bytes) && !price.pays(36, 2, bytes),
          "a slower prompt pays for a shorter branch");
    for (int i = 0; i < 80; ++i) { price.observe_prefill(2048, 0.2048); }
    check(!price.pays(180, 0, bytes), "recent prompt work outweighs an old observation");
}

void check_departures() {
    const auto a = prompt(3081);
    auto b = a;
    ++b[2049];
    const std::vector<ContextMediaMark> x{{1025, 64, 10}}, y{{1025, 64, 11}};
    for (bool reverse : {false, true}) {
        const auto& first = reverse ? a : b;
        const auto& second = reverse ? b : a;
        check(Store::common_prefix(first, x, second, x, false) == 2049,
              "an edit one token into the next page must keep that token");
        check(Store::common_prefix(first, x, second, y, false) == 1025 &&
                  Store::common_prefix(first, {}, second, x, false) == 1025,
              "equal placeholder tokens cannot identify an image");
    }
    check(Store::common_prefix(a, {}, a, {}, false) == 3080 &&
              Store::common_prefix(a, {}, a, {}, true) == 3081,
          "only a branched read can resume at the entire prompt");
    struct Peer {
        std::uint32_t prefilled = 0, anchor_at = 3081;
        std::vector<std::uint32_t> shared_at{};
        std::vector<ContextMediaMark> media{};
    };
    for (bool reverse : {false, true}) {
        Peer first, second;
        (reverse ? first : second).shared_at = {1500};
        auto pays = [](auto at, auto from) { return at - from >= 1024; };
        Store::plan_peer(first, second, 1500, 1024, 2048, pays);
        check(first.shared_at != second.shared_at, "a fixed grid must skip a partial first step");
        Store::plan_peer(first, second, 1500, 1024, 0, pays);
        Store::plan_peer(second, first, 1500, 1024, 0, pays);
        Store::plan_peer(first, second, 2200, 1024, 0, pays);
        check(first.shared_at == std::vector<std::uint32_t>{1500} &&
                  first.shared_at == second.shared_at,
              "share a first-step fork once and price the next cut from that fork");
    }
    // Two questions agree on the first digit of an entry number. The third
    // differs one token earlier. A prediction must still serve that reader.
    auto next = a;
    ++next[2048];
    const auto predicted = Store::predicted_departure(
        Store::common_prefix(a, {}, b, {}, false), 1024, 3081, 128, 0, {}, {});
    check(predicted > 1024 && predicted <= Store::common_prefix(a, {}, next, {}, false),
          "a partial number must not lock out the next sibling");
    check(Store::predicted_departure(1535, 1280, 3081, 128, 0, {}, {}) == 1535 &&
              !Store::predicted_departure(1535, 1280, 3081, 128, 512, {}, {}) &&
              Store::predicted_departure(2049, 0, 3081, 128, 0, x, {}) == 2048,
          "a prediction can use a partial grain only outside a fixed grid");
    check(Store::departure_point(2049, 0, 3081, 128, 0, x, {}) == 2049 &&
              Store::departure_point(2049, 0, 3081, 128, 512, x, {}) == 2048 &&
              Store::departure_point(1060, 0, 3081, 128, 0, x, {}) == 1025 &&
              !Store::departure_point(2049, 2048, 3081, 128, 0, x, {}),
          "only useful, media-safe checkpoints can split a prompt");
}

void check_branch_history() {
    Store store;
    configure(store, 8, {}, false);
    const auto tokens = prompt(4096);
    auto changed = tokens;
    ++changed[2000];
    const std::vector<ContextMediaMark> media{{128, 128, 10}}, other{{128, 128, 11}};
    using ninfer::runtime::prefix_cache::block_lookup_hashes;
    const auto recall = [&](const auto& text, const auto& marks, unsigned at, unsigned id,
                            unsigned grid = 0) {
        return store.remember_departure(text, block_lookup_hashes(text, {}), marks, {id, 0},
                                        at, 0, 4096, 256, grid, {}, {});
    };
    check(recall(tokens, media, 2317, 1) == 2317 &&
              recall(tokens, media, 0, 1) == 2317 && store.images().empty(),
          "a branch hint can survive without retaining an image");
    check(!recall(changed, media, 0, 1) && !recall(tokens, other, 0, 1) &&
              !recall(tokens, media, 0, 2), "isolate token, media and adapter histories");
    check(!recall(tokens, media, 0, 1, 4096), "a remembered branch must fit the executor grid");
    store.clear_history();
    check(!recall(tokens, media, 0, 1), "reset the history with the image cache");
    const auto ask = [&](const auto& text, const auto& marks, unsigned id, unsigned grid) {
        return store.remember_departure(text, block_lookup_hashes(text, {}), marks, {id, 0},
                                        0, 0, 4096, 256, grid, {}, {},
                                        {{1024, 2048, 3072}});
    };
    check(!ask(tokens, media, 1, 0) && !ask(tokens, other, 1, 0) &&
              !ask(tokens, media, 2, 0), "grid demand must include media and execution identity");
    check(!ask(tokens, media, 1, 4096) && ask(changed, media, 1, 0) == 1024 &&
              ask(tokens, media, 1, 2048) == 2048 && store.images().empty(),
          "proposals respect the fixed executor grid and do not retain state");
}

void check_host_image_count() {
    Store no_pages;
    ContextImageStoreOptions limits;
    limits.image_limit = 3;
    limits.host_budget = 0;
    no_pages.configure(limits, "empty", image_bytes, {});
    check(!no_pages.enabled(), "an image needs room for KV as well as a state");
    for (const auto count : {0U, 1U, 2U}) {
        Store store;
        ContextImageStoreOptions options;
        options.host_budget = 32 * kPage;
        options.image_limit = count;
        store.configure(options, "limited", image_bytes, {});
        for (auto seed : {1U, 2U, 3U}) {
            const auto text = prompt(100, seed);
            const auto added = store.put(text, {}, PrefixReusePath::PrivateEndpoint, 100,
                                         own(), save(100, 1));
            check(bool(added) == (count > 0) && store.images().size() == std::min(count, seed),
                  "an image cap must hold even with free pages");
        }
    }
}

void check_rebuild_cost() {
    for (bool rebuild : {false, true}) {
        Store store;
        ContextImageStoreOptions options;
        options.host_budget = 8 * kPage;
        options.value_aware_demote = rebuild;
        store.configure(options, "rebuild", image_bytes, {});
        const auto long_turn = prompt(220, 1), short_turn = prompt(100, 2), next = prompt(230, 3);
        const auto put = [&](const auto& text) {
            const auto n = static_cast<std::uint32_t>(text.size());
            return store.put(text, {}, PrefixReusePath::PrivateEndpoint, n, own(), save(n, 1));
        };
        check(put(long_turn) && put(short_turn) && put(next) &&
                  store.index(long_turn, {}).has_value() == rebuild &&
                  store.index(short_turn, {}).has_value() != rebuild,
              "only the requested rebuild policy protects a longer cold image");
        struct Candidate {
            std::uint64_t last_used;
            ninfer::runtime::prefix_cache::SessionTarget session;
            std::vector<TokenId> fed, anchor;
            bool disposable;
        };
        Candidate a{1, {}, long_turn, {}, false}, b{2, {}, next, short_turn, true};
        check(store.colder_slot(b, a, 2) == rebuild,
              "a disposable reply can keep only its shorter anchor");
    }
}

void check_recency_eviction() {
    Store store;
    ContextImageStoreOptions options;
    options.host_budget = 8 * kPage;
    options.recency_eviction = true;
    store.configure(options, "recency", image_bytes, {});
    const auto a = prompt(100), b = prompt(100, 2), c = prompt(100, 3);
    const auto put = [&](const auto& tokens) {
        Store::Lineage writer;
        return store.put(tokens, {}, PrefixReusePath::PrivateEndpoint, 100, writer, save(100, 1));
    };
    check(put(a) && put(b), "two images fit");
    {
        Store::Lineage reader;
        for (int i = 0; i < 4; ++i) {
            check(store.load(b, {}, reader, [](auto&, auto, auto, std::size_t) {}).has_value(),
                  "repeatedly restore the second image");
        }
        check(store.load(a, {}, reader, [](auto&, auto, auto, std::size_t) {}).has_value(),
              "the first image has the latest hit");
    }
    check(put(c) && store.index(a, {}) && !store.index(b, {}) && store.index(c, {}),
          "only the least recently used state gives way despite its prior hits");
}

void check_rolling_demand() {
    for (const bool rolling : {false, true}) {
        for (const bool rewind : {false, true}) {
            Store store;
            ContextImageStoreOptions options;
            options.host_budget = 4 * kPage;
            options.rolling_retention = rolling;
            store.configure(options, "rolling", image_bytes, {});
            Store::Lineage lineage;
            const auto base = prompt(100);
            check(store.put(base, {}, PrefixReusePath::PrivateEndpoint, 100, lineage, save(100, 1))
                      .has_value(), "a single checkpoint fits");
            check(store.load(base, {}, lineage, [](auto&, auto, auto, std::size_t) {}).has_value(),
                  "the first turn resumes the stored state");
            auto longer = prompt(200);
            if (rewind) {
                store.trim(lineage, 99);
                longer[99] += 1;
            }
            const auto kept = store.put(longer, {}, PrefixReusePath::PrivateEndpoint, 200,
                                        lineage, save(200, 2));
            const bool advance = rolling && !rewind;
            check(kept.has_value() == advance && store.index(base, {}).has_value() != advance,
                  "only an exact rolling extension can replace the last hot checkpoint");
            if (advance) {
                check(!store.put(prompt(300, 3), {}, PrefixReusePath::PrivateEndpoint, 300,
                                 own(), save(300, 3)), "the successor keeps the inherited hit");
                check(loads(store, longer, 200, 2), "the longer state is intact under pressure");
            }
        }
    }
}

void check_edited_session_pressure() {
    enum class Turn { Edit, Off, Expired, Same };
    for (const auto turn : {Turn::Edit, Turn::Off, Turn::Expired, Turn::Same}) {
        const bool release = turn != Turn::Off;
        Store store;
        ContextImageStoreOptions options;
        options.host_budget = 8 * kPage;
        options.release_diverged_checkpoints = release;
        store.configure(options, "edited", image_bytes, {});
        auto a = prompt(100), b = a, c = prompt(100, 3);
        if (turn != Turn::Same) { b[80] += 1; }
        using ninfer::runtime::prefix_cache::block_lookup_hashes;
        const std::uint64_t extra = 33;
        const auto hashes = block_lookup_hashes(b, std::span(&extra, 1));
        ninfer::runtime::prefix_cache::SessionTarget first, next;
        const auto put = [&](const auto& tokens, const auto& tag) {
            return store.put(tokens, {}, PrefixReusePath::PrivateEndpoint, 100, own(), save(100, 1),
                             ImageAdmission::BestEffort, {}, tag).has_value();
        };
        // An image completed its first block during generation. The next
        // request has the same media and adapter key in a prepared block.
        store.publish_session("one", 1, first, true, a, {}, 48, extra);
        check(put(c, nullptr) && put(a, first), "store two sessions");
        {
            Store::Lineage reader;
            check(store.load(a, {}, reader, [](auto&, auto, auto, std::size_t) {}).has_value(),
                  "keep demand on the first branch");
        }
        if (turn == Turn::Expired) {
            for (int i = 0; i < 8; ++i) { store.admitted(); }
        }
        store.publish_session("one", 2, next, true, b, hashes, 100, extra);
        struct Candidate {
            std::uint64_t last_used;
            ninfer::runtime::prefix_cache::SessionTarget session;
            std::vector<TokenId> fed, anchor;
            bool disposable = false;
        };
        Candidate old{1, first, a, {}}, unused{0, {}, {}, {}};
        check(store.colder_slot(unused, old, 2) && !store.colder_slot(old, unused, 2),
              "use an empty slot before reclaiming an edited checkpoint");
        const auto replacement = prompt(100, 4);
        const bool stale = turn == Turn::Edit;
        check(put(replacement, nullptr) && store.index(a, {}).has_value() != stale &&
                  store.index(c, {}).has_value() == stale,
              "an exclusive edit can replace the old hot image only when requested");
    }
}

void check_session_pressure() {
    struct Slot {
        std::uint64_t last_used;
        ninfer::runtime::prefix_cache::SessionTarget session;
        std::vector<TokenId> fed, anchor;
        bool disposable = false;
    };
    for (bool expired : {false, true}) {
        Store store;
        configure(store, 8, {}, false);
        Slot first{1}, second{2};
        const auto a = prompt(100), b = prompt(100, 2), c = prompt(100, 3);
        store.publish_session("one", 3, first.session);
        store.publish_session("one", 2, second.session);
        check(store.colder_slot(second, first, 2), "a late request must stay anonymous");
        const auto put = [&](const auto& tokens, const auto& tag) {
            return store.put(tokens, {}, PrefixReusePath::PrivateEndpoint, 100, own(), save(100, 1),
                             ImageAdmission::BestEffort, {}, tag).has_value();
        };
        check(put(a, first.session) && put(b, second.session), "two exact images fit");
        Slot same{3};
        store.publish_session("two", 4, same.session);
        check(!put(a, same.session), "another owner shares the same stored bytes");
        store.publish_session("one", 5, second.session);
        for (int i = 0; i < (expired ? 8 : 7); ++i) { store.admitted(); }
        check(put(c, nullptr), "a name alone cannot refuse admission");
        check(store.index(a, {}).has_value() != expired &&
                  store.index(b, {}).has_value() == expired && store.host_used() == 8 * kPage,
              "only the remaining live owner protects the shared image under pressure");
    }
}

void check_host_budget() {
    // Two images fit in eight pages; a third drops the least recently used without a disk tier.
    Store store;
    configure(store, 8, {}, false);
    const auto a = prompt(100), b = prompt(200), c = prompt(300);
    struct Reader {
        const std::vector<TokenId>& prompt_tokens;
        std::vector<std::uint32_t> shared_at;
        std::uint32_t prefilled = 0, reused = 0;
        std::vector<ContextMediaMark> media{};
    };
    Reader reader{c, {100, 200}}, peer{c, {100, 200}};
    peer.prefilled = 100;
    check(store.waiting_for_prefix(reader, peer), "wait through an earlier checkpoint");
    reader.prefilled = 1;
    check(!store.waiting_for_prefix(reader, peer), "never replace a started suffix");
    reader.prefilled = reader.reused = 100;
    auto edited = c;
    edited[150] += 1;
    check(store.waiting_for_prefix(reader, peer) &&
              !store.waiting_for_prefix(reader, Reader{edited, {100, 200}}),
          "wait only through matching tokens");
    peer.media = {{135, 32, 1}};
    reader.media = {{135, 32, 2}};
    check(!store.waiting_for_prefix(reader, peer), "never wait for a different image");
    reader.media = peer.media;
    check(store.waiting_for_prefix(reader, peer), "equal media can share the next checkpoint");
    peer.prefilled = 200;
    check(!store.waiting_for_prefix(reader, peer), "the deepest common checkpoint is ready");
    check(store.put(a, {}, PrefixReusePath::PrivateEndpoint, 100, own(), save(100, 1)).has_value(),
          "first image stored");
    const auto admission = store.publication();
    check(store.put(b, {}, PrefixReusePath::PrivateEndpoint, 200, own(), save(200, 2)).has_value(),
          "second image stored");
    const auto published = store.publication();
    check(published != admission, "a new prefix can improve the admission match");
    check(!store.put(b, {}, PrefixReusePath::PrivateEndpoint, 200, own(), save(200, 9)).has_value(),
          "an image of a held prefix is not stored twice");
    check(loads(store, a, 100, 1), "first image reads back");
    check(store.publication() == published, "a duplicate or read needs no new prefix search");
    check(store.put(c, {}, PrefixReusePath::PrivateEndpoint, 300, own(), save(300, 3)).has_value(),
          "third image stored");
    check(store.host_used() == 8 * kPage, "the images fill the budget");
    check(!store.index(b, {}).has_value(), "the least recently used image is dropped");
    check(loads(store, a, 100, 1) && loads(store, c, 300, 3), "the kept images read back");
}

// A forced read has to admit an image even when every resident has hits.
void check_retention(const std::filesystem::path& root) {
    const auto a = prompt(100), b = prompt(200, 3), c = prompt(300, 7);
    const auto put = [](Store& store, const auto& tokens) {
        const auto n = static_cast<std::uint32_t>(tokens.size());
        Store::Lineage writer;
        return store.put(tokens, {}, PrefixReusePath::PrivateEndpoint, n, writer, save(n, n));
    };
    const auto read = [](Store& store, const auto& tokens, Store::Lineage& lineage) {
        check(store.load(tokens, {}, lineage, [](auto&, auto, auto, std::size_t) {}).has_value(),
              "a requested image restores");
    };
    for (bool branch : {false, true}) {
        Store store;
        configure(store, 8, root / (branch ? "branches" : "hits"), true);
        put(store, c);
        put(store, a);
        put(store, b);
        Store::Lineage first, second, other;
        read(store, a, first);
        read(store, a, branch ? second : first);
        read(store, b, other);
        if (branch) {
            read(store, b, other);
            read(store, b, other);
        }
        read(store, c, other);
        const auto kept = store.index(a, {}), spilled = store.index(b, {});
        check(kept && spilled && !store.images()[*kept].pages.empty() &&
                  store.images()[*spilled].pages.empty(),
              branch ? "two active branches beat more hits on one branch"
                     : "more restores beat a newer single restore");
    }
    {
        Store store;
        configure(store, 4, {}, false);
        put(store, a);
        Store::Lineage first, second;
        read(store, a, first);
        read(store, a, second);
        check(!put(store, b) && store.index(a, {}), "a new tail cannot displace a hot fork");
        for (int i = 0; i < 32 && !store.index(b, {}); ++i) { put(store, b); }
        check(!store.index(a, {}) && loads(store, b, 200, 200),
              "even live votes and repeated hits expire under new demand");
    }
    {
        // The image a request chose is the oldest and nobody restored it yet: the state its slot
        // leaves is saved in another one's place.
        Store store;
        configure(store, 8, {}, false);
        put(store, a);
        put(store, b);
        const auto chosen = store.index(a, {});
        if (!chosen) { throw std::runtime_error("missing prefix"); }
        const auto guard = store.protect(*chosen);
        put(store, c);
        check(loads(store, a, 100, 100) && !store.index(b, {}) && store.index(c, {}),
              "a chosen image outlives the saves before its restore");
    }
    {
        Store store;
        configure(store, 8, {}, false);
        put(store, a);
        const auto index = store.index(a, {});
        if (!index) { throw std::runtime_error("missing prefix"); }
        const auto held = store.images()[*index].anchor;
        Store::Lineage path;
        read(store, a, path);
        (void)store.put(prompt(120), {}, PrefixReusePath::PrivateLongAnchor, 120, path, save(120, 1));
        (void)store.put(prompt(140), {}, PrefixReusePath::PrivateEndpoint, 140, path, save(140, 2));
        path = {};
        check(held && std::ranges::count_if(held->branches, [](const auto& w) {
                  return !w.expired();
              }) == 1, "successive checkpoints on one branch hold one vote");
        store.drop_if([](const Store::Image& image) { return image.header.position > 100; });
        check(std::ranges::all_of(held->branches, [](const auto& w) { return w.expired(); }),
              "removing the last tail releases its vote");
    }
}

void check_pinned_block() {
    // The CPU and every device read and write one pinned block, across the parts of its memory.
    int devices = 0;
    check(cudaGetDeviceCount(&devices) == cudaSuccess && devices > 0, "a device answers");
    constexpr std::size_t kBytes = 3 * kPage / 2;
    std::vector<void*> memory(static_cast<std::size_t>(devices));
    for (int device = 0; device < devices; ++device) {
        check(cudaSetDevice(device) == cudaSuccess &&
                  cudaMalloc(&memory[static_cast<std::size_t>(device)], kBytes) == cudaSuccess,
              "device memory for the pinned block's copies");
    }
    // Drivers of CUDA 13 make the memory that holds no launch up; the caches grow in it.
    int driver = 0;
    check(cudaDriverGetVersion(&driver) == cudaSuccess, "the driver has a version");
    const bool beside = ninfer::HostPages::pins_beside_work();
    std::cout << "pinned blocks: " << (beside ? "the driver's" : "registered") << '\n';
    check(beside == (ninfer::vmm::HostBlock::create(kBytes) != nullptr) &&
              (beside || driver < 13000 || ninfer::serialized_copy_queue() ||
               !ninfer::vmm::supported(0)),
          "a current driver makes the pinned blocks");
    const auto block = ninfer::HostPages::allocate_pinned(2 * kBytes);
    const std::span<std::byte> bytes(block->data(), block->size());
    check(bytes.size() == 2 * kBytes &&
              std::ranges::all_of(bytes, [](std::byte value) { return value == std::byte{0}; }),
          "a new pinned block is zeroed");
    for (int device = 0; device < devices; ++device) {
        for (std::size_t i = 0; i < kBytes; ++i) {
            bytes[i] = static_cast<std::byte>(i * 31 + i / 4096 + static_cast<std::size_t>(device));
        }
        std::ranges::fill(bytes.subspan(kBytes), std::byte{0});
        void* const there = memory[static_cast<std::size_t>(device)];
        cudaStream_t stream{};
        check(cudaSetDevice(device) == cudaSuccess && cudaStreamCreate(&stream) == cudaSuccess &&
                  cudaMemcpyAsync(there, bytes.data(), kBytes, cudaMemcpyHostToDevice, stream) ==
                      cudaSuccess &&
                  cudaMemcpyAsync(bytes.data() + kBytes, there, kBytes, cudaMemcpyDeviceToHost,
                                  stream) == cudaSuccess &&
                  cudaStreamSynchronize(stream) == cudaSuccess,
              "a device copies the pinned block both ways");
        check(std::ranges::equal(bytes.first(kBytes), bytes.subspan(kBytes)),
              "the copies return the bytes");
        (void)cudaStreamDestroy(stream);
        (void)cudaFree(there);
    }
    check(cudaSetDevice(0) == cudaSuccess, "cudaSetDevice");
}

void check_feeder() {
    // Blocks arrive in the order asked, zeroed and pinned; a refusal forgets those asked after it.
    const auto bind = [] {
        if (cudaSetDevice(0) != cudaSuccess) { throw std::runtime_error("cudaSetDevice"); }
    };
    ninfer::HostPageFeeder feeder(bind);
    for (const std::size_t pages : {1, 3, 2}) { feeder.ask(pages * kPage); }
    auto blocks = feeder.take(4 * kPage);
    check(blocks.size() >= 2 && blocks[0]->size() == kPage && blocks[1]->size() == 3 * kPage,
          "the feeder waits for the bytes the owner needs");
    for (auto& block : feeder.take(feeder.outstanding())) { blocks.push_back(std::move(block)); }
    check(blocks.size() == 3 && blocks[2]->size() == 2 * kPage && feeder.outstanding() == 0,
          "every block arrives once, in order");
    unsigned flags = 0;
    check(cudaHostGetFlags(&flags, blocks[2]->data()) == cudaSuccess &&
              blocks[2]->data()[2 * kPage - 1] == std::byte{0},
          "a block is pinned and zeroed");
    {
        std::promise<void> asked;
        ninfer::HostPageFeeder short_of_memory([&, ready = asked.get_future().share()] {
            bind();
            ready.wait();
        });
        short_of_memory.ask(std::size_t{1} << 60);
        short_of_memory.ask(kPage);
        asked.set_value();
        check(short_of_memory.take(kPage).empty() && short_of_memory.refused() &&
                  !short_of_memory.refused() && short_of_memory.outstanding() == 0,
              "a refused block ends the wait and forgets the blocks after it");
    }
    feeder.ask(kPage);
    feeder.cancel();
    (void)feeder.take();
    check(feeder.outstanding() == 0, "a cancelled block leaves nothing outstanding");
}

void check_pin_behind() {
    // An image takes the reserve (4 pages); pin_behind()'s thread pins it back within a 10-page
    // budget, and the next image takes those pages.
    const auto a = prompt(100), b = prompt(200), c = prompt(300);
    const auto bind = [] {
        if (cudaSetDevice(0) != cudaSuccess) { throw std::runtime_error("cudaSetDevice"); }
    };
    {
        Store store;
        configure(store, 10, {}, false);
        store.pin_behind(bind);
        check(!store.wants_restock(), "a store without images has its reserve");
        (void)store.put(a, {}, PrefixReusePath::PrivateEndpoint, 100, own(), save(100, 1));
        check(store.host_held() == 8 * kPage && store.wants_restock(), "the reserve is asked for");
        store.settle_pins();
        check(store.host_used() == 4 * kPage && store.host_pinned() == 8 * kPage,
              "the store's thread pins the reserve back");
        (void)store.put(b, {}, PrefixReusePath::PrivateEndpoint, 200, own(), save(200, 2));
        store.settle_pins();
        check(store.host_used() == 8 * kPage && store.host_pinned() == 10 * kPage,
              "the store's thread pins no further than the budget");
        (void)store.put(c, {}, PrefixReusePath::PrivateEndpoint, 300, own(), save(300, 3));
        store.settle_pins();
        check(store.host_pinned() == 10 * kPage && !store.index(a, {}).has_value() &&
                  loads(store, b, 200, 2) && loads(store, c, 300, 3),
              "a full budget reuses the pages of the images it drops");
    }
    {
        Store store;
        configure(store, 10, {}, false);
        store.prepare_pages(8 * kPage);
        check(store.host_pinned() == 4 * kPage, "no page is pinned ahead without a pin thread");
        store.pin_behind(bind);
        store.prepare_pages(7 * kPage);
        store.settle_pins();
        check(store.host_pinned() == 7 * kPage, "the pages asked for come beside the free ones");
        store.prepare_pages(12 * kPage);
        store.settle_pins();
        check(store.host_pinned() == 10 * kPage, "the pages asked for stay within the host budget");
    }
    {
        // The images take the pages asked for them; the reserve comes back once less than half
        // of it is left.
        Store store;
        configure(store, 21, {}, false);
        store.pin_behind(bind);
        store.prepare_pages(8 * kPage);
        (void)store.put(a, {}, PrefixReusePath::PrivateEndpoint, 100, own(), save(100, 1));
        check(store.host_held() == 8 * kPage, "pages asked for two images are not asked for again");
        (void)store.put(b, {}, PrefixReusePath::PrivateEndpoint, 200, own(), save(200, 2));
        store.settle_pins();
        check(store.host_used() == 8 * kPage && store.host_pinned() == 12 * kPage,
              "the store holds its images' pages and the reserve");
    }
    {
        // A host without memory for more: the store keeps its pages and evicts within them.
        Store store;
        configure(store, 10, {}, false);
        store.pin_behind([] { throw std::runtime_error("no memory"); });
        for (const auto& [tokens, value] : {std::pair{&a, 1}, {&b, 2}, {&c, 3}}) {
            (void)store.put(*tokens, {}, PrefixReusePath::PrivateEndpoint,
                            static_cast<std::uint32_t>(tokens->size()), own(),
                            save(static_cast<std::uint32_t>(tokens->size()), value));
            store.restock();
            store.settle_pins();
        }
        check(store.enabled() && store.host_used() == 4 * kPage &&
                  store.host_pinned() == 4 * kPage && store.host_budget() == 4 * kPage &&
                  loads(store, c, 300, 3),
              "a refused store works within the pages it holds");
    }
    {
        // The pinned pages follow the images' largest total: the budget's other pages stay the
        // host's, and images that take given back pages pin nothing.
        Store store;
        configure(store, 21, {}, false);
        store.pin_behind(bind);
        (void)store.put(a, {}, PrefixReusePath::PrivateEndpoint, 100, own(), save(100, 1));
        (void)store.put(b, {}, PrefixReusePath::PrivateEndpoint, 200, own(), save(200, 2));
        store.restock();
        store.settle_pins();
        check(store.host_used() == 8 * kPage && store.host_pinned() == 13 * kPage,
              "a pause adds pages for images like the last ones, a quarter of the budget at most");
        store.drop_if([](const auto&) { return true; });
        (void)store.put(a, {}, PrefixReusePath::PrivateEndpoint, 100, own(), save(100, 1));
        (void)store.put(b, {}, PrefixReusePath::PrivateEndpoint, 200, own(), save(200, 2));
        store.restock();
        store.settle_pins();
        check(store.host_pinned() == 13 * kPage && loads(store, b, 200, 2),
              "later images take the pages of those the store let go");
    }
    {
        // Gone while its thread pins: the store stops and joins it.
        Store store;
        configure(store, 10, {}, false);
        store.pin_behind(bind);
        (void)store.put(a, {}, PrefixReusePath::PrivateEndpoint, 100, own(), save(100, 1));
        store.restock();
    }
    {
        // Shared GPU memory loses its room after startup: the thread is asked for nothing, and
        // the budget shrinks to the pinned pages.
        constexpr std::uint64_t kKept = std::uint64_t(1) << 30;
        std::uint64_t segment         = kKept + 64 * kPage;
        Store store;
        ContextImageStoreOptions options;
        options.host_budget  = 21 * kPage;
        options.host_reserve = 4 * kPage;
        options.pinnable     = [&segment, held = &store] {
            return std::optional<std::uint64_t>(segment - held->host_pinned());
        };
        store.configure(options, "test-image3-profile", image_bytes, {});
        check(store.pin_reserve() == 0, "a budget with room keeps all of it");
        store.pin_behind(bind);
        segment = kKept + 4 * kPage;
        (void)store.put(a, {}, PrefixReusePath::PrivateEndpoint, 100, own(), save(100, 1));
        store.restock();
        store.settle_pins();
        check(store.host_pinned() == 4 * kPage && store.host_budget() == 4 * kPage &&
                  loads(store, a, 100, 1),
              "without room the store's thread pins nothing and the budget shrinks");
    }
}

// A copy the driver refuses for want of memory runs again once its stream is empty; the second
// refusal is the caller's, and leaves no error behind that a kernel launch would report.
void check_refused_queue() {
    cudaStream_t stream = nullptr;
    if (cudaStreamCreate(&stream) != cudaSuccess) { throw std::runtime_error("cudaStreamCreate"); }
    const auto refused = [] {
        void* none = nullptr;
        return cudaMalloc(&none, std::size_t(1) << 60U);
    };
    check(refused() == cudaErrorMemoryAllocation, "an exabyte is refused for want of memory");
    int calls = 0;
    ninfer::queue_host_copy(stream, [&] { return ++calls == 1 ? refused() : cudaSuccess; });
    check(calls == 2 && cudaPeekAtLastError() == cudaSuccess, "a refused copy is queued again");
    calls       = 0;
    bool thrown = false;
    try {
        ninfer::queue_host_copy(stream, [&] {
            ++calls;
            return refused();
        });
    } catch (const std::bad_alloc&) { thrown = true; } // what recovers from those recovers from it
    check(thrown && calls == 2 && cudaPeekAtLastError() == cudaSuccess,
          "a copy refused twice is reported, and the thread's last error is clear");
    std::array<int, 4> state{1, 2, 3, 4};
    void* device = nullptr;
    check(cudaMalloc(&device, sizeof(state)) == cudaSuccess, "a small allocation");
    ninfer::copy_image_run(device, state.data(), sizeof(state), false, stream);
    ninfer::clear_state(device, 2 * sizeof(int), stream);
    ninfer::copy_image_run(device, state.data(), sizeof(state), true, stream);
    check(cudaStreamSynchronize(stream) == cudaSuccess && state == std::array<int, 4>{0, 0, 3, 4},
          "a run of a state is cleared");
    (void)cudaFree(device);
    (void)cudaStreamDestroy(stream);
}

// A refused copy costs the store that image alone where it had room for it: its pages are
// unpinned, the budget keeps what stays pinned, and later images are stored and read as before.
void check_refused_copies(const std::filesystem::path& root) {
    const auto a = prompt(100), b = prompt(200), c = prompt(300);
    const auto refuse_save = [](std::span<std::byte* const> pages, std::size_t page_bytes,
                                std::size_t) -> Header {
        std::memset(pages[0], 0, page_bytes);
        throw HostCopyRefused();
    };
    const auto refused_load = [](Store& store, const std::vector<TokenId>& tokens) {
        try {
            (void)store.load(tokens, {}, own(),
                             [](const Header&, std::span<std::byte* const>, std::size_t, std::size_t) {
                                 throw HostCopyRefused();
                             });
        } catch (const ninfer::RequestError& error) {
            return error.kind() == ninfer::RequestErrorKind::Unavailable;
        }
        return false;
    };
    std::vector<std::uint64_t> notices;
    const auto open = [&](Store& store, std::uint64_t pages, const std::filesystem::path& disk) {
        notices.clear();
        ContextImageStoreOptions options;
        options.host_budget  = pages * kPage;
        options.host_reserve = 4 * kPage;
        options.disk_dir     = disk;
        options.disk_budget  = disk.empty() ? 0 : 64 * kPage;
        options.disk_restore = !disk.empty();
        options.copy_refused = [&](std::uint64_t budget) { notices.push_back(budget); };
        store.configure(options, "test-image3-profile", image_bytes, {});
        store.pin_reserve();
    };
    {
        Store store;
        open(store, 12, {});
        check(store.put(a, {}, PrefixReusePath::PrivateEndpoint, 100, own(), save(100, 1)) &&
                  !store.put(b, {}, PrefixReusePath::PrivateEndpoint, 200, own(), refuse_save),
              "a refused save stores nothing");
        check(!store.index(b, {}) && store.host_used() == 4 * kPage &&
                  store.host_pinned() == 4 * kPage && store.host_budget() == 4 * kPage &&
                  notices == std::vector<std::uint64_t>{4 * kPage},
              "its pages are unpinned, and the budget keeps what the other images hold");
        check(store.index(a, {}).has_value(), "the other images stay");
        check(store.put(c, {}, PrefixReusePath::PrivateEndpoint, 300, own(), save(300, 3)) &&
                  loads(store, c, 300, 3) && !store.index(a, {}),
              "the next save runs within the smaller budget");
    }
    {
        Store store;
        open(store, 8, {});
        (void)store.put(a, {}, PrefixReusePath::PrivateEndpoint, 100, own(), save(100, 1));
        (void)store.put(b, {}, PrefixReusePath::PrivateEndpoint, 200, own(), save(200, 2));
        check(refused_load(store, a), "a refused load ends as an error of the request");
        check(!store.index(a, {}) && store.host_pinned() == 4 * kPage &&
                  store.host_budget() == 4 * kPage && notices.size() == 1 &&
                  loads(store, b, 200, 2),
              "the image leaves the host pages, the others stay");
        check(refused_load(store, b) && store.host_pinned() == 0 && store.host_budget() == 0 &&
                  !store.put(c, {}, PrefixReusePath::PrivateEndpoint, 300, own(), save(300, 3)),
              "a store without pages stores nothing");
    }
    {
        Store store;
        open(store, 8, root / "refused");
        (void)store.put(a, {}, PrefixReusePath::PrivateEndpoint, 100, own(), save(100, 1));
        (void)store.put(b, {}, PrefixReusePath::PrivateEndpoint, 200, own(), save(200, 2));
        check(refused_load(store, a) && store.index(a, {}) && loads(store, a, 100, 1),
              "with a disk tier the image of a refused load reads back from its file");
        const auto best = [&] { return store.best(a, {}, true, [](const auto&) { return true; }).second; };
        check(best() == a.size() && refused_load(store, a) && store.index(a, {}) &&
                  store.host_budget() == 0 && best() == 0 && store.copies_refused() == 2,
              "an image on disk that the smaller budget has no room for serves no prompt");
    }
}

// Where the platform reports what shared GPU memory can still lock (Windows and WSL2), the store
// pins only what leaves 1 GiB of it for the process's later pins, and its budget keeps only what
// it could pin.
void check_pinnable_room() {
    constexpr std::uint64_t kKept = std::uint64_t(1) << 30;
    const auto a = prompt(100), b = prompt(200);
    std::uint64_t segment = 0; // what shared GPU memory can lock beside the store's pins
    const auto configure_with_room = [&](Store& store, std::uint64_t budget_pages) {
        ContextImageStoreOptions options;
        options.host_budget  = budget_pages * kPage;
        options.host_reserve = 4 * kPage;
        options.pinnable     = [&segment, held = &store] {
            return std::optional<std::uint64_t>(segment - held->host_pinned());
        };
        store.configure(options, "test-image3-profile", image_bytes, {});
        return store.pin_reserve();
    };
    {
        // Room for six pages: the reserve pins four, the budget keeps two past it, and an image of
        // four pages goes when the next one needs its place.
        Store store;
        segment                 = kKept + 6 * kPage;
        const std::uint64_t cut = configure_with_room(store, 21);
        check(cut == 15 * kPage && store.host_budget() == 6 * kPage,
              "the budget keeps what shared GPU memory has room for");
        (void)store.put(a, {}, PrefixReusePath::PrivateEndpoint, 100, own(), save(100, 1));
        check(store.put(b, {}, PrefixReusePath::PrivateEndpoint, 200, own(),
                        save(200, 2)).has_value() &&
                  !store.index(a, {}).has_value() && loads(store, b, 200, 2) &&
                  store.host_pinned() == 4 * kPage,
              "the second image takes the pages of the first");
    }
    {
        // Room for three pages: the reserve pins three, and a four-page image does not fit.
        Store store;
        segment = kKept + 3 * kPage;
        check(configure_with_room(store, 21) == 18 * kPage && store.host_budget() == 3 * kPage &&
                  store.host_pinned() == 3 * kPage,
              "the reserve pins what has room");
        check(!store.put(a, {}, PrefixReusePath::PrivateEndpoint, 100, own(),
                         save(100, 1)).has_value(),
              "an image larger than the pinned pages is not stored");
    }
}

void check_disk_tier(const std::filesystem::path& root) {
    const auto dir = root / "disk";
    const auto a = prompt(100), b = prompt(200), c = prompt(300);
    {
        Store store;
        configure(store, 8, dir, false);
        (void)store.put(a, {}, PrefixReusePath::PrivateEndpoint, 100, own(), save(100, 1));
        (void)store.put(b, {}, PrefixReusePath::PrivateEndpoint, 200, own(), save(200, 2));
        (void)store.put(c, {}, PrefixReusePath::PrivateEndpoint, 300, own(), save(300, 3));
        check(on_disk(dir) >= 1 && store.disk_used() > image_bytes(100),
              "the least recently used image spills to the disk tier");
        check(store.host_used() <= 8 * kPage && store.host_pinned() <= 8 * kPage,
              "the evictions stay within the host budget");
        check(store.images().size() == 3, "a spilled image stays in the store");
        const auto [served, length] = store.best(a, {}, true, [](const auto&) { return true; });
        check(length == 0, "without restore a prompt does not resume from the disk tier");
        check(loads(store, a, 100, 1), "a spilled image reads back from its file");
        check(store.host_used() <= 8 * kPage, "reading it back stays within the budget");
        (void)store.spill_to_disk();
        check(on_disk(dir) == 3, "after a clean stop every image has its file");
    }
    {
        // A clean stop writes what only host pages hold.
        Store store;
        configure(store, 16, root / "stop", false);
        for (const auto* tokens : {&a, &b}) {
            const auto n = static_cast<std::uint32_t>(tokens->size());
            (void)store.put(*tokens, {}, PrefixReusePath::PrivateEndpoint, n, own(), save(n, n));
        }
        check(on_disk(root / "stop") == 0, "with room for the next image nothing is written");
        const auto spill = store.spill_to_disk();
        check(spill.written == 2 && spill.bytes > image_bytes(100) + image_bytes(200) &&
                  on_disk(root / "stop") == 2,
              "a clean stop writes the images only in host pages");
    }
    {
        // A restart with --disk-kv-restore finds what the previous run spilled.
        Store store;
        configure(store, 8, dir, true);
        check(store.images().size() == on_disk(dir), "the scan indexes every file");
        const auto [served, length] = store.best(a, {}, true, [](const auto&) { return true; });
        check(length == 100, "with restore a prompt resumes from the disk tier");
        check(loads(store, a, 100, 1), "the scanned image reads back");
    }
    {
        // Another profile's store reads none of those files.
        Store store;
        configure(store, 8, dir, true, "test-image3-other");
        check(store.images().empty(), "another profile's files are not indexed");
        check(on_disk(dir) == 3, "and stay for the store of their profile");
    }
    {
        // A run with a smaller context has no size for the longest image, which stays for the next
        // run that has.
        Store store;
        ContextImageStoreOptions options;
        options.host_budget  = 8 * kPage;
        options.host_reserve = 4 * kPage;
        options.disk_dir     = dir;
        options.disk_budget  = 64 * kPage;
        options.disk_restore = true;
        store.configure(
            options, "test-image3-profile",
            [](std::uint32_t position) { return position > 250 ? 0 : image_bytes(position); }, {});
        store.pin_reserve();
        check(store.images().size() == 2 && on_disk(dir) == 3,
              "an image past the run's context is not indexed and stays on disk");
    }
}

// A disk budget of one image, and one of less.
void check_disk_budget(const std::filesystem::path& root) {
    const auto dir        = root / "budget";
    const auto configured = [&](Store& store, std::uint64_t disk_pages) {
        ContextImageStoreOptions options;
        options.host_budget  = 8 * kPage;
        options.host_reserve = 4 * kPage;
        options.disk_dir     = dir;
        options.disk_budget  = disk_pages * kPage;
        options.disk_restore = true;
        store.configure(options, "test-image3-profile", image_bytes, {});
        store.pin_reserve();
    };
    {
        Store store;
        configured(store, 4);
        for (std::uint32_t i = 0; i < 12; ++i) {
            const auto tokens = prompt(100 + 10 * i, TokenId(i + 1));
            const auto n      = static_cast<std::uint32_t>(tokens.size());
            (void)store.put(tokens, {}, PrefixReusePath::PrivateEndpoint, n, own(), save(n, i + 1));
        }
        store.settle_writes();
        check_disk_files_match(store, dir);
        check(on_disk(dir) == 1, "the tier keeps the one file it has room for");
        store.drop_if([](const Store::Image&) { return true; });
        check(on_disk(dir) == 0 && store.disk_used() == 0 && store.host_used() == 0,
              "dropping every image leaves no file or accounting behind");
    }
    {
        Store store;
        configured(store, 1);
        const auto n = 100U;
        for (const TokenId first : {99, 98, 97}) {
            check(store
                      .put(prompt(n, first), {}, PrefixReusePath::PrivateEndpoint, n, own(),
                           save(n, std::uint32_t(first)))
                      .has_value(),
                  "an image past the disk budget stays in host memory");
        }
        store.settle_writes();
        check_disk_files_match(store, dir);
        check(on_disk(dir) == 0 && store.disk_used() == 0 && store.images().size() == 2,
              "an image past the disk budget leaves without a file");
        const auto spill = store.spill_to_disk();
        check(spill.limited == 2 && spill.failed == 0 && spill.written == 0,
              "an image larger than the disk budget does not count as a failed write");
    }
}

// A clean stop can find the configured directory gone. The worker must report this, keep
// the host image intact and account for no file. A later write can still use the image.
void check_stop(const std::filesystem::path& root) {
    using ninfer::Diagnostic;
    using ninfer::DiagnosticLevel;
    using ninfer::runtime::persist_context_cache;
    const auto dir = root / "stop-gone";
    Store store;
    configure(store, 16, dir, false);
    std::vector<Diagnostic> messages;
    const ninfer::DiagnosticObserver observer{
        .callback = [&](const Diagnostic& message) { messages.push_back(message); }};
    const auto tokens = prompt(100);
    std::filesystem::remove(dir);
    persist_context_cache(store, {}, {}, {}, observer, [&] {
        (void)store.put(tokens, {}, PrefixReusePath::PrivateEndpoint, 100, own(), save(100, 1));
    });
    check(store.disk_used() == 0 && loads(store, tokens, 100, 1) &&
              std::ranges::any_of(messages, [](const Diagnostic& message) {
                  return message.level == DiagnosticLevel::Warning &&
                         message.message.find("disk tier") != std::string::npos;
              }),
          "a failed stop write warns and leaves an intact host image");
    std::filesystem::create_directory(dir);
    messages.clear();
    persist_context_cache(store, {}, {}, {}, observer, [] {});
    check(on_disk(dir) == 1 && store.disk_used() > image_bytes(100) &&
              messages.size() == 1 && messages.front().level == DiagnosticLevel::Info,
          "a working disk tier writes the same image and reports success");
    messages.clear();
    persist_context_cache(store, {}, {}, {}, observer,
                          [] { throw std::runtime_error("retire failed"); });
    check(messages.size() == 1 && messages.front().level == DiagnosticLevel::Warning &&
              messages.front().message.find("retire failed") != std::string::npos,
          "a failed retirement reports the cause at a clean stop");
    Store off;
    configure(off, 8, {}, false);
    messages.clear();
    persist_context_cache(off, {}, {}, {}, observer, [] { check(false, "unexpected save"); });
    check(messages.empty(), "without a path the stop has no disk activity");
}

// The files of the images that the next one evicts are written before it comes.
void check_write_ahead(const std::filesystem::path& root) {
    const auto dir = root / "ahead";
    const auto put = [](Store& store, std::uint32_t n) {
        (void)store.put(prompt(n), {}, PrefixReusePath::PrivateEndpoint, n, own(), save(n, n));
    };
    const auto file = [&](const Store& store, std::uint32_t n) {
        const auto at = store.index(prompt(n), {});
        return at ? store.images()[*at].file : std::filesystem::path();
    };
    {
        Store store;
        configure(store, 8, dir, true);
        put(store, 100);
        store.settle_writes();
        check(on_disk(dir) == 0, "an image is not written while another one has room");
        put(store, 200);
        store.settle_writes();
        const auto first = store.index(prompt(100), {});
        check(first && store.images()[*first].pages.size() == 4 && !file(store, 100).empty() &&
                  file(store, 200).empty(),
              "the image that the next one evicts has its file while host pages hold it");
        const auto age = std::filesystem::last_write_time(file(store, 100));
        check(loads(store, prompt(100), 100, 100), "it is still served from its pages");
        store.settle_writes();
        put(store, 300);
        store.settle_writes();
        check_disk_files_match(store, dir);
        check(loads(store, prompt(100), 100, 100) && loads(store, prompt(200), 200, 200) &&
                  loads(store, prompt(300), 300, 300),
              "every image reads back, from host pages or its file");
        check(std::filesystem::last_write_time(file(store, 100)) == age,
              "an image with a file is not written again");
    }
    {
        // Files of an earlier run restore, and nothing is written.
        const std::size_t files = on_disk(dir);
        ContextImageStoreOptions options;
        options.host_budget  = 8 * kPage;
        options.host_reserve = 4 * kPage;
        options.disk_dir     = dir;
        options.disk_budget  = 64 * kPage;
        options.disk_restore = true;
        options.disk_write   = false;
        Store store;
        store.configure(options, "test-image3-profile", image_bytes, {});
        store.pin_reserve();
        for (const std::uint32_t n : {400U, 500U, 600U}) { put(store, n); }
        check(loads(store, prompt(100), 100, 100), "a read-only tier restores");
        store.drop_if([](const Store::Image& image) { return image.tokens.size() == 200; });
        check(!store.index(prompt(200), {}), "a dropped image is gone beside a read-only tier");
        ninfer::runtime::persist_context_cache(
            store, {}, {}, {}, {}, [] { check(false, "no retirement for a read-only tier"); });
        check(store.spill_to_disk().written == 0 && on_disk(dir) == files,
              "a read-only tier neither writes nor removes a file");
        check(!store.index(prompt(400), {}), "an image evicted beside a read-only tier is dropped");
    }
    {
        // One file fits the tier: that of an image which stays in host memory gives way.
        const auto one = root / "one";
        ContextImageStoreOptions options;
        options.host_budget  = 8 * kPage;
        options.host_reserve = 4 * kPage;
        options.disk_dir     = one;
        options.disk_budget  = 4 * kPage;
        options.disk_restore = true;
        Store store;
        store.configure(options, "test-image3-profile", image_bytes, {});
        store.pin_reserve();
        put(store, 100);
        put(store, 200);
        store.settle_writes();
        check(!file(store, 100).empty() && loads(store, prompt(100), 100, 100),
              "an image with a file is used again");
        put(store, 300);
        store.settle_writes();
        check(file(store, 100).empty() && loads(store, prompt(100), 100, 100) &&
                  loads(store, prompt(200), 200, 200),
              "the evicted image takes the place of a file whose image host memory keeps");
        check_disk_files_match(store, one);
    }
    for (const bool recent : {false, true}) {
        // Two images leave at once. Only one file fits.
        const auto two = root / (recent ? "two-recent" : "two");
        ContextImageStoreOptions options;
        options.host_budget  = 8 * kPage;
        options.host_reserve = 4 * kPage;
        options.disk_dir     = two;
        options.recency_eviction = recent;
        options.disk_budget  = 4 * kPage;
        options.disk_restore = true;
        const auto bytes     = [](std::uint32_t n) {
            return n < 1000 ? image_bytes(n) : 8 * kPage - 4096;
        };
        Store store;
        store.configure(options, "test-image3-profile", bytes, {});
        store.pin_reserve();
        put(store, 100);
        put(store, 200);
        if (recent) {
            check(loads(store, prompt(100), 100, 100) && loads(store, prompt(100), 100, 100) &&
                      loads(store, prompt(200), 200, 200),
                  "the most recent state has fewer hits");
        }
        (void)store.put(prompt(1000), {}, PrefixReusePath::PrivateEndpoint, 1000, own(),
                        [](auto, auto, auto) { return Header{.position = 1000}; });
        store.settle_writes();
        check(!store.index(prompt(100), {}) && !file(store, 200).empty() && on_disk(two) == 1,
              "of two images that leave together the warmer one keeps the file");
    }
    {
        // A conversation whose images share their pages: while they fit, no file is written, and
        // those of earlier conversations stay.
        const auto grown = root / "grown";
        ContextImageStoreOptions options;
        options.host_reserve = 4 * kPage;
        options.disk_dir     = grown;
        options.disk_budget  = 48 * kPage;
        options.disk_restore = true;
        options.stable_bytes = [](std::uint32_t n) { return n * kPage; };
        const auto bytes     = [](std::uint32_t n) { return (n + 1) * kPage; };
        const auto turn      = [&](Store& store, Store::Lineage& lineage, std::uint32_t n,
                                   TokenId first) {
            return store
                .put(prompt(n, first), {}, PrefixReusePath::PrivateEndpoint, n, lineage,
                     [&](std::span<std::byte* const> pages, std::size_t, std::size_t from) {
                         for (std::size_t k = from; k < pages.size(); ++k) {
                             std::memset(pages[k], int(n), kPage);
                         }
                         return Header{.position = n};
                     })
                .has_value();
        };
        {
            Store store;
            options.host_budget = 64 * kPage;
            store.configure(options, "test-image3-profile", bytes, {});
            for (int k = 0; k < 4; ++k) {
                check(turn(store, own(), 9, TokenId(1000 * (k + 1))), "an earlier conversation");
            }
            (void)store.spill_to_disk();
        }
        check(on_disk(grown) == 4, "four earlier conversations are in the tier");
        Store store;
        options.host_budget = 32 * kPage;
        store.configure(options, "test-image3-profile", bytes, {});
        Store::Lineage lineage;
        for (std::uint32_t n = 5; n < 16; ++n) {
            check(turn(store, lineage, n, 1), "a turn of the conversation");
            store.settle_writes();
        }
        check(store.host_used() < 32 * kPage && on_disk(grown) == 4 && store.images().size() == 15,
              "a conversation that fits host memory writes no file ahead");
    }
    {
        // A file that cannot be written: its image leaves without one.
        const auto gone = root / "gone";
        Store store;
        configure(store, 8, gone, true);
        std::filesystem::remove_all(gone);
        for (const std::uint32_t n : {100U, 200U, 300U}) { put(store, n); }
        store.settle_writes();
        check(store.disk_used() == 0 && store.images().size() == 2 &&
                  store.host_used() <= 8 * kPage,
              "a failed write leaves no accounting and no image without a copy");
    }
}

#ifndef _WIN32
// A drive that takes a file at `rate` bytes a second: the file's temporary name is a pipe that a
// thread empties at that speed.
class SlowFile {
public:
    SlowFile(const std::filesystem::path& file, double rate)
        : path_(std::filesystem::path(file).concat(".tmp")) {
        if (::mkfifo(path_.c_str(), 0600) != 0) { throw std::runtime_error("no pipe"); }
        thread_ = std::thread([this, rate] {
            const int in = ::open(path_.c_str(), O_RDONLY);
            std::vector<char> bytes(1U << 16);
            const auto began = std::chrono::steady_clock::now();
            double taken     = 0;
            for (ssize_t n = 0; (n = ::read(in, bytes.data(), bytes.size())) > 0;) {
                taken += double(n);
                std::this_thread::sleep_until(
                    began + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                std::chrono::duration<double>(taken / rate)));
            }
            ::close(in);
        });
    }

    ~SlowFile() { thread_.join(); }

private:
    std::filesystem::path path_;
    std::thread thread_;
};

// A drive slower than the evictions holds the worker no longer than evict() says, and an image
// dropped while its file is written leaves nothing.
void check_slow_drive(const std::filesystem::path& root) {
    const auto dir     = root / "slow";
    const auto seconds = [](auto&& work) {
        const auto began = std::chrono::steady_clock::now();
        work();
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
    };
    const auto put = [](Store& store, std::uint32_t n) {
        (void)store.put(prompt(n), {}, PrefixReusePath::PrivateEndpoint, n, own(), save(n, n));
    };
    const auto name = [&](std::uint32_t n) {
        // A file's name follows from its tokens: written once at full speed to learn it.
        Store store;
        configure(store, 8, root / ("name" + std::to_string(n)), false);
        put(store, n);
        (void)store.spill_to_disk();
        return store.images().front().file.filename();
    };
    const auto a = name(100), c = name(300);
    std::filesystem::create_directories(dir);
    {
        // 100's file is written ahead, 1.75 s of it, when 200 has to leave: its file goes first.
        const auto urgent = root / "urgent";
        std::filesystem::create_directories(urgent);
        SlowFile slow_a(urgent / a, 16.0 * double(1U << 20));
        Store store;
        configure(store, 8, urgent, true);
        put(store, 100);
        put(store, 200);
        check(loads(store, prompt(100), 100, 100), "an image is used while its file is written");
        const double evicting = seconds([&] { put(store, 300); });
        const auto at         = store.index(prompt(200), {});
        check(evicting < 1.0 && at && !store.images()[*at].file.empty(),
              "an eviction does not wait for the files written ahead");
    }
    Store store;
    configure(store, 8, dir, true);
    {
        SlowFile slow_a(dir / a, 4.0 * double(1U << 20)); // 7 s for an image
        put(store, 100);
        const double ahead = seconds([&] { put(store, 200); });
        check(ahead < 0.9, "starting a file does not wait for the drive");
        const double evicting = seconds([&] { put(store, 300); });
        check(evicting > 0.9 && evicting < 4.0,
              "an eviction waits a second for its file on a slow drive");
        check(!store.index(prompt(100), {}), "the image leaves without the file");
    }
    {
        // The drive's speed is known now: 200's file, on its way since then, is not waited for.
        SlowFile slow_c(dir / c, 4.0 * double(1U << 20));
        store.settle_writes();
        put(store, 400);
        check(loads(store, prompt(300), 300, 300), "an image is served while its file is written");
        const double dropping = seconds([&] {
            store.drop_if([](const Store::Image& image) { return image.tokens.size() == 300; });
        });
        check(dropping < 3.0 && !store.index(prompt(300), {}),
              "dropping an image ends its write after the page it is at");
    }
    store.settle_writes();
    check_disk_files_match(store, dir);
    check(!std::filesystem::exists(dir / c) &&
              !std::filesystem::exists(std::filesystem::path(dir / a).concat(".tmp")) &&
              !std::filesystem::exists(std::filesystem::path(dir / c).concat(".tmp")),
          "an abandoned write leaves no file");
}
#endif

std::vector<std::uint8_t> flat(const ninfer::SnapshotBytes& bytes) {
    std::vector<std::uint8_t> out;
    for (const auto& piece : bytes.pieces()) {
        out.insert(out.end(), piece.data.get(), piece.data.get() + piece.bytes);
    }
    return out;
}

void check_records(const std::filesystem::path& root) {
    const auto a = prompt(150, 7);
    const std::vector<ContextMediaMark> media{{.begin = 10, .count = 20, .key = 0x1234}};
    std::vector<std::uint8_t> record;
    {
        Store store;
        configure(store, 8, {}, false);
        (void)store.put(a, media, PrefixReusePath::PrivateEndpoint, 150, own(), save(150, 5));
        record     = flat(store.record(a, media));
        bool threw = false;
        try {
            (void)store.record(prompt(10), {});
        } catch (const std::invalid_argument&) { threw = true; }
        check(threw, "a record of an image the store lacks is refused");
    }
    {
        Store store;
        configure(store, 8, {}, false);
        const std::size_t at = store.adopt(record);
        check(store.images()[at].tokens == a && store.images()[at].media == media,
              "an adopted record keeps its tokens and media");
        bool same        = false;
        const auto bytes = store.load(a, media, own(),
                                      [&](const Header& h, auto pages, std::size_t pb, std::size_t) {
            same = h.position == 150;
            for (std::uint64_t i = 0; same && i < image_bytes(150); ++i) {
                same = pages[i / pb][i % pb] == pattern(5, i);
            }
        });
        check(bytes && same, "an adopted record reads back");
    }
    {
        // A slot file holds the session's checkpoint, then its end: both are adopted, the last
        // one's index returned.
        const auto shorter = std::vector<TokenId>(a.begin(), a.begin() + 100);
        std::vector<std::uint8_t> both;
        {
            Store store;
            configure(store, 8, {}, false);
            (void)store.put(shorter, {}, PrefixReusePath::PrivateEndpoint, 100, own(),
                            save(100, 6));
            both = flat(store.record(shorter, {}));
        }
        both.insert(both.end(), record.begin(), record.end());
        Store store;
        configure(store, 8, {}, false);
        const std::size_t at = store.adopt(both);
        check(store.images().size() == 2 && store.images()[at].tokens == a,
              "a two-record slot file adopts both, the last returned");
        check(loads(store, shorter, 100, 6), "the checkpoint's record reads back");
    }
    {
        // A record's bytes stay in the pages of its image, which nobody else gets while it lives,
        // also once the image is gone.
        Store store;
        configure(store, 8, {}, false); // two images of four pages
        (void)store.put(a, media, PrefixReusePath::PrivateEndpoint, 150, own(), save(150, 5));
        const auto b = prompt(160, 900), c = prompt(170, 2000);
        {
            const ninfer::SnapshotBytes held = store.record(a, media);
            for (const auto* other : {&b, &c, &b}) {
                (void)store.put(*other, {}, PrefixReusePath::PrivateEndpoint,
                                static_cast<std::uint32_t>(other->size()), own(),
                                save(static_cast<std::uint32_t>(other->size()), 8));
            }
            check(flat(held) == record, "a record keeps its bytes while other images come");
        }
        (void)store.put(b, {}, PrefixReusePath::PrivateEndpoint, 160, own(), save(160, 8));
        (void)store.put(c, {}, PrefixReusePath::PrivateEndpoint, 170, own(), save(170, 9));
        check(loads(store, b, 160, 8) && loads(store, c, 170, 9),
              "the pages of a record that is gone hold images again");
    }
    for (const auto& [name, refused] :
         {std::pair<std::string, std::vector<std::uint8_t>>{
              "another profile", std::vector<std::uint8_t>(record)},
          {"a truncated record", std::vector<std::uint8_t>(record.begin(), record.end() - 1)},
          {"not a record", std::vector<std::uint8_t>(64, 0x5a)}}) {
        Store store;
        configure(store, 8, {}, false,
                  name == "another profile" ? "test-image3-other" : "test-image3-profile");
        bool threw = false;
        try {
            (void)store.adopt(refused);
        } catch (const std::invalid_argument&) { threw = true; }
        check(threw && store.images().empty() && store.host_used() == 0,
              name + " is refused and leaves nothing");
    }
    (void)root;
}

void check_cache_file(const std::filesystem::path& root) {
    {
        const auto limited = root / "limited.cache";
        struct Lane { std::uint64_t last_used; };
        const std::array<Lane, 3> lanes{{{8}, {1}, {3}}};
        Store store;
        configure(store, 4, {}, false);
        ninfer::runtime::persist_context_cache(store, limited, "recent", {}, {}, [&] {
            ninfer::runtime::retire_in_use_order(lanes, [&](std::uint32_t s) {
                (void)store.put(prompt(100, 1 + s), {}, PrefixReusePath::PrivateEndpoint,
                                100, own(), save(100, 1 + s));
            });
        });
        Store restored;
        configure(restored, 4, {}, false);
        check(restored.load_file(limited, "recent") == 1 && loads(restored, prompt(100), 100, 1),
              "the latest request survives a one-image restart budget in lane zero");
    }
    const auto file = root / "prefix.cache";
    const auto a = prompt(100), b = prompt(200);
    {
        Store store;
        configure(store, 8, {}, false);
        (void)store.put(a, {}, PrefixReusePath::PrivateEndpoint, 100, own(), save(100, 1));
        (void)store.put(b, {}, PrefixReusePath::PrivateLongAnchor, 200, own(), save(200, 2));
        (void)loads(store, a, 100, 1); // a is now the most recently used
        PrefixCacheSaveControl control;
        check(store.save_file(file, "build-1", control) == 2U, "both images saved");
        for (const auto& target : {std::string("older"), std::string("older.tmp")}) {
            const auto prior = root / target;
            std::ofstream(prior, std::ios::binary) << "NINFSES1payload";
            PrefixCacheSaveControl denied;
            check(!store.save_file(root / "older", "build-1", denied),
                  "an image save accepted an old slot path");
            check(std::filesystem::file_size(prior) == 15, "image save damaged an old slot");
            std::filesystem::remove(prior);
        }
    }
    {
        Store store;
        configure(store, 8, {}, false);
        check(store.load_file(file, "build-2") == 0, "another build's file is not read");
        check(store.load_file(file, "build-1") == 2, "the build's file is read");
        check(loads(store, a, 100, 1) && loads(store, b, 200, 2), "the file's images read back");
        const auto at = store.index(b, {});
        check(at && store.images()[*at].path == PrefixReusePath::PrivateLongAnchor,
              "an image keeps its reuse path");
    }
    {
        // A budget for one image keeps the most recently used one.
        Store store;
        configure(store, 4, {}, false);
        check(store.load_file(file, "build-1") == 1 && store.index(a, {}).has_value(),
              "a small budget keeps the most recently used image");
    }
    {
        PrefixCacheSaveControl control;
        (void)control.abandon(std::chrono::milliseconds(0));
        Store store;
        configure(store, 8, {}, false);
        (void)store.put(prompt(300), {}, PrefixReusePath::PrivateEndpoint, 300, own(),
                        save(300, 3));
        check(!store.save_file(file, "build-1", control).has_value(),
              "an abandoned save writes nothing");
        Store again;
        configure(again, 8, {}, false);
        check(again.load_file(file, "build-1") == 2, "an abandoned save keeps the previous file");
    }
    {
        // With a restoring disk tier the scan finds the images first, on disk only; the file
        // brings them into host pages, and they keep their files.
        const auto dir = root / "disk-and-file";
        {
            Store store;
            configure(store, 8, dir, false);
            (void)store.put(a, {}, PrefixReusePath::PrivateEndpoint, 100, own(), save(100, 1));
            (void)store.put(b, {}, PrefixReusePath::PrivateEndpoint, 200, own(), save(200, 2));
            PrefixCacheSaveControl control;
            (void)store.save_file(file, "build-1", control);
            (void)store.spill_to_disk();
        }
        Store store;
        configure(store, 8, dir, true);
        check(store.images().size() == 2 && store.host_used() == 0, "the scan finds both files");
        check(store.load_file(file, "build-1") == 2 && store.images().size() == 2 &&
                  store.host_used() == 8 * kPage,
              "the file brings the scanned images into host pages");
        check(!store.images()[0].file.empty() && !store.images()[1].file.empty(),
              "the scanned images keep their files");
        check(loads(store, a, 100, 1) && loads(store, b, 200, 2), "both images read back");
    }
}

// Sequences whose images start with a stable page per 100 positions, then half a page of their
// own. `pages` seeds each stable page's bytes: the state the sequence holds there.
struct Chat {
    std::vector<std::uint32_t> pages;
    Store::Lineage lineage;

    static std::uint64_t stable(std::uint32_t position) { return position / 100 * kPage; }
    static std::uint64_t bytes(std::uint32_t position) { return stable(position) + kPage / 2; }

    [[nodiscard]] std::byte at(std::uint32_t position, std::uint64_t byte) const {
        return pattern(byte < stable(position) ? pages[byte / kPage] : 1000 + position, byte);
    }

    // The bytes the store copied for an image at `position`.
    std::uint64_t save(Store& store, const std::vector<TokenId>& tokens, std::uint32_t position) {
        return store
            .put(tokens, {}, PrefixReusePath::PrivateEndpoint, position, lineage,
                 [&](std::span<std::byte* const> host, std::size_t page, std::size_t first) {
                     for (std::uint64_t i = first * page; i < bytes(position); ++i) {
                         host[i / page][i % page] = at(position, i);
                     }
                     return Header{.position = position};
                 })
            .value_or(0);
    }

    // Loads the image of `tokens` into the sequence and compares it with the state of `saved`.
    bool load(Store& store, const std::vector<TokenId>& tokens, std::uint32_t position,
              const Chat& saved) {
        bool same        = true;
        const auto found = store.load(
            tokens, {}, lineage,
            [&](const Header& header, std::span<std::byte* const> host, std::size_t page, std::size_t) {
                same = header.position == position;
                for (std::uint64_t i = 0; same && i < bytes(position); ++i) {
                    same = host[i / page][i % page] == saved.at(position, i);
                }
            });
        return found && same;
    }
};

void check_conversation_tree() {
    {
        Store local;
        ContextImageStoreOptions options;
        options.host_budget = 8 * kPage;
        options.stable_bytes = Chat::stable;
        local.configure(options, "delta", Chat::bytes, {});
        Chat branch{{7, 8, 9}};
        const auto a = prompt(200);
        const auto b = prompt(300);
        branch.save(local, a, 200);
        std::vector<std::uint32_t> cuts{205, 210};
        local.filter_candidates(cuts, 200, &branch.lineage);
        check(cuts == std::vector<std::uint32_t>{205},
              "a retained parent pays only for the delta, a planned cut does not");
        auto rewound = branch.lineage;
        local.trim(rewound, 100);
        check(!local.pays_after_resume(205, 200, &rewound),
              "a rewind invalidates credit for a previously restored image");
        branch.save(local, b, 300);
        const auto restore = [&](const auto& tokens, std::size_t skip) {
            const auto used = local.load(tokens, {}, branch.lineage,
                [&](const Header& header, auto pages, std::size_t page, std::size_t first) {
                    check(first == skip, "restore skips only immutable pages on the same lane");
                    for (auto i = first * page; i < Chat::bytes(header.position); ++i) {
                        if (pages[i / page][i % page] != branch.at(header.position, i)) {
                            check(false, "branch restore returned the wrong tail");
                            break;
                        }
                    }
                });
            check(used && *used == Chat::bytes(tokens.size()) - skip * kPage,
                  "restore traffic excludes resident pages");
        };
        restore(a, 2);
        restore(b, 2);
        local.trim(branch.lineage, 150);
        restore(a, 1);
        local.trim(branch.lineage, 0);
        restore(b, 0);
    }

    Store store;
    ContextImageStoreOptions options;
    options.host_budget  = 8 * kPage;
    options.stable_bytes = Chat::stable;
    store.configure(options, "conversation", Chat::bytes, {});
    check(store.keep_branch_base(200, 100, false, false) &&
              !store.keep_branch_base(200, 200, false, false) &&
              !store.keep_branch_base(200, 0, true, false) &&
              store.keep_branch_base(200, 0, true, true),
          "keep the end being extended unless stored or disposable");
    {
        Store disabled;
        auto policy = options;
        policy.endpoint_anchors = false;
        disabled.configure(policy, "no-endpoints", Chat::bytes, {});
        check(!disabled.keep_branch_base(200, 100, false, false) &&
                  disabled.keep_branch_base(200, 100, false, true) &&
                  !disabled.keep_branch_base(200, 200, false, true),
              "disabling endpoint copies preserves a separate prompt anchor");
    }
    const auto common = prompt(200);
    const auto a = prompt(300);
    auto b = a;
    b[200] += 1;
    {
        // The second continuation is not known when the first ends. The next unrelated
        // image needs one page. Losing the shared state now would force a full replay.
        Store tight;
        options.host_budget = 5 * kPage;
        tight.configure(options, "tight", Chat::bytes, {});
        Chat first{.pages = {1, 2, 3}, .lineage = {}};
        Chat late{.pages = {1, 2, 4}, .lineage = {}};
        check(first.save(tight, common, 200) && first.save(tight, a, 300) &&
                  Chat{}.save(tight, prompt(50, 7), 50) && !tight.index(a, {}) &&
                  late.load(tight, common, 200, first),
              "the first cold leaf gives way before its recent parent");
        check(late.save(tight, b, 300) == kPage + kPage / 2 &&
                  Chat{}.load(tight, b, 300, late) && tight.host_used() == 5 * kPage,
              "a late sibling pays only for its own tail after eviction");
    }
    Chat chat{.pages = {1, 2, 3}, .lineage = {}};
    Chat sibling{.pages = {1, 2, 4}, .lineage = {}};
    check(chat.save(store, common, 200) == Chat::bytes(200), "publish common endpoint");
    check(chat.save(store, a, 300) == kPage + kPage / 2, "pay only for the first suffix");
    check(sibling.load(store, common, 200, chat), "a late question restores the old end");
    check(sibling.save(store, b, 300) == kPage + kPage / 2 && store.host_used() == 7 * kPage,
          "two siblings hold two shared pages, two suffixes and three mutable states");
    Chat reader, another;
    check(reader.load(store, b, 300, sibling) && another.load(store, b, 300, sibling),
          "a branch can have children");
    auto c = b;
    c.push_back(3001);
    check(sibling.save(store, c, 301) == kPage / 2, "a short follow-up shares all full pages");
    auto d = c;
    d.push_back(3002);
    check(sibling.save(store, d, 302) == kPage / 2 && !store.index(a, {}) &&
              store.index(common, {}) && store.index(b, {}),
          "making room drops a cold leaf and keeps the hot branch and its parent");
    check(reader.load(store, common, 200, chat) && another.load(store, b, 300, sibling),
          "both common states still hold their own bytes after eviction");
}

void check_edit_steps() {
    Store store;
    ContextImageStoreOptions options;
    options.host_budget = 20 * kPage;
    options.stable_bytes = [](std::uint32_t n) { return n / 1024 * kPage; };
    store.configure(options, "edits", [](std::uint32_t n) { return (1 + n / 1024) * kPage; }, {});
    const ContextMediaMark media[] = {{12000, 512, 1}};
    std::vector<std::uint32_t> cuts{8192};
    store.plan_branch_steps(0, 16384, 2048, cuts, media);
    check(cuts == std::vector<std::uint32_t>{4096, 8192},
          "avoid nearby checkpoints and incomplete media");
    for (const auto limit : {0U, 4U}) {
        Store automatic;
        auto policy = options;
        policy.message_spacing = limit ? 32000U : 0U;
        policy.history_limit = limit;
        automatic.configure(policy, "automatic", [](std::uint32_t n) {
            return (1 + n / 1024) * kPage;
        }, {});
        const TapHint turns[] = {{6000}, {14000}};
        cuts = {8192};
        automatic.plan_branch_steps(0, 16384, 2048, cuts, media, 0, turns, 16400);
        check(limit ? cuts == std::vector<std::uint32_t>{4096, 8192}
                    : cuts == std::vector<std::uint32_t>{8192},
              "only an explicit zero history budget disables the automatic chunk grid");
    }
    cuts = {11264};
    store.plan_branch_steps(0, 11834, 4096, cuts, {});
    check(cuts == std::vector<std::uint32_t>{4096, 8192, 11264},
          "a single wide span can keep states for a first edit");
    cuts.clear();
    store.plan_branch_steps(131, 18563, 2048, cuts, {});
    check(cuts == std::vector<std::uint32_t>{4227},
          "charge private states cumulatively and align to the resumed chunk grid");
    cuts.clear();
    store.plan_branch_steps(0, 20480, 2048, cuts, {});
    check(cuts.empty(), "skip when the complete image cannot fit");

    for (const bool sharing : {true, false}) {
        Store progress;
        ContextImageStoreOptions cfg;
        cfg.host_budget = 32 * kPage;
        cfg.progress_tokens = 1024;
        if (sharing) { cfg.stable_bytes = options.stable_bytes; }
        progress.configure(cfg, "progress", [](std::uint32_t n) { return (1 + n / 1024) * kPage; }, {});
        const ContextMediaMark item[] = {{2000, 122, 1}};
        cuts = {3060};
        progress.plan_branch_steps(900, 5120, 2048, cuts, item);
        check(cuts == std::vector<std::uint32_t>{1024, 3060, 4096},
              "absolute intervals skip partial media and nearby planned checkpoints");
        cuts.clear();
        progress.plan_branch_steps(0, 5120, 2048, cuts, {}, 2048);
        check(cuts == std::vector<std::uint32_t>{2048, 4096},
              "progress cannot split a fixed executor chunk");
        cuts.clear();
        progress.plan_branch_steps(0, 32768, 2048, cuts, {});
        check(cuts.empty(), "do not displace a planned endpoint for progress");

        Store bounded;
        cfg.history_limit = 2;
        cfg.message_spacing = 512;
        bounded.configure(cfg, "bounded", [](std::uint32_t n) { return (1 + n / 1024) * kPage; }, {});
        check(!bounded.automatic_message_checkpoint() && progress.automatic_message_checkpoint(),
              "only the grid can place message boundaries under explicit spacing");
        const TapHint turns[] = {{3072}, {4096}};
        cuts = {512};
        bounded.plan_branch_steps(0, 5120, 2048, cuts, {}, 0, turns, 5200, true);
        check(cuts == std::vector<std::uint32_t>{512, 4096},
              "charge the last message against the private limit and preserve a shared position");
        cfg.history_limit.reset();
        cuts.clear();
        Store messages;
        cfg.progress_tokens = 0;
        cfg.message_spacing = 1024;
        messages.configure(cfg, "messages", [](std::uint32_t n) { return (1 + n / 1024) * kPage; }, {});
        const TapHint hints[] = {{1024}, {2048}, {4096}, {5900}, {6144}, {7168}, {7800}};
        messages.plan_branch_steps(0, 8100, 2048, cuts, {}, 0, hints, 8192);
        check(cuts == std::vector<std::uint32_t>{4096, 7168},
              "use the full prompt for message spacing even with an earlier anchor");
        cuts.clear();
        messages.plan_branch_steps(1024, 8100, 2048, cuts, {}, 2048, hints, 8192);
        check(cuts == std::vector<std::uint32_t>{4096},
              "message checkpoints keep fixed executor chunks intact");
    }
}

void check_sharing(const std::filesystem::path& root) {
    const auto configure_sharing = [](Store& store, std::uint64_t pages,
                                      const std::filesystem::path& disk = {}) {
        ContextImageStoreOptions options;
        options.host_budget  = pages * kPage;
        options.disk_dir     = disk;
        options.disk_budget  = disk.empty() ? 0 : 64 * kPage;
        options.stable_bytes = Chat::stable;
        store.configure(options, "test-image3-shared", Chat::bytes, {});
    };
    const auto a = prompt(200), b = prompt(400), c = prompt(410, 9), d = prompt(300, 5);
    const auto file = root / "shared.cache";
    Chat chat{.pages = {1, 2, 3, 4}, .lineage = {}};
    Chat fork = chat;
    fork.pages = {1, 2, 13, 14};
    {
        Store store;
        configure_sharing(store, 16);
        check(chat.save(store, a, 200) == 2 * kPage + kPage / 2 && store.host_used() == 3 * kPage,
              "a first image copies all of itself");
        check(chat.save(store, b, 400) == 2 * kPage + kPage / 2 && store.host_used() == 6 * kPage,
              "a later image of the state copies only what the earlier one lacks");
        check(Chat{}.load(store, a, 200, chat) && Chat{}.load(store, b, 400, chat),
              "images that share pages read back");

        // The sequence moves back to 250 and writes other tokens from there.
        fork.lineage = chat.lineage;
        store.trim(fork.lineage, 250);
        check(fork.save(store, c, 410) == 2 * kPage + kPage / 2 && store.host_used() == 9 * kPage,
              "a branch shares only the pages before it");
        check(Chat{}.load(store, b, 400, chat) && Chat{}.load(store, c, 410, fork),
              "the branches read back apart");

        // An image of an earlier position keeps the pages past it for the next one.
        Chat other = chat;
        check(other.save(store, d, 300) == kPage / 2, "an earlier state copies only its own bytes");
        check(other.lineage.pages.size() == 4, "and leaves the sequence its later pages");

        // A sequence that loads an image shares its pages from then on.
        Chat loaded = fork;
        loaded.lineage = {};
        check(loaded.load(store, c, 410, fork) &&
                  loaded.save(store, prompt(450, 9), 450) == kPage / 2,
              "a loaded image's pages serve the sequence's next image");

        PrefixCacheSaveControl control;
        check(store.save_file(file, "build-1", control) == 5U, "the images saved");
        check(std::filesystem::file_size(file) < 10 * kPage,
              "the prefix cache file holds a shared page once");
    }
    check(std::ranges::all_of(chat.lineage.pages, [](const auto& page) { return page.expired(); }),
          "a lineage keeps no page alive");
    {
        Store store;
        configure_sharing(store, 16);
        check(store.load_file(file, "build-1") == 5 && store.host_used() == 11 * kPage,
              "the file's images share their pages again");
        check(Chat{}.load(store, a, 200, chat) && Chat{}.load(store, b, 400, chat) &&
                  Chat{}.load(store, c, 410, fork) && Chat{}.load(store, d, 300, chat),
              "and read back");
    }
    {
        // Room for five pages: the image that shares pages with the new one goes, and leaves
        // them to it.
        Store store;
        configure_sharing(store, 5);
        Chat tight{.pages = {1, 2, 3, 4}, .lineage = {}};
        (void)tight.save(store, a, 200);
        check(tight.save(store, b, 400) == 2 * kPage + kPage / 2 &&
                  !store.index(a, {}).has_value() && store.host_used() == 5 * kPage &&
                  Chat{}.load(store, b, 400, tight),
              "making room leaves the pages the new image shares");
        // With every image gone the sequence starts over.
        store.drop_if([](const Store::Image&) { return true; });
        check(store.host_used() == 0 && tight.save(store, b, 400) == Chat::bytes(400),
              "a sequence whose pages went copies a whole image");
    }
    {
        // A three-page parent and a five-page child fit in six pages only while
        // they share their stable prefix. Evict the parent, then bring it back with
        // the child pinned. A full allocation would fail.
        Store store;
        configure_sharing(store, 6, root / "disk-rejoin");
        Chat source{.pages = {1, 2, 3, 4}, .lineage = {}};
        (void)source.save(store, a, 200);
        (void)source.save(store, b, 400);
        auto child = store.protect(store.index(b, {}).value());
        Chat pressure{};
        check(pressure.save(store, prompt(50, 19), 50) == Chat::bytes(50),
              "pressure evicts the parent alone");
        check(store.images()[store.index(a, {}).value()].pages.empty(),
              "the parent has only its disk record");
        check(Chat{}.load(store, a, 200, source) && store.host_used() == 6 * kPage,
              "disk restores only the private tail when the child still holds the prefix");
        check(Chat{}.load(store, b, 400, source), "the pinned child keeps its own tail");
        check(pressure.save(store, prompt(50, 20), 50) == 0,
              "a speculative save cannot displace the restored parent");
        check(Chat{}.load(store, prompt(50, 19), 50, pressure),
              "a required restore can displace the parent again");
        child.reset();
        store.drop_if([&](const auto& image) { return image.tokens != a; });
        check(store.host_used() == 0, "a disk record keeps no host page alive");
        Chat recycled{.pages = {8, 9, 10, 11}, .lineage = {}};
        (void)recycled.save(store, d, 300);
        check(Chat{}.load(store, a, 200, source),
              "a recycled page address cannot revive an expired prefix");
    }
    {
        // The disk tier's files hold whole images, at a clean stop as many as the budget would
        // hold apart: of these two, eight pages together, the later one.
        const auto dir = root / "disk-shared";
        Store store;
        configure_sharing(store, 7, dir);
        Chat spilled{.pages = {1, 2, 3, 4}, .lineage = {}};
        (void)spilled.save(store, a, 200);
        (void)spilled.save(store, b, 400);
        const auto spill = store.spill_to_disk();
        check(spill.written == 1 && spill.limited == 1 && spill.bytes > Chat::bytes(400) &&
                  on_disk(dir) == 1,
              "a clean stop writes the most recent of the images that share pages, whole");
    }
}

std::vector<TapHint> boundaries(std::initializer_list<std::uint32_t> at) {
    std::vector<TapHint> out;
    for (const std::uint32_t p : at) {
        out.push_back(TapHint{.position = p, .kind = TapHintKind::MessageBoundary});
    }
    out.push_back(TapHint{.position = 50, .kind = TapHintKind::Structural}); // not a boundary
    return out;
}

void check_steps() {
    // Steps of 2,048 tokens from 0: a checkpoint at 4,608 moves down to 4,096.
    const std::vector<std::uint32_t> none;
    check(MessageCheckpoint::on_steps(4608, none, {}, 2048) == 4096,
          "a checkpoint between step ends moves to the one below");
    check(MessageCheckpoint::on_steps(4096, none, {}, 2048) == 4096, "a step end stays");
    // A shared prefix at 300 ends a step: the ends are 300, 2348, 4396.
    const std::vector<std::uint32_t> shared{300};
    check(MessageCheckpoint::on_steps(4608, shared, {}, 2048) == 4396,
          "steps restart at a shared frontier");
    // One span of 16,384 tokens: no end below a 4,608-token checkpoint.
    check(MessageCheckpoint::on_steps(4608, none, {}, 16384) == 0,
          "no step end below the checkpoint: none");
    // The step end is a kept state already, or near one.
    const std::vector<std::uint32_t> at_end{4096};
    check(MessageCheckpoint::on_steps(4608, at_end, {}, 2048) == 0,
          "a step end that is a frontier gets no second image");
    const std::vector<std::uint32_t> near_end{2048, 4130};
    check(MessageCheckpoint::on_steps(4608, near_end, {}, 2048) == 0,
          "a step end near a frontier is dropped");
    // Inside a media unit: none.
    const std::vector<ContextMediaMark> media{{.begin = 4000, .count = 200, .key = 1}};
    check(MessageCheckpoint::on_steps(4608, none, media, 2048) == 0,
          "a step end inside a media unit is dropped");
    // A prompt resumed at 6,000 runs its steps from there: 8,048, 10,096. Counted from 0 the
    // checkpoint would land at 8,192 and add a step (6,000-8,048-8,192-10,096).
    check(MessageCheckpoint::on_steps(9600, none, {}, 2048, 6000) == 8048,
          "steps run from the resume point");
    check(MessageCheckpoint::on_steps(7000, none, {}, 2048, 6000) == 0,
          "no step end between the resume point and the checkpoint: none");
    check(MessageCheckpoint::on_steps(6000, none, {}, 2048, 6000) == 0,
          "a checkpoint at the resume point: none");
    // A shared prefix above the resume point ends a step: 7,000, then 9,048.
    const std::vector<std::uint32_t> above{300, 7000};
    check(MessageCheckpoint::on_steps(9600, above, {}, 2048, 6000) == 9048,
          "steps from the resume point restart at a frontier above it");
}

void check_message_checkpoint() {
    const std::vector<std::uint32_t> none;
    // A document question in one long last message: the checkpoint lies kSlack before its end,
    // on the grain, clear of the request's frontier one token before the end.
    const std::vector<std::uint32_t> endpoint{5128};
    check(MessageCheckpoint::at(boundaries({100, 5129}), 5129, endpoint, {}) == 4608,
          "a long last message gets a checkpoint inside it");
    // Without boundaries the whole prompt is the message.
    check(MessageCheckpoint::at({}, 2000, none, {}) == 1280, "a prompt without boundaries");
    // A short question after a long document message: the boundary between them.
    check(MessageCheckpoint::at(boundaries({100, 4100, 4300}), 4300, none, {}) == 4100,
          "a short last message after a long one checkpoints at their boundary");
    // A chat of short turns gets none.
    check(MessageCheckpoint::at(boundaries({100, 400, 700, 1000}), 1000, none, {}) == 0,
          "short messages get no checkpoint");
    // Boundaries past the anchor do not count.
    check(MessageCheckpoint::at(boundaries({100, 5129, 6000}), 5129, none, {}) == 4608,
          "boundaries past the anchor are ignored");
    // Never inside a media unit.
    const std::vector<ContextMediaMark> media{{.begin = 4500, .count = 300, .key = 1}};
    check(MessageCheckpoint::at(boundaries({100, 5129}), 5129, none, media) == 4500,
          "a checkpoint inside a media unit moves to its start");
    // Within kSeparation of another frontier, above or below: none.
    for (const std::uint32_t other : {4560U, 4650U}) {
        const std::vector<std::uint32_t> near{other};
        check(MessageCheckpoint::at(boundaries({100, 5129}), 5129, near, {}) == 0,
              "a checkpoint near frontier " + std::to_string(other) + " is dropped");
    }
    const std::vector<std::uint32_t> far{4500, 4700};
    check(MessageCheckpoint::at(boundaries({100, 5129}), 5129, far, {}) == 4608,
          "frontiers kSeparation away keep the checkpoint");
}

} // namespace

// Images with an identity (ContextImageIdentity, from the header codec): one prompt's images of
// other identities are other images, each found, loaded and kept on disk by its own.
struct KeyedHeader {
    std::uint32_t position = 0;
    std::uint64_t key      = 0;
};

struct KeyedCodec {
    static void write(const KeyedHeader& header, std::vector<std::byte>& extra) {
        extra.resize(sizeof(header.key));
        std::memcpy(extra.data(), &header.key, sizeof(header.key));
    }

    static bool read(std::span<const std::byte> extra, KeyedHeader& header) {
        if (extra.size() != sizeof(header.key)) { return false; }
        std::memcpy(&header.key, extra.data(), sizeof(header.key));
        return true;
    }

    static ContextImageIdentity identity(const KeyedHeader& header) { return {header.key, 0}; }
};

using KeyedStore = ContextImageStore<KeyedHeader, KeyedCodec>;

void check_identity(const std::filesystem::path& root) {
    const auto dir = root / "keyed";
    const auto a   = prompt(100);
    const auto keyed_save = [](std::uint32_t position, std::uint32_t seed, std::uint64_t key) {
        return [=](std::span<std::byte* const> pages, std::size_t page_bytes, std::size_t first) {
            for (std::uint64_t at = first * page_bytes; at < image_bytes(position); ++at) {
                pages[at / page_bytes][at % page_bytes] = pattern(seed, at);
            }
            return KeyedHeader{.position = position, .key = key};
        };
    };
    const auto keyed_loads = [](KeyedStore& store, const std::vector<TokenId>& tokens,
                                std::uint32_t seed, std::uint64_t key) {
        KeyedStore::Lineage lineage;
        bool same        = true;
        const auto bytes = store.load(
            tokens, {}, lineage,
            [&](const KeyedHeader& header, std::span<std::byte* const> pages, std::size_t pb, std::size_t) {
                same = header.key == key;
                for (std::uint64_t at = 0; same && at < image_bytes(100); ++at) {
                    same = pages[at / pb][at % pb] == pattern(seed, at);
                }
            },
            {key, 0});
        return bytes.has_value() && same;
    };
    const auto configure_keyed = [&](KeyedStore& store, bool restore) {
        ContextImageStoreOptions options;
        options.host_budget  = 16 * kPage;
        options.host_reserve = 4 * kPage;
        options.disk_dir     = dir;
        options.disk_budget  = 64 * kPage;
        options.disk_restore = restore;
        store.configure(options, "test-keyed-profile", image_bytes, {});
        store.pin_reserve();
    };
    {
        KeyedStore store;
        configure_keyed(store, false);
        KeyedStore::Lineage lineage;
        check(store.put(a, {}, PrefixReusePath::PrivateEndpoint, 100, lineage,
                        keyed_save(100, 1, 0))
                  .has_value(),
              "an image without an identity is stored");
        check(store.put(a, {}, PrefixReusePath::PrivateEndpoint, 100, lineage,
                        keyed_save(100, 2, 5), ImageAdmission::BestEffort, {5, 0})
                  .has_value(),
              "the same prompt's image of another identity is another image");
        check(!store.put(a, {}, PrefixReusePath::PrivateEndpoint, 100, lineage,
                         keyed_save(100, 3, 5), ImageAdmission::BestEffort, {5, 0})
                   .has_value(),
              "an image of a held prefix and identity is not stored twice");
        check(store.images().size() == 2, "both identities' images are held");
        check(keyed_loads(store, a, 1, 0) && keyed_loads(store, a, 2, 5),
              "each identity loads its own image");
        check(!store.index(a, {}, {7, 0}).has_value(), "an identity without an image finds none");
        const auto spill = store.spill_to_disk();
        check(spill.written == 2 && on_disk(dir) == 2, "both images go to the disk tier at a stop");
    }
    {
        KeyedStore store;
        configure_keyed(store, true);
        check(store.images().size() == 2 && store.index(a, {}, {5, 0}).has_value() &&
                  store.index(a, {}).has_value(),
              "a restart indexes both images by their identities");
        check(keyed_loads(store, a, 2, 5), "the scanned image of an identity reads back");
    }
}

// The history codec's optional fields: whether LoopCD-Hidden was off, and the LoRA scales' identity.
// Each makes the state another one, and a record of a wrong size or flag is refused.
void check_history_fields() {
    struct Image {
        struct {
            std::int32_t ids[8] = {};
            std::uint32_t count = 0;
        } history;

        bool loop_cd_off = false;
        ContextImageIdentity lora{};
    };

    using Codec = ninfer::runtime::HistoryImageHeader<Image>;
    std::vector<ContextImageIdentity> identities;
    for (const bool off : {false, true}) {
        for (const ContextImageIdentity& lora : {ContextImageIdentity{}, ContextImageIdentity{3, 9}}) {
            Image image{.loop_cd_off = off, .lora = lora};
            image.history.ids[0] = 41;
            image.history.count  = 1;
            std::vector<std::byte> extra;
            Codec::write(image, extra);
            // What the reader leaves alone would survive from here.
            Image back{.loop_cd_off = !off, .lora = {8, 8}};
            check(Codec::read(extra, back) && back.loop_cd_off == off && back.lora == lora &&
                      back.history.count == 1 && back.history.ids[0] == 41,
                  "a history record keeps LoopCD-Hidden's state and the LoRA identity");
            identities.push_back(Codec::identity(back));
            extra.pop_back();
            check(!Codec::read(extra, back), "a short history record is refused");
        }
    }
    for (std::size_t i = 0; i < identities.size(); ++i) {
        for (std::size_t j = 0; j < i; ++j) {
            check(identities[i] != identities[j], "each way to run has an identity of its own");
        }
    }
    check(identities.front() == ContextImageIdentity{}, "a plain state has no identity");
    Image image;
    std::vector<std::byte> extra;
    Codec::write(image, extra);
    extra.back() = std::byte{2};
    check(!Codec::read(extra, image), "an unknown LoopCD flag is refused");
}

// An image that keeps an n-gram history comes back with it from the disk tier.
void check_history(const std::filesystem::path& root) {
    struct Image {
        std::uint32_t position = 0;

        struct {
            std::int32_t ids[8] = {};
            std::uint32_t count = 0;
        } history;
    };

    using Codec           = ninfer::runtime::HistoryImageHeader<Image>;
    using Histored        = ContextImageStore<Image, Codec>;
    const auto dir        = root / "history";
    const auto a          = prompt(100);
    const auto configured = [&](Histored& store, bool write = true) {
        ContextImageStoreOptions options;
        options.host_budget  = 8 * kPage;
        options.host_reserve = 4 * kPage;
        options.disk_dir     = dir;
        options.disk_budget  = 64 * kPage;
        options.disk_restore = true;
        options.disk_write   = write;
        store.configure(options, "test-history-profile", image_bytes, {});
        store.pin_reserve();
    };
    Image saved{.position = 100};
    for (int i = 0; i < 5; ++i) { saved.history.ids[i] = 7000 + i; }
    saved.history.count = 5;
    {
        Histored store;
        configured(store);
        Histored::Lineage lineage;
        (void)store.put(a, {}, PrefixReusePath::PrivateEndpoint, 100, lineage,
                        [&](std::span<std::byte* const> pages, std::size_t bytes, std::size_t at) {
                            for (; at < pages.size(); ++at) { std::memset(pages[at], 1, bytes); }
                            return saved;
                        });
        (void)store.spill_to_disk();
    }
    {
        // A record of the same profile without a history, as another version wrote it.
        ContextImageStore<Image> plain;
        ContextImageStoreOptions options;
        options.host_budget  = 8 * kPage;
        options.host_reserve = 4 * kPage;
        options.disk_dir     = dir;
        options.disk_budget  = 64 * kPage;
        plain.configure(options, "test-history-profile", image_bytes, {});
        plain.pin_reserve();
        ContextImageStore<Image>::Lineage lineage;
        (void)plain.put(prompt(200), {}, PrefixReusePath::PrivateEndpoint, 200, lineage,
                        [&](std::span<std::byte* const> pages, std::size_t bytes, std::size_t at) {
                            for (; at < pages.size(); ++at) { std::memset(pages[at], 2, bytes); }
                            return Image{.position = 200};
                        });
        (void)plain.spill_to_disk();
        check(on_disk(dir) == 2, "another version's record lies beside the image");
    }
    {
        Histored store;
        configured(store, false);
        check(store.images().size() == 1 && on_disk(dir) == 2, "a read-only tier removes no file");
    }
    Histored store;
    configured(store);
    check(store.images().size() == 1 && on_disk(dir) == 1,
          "the scan removes the record it cannot read and keeps the image");
    Histored::Lineage lineage;
    std::optional<Image> back;
    (void)store.load(
        a, {}, lineage,
        [&](const Image& image, std::span<std::byte* const>, std::size_t, std::size_t) { back = image; });
    check(back && back->position == 100 && back->history.count == 5 &&
              std::memcmp(back->history.ids, saved.history.ids, sizeof(saved.history.ids)) == 0,
          "an image comes back from the disk tier with its n-gram history");

    std::vector<std::byte> extra;
    Codec::write(saved, extra);
    Image image;
    check(!Codec::read({}, image) && !Codec::read(std::span(extra).first(extra.size() - 1), image),
          "a record without a whole history is refused");
    saved.history.count = 9;
    Codec::write(saved, extra);
    check(!Codec::read(extra, image), "a history longer than its ids is refused");
}

int main() {
    int count                   = 0;
    const cudaError_t count_err = cudaGetDeviceCount(&count);
    if (ninfer::test::cuda_unavailable(count_err) || (count_err == cudaSuccess && count == 0)) {
        std::cout << "SKIP: no usable CUDA device to pin host pages with\n";
        return 77;
    }
    const auto image_name = [](ninfer::KvCacheStorage kv, ninfer::KvTransforms transforms) {
        return ninfer::runtime::context_image_profile("family", std::array<unsigned, 1>{42},
                                                     kv, transforms, 16, 512, "", true);
    };
    using Storage = ninfer::KvCacheStorage;
    using Center = ninfer::KvCenter;
    const auto plain = image_name(Storage::Int8Group64, {});
    const auto h64 = image_name(Storage::Int8Group64, {.hadamard = 64});
    const auto h128 = image_name(Storage::Int8Group64, {.hadamard = 128});
    check(plain != h64 && plain != h128 && h64 != h128, "disk KV distinguishes INT8 bases");
    for (auto x : {Center::Off, Center::Keys, Center::Values, Center::Both}) {
        for (auto y : {Center::Off, Center::Keys, Center::Values, Center::Both}) {
            if (x != y) {
                check(image_name(Storage::Fp8E4M3Row256, {.center = x}) !=
                      image_name(Storage::Fp8E4M3Row256, {.center = y}),
                      "disk KV distinguishes centered FP8 planes");
            }
        }
    }
    const auto root = scratch();
    try {
        check_message_checkpoint();
        check_steps();
        check_prefix_paths();
        check_image_cost();
        check_departures();
        check_branch_history();
        check_host_image_count();
        check_rebuild_cost();
        check_recency_eviction();
        check_rolling_demand();
        check_edited_session_pressure();
        check_session_pressure();
        check_host_budget();
        check_retention(root);
        check_pinned_block();
        check_feeder();
        check_pin_behind();
        check_pinnable_room();
        check_refused_queue();
        check_refused_copies(root);
        check_disk_tier(root);
        check_disk_budget(root);
        check_stop(root);
        check_write_ahead(root);
#ifndef _WIN32
        check_slow_drive(root);
#endif
        check_records(root);
        check_cache_file(root);
        check_edit_steps();
        check_conversation_tree();
        check_sharing(root);
        check_identity(root);
        check_history(root);
        check_history_fields();
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        ++failures;
    }
    std::filesystem::remove_all(root);
    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "context image store: all checks passed\n";
    return 0;
}
