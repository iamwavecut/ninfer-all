#pragma once

#include "models/qwen3_5/program/storage/kv_store.h"
#include "models/qwen3_5/state/decoder_state.h"
#include "models/qwen3_5/state/kv_prompt_pages.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace ninfer::models::qwen3_5::detail {

// The device pages that carry a prompt chunk's host pages, one layer at a time: the last `pages`
// of the pool's device part. All layers' granules of those pages together hold one layer's host
// pages, so a pool of L attention layers gives up about one device page for L host pages.
struct KvPromptWindowPlan {
    std::uint32_t first_page = 0;
    std::uint32_t pages      = 0; // zero: no window
    // EvictableKVPool::Config::shadow_granules.
    std::vector<std::size_t> shadow_granules;

    // The bytes past a plane's first page that the window holds, by plane.
    struct Held {
        std::size_t begin = 0;
        std::size_t end   = 0;
    };

    std::vector<Held> held;
};

// `host_granules`: the arena's granules of host memory, increasing. The last `host_pages` pages of
// the pool are the tier's.
[[nodiscard]] KvPromptWindowPlan plan_kv_prompt_window(const PagedKVCacheLayout& text_kv,
                                                       std::uint32_t host_pages,
                                                       std::span<const std::size_t> host_granules,
                                                       std::size_t granularity);

/**
 * Carries prompt chunks over a KV pool with a host tier (KvPromptPages). The window's pages serve
 * as ordinary KV pages until a chunk needs them: then their contents move to the tier and the pool
 * keeps them out of circulation, still counted as available, until close() or until a reservation
 * asks for them.
 */
class KvPromptWindow {
public:
    // Tokens [begin, end) that a pass appends to an address space mapped to `end`.
    struct Part {
        KVAddressSpaceHandle address;
        std::uint32_t begin = 0;
        std::uint32_t end   = 0;
    };

    KvPromptWindow(PagedKVCache& cache, KvPromptWindowPlan plan, std::ptrdiff_t shadow);
    ~KvPromptWindow();

    KvPromptWindow(const KvPromptWindow&)            = delete;
    KvPromptWindow& operator=(const KvPromptWindow&) = delete;

    // The free pages that a pass over `parts` lacks to open the window; zero where it is open or
    // the pass would not open it.
    [[nodiscard]] std::uint32_t missing_pages(const KVAddressSpaceStore& addresses,
                                              std::span<const Part> parts);

    // Whether the passes of `prompt` have use for the window: enough of its pages lie on the host.
    [[nodiscard]] bool serves(const KVAddressSpaceStore& addresses,
                              KVAddressSpaceHandle prompt) const;

    // What a pass over `parts` reads and writes through the window; null where its pages lie on
    // the device or the window cannot be had now. Pages change places only where `may_move`.
    // Valid until the next call.
    [[nodiscard]] const KvPromptPages* pass(KVAddressSpaceStore& addresses,
                                            std::span<const Part> parts, bool may_move,
                                            cudaStream_t stream);

    [[nodiscard]] bool is_open() const noexcept { return open_; }

    // Gives the pages back to the pool. Work enqueued on a chunk's stream may still use them: what
    // writes them next follows it on that stream.
    void close();

private:
    // Appends the host pages of a part's tokens [first, last) to `out`.
    void host_pages(const KVAddressSpaceStore& addresses, KVAddressSpaceHandle address,
                    std::uint32_t first, std::uint32_t last, std::vector<std::int32_t>& out) const;
    [[nodiscard]] bool wants(const KVAddressSpaceStore& addresses, std::span<const Part> parts);
    [[nodiscard]] bool open(KVAddressSpaceStore& addresses, cudaStream_t stream);

    PagedKVCache& cache_;
    KvPromptWindowPlan plan_;
    KvPromptPages pages_;
    std::vector<std::int32_t> scratch_;
    bool open_ = false;
};

} // namespace ninfer::models::qwen3_5::detail
