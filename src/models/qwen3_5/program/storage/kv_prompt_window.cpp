#include "models/qwen3_5/program/storage/kv_prompt_window.h"

#include "core/evictable_kv_pool.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

namespace ninfer::models::qwen3_5::detail {
namespace {

constexpr auto kPageTokens = static_cast<std::uint32_t>(kPagedKVPageSize);

struct Granules {
    std::size_t begin = 0;
    std::size_t end   = 0;

    [[nodiscard]] std::size_t count() const noexcept { return end > begin ? end - begin : 0; }
};

// Pages as runs of neighbours, each page once.
void coalesce(std::vector<std::int32_t>& pages, std::vector<KVPageRun>& runs) {
    std::ranges::sort(pages);
    pages.erase(std::ranges::unique(pages).begin(), pages.end());
    runs.clear();
    for (const std::int32_t page : pages) {
        if (!runs.empty() &&
            runs.back().begin + static_cast<std::int64_t>(runs.back().count) == page) {
            ++runs.back().count;
        } else {
            runs.push_back(KVPageRun{.begin = page, .count = 1});
        }
    }
}

} // namespace

KvPromptWindowPlan plan_kv_prompt_window(const PagedKVCacheLayout& text_kv,
                                         std::uint32_t host_pages,
                                         std::span<const std::size_t> host_granules,
                                         std::size_t granularity) {
    const auto& planes               = text_kv.pages.planes;
    const std::uint32_t pages        = text_kv.pages.spec.page_group_count;
    const std::uint32_t device_pages = pages - std::min(host_pages, pages);
    if (host_pages == 0 || host_granules.empty() || device_pages < 2 || text_kv.layers == 0 ||
        planes.size() % text_kv.layers != 0) {
        return {};
    }
    const std::size_t kinds = planes.size() / text_kv.layers;
    // The whole granules of pages [first, last) of a plane.
    const auto granules = [&](std::size_t plane, std::uint32_t first, std::uint32_t last) {
        const auto& shape = planes[plane].storage.shape;
        const std::size_t page_bytes =
            static_cast<std::size_t>(shape[0]) * static_cast<std::size_t>(shape[1]) *
            static_cast<std::size_t>(shape[2]) * dtype_size(planes[plane].storage.dtype);
        const std::size_t offset = planes[plane].storage.region.offset;
        return Granules{.begin = (offset + first * page_bytes + granularity - 1) / granularity,
                        .end   = (offset + last * page_bytes) / granularity};
    };
    // The window's granules of each kind of plane when it reaches the tier's first `reach` pages.
    std::vector<std::size_t> widest(kinds);
    const auto needed = [&](std::uint32_t reach) {
        std::size_t sum = 0;
        for (std::size_t kind = 0; kind < kinds; ++kind) {
            widest[kind] = 0;
            for (std::size_t plane = kind; plane < planes.size(); plane += kinds) {
                widest[kind] = std::max(
                    widest[kind], granules(plane, device_pages, device_pages + reach).count());
            }
            sum += widest[kind];
        }
        return sum;
    };
    const auto supplied = [&](std::uint32_t window) {
        std::size_t sum = 0;
        for (std::size_t plane = 0; plane < planes.size(); ++plane) {
            sum += granules(plane, device_pages - window, device_pages).count();
        }
        return sum;
    };
    // The largest value in [0, limit] that holds, and the smallest: both counts grow with theirs.
    const auto last_that = [](std::uint32_t limit, const auto& holds) {
        std::uint32_t low = 0;
        while (low < limit) {
            const std::uint32_t middle = low + (limit - low + 1U) / 2U;
            if (holds(middle)) {
                low = middle;
            } else {
                limit = middle - 1U;
            }
        }
        return low;
    };
    // Half of the device's pages at most: the chunks' older pages go on being read there.
    const std::uint32_t reach = last_that(host_pages, [&](std::uint32_t pages) {
        return needed(pages) <= supplied(device_pages / 2);
    });
    const std::size_t wanted  = needed(reach);
    if (wanted == 0) { return {}; }
    const std::uint32_t window =
        last_that(device_pages / 2 - 1U,
                  [&](std::uint32_t pages) { return supplied(pages) < wanted; }) +
        1U;

    KvPromptWindowPlan out{.first_page = device_pages - window, .pages = window};
    std::vector<std::size_t> backing;
    for (std::size_t plane = 0; plane < planes.size(); ++plane) {
        const Granules own = granules(plane, out.first_page, device_pages);
        for (std::size_t granule = own.begin; granule < own.end; ++granule) {
            backing.push_back(granule);
        }
    }
    out.shadow_granules.assign(host_granules.size(), EvictableKVPool::kInPlace);
    out.held.resize(planes.size());
    for (std::size_t plane = 0; plane < planes.size(); ++plane) {
        const std::size_t kind = plane % kinds;
        std::size_t slot       = 0;
        for (std::size_t before = 0; before < kind; ++before) { slot += widest[before]; }
        const Granules whole = granules(plane, device_pages, device_pages + reach);
        for (std::size_t granule = whole.begin; granule < whole.end; ++granule) {
            const auto host = std::ranges::lower_bound(host_granules, granule);
            if (host == host_granules.end() || *host != granule) {
                throw std::logic_error("a KV tier granule is not host memory");
            }
            out.shadow_granules[static_cast<std::size_t>(host - host_granules.begin())] =
                backing.at(slot++);
        }
        const std::size_t offset = planes[plane].storage.region.offset;
        if (whole.count() != 0) {
            out.held[plane] = {.begin = whole.begin * granularity - offset,
                               .end   = whole.end * granularity - offset};
        }
    }
    return out;
}

KvPromptWindow::KvPromptWindow(PagedKVCache& cache, KvPromptWindowPlan plan, std::ptrdiff_t shadow)
    : cache_(cache), plan_(std::move(plan)) {
    DeviceKVPagePool& pool = cache_.page_pool();
    if (plan_.pages == 0 || shadow == 0 || plan_.held.size() != pool.plane_count()) {
        throw std::invalid_argument("KV prompt window has no pages or no shadow");
    }
    pages_.shadow = shadow;
    pages_.kinds  = pool.plane_count() / cache_.layers();
    for (std::size_t plane = 0; plane < pool.plane_count(); ++plane) {
        const Tensor& storage = pool.plane(plane);
        pages_.planes.push_back({.base       = static_cast<std::byte*>(storage.data),
                                 .page_bytes = static_cast<std::size_t>(storage.nb[3]),
                                 .begin      = plan_.held[plane].begin,
                                 .end        = plan_.held[plane].end});
    }
    pool.set_recall([this](std::uint32_t) { close(); });
}

KvPromptWindow::~KvPromptWindow() {
    close();
    cache_.page_pool().set_recall({});
}

void KvPromptWindow::host_pages(const KVAddressSpaceStore& addresses, KVAddressSpaceHandle address,
                                std::uint32_t first, std::uint32_t last,
                                std::vector<std::int32_t>& out) const {
    const DeviceKVPagePool& pool = cache_.page_pool();
    const auto tier              = static_cast<std::int32_t>(pool.device_page_limit());
    for (std::uint32_t page = first / kPageTokens; page * kPageTokens < last; ++page) {
        const std::int32_t physical = pool.physical_index(addresses.physical_page(address, page));
        if (physical >= tier) { out.push_back(physical); }
    }
}

bool KvPromptWindow::wants(const KVAddressSpaceStore& addresses, std::span<const Part> parts) {
    // Emptying the window and filling it again copies about two layers' host pages; a pass that
    // reads a quarter of its size in every layer across the bus costs more than that. One that adds
    // a few tokens reads each page once wherever it lies.
    scratch_.clear();
    for (const Part& part : parts) {
        if (part.end - part.begin > 2U * kPageTokens) {
            host_pages(addresses, part.address, 0, part.end, scratch_);
        }
    }
    return scratch_.size() * 4U >= plan_.pages;
}

bool KvPromptWindow::serves(const KVAddressSpaceStore& addresses,
                            KVAddressSpaceHandle prompt) const {
    constexpr auto all_tokens = std::numeric_limits<std::uint32_t>::max();
    return addresses.host_pages(prompt, all_tokens) * std::uint64_t{4} >= plan_.pages;
}

std::uint32_t KvPromptWindow::missing_pages(const KVAddressSpaceStore& addresses,
                                            std::span<const Part> parts) {
    const std::uint32_t free = cache_.page_pool().unpromised_free_pages();
    return open_ || free >= plan_.pages || !wants(addresses, parts) ? 0U : plan_.pages - free;
}

const KvPromptPages* KvPromptWindow::pass(KVAddressSpaceStore& addresses,
                                          std::span<const Part> parts, bool may_move,
                                          cudaStream_t stream) {
    if (!open_ && (!may_move || !wants(addresses, parts) || !open(addresses, stream))) {
        return nullptr;
    }
    // Two parts may share their first pages, and two blocks of one read the pages they write.
    const auto gather = [&](bool written, std::vector<KVPageRun>& runs) {
        scratch_.clear();
        for (const Part& part : parts) {
            host_pages(addresses, part.address, written ? part.begin : 0U,
                       written ? part.end : part.begin, scratch_);
        }
        coalesce(scratch_, runs);
    };
    gather(false, pages_.read);
    gather(true, pages_.written);
    return pages_.read.empty() && pages_.written.empty() ? nullptr : &pages_;
}

bool KvPromptWindow::open(KVAddressSpaceStore& addresses, cudaStream_t stream) {
    DeviceKVPagePool& pool = cache_.page_pool();
    if (pool.unpromised_free_pages() < plan_.pages ||
        !addresses.lower_pages(plan_.first_page, plan_.first_page + plan_.pages, stream)) {
        return false;
    }
    pool.loan_pages(static_cast<std::int32_t>(plan_.first_page), plan_.pages);
    open_ = true;
    return true;
}

void KvPromptWindow::close() {
    if (!open_) { return; }
    cache_.page_pool().recall_pages(static_cast<std::int32_t>(plan_.first_page), plan_.pages);
    open_ = false;
}

} // namespace ninfer::models::qwen3_5::detail
