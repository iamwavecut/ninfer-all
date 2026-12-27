#pragma once

#include "core/device_launch.h"
#include "core/paged_kv_cache.h"
#include "core/paged_kv_view.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace ninfer::models::qwen3_5 {

// One prompt chunk's pages of the text cache that lie in host memory. A full-attention layer reads
// each of its keys and values about once for every band of its queries, so before the layer they
// come to the device once: its views then read and write the arena's shadow addresses, where the
// host pages of every layer lie in one window of device memory (EvictableKVPool). The rows the
// chunk adds go back to the pages after the layer.
struct KvPromptPages {
    // A plane's first page and the bytes past it, whole granules, that the window holds.
    struct Plane {
        std::byte* base        = nullptr;
        std::size_t page_bytes = 0;
        std::size_t begin      = 0;
        std::size_t end        = 0;
    };

    std::ptrdiff_t shadow = 0;
    std::vector<Plane> planes; // by layer, then K, V and their scales
    std::size_t kinds = 0;     // planes of one layer
    std::vector<KVPageRun> read;
    std::vector<KVPageRun> written;

    void load(std::uint32_t layer, cudaStream_t stream) const {
        copy(layer, read, 0, shadow, stream);
    }

    void store(std::uint32_t layer, cudaStream_t stream) const {
        copy(layer, written, shadow, 0, stream);
    }

    void redirect(PagedKVBatchLayerView& view) const {
        for (Tensor* plane :
             {&view.k_pages, &view.v_pages, &view.k_scale_pages, &view.v_scale_pages}) {
            if (plane->data != nullptr) {
                plane->data = static_cast<std::byte*>(plane->data) + shadow;
            }
        }
    }

private:
    void copy(std::uint32_t layer, std::span<const KVPageRun> runs, std::ptrdiff_t from,
              std::ptrdiff_t to, cudaStream_t stream) const {
        for (const Plane& plane : std::span(planes).subspan(layer * kinds, kinds)) {
            for (const KVPageRun& run : runs) {
                const auto first        = static_cast<std::size_t>(run.begin) * plane.page_bytes;
                const std::size_t begin = std::max(plane.begin, first);
                const std::size_t end   = std::min(plane.end, first + run.count * plane.page_bytes);
                if (begin >= end) { continue; }
                CUDA_CHECK(cudaMemcpyAsync(plane.base + begin + to, plane.base + begin + from,
                                           end - begin, cudaMemcpyDeviceToDevice, stream));
            }
        }
    }
};

} // namespace ninfer::models::qwen3_5
