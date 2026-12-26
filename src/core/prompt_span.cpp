#include "core/prompt_span.h"

#include "core/device.h"
#include "core/device_wait.h"
#include "core/expert_delivery.h"

#include <algorithm>
#include <stdexcept>

namespace ninfer {

DeviceBuffer borrow_span(ExpertDelivery& delivery, std::size_t bytes, std::size_t reserve) {
    const std::size_t need = bytes + reserve;
    std::size_t free = 0, total = 0;
    CUDA_CHECK(cudaMemGetInfo(&free, &total));
    // A cache too small to lend them keeps its experts.
    if (free + delivery.memory().cache_bytes < need) { return {}; }
    while (free < need) {
        if (delivery.shrink_cache(std::max(need - free, std::size_t(64) << 20)) == 0) {
            delivery.grow_cache();
            return {};
        }
        CUDA_CHECK(cudaMemGetInfo(&free, &total));
    }
    try {
        return DeviceBuffer(bytes);
    } catch (const std::runtime_error&) {
        (void)cudaGetLastError(); // the failed allocation's error
        delivery.grow_cache();
        return {};
    }
}

void return_span(ExpertDelivery& delivery, DeviceBuffer& borrowed, cudaStream_t stream) {
    if (!borrowed.p) { return; }
    CUDA_CHECK(wait_for_stream(stream));
    borrowed = DeviceBuffer();
    delivery.grow_cache();
}

} // namespace ninfer
