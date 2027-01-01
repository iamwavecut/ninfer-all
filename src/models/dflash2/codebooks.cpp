#include "models/dflash2/codebooks.h"

#include "core/device.h"

namespace ninfer::models::dflash2 {

bool DeviceCodebooks::place(void*& predecessor, void*& successor, std::size_t bytes,
                            std::size_t reserve) {
    constexpr std::size_t kAlign = 256;
    const std::size_t stride     = (bytes + kAlign - 1) / kAlign * kAlign;
    std::size_t free = 0, total = 0;
    CUDA_CHECK(cudaMemGetInfo(&free, &total));
    if (free < 2 * stride + reserve + kSpareBytes) { return false; }
    try {
        tables_ = DeviceBuffer(2 * stride);
    } catch (const DeviceMemoryExhausted&) { return false; }
    auto* to = static_cast<std::byte*>(tables_.p);
    for (void** table : {&predecessor, &successor}) {
        CUDA_CHECK(cudaMemcpy(to, *table, bytes, cudaMemcpyDefault));
        *table = to;
        to += stride;
    }
    return true;
}

} // namespace ninfer::models::dflash2
