#pragma once

#include "core/device_buffer.h"

#include <cuda_runtime.h>

#include <cstddef>

namespace ninfer::models::dflash2 {

// Device copies of a selector's two codebooks. The codebooks are bound in mapped host memory: a
// round reads a few rows of them, which the GPU can take over the bus. Where the device has memory
// to spare once everything else is allocated, the selector reads copies there, whose rows arrive
// sooner. The rows and the drafts are the same.
class DeviceCodebooks {
public:
    // What stays free beside the copies and the caller's own reserve.
    static constexpr std::size_t kSpareBytes = std::size_t(512) << 20;

    // Copies both tables, `bytes` each, to the calling thread's device, and points `predecessor`
    // and `successor` at the copies, where that leaves `reserve` + kSpareBytes free. Called once,
    // before any graph captures the selector.
    bool place(void*& predecessor, void*& successor, std::size_t bytes, std::size_t reserve);

    [[nodiscard]] std::size_t bytes() const noexcept { return tables_.bytes; }

private:
    DeviceBuffer tables_;
};

} // namespace ninfer::models::dflash2
