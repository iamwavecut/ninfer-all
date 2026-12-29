#pragma once

#include "core/device_buffer.h"

#include <algorithm>
#include <cstddef>

namespace ninfer::models {

// Successive prompt layers share a stream. The window copy finishes before a full layer
// decodes its planes, and each layer writes all visible rows before attention reads them.
// A growable full area can have unmapped rows. Keep its window in fixed storage.
struct KvPromptStaging {
    DeviceBuffer k, v;

    static std::size_t plane_bytes(int window_slots, int fixed_full_slots, int heads,
                                   std::size_t row_bytes) {
        return std::size_t(std::max(window_slots, fixed_full_slots)) * heads * row_bytes;
    }

    void allocate(std::size_t bytes) {
        k = DeviceBuffer(bytes);
        v = DeviceBuffer(bytes);
        k.fill(0);
        v.fill(0);
    }
};

} // namespace ninfer::models
