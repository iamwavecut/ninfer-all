#pragma once

#include "core/device_buffer.h"
#include "ninfer/kv_transforms.h"
#include "ops/kv_cache/row128.h"

#include <cstddef>
#include <cuda_fp16.h>

namespace ninfer::models {

// Scratch belongs to a single program. Layers use it in stream order.
// Every call that needs a center derives it anew from that sequence's cache.
struct KvRowTransforms {
    DeviceBuffer keys, values;
    int sequences = 0, heads = 0, width = 0;

    std::size_t prepare(KvTransforms options, int lanes, int kv_heads) {
        sequences = lanes;
        heads = kv_heads;
        width = options.hadamard;
        const auto bytes = std::size_t(lanes) * kv_heads * ops::kv128::kKvRowDims * sizeof(__half);
        if (bytes && options.keys()) { keys = DeviceBuffer(bytes); }
        if (bytes && options.values()) { values = DeviceBuffer(bytes); }
        return keys.bytes + values.bytes;
    }

    void bind(ops::kv128::KvPlaneView& k, ops::kv128::KvPlaneView& v) const {
        k.hadamard = width;
        const auto attach = [&](ops::kv128::KvPlaneView& plane, void* data, int prefix) {
            if (!data) { return; }
            plane.center = data;
            plane.prefix = prefix;
            plane.heads = heads;
            plane.sequences = sequences;
        };
        attach(k, keys.p, 32);
        attach(v, values.p, 64);
    }

    // A branch must never contribute to a sibling's center. If the common
    // history is too short, keep that plane in the native format for this
    // pass. Only the common history can survive the pass.
    static ops::kv128::KvPlaneView for_history(ops::kv128::KvPlaneView plane, int common) {
        if (common < plane.prefix) { plane.center = nullptr; }
        return plane;
    }
};

} // namespace ninfer::models
