#pragma once

// Split storage for a Mistral 5 attention row when large K/V rows move to pinned host memory.
// The executor uses these compact layouts only when host NUMA residency is active; ordinary rows
// keep row_layout directly.

#include "models/mistral5/kv_rows.h"

namespace ninfer::models::mistral5 {

struct HostKvRowLayout {
    int values       = 0; // offset of value codes in the host row; -1 for Index
    int key_scales   = 0; // -1 when the form has no key scales
    int value_scales = 0;
    int bytes        = 0;
};

struct DeviceIndexRowLayout {
    int scale = 0; // offset of the exponent byte; -1 for BF16
    int bytes = 0;
};

struct SplitKvRowLayout {
    HostKvRowLayout host;
    DeviceIndexRowLayout index;
    int original_bytes = 0;
};

NINFER_KV_ROW_HOST_DEVICE constexpr int align_row_bytes(int bytes) {
    return (bytes + 15) / 16 * 16;
}

// The split path has no host plane for sealed Index rows and cannot share the device page pool's
// combined-row granules. Those configurations keep the ordinary device layout.
NINFER_KV_ROW_HOST_DEVICE constexpr bool host_kv_supported(KvForm form, bool paged) {
    return form != KvForm::Index && !paged;
}

// The host row contains only keys, values and their scales. The device row contains only indexer
// keys and, outside BF16, their exponent byte. Both row strides stay 16-byte aligned for the
// existing vector loads. Index already has this split beside its sealed K/V pages.
NINFER_KV_ROW_HOST_DEVICE constexpr SplitKvRowLayout split_kv_row_layout(KvForm form) {
    if (form == KvForm::Index) {
        return {{.values = -1, .key_scales = -1, .value_scales = -1, .bytes = 0},
                {.scale = 128, .bytes = 144}, row_layout(KvForm::Index).bytes};
    }
    if (form == KvForm::Bf16) {
        return {{.values = 512, .key_scales = -1, .value_scales = -1, .bytes = 1024},
                {.scale = -1, .bytes = 256}, row_layout(KvForm::Bf16).bytes};
    }
    const RowLayout original = row_layout(form);
    const int values       = code_bytes(key_coding(form));
    const int key_scales   = values + code_bytes(value_coding(form));
    const int value_scales = key_scales + scale_bytes(key_coding(form));
    const int bytes        = align_row_bytes(value_scales + scale_bytes(value_coding(form)));
    return {{.values = values, .key_scales = key_scales, .value_scales = value_scales,
             .bytes = bytes},
            {.scale = 128, .bytes = 144}, original.bytes};
}

} // namespace ninfer::models::mistral5
