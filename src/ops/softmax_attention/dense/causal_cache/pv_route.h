#pragma once

#include "ninfer/kv_cache_storage.h"
#include "ops/common/device_route_lookup.h"

#include <string>

namespace ninfer::ops::detail {

// Decode has a PV choice for all five INT8-family codings. Prompt has it for three.
inline const char* pv_coding_name(KvCacheStorage storage) {
    switch (storage) {
    case KvCacheStorage::RotatedInt8KeyInt4ValueGroup64: return "rk8v4";
    case KvCacheStorage::RotatedLloyd4KeyInt4Value: return "rk4v4";
    case KvCacheStorage::RotatedInt4KeyInt4ValueE8: return "rk4v4-e8";
    case KvCacheStorage::RotatedE8RootKeyInt4Value: return "rk2v4-e8";
    case KvCacheStorage::Int8Group64: return "int8";
    default: return nullptr;
    }
}

inline bool prompt_pv_supported(KvCacheStorage storage) {
    return storage == KvCacheStorage::RotatedInt8KeyInt4ValueGroup64 ||
           storage == KvCacheStorage::RotatedLloyd4KeyInt4Value ||
           storage == KvCacheStorage::RotatedInt4KeyInt4ValueE8;
}

inline std::string pv_key(bool prompt, KvCacheStorage storage, int q, int kv) {
    return std::string(prompt ? "attn_pv_f16/prompt/" : "attn_pv_f16/decode/") +
           pv_coding_name(storage) + "/" + std::to_string(q) + "x" + std::to_string(kv);
}

inline bool pv_schedule(bool prompt, KvCacheStorage storage, int q, int kv) {
    if (!pv_coding_name(storage) || (prompt && !prompt_pv_supported(storage))) { return false; }
    const auto key = pv_key(prompt, storage, q, kv);
    if (device_route_measured(key, 1)) { return device_route_schedule(key, 1) == "on"; }
    return device_route_schedule(prompt ? "attn_pv_f16/prompt" : "attn_pv_f16/decode", 1) == "on";
}

} // namespace ninfer::ops::detail
