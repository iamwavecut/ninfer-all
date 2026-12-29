#pragma once

#include "ninfer/kv_transforms.h"

#include <stdexcept>
#include <string_view>

namespace ninfer::product {

inline int parse_kv_hadamard(std::string_view value) {
    if (value == "off") { return 0; }
    if (value == "64") { return 64; }
    if (value == "128") { return 128; }
    throw std::invalid_argument("--kv-hadamard expects off, 64 or 128");
}

inline const char* kv_center_name(KvCenter center) {
    switch (center) {
    case KvCenter::Keys: return "k";
    case KvCenter::Values: return "v";
    case KvCenter::Both: return "kv";
    case KvCenter::Off: return "off";
    }
    throw std::invalid_argument("invalid KV center");
}

inline KvCenter parse_kv_center(std::string_view value) {
    if (value == "off") { return KvCenter::Off; }
    if (value == "k") { return KvCenter::Keys; }
    if (value == "v") { return KvCenter::Values; }
    if (value == "kv") { return KvCenter::Both; }
    throw std::invalid_argument("--kv-center expects off, k, v or kv");
}

} // namespace ninfer::product
