#pragma once

#include "artifact/binder.h"

#include <cstdlib>
#include <string_view>

namespace ninfer::models::dflash2 {

// The selector only gathers candidate rows. Keep the full tables off the device
// by default. Force device reads for A/B measurements of the selector lattice.
// Planning and binding must agree for the lifetime of the process.
inline artifact::Residency codebook_residency() {
    static const auto placement = [] {
        const char* value = std::getenv("NINFER_DFLASH_DEVICE_TABLES");
        return value && std::string_view(value) == "1" ? artifact::Residency::Device
                                                       : artifact::Residency::Mapped;
    }();
    return placement;
}

} // namespace ninfer::models::dflash2
