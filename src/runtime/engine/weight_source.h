#pragma once

#include "artifact/reader.h"
#include "ninfer/engine_options.h"

namespace ninfer::runtime {

// What an Engine's artifact readers put where the weights go, and how they read it.
[[nodiscard]] inline artifact::WeightSource weight_source(const EngineOptions& options) noexcept {
    const auto blocks = [&] {
        switch (options.model_io) {
        case ModelIo::Direct:
            return artifact::BlockReads::Direct;
        case ModelIo::Buffered:
            return artifact::BlockReads::Buffered;
        case ModelIo::Automatic:
            break;
        }
        return artifact::BlockReads::Automatic;
    }();
    return {.values =
                options.memory_plan ? artifact::WeightValues::Zero : artifact::WeightValues::Stored,
            .blocks = blocks};
}

} // namespace ninfer::runtime
