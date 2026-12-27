#pragma once

#include "ninfer/engine_options.h"

#include <stdexcept>
#include <string_view>

namespace ninfer::product {

inline ModelIo parse_model_io(std::string_view text) {
    if (text == "auto") { return ModelIo::Automatic; }
    if (text == "direct") { return ModelIo::Direct; }
    if (text == "buffered") { return ModelIo::Buffered; }
    throw std::invalid_argument("--model-io must be auto, direct or buffered");
}

inline constexpr std::string_view kModelIoHelp =
    "  --model-io auto|direct|buffered  how the start reads the model's weights: past\n"
    "                                the system's file cache, or through it, which\n"
    "                                keeps them for the next start; auto (default) is\n"
    "                                direct, but buffered for a model on a network\n"
    "                                share under Windows\n";

} // namespace ninfer::product
