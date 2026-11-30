#pragma once

// --loop-adapter, --loop-passes, --loop-cd-omega and --loop-cd-ref, which ninfer, ninfer-serve
// and ninfer-perplexity share: the loop adapter a Qwen3.5-core model runs and how, and
// LoopCD-Hidden on Inkling 2's looped core (LoopDepthOptions).

#include "ninfer/model_enums.h"

#include <charconv>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

namespace ninfer::product {

// The help lines, in the 32-column layout of ninfer's and ninfer-serve's help.
inline constexpr const char* kLoopDepthHelp =
    "  --loop-adapter PATH           A loop adapter overlay (docs/looped-qwen.md),\n"
    "                                or OWNER/REPO[:FILE] on the Hugging Face Hub:\n"
    "                                its loop, and its MTP head if it has one,\n"
    "                                replace the artifact's own\n"
    "  --loop-passes N               A model with a loop adapter (docs/looped-qwen.md):\n"
    "                                passes over its core layers (default: the\n"
    "                                adapter's, 3 for Looped Qwen3.8-27B; 1 runs\n"
    "                                the base model)\n"
    "  --loop-cd-omega X|auto        LoopCD-Hidden weight on the last pass (auto:\n"
    "                                the artifact's, 0.15, with three or more\n"
    "                                passes; 0 turns it off). A request with\n"
    "                                thinking off runs without it. Inkling 2:\n"
    "                                off unless given, for every request\n"
    "  --loop-cd-ref prev|first      LoopCD-Hidden reference: the pass before the\n"
    "                                last (default; Inkling 2: the first pass)\n"
    "                                or the first pass\n";

[[nodiscard]] inline const char* loop_cd_reference_name(LoopCdReference reference) {
    switch (reference) {
    case LoopCdReference::Artifact: return "artifact";
    case LoopCdReference::Previous: return "prev";
    case LoopCdReference::First: return "first";
    }
    return "artifact";
}

// Applies `option` when it is one of the loop flags, taking its argument from `value()`; false
// leaves it to the caller.
template <class Value>
bool parse_loop_depth_option(std::string_view option, LoopDepthOptions& out, Value&& value) {
    if (option == "--loop-adapter") {
        const std::string path(value());
        if (path.empty()) { throw std::invalid_argument("--loop-adapter needs a path"); }
        out.adapter = path;
        return true;
    }
    if (option == "--loop-passes") {
        const std::string_view text(value());
        std::uint32_t passes = 0;
        const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), passes);
        if (error != std::errc{} || end != text.data() + text.size() || passes == 0) {
            throw std::invalid_argument("--loop-passes must be a positive integer");
        }
        out.passes = passes;
        return true;
    }
    if (option == "--loop-cd-omega") {
        const std::string text(value());
        if (text == "auto") {
            out.cd_omega.reset();
            return true;
        }
        std::size_t used = 0;
        float omega      = 0;
        try {
            omega = std::stof(text, &used);
        } catch (const std::exception&) { used = 0; }
        if (used != text.size() || !std::isfinite(omega)) {
            throw std::invalid_argument("--loop-cd-omega must be a finite number or auto");
        }
        out.cd_omega = omega;
        return true;
    }
    if (option == "--loop-cd-ref") {
        const std::string_view text(value());
        if (text == "prev") {
            out.cd_reference = LoopCdReference::Previous;
        } else if (text == "first") {
            out.cd_reference = LoopCdReference::First;
        } else {
            throw std::invalid_argument("--loop-cd-ref must be prev or first");
        }
        return true;
    }
    return false;
}

} // namespace ninfer::product
