#pragma once

#include <optional>
#include <string_view>

namespace ninfer::models::qwen3_5::frontend {

// A text of tools/chat_templates, which is part of the binary.
struct MaintainedTemplate {
    std::string_view release; // the models whose official text it derives from
    std::string_view name;    // its file
    std::string_view source;
};

// The maintained text for an official Qwen text, which is recognized byte for byte; none for any
// other text. An official text raises at a system message after the first message and at tool
// results whose user message is gone; the maintained text renders both. Where the two texts render
// the same conversation, they write the same prompt but for two cases: an assistant prefill, which
// the official text puts behind an empty reasoning block, and tool results in front of a
// conversation, whose user header the official text leaves out.
[[nodiscard]] std::optional<MaintainedTemplate> maintained_template(std::string_view official);

} // namespace ninfer::models::qwen3_5::frontend
