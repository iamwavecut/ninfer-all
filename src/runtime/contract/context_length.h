#pragma once

// The refusal of a prompt past the Engine's context. Agents compact a conversation when a server
// refuses it, and tell this refusal from others by its words: Anthropic's "prompt is too long: N
// tokens > M maximum" and OpenAI's "maximum context length is M tokens". The message carries both.

#include <cstddef>
#include <string>

namespace ninfer::runtime {

// Preparation stops encoding one token past the context. A refused prompt is then counted whole up
// to this many contexts, and a longer one is "at least" that long.
inline constexpr std::size_t kCountedContexts = 4;

// `more`: the prompt has at least `tokens`, which is as far as it was counted.
[[nodiscard]] inline std::string prompt_too_long(std::size_t tokens, std::size_t max_context,
                                                 bool more = false) {
    const std::string limit = std::to_string(max_context);
    return std::string("prompt is too long: ") + (more ? "at least " : "") +
           std::to_string(tokens) + " tokens > " + limit +
           " maximum (this server's maximum context length is " + limit + " tokens)";
}

} // namespace ninfer::runtime
