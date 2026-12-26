#pragma once

#include <cstddef>
#include <cstdint>

namespace ninfer::models::qwen3_5 {

// --kv-recall: a decode or verification call's full attention over its own page, the newest
// `recent_pages` before it and the `select_pages` older ones its queries choose; zero reads all.
struct KvRecall {
    std::uint32_t select_pages = 0;
    std::uint32_t recent_pages = 0;

    [[nodiscard]] constexpr bool enabled() const noexcept { return select_pages != 0; }
};

// The page index of every attention layer beside the choice (ninfer/ops/kv_recall.h).
struct KvRecallView {
    std::uint8_t* index     = nullptr;
    std::size_t layer_bytes = 0;
    KvRecall pages;

    [[nodiscard]] std::uint8_t* layer(std::uint32_t compact) const noexcept {
        return index + layer_bytes * compact;
    }
};

} // namespace ninfer::models::qwen3_5
