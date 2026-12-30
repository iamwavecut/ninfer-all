#pragma once

// The rotary positions of a prompt with images (Hy4-Flash's interleaved M-RoPE). A token has a
// time, a height and a width position. A text token's three are equal and one past the largest
// before them. An image of R rows of C positions (its cells and each row's newline) that begins at
// p has time p, height p + row and width p + column, and the text behind it goes on at
// p + max(R, C). Without an image all three are the token's index.

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ninfer::models::hy4_flash {

// An image's place in a prompt: `rows` rows of `columns` positions, newlines included, from token
// `begin` on.
struct ImageSpan {
    std::uint32_t begin = 0, rows = 0, columns = 0;
};

class ImagePositions {
public:
    using Axes = std::array<std::int32_t, 3>; // time, height, width

    ImagePositions() = default;

    explicit ImagePositions(std::vector<ImageSpan> spans) : spans_(std::move(spans)) {
        std::sort(spans_.begin(), spans_.end(),
                  [](const ImageSpan& a, const ImageSpan& b) { return a.begin < b.begin; });
        std::int64_t shift = 0;
        std::uint64_t end  = 0;
        for (const ImageSpan& span : spans_) {
            const std::uint64_t count = std::uint64_t(span.rows) * span.columns;
            if (count == 0 || span.begin < end) {
                throw std::invalid_argument("Hy4-Flash: empty or overlapping image spans");
            }
            end = span.begin + count;
            shift += std::int64_t(std::max(span.rows, span.columns)) - std::int64_t(count);
            shifts_.push_back(shift);
        }
    }

    [[nodiscard]] bool empty() const noexcept { return spans_.empty(); }

    // The positions of token `token`.
    [[nodiscard]] Axes at(std::uint32_t token) const noexcept {
        const auto next = std::upper_bound(
            spans_.begin(), spans_.end(), token,
            [](std::uint32_t value, const ImageSpan& span) { return value < span.begin; });
        const std::size_t before = std::size_t(next - spans_.begin()); // spans that have begun
        if (before == 0) { return same(token); }
        const ImageSpan& span    = spans_[before - 1];
        const std::uint32_t cell = token - span.begin;
        if (std::uint64_t(cell) >= std::uint64_t(span.rows) * span.columns) {
            return same(std::int64_t(token) + shifts_[before - 1]);
        }
        const std::int64_t first =
            std::int64_t(span.begin) + (before > 1 ? shifts_[before - 2] : 0);
        return {std::int32_t(first), std::int32_t(first + cell / span.columns),
                std::int32_t(first + cell % span.columns)};
    }

private:
    [[nodiscard]] static Axes same(std::int64_t position) noexcept {
        return {std::int32_t(position), std::int32_t(position), std::int32_t(position)};
    }

    std::vector<ImageSpan> spans_;
    std::vector<std::int64_t> shifts_; // of the tokens behind each span
};

} // namespace ninfer::models::hy4_flash
