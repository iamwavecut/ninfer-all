#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>

namespace ninfer::runtime {

using VisionDigest = std::array<std::uint8_t, 32>;

enum class VisionEmbeddingModality : std::uint8_t { Image = 1, Video = 2 };

// Both digests must bind exact identities, not approximate media similarity.
// Encoder: weights, architecture, projector, numeric path and ABI revision.
// Input: exact prepared pixels/patches and all encoder controls; never prompt
// position, KV settings or question text unless actually used by the encoder.
// Rows are contiguous, projected BF16 values in the decoder input layout.
struct VisionEmbeddingKey {
    VisionDigest encoder{};
    VisionDigest input{};
    VisionEmbeddingModality modality = VisionEmbeddingModality::Image;
    std::uint64_t rows = 0;
    std::uint64_t width = 0;

    [[nodiscard]] std::size_t elements() const noexcept {
        if ((modality != VisionEmbeddingModality::Image &&
             modality != VisionEmbeddingModality::Video) || !rows || !width ||
            std::all_of(encoder.begin(), encoder.end(), [](auto b) { return b == 0; }) ||
            std::all_of(input.begin(), input.end(), [](auto b) { return b == 0; })) {
            return 0;
        }
        constexpr auto max = std::numeric_limits<std::size_t>::max() / sizeof(std::uint16_t);
        if (rows > max / width) { return 0; }
        return static_cast<std::size_t>(rows * width);
    }
};

// The aliasing shared pointer pins the original charged host allocation.
// No copy or new device allocation is needed to hand the result to an executor.
struct VisionEmbeddingLease {
    std::shared_ptr<const std::uint16_t> data;
    std::size_t elements = 0;

    [[nodiscard]] explicit operator bool() const noexcept { return data && elements; }
    [[nodiscard]] std::span<const std::uint16_t> span() const noexcept {
        return data ? std::span<const std::uint16_t>(data.get(), elements)
                    : std::span<const std::uint16_t>{};
    }
};

struct VisionEmbeddingScratch {
    std::shared_ptr<std::uint16_t> data;
    std::size_t elements = 0;
    [[nodiscard]] explicit operator bool() const noexcept { return data && elements; }
    [[nodiscard]] std::span<std::uint16_t> span() const noexcept {
        return data ? std::span<std::uint16_t>(data.get(), elements)
                    : std::span<std::uint16_t>{};
    }
};

// Optional execution-time cache; the backend may decline any operation.
// Every miss must be handled by the model's normal encoder.
class VisionEmbeddingCache {
public:
    virtual ~VisionEmbeddingCache() = default;
    // Scratch must be charged to the same live host-byte account as the cache.
    [[nodiscard]] virtual VisionEmbeddingScratch try_allocate(
        std::size_t elements) noexcept = 0;
    [[nodiscard]] virtual VisionEmbeddingLease lookup(
        const VisionEmbeddingKey& key) noexcept = 0;
    [[nodiscard]] virtual bool remember(
        const VisionEmbeddingKey& key, std::span<const std::uint16_t> output) noexcept = 0;
};

} // namespace ninfer::runtime
