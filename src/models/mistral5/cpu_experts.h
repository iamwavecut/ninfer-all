#pragma once

// The routed experts of a decode or verification call computed on CPU threads from the stored
// GGUF_MXFP4 blocks of host or disk experts: ExpertDelivery's CPU share of a call's misses. For
// each of its pairs the CPU gives the row of products the GPU's narrow_kernel gives, bit for bit
// (cpu_rows.h, activation.h), so no split of a call's misses changes a result. A bank of other ggml
// blocks (Layer::gguf) takes the shared GGUF rows instead, over inputs quantized to q8_1, which are
// the vector kernels' of kernels::gguf_experts bit for bit.

#include "core/expert_delivery.h"
#include "ops/moe_experts/gguf_expert_cpu.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ninfer::models::mistral5 {

class CpuExperts final : public ExpertCpuProducts {
public:
    // The experts of a model whose latent rows have `latent` values and whose experts `width` rows,
    // `routes` of them a token (kernels::route); `tiled`: their w2 is in column tiles. `formats`:
    // each bank's w1 and w2, or none where all are MXFP4.
    struct Formats {
        QType up = QType::GGUF_MXFP4, down = QType::GGUF_MXFP4;
    };

    CpuExperts(int latent, int width, int routes, bool tiled, std::vector<Formats> formats = {},
               ops::GgufCpuBackend backend = ops::GgufCpuBackend::Automatic);

    // The tokens' BF16 latents [tokens][latent], what a call passes to ExpertDelivery::begin.
    [[nodiscard]] static std::size_t input_bytes(int latent, int tokens);
    // BF16 rows [pairs][latent] of a call; those of the GPU's pairs are left as they were.
    [[nodiscard]] static std::size_t product_bytes(int latent, int tokens, int routes);

    [[nodiscard]] bool supports(std::size_t layer) const override;

    Done compute(const Work& work) override;

private:
    // Up to kCpuColumns pairs of one expert, whose rows are decoded once.
    struct Group {
        const std::uint8_t* up   = nullptr;
        const std::uint8_t* down = nullptr;
        int pairs[4]             = {};
        int size                 = 0;
        std::size_t at           = 0; // its first column of middle_ and rows_
    };

    // A call of a bank of other blocks than MXFP4: an expert with its pairs.
    struct Job {
        const std::uint8_t* up   = nullptr;
        const std::uint8_t* down = nullptr;
        std::vector<int> pairs;
        ops::GgufCpuActivation input, middle;
        std::vector<float> rows;
        std::vector<std::uint16_t> activated;
    };

    [[nodiscard]] bool blocks(std::size_t layer) const;
    Done compute_blocks(const Work& work);

    int latent_, width_, routes_;
    ops::GgufCpuBackend backend_;
    ops::GgufCpuBackend blocks_backend_;
    bool tiled_;
    std::vector<Formats> formats_;
    std::vector<Job> jobs_;
    std::vector<Group> groups_;
    std::vector<float> inputs_, middle_, rows_;
};

} // namespace ninfer::models::mistral5
