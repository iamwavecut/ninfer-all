#pragma once

// The routed experts of a decode or verification call computed on CPU threads from the stored
// GGUF_MXFP4 blocks of host or disk experts: ExpertDelivery's CPU share of a call's misses. For
// each of its pairs the CPU gives the row of products the GPU's narrow_kernel gives, bit for bit
// (cpu_rows.h, activation.h), so no split of a call's misses changes a result. A bank of other ggml
// blocks (Layer::gguf) takes the shared GGUF rows instead, over inputs quantized to q8_1, which are
// the vector kernels' of kernels::gguf_experts bit for bit; one of STQ rows (Layer::stq) the shared
// STQ rows, over inputs rotated and quantized as kernels::stq_experts does.

#include "core/expert_delivery.h"
#include "ops/moe_experts/gguf_expert_cpu.h"
#include "ops/moe_experts/stq_expert_cpu.h"

#include <cstddef>
#include <cstdint>
#include <memory>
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

    struct StqRows {
        QType format = QType::STQ2_ROW_BF16;
        float factor = 0; // ops::stq_expert_factor
    };

    // A bank of STQ experts: the bases of the inputs of w1 and w2 and the rows of every expert that
    // the delivery serves. No bases: the CPU does not compute them.
    struct StqBank {
        std::shared_ptr<const ops::StqCpuBasis> up_basis, down_basis;
        std::vector<StqRows> up, down;
    };

    // `stq`: by bank, or none of a model without STQ experts.
    CpuExperts(int latent, int width, int routes, bool tiled, std::vector<Formats> formats = {},
               std::vector<StqBank> stq    = {},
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

    // A call of a bank of other blocks than MXFP4 or of STQ rows: an expert with its pairs.
    struct Job {
        const std::uint8_t* up   = nullptr;
        const std::uint8_t* down = nullptr;
        std::vector<int> pairs;
        const std::uint16_t *up_norms = nullptr, *down_norms = nullptr; // STQ rows
        StqRows up_rows, down_rows;
        ops::GgufCpuActivation input, middle;
        ops::StqCpuActivation stq_input, stq_middle;
        std::vector<float> rows;
        std::vector<std::uint16_t> activated;
    };

    [[nodiscard]] bool blocks(std::size_t layer) const;
    // Starts a job for every expert of a call: its blobs and pairs.
    void open_jobs(const Work& work, std::size_t blobs);
    Done compute_blocks(const Work& work);
    Done compute_stq(const Work& work);

    int latent_, width_, routes_;
    ops::GgufCpuBackend backend_;
    bool tiled_;
    std::vector<Formats> formats_;
    std::vector<StqBank> stq_;
    std::vector<Job> jobs_;
    std::vector<Group> groups_;
    std::vector<float> inputs_, middle_, rows_;
};

} // namespace ninfer::models::mistral5
