#pragma once

// A layer's routed experts of a decode or verification call computed on CPU threads from the stored
// GGUF blocks or STQ rows of host or disk experts: ExpertDelivery's CPU share of a call's misses,
// for the families whose experts are gated MLPs. For each pair, the activation of the expert's
// [gate; up] rows, rounded to BF16, its down rows over that, and each row weighted by the pair's
// route into its token's 2^-32 fixed-point sums, as the GPU computes them (gguf_expert_cpu,
// stq_expert_cpu, stq_activation.h, fixed_point.cuh). The products are the GPU's bit for bit and
// integer sums do not depend on order, so no split of a call's misses changes a bit of the layer's
// output.

#include "core/expert_delivery.h"
#include "core/qtype.h"
#include "models/expert_banks.h"
#include "models/stq_cpu_experts.h"
#include "ninfer/ops/batch_rows.h"
#include "ops/moe_experts/gguf_expert_cpu.h"
#include "ops/moe_experts/stq_activation.h"
#include "ops/moe_experts/stq_expert_cpu.h"
#include "ops/moe_experts/stq_rows.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <vector>

namespace ninfer::models {

// One layer's experts: [gate; up] rows of `hidden` values, then down rows of `width` values.
struct CpuExpertLayer {
    QType gate_up = QType::GGUF_Q4_0, down = QType::GGUF_Q4_0;
    std::int64_t gate_up_row_bytes = 0, down_row_bytes = 0;
    // Gate and up rows in two banks (ExpertBanks::split): gate_up is then the gate rows' format.
    bool split                = false;
    QType up                  = gate_up;
    std::int64_t up_row_bytes = 0;
    // [experts][2]: what multiplies an expert's gate and up values before the activation, or empty.
    std::vector<float> factors;
    // STQ banks. The gate and up rows' input comes in its basis from the GPU.
    StqCpuExperts stq;

    CpuExpertLayer() = default;
    explicit CpuExpertLayer(const ExpertBanks& bank);
    // The layer of experts [first, last) alone, numbered from 0: a device's share.
    [[nodiscard]] CpuExpertLayer part(std::size_t first, std::size_t last) const;
};

struct CpuExpertShape {
    int hidden = 0, width = 0, top_k = 0;
};

// What becomes of a pair's gate and up values (StqActivation, whose `scales` this leaves null).
struct CpuExpertActivation {
    ops::StqActivation formula;
    // Each token's values are first multiplied by a factor, which the call brings: those of GGUF rows
    // and those of STQ rows, as the family's GPU products do.
    bool token_scales = false, stq_token_scales = false;
    // Of GGUF down rows whose kernels sum in F16 (gguf::vector_activation_f16_sums): takes a pair's
    // BF16 middle, may scale it by 2^-k, and returns k.
    std::function<int(std::uint16_t* middle)> guard;
};

class CpuExperts final : public ExpertCpuProducts {
public:
    // A decode or verification call's tokens: up to 8 on the vector kernels' column groups of one
    // to eight, a wider decode call's in groups of eight.
    static constexpr int kMaxTokens = ops::kMaximumDecodeRows;

    CpuExperts(std::vector<CpuExpertLayer> layers, CpuExpertShape shape,
               CpuExpertActivation activation,
               ops::GgufCpuBackend backend = ops::GgufCpuBackend::Automatic);

    // Whether the CPU computes this layer's products.
    [[nodiscard]] static bool computes(const CpuExpertLayer& layer, CpuExpertShape shape) noexcept;
    // Gives a delivery these products: a fixed share of a call's misses, or the measured split
    // without one.
    void serve(ExpertCpuOptions& delivery, std::optional<float> dma_share, std::uint32_t threads);

    // What a call of `tokens` passes to ExpertDelivery::begin.
    struct Call {
        const void* activation = nullptr; // of GGUF rows: vector_activation_bytes(hidden, tokens)
        ops::StqExpertInput stq;          // of STQ rows
        const float* weights = nullptr;   // the pairs' routes
        const float* scales  = nullptr;   // the tokens' factors, where the layer's rows take them
    };
    [[nodiscard]] std::vector<ExpertDelivery::Input> inputs(std::size_t layer, int tokens,
                                                            const Call& call) const;
    // ExpertCpuOptions' sizes for the largest call. The products are int64 2^-32 fixed-point sums
    // [tokens][hidden] of a call's CPU pairs.
    [[nodiscard]] std::size_t input_bytes() const;
    [[nodiscard]] std::size_t product_bytes() const;

    [[nodiscard]] bool supports(std::size_t layer) const override;
    Done compute(const Work& work) override;

private:
    struct Job {
        std::int32_t expert = -1;
        std::vector<int> pairs, tokens; // per column: the pair and its token
        const std::uint8_t *gate_up = nullptr, *up_rows = nullptr, *down = nullptr;
        ops::GgufCpuActivation input, middle;
        ops::GgufCpuActivation up_input; // the up rows' of split banks in a layout of their own
        // STQ experts: the row norms and the activations.
        const std::uint16_t *gate_up_norms = nullptr, *down_norms = nullptr;
        ops::StqCpuActivation stq_input, stq_middle;
        std::vector<float> gate, up, rows;
        std::vector<std::uint16_t> middle_bf16;
        std::vector<int> exponent; // per column: the guard's power of two
    };

    [[nodiscard]] std::size_t activation_bytes(const CpuExpertLayer& layer, int tokens) const;
    [[nodiscard]] std::size_t weight_bytes(int tokens) const;
    [[nodiscard]] bool scaled(const CpuExpertLayer& layer) const;
    // Reads the job's blobs and its columns' activations, and sizes its rows.
    void open(const CpuExpertLayer& layer, const Work& work, std::size_t index, int tokens);
    // Rows [begin, end) of the job's gate, up or down matrix over its activation.
    void gate_rows(const CpuExpertLayer& layer, Job& job, bool up, int begin, int end) const;
    void down_rows(const CpuExpertLayer& layer, Job& job, int begin, int end) const;
    // Column j's BF16 middle and its quantized form for the down rows.
    void activate(const CpuExpertLayer& layer, Job& job, int j, float scale) const;

    std::vector<CpuExpertLayer> layers_;
    CpuExpertShape shape_;
    CpuExpertActivation activation_;
    ops::GgufCpuBackend backend_;
    std::vector<Job> jobs_;
};

} // namespace ninfer::models
