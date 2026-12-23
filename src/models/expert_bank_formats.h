#pragma once

// The storage of one MoE block's routed experts: a [gate; up] bank and a down bank, each in a GGUF
// block format or in BF16. The blocks run on the integer kernels of their ggml type, BF16 rows
// through ops::bf16_expert_rows. The members are named as the families' layer plans use them.

#include "core/qtype.h"
#include "ops/linear/gguf/ggml_bridge.h"
#include "ops/linear/gguf/gguf_linear.h"

namespace ninfer::models {

struct ExpertBankFormats {
    QType gate_up_format{}, down_format{};
    ops::gguf::GgmlType gate_up_type{}, down_type{}; // of the banks in blocks

    // Throws for a format that is neither.
    void set_formats(QType gate_up_bank, QType down_bank) {
        gate_up_format = gate_up_bank;
        down_format    = down_bank;
        if (gate_up_bank != QType::BF16) { gate_up_type = ops::detail::gguf_type(gate_up_bank); }
        if (down_bank != QType::BF16) { down_type = ops::detail::gguf_type(down_bank); }
    }
    // A bank in BF16: the block's calls keep BF16 activations and FP32 product rows.
    [[nodiscard]] bool bf16_experts() const {
        return gate_up_format == QType::BF16 || down_format == QType::BF16;
    }
    // Whether both banks have a matrix product for `width`-wide experts over `hidden` values.
    [[nodiscard]] bool experts_supported(int width, int hidden, bool nvfp4_a4) const {
        return (gate_up_format == QType::BF16 ||
                ops::gguf::moe_matrix_supported(gate_up_type, 2 * width, hidden, true, nvfp4_a4)) &&
               (down_format == QType::BF16 ||
                ops::gguf::moe_matrix_supported(down_type, hidden, width, true, nvfp4_a4));
    }
};

} // namespace ninfer::models
