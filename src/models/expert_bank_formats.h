#pragma once

// The storage of one MoE block's routed experts: every expert's [gate; up] rows in one bank and its
// down rows in another, or, where a GGUF stores gate and up rows in different formats, a bank of
// each (`split`). A bank is in a GGUF block format or in BF16, or, for a family that sets
// `takes_stq`, both banks in OrbitQuant's STQ. The blocks run on the integer kernels of their ggml
// type, BF16 rows through ops::bf16_expert_rows, STQ rows through ops::stq_expert_rows. The members
// are named as the families' layer plans use them.

#include "core/qtype.h"
#include "core/weight.h"
#include "core/weight_view.h"
#include "models/expert_banks.h"
#include "ops/linear/gguf/ggml_bridge.h"
#include "ops/linear/gguf/gguf_linear.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace ninfer::models {

struct ExpertBankFormats {
    // gate_up: the [gate; up] rows, or the gate rows alone of split banks. up is the same bank's
    // format without `split`.
    QType gate_up_format{}, up_format{}, down_format{};
    ops::gguf::GgmlType gate_up_type{}, up_type{}, down_type{}; // of the banks in blocks
    std::int64_t gate_up_row_bytes = 0, up_row_bytes = 0, down_row_bytes = 0;
    bool split     = false;
    bool takes_stq = false; // the family's products take STQ rows
    // STQ banks, whose experts may differ in width: every expert's formats. The members above are
    // then the first expert's.
    std::vector<QType> stq_gate_up, stq_down;

    // Throws for a format that is neither blocks nor BF16, nor STQ in both banks of a family that
    // takes it.
    void set_formats(QType gate_up_bank, QType up_bank, QType down_bank) {
        gate_up_format = gate_up_bank;
        up_format      = up_bank;
        down_format    = down_bank;
        if (takes_stq && is_stq(gate_up_bank) && is_stq(up_bank) && is_stq(down_bank)) { return; }
        if (gate_up_bank != QType::BF16) { gate_up_type = ops::detail::gguf_type(gate_up_bank); }
        if (up_bank != QType::BF16) { up_type = ops::detail::gguf_type(up_bank); }
        if (down_bank != QType::BF16) { down_type = ops::detail::gguf_type(down_bank); }
    }

    void set_formats(QType gate_up_bank, QType down_bank) {
        set_formats(gate_up_bank, gate_up_bank, down_bank);
    }

    // The banks a delivery copies.
    void set_banks(const ExpertBanks& banks) {
        set_formats(banks.gate_up_type, banks.up_type, banks.down_type);
        gate_up_row_bytes = std::int64_t(banks.gate_up_row_bytes);
        up_row_bytes      = std::int64_t(banks.up_row_bytes);
        down_row_bytes    = std::int64_t(banks.down_row_bytes);
        split             = banks.split;
        stq_gate_up       = banks.stq_gate_up;
        stq_down          = banks.stq_down;
    }

    // Resident banks (`up` null: joined with the gate rows). A second call, another device's share
    // of the same banks, must bring the same formats.
    void set_banks(const Weight& gate_up, const Weight* up, const Weight& down) {
        const auto row_bytes = [](const Weight& w) {
            if (w.qtype == QType::BF16) { return std::int64_t(w.k) * 2; }
            const auto block = gguf_block_shape(w.qtype);
            return std::int64_t(w.k / block.elements) * block.bytes;
        };
        const Weight& up_rows = up != nullptr ? *up : gate_up;
        if (gate_up_row_bytes != 0 &&
            (gate_up.qtype != gate_up_format || up_rows.qtype != up_format ||
             down.qtype != down_format || split != (up != nullptr))) {
            throw std::invalid_argument("one block's experts in different formats");
        }
        set_formats(gate_up.qtype, up_rows.qtype, down.qtype);
        gate_up_row_bytes = row_bytes(gate_up);
        up_row_bytes      = row_bytes(up_rows);
        down_row_bytes    = row_bytes(down);
        split             = up != nullptr;
    }
    // A bank in BF16: the block's calls keep BF16 activations and FP32 product rows.
    [[nodiscard]] bool bf16_experts() const {
        return gate_up_format == QType::BF16 || up_format == QType::BF16 ||
               down_format == QType::BF16;
    }

    // Both banks in STQ: the pointer table then holds the [gate; up] norms, the down norms, the
    // [gate; up] tiles and the down tiles.
    [[nodiscard]] bool stq_experts() const { return is_stq(gate_up_format); }

    [[nodiscard]] std::size_t expert_bytes(int width, int hidden) const {
        return std::size_t(width) * std::size_t(gate_up_row_bytes + up_row_bytes) +
               std::size_t(hidden) * std::size_t(down_row_bytes);
    }

    // One product of the gate and up rows: `rows` rows of each expert in `format`, read through
    // projection `table` of the block's pointer table, its FP32 result at `offset` of the call's
    // plane. Joined banks take one product, whose plane holds [2 * width] rows a pair; split banks
    // two, the gate rows of every pair ([pairs][width]) and then the up rows (the SwiGLU kernels'
    // `split`).
    struct GateUp {
        QType format{};
        ops::gguf::GgmlType type{};
        std::int64_t row_bytes = 0;
        int rows               = 0;
        int table              = 0;
        std::int64_t offset    = 0;
    };

    struct GateUpProducts {
        std::array<GateUp, 2> at{};
        int count = 0;

        [[nodiscard]] const GateUp* begin() const { return at.data(); }

        [[nodiscard]] const GateUp* end() const { return at.data() + count; }
    };

    [[nodiscard]] GateUpProducts gate_up_products(int width, int pairs) const {
        if (!split) {
            return {{{{gate_up_format, gate_up_type, gate_up_row_bytes, 2 * width, 2, 0}}}, 1};
        }
        return {{{{gate_up_format, gate_up_type, gate_up_row_bytes, width, 0, 0},
                  {up_format, up_type, up_row_bytes, width, 1, std::int64_t(pairs) * width}}},
                2};
    }

    // The distance between two pairs' gate rows in that plane.
    [[nodiscard]] std::int64_t gate_up_stride(int width) const { return split ? width : 2 * width; }

    // Whether every bank has a matrix product for `width`-wide experts over `hidden` values.
    [[nodiscard]] bool experts_supported(int width, int hidden, bool nvfp4_a4) const {
        for (const GateUp& bank : gate_up_products(width, 1)) {
            if (bank.format != QType::BF16 &&
                !ops::gguf::moe_matrix_supported(bank.type, bank.rows, hidden, true, nvfp4_a4)) {
                return false;
            }
        }
        return down_format == QType::BF16 ||
               ops::gguf::moe_matrix_supported(down_type, hidden, width, true, nvfp4_a4);
    }
};

// The pointer table of resident banks: [experts] gate, [experts] up, [experts] gate again (the
// [gate; up] rows of joined banks) and [experts] down rows. Expert held[i]'s rows are the i-th of
// each bank; the other experts' entries are null. `up` is null for joined banks.
inline std::vector<const void*> expert_table(const ExpertBankFormats& f, const void* gate_up,
                                             const void* up, const void* down, int experts,
                                             int width, int hidden,
                                             std::span<const std::uint32_t> held) {
    std::vector<const void*> table(4 * std::size_t(experts), nullptr);
    const std::size_t e = std::size_t(experts);
    for (std::size_t i = 0; i < held.size(); ++i) {
        const std::uint32_t x = held[i];
        const auto* gate      = static_cast<const std::byte*>(gate_up) +
                           std::int64_t(i) * (f.split ? 1 : 2) * width * f.gate_up_row_bytes;
        table[x] = gate;
        table[e + x] =
            f.split ? static_cast<const std::byte*>(up) + std::int64_t(i) * width * f.up_row_bytes
                    : gate + std::int64_t(width) * f.gate_up_row_bytes;
        table[2 * e + x] = gate;
        table[3 * e + x] =
            static_cast<const std::byte*>(down) + std::int64_t(i) * hidden * f.down_row_bytes;
    }
    return table;
}

// Whether a resident bank holds STQ rows.
inline bool is_stq_bank(const WeightView& bank) {
    return !bank.parts.empty() && bank.parts.front().parent != nullptr &&
           is_stq(bank.parts.front().parent->geometry.format);
}

// The pointer table of resident STQ banks, in the order of ExpertBankFormats::stq_experts, and the
// formats of the experts `held`, whose rows the banks' parts hold one after the other. An expert of
// another device has no entry, and the first held one's format.
inline std::vector<const void*> stq_expert_table(ExpertBankFormats& f, const WeightView& gate_up,
                                                 const WeightView& down, int experts, int width,
                                                 int hidden, std::span<const std::uint32_t> held) {
    const auto e = std::size_t(experts);
    std::vector<const void*> table(4 * e, nullptr);
    const auto bank = [&](const WeightView& view, int rows, std::size_t norms, std::size_t tiles) {
        std::vector<QType> formats;
        std::size_t i = 0;
        for (const WeightRegion& part : view.parts) {
            const WeightRowPlanes planes = weight_row_planes(part);
            const QType format           = part.parent->geometry.format;
            if (!is_stq(format) || planes.row_count % std::uint64_t(rows) != 0) {
                throw std::invalid_argument("STQ experts: a part of a bank is whole STQ experts");
            }
            formats.resize(e, format);
            for (std::uint64_t row = 0; row < planes.row_count; row += std::uint64_t(rows), ++i) {
                const std::uint32_t x = held[i];
                formats[x]            = format;
                table[norms * e + x]  = planes.scales + row * planes.scale_row_bytes;
                table[tiles * e + x]  = planes.codes + row * planes.code_row_bytes;
            }
        }
        return formats;
    };
    if (gate_up.shape.at(0) != held.size() * 2 * std::size_t(width) ||
        down.shape.at(0) != held.size() * std::size_t(hidden)) {
        throw std::invalid_argument("STQ experts: a bank holds other experts than its device");
    }
    f.stq_gate_up = bank(gate_up, 2 * width, 0, 2);
    f.stq_down    = bank(down, hidden, 1, 3);
    f.set_formats(f.stq_gate_up.front(), f.stq_down.front());
    f.split = false;
    return table;
}

} // namespace ninfer::models
