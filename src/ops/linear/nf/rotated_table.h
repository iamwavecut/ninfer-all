#pragma once

// Rows of a token table that stores each token in one of several formats of core/qtype.h: NF and
// TCQ rows in the rotated basis of ops::HadamardMix, and BF16 rows in the plain one. The table's
// parts lie one after the other, and `rows` gives each token its row among them all.
//
//   out[i] = R^T (value(codes) * scale) of row rows[ids[i]] of an NF or TCQ part, FP32
//   out[i] = the row of a BF16 part

#include "core/qtype.h"
#include "ops/rotation/hadamard_mix.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops {

inline constexpr int kMostTableParts = 4;

struct RotatedTable {
    struct Part {
        const void* codes  = nullptr; // [rows][code_row_bytes], or BF16 [rows][k]
        const void* scales = nullptr; // FP16 [rows][code_row_scales]; null for BF16
        QType format       = QType::BF16;
        int rows           = 0;
    };

    Part parts[kMostTableParts] = {};
    int count                   = 0;
    const std::int32_t* rows    = nullptr; // [tokens] on the device
    const void* trellis_codes = nullptr; // INT8 [1024][4], 16-byte aligned; null without TCQ parts
    HadamardMix basis;
};

// Rows `ld` apart. Every id must be a token of the table.
void rotated_table_rows(const RotatedTable& table, const std::int32_t* ids, int n, float* out,
                        std::int64_t ld, cudaStream_t stream);

} // namespace ninfer::ops
