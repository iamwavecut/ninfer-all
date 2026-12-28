#pragma once

// Products of the TCQ*_ROW_FP16 rows (QuantLayout::CodeRows, decoded by
// ops/moe_experts/tcq_decode.cuh) with rows that ops::hadamard_mix_split has rotated and split. For
// every row r and input column t
//
//   out[t][r] = float(sum_j code[r][j] * (128 h[t][j] + l[t][j])) * (x.scales[t] / 36) * scale[r]
//
// in FP32. The sum is an integer, so a value does not depend on the call's other columns or on the
// route. The converter keeps a row's sum of |code| at or below 2^17, which holds it within INT32.
//
// tcq_expert_rows computes the pairs a routing groups by expert (gguf::MoeRouting), each expert of
// its own width; tcq_rows one matrix for every column. Three routes decode the weights as they
// multiply:
//  - simt (every card): a warp four rows of an expert, decoded for each pair.
//  - octets (sm_75 and newer): a warp 16 rows of an expert, decoded once for up to eight pairs, on
//    tensor cores.
//  - mma (sm_75 and newer): a block 128 rows for 64 pairs of an expert on tensor cores.
// The device profile's key "moe_tcq_rows" names the route of a call of `pairs` pairs. Without an
// answer cards with tensor cores take octets from kTcqRowsOctetPairs pairs on and mma from
// kTcqRowsMmaPairs, Turing from half as many. One matrix takes simt for a column, octets for up to
// eight, on Turing four, and mma past them. Inputs in the order of lanes (SplitRows::by_lanes) take
// simt whatever their number: tcq_input_at names the order of a route.

#include "core/device_buffer.h"
#include "core/qtype.h"
#include "ops/linear/gguf/ggml_bridge_args.h"
#include "ops/rotation/hadamard_mix.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <span>

namespace ninfer::ops {

inline constexpr int kTcqRowsOctetPairs = 24, kTcqRowsMmaPairs = 2048;

enum class TcqRowsRoute : std::uint8_t { Simt, Octets, Mma };

// The routes of the current device: the experts' for a call of `pairs` pairs, one matrix's.
[[nodiscard]] TcqRowsRoute tcq_rows_route(int pairs);
[[nodiscard]] TcqRowsRoute tcq_matrix_route(int columns);

// Split rows at `memory` in the order the products of `route` read.
[[nodiscard]] SplitRows tcq_input_at(void* memory, int rows, int k, TcqRowsRoute route);

// The formats of a layer's experts on the current device: one for all, or a table by expert.
class TcqExpertRates {
public:
    TcqExpertRates() = default;
    explicit TcqExpertRates(std::span<const QType> formats); // by expert

    // The bits a step of every expert, or 0 where they differ and table() holds each one's.
    [[nodiscard]] int rate() const noexcept { return rate_; }

    [[nodiscard]] const std::uint8_t* table() const noexcept {
        return static_cast<const std::uint8_t*>(table_.p);
    }

private:
    int rate_ = 0;
    DeviceBuffer table_;
};

// The experts' matrices by expert: the code rows (4-byte aligned) and the FP16 scales of the rows.
struct TcqExpertBank {
    const void* const* codes    = nullptr;
    const void* const* scales   = nullptr;
    const TcqExpertRates* rates = nullptr;
    const void* table           = nullptr; // INT8 [1024][4], 16-byte aligned
};

// `rows` rows an expert over k values, k a multiple of 1152. The input column of pair p is
// p / x_div; out is [pairs][rows].
void tcq_expert_rows(const TcqExpertBank& bank, int rows, int k, const gguf::MoeRouting& routing,
                     int max_active, int pairs, const SplitRows& x, int x_div, float* out,
                     cudaStream_t stream);

// One matrix: out[t * out_stride + r], or with `places` out[t * out_stride + places[r]].
struct TcqMatrix {
    const void* codes  = nullptr;
    const void* scales = nullptr;
    const void* table  = nullptr;
    QType format       = QType::TCQ2_ROW_FP16;
    int rows = 0, k = 0;
};

void tcq_rows(const TcqMatrix& matrix, const SplitRows& x, int columns, float* out,
              std::int64_t out_stride, const std::int32_t* places, cudaStream_t stream);

} // namespace ninfer::ops
