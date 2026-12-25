#pragma once

// Routed-expert products over OrbitQuant's STQ rows (QType::STQ*_ROW_BF16 in
// QuantLayout::TrellisTiles) for the pairs a routing groups by expert (gguf::MoeRouting).
//
// An expert's `rows` x K matrix is its 16 x 16 tiles, sixteen rows' together, and one BF16 norm a
// row. Its input is a column of the experts' basis (Weight::rpbh): the column's RPBH rotation as
// INT8 codes with one FP32 scale. For every pair p of an active expert e
//
//   out[p][r] = ((sum_j code(W_e)[r][j] * codes[p / x_div][j]) * scales[p / x_div] * norm_e[r])
//               * factor
//
// in FP32, factor = int8_scale(bits) / sqrt(K) * code_scale: the arithmetic and the bits of
// ops::detail::orbit_linear on that expert. The sum is an integer, so a pair's row does not depend
// on the call's other pairs or on the route. Other pairs' rows of out are left as they are.
//
// Three routes, whose kernels decode the weights as they multiply:
//  - simt (every card): a block a (16 rows, expert), four pairs at a time, each decoding the rows.
//  - wide (every card): a block a (32 rows, 64 pairs of an expert), decoding the rows once.
//  - mma (sm_80 and newer): a block a (128 rows, 64 pairs of an expert) on tensor cores.
// The device profile's key "moe_stq_rows" names the route of a call of `pairs` pairs. Without an
// answer, calls of kStqRowsMmaPairs pairs or more take mma where the card has tensor cores, and
// calls of kStqRowsWidePairs or more wide elsewhere.

#include "core/qtype.h"
#include "core/weight.h"
#include "ops/linear/gguf/ggml_bridge_args.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

inline constexpr int kStqRowsMmaPairs  = 1024;
inline constexpr int kStqRowsWidePairs = 2048;

enum class StqRowsRoute : std::uint8_t { Simt, Wide, Mma };

// The route a call of `pairs` pairs takes on the current device.
[[nodiscard]] StqRowsRoute stq_rows_route(int pairs);

// The input columns of a call in the experts' basis.
struct StqExpertInput {
    const std::int8_t* codes = nullptr; // [columns][k]
    const float* scales      = nullptr; // [columns]
};

// `factor` for rows of `format` over k values.
[[nodiscard]] float stq_expert_factor(QType format, int k, const RpbhInput& basis);

// Bytes of stq_expert_input's workspace for `columns` columns of k values, a multiple of 256.
[[nodiscard]] std::size_t stq_expert_input_bytes(int columns, int k, const RpbhInput& basis);

// Rotates and quantizes the BF16 rows x [columns][k] into `workspace` (256-byte aligned).
[[nodiscard]] StqExpertInput stq_expert_input(const __nv_bfloat16* x, int columns, int k,
                                              const RpbhInput& basis, void* workspace,
                                              cudaStream_t stream);

// W_e: the tiles at tiles_table[e] (16-byte aligned) and the BF16 norms at norms_table[e] of `rows`
// rows over k values, both whole tiles.
void stq_expert_rows(const void* const* tiles_table, const void* const* norms_table, QType format,
                     int rows, int k, const RpbhInput& basis, const gguf::MoeRouting& routing,
                     int max_active, int pairs, const StqExpertInput& x, int x_div, float* out,
                     cudaStream_t stream);

} // namespace ninfer::ops
