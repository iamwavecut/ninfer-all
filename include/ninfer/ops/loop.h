#pragma once

#include "core/arena.h"
#include "core/tensor.h"

#include <cuda_runtime.h> // cudaStream_t

#include <cstddef>
#include <cstdint>
#include <span>

namespace ninfer::ops {

/**
 * Recurrent-depth loop Ops: a loop adapter's low-rank products, its workspace entry and
 * cross-pass mixer, and LoopCD-Hidden (docs/looped-qwen.md).
 *
 * Shapes follow the Tensor convention (ne[0] fastest). Activations are contiguous BF16 [H, T]
 * (column t is token t). A low-rank down matrix is FP32 [K, R] (row r of the adapter's [R, K] matrix
 * contiguous over its K inputs), an up matrix FP32 [R, N]. A gate row is an FP32 vector; an empty
 * Tensor is a row of zeros.
 *
 * Every oracle evaluates the formula naively in FP64 from the represented inputs (the BF16
 * activations and the FP32 parameters). An FP32 output is compared with that value directly; a BF16
 * output is promoted and compared, its single storage rounding belonging to the Op's criterion.
 * Reduction order and intermediate precision (FP32 at least) are private choices; results are
 * deterministic for a given shape. No input aliases an output unless an Op says so.
 */

// The gate a low-rank expansion scales rank r by: g[r] = scale * (1 + pass[r] + remaining[r]).
struct LowRankGate {
    Tensor pass;
    Tensor remaining;
    float scale = 1.0F;
};

// The most down matrices one low-rank product reads.
inline constexpr std::size_t kLowRankMaximumDowns = 4;

// u[offset_i + r, t] = sum_k A_i[k, r] * x[k, t] for x BF16 [K, T] contiguous and each down matrix
// A_i FP32 [K, R_i] contiguous (one to four, sum of R_i = R <= 128), u FP32 [R, T] contiguous: the
// matrices' rank rows follow each other in u, offset_i = R_0 + ... + R_(i-1). Workspace:
// lowrank_project_workspace_bytes(K, R, first, last) for T in [first, last].
[[nodiscard]] std::size_t lowrank_project_workspace_bytes(std::int32_t inputs, std::int32_t rank,
                                                          std::int32_t first, std::int32_t last);
void lowrank_project(const Tensor& x, std::span<const Tensor> downs, Tensor& u,
                     WorkspaceArena& workspace, cudaStream_t stream);

// destination[n, t] = bf16(destination[n, t] + sum_r B[r, n] * g[r] * u[rank_offset + r, t]) for
// B FP32 [R, N] contiguous, u FP32 [>= rank_offset + R, T] contiguous, destination BF16 [N, T]
// with contiguous rows in each column and any column stride (rows of a wider plane); g from
// `gate` (pass and remaining FP32 [R] or empty). Several expansions may read one u, each its own
// rank rows. The destination is updated in place; no workspace.
void lowrank_expand_add(const Tensor& u, std::int32_t rank_offset, const Tensor& up,
                        const LowRankGate& gate, Tensor& destination, cudaStream_t stream);

// A per-channel vector v[i] = base[i] + pass[i] + remaining[i] (FP32 [H] each; pass and remaining
// may be empty), the effective value of one pass's gate.
struct LoopGateRow {
    Tensor base;
    Tensor pass;
    Tensor remaining;
};

// Workspace of loop_entry and loop_mix for T in [first, last] with rank R and hidden H.
[[nodiscard]] std::size_t loop_entry_workspace_bytes(std::int32_t hidden, std::int32_t rank,
                                                     std::int32_t first, std::int32_t last);
[[nodiscard]] std::size_t loop_mix_workspace_bytes(std::int32_t hidden, std::int32_t rank,
                                                   std::int32_t first, std::int32_t last);

/**
 * Workspace entry of a recurrent pass. With a = anchor[:, t], m = previous[:, t] (BF16 [H, T]):
 *
 *   ns    = m * w_s / sqrt(mean(m^2) + 1e-5),   na = a * w_a / sqrt(mean(a^2) + 1e-5)
 *   s_hat = ns * sqrt(mean(a^2) + 1e-6) / sqrt(mean(ns^2) + 1e-6)
 *   delta = up^T (down^T [ns; na])               down FP32 [2H, R], up FP32 [R, H]
 *   out   = a + tanh(gs) * (s_hat - a) + gm * delta
 *
 * w_s, w_a are FP32 [H]; gs and gm are gate rows. `out` is BF16 [H, T] and may not alias anchor or
 * previous.
 */
void loop_entry(const Tensor& anchor, const Tensor& previous, const Tensor& state_norm,
                const Tensor& anchor_norm, const Tensor& down, const Tensor& up,
                const LoopGateRow& state_gate, const LoopGateRow& mix_gate, Tensor& out,
                WorkspaceArena& workspace, cudaStream_t stream);

/**
 * Cross-pass mixer before a core layer of a recurrent pass, in place on x (BF16 [H, T]) with
 * m = previous[:, t]:
 *
 *   u = down^T (m * w / sqrt(mean(m^2) + 1e-5)),   x <- bf16(x + kappa * x + gamma * up^T u)
 *
 * w FP32 [H], down FP32 [H, R], up FP32 [R, H]; kappa and gamma are gate rows. previous may not
 * alias x.
 */
void loop_mix(Tensor& x, const Tensor& previous, const Tensor& norm, const Tensor& down,
              const Tensor& up, const LoopGateRow& kappa, const LoopGateRow& gamma,
              WorkspaceArena& workspace, cudaStream_t stream);

/**
 * LoopCD-Hidden, in place on m (BF16 [H, T]) against reference (BF16 [H, T]):
 *
 *   h = m + omega(t) * (m - reference),   m <- bf16(h * sqrt(mean(m^2) + 1e-6) / sqrt(mean(h^2) + 1e-6))
 *
 * with the RMS match applied when `rms_match`. Column t belongs to lane L(t) = rows[t / row_width]
 * (rows I32, one entry per row of columns); omega(t) = lane_omega[L(t)] (FP32 [lanes]), zero for a
 * lane outside [0, lanes). A column of omega zero is left exactly as it was.
 */
struct LoopLaneOmega {
    Tensor lane_omega;
    Tensor rows;
    std::int32_t row_width = 1;
};
void loop_cd_hidden(Tensor& m, const Tensor& reference, const LoopLaneOmega& omega, bool rms_match,
                    cudaStream_t stream);

/**
 * The input of a head calibrated on a model's last-layer residual r, from its final-normed hidden
 * x = rmsnorm(r, from_weight) (docs/looped-qwen.md): with g = unit_offset ? 1 + w : w,
 *
 *   out[d, t] = bf16(x[d, t] * g_to[d] / g_from[d])
 *
 * which is rmsnorm(r, to_weight) of the same r up to x's storage rounding (both norms share r's
 * scale). x and out are contiguous BF16 [D, T]; out may be x. from_weight and to_weight are
 * contiguous BF16 or FP32 [D]. A channel whose from-gain is zero carries no value of r and writes
 * zero.
 */
void norm_reweight(const Tensor& x, const Tensor& from_weight, const Tensor& to_weight,
                   bool unit_offset, Tensor& out, cudaStream_t stream);

} // namespace ninfer::ops
