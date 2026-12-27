#pragma once

#include "core/hadamard_signs.h"
#include "core/tensor.h"
#include "core/weight.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops {

/**
 * Op: hadamard_transform
 *
 * Math / indexing:
 *   With B = signs.block, for every column t and every B-block b of the fastest axis, i, j in
 * [0,B): forward: out[b*B+i, t] = B^-1/2 * sum_j H[i][j] * signs[b*B+j] * x[b*B+j, t] inverse:
 * out[b*B+i, t] = B^-1/2 * signs[b*B+i] * sum_j H[i][j] * x[b*B+j, t] where H[i][j] =
 * (-1)^popcount(i & j) is the order-B Sylvester Walsh-Hadamard matrix. The forward form is the
 * activation-side transform of a Hadamard-rotated checkpoint
 *   (`y = W_r · FWHT(s ⊙ a)`); the inverse form restores a rotated table row to the primal
 *   basis (`e = s ⊙ FWHT(z)`). H is symmetric and B^-1/2 H is orthonormal, so the two forms are
 *   mutually inverse up to rounding.
 *
 * Logical shapes / supported domain:
 *   B is 512, 1024 or 4096. x and out are same-shaped contiguous BF16 tensors whose fastest extent
 *   K = ne[0] is a positive multiple of B; every other extent is a batch axis (T = numel / K
 *   columns). signs is contiguous BF16 [K] holding +1 or -1. The registered checkpoints use B =
 * 1024 with K in {5120, 6144, 17408}, B = 512 with {2048, 2560, 4096, 6144, 9216} and B = 4096 with
 *   {4096, 12288}; the Op accepts every positive multiple of B. x, signs and out are 16-byte
 *   aligned (the lanes load and store eight elements at a time).
 *
 * Numeric:
 *   The oracle evaluates the definition naively in FP64 from the represented BF16 inputs. The
 *   BF16 output is promoted and compared directly with that result; output storage rounding
 *   belongs to the Op's named reduction criterion, not the oracle. Butterfly association and
 *   accumulator precision are implementation choices.
 *
 * Effects:
 *   Writes all of out. out may alias x exactly (in place); otherwise the two must not overlap.
 *   x (when not aliased) and signs are preserved.
 *
 * A non-null `vector_input`, of the forward form only, also receives out as the GGUF vector
 * products' q8_1 activation (the producers below); it overlaps none of x, signs and out.
 *
 * Workspace:
 *   None. No persistent state side effect.
 */
void hadamard_transform(const Tensor& x, const HadamardSigns& signs, bool inverse, Tensor& out,
                        cudaStream_t stream, void* vector_input = nullptr, bool transposed = false);

/**
 * Op: silu_mul_hadamard
 *
 * Math / indexing:
 *   With gate = plane[0:I, t] and up = plane[I:2I, t] for every column t, and a = the BF16
 *   rounding of silu(gate) * up (silu(x) = x / (1 + e^-x), exact fp32):
 *     out[b*B+i, t] = B^-1/2 * sum_j H[i][j] * signs[b*B+j] * a[b*B+j, t]
 *   i.e. the forward hadamard_transform of silu_mul's output, the down-projection input of a
 *   Hadamard-rotated checkpoint, in one pass over the SwiGLU plane.
 *
 * Logical shapes / supported domain:
 *   plane is contiguous BF16 [2*I, T...], out contiguous BF16 [I, T...] with I = out.ne[0] a
 *   positive multiple of B and the batch extents equal; signs is contiguous BF16 [I] of
 *   +1 / -1. All three are 16-byte aligned.
 *
 * Numeric:
 *   The oracle is the composition's definition in FP64 from the represented BF16 inputs with the
 *   intermediate SwiGLU value rounded to BF16; the same reduction criterion as hadamard_transform.
 *
 * Effects:
 *   Writes all of out; out must not overlap the plane. plane and signs are preserved.
 *
 * Workspace:
 *   None. No persistent state side effect.
 */
void silu_mul_hadamard(const Tensor& plane, const HadamardSigns& signs, Tensor& out,
                       cudaStream_t stream, void* vector_input = nullptr, bool transposed = false);


/**
 * Producers of a Hadamard-rotated projection input
 *
 * Each op below is the named op followed by the forward hadamard_transform of its output with
 * `signs` (K = signs.ne[0], a multiple of B, is the projection's input width), fused where a
 * route exists and composed otherwise. Both forms round the op's output to BF16 before the
 * transform, so the result is bit-identical to running the two ops in sequence.
 *
 *   rmsnorm_hadamard:       rmsnorm over rows of K = x.ne[0], then the transform of each row.
 *   gated_rmsnorm_hadamard: gated_rmsnorm over rows of D = x.ne[0], then the transform of each
 *                           K-wide column of consecutive rows (K a multiple of D).
 *   sigmoid_mul_hadamard:   the BF16 product x * sigmoid(gate), then the transform of each
 *                           K-wide column; out may alias x exactly, never gate.
 *
 * Domain: the named op's own, plus contiguous 16-byte aligned signs and out holding whole
 * K-wide columns (out has x's element count). Fused routes: rmsnorm at K = 5120 and B = 1024;
 * gated_rmsnorm at D = 128 with K / D a multiple of sixteen, of 32 at B = 4096.
 *
 * Numeric: the named op's rounding followed by hadamard_transform's reduction criterion.
 *
 * Effects: writes all of out; inputs and signs are preserved (x only when out does not alias it).
 * No workspace or persistent state.
 *
 * A non-null `vector_input` (here and in silu_mul_hadamard) also receives out as the GGUF vector
 * products' q8_1 activation of [K, columns] (gguf::vector_activation_bytes, 16-byte aligned, not
 * overlapping out or an input), transposed where `transposed` says so (ops::gguf_vector_input):
 * byte for byte what gguf::quantize_vector_activation writes from the stored out.
 *
 * A non-null `order` of gated_rmsnorm_hadamard is the order a matrix stores its input columns in
 * (Weight::input_columns, INT32 [K] on the device): the transform takes element order[c] of the
 * op's output as its input c. It moves whole rows of D, order[h*D+i] = order[h*D] + i with
 * order[h*D] a multiple of D, which the caller ensures, and needs the fused route
 * (gated_rmsnorm_hadamard_fused).
 */
void rmsnorm_hadamard(const Tensor& x, const Tensor& weight, float eps, bool unit_offset,
                      const HadamardSigns& signs, Tensor& out, cudaStream_t stream,
                      void* vector_input = nullptr, bool transposed = false);
void gated_rmsnorm_hadamard(const Tensor& x, const Tensor& weight, const Tensor& z, float eps,
                            const HadamardSigns& signs, Tensor& out, cudaStream_t stream,
                            void* vector_input = nullptr, bool transposed = false,
                            const std::int32_t* order = nullptr);
// Whether the op has a fused route for K / D = `heads` rows of `d` a column and these blocks.
[[nodiscard]] bool gated_rmsnorm_hadamard_fused(std::int32_t d, std::int32_t heads,
                                                std::int32_t block);
void sigmoid_mul_hadamard(const Tensor& gate, const Tensor& x, const HadamardSigns& signs,
                          Tensor& out, cudaStream_t stream, void* vector_input = nullptr,
                          bool transposed = false);


/**
 * Op: embedding_rotated
 *
 * Gathers rows of a Hadamard-rotated ternary table and restores them to the primal basis:
 *   out[b*B+i, t] = B^-1/2 * signs[b*B+i] * sum_j H[i][j] * table[ids[t], b*B+j]
 * i.e. the inverse hadamard_transform of each dequantised row. `table` is a gguf_ptq1_0 or, at
 * B = 1024, a row-split t2_g128_fp16 [vocab, K] weight (its qdata 4-byte aligned), `signs` BF16 [K]
 * of +1 / -1 (K a multiple of B), `ids` I32 [T] with every id in [0, vocab), `out` BF16 [K, T];
 * signs and out are 16-byte aligned. The dequantised values enter the transform unrounded, so out
 * carries one BF16 rounding. No workspace or persistent state.
 */
void embedding_rotated(const Tensor& ids, const Weight& table, const HadamardSigns& signs,
                       Tensor& out, cudaStream_t stream);

} // namespace ninfer::ops
