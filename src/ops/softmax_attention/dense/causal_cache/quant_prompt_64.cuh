#pragma once

// Shared 8-warp Br=64, Bc=64 causal prompt attention engine for quantized KV caches whose QK runs
// on BF16 Tensor Cores and whose PV runs on FP16 Tensor Cores (FP8, K8V4, NVFP4) on sm_80+.
//
// Architecture:
//   * Br = 64 query rows, Bc = 64 key columns, 8 warps / 256 threads (2 warps/SMSP on sm_80+).
//   * 4 row tiles (16 rows each) x 2 column/D halves:
//       - During QK, each warp computes a 16x32 score half (QKNt = 4), synchronizes row-max with
//         its sibling warp via a 2-warp named barrier (bar.sync row_tile+1, 64), and writes
//         FP16 probabilities as half2 (STS.32) into an 8 KiB swizzled p_s tile (0 STS conflicts).
//       - During PV, each warp computes a 16x128 output half (PVNt = 16, acc[16][4] = 64 regs),
//         reading p_s via ldmatrix.x4 (0 LDS conflicts) and V via ldmatrix.x4.trans (0 conflicts).
//       - All 256 threads cooperatively stage raw K/V via cp.async (100% overlapped with QK/PV)
//         and decode into the shared 32 KiB kv_s buffer (8 chunks/thread, 2 warps/SMSP hiding
//         LDS/dequant latency).
//   * Total SMEM is 82.5-90.0 KiB (within the 99 KiB sm_86/sm_89/sm_120a per-block opt-in limit)
//     and >= 64 KiB so RotateV formats (K8V4, NVFP4) reuse smem_raw for their FP32 inverse
//     Hadamard epilogue in a single pass.

#include "ops/common/device_limits.h"
#include "ops/common/device_tier.h"
#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/warp.cuh"
#include "ops/kv_cache/hadamard_d256.cuh"
#include "ops/softmax_attention/common/history_rescale.cuh"
#include "ops/softmax_attention/dense/causal_cache/prompt_common.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>

#include <cstdint>

namespace ninfer::ops {

inline constexpr int kCausalPromptQuant64Warps   = 8;
inline constexpr int kCausalPromptQuant64Threads = kCausalPromptQuant64Warps * 32;
inline constexpr int kCausalPromptQuant64Br      = kCausalPromptBr; // 64
inline constexpr int kCausalPromptQuant64Bc      = kCausalPromptBc; // 64
inline constexpr int kCausalPromptQuant64QBytes =
    kCausalPromptQuant64Br * kCausalPromptHeadDim * static_cast<int>(sizeof(__nv_bfloat16));
inline constexpr int kCausalPromptQuant64KVBytes =
    kCausalPromptQuant64Bc * kCausalPromptHeadDim * static_cast<int>(sizeof(__nv_bfloat16));
inline constexpr int kCausalPromptQuant64PBytes =
    kCausalPromptQuant64Br * kCausalPromptQuant64Bc * static_cast<int>(sizeof(__half));
inline constexpr int kCausalPromptQuant64StatsBytes =
    4 * kCausalPromptQuant64Br * static_cast<int>(sizeof(float)); // partial_m[2*Br] + partial_l[2*Br]

static_assert(kPagedKVPageSize >= kCausalPromptQuant64Bc &&
              (kPagedKVPageSize % kCausalPromptQuant64Bc) == 0);

template <int RawBytes>
constexpr int causal_prompt_quant64_smem_bytes() {
    constexpr int kAlignedRaw = (RawBytes + 15) & ~15;
    constexpr int kTotal = kCausalPromptQuant64QBytes + kCausalPromptQuant64KVBytes +
                           kCausalPromptQuant64PBytes + kCausalPromptQuant64StatsBytes +
                           kAlignedRaw;
    static_assert(kTotal <= shape_max_shared_bytes_per_block(false));
    return kTotal;
}

template <typename Geometry, typename Metadata, typename Codec>
__device__ __forceinline__ void causal_attention_prompt_quant64_body(
    const __nv_bfloat16* __restrict__ q, Codec codec, Metadata metadata,
    const std::int32_t* __restrict__ positions, float scale, __nv_bfloat16* __restrict__ out,
    std::int32_t width) {
    constexpr int D             = kCausalPromptHeadDim; // 256
    constexpr int Br            = kCausalPromptQuant64Br;
    constexpr int Bc            = kCausalPromptQuant64Bc;
    constexpr int Threads       = kCausalPromptQuant64Threads; // 256
    constexpr int QKKs          = D / 16;                      // 16
    constexpr int QKNt          = (Bc / 2) / 8;                // 4 (32 keys per warp)
    constexpr int PVNt          = (D / 2) / 8;                 // 16 (128 dims per warp)
    constexpr int PVKs          = Bc / 16;                     // 4
    constexpr int PVHalf        = PVNt / 2;                    // 8
    constexpr int PVLoads       = PVKs * PVHalf;               // 32
    constexpr float Log2E       = 1.4426950408889634074f;
    constexpr unsigned FullMask = 0xffffffffu;

    extern __shared__ __align__(16) unsigned char smem_raw[];
    __nv_bfloat16* q_s  = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    __nv_bfloat16* kv_s = q_s + Br * D;
    __half* p_s         = reinterpret_cast<__half*>(kv_s + Bc * D);
    float* partial_m_s  = reinterpret_cast<float*>(reinterpret_cast<unsigned char*>(p_s) +
                                                  kCausalPromptQuant64PBytes);
    float* partial_l_s  = partial_m_s + 2 * Br;
    std::uint8_t* raw   = reinterpret_cast<std::uint8_t*>(partial_l_s + 2 * Br);

    const CausalPromptBlock block = causal_prompt_block_longest_first();
    const int q_block             = block.row_block;
    const int q_head              = block.y;
    const int q_heads             = causal_prompt_q_heads<Geometry>();
    const int kv_heads            = q_heads / Geometry::GroupSize;
    const int tid                 = static_cast<int>(threadIdx.x);
    const int warp                = tid >> 5;
    const int lane                = tid & 31;
    const int q0                  = q_block * Br;
    const int kv_head             = q_head / Geometry::GroupSize;
    const int tokens              = metadata.valid_tokens(width);

    if (q_head >= q_heads || q0 >= width) { return; }
    if (q0 >= tokens) {
        causal_prompt_zero_output_rows<Geometry>(out, q_head, q0, min(q0 + Br, width), tid,
                                                 Threads, q_heads);
        return;
    }

    const int base_pos              = positions[0];
    const std::int32_t* block_table = metadata.block_table();
    const int tile_rows             = min(Br, tokens - q0);
    const int max_query_abs         = base_pos + q0 + tile_rows - 1;
    const int key_blocks            = max_query_abs / Bc + 1;

    const int row_tile  = warp >> 1; // 0..3
    const int col_half  = warp & 1;  // 0..1 (also d_half in PV)
    const int warp_row0 = row_tile * 16;
    const int col_base  = col_half * (Bc / 2); // 0 or 32
    const int d_base    = col_half * (D / 2);  // 0 or 128

    // Kick off raw K(0) cp.async immediately so it overlaps with Q Hadamard rotation below.
    int physical_page = block_table[0];
    codec.stage_k(raw, kv_head, kv_heads, 0, max_query_abs, physical_page, tid, Threads);
    ninfer::ops::cp_commit();

    // Load Q, apply D256 Hadamard rotation matching permanently rotated cached K, store swizzled.
    for (int row = warp; row < Br; row += kCausalPromptQuant64Warps) {
        float values[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int d = lane + 32 * r;
            values[r]   = row < tile_rows
                              ? __bfloat162float(
                                    q[causal_prompt_q_index<Geometry>(q_head, d, q0 + row, q_heads)])
                              : 0.0f;
        }
        normalized_hadamard_d256_inplace(values, lane);
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int d = lane + 32 * r;
            q_s[row * D + causal_prompt_swz(row, d)] = __float2bfloat16(values[r]);
        }
    }

    // Precompute swizzled ldmatrix addresses.
    const int gid      = lane >> 2;
    const int lid      = lane & 3;
    const int a_mat    = lane >> 3;
    const int a_rin    = lane & 7;
    const int a_rowoff = a_rin + ((a_mat & 1) << 3);
    const int a_coloff = (a_mat >> 1) << 3;
    const int b_rin    = lane & 7;
    const int b_koff   = ((lane >> 3) & 1) << 3;

    const unsigned q_sbase  = smem_addr(q_s);
    const unsigned kv_sbase = smem_addr(kv_s);

    const unsigned q_base = q_sbase + static_cast<unsigned>((warp_row0 + a_rowoff) * 512);
    const unsigned q_as   = static_cast<unsigned>((a_mat >> 1) << 4);
    const unsigned q_r    = static_cast<unsigned>(a_rin << 4);

    // K B-fragment via ldmatrix.x4 (2 n-tiles/instr) starting at row col_base.
    const unsigned k_base = kv_sbase + static_cast<unsigned>((col_base + b_rin) * 512) +
                            (static_cast<unsigned>(lane >> 4) << 12);
    const unsigned k_as = static_cast<unsigned>((b_koff >> 3) << 4);
    const unsigned k_r  = static_cast<unsigned>(b_rin << 4);

    // V B-fragment via ldmatrix.x4.trans (2 n-tiles/instr) over this warp's d_half.
    const unsigned v_base = kv_sbase + static_cast<unsigned>(((lane >> 3) & 1) * 4096) +
                            static_cast<unsigned>(b_rin * 512);
    const unsigned v_as = static_cast<unsigned>((lane >> 4) << 4);
    const unsigned v_r  = static_cast<unsigned>(b_rin << 4);

    ninfer::ops::cp_wait<0>();
    __syncthreads();
    codec.decode_k(kv_s, raw, 0, max_query_abs, tid, Threads);
    __syncthreads();

    float acc[PVNt][4];
#pragma unroll
    for (int n = 0; n < PVNt; ++n) {
#pragma unroll
        for (int i = 0; i < 4; ++i) { acc[n][i] = 0.0f; }
    }
    float m0 = -CUDART_INF_F, m1 = -CUDART_INF_F, l0 = 0.0f, l1 = 0.0f;
    const float scale_l2 = scale * Log2E;
    const int row0       = warp_row0 + gid;
    const int row1       = row0 + 8;
    const int bar_id     = row_tile + 1;

    for (int kb = 0; kb < key_blocks; ++kb) {
        const int k0 = kb * Bc;

        // Overlap raw V(kb) cp.async against QK + softmax below.
        codec.stage_v(raw, kv_head, kv_heads, k0, max_query_abs, physical_page, tid, Threads);
        ninfer::ops::cp_commit();

        // QK = Q * K^T (software-pipelined ldmatrix.x4 + BF16 m16n8k16 MMA, 16x32 per warp).
        float score[QKNt][4];
#pragma unroll
        for (int nt = 0; nt < QKNt; ++nt) {
            score[nt][0] = score[nt][1] = score[nt][2] = score[nt][3] = 0.0f;
        }
        unsigned af[2][4];
        unsigned bf[2][QKNt][2];
        ldmatrix_x4(af[0][0], af[0][1], af[0][2], af[0][3],
                    causal_prompt_swz_addr(q_base, 0u, q_as, q_r));
#pragma unroll
        for (int nt2 = 0; nt2 < QKNt; nt2 += 2) {
            ldmatrix_x4(bf[0][nt2][0], bf[0][nt2][1], bf[0][nt2 + 1][0], bf[0][nt2 + 1][1],
                        causal_prompt_swz_addr(k_base + static_cast<unsigned>(nt2 * 4096), 0u,
                                               k_as, k_r));
        }
#pragma unroll
        for (int k = 0; k < QKKs; ++k) {
            const int cur = k & 1;
            const int nxt = cur ^ 1;
            if (k + 1 < QKKs) {
                const unsigned ck = static_cast<unsigned>((k + 1) << 5);
                ldmatrix_x4(af[nxt][0], af[nxt][1], af[nxt][2], af[nxt][3],
                            causal_prompt_swz_addr(q_base, ck, q_as, q_r));
#pragma unroll
                for (int nt2 = 0; nt2 < QKNt; nt2 += 2) {
                    ldmatrix_x4(bf[nxt][nt2][0], bf[nxt][nt2][1], bf[nxt][nt2 + 1][0],
                                bf[nxt][nt2 + 1][1],
                                causal_prompt_swz_addr(
                                    k_base + static_cast<unsigned>(nt2 * 4096), ck, k_as, k_r));
                }
            }
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                mma_bf16(score[nt][0], score[nt][1], score[nt][2], score[nt][3], af[cur][0],
                         af[cur][1], af[cur][2], af[cur][3], bf[cur][nt][0], bf[cur][nt][1]);
            }
        }

        // Online softmax across the 2 sibling warps sharing row_tile.
        const int qrow0            = q0 + row0;
        const int qrow1            = q0 + row1;
        const int qabs0            = (qrow0 < tokens) ? base_pos + qrow0 : -1;
        const int qabs1            = (qrow1 < tokens) ? base_pos + qrow1 : -1;
        const bool full_score_tile = (q0 + Br <= tokens) && ((k0 + Bc - 1) <= (base_pos + q0));

        float bm0 = -CUDART_INF_F, bm1 = -CUDART_INF_F;
        if (full_score_tile) {
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                bm0 = fmaxf(bm0, fmaxf(score[nt][0], score[nt][1]));
                bm1 = fmaxf(bm1, fmaxf(score[nt][2], score[nt][3]));
            }
        } else {
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                const int key0 = k0 + col_base + nt * 8 + 2 * lid;
                const int key1 = key0 + 1;
                score[nt][0]   = (qrow0 < tokens && key0 <= qabs0) ? score[nt][0] : -CUDART_INF_F;
                score[nt][1]   = (qrow0 < tokens && key1 <= qabs0) ? score[nt][1] : -CUDART_INF_F;
                score[nt][2]   = (qrow1 < tokens && key0 <= qabs1) ? score[nt][2] : -CUDART_INF_F;
                score[nt][3]   = (qrow1 < tokens && key1 <= qabs1) ? score[nt][3] : -CUDART_INF_F;
                bm0            = fmaxf(bm0, fmaxf(score[nt][0], score[nt][1]));
                bm1            = fmaxf(bm1, fmaxf(score[nt][2], score[nt][3]));
            }
        }
        bm0 = warp_max<4>(bm0, FullMask);
        bm1 = warp_max<4>(bm1, FullMask);

        if (lid == 0) {
            partial_m_s[col_half * Br + row0] = bm0;
            partial_m_s[col_half * Br + row1] = bm1;
        }
        asm volatile("bar.sync %0, 64;" ::"r"(bar_id) : "memory");

        bm0                    = fmaxf(partial_m_s[row0], partial_m_s[Br + row0]);
        bm1                    = fmaxf(partial_m_s[row1], partial_m_s[Br + row1]);
        const float nm0        = fmaxf(m0, bm0);
        const float nm1        = fmaxf(m1, bm1);
        const float nm0_scaled = nm0 * scale_l2;
        const float nm1_scaled = nm1 * scale_l2;
        const float alpha0 =
            (m0 == -CUDART_INF_F) ? 0.0f : softmax_history_rescale(m0, scale_l2, nm0_scaled);
        const float alpha1 =
            (m1 == -CUDART_INF_F) ? 0.0f : softmax_history_rescale(m1, scale_l2, nm1_scaled);

        float bl0 = 0.0f, bl1 = 0.0f;
        if (full_score_tile) {
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                const int col0  = col_base + nt * 8 + 2 * lid;
                const float p00 = exp2_approx(__fmaf_rn(score[nt][0], scale_l2, -nm0_scaled));
                const float p01 = exp2_approx(__fmaf_rn(score[nt][1], scale_l2, -nm0_scaled));
                const float p10 = exp2_approx(__fmaf_rn(score[nt][2], scale_l2, -nm1_scaled));
                const float p11 = exp2_approx(__fmaf_rn(score[nt][3], scale_l2, -nm1_scaled));
                bl0 += p00 + p01;
                bl1 += p10 + p11;
                *reinterpret_cast<unsigned*>(&p_s[row0 * Bc + causal_prompt_swz(row0, col0)]) =
                    pack_f16x2(p00, p01);
                *reinterpret_cast<unsigned*>(&p_s[row1 * Bc + causal_prompt_swz(row1, col0)]) =
                    pack_f16x2(p10, p11);
            }
        } else {
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                const int col0  = col_base + nt * 8 + 2 * lid;
                const float p00 = (score[nt][0] > -CUDART_INF_F)
                                      ? exp2_approx(__fmaf_rn(score[nt][0], scale_l2, -nm0_scaled))
                                      : 0.0f;
                const float p01 = (score[nt][1] > -CUDART_INF_F)
                                      ? exp2_approx(__fmaf_rn(score[nt][1], scale_l2, -nm0_scaled))
                                      : 0.0f;
                const float p10 = (score[nt][2] > -CUDART_INF_F)
                                      ? exp2_approx(__fmaf_rn(score[nt][2], scale_l2, -nm1_scaled))
                                      : 0.0f;
                const float p11 = (score[nt][3] > -CUDART_INF_F)
                                      ? exp2_approx(__fmaf_rn(score[nt][3], scale_l2, -nm1_scaled))
                                      : 0.0f;
                bl0 += p00 + p01;
                bl1 += p10 + p11;
                *reinterpret_cast<unsigned*>(&p_s[row0 * Bc + causal_prompt_swz(row0, col0)]) =
                    pack_f16x2(p00, p01);
                *reinterpret_cast<unsigned*>(&p_s[row1 * Bc + causal_prompt_swz(row1, col0)]) =
                    pack_f16x2(p10, p11);
            }
        }

        l0 = __fmaf_rn(l0, alpha0, bl0);
        l1 = __fmaf_rn(l1, alpha1, bl1);
        m0 = nm0;
        m1 = nm1;
#pragma unroll
        for (int n = 0; n < PVNt; ++n) {
            acc[n][0] *= alpha0;
            acc[n][1] *= alpha0;
            acc[n][2] *= alpha1;
            acc[n][3] *= alpha1;
        }

        // Raw V(kb) landed, QK done with kv_s, and p_s written -> decode V(kb) into kv_s.
        ninfer::ops::cp_wait<0>();
        __syncthreads();
        codec.decode_v(reinterpret_cast<__half*>(kv_s), raw, k0, max_query_abs, tid, Threads);
        __syncthreads();

        // Overlap raw K(kb+1) cp.async against PV below.
        const bool has_next = (kb + 1) < key_blocks;
        if (has_next) {
            const int next_k0 = (kb + 1) * Bc;
            physical_page     = block_table[next_k0 >> kPagedKVPageShift];
            codec.stage_k(raw, kv_head, kv_heads, next_k0, max_query_abs, physical_page, tid,
                          Threads);
            ninfer::ops::cp_commit();
        }

        // O += P * V (software-pipelined ldmatrix.x4 + ldmatrix.x4.trans + FP16 m16n8k16 MMA).
        unsigned pf[PVKs][4];
#pragma unroll
        for (int k = 0; k < PVKs; ++k) {
            const int pcol = k * 16 + a_coloff;
            ldmatrix_x4(pf[k][0], pf[k][1], pf[k][2], pf[k][3],
                        smem_addr(&p_s[(warp_row0 + a_rowoff) * Bc +
                                       causal_prompt_swz(warp_row0 + a_rowoff, pcol)]));
        }
        unsigned vf[2][4];
        const unsigned ckv0 = static_cast<unsigned>((d_base >> 3) << 4);
        ldmatrix_x4_t(vf[0][0], vf[0][1], vf[0][2], vf[0][3],
                      causal_prompt_swz_addr(v_base, ckv0, v_as, v_r));
#pragma unroll
        for (int li = 0; li < PVLoads; ++li) {
            const int k   = li / PVHalf;
            const int n2  = (li % PVHalf) * 2;
            const int cur = li & 1;
            const int nxt = cur ^ 1;
            if (li + 1 < PVLoads) {
                const int k2       = (li + 1) / PVHalf;
                const int n2b      = ((li + 1) % PVHalf) * 2;
                const unsigned ckv = static_cast<unsigned>(((d_base >> 3) + n2b) << 4);
                ldmatrix_x4_t(vf[nxt][0], vf[nxt][1], vf[nxt][2], vf[nxt][3],
                              causal_prompt_swz_addr(v_base + static_cast<unsigned>(k2 * 8192),
                                                     ckv, v_as, v_r));
            }
            mma_f16(acc[n2][0], acc[n2][1], acc[n2][2], acc[n2][3], pf[k][0], pf[k][1], pf[k][2],
                    pf[k][3], vf[cur][0], vf[cur][1]);
            mma_f16(acc[n2 + 1][0], acc[n2 + 1][1], acc[n2 + 1][2], acc[n2 + 1][3], pf[k][0],
                    pf[k][1], pf[k][2], pf[k][3], vf[cur][2], vf[cur][3]);
        }

        if (has_next) {
            ninfer::ops::cp_wait<0>();
            __syncthreads();
            codec.decode_k(kv_s, raw, (kb + 1) * Bc, max_query_abs, tid, Threads);
            __syncthreads();
        }
    }

    // Epilogue: combine deferred row sums across the 2 sibling warps and normalize once per row.
    l0 = warp_sum<4>(l0, FullMask);
    l1 = warp_sum<4>(l1, FullMask);
    if (lid == 0) {
        partial_l_s[col_half * Br + row0] = l0;
        partial_l_s[col_half * Br + row1] = l1;
    }
    asm volatile("bar.sync %0, 64;" ::"r"(bar_id) : "memory");
    const float total_l0 = partial_l_s[row0] + partial_l_s[Br + row0];
    const float total_l1 = partial_l_s[row1] + partial_l_s[Br + row1];
    const float inv_l0   = (total_l0 > 0.0f) ? __frcp_rn(total_l0) : 0.0f;
    const float inv_l1   = (total_l1 > 0.0f) ? __frcp_rn(total_l1) : 0.0f;

    if constexpr (Codec::kRotateV) {
        // K8V4 / NVFP4 store V Hadamard-rotated; apply the matching FP32 inverse rotation in SMEM.
        __syncthreads();
        float* rotated_out = reinterpret_cast<float*>(smem_raw);
#pragma unroll
        for (int n = 0; n < PVNt; ++n) {
            const int d0 = d_base + n * 8 + 2 * lid;
            if (row0 < tile_rows) {
                *reinterpret_cast<float2*>(&rotated_out[row0 * D + d0]) =
                    make_float2(acc[n][0] * inv_l0, acc[n][1] * inv_l0);
            }
            if (row1 < tile_rows) {
                *reinterpret_cast<float2*>(&rotated_out[row1 * D + d0]) =
                    make_float2(acc[n][2] * inv_l1, acc[n][3] * inv_l1);
            }
        }
        __syncthreads();

        for (int row = warp; row < tile_rows; row += kCausalPromptQuant64Warps) {
            float values[8];
#pragma unroll
            for (int r = 0; r < 8; ++r) { values[r] = rotated_out[row * D + lane + 32 * r]; }
            normalized_hadamard_d256_inplace(values, lane);
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int d = lane + 32 * r;
                out[causal_prompt_q_index<Geometry>(q_head, d, q0 + row, q_heads)] =
                    __float2bfloat16(values[r]);
            }
        }
    } else {
#pragma unroll
        for (int n = 0; n < PVNt; ++n) {
            const int d0    = d_base + n * 8 + 2 * lid;
            const int qrow0 = q0 + row0;
            const int qrow1 = q0 + row1;
            if (qrow0 < tokens) {
                *reinterpret_cast<unsigned*>(
                    &out[causal_prompt_q_index<Geometry>(q_head, d0, qrow0, q_heads)]) =
                    pack_bf16x2(acc[n][0] * inv_l0, acc[n][1] * inv_l0);
            }
            if (qrow1 < tokens) {
                *reinterpret_cast<unsigned*>(
                    &out[causal_prompt_q_index<Geometry>(q_head, d0, qrow1, q_heads)]) =
                    pack_bf16x2(acc[n][2] * inv_l1, acc[n][3] * inv_l1);
            }
        }
    }

    causal_prompt_zero_output_rows<Geometry>(out, q_head, tokens, min(q0 + Br, width), tid,
                                             Threads, q_heads);
}

} // namespace ninfer::ops
