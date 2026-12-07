# RTX 4090 fixed accumulation, streamed attention, HC fusion and dense BF16 MMQ

2026-12-07. RTX 4090 SM89 (already unlocked), CUDA 13.4.92, Windows, 450 W unchanged. All new choices are opt-in, not stable defaults. The upstream port additionally requires 128 SMs for every experimental dispatch; this is not hardware-unlock detection. The previous performance commit was 896a5aa91.

## Actual workload

The earlier chunk4096 Nsight Systems trace (post-load, prefill + decode) shows 624 full 4096-token accumulate_fixed calls (189.404 ms aggregate) and 80 tail 2043-token calls (10.759 ms). Qwen4 35B A3B hidden 2048, top-8 routed and top-1 shared expert. Its dense mul_mat_q trace predominantly uses ggml_type 13 = Q5_K with BF16 destination, and type 8 = Q8_0 (not Q4_K). Model manifest confirms Q5_K 12288 x 2048 packed GDN weights, including subprojections; Q8_0 attention output 2048 x 4096 and shared down 2048 x 512, and packed projections. HC norm BF16, Q8_0 injection. Server reports sparse KV in pinned host memory and a device block pool, so 4-position streamed page kernels must be separately qualified from 64-position ordinary pages. No production path-hit counts were collected for the new model runs.

## Fixed-point accumulation

New accumulate_fixed_vec_kernel uses shape-specialized top count, vector loads, original fixed_product for every expert and unsigned modular accumulation. Does not change the per-pair rounding or scale. NINFER_SM89_FIXED_TUNE=1, hidden 2048 and SM89 with aligned down plane: T128 top8 vec2, T512 top8 vec4/256 threads, T1024 top8 vec4/128; top1 unscaled T512/1024/2048 vec2. Everything else uses original. No extra workspace.

Standalone bench sm89_fixed_accum_bench.cu directly includes actual kernels, randomized finite values, initial nonzero fixed plane, top8 unscaled/full and scaled/masked cases and top1 unscaled. All candidates bit identical; timing median of nine rotating groups of eight launches. Repeat ratios:
| T | Top8 full selected ratio | Top8 scaled/masked | Top1 vec2 |
|---:|---:|---:|---:|
| 128 | 1.110 | 1.119 | 1.000 |
| 512 | 1.226 | 1.256 | 1.193 |
| 1024 | 1.076 | 1.296 | 1.217 |
| 2048 | unchanged | unchanged | 1.213 |
| 4096 | unchanged | unchanged | unchanged |

At 2048 the original top8 NCU kernel reaches 92.75% DRAM throughput, 42.33% SM throughput, 93.73% achieved occupancy. All candidate variants are similarly DRAM limited (93–94%); no consistent large-T improvement.

## Sparse attention

Extended exact packed INT8 decoder calibration to 4-position fragmented pages and T2043. New opt-in NINFER_SM89_SPARSE_STREAM_TUNE=1 selects existing packed decode for group8, INT8, 2 KV heads, unsplit 4-position pages and T128/1024/2043/2048. Previous 64-position flag unchanged. No new quantization. New transposed shared V tile is benchmark-only; no consistent improvement; retain original layout. Shared reuse and existing TC routes not selected. Exhaustive codec check repeated, 4,063,232 pairs zero mismatches; all tested SIMT packed/reuse/swizzle outputs bit identical.

| T | Packed ratio page4 pos0 | Packed ratio page4 pos32768 |
|---:|---:|---:|
| 128 | 1.035 | 1.030 |
| 1024 | 1.040 | 1.037 |
| 2043 | 1.033 | 1.158 |
| 2048 | 1.039 | 1.006 |
| 4096 | 0.987 | 0.999 |

One sweep with forward/reverse order per shape; not evidence of universally faster streamed inference. Page4 benchmark uses a fragmented device allocation representing the page layout, not actual host transport. T4096 remains unchanged. Prior shared memory and register limitations are unchanged by this selection.

## HC norm + inject fusion

New hc_fused_norm_inject_kernel owns one token and stream. It keeps original 512-thread RMS reduction and stores the same FP32 stack/normalized and BF16 normalized values. The normalized values stay in shared memory for the four Q8_0 injection rows' partial dots, with identical eight original 1024-value run/warp reduction order. A small second kernel combines partials in the original order; no extra global workspace (reuse 32 of the existing 256 FP32 low-rank scratch values per token, unused by wide GEMMs). This replaces norm + inject, not the low/up GEMMs or mix. Flag NINFER_SM89_HC_FUSE=1 selects hidden2048, Q8_0 inject, T512/2048/4096 on SM89. Earlier grouped injection remains independently selectable for other shapes. T1024 fusion excluded due to regressions.

Standalone sm89_hc_fusion_bench.cu compares stack, FP32/BF16 norm and FP32 inject bit patterns, all equal; uses finite randomized inputs, unit_offset true, BF16 and FP32 gains and input types; benchmark-only timings with warm buffers, median nine rotating groups of eight launches, zeroed y during repeated timing. Second screen baseline is grouped four-row inject for T512/1024/2048, original inject for T4096.
| T | No write, BF16 gain | BF16 write/BF16 gain | FP32 write/BF16 gain | FP32 write/FP32 gain |
|---:|---:|---:|---:|---:|
| 512 | 1.121 | 1.104 | 1.105 | 1.106 |
| 1024 | 0.880 | 1.060 | 1.028 | 1.054 |
| 2048 | 1.215 | 1.299 | 1.223 | 1.209 |
| 4096 | 1.458 | 1.268 | 1.248 | 1.252 |

Relative improvement at 4096 is 24.8–45.8% in norm+inject operator pair only. Extra on-chip work and partial store can trade off against DRAM reduction; real model speedup much smaller. No assertion that HC-mix was fused.

## Dense BF16-output MMQ

New standalone calibration sm89_dense_bf16_tile_bench.cu tests the actual BF16-output product, with replicated RTX4090 profile: Q5_K async schedule and Q8_0 sync. Added calibration-only gguf_matrix_tile/q5_k key (requires NINFER_SM89_MMQ_TUNE=1 for manual sweeps in the upstream port). No new automatic Q5_K/Q8_0 tile policy. Q5_K 4096/8192/12288 x 2048 at T512/1024/2048/4096: J128 remains fastest; J16/J32/J64 substantially slower. Q8_0 2048 x 512 at T512 J64 1.581x (54 of 1,048,576 BF16 values differ, relative L2 1.99e-5), 1024 x 2048 at T1024 J64 1.153x (124 of 1,048,576 differ, relative L2 2.17e-5). No new selection because not bit-identical. Prior experimental MMQ tune flag remains off. Other larger tested Q8 shapes favor J128. Ratios from single sweep, not controlled model performance. The previous experimental MMQ rule is not claimed to be bit-identical for BF16 output.

## Model A/B

Incremental server/CLI linked against matching base c9935171a libraries. New fixed/sparse/HC and Q5_K objects plus previously built six patched objects. CUDA 13.4.92, same model and request fixture as previous performance docs. DFlash2 K6 min-p 0.6, device experts, INT8 KV 32768 resident, max context 204800, RAM Q8_0 ngram, concurrency 1, 128 generated tokens, temp0 seed123, prefix cache zero. Previous NINFER_SM89_SPARSE_TUNE=1 and NINFER_SM89_HC_TUNE=1 constant in both arms. Other previous MMQ/MoE/BF16 experimental flags off. Only new FIXED_TUNE, SPARSE_STREAM_TUNE, HC_FUSE change jointly. T2048 off/on, T4096 on/off. One pair per context and chunk, clocks and temperatures not controlled. Rates tok/s.
| Chunk | Input | Prefill off | Prefill on | Change | Decode off | Decode on | Change |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2048 | 16384 | 8838.45 | 9058.97 | +2.49% | 398.37 | 371.05 | -6.86% |
| 2048 | 204000 | 7545.24 | 7524.01 | -0.28% | 472.78 | 459.68 | -2.77% |
| 4096 | 16384 | 9693.71 | 8952.90 | -7.64% | 318.31 | 334.65 | +5.13% |
| 4096 | 204000 | 8276.27 | 8593.05 | +3.83% | 429.54 | 429.48 | -0.01% |

All four paired response texts identical and all draft counts identical (2048: 91/216 and 103/144; 4096: 81/270 and 100/162). Three short Python smoke answers identical (2/3 semantically correct). Whole GPU sampled peak MiB: c2048 23404/23433, c4096 23979/23961. No proven overall model improvement; at long context 4096 candidate looks promising, short-context regression and single pair prevent promotion. No full perplexity, coding evaluation, repeated randomized model benchmarks or clean Windows/Linux CUDA 12.9/13.4 build matrix. The incremental Windows build is not a release. Stable/runtime BATs unchanged.

## Reproduction

Local build-unlock: sm89_fixed_accum_bench.exe, sm89_sparse_codec_bench.exe, sm89_hc_fusion_bench.exe, sm89_dense_bf16_tile_bench.exe; raw logs fixed-accum-first/repeat.log, fixed-accum-ncu.csv, sparse-swizzle-screen.log, hc-fusion-first/repeat.log, dense-bf16-tiles.log. Runtime runtime-round2, script run-round2-model-ab.ps1, logs round2-model-ab. Compile CUDA benchmarks with matching SM89 C++20 tier defines, include and src paths, base ninfer_ops/ninfer_ggml_quants/ninfer_core/ninfer_core_device archives, cuda/cublas/cublasLt. Dense BF16 benchmark links rebuilt Q5_K and Q8_0 and bridge objects ahead of archives. No new CMake targets. An initial line-ending/anchor integration problem was corrected before the final production compile; no stable file altered.
