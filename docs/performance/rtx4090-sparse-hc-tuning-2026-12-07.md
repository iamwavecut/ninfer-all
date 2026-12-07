# RTX 4090 sparse attention and hyper-connection tuning

2026-12-07. RTX 4090 SM89, Windows, CUDA 13.4.92, 450 W unchanged, GPU already hardware-unlocked. Synthetic operator benchmarks and a separate real-model A/B. No change to firmware, clocks, voltage, weight precision, cache format, or default launch options.

## Implemented experimental paths

- NINFER_SM89_SPARSE_TUNE=1: for Qwen4's two KV heads, eight query heads per KV head, ordinary 64-position INT8 G64 pages, nonsplit calls of 128/1024/2048/4096 tokens. Decode offset-binary signed bytes to packed FP16 pairs using exact subtraction and one rounded half2 multiply. Same represented half scale and original FP32 QK, softmax, PV accumulation, BF16 output. All other storage/layout/geometry paths fall back. The benchmark also exercises a shared K/V tile-reuse candidate and existing tensor-core variant; neither is selected by the experimental runtime.
- NINFER_SM89_HC_TUNE=1: Q8_0 wide inject of hidden 2048, exactly 512/1024/2048 tokens. Four inject rows share each loaded FP32 activation vector. Preserve each row's FMA order, warp reduction and final sum order. No extra global workspace. The narrower two-row grouped implementation is a calibration candidate only. At 4096 no consistent improvement; retain original. HC mix and norm experiments remain benchmark-only, not active production dispatch.

Both flags default off; other earlier flags independent. Runtime device capability checked for SM89 with 128 SMs. The sparse candidate requires positive finite represented FP16 scales as produced by the existing cache append. No silent FP8/TF32 change.

## Sparse attention microbench

bench/ops/sm89_sparse_codec_bench.cu directly includes the implementation and exercises the exact kernels, deterministic random fragmented pages and selections, two KV heads, group 8, head dim 256. At each position, select all blocks up to 512, then random distinct blocks, plus the incomplete tail. Inputs use finite represented INT8 codes and FP16 scales. CUDA events: medians of seven batches of four calls, forward and reverse order for variants. This is a relative comparison to the existing SIMT kernel, not an independent attention oracle.

Exhaustive codec check: all 31744 nonnegative finite binary16 bit patterns (including +0) x 256 signed INT8 codes = 8126464 scalar combinations, 4063232 pairs; zero bit mismatches. Output comparisons for packed and shared-reuse variants were bit-identical for all eight tested shape/context combinations (0 and 32768 initial position, T128/1024/2048/4096). Tensor-core output differed slightly (relative L2 vs SIMT about 3.2e-5 to 6.5e-5); it was consistently slower.

Second screen, ratio baseline time / candidate time:
| T | Position | Packed | Shared reuse + packed | Existing tensor cores |
|---:|---:|---:|---:|---:|
| 128 | 0 | 1.038 | 0.958 | 0.889 |
| 128 | 32768 | 1.062 | 0.968 | 0.895 |
| 1024 | 0 | 1.042 | 1.030 | 0.884 |
| 1024 | 32768 | 1.080 | 1.082 | 0.878 |
| 2048 | 0 | 1.031 | 1.037 | 0.923 |
| 2048 | 32768 | 1.027 | 1.053 | 0.855 |
| 4096 | 0 | 1.100 | 1.053 | 0.891 |
| 4096 | 32768 | 1.041 | 1.042 | 0.840 |

First screen showed smaller gains and some timing/order variation (roughly 0–4% on average), so this is not a robust guarantee for every shape. Final route chooses packed only; no shared-memory reuse or tensor-core override.

## Hyper-connection microbench

bench/ops/sm89_hc_mix_bench.cu directly compares production kernels with calibration variants at Qwen4 A3B hidden 2048, lowrank 256, four streams. Deterministic finite inputs; exact output comparisons. Norm checked FP32 stack, normalized FP32 and normalized BF16, with/without write and both BF16/FP32 inputs/norm variants. Mix checked every BF16 output, inject every FP32 output. All tested candidates bit-identical. Timing: median of seven groups of 12 calls with forward/reverse order; normalized buffers reused (warm-cache effects matter).

Grouped Q8 inject baseline/candidate ratios from first, repeat and final screens:
| Tokens | Four rows first | Four rows repeat | Four rows final |
|---:|---:|---:|---:|
| 128 | 0.952 | 1.000 | 1.558 |
| 512 | 1.971 | 1.916 | 1.961 |
| 1024 | 2.642 | 2.596 | 2.570 |
| 2048 | 2.046 | 2.067 | 2.079 |
| 4096 | 0.894 | 1.002 | 1.005 |

Two-row group at 4096 was inconsistent (1.080/0.825/1.011); original kept. Compact norm and vectorized mix gave no consistent wide-prefill gains; original kept. Norm/mix prototypes are in calibration source only.

## Hardware counters

Nsight Compute 2026.3.1, separate operator runs, SpeedOfLight/Occupancy, no clock/cache control changes, representative kernel launches only. Caches and clocks uncontrolled; don't compare these times as pure production latency.

| Kernel / shape | DRAM % peak | SM compute % peak | L1/TEX % peak | Achieved occupancy % | Duration us |
|---|---:|---:|---:|---:|---:|
| Sparse SIMT T128 pos32768 | 2.72 | 71.51 | 73.15 | 29.66 | 382.752 |
| Sparse packed | 1.99 | 74.06 | 75.95 | 29.33 | 371.296 |
| Sparse shared reuse | 0.93 | 68.79 | 69.95 | 29.85 | 403.360 |
| Sparse tensor cores | 0.76 | 16.11 | 20.70 | 8.33 | 446.752 |
| HC norm T2048 write BF16 | 91.15 | 7.70 | 14.33 | 92.07 | 247.936 |
| HC norm compact | 87.36 | 5.76 | 13.88 | 94.35 | 269.088 |
| HC mix T2048 | 93.97 | 6.43 | 8.78 | - | 169.440 |
| HC mix vec4 | 93.65 | 5.20 | 8.72 | - | 161.312 |
| HC inject T2048 original | 87.98 | 17.19 | 44.46 | 48.60 | 66.656 |
| HC inject two rows | 86.63 | 21.81 | 43.25 | 32.99 | 60.480 |
| HC inject four rows | 80.68 | 23.73 | 40.03 | 16.16 | 56.544 |

Sparse theoretical occupancy 33.33% original/packed, 50% reuse, 8.33% tensor-core; the extra barriers in reuse and large shared memory in TC constrain improvement. HC mix/norm strongly DRAM-bound. HC inject grouping reuses activations but trades occupancy/registers for lower traffic; cold/profiled speedup is smaller than warm-cache microbench. HC mix occupancy omitted because the profiler returned a >100% reading for one launch.

## Real model A/B

Incremental server/CLI relinked against matching base c9935171a libraries with the previous six modified CUDA objects and newly compiled hyper_connection and sparse_attention objects. Both programs return --version (embedded base metadata). Same model, prompt fixture, settings and telemetry as rtx4090-chunk-profile-2026-12-07.md except only chunk 2048 and only the two new flags changed; prior BF16/MMQ/MoE flags off. DFlash2 K6 min-p 0.6, INT8 KV 32768 resident, device experts, max context 204800, 128 generated tokens, zero prefix cache. One A/B pair per length, uncontrolled temperatures and clocks; no direct path-hit count collected in these model runs.

| Input | Prefill off | Prefill on | Change | Decode off | Decode on | Change |
|---:|---:|---:|---:|---:|---:|---:|
| 16384 | 8828.97 | 9381.14 | +6.25% | 396.53 | 400.50 | +1.00% |
| 204000 | 7432.41 | 7545.54 | +1.52% | 473.41 | 462.03 | -2.41% |

All response texts identical per pair, draft counts identical (91/216 and 103/144 accepted). Three short Python smoke answers identical (2/3 semantically correct). GPU memory sampled every 250ms peaked at 23447 vs 23337 MiB; whole-GPU readings, not an allocation difference claim. Not a complete agentic/perplexity qualification; need repeated/randomized model runs, production path-hit profiling and longer context kernel tests, clean full release matrix builds. Stable unchanged; no default activation. An earlier CUDA host-stub namespace collision in the standalone sparse bench was fixed by using a named namespace; final production units compiled and runtime linked/executed successfully.

## Reproduction

Local artifact directory build-unlock, standalone probes sm89_sparse_codec_bench.exe and sm89_hc_mix_bench.exe. Compile sources with nvcc SM89, C++20, matching tier defines, include and src paths, link matching base ninfer_ops/ninfer_core/ninfer_core_device archives, cuda/cublas/cublasLt. Local MSVC 18 used -allow-unsupported-compiler. No separate CMake target added. Run benches without arguments for comparisons or with profile (sparse), mix/norm/inject (HC) for NCU. NCU example: ncu --kernel-name regex:sparse_attention.*kernel --launch-count 4 --clock-control none --cache-control none --section SpeedOfLight --section Occupancy --csv --log-file <file> sm89_sparse_codec_bench.exe profile. Raw local logs: sparse-codec-first.log, sparse-variants.log, hc-variants.log, hc-variants-repeat.log, hc-final-variants.log, *ncu.csv. Runtime build-unlock/runtime-attn-hc, model A/B logs build-unlock/attn-hc-model-ab/, reproducer build-unlock/run-attn-hc-model-ab.ps1. All test processes stopped; stable and BAT files unchanged.
