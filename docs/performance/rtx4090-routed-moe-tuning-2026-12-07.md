# RTX 4090 routed MoE tile tuning

2026-12-07. RTX 4090 SM89 (128 SM), CUDA 13.4.92, Windows, 450 W power limit unchanged. Both arms use the already unlocked GPU. This is a software scheduling experiment, not a hardware unlock comparison.

## Scope and implementation

The actual Qwen4-35B-A3B expert calls are separate gate/up projections (512 rows x 2048 K) and down (2048 rows x 512 K), with 256 experts and top-8 routing. The previous combined 1024-row gate/up diagnostic was not the actual production call shape. The new benchmark derives from the routed GGUF matrix benchmark, uses synthetic finite block weights, includes activation quantization, excludes routing sort from timed regions, checks all FP32 outputs against the original tile picker, and tests uniform routing plus skew (half of tokens route only among a hot quarter of experts).

The opt-in NINFER_SM89_MOE_TUNE=1 selector in ggml_bridge_mmq.cuh uses J32 for measured shapes on 128-SM SM89. It requires max_active=256, pairs=4096 or 16384, Q8 activation path, and exact gate/up or down dimensions. IQ4_XS and Q8_0 at 512/2048 tokens; NVFP4 at 512; IQ3_S at 2048. Explicit tile override calibration keys gguf_moe_tile/<format> accept 16/32/64/128 only when the experimental flag is enabled, and default blocks automatic selection. Invalid config/shared memory falls back to existing selection. All other shapes use original picker. Existing per-tile asynchronous loader eligibility is retained. The final selector was qualified both without a profile and with the built-in RTX 4090 loader choices replicated for tested formats. Default remains off. No new arithmetic, weight format, activation quantization, or routing algorithm.

## Final routed matrix results

Final automatic selector vs forced original, with replicated RTX 4090 loader profile, ratio of median baseline / candidate latency:

| Format | T512 gate/up | T512 down | T2048 gate/up | T2048 down |
|---|---:|---:|---:|---:|
| IQ3_S | unchanged | unchanged | 1.084x | 1.162x |
| IQ4_XS | 1.174x | 1.167x | 1.208x | 1.223x |
| Q8_0 | 1.195x | 1.169x | 1.177x | 1.172x |
| NVFP4 | 1.173x | 1.140x | unchanged | unchanged |

Skewed-routing ratios for the same selected cases: IQ3_S T2048 1.079/1.137; IQ4_XS T512 1.079/1.085, T2048 1.205/1.183; Q8_0 T512 1.102/1.106, T2048 1.166/1.142; NVFP4 T512 1.108/1.056. T128/1024/4096 remain unchanged. Some unchanged cases show ordinary timing variation. No blanket larger tile rule.

984 logged output-check records across sweeps, repeated tests, skew and profile tests (including baselines). All passed, maximum relative L2 zero. Numeric equality does not independently prove byte equality of signed zero. Four final MMQ translation units compiled and linked successfully into standalone GPU benchmark and incremental server/CLI. NVCC/MSVC local wrapper had a status-log quoting/redirection issue in an earlier run; subsequent final build/link and actual GPU execution verified artifacts. No complete clean build across the release matrix yet.

## Real model validation

Same settings as prior rtx4090-unlock-model-ab-2026-12-07.md except prefill chunk=2048, only NINFER_SM89_MOE_TUNE changes. Other experimental switches disabled. Qwen4 Heretic UD-IQ4_XS v2, device experts, INT8 KV 32768 resident, 204800 ceiling, RAM Q8_0 Engram, DFlash2 K6/min-p 0.6, text-only synthetic code prompt, 128 generated tokens, temperature 0, seed 123, zero prefix cache. Incremental binaries reuse the unchanged base c9935171a libraries. Embedded version still names base commit.

Initial conservative selector preserved async-profile choices entirely; two 204000-token pairs yielded prefill 7338.30 -> 7658.15 (+4.36%) and reversed order 7552.33 -> 7592.17 (+0.53%). These are diagnostic results, not final selector performance. Final version allows the tested tile choice with built-in loader eligibility.

| Actual input | Prefill off | Prefill on | Change | Decode off | Decode on | Change |
|---|---:|---:|---:|---:|---:|---:|
| 16384 | 9345.35 | 9242.01 | -1.11% | 389.98 | 404.41 | +3.70% |
| 204000 | 7519.55 | 7202.29 | -4.22% | 460.59 | 463.61 | +0.66% |

Response text identical in both final pairs; draft counts identical (91/216 and 103/144 accepted). Three short Python smoke answers identical (2/3 semantically correct). GPU memory snapshots at 204000: 23495 vs 23445 MiB; these are not peak measurements. Temperature and clocks not controlled; one final pair per length. No proven end-to-end speedup; do not promote by default. Need production path-hit profiling (including mixed formats and alignment), realistic route traces, randomized repeated model tests, full quality/perplexity and Windows/Linux CUDA 12.9/13.4 clean builds. Current 1024 chunk does not use this selector. Previous 1024 baseline at 204000 was 6065.66 tok/s, whereas 2048 baseline reached 7519.55 in this session; this is a cross-session chunk comparison, not a controlled isolated improvement.

## Reproduce

Standalone benchmark: bench/ops/sm89_moe_tile_bench.cu; same internal headers/libs and C++20 SM89 compile flags as gguf_moe_matrix_bench, with four rebuilt GGUF MMQ objects ahead of matching base archives. Use:
```bat
set NINFER_SM89_MOE_TUNE=1
sm89_moe_tile_profile.exe --formats IQ3_S,IQ4_XS,Q8_0,NVFP4 --tokens 128,512,1024,2048,4096 --experts 256 --hidden 2048 --width 512 --top-k 8 --a4 0 --profile 1 --skew 0
set NINFER_SM89_MOE_TUNE=1
sm89_moe_tile_profile.exe --formats IQ3_S,IQ4_XS,Q8_0,NVFP4 --tokens 128,512,1024,2048,4096 --experts 256 --hidden 2048 --width 512 --top-k 8 --a4 0 --profile 1 --skew 1 --auto 1
```
Local logs: build-unlock/moe-tile*.log, moe-auto*.log, moe-profile-sweep*.log, moe-final-profile*.log, moe-model-ab/, moe-profile-model-ab/. Final runtime build-unlock/runtime-moe-profile; local model A/B reproducer build-unlock/run-moe-profile-model-ab.ps1. Stable files and startup BAT files unchanged; test server stopped.