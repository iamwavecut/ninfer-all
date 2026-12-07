# RTX 4090 combined Qwen4 optimization profiles

2026-12-07. RTX 4090 SM89 (already unlocked), Windows WDDM/HAGS, CUDA 13.4.92, 450 W unchanged. Runtime: build-unlock/runtime-round2/ninfer-serve.exe, incrementally linked against c9935171a with the seven local experimental commits through 12edbf8dd. All experiments use the same binary. No stable release, model, firmware, clock, voltage or existing BAT changes.

## Method and profiles

Qwen4-Heretic-UD-IQ4_XS-v2-denseonly-Vision-MTP-DFlash2-Q8_0.ninfer, Q8_0 RAM ngram, device experts, INT8 KV 32768 resident, max context 204800, host cache 20480 MiB, concurrency 1, auto device profile, CUDA graphs, DFlash2 K6/min-p 0.6. Deterministic Python code fixture and binary search suffix, exact prompt length, 128 generated tokens, temperature 0, seed 123, ignore_eos, cache_prompt=false. All measured cache_n values zero. Each profile is a separate server process. Eight switches explicitly set to zero or one in every run; previously existing Qwen3.5-specific experimental controls are not part of this screen.

| Profile | Enabled switches (prefix NINFER_SM89_) |
|---|---|
| base | none |
| lt | UNLOCK_LT |
| mmq | MMQ_TUNE |
| moe | MOE_TUNE |
| exact | FIXED_TUNE, SPARSE_TUNE, SPARSE_STREAM_TUNE, HC_TUNE, HC_FUSE |
| all | all eight |

The name exact refers to the previous bit-identical operator comparisons, not proof of bit-identical model logits or universal coding quality. HC_FUSE overrides grouped HC injection on the shapes where fusion applies. Not all enabled routes necessarily execute for every chunk; e.g. the routed MoE selector is not qualified for 4096-token chunks. No new path-hit telemetry was collected. This is a staged group screen, not an exhaustive 256-combination factorial. Clock, temperature, desktop load and Windows residency not controlled. Do not infer causation from a single timing sample.

## S: chunk 2048 screen

Order base, all, exact, moe, lt, mmq. Each rate in tokens/s; one sample per cell.

| Profile | Prefill 16384 | Prefill 65536 | Decode 16384 | Decode 65536 |
|---|---:|---:|---:|---:|
| base | 9490.15 | 8808.00 | 406.37 | 339.43 |
| lt | 9277.23 | 8533.62 | 397.49 | 333.39 |
| mmq | 9464.59 | 8607.56 | 369.57 | 339.95 |
| moe | 8951.54 | 8372.33 | 399.01 | 331.24 |
| exact | 9522.77 | 8960.92 | 397.11 | 334.70 |
| all | 9117.62 | 8502.32 | 404.93 | 335.99 |

Exact is +0.34% / +1.74% prefill vs base; all is -3.93% / -3.47%; moe alone -5.68% / -4.95%. Small gains are within plausible run variability. Whole GPU sampled peak MiB for base/exact/all 23322/23340/23415, lt/mmq/moe 23176/23072/23184. No proven allocation reduction.

## L: chunk 4096 long-context comparison

Order exact, base, all. All rates in tokens/s.

| Input | Prefill base | Prefill exact | Exact change | Prefill all | All change |
|---:|---:|---:|---:|---:|---:|
| 16384 | 9857.35 | 10320.17 | +4.70% | 8990.31 | -8.80% |
| 65536 | 9510.79 | 9802.85 | +3.07% | 9600.38 | +0.94% |
| 131072 | 8977.81 | 9201.25 | +2.49% | 8821.89 | -1.74% |
| 204000 | 8285.04 | 8782.57 | +6.01% | 8433.05 | +1.79% |

| Input | Decode base | Decode exact | Decode all |
|---:|---:|---:|---:|
| 16384 | 341.51 | 341.34 | 334.92 |
| 65536 | 293.41 | 320.58 | 306.88 |
| 131072 | 536.54 | 532.60 | 450.79 |
| 204000 | 429.09 | 435.65 | 391.41 |

Sampled whole GPU peak MiB: base 23964, exact 23834, all 23835. 4096 gives much less headroom than 2048. No fixed reserve guarantee under concurrent desktop/vision workloads.

## R: reversed-order repeat at chunk 4096

Order base, exact. Shorter sequence 16384 then 204000 (no intervening 64K/128K requests); compare only within pair.

| Input | Prefill base | Prefill exact | Change | Decode base | Decode exact |
|---:|---:|---:|---:|---:|---:|
| 16384 | 8519.90 | 8766.33 | +2.89% | 323.17 | 328.19 |
| 204000 | 7974.96 | 8184.87 | +2.63% | 422.33 | 412.04 |

The 204000 prefill gain is +2.63% to +6.01% across two pairs; absolute rates vary considerably. Decode is not consistently improved (204000 +1.53% first pair, -2.44% repeat). Whole-GPU sampled peak base 23970 MiB, exact 23870 MiB. Nominal 706–742 MiB free in the two exact 4096 runs, assuming 24576 MiB total; instantaneous peaks and application memory headroom can differ.

## Response checks and conclusions

11 server sessions, 28 measured prompt requests and 33 short smoke replies. All 20 matched comparisons within a round and chunk have identical response text and identical DFlash2 draft counts/acceptance. All smoke replies identical across sessions, but only 2 of 3 answers semantically correct (Python bitwise task expected 15, every reply 27). No evidence of changed answers on these fixtures; no comprehensive quality, perplexity, long-generation or real agentic coding evaluation. No cross-chunk equivalence claim.

Best tested candidate for long prefill is chunk 4096 with exact group on and UNLOCK_LT/MMQ_TUNE/MOE_TUNE off. 2048 is the more conservative VRAM choice; no long-context 2048 A/B in this session. Keep all defaults off; no release promotion. Need matched repeats across other models and locked RTX 4090 cards, full build matrix, route-hit trace, quality evaluation, and more realistic VRAM stress before considering default changes. Screening does not identify a globally optimal subset, and the five-group contribution cannot be decomposed without individual ablations.

## Reproduction

Actual local runner build-unlock/run-combined-profile.ps1 and logs/flags/args/response JSON/telemetry in build-unlock/combined-profile. Parameterized equivalent bench/ops/sm89_combined_profile.ps1 (PowerShell syntax checked; actual measurements used the local runner). Run it in a separate PowerShell process with -Runtime <ninfer-serve.exe> -ModelPath <model> -NgramPath <ngram> -OutputDir <dir> -Mode base|lt|mmq|moe|exact|all -Chunk 2048|4096 -Lengths '16384,65536,131072,204000' -Round <unique tag>. Use the exact per-round sequences above. Script refuses to run when an existing NInfer process is detected or port 18080 is occupied. No benchmark process remained running when measurements ended.
