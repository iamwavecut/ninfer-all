# RTX 4090 SM89 unlock experiments: model-level validation

2026-12-07. Local Windows RTX 4090, CUDA 13.4.92, WDDM/HAGS, 450 W limit unchanged.
The GPU was already hardware-unlocked for both arms. These tests compare the new software switches, not the hardware unlock itself.

## Incremental runtime link

Base c9935171a matched the existing v0.1.18 build. Relinked ninfer-serve.exe and ninfer.exe using its unchanged libraries and six newly compiled CUDA objects: bf16_general, ggml_bridge, and final IQ3_S/IQ4_XS/Q8_0/NVFP4 MMQ objects. Both executables returned --version and the server completed model requests. Embedded version metadata still identifies the base commit. This is an incremental link, not a clean CMake build or release. Local artifacts: build-unlock/runtime; original stable executables and BAT files unchanged.

## Model A/B

Qwen4-Heretic-UD-IQ4_XS-v2-denseonly-Vision-MTP-DFlash2-Q8_0.ninfer, Q8_0 Engram in RAM, device experts, INT8 KV, 32768 resident KV, 204800 maximum context, host cache 20480 MiB, CUDA graph, prefill chunk 1024, single concurrency. Text-only; no vision or context lookup in this benchmark. Both arms use the same experimental executable. Off sets both NINFER_SM89_UNLOCK_LT and NINFER_SM89_MMQ_TUNE to 0; on sets both to 1. DFlash2/MTP draft window 6, min-p 0.6. Raw deterministic synthetic code fixture, exact token lengths, 128 generated tokens, temperature 0, seed 123, ignore_eos, cache_prompt=false. All measured cache_n values zero. Rates are request timings from /completion. One sample per point (plus initial 16K baseline); temperatures/order were not controlled. Do not interpret small differences as statistically established speedups.

| Spec | Input tokens | Prefill off | Prefill on | Change | Decode off | Decode on | Change |
|---|---:|---:|---:|---:|---:|---:|---:|
| DFlash2 | 16384 | 8307.62 | 8517.07 | +2.52% | 544.79 | 556.33 | +2.12% |
| DFlash2 | 65536 | 7577.69 | 7692.93 | +1.52% | 327.81 | 334.83 | +2.14% |
| DFlash2 | 131072 | 6794.02 | 6992.63 | +2.92% | 502.63 | 516.92 | +2.84% |
| DFlash2 | 204000 | 6065.66 | 6081.68 | +0.26% | 432.59 | 435.37 | +0.64% |
| MTP | 16384 | 7839.59 | 7687.89 | -1.94% | 303.57 | 277.72 | -8.52% |
| MTP | 204000 | 5489.00 | 5511.02 | +0.40% | 268.89 | 259.10 | -3.64% |
| none | 16384 | 9981.42 | 9716.75 | -2.65% | 192.05 | 179.24 | -6.67% |

All seven response texts identical between arms. Draft counts and acceptances also identical in each speculative pair. DFlash2 204000 accepted 101/156; MTP 82/123. Snapshot GPU memory varied roughly 23247–23413 MiB in DFlash2, not peak memory or evidence of lower memory usage. Synthetic repetitive code is not comparable to real agentic workload throughput.

Three short Python reasoning checks (slice, bitwise, set intersection) yielded the same replies in all six configurations, 2/3 semantically correct. The bitwise answer was wrong in both arms (27 vs 15). This is only a smoke test, not a coding quality or perplexity qualification.

## Routed MoE diagnostic

Standalone gguf_moe_matrix_bench linked with the four rebuilt MMQ objects and base libraries. Synthetic Qwen4 geometry: hidden 2048, width 512, 256 experts, top-k 8, A4 disabled, random routing. Activation quantization included; sorting excluded. Matrix vs vector comparison, not experimental switch A/B. Ratios vector time / matrix time:

| Format | T128 gate/up | T128 down | T1024 gate/up | T1024 down |
|---|---:|---:|---:|---:|
| IQ3_S | 1.21 | 2.33 | 3.67 | 8.24 |
| IQ4_XS | 0.87 | 1.68 | 2.73 | 6.58 |
| Q8_0 | 0.76 | 1.04 | 1.86 | 4.39 |
| NVFP4 | 1.11 | 2.28 | 3.12 | 8.69 |

The new dense tile selector does not alter select_moe_launch. Therefore the large dense microbenchmark gains are not evidence of improvement to the routed experts. The MoE comparison identifies a potential optimization target (route and per-expert tile size selection). A measured path-coverage trace, routed MoE tuning with output checks, repeated randomized-order A/B, clean Windows/Linux CUDA 12.9/13.4 builds, perplexity and agentic coding quality remain promotion gates. Native FP8xFP8 remains unimplemented; do not lower activation precision silently. No stable promotion; default switches remain disabled.

Local logs: build-unlock/model-ab/*.json, *.stderr.log, *.requests.jsonl; build-unlock/moe-qwen4.log. Local reproducer build-unlock/run-model-ab.ps1. Benchmark server stopped after every test.