# RTX 4090 Qwen4 prefill chunk comparison and CUDA trace

2026-12-07. RTX 4090 (already tensor unlocked), Windows WDDM/HAGS, CUDA 13.4.92, 450 W limit unchanged. Experimental incremental server/CLI built from the matching v0.1.18 base with the local SM89 patch objects. All three opt-in switches (NINFER_SM89_UNLOCK_LT, NINFER_SM89_MMQ_TUNE, NINFER_SM89_MOE_TUNE) disabled. No firmware, clock, voltage or stable/startup file changes.

## Same-session chunk screen

Qwen4-Heretic-UD-IQ4_XS-v2-denseonly-Vision-MTP-DFlash2-Q8_0.ninfer, RAM Q8_0 Engram, device experts, INT8 KV, 32768 resident KV, 204800 maximum context, host cache 20480 MiB, CUDA graph, auto device profile, concurrency 1, DFlash2 K6/min-p 0.6. Raw deterministic code fixture, exact input length, 128 generated tokens, temperature 0, seed 123, ignore_eos, cache_prompt=false. All measured cache_n values zero. Identical request script except prefill chunk. Execution order 4096, 1024, 2048; one sample per length/chunk, temperatures not controlled. No context lookup, vision or real agentic workload.

| Input | Prefill 1024 | Prefill 2048 | Prefill 4096 | Decode 1024 | Decode 2048 | Decode 4096 |
|---:|---:|---:|---:|---:|---:|---:|
| 16384 | 8529.48 | 9103.46 | 9787.92 | 556.08 | 398.91 | 336.28 |
| 65536 | 7794.74 | 8671.90 | 9015.99 | 340.43 | 333.17 | 304.77 |
| 131072 | 6799.36 | 8061.35 | 8625.89 | 485.23 | 477.99 | 486.87 |
| 204000 | 6082.15 | 7377.32 | 8220.37 | 440.67 | 479.92 | 429.56 |

Rates tok/s. 204000-token prefill improvement over 1024: 2048 +21.30%, 4096 +35.15%. Request wall time at 204000: 33.875, 27.963, 25.162 seconds, respectively. All outputs had a valid-looking binary search body; subsequent text differed. Across chunk sizes, response content and draft acceptance are not invariant: at 204000, 1024 vs 4096 had identical text but different draft acceptance (101/156 vs 100/162); 2048 differed in text and accepted 103/144. At other tested lengths all 1024 vs 2048/4096 texts differ. The three short coding smoke prompts have the same replies (2/3 semantically correct). No coding-quality or perplexity equivalence is established. Decode differences are confounded by changed token sequences and draft acceptance.

## GPU telemetry

250-ms requested nvidia-smi polling interval, whole GPU usage including other desktop processes. Sampled peaks (not guaranteed transient maximum):
| Chunk | Peak MiB | Nominal remaining MiB (24576 total) | Peak W | Peak C | Samples |
|---:|---:|---:|---:|---:|---:|
| 1024 | 23202 | 1374 | 443.88 | 68.16 | 316 |
| 2048 | 23410 | 1166 | 440.69 | 71.41 | 279 |
| 4096 | 24005 | 571 | 434.76 | 68.04 | 262 |

4096 maximizes measured long-prompt throughput but has little VRAM headroom. 2048 is a safer candidate for desktop/vision workloads, pending realistic quality tests. No BAT or stable changes.

## Nsight Systems CUDA trace

Nsight Systems 2026.5.1, trace=cuda,nvtx, sample=none, separate CLI run (chunk 4096, same model, INT8 KV, max context 204800, device experts, DFlash2 K6, RAM ngram, 32 output tokens, 1000 synthetic Python fixture rows in chat messages). This is a different, shorter input than the throughput screen. Profile generation succeeded (147235212-byte nsys-rep; SQLite export 2195820544 bytes). Trace includes engine load, prompt and generation. Excluded CUDA kernels beginning before end of NVTX engine.load (14.932174189 s in trace). No dedicated prefill NVTX boundary captured, so the following is **post-load aggregate including prefill and decode**, not isolated prefill or a critical-path breakdown. Percentages use summed CUDA kernel durations, not wall time; overlap may occur.

19461 post-load kernel calls, summed 3556.046 ms.
| Kernel | Calls | Total ms | % summed CUDA kernel time |
|---|---:|---:|---:|
| sparse_attention_kernel | 82 | 844.593 | 23.75 |
| moe_mul_mat_q | 2112 | 626.501 | 17.62 |
| mul_mat_q | 1274 | 393.487 | 11.07 |
| hc_norm_kernel | 723 | 355.536 | 10.00 |
| hc_mix_kernel | 722 | 239.063 | 6.72 |
| accumulate_fixed_kernel | 704 | 200.164 | 5.63 |
| hc_inject_q8_kernel | 712 | 125.273 | 3.52 |
| BF16 GEMM 128x128 | 722 | 96.955 | 2.73 |
| kv_cache_append_full_i8_page_kernel | 172 | 87.138 | 2.45 |
| BF16 GEMM 64x128 | 632 | 65.795 | 1.85 |

HC norm/mix/inject together 20.24%. Two major BF16 GEMM entries together 4.58%. These are measured time shares, not proof of memory/compute bottleneck. Post-load memcpy copyKind 1: 487 copies, 1512571308 bytes, 57.268 ms total; does not establish PCIe saturation. MoE trace includes J128 and J64 kernels, and multiple weight types, not only IQ4_XS. The new MoE selector is off and the 4096 chunk is outside its measured auto-rule anyway.

Next targets: profile sparse_attention_kernel at multiple context lengths with Nsight Compute counters (occupancy, memory throughput, tensor pipeline, cache); HC norm/mix/inject and fixed accumulation; mixed-format routed MMQ scheduling. Need additional traces for 1024/2048 and real agentic/vision workload, repeat randomized chunk order, quality/perplexity, peak VRAM stability. Do not claim that the profiler proved why larger chunks win or recommend global FP32->TF32/FP8 precision changes. No stable promotion.

## Local reproduction and artifacts

build-unlock/run-chunk-ab.ps1 -Mode off -Chunk 1024|2048|4096 -Lengths '16384,65536,131072,204000' -Round A (separate invocations; same script/model).
build-unlock/chunk-ab/ stores args, request logs, exact responses and GPU telemetry.
build-unlock/chunk-profile/ stores messages.json, chunk4096.nsys-rep, chunk4096.sqlite, and CSV stats.
To reproduce profile, use nsys profile --trace=cuda,nvtx --sample=none --force-overwrite=true --output=<report> on matching ninfer.exe with the above model/options and --messages <messages.json> --max-new 32. Export using nsys stats --report cuda_gpu_kern_sum:base,nvtx_gpu_proj_sum,cuda_gpu_mem_time_sum --format csv --output <prefix> --force-export=true <report>. Filter CUPTI_ACTIVITY_KIND_KERNEL.start against engine.load NVTX end joined to StringIds. Large report files remain local, not committed.
