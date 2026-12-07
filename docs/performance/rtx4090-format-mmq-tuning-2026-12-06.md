# SM89 extended format and MMQ tuning (2026-12-06)

RTX 4090, Windows, CUDA 13.4, cuBLASLt reported version 130800, unchanged 450 W power limit. All measurements are on the already unlocked GPU. No firmware, clock, voltage or power changes.

## Dense library screen

`bench/ops/sm89_formats_lt_bench.cu` screens the library's candidates at the requested shape and transfers candidates discovered at 4096. It verifies all outputs are finite and compares 64 independent full-K FP64 dot products (integer oracle for INT8). Dense synthetic inputs, no model dequantization or activation scale overhead. TF32 input data is on a binary grid and not a comprehensive TF32 accuracy qualification. FP32 uses PEDANTIC computation, not TF32. FP8 inputs are E4M3, BF16 output; INT8 output is INT32.

| Format | 8192 cubed first | Best | Ratio | 4096x2048x2048 first / best |
|---|---:|---:|---:|---:|
| FP32 | 48.01 | 49.12 | 1.023 | 46.86 / 49.53 |
| TF32 | 148.13 | 150.78 | 1.018 | 150.10 / 150.60 |
| FP8 E4M3 | 307.78 | 539.26 | 1.752 | 322.95 / 486.30 |
| INT8 | 605.83 | 605.83 | 1.000 | 502.31 / 504.20 |

Floating rates are TFLOP/s; integer rates are TOP/s. First = first valid heuristic candidate, not an end-to-end NInfer baseline. FP8 winner at 8192: algorithm 35, tile 20, stages 15, zero workspace, sampled relative L2 0.00138454. No native FP8 conversion of existing BF16 activations was enabled: NInfer's row-scaled E4M3 A16 path widens weights to BF16 and retains BF16 activations. Replacing it with FP8 x FP8 would be a different numerical contract. TF32 must likewise not silently replace FP32.

`sm89_int_mma_bench.cu` register-resident MMA diagnostic: INT8 636.86 TOP/s, INT4 1279.03 TOP/s, 2,097,152 exact integer outputs each. These are not dense INT4 GEMMs and not IQ4_XS throughput.

## Quantized dense MMQ

`sm89_quant_route_bench.cu` compares the original and async route with activation quantization included. IQ3_S lacks a compiled async alternative in this branch and is a negative control. Async staging was inconsistent across the other formats; no blanket route change.

`sm89_quant_tile_bench.cu` sweeps J=16/32/64/128 against the original tile picker using the actual GGUF integer MMQ kernels, deterministic synthetic block weights and BF16 input. Four formats, two projection geometries, six widths, five routes per point. 240 output comparisons in a complete sweep passed; max relative L2 1.562e-7. The 1024x2048 and 2048x512 geometries reflect Qwen4-35B-A3B's hidden=2048 and expert width=512, but these tests use **dense**, not routed MoE kernels.

The new experimental selector in `ggml_bridge_mmq.cuh` is disabled by default; set NINFER_SM89_MMQ_TUNE=1 to opt in on SM89 with 128 SMs. The original tile and async route remain for unlisted exact (rows,K,T) shapes. The selector checks supported configs/shared memory. Explicit calibration routes gguf_matrix_tile/<format> accept 16/32/64/128 or default only when the experimental flag is enabled. The fixup query lacks K so the experimental query bounds both the original and selected tile; the existing production GGUF workspace already reserves one maximum 128x128 FP32 tile per SM.

Final automatic selector vs forced original, same GPU, synthetic dense projections:

| Format | 1024x2048 T128 | 2048x512 T128 | 2048x512 T512 | 1024x2048 T1024 |
|---|---:|---:|---:|---:|
| IQ3_S | 1.236x | 1.579x | 1.790x | 1.112x |
| IQ4_XS | 1.532x | 2.089x | 1.396x | 1.214x |
| Q8_0 | 1.360x | 1.409x | 1.522x | 1.123x |
| NVFP4 | 1.474x | 2.087x | 1.595x | 1.139x |

All four final MMQ objects were produced by nvcc and linked into a standalone test against existing v0.1.18 archives; the final link and test returned success. The PowerShell parallel compile wrapper itself reported an unreliable exit code despite four present objects and empty error logs, so qualification is based on the subsequent successful link and GPU execution. 52 geometry/output comparisons per enabled/disabled run, all passed. In the disabled run all output elements were identical. Unlisted K=1024, rows=2048, T128 fallback was exact in all formats. Timing noise is visible on unchanged routes; no claim of general improvement. There are small floating-point accumulation-order differences on selected routes. Native NVFP4 MMA is not available on Ada; the measured NVFP4 route uses the existing integer/dequantization implementation.

## Reproduction and limitations

Run from an x64 Visual Studio developer shell. Dense probes build directly with nvcc -O3 -std=c++17 -arch=sm_89 (link -lcublasLt for the format probe). The quant probes use NInfer's built SM89 libraries and internal headers; build them with the same C++20 and CUDA flags as the other GGUF operator benches. Local standalone links used the existing v0.1.18 build's ninfer_ggml_quants, ninfer_ops, ninfer_core and ninfer_core_device archives plus cuda/cublas/cublasLt, with the four rebuilt ggml_mmq object files ahead of archives for the tile test. MSVC 18 required -allow-unsupported-compiler. Raw logs are in build-unlock.

Run sm89_formats_lt_bench 8192 and 4096 2048 2048; sm89_int_mma_bench; sm89_quant_route_bench; sm89_quant_tile_bench (all formats; set NINFER_SM89_MMQ_TUNE=1 for manual tile sweeps). For the final automatic comparison use sm89_quant_tile_bench --auto in separate processes with NINFER_SM89_MMQ_TUNE=1 and =0.

Neither this nor the previous BF16/FP16 work is qualified for stable. Full runtime link, BF16 output/accumulate regression, CUDA 12.9/Linux builds, real routed MoE/Decode/MTP/DFlash2 profiling, Qwen4 Heretic IQ3/IQ4 16K–200K end-to-end throughput, perplexity and agentic-coding quality still need qualification. No claimed model-level speedup or unchanged model VRAM footprint yet. The raw integer diagnostic does not establish an unlock effect without a separate locked control.
