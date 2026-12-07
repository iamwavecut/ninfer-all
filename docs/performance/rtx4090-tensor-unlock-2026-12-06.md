# SM89 tensor unlock: experimental cuBLASLt projection path

Status: opt-in, not stable-qualified. RTX 4090, Windows, CUDA 13.4, cuBLASLt 13.8.0 (reported 130800), 450 W limit unchanged. Source: https://github.com/Zagitta/gpu-unlock/issues/308.

## Candidate

The large-tile configuration (algorithm 6, tile 24, stages 9, split-K 1, reduction 0, swizzle 1, custom 0) is validated by cuBLASLt for every shape and output layout, and accepted only with zero required workspace. IDs are library/device-specific. The existing dispatch remains the default. Set NINFER_SM89_UNLOCK_LT=1 before launching an experimental build to opt in. The experiment is restricted to SM89 with 128 SMs. Unsupported shapes/devices, null or unaligned addresses and CUDA stream capture keep the original GEMM. No clock, power, firmware, quantization or cache format changes.

Initial shape screen rejected small 512-token projections and narrow 1024-token projections. The selected path is limited to tested shapes with T=2048/4096, N,K=2048/4096, plus T=1024,N=K=4096. Output leading dimension is N or N+128. FP32 accumulation and the original output dtype are preserved. The BF16 general fallback and existing GGUF dequantized-product fallback are hooked; native quantized MMQ and ordinary decode are not replaced.

## Local validation, 2026-12-06

Dense square 8192^3, unlocked, median of three groups of eight calls:
- First screen: BF16 260.65 TFLOP/s, FP16 286.84 TFLOP/s.
- Recheck including independent sampled FP64 oracle: BF16 303.99, FP16 295.65 TFLOP/s. The best algorithm required zero workspace.
- These are separate runs with unlocked GPU, not a controlled locked/unlocked comparison. The earlier screenshot used a different benchmark.

Projection test: the exact candidate helper versus existing cublasGemmEx with transposed weight layout and FP32 accumulation. Final screen: 27 eligible shape/output/stride combinations passed, all faster in this run (1.045x–1.672x). BF16 relative L2 max 8.05e-5; FP32 relative L2 max 1.45e-6. Some outputs are not bit-identical. Padded output checks passed. Disabled control skipped all candidates. Both modified production CUDA translation units compiled successfully with the existing SM89 compiler flags.

Example final BF16 ratios: T=2048,N=K=2048 1.155x; T=4096,N=4096,K=2048 1.491x; T=2048,N=K=4096 1.554x; T=4096,N=K=4096 1.672x. These are isolated projection results, not model-level gains.

## Reproduce

From an x64 Visual Studio developer shell at repository root:
```bat
mkdir build-unlock
nvcc -O3 -std=c++17 -arch=sm_89 bench\ops\sm89_unlock_lt_bench.cu -lcublasLt -o build-unlock\sm89_unlock_lt_bench.exe
build-unlock\sm89_unlock_lt_bench.exe 8192
build-unlock\sm89_unlock_lt_bench.exe 1024 4096 4096
nvcc -O3 -std=c++17 -arch=sm_89 -Isrc bench\ops\sm89_unlock_projection_bench.cu -lcublas -lcublasLt -o build-unlock\sm89_unlock_projection_bench.exe
set NINFER_SM89_UNLOCK_LT=1
build-unlock\sm89_unlock_projection_bench.exe 2048 2048
build-unlock\sm89_unlock_projection_bench.exe 4096 2048
build-unlock\sm89_unlock_projection_bench.exe 2048 4096
build-unlock\sm89_unlock_projection_bench.exe 4096 4096
set NINFER_SM89_UNLOCK_LT=0
build-unlock\sm89_unlock_projection_bench.exe 4096 4096
```
Local MSVC 18 build required nvcc -allow-unsupported-compiler. Raw local logs live in build-unlock.

## Promotion gates

Full runtime link/build on Windows and Linux (CUDA 12.9/13.4), real Qwen4 Heretic IQ4_XS end-to-end A/B with identical inputs and context, actual path coverage, perplexity and agentic coding quality, repeat tests and memory/latency regressions. Do not enable by default or claim a model-level speedup before these pass. Native quantized kernels and speculative verification need separate profiling and optimization.
