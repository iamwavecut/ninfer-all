# SM89 opt-in dispatch guards

This follow-up hardens the experimental upstream port, not the hardware unlock.

- All experimental flags must be exactly `1` before their corresponding experiment is eligible. Empty, unset, `0`, `true`, and `10` do not enable a path. Flags are read once per process at first use. The three later additions FIXED_TUNE, SPARSE_STREAM_TUNE and HC_FUSE use the same explicit opt-in and 128-SM guard; the Q5_K manual tile calibration also inherits the MMQ gate.
- All experimental paths now require compute capability 8.9 and 128 SMs, the tested device configuration. This is not a hardware-unlock detector: explicit opt-in can still activate experimental software on a stock RTX 4090.
- Dense MMQ production dispatch must supply the actual K dimension; the K=0 wildcard is reserved for the workspace-size query. With tuning disabled the original plan alone determines workspace. With tuning enabled the query conservatively reserves for both original and selected plans.
- Experimental dense/MoE profile tile overrides cannot bypass their respective flags. The existing upstream async loader profile routes remain independent. The MoE capability probe always uses the original selection, even with experimental calibration routes present.
- BF16 also rejects null operands; existing alignment, shape, zero-workspace and stream-capture checks remain. Sparse and HC retain their existing shape and dtype gates. Explicit calibration overrides remain available for intentional tile sweeps with the respective opt-in flag.

## Validation

Standalone host dispatch probe: `tests/ops/test_sm89_dispatch_guards.cu`. Compiled and executed with CUDA 13.4 nvcc, SM89, C++20, MSVC 18. The probe includes the actual dispatch implementation and supplies controlled device facts/profile responses; it does not launch GPU kernels. Eight process runs passed: both flags unset, empty, 0, true, 10, 1, plus both independent on/off combinations. Cases cover the dense and routed MMQ default plans, explicit profile overrides, exact dense K, measured MoE geometry, baseline workspace/capability probing and rejection on a simulated 76-SM Ada device.

From an x64 Visual Studio developer shell at repository root:
```bat
nvcc -std=c++20 -arch=sm_89 -DNINFER_SM8X_COMPAT=1 -DNINFER_TIER_AMPERE=1 -DNINFER_TMA_STAGED_DESCRIPTORS=1 -DNOMINMAX -DWIN32_LEAN_AND_MEAN -Isrc/ops/linear/gguf -Ithird_party/ggml-quants/include -Ithird_party/ggml-quants/src --extended-lambda -Xcompiler=/EHsc -Xcompiler=/Zc:preprocessor -Xcompiler=/Zc:__cplusplus -Xcompiler=/utf-8 -Xcudafe=--diag_suppress=177 tests/ops/test_sm89_dispatch_guards.cu -o sm89_dispatch_guards.exe
set NINFER_SM89_MMQ_TUNE=
set NINFER_SM89_MOE_TUNE=
sm89_dispatch_guards.exe off off
set NINFER_SM89_MMQ_TUNE=1
sm89_dispatch_guards.exe on off
set NINFER_SM89_MOE_TUNE=1
sm89_dispatch_guards.exe on on
```

MSVC 18 required the local compiler compatibility option `-allow-unsupported-compiler`. This is a standalone host test, not yet registered in CTest. No fresh full runtime build, GPU test on stock hardware, or end-to-end performance claim follows from these checks. Existing cuBLASLt link changes and rebuilt baseline kernels still require Windows/Linux build and regression testing.
