#pragma once

// The tensor-core form of a decode call's NVFP4 expert banks (moe_experts_gguf's decode form):
// every weight a BF16 operand, exactly, of the BF16 tensor-core product, the inputs BF16 as they
// are (W4A16). Contract in include/ninfer/ops/moe_experts.h.

#include "ops/linear/gguf/ggml_bridge_args.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::detail {

// Whether the current device runs the form: BF16 tensor cores (sm_80 or newer).
[[nodiscard]] bool nvfp4_tc_device();

// The inputs in the order the kernels read them, and the call's zeroed sum: pair P = 32 b + 8 s + j
// of a token holds its values 64 b + 16 s + j and 64 b + 16 s + j + 8, as byte 8 s + j of an NVFP4
// block's codes holds those two weights.
struct Nvfp4TcPrepArgs {
    const __nv_bfloat16* m = nullptr; // BF16 [tokens][k]
    int k = 0, tokens = 0;
    std::uint32_t* permuted  = nullptr; // [tokens][k / 2] pairs
    unsigned long long* zero = nullptr; // zeroed when given
    int zero_count           = 0;
};

// The gate and up rows of every slot's expert over the tokens that route to it: block (x, y) takes
// rows [8 x, 8 x + 8) of slot y's expert when no earlier slot holds it, and stores the middles
// silu(gate) * up of its pairs as BF16 in the permuted order above, so the down kernel reads them
// as its inputs. Block (0, y) lists the slot in `records`.
struct Nvfp4TcUpArgs {
    const std::uint32_t* permuted = nullptr; // [tokens][k / 2]
    int k = 0, rows = 0;                     // hidden and the experts' width
    const std::int32_t* ids = nullptr;       // [slots]: negative entries skipped
    int slots = 0, per_token = 0;
    const std::uint8_t* const* gate = nullptr;
    const std::uint8_t* const* up   = nullptr;
    std::int64_t row_bytes          = 0;
    const float* scales             = nullptr; // [experts][3] by expert id, or null
    __nv_bfloat16* middle           = nullptr; // [slots][rows], permuted
    gguf::MoeDecodeRecord* records  = nullptr; // [slots]
};

// The down rows of every listed expert: block x takes rows [16 x, 16 x + 16) of all of them and
// adds each token's weighted pairs into the 2^-32 fixed-point sum once.
struct Nvfp4TcDownArgs {
    int rows = 0, k = 0; // hidden and the experts' width
    const gguf::MoeDecodeRecord* records = nullptr; // [slots]
    int slots = 0, per_token = 0, tokens = 0;
    const std::uint8_t* const* table = nullptr;
    std::int64_t row_bytes           = 0;
    const float* scales              = nullptr; // [experts][3] by expert id, or null
    const __nv_bfloat16* middle      = nullptr; // [slots][k], permuted
    const float* weights             = nullptr; // [slots]
    unsigned long long* fixed        = nullptr; // [tokens][rows]
};

void nvfp4_tc_prep(const Nvfp4TcPrepArgs& args, cudaStream_t stream);
void nvfp4_tc_up(const Nvfp4TcUpArgs& args, cudaStream_t stream);
void nvfp4_tc_down(const Nvfp4TcDownArgs& args, cudaStream_t stream);

} // namespace ninfer::ops::detail
