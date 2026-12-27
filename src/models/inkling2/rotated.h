#pragma once

// The matrix calls of a model stored in rotated bases of its inputs (Neutrino-2,
// TextConfig::rotated). A matrix W' stands for W = W' R + left right, R the rotation of its input
// (ops/rotation/ hadamard_mix.h): the attention's projections in NF rows (ops/linear/nf/nf_rows.h),
// some with the low-rank term, the experts in TCQ rows (ops/moe_experts/tcq_rows.h), the token
// table and the head in parts of both kinds beside a few plain BF16 rows.
//
// Calls of up to 64 rows, a decode step of every request, rotate the inputs once and multiply the
// stored codes. Wider ones write the attention's matrices out in the plain basis as BF16 and multiply
// those on tensor cores: a chunk of 2,048 tokens reads each written matrix 2,048 times.

#include "core/arena.h"
#include "core/device.h"
#include "core/device_buffer.h"
#include "models/inkling2/model.h"
#include "ops/linear/gguf/ggml_bridge_args.h"
#include "ops/linear/nf/nf_rows.h"
#include "ops/linear/nf/rotated_table.h"
#include "ops/moe_experts/tcq_rows.h"
#include "ops/rotation/hadamard_mix.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace ninfer::models::inkling2 {

class RotatedWeights {
public:
    // Binds everything but the experts' formats on the first rank; throws for tables that are not
    // the vocabulary's.
    RotatedWeights(const Model& model, DeviceContext& device);

    // Workspace of the calls below for up to `tokens` rows, or `head_rows` rows of the head.
    [[nodiscard]] std::size_t workspace_bytes(int tokens, int head_rows) const;
    // Of expert_input and experts, for `tokens` rows and `pairs` pairs.
    [[nodiscard]] std::size_t expert_workspace_bytes(int tokens, int pairs) const;

    // Rows ids[0, n) of the token table, `ld` apart.
    void token_rows(const std::int32_t* ids, int n, float* out, std::int64_t ld,
                    cudaStream_t stream) const;

    // The attention's inputs of a layer: one normed input for Q, K and V, or three,
    // [distinct][t][H] in FP32 and BF16. qgr [t][Q; gate; relative] and kv [t][K; V] take the
    // products. `split` holds kernels::gemm_split_floats(1, H) floats for calls of more than
    // kernels::kGemvRows rows.
    struct Inputs {
        const float* f32          = nullptr;
        const __nv_bfloat16* bf16 = nullptr;
        int distinct = 1, tokens = 0;
        float* split = nullptr;
    };

    void project(std::size_t layer, const Inputs& in, float* qgr, float* kv, WorkspaceArena& work,
                 cudaStream_t stream) const;
    // The output projection of the gated heads x [t][Q]: y [t][H].
    void output(std::size_t layer, const __nv_bfloat16* x, int t, float* split, float* y,
                WorkspaceArena& work, cudaStream_t stream) const;

    // The head of the final rows x [n][H]: out [n][stride] from column 0, the vocabulary's columns.
    void head(const __nv_bfloat16* x, int n, float* out, std::int64_t stride, float* split,
              WorkspaceArena& work, cudaStream_t stream) const;

    // The formats of a layer's experts on `rank`, whose device must be current.
    void set_experts(std::size_t layer, std::size_t rank, std::span<const QType> gate_up,
                     std::span<const QType> down);
    // The MoE input x [t][H] as the experts read it: `out` (ops::split_rows_bytes(t, H)).
    void expert_input(std::size_t layer, const float* x, int t, const ops::SplitRows& out,
                      cudaStream_t stream) const;

    // Every routed pair's product row, rows [pairs][H], through `gate_up` [pairs][2 width], which
    // may be the same memory, and `middle` [pairs][width]. `tables` is the layer's pointer table on
    // `rank`: [E] each of the [gate; up] scales, the down scales, the [gate; up] codes and the down
    // codes.
    struct ExpertCall {
        const void* const* tables            = nullptr;
        const ops::gguf::MoeRouting* routing = nullptr;
        int max_active = 0, pairs = 0;
        ops::SplitRows x;
        const float* pair_scale = nullptr;
        float* gate_up          = nullptr;
        __nv_bfloat16* middle   = nullptr;
        float* rows             = nullptr;
    };

    void experts(std::size_t layer, std::size_t rank, const ExpertCall& call, WorkspaceArena& work,
                 cudaStream_t stream) const;

private:
    struct Matrix {
        ops::NfMatrix rows;
        // [n][rank] and [rank][k], over the plain input or, of the output projection, the rotated
        // one.
        const float *left = nullptr, *right = nullptr;
        int rank = 0;
    };

    enum Name : std::size_t { kQuery, kGate, kRelative, kKey, kValue, kOutput, kMatrices };

    struct Layer {
        ops::HadamardMix input, output;
        std::array<Matrix, kMatrices> matrices;
    };

    struct Experts {
        ops::HadamardMix gate_up, down;
        ops::TcqExpertRates gate_up_rates, down_rates;
        DeviceBuffer gate_up_signs, down_signs; // of a rank after the first
    };

    struct HeadPart {
        ops::NfMatrix nf;
        ops::TcqMatrix tcq;
        const float* f32 =
            nullptr; // rotated FP32 rows, whose tokens follow one another from `first`
        int first = 0, rows = 0;
        const std::int32_t* tokens = nullptr;
    };

    // The y = right x of a low-rank term, [t][rank].
    const float* low_rank_rows(const Matrix& m, const float* x, int t, float* split,
                               WorkspaceArena& work, cudaStream_t stream) const;

    const Model& model_;
    DeviceContext& device_;
    int hidden_ = 0, width_ = 0, query_ = 0, relative_ = 0, kv_ = 0, vocab_ = 0, top_k_ = 0;
    std::vector<DeviceBuffer>
        rotated_; // the output projections' right factors and the head's plain rows
    std::vector<Layer> layers_;
    std::vector<std::vector<Experts>> experts_; // [layer][rank]
    std::vector<DeviceBuffer> expert_codes_;    // of the ranks after the first
    const void* first_expert_codes_ = nullptr;
    ops::RotatedTable tokens_;
    ops::HadamardMix head_basis_;
    std::vector<HeadPart> head_;
};

} // namespace ninfer::models::inkling2
