// Implements: include/ninfer/ops/loop.h
#include "ops/launcher/loop.h"

#include "core/device_launch.h" // CUDA_CHECK
#include "ops/kernel/loop.cuh"

#include <cstdint>

namespace ninfer::ops::detail {

namespace {

constexpr std::int32_t kDecodeColumns  = kLowRankColumns;
constexpr std::int32_t kInputsPerSplit = 512;

unsigned int blocks(std::int64_t items, int per_block) {
    return static_cast<unsigned int>((items + per_block - 1) / per_block);
}

const float* f32(const Tensor& t) { return static_cast<const float*>(t.data); }
const __nv_bfloat16* bf16(const Tensor& t) { return static_cast<const __nv_bfloat16*>(t.data); }

LoopGatePointers pointers(const LoopGateRow& row) {
    return {f32(row.base), f32(row.pass), f32(row.remaining)};
}

LowRankDowns single_down(const Tensor& down) {
    LowRankDowns downs{};
    downs.data[0]    = f32(down);
    downs.rank[0]    = down.ne[1];
    downs.tile[1]    = static_cast<std::int32_t>(blocks(down.ne[1], kLowRankRows));
    downs.count      = 1;
    downs.total_rank = down.ne[1];
    return downs;
}

// The product of `input` through `downs` into u [total rank, columns]: ordered partials and their
// sum where the inputs split, straight into u otherwise.
template <class Input>
void project(Input input, const LowRankDowns& downs, std::int32_t inputs, std::int32_t columns,
             float* u, float* partial, cudaStream_t stream) {
    const std::int32_t per_split = lowrank_inputs_per_split(inputs, columns);
    const std::int32_t splits    = (inputs + per_split - 1) / per_split;
    const dim3 grid(blocks(columns, kLowRankColumns),
                    static_cast<unsigned int>(downs.tile[downs.count]),
                    static_cast<unsigned int>(splits));
    lowrank_project_kernel<Input><<<grid, kLowRankThreads, 0, stream>>>(
        input, downs, inputs, columns, per_split, splits > 1 ? partial : u);
    CUDA_CHECK(cudaGetLastError());
    if (splits > 1) {
        const std::size_t elements = static_cast<std::size_t>(downs.total_rank) * columns;
        lowrank_reduce_kernel<<<blocks(static_cast<std::int64_t>(elements), 256), 256, 0, stream>>>(
            partial, splits, elements, u);
        CUDA_CHECK(cudaGetLastError());
    }
}

} // namespace

std::int32_t lowrank_inputs_per_split(std::int32_t inputs, std::int32_t columns) {
    return columns <= kDecodeColumns && inputs > kInputsPerSplit ? kInputsPerSplit : inputs;
}

void lowrank_project_launch(const Tensor& x, std::span<const Tensor> downs, Tensor& u,
                            float* partial, cudaStream_t stream) {
    LowRankDowns table{};
    for (std::size_t i = 0; i < downs.size(); ++i) {
        table.data[i]     = f32(downs[i]);
        table.rank[i]     = downs[i].ne[1];
        table.offset[i]   = table.total_rank;
        table.tile[i + 1] = table.tile[i] + static_cast<std::int32_t>(blocks(downs[i].ne[1], kLowRankRows));
        table.total_rank += downs[i].ne[1];
    }
    table.count               = static_cast<std::int32_t>(downs.size());
    const std::int32_t inputs = x.ne[0];
    project(LowRankPlain{bf16(x), inputs}, table, inputs, x.ne[1], static_cast<float*>(u.data),
            partial, stream);
}

void lowrank_expand_add_launch(const Tensor& u, std::int32_t rank_offset, const Tensor& up,
                               const LowRankGate& gate, Tensor& destination, cudaStream_t stream) {
    const std::int32_t rank    = up.ne[0];
    const std::int32_t outputs = up.ne[1];
    const std::int32_t columns = destination.ne[1];
    const dim3 grid(blocks(outputs, kLowRankThreads), blocks(columns, kLoopExpandColumns));
    lowrank_expand_add_kernel<<<grid, kLowRankThreads, 0, stream>>>(
        f32(u), u.ne[0], rank_offset, f32(up), f32(gate.pass), f32(gate.remaining), gate.scale, rank,
        outputs, columns, destination.nb[1] / static_cast<std::int64_t>(sizeof(__nv_bfloat16)),
        static_cast<__nv_bfloat16*>(destination.data));
    CUDA_CHECK(cudaGetLastError());
}

void loop_entry_launch(const Tensor& anchor, const Tensor& previous, const Tensor& state_norm,
                       const Tensor& anchor_norm, const Tensor& down, const Tensor& up,
                       const LoopGateRow& state_gate, const LoopGateRow& mix_gate, Tensor& out,
                       float* stats, float* u, float* partial, cudaStream_t stream) {
    const std::int32_t hidden  = anchor.ne[0];
    const std::int32_t columns = anchor.ne[1];
    const std::int32_t rank    = down.ne[1];
    loop_entry_stats_kernel<<<columns, kLoopColumnThreads, 0, stream>>>(
        bf16(anchor), bf16(previous), f32(state_norm), hidden, stats);
    CUDA_CHECK(cudaGetLastError());
    // [ns; na] = [m w_s / rms_s(m); a w_a / rms_s(a)], scaled as the product reads them.
    const LowRankScaled input{bf16(previous), f32(state_norm), stats,     bf16(anchor),
                              f32(anchor_norm), stats + 1, hidden, 3};
    project(input, single_down(down), 2 * hidden, columns, u, partial, stream);
    const dim3 grid(blocks(hidden, kLowRankThreads), blocks(columns, kLoopExpandColumns));
    loop_entry_finalize_kernel<<<grid, kLowRankThreads, 0, stream>>>(
        bf16(anchor), bf16(previous), f32(state_norm), stats, u, f32(up), pointers(state_gate),
        pointers(mix_gate), hidden, rank, columns, static_cast<__nv_bfloat16*>(out.data));
    CUDA_CHECK(cudaGetLastError());
}

void loop_mix_launch(Tensor& x, const Tensor& previous, const Tensor& norm, const Tensor& down,
                     const Tensor& up, const LoopGateRow& kappa, const LoopGateRow& gamma,
                     float* stats, float* u, float* partial, cudaStream_t stream) {
    const std::int32_t hidden  = x.ne[0];
    const std::int32_t columns = x.ne[1];
    const std::int32_t rank    = down.ne[1];
    loop_inverse_rms_kernel<<<columns, kLoopColumnThreads, 0, stream>>>(bf16(previous), hidden,
                                                                       stats);
    CUDA_CHECK(cudaGetLastError());
    const LowRankScaled input{bf16(previous), f32(norm), stats, nullptr, nullptr, nullptr, hidden, 1};
    project(input, single_down(down), hidden, columns, u, partial, stream);
    const dim3 grid(blocks(hidden, kLowRankThreads), blocks(columns, kLoopExpandColumns));
    loop_mix_finalize_kernel<<<grid, kLowRankThreads, 0, stream>>>(
        static_cast<__nv_bfloat16*>(x.data), u, f32(up), pointers(kappa), pointers(gamma), hidden,
        rank, columns);
    CUDA_CHECK(cudaGetLastError());
}

void loop_cd_hidden_launch(Tensor& m, const Tensor& reference, const LoopLaneOmega& omega,
                           bool rms_match, cudaStream_t stream) {
    loop_cd_hidden_kernel<<<m.ne[1], kLoopColumnThreads, 0, stream>>>(
        static_cast<__nv_bfloat16*>(m.data), bf16(reference), f32(omega.lane_omega),
        static_cast<std::int32_t>(omega.lane_omega.numel()), static_cast<const std::int32_t*>(omega.rows.data), omega.row_width,
        m.ne[0], rms_match);
    CUDA_CHECK(cudaGetLastError());
}

void norm_reweight_launch(const Tensor& x, const Tensor& from_weight, const Tensor& to_weight,
                          bool unit_offset, Tensor& out, cudaStream_t stream) {
    const std::int64_t count = x.numel();
    const auto grid =
        static_cast<unsigned>((count + kLoopColumnThreads - 1) / kLoopColumnThreads);
    norm_reweight_kernel<<<grid, kLoopColumnThreads, 0, stream>>>(
        bf16(x), from_weight.data, from_weight.dtype == DType::BF16, to_weight.data,
        to_weight.dtype == DType::BF16, unit_offset, x.ne[0], count,
        static_cast<__nv_bfloat16*>(out.data));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
