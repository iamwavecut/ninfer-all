// ninfer::ops - hadamard_transform launcher: one warp per (column, 1024-block), four warps per CTA,
// and for blocks of 512 and 4,096 or with a q8 activation one CTA per unit (HadamardUnit).
#include "ops/launcher/hadamard_transform.h"

#include "core/device_launch.h"
#include "ops/kernel/hadamard_producers.cuh"
#include "ops/kernel/hadamard_transform.cuh"

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::ops::detail {
namespace {

constexpr int kWarpsPerCta = 4;

static_assert(kRmsnormHadamardWidth == kRmsnormHadamardFusedWidth);
static_assert(kGatedRmsnormHadamardHeadDim == kGatedRmsnormHadamardFusedHeadDim);
static_assert(kGatedRmsnormHadamardRowsPerCta<1024> == gated_rmsnorm_hadamard_fused_rows(1024));
static_assert(kGatedRmsnormHadamardRowsPerCta<4096> == gated_rmsnorm_hadamard_fused_rows(4096));

// Runs fn.operator()<Block>() for the block of `signs`.
template <class Fn>
void with_block(const HadamardSigns& signs, Fn&& fn) {
    switch (signs.block) {
    case 512:
        fn.template operator()<512>();
        return;
    case 1024:
        fn.template operator()<1024>();
        return;
    case 4096:
        fn.template operator()<4096>();
        return;
    }
    throw std::invalid_argument("hadamard_transform: blocks hold 512, 1024 or 4096 values");
}

// The CTAs of a kernel that takes one unit of a column each.
template <int Block>
std::int64_t unit_items(std::int64_t columns, std::int32_t width, const char* op) {
    const std::int64_t items = columns * HadamardUnit<Block>::count(width);
    if (items > std::numeric_limits<unsigned>::max()) {
        throw std::overflow_error(std::string(op) + ": grid exceeds the CUDA launch limit");
    }
    return items;
}

template <int Block>
inline constexpr int kUnitThreads = HadamardUnit<Block>::kWarps * kWarpSize;

template <bool SignsAfter>
void launch(const __nv_bfloat16* x, const __nv_bfloat16* signs, __nv_bfloat16* out,
            std::int64_t items, std::int32_t blocks_per_column, cudaStream_t stream) {
    const std::int64_t ctas = (items + kWarpsPerCta - 1) / kWarpsPerCta;
    if (ctas > std::numeric_limits<unsigned>::max()) {
        throw std::overflow_error("hadamard_transform: grid exceeds the CUDA launch limit");
    }
    hadamard_transform_1024_kernel<SignsAfter, kWarpsPerCta>
        <<<static_cast<unsigned>(ctas), kWarpsPerCta * kWarpSize, 0, stream>>>(x, signs, out, items,
                                                                               blocks_per_column);
}

} // namespace

void silu_mul_hadamard_launch(const Tensor& plane, const HadamardSigns& signs, Tensor& out,
                              cudaStream_t stream, void* vector_input, bool transposed) {
    const std::int32_t width   = out.ne[0];
    const std::int64_t columns = out.numel() / width;
    const auto q8 = gguf::make_q8_sink(vector_input, width, static_cast<int>(columns), transposed);
    with_block(signs, [&]<int Block>() {
        const std::int64_t items = unit_items<Block>(columns, width, "silu_mul_hadamard");
        const auto run           = [&]<bool Quantize>() {
            silu_mul_hadamard_unit_kernel<Block, Quantize>
                <<<static_cast<unsigned>(items), kUnitThreads<Block>, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(plane.data),
                    static_cast<const __nv_bfloat16*>(signs.data),
                    static_cast<__nv_bfloat16*>(out.data), items, width, q8);
        };
        if (vector_input != nullptr) {
            run.template operator()<true>();
        } else {
            run.template operator()<false>();
        }
    });
    CUDA_CHECK(cudaGetLastError());
}

void rmsnorm_hadamard_5120_launch(const Tensor& x, const Tensor& weight, float eps,
                                  bool unit_offset, const HadamardSigns& signs, Tensor& out,
                                  cudaStream_t stream, void* vector_input, bool transposed) {
    const std::int64_t rows = x.numel() / kRmsnormHadamardWidth;
    if (rows > std::numeric_limits<int>::max()) {
        throw std::overflow_error("rmsnorm_hadamard: row count exceeds the CUDA grid limit");
    }
    const auto* x2 = static_cast<const __nv_bfloat162*>(x.data);
    const auto* w2 = static_cast<const __nv_bfloat162*>(weight.data);
    const auto* s  = static_cast<const __nv_bfloat16*>(signs.data);
    auto* o        = static_cast<__nv_bfloat16*>(out.data);
    const auto q8  = gguf::make_q8_sink(vector_input, kRmsnormHadamardWidth, static_cast<int>(rows),
                                        transposed);
    const auto run = [&]<RmsEpilogue Epilogue, bool Quantize>() {
        if constexpr (Quantize) {
            rmsnorm_hadamard_5120_group_kernel<Epilogue>
                <<<dim3(static_cast<unsigned>(rows), kRmsnormHadamardWidth / kHadamardTransformBlock),
                   kRmsnormHadamardGroupThreads, 0, stream>>>(x2, w2, s, o, rows, eps, q8);
        } else {
            rmsnorm_hadamard_5120_kernel<Epilogue, false>
                <<<static_cast<unsigned>(rows), kRmsnormHadamardThreads, 0, stream>>>(x2, w2, s, o,
                                                                                      rows, eps, q8);
        }
    };
    const bool quantize = vector_input != nullptr;
    if (unit_offset) {
        quantize ? run.template operator()<RmsEpilogue::Offset, true>()
                 : run.template operator()<RmsEpilogue::Offset, false>();
    } else {
        quantize ? run.template operator()<RmsEpilogue::Plain, true>()
                 : run.template operator()<RmsEpilogue::Plain, false>();
    }
    CUDA_CHECK(cudaGetLastError());
}

void gated_rmsnorm_hadamard_d128_launch(const Tensor& x, const Tensor& weight, const Tensor& z,
                                        float eps, const HadamardSigns& signs,
                                        std::int32_t heads_per_column, Tensor& out,
                                        cudaStream_t stream, void* vector_input, bool transposed,
                                        const std::int32_t* columns) {
    const std::int64_t rows = x.numel() / kGatedRmsnormHadamardHeadDim;
    const std::int64_t ctas = rows / gated_rmsnorm_hadamard_fused_rows(signs.block);
    if (ctas > std::numeric_limits<unsigned>::max()) {
        throw std::overflow_error("gated_rmsnorm_hadamard: grid exceeds the CUDA launch limit");
    }
    const std::int32_t width = heads_per_column * kGatedRmsnormHadamardHeadDim;
    const auto q8 = gguf::make_q8_sink(vector_input, width, static_cast<int>(out.numel() / width),
                                       transposed);
    with_block(signs, [&]<int Block>() {
        const auto run = [&]<bool Quantize>() {
            gated_rmsnorm_hadamard_d128_kernel<Block, Quantize>
                <<<static_cast<unsigned>(ctas), kGatedRmsnormHadamardRowsPerCta<Block> * kWarpSize,
                   0, stream>>>(static_cast<const __nv_bfloat162*>(x.data),
                                static_cast<const __nv_bfloat162*>(weight.data),
                                static_cast<const __nv_bfloat162*>(z.data),
                                static_cast<const __nv_bfloat16*>(signs.data),
                                static_cast<__nv_bfloat16*>(out.data), columns, heads_per_column,
                                rows, eps, q8);
        };
        if (vector_input != nullptr) {
            run.template operator()<true>();
        } else {
            run.template operator()<false>();
        }
    });
    CUDA_CHECK(cudaGetLastError());
}

void sigmoid_mul_hadamard_launch(const Tensor& gate, const Tensor& x, const HadamardSigns& signs,
                                 Tensor& out, cudaStream_t stream, void* vector_input,
                                 bool transposed) {
    const std::int32_t width   = signs.ne[0];
    const std::int64_t columns = x.numel() / width;
    const auto q8 = gguf::make_q8_sink(vector_input, width, static_cast<int>(columns), transposed);
    with_block(signs, [&]<int Block>() {
        const std::int64_t items = unit_items<Block>(columns, width, "sigmoid_mul_hadamard");
        const auto run           = [&]<bool Quantize>() {
            sigmoid_mul_hadamard_unit_kernel<Block, Quantize>
                <<<static_cast<unsigned>(items), kUnitThreads<Block>, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(gate.data),
                    static_cast<const __nv_bfloat16*>(x.data),
                    static_cast<const __nv_bfloat16*>(signs.data),
                    static_cast<__nv_bfloat16*>(out.data), items, width, q8);
        };
        if (vector_input != nullptr) {
            run.template operator()<true>();
        } else {
            run.template operator()<false>();
        }
    });
    CUDA_CHECK(cudaGetLastError());
}

void embedding_rotated_t2_launch(const Tensor& ids, const Weight& table, const HadamardSigns& signs,
                                 Tensor& out, cudaStream_t stream) {
    const std::int32_t width = out.ne[0];
    const std::int64_t items =
        static_cast<std::int64_t>(ids.ne[0]) * (width / kHadamardTransformBlock);
    const std::int64_t ctas = (items + kWarpsPerCta - 1) / kWarpsPerCta;
    if (ctas > std::numeric_limits<unsigned>::max()) {
        throw std::overflow_error("embedding_rotated: grid exceeds the CUDA launch limit");
    }
    embed_gather_t2_hadamard_kernel<kWarpsPerCta>
        <<<static_cast<unsigned>(ctas), kWarpsPerCta * kWarpSize, 0, stream>>>(
            static_cast<const std::int32_t*>(ids.data),
            static_cast<const std::uint8_t*>(table.qdata), static_cast<const __half*>(table.scales),
            static_cast<const __nv_bfloat16*>(signs.data), static_cast<__nv_bfloat16*>(out.data),
            items, width);
    CUDA_CHECK(cudaGetLastError());
}

void embedding_rotated_ptq1_launch(const Tensor& ids, const Weight& table,
                                   const HadamardSigns& signs, Tensor& out, cudaStream_t stream) {
    const std::int32_t width     = out.ne[0];
    const std::int64_t row_bytes = static_cast<std::int64_t>(width / 128) * 28;
    if (signs.block != kHadamardTransformBlock) {
        with_block(signs, [&]<int Block>() {
            const std::int64_t units = unit_items<Block>(ids.ne[0], width, "embedding_rotated");
            embed_gather_ptq1_hadamard_unit_kernel<Block>
                <<<static_cast<unsigned>(units), kUnitThreads<Block>, 0, stream>>>(
                    static_cast<const std::int32_t*>(ids.data),
                    static_cast<const std::uint8_t*>(table.qdata), row_bytes,
                    static_cast<const __nv_bfloat16*>(signs.data),
                    static_cast<__nv_bfloat16*>(out.data), units, width);
        });
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const std::int64_t items =
        static_cast<std::int64_t>(ids.ne[0]) * (width / kHadamardTransformBlock);
    const std::int64_t ctas = (items + kWarpsPerCta - 1) / kWarpsPerCta;
    if (ctas > std::numeric_limits<unsigned>::max()) {
        throw std::overflow_error("embedding_rotated: grid exceeds the CUDA launch limit");
    }
    embed_gather_ptq1_hadamard_kernel<kWarpsPerCta>
        <<<static_cast<unsigned>(ctas), kWarpsPerCta * kWarpSize, 0, stream>>>(
            static_cast<const std::int32_t*>(ids.data),
            static_cast<const std::uint8_t*>(table.qdata), row_bytes,
            static_cast<const __nv_bfloat16*>(signs.data), static_cast<__nv_bfloat16*>(out.data),
            items, width);
    CUDA_CHECK(cudaGetLastError());
}

void hadamard_transform_launch(const Tensor& x, const HadamardSigns& signs, bool inverse,
                               Tensor& out, cudaStream_t stream, void* vector_input,
                               bool transposed) {
    const std::int32_t k                 = x.ne[0];
    const std::int32_t blocks_per_column = k / kHadamardTransformBlock;
    const std::int64_t columns           = x.numel() / k;
    const std::int64_t items             = columns * blocks_per_column;
    const auto* x_bf16                   = static_cast<const __nv_bfloat16*>(x.data);
    const auto* signs_bf16               = static_cast<const __nv_bfloat16*>(signs.data);
    auto* out_bf16                       = static_cast<__nv_bfloat16*>(out.data);
    if (signs.block != kHadamardTransformBlock || vector_input != nullptr) {
        const auto q8 = gguf::make_q8_sink(vector_input, k, static_cast<int>(columns), transposed);
        with_block(signs, [&]<int Block>() {
            const std::int64_t units = unit_items<Block>(columns, k, "hadamard_transform");
            const auto run           = [&]<bool SignsAfter, bool Quantize>() {
                hadamard_transform_unit_kernel<Block, SignsAfter, Quantize>
                    <<<static_cast<unsigned>(units), kUnitThreads<Block>, 0, stream>>>(
                        x_bf16, signs_bf16, out_bf16, units, k, q8);
            };
            if (inverse) {
                run.template operator()<true, false>();
            } else if (vector_input != nullptr) {
                run.template operator()<false, true>();
            } else {
                run.template operator()<false, false>();
            }
        });
    } else if (inverse) {
        launch<true>(x_bf16, signs_bf16, out_bf16, items, blocks_per_column, stream);
    } else {
        launch<false>(x_bf16, signs_bf16, out_bf16, items, blocks_per_column, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
