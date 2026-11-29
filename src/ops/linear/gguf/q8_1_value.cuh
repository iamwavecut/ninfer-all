#pragma once

// One value of the vector kernels' planar q8_1 activation (gguf::vector_activation_bytes): ggml's
// q8_1 numbers, the 32 values of a block held by the 32 lanes of one warp. The quantizers of
// ggml_bridge.cu and the model kernels that write the activation themselves share it, so their
// bytes are the same. Free of the ggml headers, which no NInfer translation unit may see.

#include "ggml_bridge.h"

#include <cuda_fp16.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::gguf {

// Value i of column `column` (k values a column): qs[column][i] = round(x / d) and, from the
// block's first lane, ds[column][i / 32] = (d, sum) with d = max|x| / 127 over the block and sum
// its unquantized total, both reduced over the warp's lanes in ggml's xor order. Every lane of the
// warp takes part. `transposed` writes PTQ1_0's lane form instead
// (gguf::vector_activation_transposed, k a multiple of 128): value e of 128-value block b at
// qs[column][(e / 16) * (k / 128) * 16 + 16 b + e % 16], and in place of the sum the exact total of
// the block's 32 int8 values, an int16 in the half's bits.
__device__ __forceinline__ void quantize_q8_1_value(float xi, int i, int column,
                                                    std::int8_t* __restrict__ qs,
                                                    half2* __restrict__ ds, int k,
                                                    bool transposed = false) {
    float amax = fabsf(xi);
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset, 32));
    }
    const float d = amax / 127.0f;
    const std::int8_t q = amax == 0.0f ? 0 : static_cast<std::int8_t>(roundf(xi / d));
    if (transposed) {
        int total = q;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            total += __shfl_xor_sync(0xffffffffu, total, offset, 32);
        }
        const int e = i % 128;
        qs[std::int64_t(column) * k + (e / 16) * (k / 128) * 16 + (i / 128) * 16 + e % 16] = q;
        if (i % 32 == 0) {
            ds[std::int64_t(column) * (k / 32) + i / 32] =
                __halves2half2(__float2half(d), __short_as_half(static_cast<short>(total)));
        }
        return;
    }
    float sum = xi;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_xor_sync(0xffffffffu, sum, offset, 32);
    }
    qs[std::int64_t(column) * k + i] = q;
    if (i % 32 == 0) { ds[std::int64_t(column) * (k / 32) + i / 32] = make_half2(d, sum); }
}

// Values i and i + 1 (i even) of column `column`, held by one lane as a pair, where each half of
// the warp holds the 16 pairs of one 32-value block in order (lane l % 16 the pair 16 b + l % 16):
// the bytes quantize_q8_1_value writes for them. Its value-space xor reductions over offsets
// 16, 8, 4, 2 are lane offsets 8, 4, 2, 1 here, run on each value of the pair, and its last one
// (offset 1) is the in-lane sum of the two, so the sum keeps its bits; the maximum is exact in any
// order. Every lane of the warp takes part; both halves quantize their own block.
__device__ __forceinline__ void quantize_q8_1_pair(float x0, float x1, int i, int column,
                                                   std::int8_t* __restrict__ qs,
                                                   half2* __restrict__ ds, int k,
                                                   bool transposed = false) {
    float amax = fmaxf(fabsf(x0), fabsf(x1));
#pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset, 32));
    }
    const float d       = amax / 127.0f;
    const std::int8_t q0 = amax == 0.0f ? 0 : static_cast<std::int8_t>(roundf(x0 / d));
    const std::int8_t q1 = amax == 0.0f ? 0 : static_cast<std::int8_t>(roundf(x1 / d));
    const auto pair      = static_cast<short>((std::uint8_t(q1) << 8) | std::uint8_t(q0));
    if (transposed) {
        int total = q0 + q1;
#pragma unroll
        for (int offset = 8; offset > 0; offset >>= 1) {
            total += __shfl_xor_sync(0xffffffffu, total, offset, 32);
        }
        const int e = i % 128;
        *reinterpret_cast<short*>(qs + std::int64_t(column) * k + (e / 16) * (k / 128) * 16 +
                                  (i / 128) * 16 + e % 16) = pair;
        if (i % 32 == 0) {
            ds[std::int64_t(column) * (k / 32) + i / 32] =
                __halves2half2(__float2half(d), __short_as_half(static_cast<short>(total)));
        }
        return;
    }
    float s0 = x0, s1 = x1;
#pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
        s0 += __shfl_xor_sync(0xffffffffu, s0, offset, 32);
        s1 += __shfl_xor_sync(0xffffffffu, s1, offset, 32);
    }
    *reinterpret_cast<short*>(qs + std::int64_t(column) * k + i) = pair;
    if (i % 32 == 0) { ds[std::int64_t(column) * (k / 32) + i / 32] = make_half2(d, s0 + s1); }
}

// Where a producer kernel writes the q8_1 activation of its BF16 output beside it: the planar form
// or the transposed one (gguf::vector_activation_bytes(k, columns) bytes at qs, the scales at
// ds = qs + gguf::vector_activation_scales_offset(k, columns)). Null qs writes nothing.
struct Q8Sink {
    std::int8_t* qs = nullptr;
    half2* ds       = nullptr;
    std::int32_t k  = 0;
    bool transposed = false;

    // Values i and i + 1 of column `column` as quantize_q8_1_pair takes them.
    __device__ __forceinline__ void pair(float x0, float x1, int i, int column) const {
        quantize_q8_1_pair(x0, x1, i, column, qs, ds, k, transposed);
    }
};

// The sink of the activation at `data` (null: none) of `columns` columns of k values.
inline Q8Sink make_q8_sink(void* data, int k, int columns, bool transposed) {
    if (data == nullptr) { return {}; }
    auto* base = static_cast<std::byte*>(data);
    return {reinterpret_cast<std::int8_t*>(base),
            reinterpret_cast<half2*>(base + vector_activation_scales_offset(k, columns)), k,
            transposed};
}

} // namespace ninfer::ops::gguf
