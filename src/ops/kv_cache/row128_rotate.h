#pragma once

// The queries of an attention over rotated 128-wide key planes (row128.h): each 128-value FP32 row
// turned in place by H times kRotatedQueryScale, H the unnormalized Sylvester-Hadamard matrix, the
// keys having been stored as H k times kRotatedRowScale.

#include "ops/kv_cache/row128.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::kv128 {

// Rows [0, count) of 128 floats at rows + r * 128, one warp a row.
void rotate_queries(float* rows, std::int64_t count, cudaStream_t stream, int signed_width = 0);

// Source positions and destination slots can be different, e.g. a compact decode batch.
struct TransformRows {
    const __half* src = nullptr;
    std::int64_t head_stride = 0;
    int count = 0, heads = 0;
    const std::int32_t* slots = nullptr;
    int first = 0;
    const std::int32_t* sequences = nullptr;
    int sequence = 0;
};
void store_transformed(KvPlaneView dst, TransformRows rows, cudaStream_t stream);

} // namespace ninfer::ops::kv128
