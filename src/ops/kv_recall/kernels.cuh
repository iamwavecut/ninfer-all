#pragma once

// The page index of --kv-recall and the choice of a step's pages (ninfer/ops/kv_recall.h).

#include "ninfer/ops/kv_recall.h"
#include "ops/common/warp.cuh"
#include "ops/kernel/paged_kv_address.cuh"
#include "ops/kv_cache/bf16p_codec.cuh"
#include "ops/kv_cache/hadamard_d256.cuh"
#include "ops/kv_cache/kv_row_codec.cuh"
#include "ops/kv_recall/launch.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace ninfer::ops::kv_recall {

inline constexpr int kRows = kKvRecallRows, kWidth = kKvRecallWidth;
inline constexpr int kBlockKeys = 16, kBlocks = kPagedKVPageSize / kBlockKeys;
static_assert(kRows == kBlocks + 1);

// ---- Stored keys --------------------------------------------------------------------------------
// load(): one key in the model's basis, lane l of a warp holding dimensions l + 32 r in x[r].
// `scratch` is the warp's 256 floats of shared memory.

struct Bf16Keys {
    __device__ static void load(const std::uint8_t* keys, const std::uint8_t*, int page, int head,
                                int heads, int row, float (&x)[8], float*, int lane) {
        const auto* k = reinterpret_cast<const __nv_bfloat16*>(keys) +
                        paged_kv_element_offset<kWidth>(page, head, row, lane, heads);
#pragma unroll
        for (int r = 0; r < 8; ++r) { x[r] = __bfloat162float(k[32 * r]); }
    }
};

struct Fp16Keys {
    __device__ static void load(const std::uint8_t* keys, const std::uint8_t*, int page, int head,
                                int heads, int row, float (&x)[8], float*, int lane) {
        const auto* k = reinterpret_cast<const __half*>(keys) +
                        paged_kv_element_offset<kWidth>(page, head, row, lane, heads);
#pragma unroll
        for (int r = 0; r < 8; ++r) { x[r] = __half2float(k[32 * r]); }
    }
};

struct Bf16pKeys {
    __device__ static void load(const std::uint8_t* keys, const std::uint8_t* sides, int page,
                                int head, int heads, int row, float (&x)[8], float* scratch,
                                int lane) {
        const uint4 w  = bf16p_load_chunk(keys + bf16p_row_offset(page, head, row, heads),
                                          sides + bf16p_side_offset(page, head, row, heads), lane);
        const auto* v  = reinterpret_cast<const __nv_bfloat16*>(&w);
#pragma unroll
        for (int j = 0; j < 8; ++j) { scratch[8 * lane + j] = __bfloat162float(v[j]); }
        __syncwarp();
#pragma unroll
        for (int r = 0; r < 8; ++r) { x[r] = scratch[32 * r + lane]; }
        __syncwarp();
    }
};

// A quantized plane: rows of coding C, stored in the rotated basis. The transform is its own inverse.
template <kv_row::KvCoding C>
struct CodedKeys {
    __device__ static void load(const std::uint8_t* keys, const std::uint8_t* scales, int page,
                                int head, int heads, int row, float (&x)[8], float* scratch,
                                int lane) {
        using Chunk               = kv_row::Chunk<C>; // of eight values
        constexpr int code_bytes  = kWidth / 8 * Chunk::kBytes;
        constexpr int scale_bytes = kWidth / 8 / Chunk::kPerGroup * int(sizeof(typename Chunk::Scale));
        kv_row::decode_block<C, 8>(
            keys + paged_kv_element_offset<code_bytes>(page, head, row, 0, heads),
            scales + paged_kv_element_offset<scale_bytes>(page, head, row, 0, heads), x, scratch,
            lane);
        normalized_hadamard_d256_inplace(x, lane);
    }
};

// kv_recall_page_bytes for device code.
struct PageBytes {
    int heads;

    __host__ __device__ constexpr std::int64_t value() const {
        return heads * std::int64_t(kRows * kWidth) +
               (heads * std::int64_t(kRows * sizeof(float)) + 255) / 256 * 256;
    }
};
static_assert(PageBytes{1}.value() == std::int64_t(kv_recall_page_bytes(1)) &&
              PageBytes{13}.value() == std::int64_t(kv_recall_page_bytes(13)));

// The record of one KV head in a page of the index.
struct PageRecord {
    std::int8_t* codes; // [kRows][256]
    float* scales;      // [kRows]
};

__device__ __forceinline__ PageRecord page_record(const std::uint8_t* index, int page, int head,
                                                  int heads) {
    auto* record = const_cast<std::uint8_t*>(index) + PageBytes{heads}.value() * page;
    return {reinterpret_cast<std::int8_t*>(record) + head * kRows * kWidth,
            reinterpret_cast<float*>(record + heads * kRows * kWidth) + head * kRows};
}

// One index row: x's codes over absmax / 127.
__device__ __forceinline__ void store_row(const float (&x)[8], std::int8_t* codes, float* scale,
                                          int lane) {
    float largest = 0.0F;
#pragma unroll
    for (float value : x) { largest = fmaxf(largest, fabsf(value)); }
    largest             = warp_max(largest, 0xffffffffU);
    const float step    = largest / 127.0F;
    const float inverse = step > 0.0F ? 127.0F / largest : 0.0F;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        codes[32 * r + lane] = static_cast<std::int8_t>(rintf(x[r] * inverse));
    }
    if (lane == 0) { *scale = step; }
}

// A block of four warps indexes one page of one KV head, a warp its 16 keys.
template <class Keys>
__global__ void kv_recall_build_kernel(const std::uint8_t* keys, const std::uint8_t* key_scales,
                                       const std::int32_t* pages, int heads, std::uint8_t* index) {
    __shared__ float shared[kBlocks][kWidth];
    const int lane = static_cast<int>(threadIdx.x & 31U), warp = static_cast<int>(threadIdx.x >> 5);
    const int page = pages[blockIdx.x], head = static_cast<int>(blockIdx.y);
    const PageRecord record = page_record(index, page, head, heads);
    float sum[8]{}, square[8]{};
    for (int i = 0; i < kBlockKeys; ++i) {
        float x[8];
        Keys::load(keys, key_scales, page, head, heads, kBlockKeys * warp + i, x, shared[warp],
                   lane);
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            sum[r] += x[r];
            square[r] = fmaf(x[r], x[r], square[r]);
        }
    }
    float mean[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        mean[r] = sum[r] * (1.0F / kBlockKeys);
        shared[warp][32 * r + lane] = fmaxf(fmaf(-mean[r], sum[r], square[r]), 0.0F);
    }
    store_row(mean, record.codes + warp * kWidth, record.scales + warp, lane);
    __syncthreads();
    if (warp == 0) {
        float variance[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int d = 32 * r + lane;
            variance[r] = (shared[0][d] + shared[1][d] + shared[2][d] + shared[3][d]) *
                          (1.0F / kPagedKVPageSize);
        }
        store_row(variance, record.codes + kBlocks * kWidth, record.scales + kBlocks, lane);
    }
}

// ---- The choice ---------------------------------------------------------------------------------

struct Rows {
    const std::int32_t* tables;
    const std::int32_t* table_rows;
    const std::int32_t* positions;
    const std::int32_t* valid;
    int pages, width, recent, select;

    __device__ int live(int b) const {
        return valid == nullptr ? width : (valid[b] < width ? valid[b] : width);
    }
    __device__ const std::int32_t* table(int b) const {
        return tables + std::int64_t(table_rows[b]) * pages;
    }
    __device__ int page(int b) const {
        return positions[std::int64_t(b) * width] >> kPagedKVPageShift;
    }
    // The old pages of row b that compete, 0 when it keeps its table.
    __device__ int old(int b) const {
        if (live(b) <= 0) { return 0; }
        const int count = page(b) - recent;
        return count > select ? count : 0;
    }
};

// The live column of a row's choosing column i.
__device__ __forceinline__ int choosing_column(int i, int columns, int live) {
    if (live <= columns) { return i < live ? i : live - 1; }
    return i * (live - 1) / (columns - 1);
}

inline constexpr int kScoreWarps = 8;

// A warp estimates the log mass of one page for the queries of one KV head's group.
__global__ void kv_recall_estimate_kernel(const __nv_bfloat16* q, Rows rows,
                                          const std::uint8_t* index, int heads, int q_heads,
                                          int columns, float scale, float* estimates) {
    const int lane = static_cast<int>(threadIdx.x & 31U);
    const int page = static_cast<int>(blockIdx.x * kScoreWarps + (threadIdx.x >> 5));
    const int head = static_cast<int>(blockIdx.y), b = static_cast<int>(blockIdx.z);
    if (rows.old(b) == 0 || page >= rows.page(b)) { return; }
    const PageRecord record = page_record(index, rows.table(b)[page], head, heads);
    float x[kRows][8];
#pragma unroll
    for (int i = 0; i < kRows; ++i) {
        const uint2 raw = reinterpret_cast<const uint2*>(record.codes + i * kWidth)[lane];
        const auto* c   = reinterpret_cast<const std::int8_t*>(&raw);
        const float s   = record.scales[i] * (i < kBlocks ? scale : 0.5F * scale * scale);
#pragma unroll
        for (int j = 0; j < 8; ++j) { x[i][j] = static_cast<float>(c[j]) * s; }
    }
    const int group = q_heads / heads, live = rows.live(b);
    for (int at = 0; at < group * columns; ++at) {
        const int h = head * group + at / columns, i = at % columns;
        const std::int64_t source =
            (std::int64_t(b) * rows.width + choosing_column(i, columns, live)) * q_heads + h;
        const uint4 raw = reinterpret_cast<const uint4*>(q + source * kWidth)[lane];
        const auto* v   = reinterpret_cast<const __nv_bfloat16*>(&raw);
        float dot[kRows]{};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float value = __bfloat162float(v[j]);
#pragma unroll
            for (int k = 0; k < kBlocks; ++k) { dot[k] = fmaf(value, x[k][j], dot[k]); }
            dot[kBlocks] = fmaf(value * value, x[kBlocks][j], dot[kBlocks]);
        }
#pragma unroll
        for (float& value : dot) { value = warp_sum(value, 0xffffffffU); }
        if (lane == 0) {
            float top = dot[0];
#pragma unroll
            for (int k = 1; k < kBlocks; ++k) { top = fmaxf(top, dot[k]); }
            float mass = 0.0F;
#pragma unroll
            for (int k = 0; k < kBlocks; ++k) { mass += expf(dot[k] - top); }
            // log 16 is common to every page.
            estimates[(std::int64_t(b) * q_heads * columns + h * columns + i) * rows.pages + page] =
                top + dot[kBlocks] + logf(mass);
        }
    }
}

// A block sums one query's estimated mass over the row's pages.
__global__ void kv_recall_total_kernel(const float* estimates, Rows rows, int queries,
                                       float* totals) {
    __shared__ float shared[4];
    const int query = static_cast<int>(blockIdx.x), b = static_cast<int>(blockIdx.y);
    if (rows.old(b) == 0) { return; }
    const int pages = rows.page(b), warp = static_cast<int>(threadIdx.x >> 5);
    const float* e  = estimates + (std::int64_t(b) * queries + query) * rows.pages;
    float top       = -INFINITY;
    for (int p = static_cast<int>(threadIdx.x); p < pages; p += static_cast<int>(blockDim.x)) {
        top = fmaxf(top, e[p]);
    }
    top = warp_max(top, 0xffffffffU);
    if ((threadIdx.x & 31U) == 0) { shared[warp] = top; }
    __syncthreads();
    top = fmaxf(fmaxf(shared[0], shared[1]), fmaxf(shared[2], shared[3]));
    float mass = 0.0F;
    for (int p = static_cast<int>(threadIdx.x); p < pages; p += static_cast<int>(blockDim.x)) {
        mass += expf(e[p] - top);
    }
    mass = warp_sum(mass, 0xffffffffU);
    __syncthreads();
    if ((threadIdx.x & 31U) == 0) { shared[warp] = mass; }
    __syncthreads();
    if (threadIdx.x == 0) {
        totals[b * queries + query] =
            top + logf(shared[0] + shared[1] + shared[2] + shared[3]);
    }
}

// A thread scores one page: its largest share over the queries.
__global__ void kv_recall_score_kernel(const float* estimates, const float* totals, Rows rows,
                                       int queries, float* scores) {
    const int page = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int b    = static_cast<int>(blockIdx.y);
    if (page >= rows.old(b)) { return; }
    float best = -INFINITY;
    for (int query = 0; query < queries; ++query) {
        const std::int64_t at = std::int64_t(b) * queries + query;
        best = fmaxf(best, estimates[at * rows.pages + page] - totals[at]);
    }
    scores[std::int64_t(b) * rows.pages + page] = expf(best);
}

// The order of scores in [0, 1] as integers below 2^30; a NaN is the lowest.
__device__ __forceinline__ unsigned score_key(float score) {
    return score > 0.0F ? __float_as_uint(fminf(score, 1.0F)) : 0U;
}

inline constexpr int kSelectThreads = 256, kKeyBits = 30, kDigitBits = 10;

// The sum of counts[0 .. thread) for every thread, in place, by thread 0.
__device__ __forceinline__ void exclusive_sums(int (&counts)[kSelectThreads]) {
    __syncthreads();
    if (threadIdx.x == 0) {
        int sum = 0;
        for (int& count : counts) {
            const int own = count;
            count         = sum;
            sum += own;
        }
    }
    __syncthreads();
}

// One block per row: the select-th largest score by its digits, then the table and the positions.
__global__ void kv_recall_table_kernel(const float* scores, Rows rows, std::int32_t* out_tables,
                                       std::int32_t* out_rows, std::int32_t* out_positions) {
    __shared__ int digits[1 << kDigitBits];
    __shared__ int counts[kSelectThreads];
    __shared__ int state[2]; // the digits fixed so far, the pages still wanted among their equals
    const int b = static_cast<int>(blockIdx.x), thread = static_cast<int>(threadIdx.x);
    const int old             = rows.old(b);
    const std::int32_t* table = rows.table(b);
    std::int32_t* out         = out_tables + std::int64_t(b) * rows.pages;
    const std::int64_t first  = std::int64_t(b) * rows.width;
    const int moved           = old == 0 ? 0 : old - rows.select;
    if (old != 0) {
        const float* score = scores + std::int64_t(b) * rows.pages;
        if (thread == 0) {
            state[0] = 0;
            state[1] = rows.select;
        }
        for (int shift = kKeyBits - kDigitBits; shift >= 0; shift -= kDigitBits) {
            for (int i = thread; i < (1 << kDigitBits); i += kSelectThreads) { digits[i] = 0; }
            __syncthreads();
            const unsigned fixed = static_cast<unsigned>(state[0]);
            for (int p = thread; p < old; p += kSelectThreads) {
                const unsigned key = score_key(score[p]) >> shift;
                if ((key >> kDigitBits) == fixed) {
                    atomicAdd(&digits[key & ((1U << kDigitBits) - 1U)], 1);
                }
            }
            __syncthreads();
            if (thread == 0) {
                int wanted = state[1], digit = (1 << kDigitBits) - 1;
                while (digit > 0 && digits[digit] < wanted) { wanted -= digits[digit--]; }
                state[0] = static_cast<int>(fixed << kDigitBits) | digit;
                state[1] = wanted;
            }
            __syncthreads();
        }
        // Every thread takes a run of pages, so the chosen ones keep their order.
        const unsigned last = static_cast<unsigned>(state[0]);
        const int wanted = state[1], run = (old + kSelectThreads - 1) / kSelectThreads;
        const int begin = min(thread * run, old), end = min(begin + run, old);
        int above = 0, equal = 0;
        for (int p = begin; p < end; ++p) {
            const unsigned key = score_key(score[p]);
            above += key > last ? 1 : 0;
            equal += key == last ? 1 : 0;
        }
        counts[thread] = equal;
        exclusive_sums(counts);
        int ties       = max(min(wanted - counts[thread], equal), 0);
        __syncthreads();
        counts[thread] = above + ties;
        exclusive_sums(counts);
        int at = counts[thread];
        for (int p = begin; p < end; ++p) {
            const unsigned key = score_key(score[p]);
            const bool tie     = key == last && ties > 0;
            if (tie) { --ties; }
            if (key > last || tie) { out[at++] = table[p]; }
        }
    }
    // The row's other pages, moved up. Entries past them are never addressed.
    const int kept = old == 0 ? 0 : rows.select;
    for (int j = kept + thread; j < rows.pages; j += kSelectThreads) {
        out[j] = table[j + moved < rows.pages ? j + moved : j];
    }
    for (int c = thread; c < rows.width; c += kSelectThreads) {
        const int position       = rows.positions[first + c], delta = moved * kPagedKVPageSize;
        out_positions[first + c] = position >= delta ? position - delta : position;
    }
    if (thread == 0) { out_rows[b] = b; }
}

} // namespace ninfer::ops::kv_recall
