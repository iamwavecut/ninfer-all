// The two stages of Mistral 5 PP2's experimental verification head. The T2 projection is only a
// shortlist: exact rows are gathered from the original Matrix before the candidate entries are
// replaced. Keep the reduction and ordering here independent of the dense head's cuBLAS path.
#include "models/mistral5/verify_head.h"

#include "core/device_launch.h"
#include "ops/common/radix_select.cuh"
#include "ops/common/score_id_order.cuh"
#include "ops/common/warp.cuh"
#include "ops/hyper_connection/coded_bf16.cuh"
#include "ops/kv_cache/fp8_e4m3_row_codec.cuh"

#include <cuda_fp16.h>

#include <climits>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::models::mistral5::kernels {
namespace {

constexpr int kWarps = 8, kThreads = 32 * kWarps;
constexpr int kSelectThreads = 1024;

void require(bool condition, const char* message) {
    if (!condition) { throw std::invalid_argument(std::string("Mistral 5 fused verify: ") + message); }
}

__device__ __forceinline__ float2 bf16_pair(unsigned bits) {
    return {__uint_as_float(bits << 16), __uint_as_float(bits & 0xffff0000u)};
}

__device__ __forceinline__ unsigned pack_bf16(float a, float b) {
    const __nv_bfloat162 value = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const unsigned*>(&value);
}

// One warp owns one 128-value group. The scale is the represented FP16 absmax, so the codes and
// the projection use exactly the same scale after the FP16 rounding.
__global__ void __launch_bounds__(kThreads) quantize_kernel(const B* __restrict__ words, int rows,
                                                             int cols, std::uint8_t* __restrict__ codes,
                                                             std::uint16_t* __restrict__ scales) {
    const int warp = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
    const int groups = cols / 128;
    const int group  = static_cast<int>(blockIdx.x) * kWarps + warp;
    if (group >= rows * groups) { return; }
    const int row = group / groups, at = group % groups;
    const int k = at * 128 + lane * 4;
    const uint2 packed = *reinterpret_cast<const uint2*>(words + std::int64_t(row) * cols + k);
    const float2 a = bf16_pair(packed.x), b = bf16_pair(packed.y);
    const float values[4] = {a.x, a.y, b.x, b.y};
    float most = 0.0F;
#pragma unroll
    for (float value : values) { most = fmaxf(most, fabsf(value)); }
    most = ops::warp_max(most);
    const float bounded = fminf(most, 65504.0F);
    const __half scale  = __float2half_rn(bounded);
    const float represented = __half2float(scale);
    if (lane == 0) {
        scales[std::int64_t(row) * groups + at] = *reinterpret_cast<const std::uint16_t*>(&scale);
    }
    std::uint8_t code = 0;
    const float threshold = represented * 0.5F;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float value = values[j];
        const bool keep   = represented != 0.0F && value != 0.0F && fabsf(value) >= threshold;
        const std::uint8_t field = keep ? (value < 0.0F ? 3u : 1u) : 0u;
        code |= field << (2 * j);
    }
    codes[std::int64_t(row) * (cols / 4) + at * 32 + lane] = code;
}

// One warp owns one (vocabulary row, logits column). Each lane reads four codes and four hidden
// values; the group scale is folded once, then the warp reduces the partial sums.
__global__ void __launch_bounds__(kThreads) approximate_kernel(
    const std::uint8_t* __restrict__ codes, const std::uint16_t* __restrict__ scales,
    const B* __restrict__ hidden, int rows, int cols, B* __restrict__ logits) {
    const int warp = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
    const int row  = static_cast<int>(blockIdx.x) * kWarps + warp;
    if (row >= rows) { return; }
    const int column = static_cast<int>(blockIdx.y);
    const int groups = cols / 128;
    float sum = 0.0F;
    for (int at = 0; at < groups; ++at) {
        const int k = at * 128 + lane * 4;
        const std::uint8_t packed =
            codes[std::int64_t(row) * (cols / 4) + at * 32 + lane];
        const std::uint16_t scale_bits = scales[std::int64_t(row) * groups + at];
        const float scale = __half2float(__ushort_as_half(scale_bits));
        const uint2 input = *reinterpret_cast<const uint2*>(hidden + std::int64_t(column) * cols + k);
        const float2 a = bf16_pair(input.x), b = bf16_pair(input.y);
        const float values[4] = {a.x, a.y, b.x, b.y};
        float partial = 0.0F;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const std::uint8_t field = (packed >> (2 * j)) & 3u;
            const float selected = (field & 1u) ? values[j] : 0.0F;
            partial += (field & 2u) ? -selected : selected;
        }
        sum = fmaf(partial, scale, sum);
    }
    sum = ops::warp_sum(sum);
    if (lane == 0) {
        logits[std::int64_t(column) * rows + row] = __float2bfloat16_rn(sum);
    }
}

struct ApproximateKey {
    const B* row;
    __device__ unsigned operator()(int i, bool& valid) const {
        const float value = __bfloat162float(row[i]);
        valid             = value == value; // NaN does not participate
        return valid ? ops::ordered_score_bits(value) : 0u;
    }
};

__device__ __forceinline__ int warp_count(int value) { return ops::warp_sum(value); }

// The block-wide radix selection is shared with the other models' exact top-k selectors. Compaction
// emits indices in increasing order; the small final sort below restores score order and id ties.
template <typename KeyAt, typename Emit>
__device__ int select_largest(KeyAt key_at, int n, int k, ops::RadixSelectStorage& storage,
                              Emit emit) {
    __shared__ int count_shared;
    if (threadIdx.x == 0) { count_shared = 0; }
    __syncthreads();
    int count = 0;
    for (int i = threadIdx.x; i < n; i += kSelectThreads) {
        bool valid = false;
        (void)key_at(i, valid);
        count += valid ? 1 : 0;
    }
    count = warp_count(count);
    if ((threadIdx.x & 31) == 0) { atomicAdd(&count_shared, count); }
    __syncthreads();
    unsigned threshold = 0;
    int equal          = 0;
    if (count_shared > k) {
        ops::radix_select_threshold<kSelectThreads>(key_at, n, k, storage, threshold, equal);
    }
    return ops::radix_select_compact<kSelectThreads>(key_at, n, threshold, equal, storage, emit);
}

__global__ void __launch_bounds__(kSelectThreads) select_kernel(const B* __restrict__ logits,
                                                                 int rows, int columns,
                                                                 std::int32_t* __restrict__ ids) {
    const int column = static_cast<int>(blockIdx.x);
    const B* row     = logits + std::int64_t(column) * rows;
    std::int32_t* own = ids + std::int64_t(column) * fused_verify_candidates;
    __shared__ ops::RadixSelectStorage storage;
    const ApproximateKey key{row};
    const int written = select_largest(
        key, rows, fused_verify_candidates, storage, [own](int i, int at) { own[at] = i; });
    __syncthreads();
    if (threadIdx.x != 0) { return; }
    const auto better = [row](int lhs, int rhs) {
        const float a = __bfloat162float(row[lhs]), b = __bfloat162float(row[rhs]);
        return a > b || (a == b && lhs < rhs);
    };
    for (int i = 1; i < written; ++i) {
        const int id = own[i];
        int j        = i;
        while (j > 0 && better(id, own[j - 1])) {
            own[j] = own[j - 1];
            --j;
        }
        own[j] = id;
    }
    for (int i = written; i < fused_verify_candidates; ++i) { own[i] = -1; }
}

// Gather arbitrary candidate rows into plain BF16 rows. C12 uses its independent four-value
// decoder; MXFP8 uses the same integer expansion and E8M0 scale as projection.cu.
__global__ void gather_kernel(const Matrix exact, int rows, int cols, int columns,
                              const std::int32_t* __restrict__ ids, B* __restrict__ out) {
    const std::int64_t groups = std::int64_t(cols) / 8;
    const std::int64_t items  = std::int64_t(columns) * fused_verify_candidates * groups;
    const std::int64_t item   = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (item >= items) { return; }
    const int column = static_cast<int>(item / (fused_verify_candidates * groups));
    const int rest   = static_cast<int>(item % (fused_verify_candidates * groups));
    const int candidate = rest / groups, at = (rest % groups) * 8;
    const int id = ids[std::int64_t(column) * fused_verify_candidates + candidate];
    uint4* destination = reinterpret_cast<uint4*>(out) + item;
    if (id < 0 || id >= rows) {
        *destination = make_uint4(0, 0, 0, 0);
        return;
    }
    const std::int64_t row_bytes = exact.coded ? std::int64_t(cols / 256) * 400
                                : exact.scales ? std::int64_t(cols)
                                               : std::int64_t(cols) * 2;
    const auto* row = static_cast<const std::uint8_t*>(exact.data) + std::int64_t(id) * row_bytes;
    if (!exact.coded && !exact.scales) {
        // at counts BF16 elements, while row is a byte pointer. Advancing by at bytes
        // would make every other uint4 load misaligned and read the wrong row elements.
        const auto* plain = static_cast<const B*>(exact.data) + std::int64_t(id) * cols;
        *destination = *reinterpret_cast<const uint4*>(plain + at);
        return;
    }
    if (exact.coded) {
        float low[4], high[4];
        ops::detail::coded_four<256>(row, at, low);
        ops::detail::coded_four<256>(row, at + 4, high);
        const unsigned words[4] = {pack_bf16(low[0], low[1]), pack_bf16(low[2], low[3]),
                                   pack_bf16(high[0], high[1]), pack_bf16(high[2], high[3])};
        *destination = make_uint4(words[0], words[1], words[2], words[3]);
        return;
    }
    const uint2 codes = *reinterpret_cast<const uint2*>(row + at);
    const std::uint8_t exponent = static_cast<const std::uint8_t*>(exact.scales)
                                      [std::int64_t(id) * (cols / 32) + at / 32];
    const float scale = __uint_as_float((unsigned(exponent) + 8u) << 23);
    unsigned words[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned word = j < 2 ? codes.x : codes.y;
        const float2 value = __half22float2(
            ops::kv_cache_fp8_code2_to_half2_x2m8(word >> (16 * (j & 1))));
        words[j] = pack_bf16(value.x * scale, value.y * scale);
    }
    *destination = make_uint4(words[0], words[1], words[2], words[3]);
}

__global__ void scatter_kernel(const std::int32_t* __restrict__ ids,
                               const B* __restrict__ scores, int rows, int columns,
                               B* __restrict__ logits) {
    const std::int64_t item = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t items = std::int64_t(columns) * fused_verify_candidates;
    if (item >= items) { return; }
    const int column = static_cast<int>(item / fused_verify_candidates);
    const int id     = ids[item];
    if (id >= 0 && id < rows) { logits[std::int64_t(column) * rows + id] = scores[item]; }
}

} // namespace

void quantize_t2(const B* words, int rows, int cols, std::uint8_t* codes,
                 std::uint16_t* scales, cudaStream_t stream) {
    require(words && codes && scales && rows > 0 && cols > 0 && cols % 128 == 0,
            "invalid T2 quantization shape");
    const std::int64_t groups = std::int64_t(rows) * (cols / 128);
    const unsigned blocks     = static_cast<unsigned>((groups + kWarps - 1) / kWarps);
    quantize_kernel<<<blocks, kThreads, 0, stream>>>(words, rows, cols, codes, scales);
    CUDA_CHECK(cudaGetLastError());
}

void select_verify_candidates(const B* logits, int rows, int columns, std::int32_t* ids,
                              cudaStream_t stream) {
    require(logits && ids && rows > 0 && columns > 0, "invalid candidate selection shape");
    select_kernel<<<static_cast<unsigned>(columns), kSelectThreads, 0, stream>>>(logits, rows,
                                                                                  columns, ids);
    CUDA_CHECK(cudaGetLastError());
}

void fused_verify(const Matrix& exact, int rows, int cols, const B* hidden, int columns,
                  const FusedVerifyWorkspace& work, B* logits, cudaStream_t stream) {
    require(exact.data && hidden && logits && work.codes && work.scales && work.exact_rows &&
                work.candidate_ids && work.candidate_scores,
            "missing head or workspace plane");
    require(rows > 0 && cols > 0 && cols % 256 == 0 && cols % 128 == 0 &&
                exact.values == std::int64_t(rows) * cols,
            "invalid exact head geometry");
    require(!(exact.coded && exact.scales), "head cannot be both C12 and MXFP8");
    require(!exact.coded || cols % 256 == 0, "C12 head requires 256-value blocks");
    require(!exact.scales || cols % 32 == 0, "MXFP8 head requires 32-value groups");
    require(columns > 0 && columns <= work.capacity, "verification column capacity exceeded");

    const dim3 approximate_grid((rows + kWarps - 1) / kWarps, static_cast<unsigned>(columns));
    approximate_kernel<<<approximate_grid, kThreads, 0, stream>>>(
        work.codes, work.scales, hidden, rows, cols, logits);
    CUDA_CHECK(cudaGetLastError());
    select_verify_candidates(logits, rows, columns, work.candidate_ids, stream);

    const std::int64_t items = std::int64_t(columns) * fused_verify_candidates * (cols / 8);
    gather_kernel<<<static_cast<unsigned>((items + kThreads - 1) / kThreads), kThreads, 0, stream>>>(
        exact, rows, cols, columns, work.candidate_ids, work.exact_rows);
    CUDA_CHECK(cudaGetLastError());

    for (int column = 0; column < columns; ++column) {
        const Matrix gathered{work.exact_rows + std::int64_t(column) * fused_verify_candidates * cols,
                              false, std::int64_t(fused_verify_candidates) * cols, nullptr};
        const Projection part{gathered, work.candidate_scores + column * fused_verify_candidates,
                              fused_verify_candidates, false};
        project(&part, 1, hidden + std::int64_t(column) * cols, cols, 1, stream);
    }
    scatter_kernel<<<static_cast<unsigned>((std::int64_t(columns) * fused_verify_candidates +
                                            kThreads - 1) /
                                           kThreads),
                     kThreads, 0, stream>>>(work.candidate_ids, work.candidate_scores, rows, columns, logits);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::models::mistral5::kernels
