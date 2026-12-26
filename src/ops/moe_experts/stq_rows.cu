// ninfer::ops - routed-expert products over OrbitQuant's STQ rows (contract in
// ops/moe_experts/stq_rows.h): two kernels on CUDA cores for any card, one on tensor cores for sm_75
// and newer. The decoder of a tile is OrbitQuant's (orbitquant/stq_tile.cuh).
#include "ops/moe_experts/stq_rows.h"

#include "core/device_launch.h"
#include "core/pdl_arch.cuh"
#include "ops/common/device_route_lookup.h"
#include "ops/common/device_tier.h"
#include "ops/common/pre_sm80.cuh"
#include "ops/linear/stq/orbit_linear.h"

#include <orbitquant/stq.h>
#include <orbitquant/stq_tile.cuh>

#include <algorithm>
#include <functional>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <vector>

namespace ninfer::ops {
namespace {

namespace orbit = orbitquant::stq;

constexpr int kTile = orbit::kTile, kWarps = 8, kThreads = kWarps * 32;
constexpr int kMmaPairs = 64, kMmaTileList = 2; // MoeRouting's list of 64-pair column tiles
constexpr int kOctets = kMmaPairs / 8, kChunkTiles = 4;

// kBits is a width as the library names it (stq_width), or 0 for experts of several ones.
constexpr int kWidths            = 7;
constexpr QType kFormat[kWidths] = {
    QType::STQ1_5_ROW_BF16, QType::STQ1_75_ROW_BF16, QType::STQ2_ROW_BF16, QType::STQ2_5_ROW_BF16,
    QType::STQ3_ROW_BF16,   QType::STQ4_ROW_BF16,    QType::STQ5_ROW_BF16};

// The place in kFormat of a width.
__host__ __device__ constexpr int width_index(int bits) {
    return bits == 24   ? 0
           : bits == 28 ? 1
           : bits == 2  ? 2
           : bits == 40 ? 3
           : bits == 3  ? 4
           : bits == 4  ? 5
                        : 6;
}

// The rows of the pairs of a layer's experts, or, where `tiles` is null, of one matrix, "expert" 0,
// whose pairs are the columns in their order.
struct Call {
    const void* const* tiles;
    const void* const* norms;
    const std::uint32_t* codes; // [columns][k / 4]
    const float* scales;
    const std::int32_t* bounds;
    const std::int32_t* sorted;
    float* out;
    const std::uint8_t* widths; // of each expert, where they differ
    float factors[kWidths];     // of kFormat's formats
    int rows, k, x_div;
    const void* matrix;       // the one matrix's tiles
    const void* matrix_norms; // and norms
    int columns;              // and pairs
    bool bf16;                // whether out holds BF16

    __device__ __forceinline__ const std::uint32_t* tiles_of(int e) const {
        return static_cast<const std::uint32_t*>(tiles != nullptr ? tiles[e] : matrix);
    }

    __device__ __forceinline__ const __nv_bfloat16* norms_of(int e) const {
        return static_cast<const __nv_bfloat16*>(tiles != nullptr ? norms[e] : matrix_norms);
    }

    __device__ __forceinline__ int begin_of(int e) const {
        return tiles != nullptr ? bounds[e] : 0;
    }

    __device__ __forceinline__ int end_of(int e) const {
        return tiles != nullptr ? bounds[e + 1] : columns;
    }

    __device__ __forceinline__ int pair(int g) const { return tiles != nullptr ? sorted[g] : g; }

    // Row `row` of pair `pair` from its integer sum, as OrbitQuant's own product scales it.
    __device__ __forceinline__ void store(int pair, int row, float norm, int sum,
                                          float factor) const {
        const float scaled = __fmul_rn(__fmul_rn(float(sum), scales[pair / x_div]), norm);
        const float value  = __fmul_rn(scaled, factor);
        const auto at      = std::int64_t(pair) * rows + row;
        if (bf16) {
            reinterpret_cast<__nv_bfloat16*>(out)[at] = __float2bfloat16(value);
        } else {
            out[at] = value;
        }
    }
};

// Block (16 rows, active slot): the expert's pairs four at a time, each warp every eighth tile of
// the rows. A lane decodes the weights of outputs lane / 4 and lane / 4 + 8 for the inputs
// i, i + 1, i + 8 and i + 9 of a tile, i = 2 (lane % 4).
constexpr int kPairs = 4;
using Partial        = int[kWarps][kPairs][kTile];

// How few_pairs decodes a tile. OrbitQuant's WarpWindow adds the halves of the hashes on tensor
// cores, its LaneWindow lets every lane decode on its own. From sm_80 on the lanes are the faster
// ones except at 4 bits: an RTX 4090 takes 6 to 14 % less time at 4 to 64 tokens (2 % at 2 bits).
// Turing is faster with its tensor cores; older cards have none and decode by lane either way.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
template <int kBits>
using FewPairsWindow = orbit::cuda::WarpWindow<kBits>;
#else
template <int kBits>
using FewPairsWindow = std::conditional_t<kBits == 4, orbit::cuda::WarpWindow<kBits>,
                                          orbit::cuda::LaneWindow<kBits>>;
#endif

template <int kBits>
__device__ __forceinline__ void few_pairs(const Call& c, int e, Partial& partial) {
    constexpr int kWords = orbit::format(kBits).tile_words(), kIndex = width_index(kBits);
    const float factor = c.factors[kIndex];
    const int begin = c.begin_of(e), end = c.end_of(e);
    const int thread = int(threadIdx.x), lane = thread % 32, warp = thread / 32, column = lane % 4;
    const int band = int(blockIdx.x), columns = c.k / kTile;
    const auto* tiles = c.tiles_of(e) + std::int64_t(band) * columns * kWords;
    const auto* norms = c.norms_of(e) + band * kTile;
    const FewPairsWindow<kBits> window(lane); // the lanes of a warp decode one tile
    const std::uint32_t halves = column % 2 ? 0x7632U : 0x5410U;
    for (int g = begin; g < end; g += kPairs) {
        const int n = min(kPairs, end - g);
        int at[kPairs]; // of a pair's input, in words
        int sums[kPairs][2];
#pragma unroll
        for (int p = 0; p < kPairs; ++p) {
            at[p]      = p < n ? c.pair(g + p) / c.x_div * (c.k / 4) + column / 2 : 0;
            sums[p][0] = sums[p][1] = 0;
        }
        for (int t = warp; t < columns; t += kWarps) {
            const uint2 w = window.codes(tiles + t * kWords);
#pragma unroll
            for (int p = 0; p < kPairs; ++p) {
                if (p >= n) { break; }
                const std::uint32_t* x = c.codes + at[p] + 4 * t;
                const int inputs       = int(__byte_perm(x[0], x[2], halves));
                sums[p][0] = orbit::cuda::dot4(inputs, int(w.x), sums[p][0]);
                sums[p][1] = orbit::cuda::dot4(inputs, int(w.y), sums[p][1]);
            }
        }
        __syncthreads(); // the previous group's sums have been read
#pragma unroll
        for (int p = 0; p < kPairs; ++p) {
            if (p >= n) { break; }
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                int sum = sums[p][half];
                sum += __shfl_xor_sync(0xFFFFFFFFU, sum, 1);
                sum += __shfl_xor_sync(0xFFFFFFFFU, sum, 2);
                if (column == 0) { partial[warp][p][lane / 4 + 8 * half] = sum; }
            }
        }
        __syncthreads();
        for (int i = thread; i < n * kTile; i += kThreads) {
            const int p = i / kTile, row = i % kTile;
            int sum = 0;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) { sum += partial[w][p][row]; }
            c.store(c.pair(g + p), band * kTile + row, __bfloat162float(norms[row]), sum, factor);
        }
    }
}

// Runs BODY for the call's width, or for expert e's own one where they differ (kBits == 0).
#define NINFER_STQ_WIDTH(BODY, ...)                                                                \
    if constexpr (kBits != 0) {                                                                    \
        BODY<kBits>(__VA_ARGS__);                                                                  \
    } else {                                                                                       \
        switch (c.widths[e]) {                                                                     \
        case 24:                                                                                   \
            BODY<24>(__VA_ARGS__);                                                                 \
            break;                                                                                 \
        case 28:                                                                                   \
            BODY<28>(__VA_ARGS__);                                                                 \
            break;                                                                                 \
        case 40:                                                                                   \
            BODY<40>(__VA_ARGS__);                                                                 \
            break;                                                                                 \
        case 3:                                                                                    \
            BODY<3>(__VA_ARGS__);                                                                  \
            break;                                                                                 \
        case 4:                                                                                    \
            BODY<4>(__VA_ARGS__);                                                                  \
            break;                                                                                 \
        case 5:                                                                                    \
            BODY<5>(__VA_ARGS__);                                                                  \
            break;                                                                                 \
        default:                                                                                   \
            BODY<2>(__VA_ARGS__);                                                                  \
            break;                                                                                 \
        }                                                                                          \
    }

template <int kBits>
__global__ void __launch_bounds__(kThreads)
    stq_rows_kernel(Call c, const std::int32_t* __restrict__ active,
                    const std::int32_t* __restrict__ active_count) {
    ninfer::pdl::arch_enter();
    if (active_count != nullptr && int(blockIdx.y) >= *active_count) { return; }
    __shared__ Partial partial;
    const int e = active != nullptr ? active[blockIdx.y] : 0;
    NINFER_STQ_WIDTH(few_pairs, c, e, partial)
}

// The inputs of up to 64 pairs of one expert, sorted[g .. g + n), on their way through shared memory
// 64 values at a time: each thread brings one tile of a chunk for one pair. xs[pair][q] holds the
// inputs i, i + 1, i + 8 and i + 9 of the chunk's four tiles, i = 2 q: what lane % 4 == q reads.
struct ExpertInput {
    const uint4* from = nullptr;
    int row, tile, tiles;

    __device__ __forceinline__ ExpertInput(const Call& c, int g, int n, int thread)
        : row(thread / 4), tile(thread % 4), tiles(c.k / kTile) {
        if (row < n) {
            from = reinterpret_cast<const uint4*>(
                       c.codes + std::int64_t(c.pair(g + row) / c.x_div) * (c.k / 4)) +
                   tile;
        }
    }

    __device__ __forceinline__ uint4 fetch(int chunk) const {
        const int at = chunk * kChunkTiles;
        return from != nullptr && at + tile < tiles ? from[at] : make_uint4(0, 0, 0, 0);
    }

    __device__ __forceinline__ void place(uint4 (&xs)[kMmaPairs][4], const uint4& v) const {
        auto* to = reinterpret_cast<std::uint32_t*>(&xs[row][0]) + tile;
        to[0]    = __byte_perm(v.x, v.z, 0x5410);
        to[4]    = __byte_perm(v.x, v.z, 0x7632);
        to[8]    = __byte_perm(v.y, v.w, 0x5410);
        to[12]   = __byte_perm(v.y, v.w, 0x7632);
    }
};

// Block (128 rows, listed column tile): warp w computes rows [16 w, 16 w + 16) of the block for up
// to 64 pairs of one expert, eight a tensor core product, and decodes the rows' tiles itself.
using Inputs = uint4[2][kMmaPairs][4];

template <int kBits>
__device__ __forceinline__ void tensor_core_rows(const Call& c, int e, int tile_of_pairs,
                                                 Inputs& xs) {
#if defined(NINFER_SM75_FORMS) // Pascal and Volta run the other kernels
    constexpr int kWords = orbit::format(kBits).tile_words(), kIndex = width_index(kBits);
    const float factor = c.factors[kIndex];
    const int g        = c.begin_of(e) + tile_of_pairs * kMmaPairs;
    const int n        = min(kMmaPairs, c.end_of(e) - g);
    const int thread = int(threadIdx.x), lane = thread % 32, warp = thread / 32;
    const int band = int(blockIdx.x) * kWarps + warp, columns = c.k / kTile;
    const int chunks    = (columns + kChunkTiles - 1) / kChunkTiles;
    const bool computes = band * kTile < c.rows;
    const auto* tiles   = c.tiles_of(e) + std::int64_t(band) * columns * kWords;
    const ExpertInput input(c, g, n, thread);
    const orbit::cuda::WarpWindow<kBits> window(lane); // the lanes of a warp decode one tile
    const int octets = (n + 7) / 8;
    int sums[kOctets][4];
#pragma unroll
    for (int i = 0; i < 4 * kOctets; ++i) { sums[i / 4][i % 4] = 0; }
    input.place(xs[0], input.fetch(0));
    __syncthreads();
    for (int chunk = 0; chunk < chunks; ++chunk) {
        const uint4 next = input.fetch(chunk + 1);
        if (computes) {
            uint2 w[kChunkTiles];
#pragma unroll
            for (int i = 0; i < kChunkTiles; ++i) {
                const int t = chunk * kChunkTiles + i;
                w[i] = t < columns ? window.codes(tiles + t * kWords) : make_uint2(0, 0);
            }
#pragma unroll
            for (int o = 0; o < kOctets; ++o) {
                if (o >= octets) { break; }
                const uint4 v = xs[chunk % 2][8 * o + lane / 4][lane % 4];
                orbit::cuda::multiply_tiles(sums[o], w[0], w[1], v.x, v.y);
                orbit::cuda::multiply_tiles(sums[o], w[2], w[3], v.z, v.w);
            }
        }
        input.place(xs[(chunk + 1) % 2], next);
        __syncthreads();
    }
    if (!computes) { return; }
    // Value i of an octet: output lane / 4 + 8 (i / 2) for its pair 2 (lane % 4) + i % 2.
    const auto* norms   = c.norms_of(e) + band * kTile + lane / 4;
    const float norm[2] = {__bfloat162float(norms[0]), __bfloat162float(norms[8])};
#pragma unroll
    for (int o = 0; o < kOctets; ++o) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int p = 8 * o + lane % 4 * 2 + i % 2;
            if (p < n) {
                c.store(c.pair(g + p), band * kTile + lane / 4 + i / 2 * 8, norm[i / 2], sums[o][i],
                        factor);
            }
        }
    }
#endif
}

template <int kBits>
__global__ void __launch_bounds__(kThreads)
    stq_rows_mma_kernel(Call c, const std::int32_t* __restrict__ listed,
                        const std::int32_t* __restrict__ listed_count) {
    ninfer::pdl::arch_enter();
    if (listed_count != nullptr && int(blockIdx.y) >= *listed_count) { return; }
    __shared__ Inputs xs;
    const int e    = listed != nullptr ? listed[blockIdx.y] & 0xFFFF : 0;
    const int tile = listed != nullptr ? listed[blockIdx.y] >> 16 : int(blockIdx.y);
    NINFER_STQ_WIDTH(tensor_core_rows, c, e, tile, xs)
}

// Block (32 rows, listed column tile) on CUDA cores: two bands of 16 rows for up to 64 pairs of one
// expert. The eight warps decode the bands' eight tiles of 64 inputs once into shared memory; then
// warp 4 b + q multiplies band b's by the inputs of pairs [16 q, 16 q + 16).
constexpr int kBands = 2;
using BandCodes      = uint2[2][kBands][32][kChunkTiles];

template <int kBits>
__device__ __forceinline__ void shared_rows(const Call& c, int e, int tile_of_pairs, Inputs& xs,
                                            BandCodes& codes) {
    constexpr int kWords = orbit::format(kBits).tile_words(), kIndex = width_index(kBits);
    constexpr int kWarpPairs = kMmaPairs * kBands / kWarps;
    const float factor       = c.factors[kIndex];
    const int g              = c.begin_of(e) + tile_of_pairs * kMmaPairs;
    const int n              = min(kMmaPairs, c.end_of(e) - g);
    const int thread = int(threadIdx.x), lane = thread % 32, warp = thread / 32;
    const int columns = c.k / kTile, chunks = (columns + kChunkTiles - 1) / kChunkTiles;
    const ExpertInput input(c, g, n, thread);
    const int decoded = int(blockIdx.x) * kBands + warp / kChunkTiles, tile = warp % kChunkTiles;
    const auto* tiles = c.tiles_of(e) + (std::int64_t(decoded) * columns + tile) * kWords;
    const orbit::cuda::WarpWindow<kBits> window(lane); // the lanes of a warp decode one tile
    const auto fill = [&](int chunk) {
        if (chunk >= chunks) { return; }
        input.place(xs[chunk % 2], input.fetch(chunk));
        const int t = chunk * kChunkTiles + tile;
        codes[chunk % 2][warp / kChunkTiles][lane][tile] =
            t < columns && decoded * kTile < c.rows
                ? window.codes(tiles + chunk * kChunkTiles * kWords)
                : make_uint2(0, 0);
    };
    const int half = warp / (kWarps / kBands), first = warp % (kWarps / kBands) * kWarpPairs;
    int sums[kWarpPairs][2];
#pragma unroll
    for (int p = 0; p < kWarpPairs; ++p) { sums[p][0] = sums[p][1] = 0; }
    fill(0);
    __syncthreads();
    for (int chunk = 0; chunk < chunks; ++chunk) {
        fill(chunk + 1);
        const auto* w  = reinterpret_cast<const uint4*>(codes[chunk % 2][half][lane]);
        const uint4 w0 = w[0], w1 = w[1];
#pragma unroll
        for (int p = 0; p < kWarpPairs; ++p) {
            if (first + p >= n) { break; }
            const uint4 v = xs[chunk % 2][first + p][lane % 4];
            using orbit::cuda::dot4;
            sums[p][0] = dot4(int(v.x), int(w0.x), dot4(int(v.y), int(w0.z), sums[p][0]));
            sums[p][1] = dot4(int(v.x), int(w0.y), dot4(int(v.y), int(w0.w), sums[p][1]));
            sums[p][0] = dot4(int(v.z), int(w1.x), dot4(int(v.w), int(w1.z), sums[p][0]));
            sums[p][1] = dot4(int(v.z), int(w1.y), dot4(int(v.w), int(w1.w), sums[p][1]));
        }
        __syncthreads();
    }
    const int band = int(blockIdx.x) * kBands + half;
    if (band * kTile >= c.rows) { return; }
    const auto* norms   = c.norms_of(e) + band * kTile + lane / 4;
    const float norm[2] = {__bfloat162float(norms[0]), __bfloat162float(norms[8])};
#pragma unroll
    for (int p = 0; p < kWarpPairs; ++p) {
        if (first + p >= n) { break; }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            int sum = sums[p][i];
            sum += __shfl_xor_sync(0xFFFFFFFFU, sum, 1);
            sum += __shfl_xor_sync(0xFFFFFFFFU, sum, 2);
            if (lane % 4 == 0) {
                c.store(c.pair(g + first + p), band * kTile + lane / 4 + 8 * i, norm[i], sum,
                        factor);
            }
        }
    }
}

template <int kBits>
__global__ void __launch_bounds__(kThreads)
    stq_rows_wide_kernel(Call c, const std::int32_t* __restrict__ listed,
                         const std::int32_t* __restrict__ listed_count) {
    ninfer::pdl::arch_enter();
    if (listed_count != nullptr && int(blockIdx.y) >= *listed_count) { return; }
    __shared__ Inputs xs;
    __shared__ __align__(16) BandCodes codes; // read as uint4
    const int e    = listed != nullptr ? listed[blockIdx.y] & 0xFFFF : 0;
    const int tile = listed != nullptr ? listed[blockIdx.y] >> 16 : int(blockIdx.y);
    NINFER_STQ_WIDTH(shared_rows, c, e, tile, xs, codes)
}
#undef NINFER_STQ_WIDTH

unsigned blocks_for(std::int64_t n, int each) { return static_cast<unsigned>((n + each - 1) / each); }

bool tensor_cores() {
    const DeviceTier tier = current_device_tier();
    return tier == DeviceTier::Turing || tier == DeviceTier::Ampere || tier == DeviceTier::Blackwell;
}

template <int kBits>
void launch(const Call& c, const gguf::MoeRouting& routing, int max_active, int pairs,
            cudaStream_t stream) {
    const StqRowsRoute route = stq_rows_route(pairs);
    if (route == StqRowsRoute::Simt) {
        pdl::launch_arch(dim3(unsigned(c.rows / kTile), unsigned(max_active)), kThreads, 0, stream,
                         stq_rows_kernel<kBits>, c, routing.active, routing.active_count);
        return;
    }
    const bool mma     = route == StqRowsRoute::Mma;
    const auto* listed = routing.tiles + std::int64_t(kMmaTileList) * routing.tile_capacity;
    const auto* count  = routing.tile_count + kMmaTileList;
    const int most     = std::min(max_active + pairs / kMmaPairs, routing.tile_capacity);
    pdl::launch_arch(dim3(blocks_for(c.rows, (mma ? kWarps : 2) * kTile), unsigned(most)), kThreads,
                     0, stream, mma ? stq_rows_mma_kernel<kBits> : stq_rows_wide_kernel<kBits>, c,
                     listed, count);
}

// The rows of one matrix: every block of 64 columns is full but the last.
template <int kBits>
void launch_matrix(const Call& c, cudaStream_t stream) {
    if (c.columns <= kStqMatrixSimtColumns) {
        pdl::launch_arch(dim3(unsigned(c.rows / kTile)), kThreads, 0, stream,
                         stq_rows_kernel<kBits>, c, nullptr, nullptr);
        return;
    }
    const bool mma = tensor_cores();
    pdl::launch_arch(
        dim3(blocks_for(c.rows, (mma ? kWarps : 2) * kTile), blocks_for(c.columns, kMmaPairs)),
        kThreads, 0, stream, mma ? stq_rows_mma_kernel<kBits> : stq_rows_wide_kernel<kBits>, c,
        nullptr, nullptr);
}

} // namespace

StqRowsRoute stq_rows_route(int pairs) {
    const bool cores              = tensor_cores();
    const std::string_view routed = device_route_schedule("moe_stq_rows", pairs);
    if (routed == "simt") { return StqRowsRoute::Simt; }
    if (routed == "wide") { return StqRowsRoute::Wide; }
    if (routed == "mma" && cores) { return StqRowsRoute::Mma; }
    if (pairs < (cores ? kStqRowsMmaPairs : kStqRowsWidePairs)) { return StqRowsRoute::Simt; }
    return cores ? StqRowsRoute::Mma : StqRowsRoute::Wide;
}

namespace {

constexpr std::size_t aligned(std::size_t bytes) { return (bytes + 255) / 256 * 256; }

} // namespace

float stq_expert_factor(QType format, int k, const RpbhInput& basis) {
    return detail::orbit_factor(format, k, basis.code_scale);
}

std::size_t stq_expert_input_bytes(int columns, int k, const RpbhInput& basis) {
    const auto values = std::size_t(columns) * std::size_t(k);
    return aligned(values) + aligned(std::size_t(columns) * sizeof(float)) +
           (basis.rounds > 1 ? aligned(values * sizeof(__nv_bfloat16)) : 0);
}

StqExpertInput stq_expert_input(const __nv_bfloat16* x, int columns, int k, const RpbhInput& basis,
                                void* workspace, cudaStream_t stream) {
    auto* codes  = static_cast<std::int8_t*>(workspace);
    auto* scales = reinterpret_cast<float*>(codes + aligned(std::size_t(columns) * std::size_t(k)));
    auto* rotated =
        reinterpret_cast<std::byte*>(scales) + aligned(std::size_t(columns) * sizeof(float));
    detail::orbit_quantize(x, basis, k, columns, basis.rounds > 1 ? rotated : nullptr, codes,
                           scales, stream);
    return {codes, scales};
}

StqExpertWidths::StqExpertWidths(std::span<const QType> formats) {
    if (formats.empty() || !std::ranges::all_of(formats, is_stq)) {
        throw std::invalid_argument("STQ experts: every expert needs an STQ format");
    }
    if (std::ranges::adjacent_find(formats, std::ranges::not_equal_to{}) == formats.end()) {
        width_ = stq_width(formats.front());
        return;
    }
    std::vector<std::uint8_t> widths;
    for (const QType format : formats) { widths.push_back(std::uint8_t(stq_width(format))); }
    table_ = DeviceBuffer(widths.size());
    table_.copy_from_host(widths.data(), widths.size());
}

void stq_expert_rows(const StqExpertBank& bank, int rows, int k, const RpbhInput& basis,
                     const gguf::MoeRouting& routing, int max_active, int pairs,
                     const StqExpertInput& x, int x_div, float* out, cudaStream_t stream) {
    if (rows <= 0 || rows % kTile != 0 || k <= 0 || k % kTile != 0 || x_div <= 0 ||
        bank.widths == nullptr || x.codes == nullptr || x.scales == nullptr) {
        throw std::invalid_argument("stq_expert_rows: whole 16 x 16 tiles over a quantized input");
    }
    if (max_active <= 0 || pairs <= 0) { return; }
    Call c{};
    c.tiles  = bank.tiles;
    c.norms  = bank.norms;
    c.codes  = reinterpret_cast<const std::uint32_t*>(x.codes);
    c.scales = x.scales;
    c.bounds = routing.bounds;
    c.sorted = routing.sorted;
    c.out    = out;
    c.widths = bank.widths->table();
    c.rows   = rows;
    c.k      = k;
    c.x_div  = x_div;
    for (int i = 0; i < kWidths; ++i) {
        c.factors[i] = stq_expert_factor(kFormat[i], k, basis);
    }
    switch (bank.widths->width()) {
    case 0: launch<0>(c, routing, max_active, pairs, stream); break;
    case 2: launch<2>(c, routing, max_active, pairs, stream); break;
    case 3: launch<3>(c, routing, max_active, pairs, stream); break;
    case 4: launch<4>(c, routing, max_active, pairs, stream); break;
    case 5:
        launch<5>(c, routing, max_active, pairs, stream);
        break;
    case 24: launch<24>(c, routing, max_active, pairs, stream); break;
    case 28: launch<28>(c, routing, max_active, pairs, stream); break;
    default: launch<40>(c, routing, max_active, pairs, stream); break;
    }
    CUDA_CHECK(cudaGetLastError());
}

void stq_matrix_rows(const Weight& w, const StqExpertInput& x, int columns, void* out, bool bf16,
                     cudaStream_t stream) {
    if (!is_stq(w.qtype) || w.n <= 0 || w.n % kTile != 0 || w.k <= 0 || w.k % kTile != 0 ||
        x.codes == nullptr || x.scales == nullptr) {
        throw std::invalid_argument("stq_matrix_rows: whole 16 x 16 tiles over a quantized input");
    }
    if (columns <= 0) { return; }
    Call c{};
    c.codes                      = reinterpret_cast<const std::uint32_t*>(x.codes);
    c.scales                     = x.scales;
    c.out                        = static_cast<float*>(out);
    c.rows                       = w.n;
    c.k                          = w.k;
    c.x_div                      = 1;
    c.matrix                     = w.qdata;
    c.matrix_norms               = w.scales;
    c.columns                    = columns;
    c.bf16                       = bf16;
    const int bits               = stq_width(w.qtype);
    c.factors[width_index(bits)] = stq_expert_factor(w.qtype, w.k, w.rpbh);
    switch (bits) {
    case 2:
        launch_matrix<2>(c, stream);
        break;
    case 3:
        launch_matrix<3>(c, stream);
        break;
    case 4:
        launch_matrix<4>(c, stream);
        break;
    case 5:
        launch_matrix<5>(c, stream);
        break;
    case 24:
        launch_matrix<24>(c, stream);
        break;
    case 28:
        launch_matrix<28>(c, stream);
        break;
    default:
        launch_matrix<40>(c, stream);
        break;
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
