// ninfer::ops - products over the TCQ*_ROW_FP16 rows (contract in ops/moe_experts/tcq_rows.h): one
// kernel on CUDA cores for any card, one on tensor cores for sm_75 and newer.
#include "ops/moe_experts/tcq_rows.h"

#include "core/device_launch.h"
#include "core/pdl_arch.cuh"
#include "ops/common/device_route_lookup.h"
#include "ops/common/device_tier.h"
#include "ops/common/mma.cuh"
#include "ops/common/pre_sm80.cuh"
#include "ops/moe_experts/tcq_decode.cuh"

#include <cuda_fp16.h>

#include <algorithm>
#include <functional>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace ninfer::ops {
namespace {

constexpr int kWarps = 8, kThreads = kWarps * 32;
constexpr int kMmaPairs = 64, kMmaTileList = 2; // MoeRouting's list of 64-pair column tiles

struct Call {
    // By expert, or for one matrix (codes null) the two below.
    const void* const* codes;
    const void* const* scales;
    const void* one_codes;
    const void* one_scales;
    const void* table;
    const std::uint8_t* rates; // of each expert, where they differ
    SplitRows x;
    const std::int32_t* bounds; // null: expert 0 has every pair
    const std::int32_t* sorted; // null: pair i
    const std::int32_t* places; // null: row i
    float* out;
    std::int64_t out_stride;
    int rows, k, x_div, pairs;

    __device__ const std::uint16_t* rows_of(int e) const {
        return static_cast<const std::uint16_t*>(codes != nullptr ? codes[e] : one_codes);
    }

    __device__ const __half* scales_of(int e) const {
        return static_cast<const __half*>(scales != nullptr ? scales[e] : one_scales);
    }

    __device__ int begin(int e) const { return bounds != nullptr ? bounds[e] : 0; }

    __device__ int end(int e) const { return bounds != nullptr ? bounds[e + 1] : pairs; }

    __device__ __forceinline__ int pair(int i) const { return sorted != nullptr ? sorted[i] : i; }

    __device__ __forceinline__ void store(int p, int row, int sum, float scale) const {
        const float unit = __fmul_rn(x.scales[p / x_div], tcq::kUnit);
        out[p * out_stride + (places != nullptr ? places[row] : row)] =
            __fmul_rn(__fmul_rn(float(sum), unit), scale);
    }
};

// Block (band, active slot): a lane takes nine steps in a row of every 288 and holds a pair's
// inputs of them while it decodes the warp's rows four at a time.
constexpr int kHeldRows = 4;

__host__ __device__ constexpr int rows_a_warp(int k) { return k >= 2304 ? 4 : 4608 * 2 / k; }

template <int R>
__device__ __forceinline__ void held_pairs(const Call& c, int e, const tcq::Table& table) {
    using Stretch  = tcq::Stretch<R>;
    const int lane = int(threadIdx.x) % 32, warp = int(threadIdx.x) / 32;
    const int spans = c.k / (2 * tcq::kColumns), row_words = spans * 9 * R;
    const int per_warp = rows_a_warp(c.k);
    const int along    = c.x.by_lanes ? 32 : 1; // between the inputs of a lane's steps
    const auto* codes  = reinterpret_cast<const std::uint32_t*>(c.rows_of(e));
    const auto* inputs =
        reinterpret_cast<const uint2*>(c.x.planes) + lane * (c.x.by_lanes ? 1 : tcq::kPairSpan);
    const __half* scales = c.scales_of(e);
    const int begin = c.begin(e), end = c.end(e);
    const Stretch stretch(lane);
    for (int i = 0; i < per_warp; i += kHeldRows) {
        const int first = (int(blockIdx.x) * kWarps + warp) * per_warp + i;
        const int held  = min(kHeldRows, c.rows - first);
        if (held <= 0) { break; }
        const auto* from = codes + std::int64_t(first) * row_words;
        for (int g = begin; g < end; ++g) {
            const int p    = c.pair(g);
            const uint2* x = inputs + std::int64_t(p / c.x_div) * (c.k / 4);
            int high[kHeldRows], low[kHeldRows];
#pragma unroll
            for (int r = 0; r < kHeldRows; ++r) { high[r] = low[r] = 0; }
            for (int s = 0; s < spans; ++s, x += 32 * tcq::kPairSpan) {
                uint2 v[tcq::kPairSpan];
#pragma unroll
                for (int t = 0; t < tcq::kPairSpan; ++t) { v[t] = x[t * along]; }
#pragma unroll
                for (int r = 0; r < kHeldRows; ++r) {
                    if (r >= held) { break; }
                    typename Stretch::Bits bits;
                    stretch.load(from + r * row_words + s * 9 * R, bits);
#pragma unroll
                    for (int t = 0; t < tcq::kPairSpan; ++t) {
                        const int w = int(tcq::codes(table, Stretch::window(bits, t)));
                        low[r]      = pre_sm80::dp4a_s8(int(v[t].x), w, low[r]);
                        high[r]     = pre_sm80::dp4a_s8(int(v[t].y), w, high[r]);
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < kHeldRows; ++r) {
                if (r >= held) { break; }
                int sum = high[r] * 128 + low[r];
#pragma unroll
                for (int d = 16; d > 0; d /= 2) { sum += __shfl_xor_sync(0xFFFFFFFFU, sum, d); }
                if (lane == 0) { c.store(p, first + r, sum, __half2float(scales[first + r])); }
            }
        }
    }
}

// Runs BODY for the call's width, or for expert e's own one where they differ (kRate == 0).
#define NINFER_TCQ_RATE(BODY, ...)                                                                 \
    if constexpr (kRate != 0) {                                                                    \
        BODY<kRate>(__VA_ARGS__);                                                                  \
    } else {                                                                                       \
        switch (c.rates[e]) {                                                                      \
        case 4:                                                                                    \
            BODY<4>(__VA_ARGS__);                                                                  \
            break;                                                                                 \
        case 5:                                                                                    \
            BODY<5>(__VA_ARGS__);                                                                  \
            break;                                                                                 \
        case 6:                                                                                    \
            BODY<6>(__VA_ARGS__);                                                                  \
            break;                                                                                 \
        case 7:                                                                                    \
            BODY<7>(__VA_ARGS__);                                                                  \
            break;                                                                                 \
        default:                                                                                   \
            BODY<8>(__VA_ARGS__);                                                                  \
            break;                                                                                 \
        }                                                                                          \
    }

template <int kRate>
__global__ void __launch_bounds__(kThreads)
    tcq_rows_kernel(Call c, const std::int32_t* __restrict__ active,
                    const std::int32_t* __restrict__ active_count) {
    ninfer::pdl::arch_enter();
    if (active != nullptr && int(blockIdx.y) >= *active_count) { return; }
    const int e = active != nullptr ? active[blockIdx.y] : 0;
    __shared__ tcq::Table table;
    tcq::load_table(table, c.table, int(threadIdx.x));
    __syncthreads();
    NINFER_TCQ_RATE(held_pairs, c, e, table)
}

// What the kernels on tensor cores share. A lane has two rows of the 16 of its warp, lane / 4 and
// lane / 4 + 8; `own` tells whether the matrix has them.
#if defined(NINFER_SM75_FORMS)
template <class Fragment>
__device__ __forceinline__ void load_own(const Fragment& fragment, const std::uint32_t* span,
                                         int it, bool own, typename Fragment::Bits& bits) {
    if (own) {
        fragment.load(span, it, bits);
        return;
    }
#    pragma unroll
    for (std::uint32_t& word : bits) { word = 0; }
}

// Rows lane / 4 and 8 on, steps 8 q + lane % 4 and 4 on of the 32.
template <class Fragment>
__device__ __forceinline__ void
decode_eight(const Fragment& fragment, const tcq::Table& table,
             const std::uint32_t* const (&span)[2], const bool (&own)[2],
             const typename Fragment::Bits (&bits)[2], int it, int q, std::uint32_t (&a)[4]) {
#    pragma unroll
    for (int r = 0; r < 2; ++r) {
        std::uint32_t begun = Fragment::window(bits[r], 2 * q);
        if ((q == 0 && it == 0) || (q == 2 && it == 4)) {
            if (own[r]) { begun = fragment.begins(span[r], q / 2, begun); }
        }
        a[r]     = tcq::codes(table, begun);
        a[r + 2] = tcq::codes(table, Fragment::window(bits[r], 2 * q + 1));
    }
}

// The sums of `n` pairs from g on, at most eight. Value i: output lane / 4 + 8 (i / 2) for the pair
// 2 (lane % 4) + i % 2.
__device__ __forceinline__ void store_octet(const Call& c, int g, int n, int first, int held,
                                            const __half* scales, const bool (&own)[2],
                                            const int (&high)[4], const int (&low)[4]) {
    const int lane       = int(threadIdx.x) % 32;
    const float scale[2] = {own[0] ? __half2float(scales[0]) : 0.0F,
                            own[1] ? __half2float(scales[8]) : 0.0F};
#    pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int at = lane % 4 * 2 + i % 2, row = lane / 4 + i / 2 * 8;
        if (at < n && row < held) {
            c.store(c.pair(g + at), first + row, high[i] * 128 + low[i], scale[i / 2]);
        }
    }
}
#endif

// Block (128 rows, listed column tile): for 128 values at a time the block puts the inputs of up to
// 64 pairs of one expert into shared memory, those of the next 128 on their way in registers, and
// each warp decodes 16 rows, every lane its fragment, and multiplies them, eight pairs a tensor
// core product. Columns lie askew in the banks.
constexpr int kOctets = kMmaPairs / 8, kInputStride = 72;
using Inputs = std::uint32_t[kMmaPairs * kInputStride];

template <int R>
__device__ __forceinline__ void tensor_core_rows(const Call& c, int e, int tile,
                                                 const tcq::Table& table, Inputs& inputs) {
#if defined(NINFER_SM75_FORMS) // Pascal and Volta run the other kernel
    using Fragment       = tcq::Fragment<R>;
    constexpr int kShare = kThreads / kMmaPairs, kFours = 16 / kShare; // threads of a column
    const int thread = int(threadIdx.x), lane = thread % 32, warp = thread / 32;
    const int g = c.begin(e) + tile * kMmaPairs, n = min(kMmaPairs, c.end(e) - g);
    const int first = (int(blockIdx.x) * kWarps + warp) * 16, octets = (n + 7) / 8;
    const int spans = c.k / (2 * tcq::kColumns), row_words = spans * 9 * R, steps = spans * 9;
    const auto* from    = reinterpret_cast<const std::uint32_t*>(c.rows_of(e)) +
                          std::int64_t(first + lane / 4) * row_words;
    const int held      = c.rows - first; // rows from the warp's first on
    const bool own[2]   = {lane / 4 < held, lane / 4 + 8 < held};
    const bool computes = held > 0;
    const int column    = thread / kShare;
    const uint4* x      = nullptr;
    if (column < n) {
        x = reinterpret_cast<const uint4*>(c.x.planes +
                                           std::int64_t(c.pair(g + column) / c.x_div) * (c.k / 2)) +
            thread % kShare;
    }
    auto* placed = reinterpret_cast<uint4*>(inputs + column * kInputStride) + thread % kShare;
    const Fragment fragment(lane);
    uint4 next[kFours];
    const auto bring = [&](int step) {
        if (x == nullptr || step >= steps) { return; }
#    pragma unroll
        for (int i = 0; i < kFours; ++i) { next[i] = x[step * 16 + i * kShare]; }
    };
    int high[kOctets][4], low[kOctets][4];
#    pragma unroll
    for (int i = 0; i < 4 * kOctets; ++i) { high[i / 4][i % 4] = low[i / 4][i % 4] = 0; }
    bring(0);
    for (int step = 0; step < steps; ++step) {
        const int s = step / 9, it = step % 9;
        const std::uint32_t* span[2] = {from + s * 9 * R, from + 8 * row_words + s * 9 * R};
        typename Fragment::Bits bits[2];
#    pragma unroll
        for (int r = 0; r < 2; ++r) { load_own(fragment, span[r], it, own[r], bits[r]); }
        if (x != nullptr) {
#    pragma unroll
            for (int i = 0; i < kFours; ++i) { placed[i * kShare] = next[i]; }
        }
        bring(step + 1);
        __syncthreads();
        if (computes) {
#    pragma unroll
            for (int q = 0; q < 4; ++q) {
                std::uint32_t a[4];
                decode_eight(fragment, table, span, own, bits, it, q, a);
#    pragma unroll
                for (int o = 0; o < kOctets; ++o) {
                    if (o >= octets) { break; }
                    const auto* v =
                        reinterpret_cast<const uint2*>(inputs + (8 * o + lane / 4) * kInputStride) +
                        8 * q + lane % 4;
                    const uint2 near = v[0], far = v[4];
                    mma_s8(low[o][0], low[o][1], low[o][2], low[o][3], a[0], a[1], a[2], a[3],
                           near.x, far.x);
                    mma_s8(high[o][0], high[o][1], high[o][2], high[o][3], a[0], a[1], a[2], a[3],
                           near.y, far.y);
                }
            }
        }
        __syncthreads();
    }
    if (!computes) { return; }
    const __half* scales = c.scales_of(e) + first + lane / 4;
#    pragma unroll
    for (int o = 0; o < kOctets; ++o) {
        store_octet(c, g + 8 * o, n - 8 * o, first, held, scales, own, high[o], low[o]);
    }
#endif
}

// Block (64 rows, active slot): a warp decodes 16 rows once for up to eight pairs of the expert and
// multiplies them on tensor cores. A lane reads the inputs of its pair itself, those of 32 steps
// before it decodes them.
constexpr int kOctetWarps = 4, kOctetThreads = kOctetWarps * 32;

template <int R>
__device__ __forceinline__ void octet_rows(const Call& c, int e, const tcq::Table& table) {
#if defined(NINFER_SM75_FORMS) // Pascal and Volta run the first kernel
    using Fragment = tcq::Fragment<R>;
    const int lane = int(threadIdx.x) % 32, warp = int(threadIdx.x) / 32;
    const int first = (int(blockIdx.x) * kOctetWarps + warp) * 16, held = c.rows - first;
    if (held <= 0) { return; }
    const int spans = c.k / (2 * tcq::kColumns), row_words = spans * 9 * R, steps = spans * 9;
    const auto* from     = reinterpret_cast<const std::uint32_t*>(c.rows_of(e)) +
                           std::int64_t(first + lane / 4) * row_words;
    const bool own[2]    = {lane / 4 < held, lane / 4 + 8 < held};
    const __half* scales = c.scales_of(e) + first + lane / 4;
    const int end        = c.end(e);
    const Fragment fragment(lane);
    for (int g = c.begin(e); g < end; g += 8) {
        const int n    = min(8, end - g);
        const uint2* x = nullptr;
        if (lane / 4 < n) {
            x = reinterpret_cast<const uint2*>(
                    c.x.planes + std::int64_t(c.pair(g + lane / 4) / c.x_div) * (c.k / 2)) +
                lane % 4;
        }
        int high[4] = {}, low[4] = {};
        for (int step = 0; step < steps; ++step) {
            const int s = step / 9, it = step % 9;
            uint2 v[8];
#    pragma unroll
            for (int m = 0; m < 8; ++m) {
                v[m] = x != nullptr ? x[32 * step + 4 * m] : make_uint2(0U, 0U);
            }
            const std::uint32_t* span[2] = {from + s * 9 * R, from + 8 * row_words + s * 9 * R};
            typename Fragment::Bits bits[2];
#    pragma unroll
            for (int r = 0; r < 2; ++r) { load_own(fragment, span[r], it, own[r], bits[r]); }
#    pragma unroll
            for (int q = 0; q < 4; ++q) {
                std::uint32_t a[4];
                decode_eight(fragment, table, span, own, bits, it, q, a);
                const uint2 near = v[2 * q], far = v[2 * q + 1];
                mma_s8(low[0], low[1], low[2], low[3], a[0], a[1], a[2], a[3], near.x, far.x);
                mma_s8(high[0], high[1], high[2], high[3], a[0], a[1], a[2], a[3], near.y, far.y);
            }
        }
        store_octet(c, g, n, first, held, scales, own, high, low);
    }
#endif
}

template <int kRate>
__global__ void __launch_bounds__(kOctetThreads)
    tcq_rows_octet_kernel(Call c, const std::int32_t* __restrict__ active,
                          const std::int32_t* __restrict__ active_count) {
    ninfer::pdl::arch_enter();
    if (active != nullptr && int(blockIdx.y) >= *active_count) { return; }
    const int e = active != nullptr ? active[blockIdx.y] : 0;
    __shared__ tcq::Table table;
    for (int i = int(threadIdx.x); i < tcq::kTable / 4; i += kOctetThreads) {
        tcq::load_table(table, c.table, i);
    }
    __syncthreads();
    NINFER_TCQ_RATE(octet_rows, c, e, table)
}

template <int kRate>
__global__ void __launch_bounds__(kThreads)
    tcq_rows_mma_kernel(Call c, const std::int32_t* __restrict__ listed,
                        const std::int32_t* __restrict__ listed_count) {
    ninfer::pdl::arch_enter();
    if (listed != nullptr && int(blockIdx.y) >= *listed_count) { return; }
    const int e    = listed != nullptr ? listed[blockIdx.y] & 0xFFFF : 0;
    const int tile = listed != nullptr ? listed[blockIdx.y] >> 16 : int(blockIdx.y);
    __shared__ tcq::Table table;
    __shared__ __align__(16) Inputs inputs;
    tcq::load_table(table, c.table, int(threadIdx.x));
    __syncthreads();
    NINFER_TCQ_RATE(tensor_core_rows, c, e, tile, table, inputs)
}

#undef NINFER_TCQ_RATE

unsigned blocks_for(std::int64_t n, int each) {
    return static_cast<unsigned>((n + each - 1) / each);
}

// The width `mma` starts at, by measurement.
int first_mma_pairs() {
    return current_device_tier() == DeviceTier::Turing ? kTcqRowsMmaPairs / 2 : kTcqRowsMmaPairs;
}

bool tensor_cores() {
    const DeviceTier tier = current_device_tier();
    return tier == DeviceTier::Turing || tier == DeviceTier::Ampere ||
           tier == DeviceTier::Blackwell;
}

template <int kRate>
void launch(const Call& c, const gguf::MoeRouting& routing, int max_active, int pairs,
            TcqRowsRoute route, cudaStream_t stream) {
    if (route == TcqRowsRoute::Simt) {
        const dim3 grid(blocks_for(c.rows, rows_a_warp(c.k) * kWarps), unsigned(max_active));
        pdl::launch_arch(grid, kThreads, 0, stream, tcq_rows_kernel<kRate>, c, routing.active,
                         routing.active_count);
        return;
    }
    if (route == TcqRowsRoute::Octets) {
        const dim3 grid(blocks_for(c.rows, kOctetWarps * 16), unsigned(max_active));
        pdl::launch_arch(grid, kOctetThreads, 0, stream, tcq_rows_octet_kernel<kRate>, c,
                         routing.active, routing.active_count);
        return;
    }
    const bool listed = routing.tiles != nullptr;
    const auto* tiles =
        listed ? routing.tiles + std::int64_t(kMmaTileList) * routing.tile_capacity : nullptr;
    const auto* count = listed ? routing.tile_count + kMmaTileList : nullptr;
    const int most    = listed ? std::min(max_active + pairs / kMmaPairs, routing.tile_capacity)
                               : int(blocks_for(pairs, kMmaPairs));
    pdl::launch_arch(dim3(blocks_for(c.rows, kWarps * 16), unsigned(most)), kThreads, 0, stream,
                     tcq_rows_mma_kernel<kRate>, c, tiles, count);
}

void run(const Call& c, int rate, const gguf::MoeRouting& routing, int max_active, int pairs,
         TcqRowsRoute route, cudaStream_t stream) {
    if (c.x.by_lanes) { route = TcqRowsRoute::Simt; }
    switch (rate) {
    case 0:
        launch<0>(c, routing, max_active, pairs, route, stream);
        break;
    case 4:
        launch<4>(c, routing, max_active, pairs, route, stream);
        break;
    case 5:
        launch<5>(c, routing, max_active, pairs, route, stream);
        break;
    case 6:
        launch<6>(c, routing, max_active, pairs, route, stream);
        break;
    case 7:
        launch<7>(c, routing, max_active, pairs, route, stream);
        break;
    default:
        launch<8>(c, routing, max_active, pairs, route, stream);
        break;
    }
    CUDA_CHECK(cudaGetLastError());
}

void check(int rows, int k, const SplitRows& x, const void* table) {
    if (rows <= 0 || k <= 0 || k % (2 * tcq::kColumns) != 0 || x.planes == nullptr ||
        x.scales == nullptr || table == nullptr) {
        throw std::invalid_argument("tcq_rows: rows of pairs of trellises over a split input");
    }
}

} // namespace

TcqRowsRoute tcq_rows_route(int pairs) {
    const bool cores              = tensor_cores();
    const std::string_view routed = device_route_schedule("moe_tcq_rows", pairs);
    if (routed == "simt" || !cores) { return TcqRowsRoute::Simt; }
    if (routed == "octets") { return TcqRowsRoute::Octets; }
    if (routed == "mma") { return TcqRowsRoute::Mma; }
    return pairs < kTcqRowsOctetPairs  ? TcqRowsRoute::Simt
           : pairs < first_mma_pairs() ? TcqRowsRoute::Octets
                                       : TcqRowsRoute::Mma;
}

TcqRowsRoute tcq_matrix_route(int columns) {
    if (columns < 2 || !tensor_cores()) { return TcqRowsRoute::Simt; }
    const int octets = current_device_tier() == DeviceTier::Turing ? 4 : 8;
    return columns <= octets ? TcqRowsRoute::Octets : TcqRowsRoute::Mma;
}

SplitRows tcq_input_at(void* memory, int rows, int k, TcqRowsRoute route) {
    return split_rows_at(memory, rows, k, route == TcqRowsRoute::Simt);
}

TcqExpertRates::TcqExpertRates(std::span<const QType> formats) {
    if (formats.empty() || !std::ranges::all_of(formats, is_tcq)) {
        throw std::invalid_argument("TCQ experts: every expert needs a TCQ format");
    }
    if (std::ranges::adjacent_find(formats, std::ranges::not_equal_to{}) == formats.end()) {
        rate_ = tcq_rate(formats.front());
        return;
    }
    std::vector<std::uint8_t> rates;
    for (const QType format : formats) { rates.push_back(std::uint8_t(tcq_rate(format))); }
    table_ = DeviceBuffer(rates.size());
    table_.copy_from_host(rates.data(), rates.size());
}

void tcq_expert_rows(const TcqExpertBank& bank, int rows, int k, const gguf::MoeRouting& routing,
                     int max_active, int pairs, const SplitRows& x, int x_div, float* out,
                     cudaStream_t stream) {
    check(rows, k, x, bank.table);
    if (x_div <= 0 || bank.rates == nullptr || routing.active == nullptr) {
        throw std::invalid_argument("tcq_expert_rows: a routing and the experts' widths");
    }
    if (max_active <= 0 || pairs <= 0) { return; }
    const Call c{bank.codes,
                 bank.scales,
                 nullptr,
                 nullptr,
                 bank.table,
                 bank.rates->table(),
                 x,
                 routing.bounds,
                 routing.sorted,
                 nullptr,
                 out,
                 rows,
                 rows,
                 k,
                 x_div,
                 pairs};
    run(c, bank.rates->rate(), routing, max_active, pairs, tcq_rows_route(pairs), stream);
}

void tcq_rows(const TcqMatrix& matrix, const SplitRows& x, int columns, float* out,
              std::int64_t out_stride, const std::int32_t* places, cudaStream_t stream) {
    check(matrix.rows, matrix.k, x, matrix.table);
    if (!is_tcq(matrix.format)) { throw std::invalid_argument("tcq_rows: a TCQ matrix"); }
    if (columns <= 0) { return; }
    const Call c{nullptr, nullptr, matrix.codes, matrix.scales, matrix.table, nullptr,  x, nullptr,
                 nullptr, places,  out,          out_stride,    matrix.rows,  matrix.k, 1, columns};
    run(c, tcq_rate(matrix.format), {}, 1, columns, tcq_matrix_route(columns), stream);
}

} // namespace ninfer::ops
