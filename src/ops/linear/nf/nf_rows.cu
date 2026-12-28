// ninfer::ops - products over the NF*_FP16 rows (contract in ops/linear/nf/nf_rows.h).
#include "ops/linear/nf/nf_rows.h"

#include "core/device_launch.h"
#include "core/pdl_arch.cuh"
#include "ops/common/device_tier.h"
#include "ops/linear/nf/nf_decode.cuh"
#include "ops/rotation/hadamard_mix.cuh"

#include <cuda_fp16.h>

#include <algorithm>
#include <stdexcept>
#include <type_traits>

namespace ninfer::ops {
namespace {

// Block (band, matrix): eight lanes share a row, each every eighth chunk of 32 columns, for a call
// of T columns. In the first form a lane holds its chunk of up to four columns while it decodes the
// weights of its rows, one or two. In the staged one, for two, four or eight columns, the last two
// also for fewer, it decodes four weights of each of its two rows at a time and multiplies them
// with every column, whose next chunks the block brings to shared memory meanwhile. A column's sums
// have one order in every form.
constexpr int kLanes = 8, kFours = nf::kChunk / 4;
template <int T, bool kStaged>
constexpr int kWarps = kStaged && T < 8 ? 2 : 4;
template <int T, bool kStaged>
constexpr int kThreads = kWarps<T, kStaged> * 32;
template <int T>
constexpr int kHeldRows = T == 1 ? 1 : 2;
template <int T, bool kStaged>
constexpr int kBlockRows = kThreads<T, kStaged> / kLanes * kHeldRows<T>;

struct Batch {
    NfProduct item[kNfMatrices];
};

// The centroids, a copy for each lane: no two lanes of a warp read one bank.
template <int B, int kWarps>
__device__ __forceinline__ void load_centroids(float* to, int thread) {
#pragma unroll
    for (int code = 0; code < (1 << B); code += kWarps) {
        const int own              = code + thread / 32;
        to[own * 32 + thread % 32] = nf::centroid<B>(own);
    }
}

template <int B>
__device__ __forceinline__ void load_codes(const std::uint32_t* from, std::uint32_t (&words)[B]) {
    if constexpr (B == 4) {
        const uint4 v = *reinterpret_cast<const uint4*>(from);
        words[0] = v.x, words[1] = v.y, words[2] = v.z, words[3] = v.w;
    } else {
#pragma unroll
        for (int i = 0; i < B; ++i) { words[i] = from[i]; }
    }
}

// Weights 4 i on of a chunk.
template <int B>
__device__ __forceinline__ void decode_four(const std::uint32_t (&words)[B], int i,
                                            const float* centroids, int lane, float (&w)[4]) {
#pragma unroll
    for (int n = 0; n < 4; ++n) { w[n] = centroids[nf::field<B>(words, 4 * i + n) * 32 + lane]; }
}

__device__ __forceinline__ float dot(const float (&w)[4], const float4& v, float sum) {
    sum = __fmaf_rn(w[0], v.x, sum);
    sum = __fmaf_rn(w[1], v.y, sum);
    sum = __fmaf_rn(w[2], v.z, sum);
    return __fmaf_rn(w[3], v.w, sum);
}

// The next chunks of the T columns, by column, four and lane.
template <int T>
using Staged = float4[T][kFours][kLanes];

template <int B, int T, bool kStaged>
__device__ __forceinline__ void product_rows(const NfProduct& p, int columns, int band,
                                             float* centroids, Staged<T>& staged) {
    constexpr int kHeld = kHeldRows<T>;
    const int thread = int(threadIdx.x), lane = thread % 32, warp = thread / 32,
              share = lane % kLanes;
    load_centroids<B, kWarps<T, kStaged>>(centroids, thread);
    __syncthreads();
    const int k = p.matrix.k, chunks = k / nf::kChunk, group = B == 5 ? 2 : 4; // chunks a scale
    const int first =
        (band * kWarps<T, kStaged> + warp) * (32 / kLanes) * kHeld + lane / kLanes * kHeld;
    const auto* codes = static_cast<const std::uint32_t*>(p.matrix.codes);
    const __half* scales = static_cast<const __half*>(p.matrix.scales);
    const auto* inputs   = reinterpret_cast<const float4*>(p.x);
    const int held       = max(0, min(kHeld, p.matrix.rows - first)); // every lane joins the sums
    // Whether the call has column t: the staged kernels of four and of eight also take fewer.
    const auto taken = [&](int t) { return !kStaged || T <= 2 || t < columns; };
    float sums[kHeld][T];
#pragma unroll
    for (int i = 0; i < kHeld * T; ++i) { sums[i / T][i % T] = 0.0F; }
    const auto codes_of = [&](int r, int c, std::uint32_t (&words)[B]) {
        load_codes<B>(codes + (std::int64_t(first + r) * chunks + c) * B, words);
    };
    const auto scale_of = [&](int r, int c) {
        return scales[std::int64_t(first + r) * (chunks / group) + c / group];
    };
    if constexpr (!kStaged) {
        for (int c = share; c < chunks; c += kLanes) {
            const float4* x = inputs + (c - share) * kFours + share;
            float4 in[T][kFours];
#pragma unroll
            for (int t = 0; t < T; ++t) {
#pragma unroll
                for (int i = 0; i < kFours; ++i) { in[t][i] = x[t * (k / 4) + i * kLanes]; }
            }
#pragma unroll
            for (int r = 0; r < kHeld; ++r) {
                if (r >= held) { break; }
                std::uint32_t words[B];
                float w[kFours][4];
                codes_of(r, c, words);
#pragma unroll
                for (int i = 0; i < kFours; ++i) {
                    decode_four<B>(words, i, centroids, lane, w[i]);
                }
                const float by = __half2float(scale_of(r, c));
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    float sum = 0.0F;
#pragma unroll
                    for (int i = 0; i < kFours; ++i) { sum = dot(w[i], in[t][i], sum); }
                    sums[r][t] = __fmaf_rn(sum, by, sums[r][t]);
                }
            }
        }
    } else {
        constexpr int kShare =
            T * kFours * kLanes / kThreads<T, kStaged>; // the fours a thread brings
        float4 ahead[kShare];
        const auto bring = [&](int c) {
            if (c >= chunks) { return; }
#pragma unroll
            for (int i = 0; i < kShare; ++i) {
                const int at = thread + i * kThreads<T, kStaged>;
                const int t  = min(at / (kFours * kLanes), columns - 1); // past them the last again
                ahead[i] = inputs[std::int64_t(t) * (k / 4) + c * kFours + at % (kFours * kLanes)];
            }
        };
        bring(0);
        for (int c = share; c < chunks; c += kLanes) {
#pragma unroll
            for (int i = 0; i < kShare; ++i) {
                staged[0][0][thread + i * kThreads<T, kStaged>] = ahead[i];
            }
            bring(c - share + kLanes);
            std::uint32_t words[kHeld][B];
            float sum[kHeld][T];
            __half by[kHeld];
#pragma unroll
            for (int r = 0; r < kHeld; ++r) {
                if (r < held) { codes_of(r, c, words[r]), by[r] = scale_of(r, c); }
#pragma unroll
                for (int t = 0; t < T; ++t) { sum[r][t] = 0.0F; }
            }
#pragma unroll
            for (int i = 0; i < kFours; ++i) {
                float w[kHeld][4];
#pragma unroll
                for (int r = 0; r < kHeld; ++r) {
                    decode_four<B>(words[r], i, centroids, lane, w[r]);
                }
                if (i == 0) { __syncthreads(); }
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    const float4 v = staged[t][i][share];
#pragma unroll
                    for (int r = 0; r < kHeld; ++r) { sum[r][t] = dot(w[r], v, sum[r][t]); }
                }
            }
            __syncthreads();
#pragma unroll
            for (int r = 0; r < kHeld; ++r) {
                if (r >= held) { break; }
                const float factor = __half2float(by[r]);
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    sums[r][t] = __fmaf_rn(sum[r][t], factor, sums[r][t]);
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < kHeld; ++r) {
        if (r >= held) { break; }
        const int row = first + r;
        for (int i = share; i < p.rank; i += kLanes) {
            const float left = p.left[std::int64_t(row) * p.rank + i];
#pragma unroll
            for (int t = 0; t < T; ++t) {
                if (!taken(t)) { break; }
                sums[r][t] = __fmaf_rn(left, p.y[t * p.rank + i], sums[r][t]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < kHeld; ++r) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float sum = sums[r][t];
#pragma unroll
            for (int d = 1; d < kLanes; d *= 2) { sum += __shfl_xor_sync(0xFFFFFFFFU, sum, d); }
            if (share == 0 && r < held && taken(t)) {
                p.out[t * p.out_stride + (p.places != nullptr ? p.places[first + r] : first + r)] =
                    sum;
            }
        }
    }
}

template <int T, bool kFive, bool kStaged>
__global__ void __launch_bounds__(kThreads<T, kStaged>) nf_rows_kernel(Batch batch, int columns) {
    ninfer::pdl::arch_enter();
    const NfProduct& p = batch.item[blockIdx.y];
    const int band     = int(blockIdx.x);
    if (band * kBlockRows<T, kStaged> >= p.matrix.rows) { return; }
    __shared__ float centroids[(kFive ? 32 : 16) * 32];
    __shared__ float4 room[kStaged ? T * kFours * kLanes : 1];
    auto& staged = reinterpret_cast<Staged<T>&>(room);
    if constexpr (kFive) {
        product_rows<5, T, kStaged>(p, columns, band, centroids, staged);
    } else if (p.matrix.format == QType::NF4_G128_FP16) {
        product_rows<4, T, kStaged>(p, columns, band, centroids, staged);
    } else {
        product_rows<3, T, kStaged>(p, columns, band, centroids, staged);
    }
}

template <class R>
__global__ void __launch_bounds__(mixed::kThreads)
    nf_expand_kernel(NfMatrix m, int bits, HadamardMix basis, __nv_bfloat16* out) {
    ninfer::pdl::arch_enter();
    __shared__ typename R::Shared v;
    const std::int64_t row = blockIdx.x;
    const int thread       = int(threadIdx.x);
    const auto put         = [&](auto bits) {
        constexpr int B   = decltype(bits)::value;
        const auto* codes = static_cast<const std::uint8_t*>(m.codes) + row * (m.k * B / 8);
        const int group   = B == 5 ? 64 : 128;
        const auto* scale = static_cast<const __half*>(m.scales) + row * (m.k / group);
        // Eight codes a time: B bytes.
        for (int i = thread; i < m.k / 8; i += mixed::kThreads) {
            std::uint64_t word = 0;
#pragma unroll
            for (int b = 0; b < B; ++b) { word |= std::uint64_t(codes[i * B + b]) << (8 * b); }
            const float by = __half2float(scale[i * 8 / group]);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                v[R::place(i * 8 + j)] =
                    nf::centroid<B>(int(word >> (B * j)) & ((1 << B) - 1)) * by;
            }
        }
    };
    switch (bits) {
    case 3:
        put(std::integral_constant<int, 3>{});
        break;
    case 4:
        put(std::integral_constant<int, 4>{});
        break;
    default:
        put(std::integral_constant<int, 5>{});
        break;
    }
    __syncthreads();
    __nv_bfloat16* to = out + row * R::kK;
    R::back(v, basis, thread, [&](int i, float value) { to[i] = __float2bfloat16_rn(value); });
}

// Block (64 rows, 32 columns): the rows' factors in shared memory, a warp eight rows, a lane a
// column.
constexpr int kRankRows = 64, kRankColumns = 32, kMostRank = 64;

__global__ void __launch_bounds__(256)
    low_rank_kernel(const float* __restrict__ left, const float* __restrict__ y, int rows, int rank,
                    int columns, float* __restrict__ out, std::int64_t out_stride) {
    ninfer::pdl::arch_enter();
    __shared__ float factors[kRankRows * kMostRank];
    const int thread = int(threadIdx.x), first = int(blockIdx.x) * kRankRows;
    const int held = min(kRankRows, rows - first);
    for (int i = thread; i < held * rank; i += 256) {
        factors[i] = left[std::int64_t(first) * rank + i];
    }
    __syncthreads();
    const int t = int(blockIdx.y) * kRankColumns + thread % 32, own = thread / 32 * 8;
    if (t >= columns) { return; }
    float in[kMostRank];
#pragma unroll
    for (int i = 0; i < kMostRank; ++i) { in[i] = i < rank ? y[std::int64_t(t) * rank + i] : 0.0F; }
    for (int r = own; r < min(own + 8, held); ++r) {
        float sum = 0.0F;
#pragma unroll
        for (int i = 0; i < kMostRank; ++i) {
            if (i >= rank) { break; }
            sum = __fmaf_rn(factors[r * rank + i], in[i], sum);
        }
        out[t * out_stride + first + r] += sum;
    }
}

unsigned blocks_for(std::int64_t n, int each) {
    return static_cast<unsigned>((n + each - 1) / each);
}

void check(const NfMatrix& m) {
    if (!is_nf(m.format) || m.codes == nullptr || m.scales == nullptr || m.rows <= 0 || m.k <= 0 ||
        m.k % (nf::kChunk * kLanes) != 0) {
        throw std::invalid_argument("nf_rows: NF rows over a multiple of 256 columns");
    }
}

// Whether two to four columns take the staged form, by measurement on each generation.
bool staged(int columns) {
    switch (current_device_tier()) {
    case DeviceTier::Pascal:
    case DeviceTier::Blackwell:
        return true;
    case DeviceTier::Ampere:
        return columns == 2;
    default:
        return false;
    }
}

template <int T, bool kStaged>
void launch(const Batch& batch, int count, bool five, int most_rows, int columns,
            cudaStream_t stream) {
    const dim3 grid(blocks_for(most_rows, kBlockRows<T, kStaged>), unsigned(count));
    five ? pdl::launch_arch(grid, kThreads<T, kStaged>, 0, stream, nf_rows_kernel<T, true, kStaged>,
                            batch, columns)
         : pdl::launch_arch(grid, kThreads<T, kStaged>, 0, stream,
                            nf_rows_kernel<T, false, kStaged>, batch, columns);
}

} // namespace

void nf_rows(std::span<const NfProduct> products, int columns, cudaStream_t stream) {
    if (columns < 0 || columns > kNfColumns) {
        throw std::invalid_argument("nf_rows: at most 16 columns");
    }
    for (const auto& p : products) {
        check(p.matrix);
        if (p.rank % kLanes != 0) {
            throw std::invalid_argument("nf_rows: a rank of whole eights");
        }
    }
    if (columns == 0) { return; }
    for (int done = 0; done < columns;) {
        const int step = std::min(columns - done, 8);
        for (const bool five : {false, true}) {
            Batch batch;
            int count = 0, most = 0;
            const auto flush = [&] {
                if (count == 0) { return; }
                const auto run = [&](auto width, auto form) {
                    launch<width(), form()>(batch, count, five, most, step, stream);
                };
                const std::true_type stage;
                const std::false_type hold;
                if (step == 1) {
                    run(std::integral_constant<int, 1>{}, hold);
                } else if (step > 4) {
                    run(std::integral_constant<int, 8>{}, stage);
                } else if (staged(step)) {
                    step == 2 ? run(std::integral_constant<int, 2>{}, stage)
                              : run(std::integral_constant<int, 4>{}, stage);
                } else if (step == 2) {
                    run(std::integral_constant<int, 2>{}, hold);
                } else if (step == 3) {
                    run(std::integral_constant<int, 3>{}, hold);
                } else {
                    run(std::integral_constant<int, 4>{}, hold);
                }
                CUDA_CHECK(cudaGetLastError());
                count = most = 0;
            };
            for (const auto& p : products) {
                if ((p.matrix.format == QType::NF5_G64_FP16) != five) { continue; }
                NfProduct& item = batch.item[count++];
                item            = p;
                item.x += std::int64_t(done) * p.matrix.k;
                item.out += done * p.out_stride;
                if (p.y != nullptr) { item.y += std::int64_t(done) * p.rank; }
                most = std::max(most, p.matrix.rows);
                if (count == kNfMatrices) { flush(); }
            }
            flush();
        }
        done += step;
    }
}

void nf_expand(const NfMatrix& matrix, const HadamardMix& basis, __nv_bfloat16* out,
               cudaStream_t stream) {
    check(matrix);
    if (basis.k != matrix.k || basis.signs == nullptr ||
        !hadamard_mix_supported(basis.k, basis.blocks)) {
        throw std::invalid_argument("nf_expand: the matrix's own basis");
    }
    mixed::with_row(basis, [&](auto row) {
        pdl::launch_arch(matrix.rows, mixed::kThreads, 0, stream, nf_expand_kernel<decltype(row)>,
                         matrix, nf_bits(matrix.format), basis, out);
    });
    CUDA_CHECK(cudaGetLastError());
}

void add_low_rank(const float* left, const float* y, int rows, int rank, int columns, float* out,
                  std::int64_t out_stride, cudaStream_t stream) {
    if (rank <= 0 || rank > kMostRank) {
        throw std::invalid_argument("add_low_rank: a rank of at most 64");
    }
    if (rows <= 0 || columns <= 0) { return; }
    pdl::launch_arch(dim3(blocks_for(rows, kRankRows), blocks_for(columns, kRankColumns)), 256, 0,
                     stream, low_rank_kernel, left, y, rows, rank, columns, out, out_stride);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
