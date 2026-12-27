// ninfer::ops - products over the NF*_FP16 rows (contract in ops/linear/nf/nf_rows.h).
#include "ops/linear/nf/nf_rows.h"

#include "core/device_launch.h"
#include "core/pdl_arch.cuh"
#include "ops/linear/nf/nf_decode.cuh"
#include "ops/rotation/hadamard_mix.cuh"

#include <cuda_fp16.h>

#include <algorithm>
#include <stdexcept>

namespace ninfer::ops {
namespace {

// Block (band, matrix): eight lanes share a row, each every eighth chunk of 32 columns, and a lane
// takes kHeldRows<T> rows of a call of T columns. It loads their inputs once: it holds those of a
// chunk while it decodes the rows, or with kStream<T> the rows' weights while it reads the columns.
// A column's sums have one order in every form.
constexpr int kLanes = 8, kWarps = 4, kThreads = kWarps * 32;
template <int T>
constexpr int kHeldRows = T == 1   ? 1
                          : T == 8 ? 4
                                   : 2;
template <int T>
constexpr bool kStream = T == 8;
template <int T>
constexpr int kBlockRows = kWarps * 32 / kLanes * kHeldRows<T>;

struct Batch {
    NfProduct item[kNfMatrices];
};

// The centroids, a copy for each lane: no two lanes of a warp read one bank.
template <int B>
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

template <int B, int T>
__device__ __forceinline__ void product_rows(const NfProduct& p, int band, float* centroids) {
    constexpr int kHeld = kHeldRows<T>;
    const int thread = int(threadIdx.x), lane = thread % 32, warp = thread / 32,
              share = lane % kLanes;
    load_centroids<B>(centroids, thread);
    __syncthreads();
    const int k = p.matrix.k, chunks = k / nf::kChunk, group = B == 5 ? 2 : 4; // chunks a scale
    const int first      = (band * kWarps + warp) * (32 / kLanes) * kHeld + lane / kLanes * kHeld;
    const auto* codes    = static_cast<const std::uint32_t*>(p.matrix.codes);
    const __half* scales = static_cast<const __half*>(p.matrix.scales);
    const int held       = max(0, min(kHeld, p.matrix.rows - first)); // every lane joins the sums
    constexpr int kFours = nf::kChunk / 4;
    float sums[kHeld][T];
#pragma unroll
    for (int i = 0; i < kHeld * T; ++i) { sums[i / T][i % T] = 0.0F; }
    const auto decode = [&](int r, int c, float (&w)[nf::kChunk]) {
        std::uint32_t words[B];
        load_codes<B>(codes + (std::int64_t(first + r) * chunks + c) * B, words);
#pragma unroll
        for (int i = 0; i < nf::kChunk; ++i) {
            w[i] = centroids[nf::field<B>(words, i) * 32 + lane];
        }
    };
    const auto dot = [](const float* w, const float4& v, float sum) {
        sum = __fmaf_rn(w[0], v.x, sum);
        sum = __fmaf_rn(w[1], v.y, sum);
        sum = __fmaf_rn(w[2], v.z, sum);
        return __fmaf_rn(w[3], v.w, sum);
    };
    for (int c = share; c < chunks; c += kLanes) {
        const float4* x  = reinterpret_cast<const float4*>(p.x) + (c - share) * kFours + share;
        const int next   = k / 4; // float4 between columns
        const auto scale = [&](int r) {
            return __half2float(scales[std::int64_t(first + r) * (chunks / group) + c / group]);
        };
        if constexpr (kStream<T>) {
            float w[kHeld][nf::kChunk], by[kHeld];
#pragma unroll
            for (int r = 0; r < kHeld; ++r) {
                if (r < held) { decode(r, c, w[r]), by[r] = scale(r); }
            }
#pragma unroll
            for (int t = 0; t < T; ++t) {
                float sum[kHeld];
#pragma unroll
                for (int r = 0; r < kHeld; ++r) { sum[r] = 0.0F; }
#pragma unroll
                for (int i = 0; i < kFours; ++i) {
                    const float4 v = x[t * next + i * kLanes];
#pragma unroll
                    for (int r = 0; r < kHeld; ++r) { sum[r] = dot(w[r] + 4 * i, v, sum[r]); }
                }
#pragma unroll
                for (int r = 0; r < kHeld; ++r) {
                    if (r < held) { sums[r][t] = __fmaf_rn(sum[r], by[r], sums[r][t]); }
                }
            }
        } else {
            float4 in[T][kFours];
#pragma unroll
            for (int t = 0; t < T; ++t) {
#pragma unroll
                for (int i = 0; i < kFours; ++i) { in[t][i] = x[t * next + i * kLanes]; }
            }
#pragma unroll
            for (int r = 0; r < kHeld; ++r) {
                if (r >= held) { break; }
                float w[nf::kChunk];
                decode(r, c, w);
                const float by = scale(r);
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    float sum = 0.0F;
#pragma unroll
                    for (int i = 0; i < kFours; ++i) { sum = dot(w + 4 * i, in[t][i], sum); }
                    sums[r][t] = __fmaf_rn(sum, by, sums[r][t]);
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
            if (share == 0 && r < held) {
                p.out[t * p.out_stride + (p.places != nullptr ? p.places[first + r] : first + r)] =
                    sum;
            }
        }
    }
}

template <int T, bool kFive>
__global__ void __launch_bounds__(kThreads) nf_rows_kernel(Batch batch) {
    ninfer::pdl::arch_enter();
    const NfProduct& p = batch.item[blockIdx.y];
    const int band     = int(blockIdx.x);
    if (band * kBlockRows<T> >= p.matrix.rows) { return; }
    __shared__ float centroids[(kFive ? 32 : 16) * 32];
    if constexpr (kFive) {
        product_rows<5, T>(p, band, centroids);
    } else if (p.matrix.format == QType::NF4_G128_FP16) {
        product_rows<4, T>(p, band, centroids);
    } else {
        product_rows<3, T>(p, band, centroids);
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

template <int T>
void launch(const Batch& batch, int count, bool five, int most_rows, cudaStream_t stream) {
    const dim3 grid(blocks_for(most_rows, kBlockRows<T>), unsigned(count));
    five ? pdl::launch_arch(grid, kThreads, 0, stream, nf_rows_kernel<T, true>, batch)
         : pdl::launch_arch(grid, kThreads, 0, stream, nf_rows_kernel<T, false>, batch);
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
    // Columns in runs of eight and of four or fewer.
    for (int done = 0; done < columns;) {
        const int left = columns - done, step = left >= 8 ? 8 : std::min(left, 4);
        for (const bool five : {false, true}) {
            Batch batch;
            int count = 0, most = 0;
            const auto flush = [&] {
                if (count == 0) { return; }
                switch (step) {
                case 1:
                    launch<1>(batch, count, five, most, stream);
                    break;
                case 2:
                    launch<2>(batch, count, five, most, stream);
                    break;
                case 3:
                    launch<3>(batch, count, five, most, stream);
                    break;
                case 4:
                    launch<4>(batch, count, five, most, stream);
                    break;
                default:
                    launch<8>(batch, count, five, most, stream);
                    break;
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
