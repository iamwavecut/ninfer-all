// The BF16 projections of a few tokens: several matrices with one input in one launch, so that a
// decode step streams a layer's weights without a launch's ramp for each matrix.
#include "models/mistral5/device_math.cuh"

#include "core/device_launch.h"
#include "ops/hyper_connection/coded_bf16.cuh"
#include "ops/kv_cache/fp8_e4m3_row_codec.cuh"

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace ninfer::models::mistral5::kernels {
namespace {

constexpr int kRows = 32, kWarpRows = 4, kChunk = 256; // a block's rows, a warp's, a load's columns

struct Parts {
    Projection at[projection_parts];
    int count = 0;
};

// A row's storage: BF16 words, their 12-bit form (ops/hyper_connection/coded_bf16.cuh), or MXFP8.
enum class Form { Words, Coded, Mxfp8 };

// Eight columns of four rows: words() as BF16 words, values() (MXFP8) as four FP32 pairs.
template <Form F>
struct Columns;

template <>
struct Columns<Form::Words> {
    uint4 w[kWarpRows];

    __device__ __forceinline__ void load(const unsigned char* at, int r, int cols, int c,
                                         int lane) {
        w[r] = *reinterpret_cast<const uint4*>(at + std::int64_t(r) * cols * 2 + 512 * c +
                                               16 * lane);
    }

    __device__ __forceinline__ uint4 words(int r, int) const { return w[r]; }
};

template <>
struct Columns<Form::Coded> {
    uint2 low[kWarpRows];
    unsigned codes[kWarpRows];
    uint4 tail[kWarpRows];

    __device__ __forceinline__ void load(const unsigned char* at, int r, int cols, int c,
                                         int lane) {
        constexpr std::int64_t bytes = ops::detail::kCodedBytes<kChunk>;
        const auto* p = at + (std::int64_t(r) * (cols / kChunk) + c) * bytes;
        low[r]        = *reinterpret_cast<const uint2*>(p + 8 * lane);
        codes[r]      = *reinterpret_cast<const unsigned*>(p + kChunk + 4 * lane);
        tail[r]       = *reinterpret_cast<const uint4*>(p + kChunk / 2 * 3);
    }

    __device__ __forceinline__ uint4 words(int r, int lane) const {
        uint4 out = ops::detail::coded_words(low[r].x, low[r].y, codes[r],
                                             ops::detail::coded_base4(tail[r]));
        for (int k = 0; k < ops::detail::coded_exceptions(tail[r]); ++k) {
            const unsigned record = ops::detail::coded_exception(tail[r], k);
            const int index       = int(record & 511u) - 8 * lane;
            if (index < 0 || index >= 8) { continue; }
            unsigned& word  = index < 4 ? (index < 2 ? out.x : out.y) : (index < 6 ? out.z : out.w);
            const int shift = index & 1 ? 24 : 8;
            word            = (word & ~(0x7fu << shift)) | (record >> 9) << shift;
        }
        return out;
    }
};

// A code read as FP16 times 2^-8 (ops' x2m8 expansion) times its group's scale times 2^8 is the
// value exactly, as FP32: the value of the matrix's decoded BF16 word.
template <>
struct Columns<Form::Mxfp8> {
    uint2 codes[kWarpRows];
    unsigned scale[kWarpRows];

    __device__ __forceinline__ void load(const unsigned char* at, const unsigned char* scales,
                                         int row, int r, int cols, int c, int lane) {
        codes[r] = *reinterpret_cast<const uint2*>(at + std::int64_t(r) * cols + kChunk * c +
                                                   8 * lane);
        scale[r] = scales[std::int64_t(row) * (cols / 32) + kChunk / 32 * c + lane / 4];
    }

    __device__ __forceinline__ void values(int r, float2 (&v)[4]) const {
        const float s = __uint_as_float((scale[r] + 8u) << 23); // the exponent times 2^8
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned word = j < 2 ? codes[r].x : codes[r].y;
            const float2 x = __half22float2(ops::kv_cache_fp8_code2_to_half2_x2m8(word >> 16 * (j & 1)));
            v[j]           = {x.x * s, x.y * s};
        }
    }
};

// Warp w of a block holds four rows, each as 32 partial FP32 sums; lane l multiplies columns
// 8 l .. 8 l + 7 of every 256, the next 256 already on their way.
template <int N, Form F>
__device__ __forceinline__ void project_rows(const Projection& part, int first,
                                             const B* __restrict__ x, int cols, int n) {
    const int lane = threadIdx.x & 31, chunks = cols / kChunk;
    const std::int64_t row_bytes = F == Form::Coded ? chunks * ops::detail::kCodedBytes<kChunk>
                                   : F == Form::Mxfp8 ? std::int64_t(cols)
                                                      : std::int64_t(cols) * 2;
    const auto* w = static_cast<const unsigned char*>(part.weights.data) + first * row_bytes;
    const auto* v = reinterpret_cast<const uint4*>(x) + lane;

    struct Chunk {
        Columns<F> w;
        uint4 x[N];
    };

    const auto load = [&](Chunk& z, int c) {
        if (c >= chunks) { return; }
#pragma unroll
        for (int r = 0; r < kWarpRows; ++r) {
            if (first + r >= part.rows) { continue; }
            if constexpr (F == Form::Mxfp8) {
                z.w.load(w, static_cast<const unsigned char*>(part.weights.scales), first + r, r,
                         cols, c, lane);
            } else {
                z.w.load(w, r, cols, c, lane);
            }
        }
#pragma unroll
        for (int t = 0; t < N; ++t) {
            if (t < n) { z.x[t] = v[t * (cols / 8) + 32 * c]; }
        }
    };
    float sum[kWarpRows][N] = {};
    Chunk even{}, odd{};
    const auto add = [&](const Chunk& z, int c) {
        if (c >= chunks) { return; }
#pragma unroll
        for (int r = 0; r < kWarpRows; ++r) {
            float2 a, b, d, e;
            if constexpr (F == Form::Mxfp8) {
                float2 w[4];
                z.w.values(r, w);
                a = w[0], b = w[1], d = w[2], e = w[3];
            } else {
                const uint4 words = z.w.words(r, lane);
                a = pair_of(words.x), b = pair_of(words.y), d = pair_of(words.z), e = pair_of(words.w);
            }
#pragma unroll
            for (int t = 0; t < N; ++t) {
                const float2 p = pair_of(z.x[t].x), q = pair_of(z.x[t].y), s = pair_of(z.x[t].z),
                             u = pair_of(z.x[t].w);
                float f        = sum[r][t];
                f = fmaf(a.x, p.x, f), f = fmaf(a.y, p.y, f);
                f = fmaf(b.x, q.x, f), f = fmaf(b.y, q.y, f);
                f = fmaf(d.x, s.x, f), f = fmaf(d.y, s.y, f);
                f = fmaf(e.x, u.x, f), f = fmaf(e.y, u.y, f);
                sum[r][t] = f;
            }
        }
    };
    load(even, 0);
    load(odd, 1);
    for (int c = 0; c < chunks; c += 2) {
        Chunk now = even;
        load(even, c + 2);
        add(now, c);
        now = odd;
        load(odd, c + 3);
        add(now, c + 1);
    }
#pragma unroll
    for (int r = 0; r < kWarpRows; ++r) {
#pragma unroll
        for (int t = 0; t < N; ++t) {
            const float z = warp_sum(sum[r][t]);
            if (lane || t >= n || first + r >= part.rows) { continue; }
            const std::int64_t at = std::int64_t(t) * part.rows + first + r;
            if (part.fp32) {
                static_cast<float*>(part.out)[at] = z;
            } else {
                static_cast<B*>(part.out)[at] = __float2bfloat16_rn(z);
            }
        }
    }
}

// Block b: 32 rows of one matrix. Only a call with an MXFP8 part takes the kernel with the MXFP8
// reader, so that BF16 and 12-bit calls run the code they run without it.
template <int N, bool Mxfp8>
__global__ void __launch_bounds__(256)
    project_kernel(Parts parts, const B* __restrict__ x, int cols, int n) {
    int tile = blockIdx.x, which = 0;
    while (tile >= (parts.at[which].rows + kRows - 1) / kRows) {
        tile -= (parts.at[which++].rows + kRows - 1) / kRows;
    }
    const Projection& part = parts.at[which];
    const int first        = tile * kRows + (threadIdx.x >> 5) * kWarpRows;
    if (part.weights.coded) {
        project_rows<N, Form::Coded>(part, first, x, cols, n);
    } else if (Mxfp8 && part.weights.scales) {
        project_rows<N, Form::Mxfp8>(part, first, x, cols, n);
    } else {
        project_rows<N, Form::Words>(part, first, x, cols, n);
    }
}

template <bool Mxfp8>
void launch_projection(const Parts& parts, int blocks, bool coded, const B* x, int cols, int n,
                       cudaStream_t stream) {
    if (n == 1) {
        project_kernel<1, Mxfp8><<<blocks, 256, 0, stream>>>(parts, x, cols, n);
    } else if (n == 2 && !coded) { // on Blackwell the kernel for four reads 12-bit words faster
        project_kernel<2, Mxfp8><<<blocks, 256, 0, stream>>>(parts, x, cols, n);
    } else if (n <= 4) {
        project_kernel<4, Mxfp8><<<blocks, 256, 0, stream>>>(parts, x, cols, n);
    } else {
        project_kernel<8, Mxfp8><<<blocks, 256, 0, stream>>>(parts, x, cols, n);
    }
}

// MXFP8 values as BF16 words, eight a thread (exact: the converter stores no value outside BF16's).
__global__ void __launch_bounds__(256)
    mxfp8_words(const unsigned char* __restrict__ codes, const unsigned char* __restrict__ scales,
                std::int64_t eights, B* __restrict__ out) {
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= eights) { return; }
    const uint2 c  = reinterpret_cast<const uint2*>(codes)[i];
    const float s  = __uint_as_float((unsigned(scales[i / 4]) + 8u) << 23);
    unsigned w[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 x =
            __half22float2(ops::kv_cache_fp8_code2_to_half2_x2m8((j < 2 ? c.x : c.y) >> 16 * (j & 1)));
        w[j] = pack(x.x * s, x.y * s);
    }
    reinterpret_cast<uint4*>(out)[i] = {w[0], w[1], w[2], w[3]};
}

} // namespace

void project(const Projection* list, int count, const B* x, int cols, int n, cudaStream_t stream) {
    if (count < 1 || count > projection_parts || n < 1 || n > projection_tokens || cols % kChunk) {
        throw std::logic_error("Mistral 5 projections: invalid shape");
    }
    Parts parts;
    parts.count = count;
    int blocks  = 0;
    bool coded  = false, mxfp8 = false;
    for (int i = 0; i < count; ++i) {
        parts.at[i] = list[i];
        blocks += (list[i].rows + kRows - 1) / kRows;
        coded |= list[i].weights.coded;
        mxfp8 |= list[i].weights.scales != nullptr;
    }
    if (mxfp8) {
        launch_projection<true>(parts, blocks, coded, x, cols, n, stream);
    } else {
        launch_projection<false>(parts, blocks, coded, x, cols, n, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}

void decode(const Matrix& matrix, int first, int rows, int cols, B* out, cudaStream_t stream) {
    const auto* codes =
        static_cast<const unsigned char*>(matrix.data) + matrix_bytes(matrix, first, cols);
    const std::int64_t values = std::int64_t(rows) * cols;
    if (matrix.coded) {
        ops::detail::launch_coded_decode(kChunk, codes, values, out, stream);
        return;
    }
    if (!matrix.scales || cols % 32) { throw std::logic_error("Mistral 5: no encoded matrix"); }
    const auto eights = values / 8;
    mxfp8_words<<<unsigned((eights + 255) / 256), 256, 0, stream>>>(
        codes, static_cast<const unsigned char*>(matrix.scales) + std::int64_t(first) * cols / 32,
        eights, out);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::models::mistral5::kernels
