// The BF16 projections of a few tokens: several matrices with one input in one launch, so that a
// decode step streams a layer's weights without a launch's ramp for each matrix.
#include "models/mistral5/device_math.cuh"

#include "core/device_launch.h"
#include "ops/hyper_connection/coded_bf16.cuh"
#include "ops/kv_cache/fp8_e4m3_row_codec.cuh"
#include <cuda_fp16.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <utility>

namespace ninfer::models::mistral5::kernels {
namespace {

// The columns of a load.
constexpr int kChunk = 256;
// The tokens of a call whose input rows a warp holds in registers beside its weights; a block of a
// wider call stages them in shared memory (project_rows).
constexpr int kHeldTokens = 6;
// The chunks a block stages at once of input rows of more than kStagedBytes, the shared memory a
// block has without an opt-in.
constexpr int kRing                = 4;
constexpr std::size_t kStagedBytes = 48 << 10;
// Two rows a warp, in blocks of four warps with the input in registers, of eight with it staged.
template <int N>
constexpr int block_rows = N <= kHeldTokens ? 8 : 16;

__host__ __device__ constexpr bool stages_whole(int n, int cols) {
    return std::size_t(n) * cols * sizeof(B) <= kStagedBytes;
}

struct Parts {
    Projection at[projection_parts];
    int count = 0;
};

// A row's storage: BF16 words, their 12-bit form (ops/hyper_connection/coded_bf16.cuh), or MXFP8.
enum class Form { Words, Coded, Mxfp8 };

// The 12-bit words of a lane's eight columns with the block's exceptions among them put right.
__device__ __forceinline__ uint4 with_exceptions(uint4 out, const uint4& tail, int lane) {
    const int count = ops::detail::coded_exceptions(tail);
#pragma unroll 1
    for (int k = 0; k < count; ++k) {
        const unsigned record = ops::detail::coded_exception(tail, k);
        const int index       = int(record & 511u) - 8 * lane;
        if (index < 0 || index >= 8) { continue; }
        unsigned& word  = index < 4 ? (index < 2 ? out.x : out.y) : (index < 6 ? out.z : out.w);
        const int shift = index & 1 ? 24 : 8;
        word            = (word & ~(0x7fu << shift)) | (record >> 9) << shift;
    }
    return out;
}

// One row of a matrix: load() reads a lane's eight columns of chunk c, pairs() gives them in FP32.
template <Form F>
struct Row {
    struct Columns {
        uint2 low;
        unsigned codes;
        uint4 tail;
    };

    const unsigned char* at;

    __device__ __forceinline__ Row(const Matrix& w, int row, int cols)
        : at(static_cast<const unsigned char*>(w.data) +
             std::int64_t(row) * (cols / kChunk) * ops::detail::kCodedBytes<kChunk>) {}

    __device__ __forceinline__ Columns load(int c, int lane) const {
        const auto* p = at + c * ops::detail::kCodedBytes<kChunk>;
        return {*reinterpret_cast<const uint2*>(p + 8 * lane),
                *reinterpret_cast<const unsigned*>(p + kChunk + 4 * lane),
                *reinterpret_cast<const uint4*>(p + kChunk / 2 * 3)};
    }

    __device__ __forceinline__ static void pairs(const Columns& z, int lane, float2 (&v)[4]) {
        uint4 w =
            ops::detail::coded_words(z.low.x, z.low.y, z.codes, ops::detail::coded_base4(z.tail));
        w    = with_exceptions(w, z.tail, lane);
        v[0] = pair_of(w.x), v[1] = pair_of(w.y), v[2] = pair_of(w.z), v[3] = pair_of(w.w);
    }
};

template <>
struct Row<Form::Words> {
    using Columns = uint4;
    const unsigned char* at;

    __device__ __forceinline__ Row(const Matrix& w, int row, int cols)
        : at(static_cast<const unsigned char*>(w.data) + std::int64_t(row) * cols * 2) {}

    __device__ __forceinline__ Columns load(int c, int lane) const {
        return *reinterpret_cast<const uint4*>(at + 2 * kChunk * c + 16 * lane);
    }

    __device__ __forceinline__ static void pairs(const Columns& w, int, float2 (&v)[4]) {
        v[0] = pair_of(w.x), v[1] = pair_of(w.y), v[2] = pair_of(w.z), v[3] = pair_of(w.w);
    }
};

// A code read as FP16 times 2^-8 (ops' x2m8 expansion) times its group's scale times 2^8 is the
// value exactly, as FP32: the value of the matrix's decoded BF16 word.
template <>
struct Row<Form::Mxfp8> {
    struct Columns {
        uint2 codes;
        unsigned scale;
    };

    const unsigned char *at, *scales;

    __device__ __forceinline__ Row(const Matrix& w, int row, int cols)
        : at(static_cast<const unsigned char*>(w.data) + std::int64_t(row) * cols),
          scales(static_cast<const unsigned char*>(w.scales) + std::int64_t(row) * (cols / 32)) {}

    __device__ __forceinline__ Columns load(int c, int lane) const {
        return {*reinterpret_cast<const uint2*>(at + kChunk * c + 8 * lane),
                scales[kChunk / 32 * c + lane / 4]};
    }

    __device__ __forceinline__ static void pairs(const Columns& z, int, float2 (&v)[4]) {
        const float s = __uint_as_float((z.scale + 8u) << 23); // the exponent times 2^8
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned word = j < 2 ? z.codes.x : z.codes.y;
            const float2 x =
                __half22float2(ops::kv_cache_fp8_code2_to_half2_x2m8(word >> 16 * (j & 1)));
            v[j] = {x.x * s, x.y * s};
        }
    }
};

// Rows `first` and first + 1 of a matrix (past its last row, that one again, left out at the end),
// each as 32 partial FP32 sums a token; lane l multiplies columns 8 l .. 8 l + 7 of every 256, the
// next 256 already on their way. A call of up to kHeldTokens brings its input rows through
// registers as the weights. For more tokens they would crowd the weights out: the block copies the
// input rows to shared memory, where its warps read them, whole where they fit kStagedBytes, else
// two chunks ahead in a ring of kRing.
template <int N, Form F>
__device__ __forceinline__ void project_rows(const Projection& part, int first,
                                             const B* __restrict__ x, int cols) {
    constexpr bool kHeld = N <= kHeldTokens;
    const int lane = threadIdx.x & 31, chunks = cols / kChunk;
    const auto* inputs = reinterpret_cast<const uint4*>(x);

    extern __shared__ uint4 staged[]; // [chunk][token][lane]
    const bool whole = stages_whole(N, cols);
    const int mask   = whole ? ~0 : kRing - 1;
    const auto stage = [&](int from, int count) {
        for (int i = int(threadIdx.x); i < 32 * N * count; i += int(blockDim.x)) {
            const int c = from + i / (32 * N), t = i / 32 % N, l = i % 32;
            if (c < chunks) {
                staged[(c & mask) * 32 * N + 32 * t + l] = inputs[t * (cols / 8) + 32 * c + l];
            }
        }
    };

    struct Chunk {
        typename Row<F>::Columns w[2];
        uint4 x[kHeld ? N : 1]; // kHeld: each token's eight columns
    };

    const Row<F> rows[2] = {{part.weights, min(first, part.rows - 1), cols},
                            {part.weights, min(first + 1, part.rows - 1), cols}};
    const auto load      = [&](Chunk& z, int c) {
        if (c >= chunks) { return; }
        z.w[0] = rows[0].load(c, lane), z.w[1] = rows[1].load(c, lane);
        if constexpr (kHeld) {
#pragma unroll
            for (int t = 0; t < N; ++t) { z.x[t] = inputs[t * (cols / 8) + 32 * c + lane]; }
        }
    };
    float sum[2][N] = {};
    const auto add  = [&](const Chunk& z, int c) {
        float2 w[2][4];
        Row<F>::pairs(z.w[0], lane, w[0]);
        Row<F>::pairs(z.w[1], lane, w[1]);
#pragma unroll
        for (int t = 0; t < N; ++t) {
            const uint4 values =
                kHeld ? z.x[kHeld ? t : 0] : staged[(c & mask) * 32 * N + 32 * t + lane];
            const float2 y[4] = {pair_of(values.x), pair_of(values.y), pair_of(values.z),
                                 pair_of(values.w)};
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                float f = sum[r][t];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    f = fmaf(w[r][j].x, y[j].x, f), f = fmaf(w[r][j].y, y[j].y, f);
                }
                sum[r][t] = f;
            }
        }
    };
    Chunk even, odd;
    load(even, 0);
    load(odd, 1);
    if constexpr (!kHeld) {
        stage(0, whole ? chunks : 2);
        if (whole) { __syncthreads(); }
    }
    for (int c = 0;; c += 2) {
        if constexpr (!kHeld) {
            if (!whole) { // every warp has read the two chunks that the next two replace
                __syncthreads();
                stage(c + 2, 2);
            }
        }
        const Chunk now = even;
        load(even, c + 2);
        add(now, c);
        if (c + 1 >= chunks) { break; }
        const Chunk next = odd;
        load(odd, c + 3);
        add(next, c + 1);
        if (c + 2 >= chunks) { break; }
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
#pragma unroll
        for (int t = 0; t < N; ++t) {
            const float z = warp_sum(sum[r][t]);
            if (lane || first + r >= part.rows) { continue; }
            const std::int64_t at = std::int64_t(t) * part.rows + first + r;
            if (part.fp32) {
                static_cast<float*>(part.out)[at] = z;
            } else {
                static_cast<B*>(part.out)[at] = __float2bfloat16_rn(z);
            }
        }
    }
}

// Block b: block_rows rows of one matrix, all of one form, so that its threads meet the same
// barriers.
// All fixed matrices of a Nano step for 1, 4, 6, 8 and 16 tokens, ms, against two rows a warp with
// input rows staged up to 48 KiB and in registers past it, eight tokens a call: RTX 3090 7.4, 8.2,
// 8.9, 10.0 and 17.0 against 7.8, 8.5, 12.9, 13.2 and 26.0; RTX 4090 6.8, 7.0, 7.2, 7.6 and 9.1
// against 6.8, 7.2, 8.2, 8.3 and 15.9; RTX PRO 4000 10.2, 11.0, 11.8, 13.0 and 20.0 against 10.2,
// 11.3, 15.8, 16.5 and 32.2. With the input in registers 16 tokens took 41.9, 23.7 and 49.0 ms.
template <int N>
__global__ void __launch_bounds__(16 * block_rows<N>)
    project_kernel(Parts parts, const B* __restrict__ x, int cols) {
    constexpr int kRows = block_rows<N>;
    int tile = blockIdx.x, which = 0;
    while (tile >= (parts.at[which].rows + kRows - 1) / kRows) {
        tile -= (parts.at[which++].rows + kRows - 1) / kRows;
    }
    const Projection& part = parts.at[which];
    const int first        = tile * kRows + 2 * int(threadIdx.x >> 5);
    if (part.weights.coded) {
        project_rows<N, Form::Coded>(part, first, x, cols);
    } else if (part.weights.scales) {
        project_rows<N, Form::Mxfp8>(part, first, x, cols);
    } else {
        project_rows<N, Form::Words>(part, first, x, cols);
    }
}

template <int N>
void launch_projection(const Parts& parts, const B* x, int cols, cudaStream_t stream) {
    constexpr int kRows = block_rows<N>;
    int blocks          = 0;
    for (int i = 0; i < parts.count; ++i) { blocks += (parts.at[i].rows + kRows - 1) / kRows; }
    const std::size_t staged =
        N <= kHeldTokens ? 0 : sizeof(B) * N * (stages_whole(N, cols) ? cols : kRing * kChunk);
    project_kernel<N><<<blocks, 16 * kRows, staged, stream>>>(parts, x, cols);
}

// MXFP8 values as BF16 words, eight a thread (exact: the converter stores no value outside BF16's).
__global__ void __launch_bounds__(256)
    mxfp8_words(const unsigned char* __restrict__ codes, const unsigned char* __restrict__ scales,
                std::int64_t eights, B* __restrict__ out) {
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= eights) { return; }
    const uint2 c = reinterpret_cast<const uint2*>(codes)[i];
    const float s = __uint_as_float((unsigned(scales[i / 4]) + 8u) << 23);
    unsigned w[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 x = __half22float2(
            ops::kv_cache_fp8_code2_to_half2_x2m8((j < 2 ? c.x : c.y) >> 16 * (j & 1)));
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
    std::copy_n(list, count, parts.at);
    static constexpr auto launches = []<int... N>(std::integer_sequence<int, N...>) {
        return std::array{launch_projection<N + 1>...};
    }(std::make_integer_sequence<int, projection_tokens>{});
    launches[std::size_t(n - 1)](parts, x, cols, stream);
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

namespace {

// ggml's Q8_0 rounding, a warp a 32-value block: the block's largest magnitude over 127 as the
// binary16 scale, each value times the FP32 scale's reciprocal rounded half away from zero.
__global__ void round_q8_0_kernel(const B* x, std::int64_t blocks, unsigned char* out) {
    const std::int64_t block = (std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
    if (block >= blocks) { return; }
    const int lane = int(threadIdx.x % 32);
    const float v  = __bfloat162float(x[block * 32 + lane]);
    float most     = fabsf(v);
    for (int o = 16; o; o /= 2) { most = fmaxf(most, __shfl_xor_sync(~0U, most, o)); }
    const float d    = most / 127.F;
    const float inv  = d != 0.F ? 1.F / d : 0.F;
    unsigned char* q = out + block * 34;
    if (lane == 0) { *reinterpret_cast<__half*>(q) = __float2half_rn(d); }
    reinterpret_cast<signed char*>(q + 2)[lane] = static_cast<signed char>(roundf(v * inv));
}

} // namespace

void round_q8_0(const B* x, std::int64_t values, void* out, cudaStream_t stream) {
    const std::int64_t blocks = values / 32;
    if (values % 32 || blocks == 0) {
        throw std::logic_error("Mistral 5: Q8_0 rows need whole 32-value blocks");
    }
    round_q8_0_kernel<<<unsigned((blocks + 7) / 8), 256, 0, stream>>>(
        x, blocks, static_cast<unsigned char*>(out));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::models::mistral5::kernels
