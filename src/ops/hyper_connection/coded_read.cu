#include "ops/hyper_connection/coded_bf16.cuh"
#include "ops/hyper_connection/column_groups.cuh"

#include "core/arena.h"
#include "core/device_launch.h"
#include "core/pdl_arch.cuh"

#include <cuda_fp16.h>

#include <stdexcept>
#include <type_traits>

namespace ninfer::ops::detail {
namespace {

constexpr int kStreams = 4;
// Hidden rows one up CTA takes.
constexpr int kUpRows = 8;

template <int Hidden>
struct Geometry {
    static constexpr int kHidden      = Hidden;
    static constexpr int kLowrank     = Hidden / 8;
    static constexpr int kWidth       = kStreams * Hidden;
    static constexpr int kBlock       = coded_bf16_block(kLowrank);
    static constexpr int kBytes       = coded_bf16_bytes(kBlock);
    static constexpr int kDownRowSize = kWidth / kBlock * kBytes;
    // A down CTA holds kDownRows rows, which share each activation load, 32 inputs a thread.
    static constexpr int kDownRows    = Hidden <= 2560 ? 4 : 2;
    static constexpr int kDownThreads = kWidth / 32;
    // An up CTA holds a warp's worth of gate rows (kUpRows of every stream), 64 inputs a thread.
    static constexpr int kUpParts   = kLowrank / 64;
    static constexpr int kUpThreads = kStreams * kUpRows * kUpParts;
    static_assert(kWidth % kBlock == 0 && kLowrank % kBlock == 0 && kBlock % 64 == 0);
    static_assert(kDownThreads % 32 == 0 && kDownThreads <= 1024);
};

__device__ __forceinline__ float sigmoid_f(float x) { return 1.0f / (1.0f + __expf(-x)); }

__device__ __forceinline__ float bf16_float(unsigned bits) { return __uint_as_float(bits << 16); }

// Eight BF16 words of coded_words as floats.
__device__ __forceinline__ void coded_values(const uint4& words, float (&out)[8]) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        out[2 * i]     = bf16_float(coded_word(words, i) & 0xffffu);
        out[2 * i + 1] = __uint_as_float(coded_word(words, i) & 0xffff0000u);
    }
}

// Values `first` .. `first` + 8 N of a block in registers, eight a uint4: their words with the
// block's exceptions, which most blocks lack, in place.
template <int N>
__device__ __forceinline__ void place_exceptions(uint4 (&words)[N], const uint4& tail, int first) {
    for (int k = 0; k < coded_exceptions(tail); ++k) {
        const unsigned record = coded_exception(tail, k);
        const int index       = static_cast<int>(record & 511u) - first;
        if (index < 0 || index >= 8 * N) { continue; }
        const int shift     = 16 * (index & 1) + 8;
        const unsigned mask = 0x7fu << shift, high = record >> 9 << shift;
#pragma unroll
        for (int i = 0; i < N; ++i) {
            const auto place = [&](unsigned& pair, int at) {
                if (index >> 1 == 4 * i + at) { pair = (pair & ~mask) | high; }
            };
            place(words[i].x, 0), place(words[i].y, 1), place(words[i].z, 2), place(words[i].w, 3);
        }
    }
}

__device__ __forceinline__ void load_f32x4(const float* p, float* out) {
    const float4 a = *reinterpret_cast<const float4*>(p);
    out[0] = a.x, out[1] = a.y, out[2] = a.z, out[3] = a.w;
}

__device__ __forceinline__ void load_f32x8(const float* p, float (&out)[8]) {
    const float4 a = *reinterpret_cast<const float4*>(p);
    const float4 b = *reinterpret_cast<const float4*>(p + 4);
    out[0] = a.x, out[1] = a.y, out[2] = a.z, out[3] = a.w;
    out[4] = b.x, out[5] = b.y, out[6] = b.z, out[7] = b.w;
}

// A warp's 256 vectors of four consecutive values of a row change hands in shared memory: lane l
// stores vectors 8 l + i and reads l + 32 i. Within each sixteen vectors, the 128 bytes that shared
// memory serves at once, a vector's place turns with the sixteen's number, so that both the stores
// and the reads of a warp spread evenly over them.
__device__ __forceinline__ int traded_vector(int v) { return (v & ~15) | ((v + (v >> 4)) & 15); }

// One block per G::kDownRows rows of [down; inject], a warp 1,024 consecutive inputs of every one.
// A lane loads and decodes 32 consecutive weights and then takes the warp's vectors l + 32 i of
// four, so that a warp's activation loads are contiguous. The weights arrive ahead of the wait for
// the normalized stack (core/pdl_arch.cuh).
template <class G, class Columns>
__global__ void __launch_bounds__(G::kDownThreads)
    coded_down_kernel(const float* __restrict__ normalized, const std::uint8_t* __restrict__ down,
                      const std::uint8_t* __restrict__ inject, int rows, float* __restrict__ low,
                      float* __restrict__ inject_weights, Columns columns) {
    constexpr int T     = Columns::kGroup;
    constexpr int kRows = G::kDownRows, kWarps = G::kDownThreads / 32, kParts = G::kBlock / 32;
    __shared__ float partial[Columns::kBuffers][kWarps][kRows][T];
    __shared__ uint2 traded[kWarps][256];
    const int row0  = static_cast<int>(blockIdx.x) * kRows;
    const int block = threadIdx.x / kParts, part = threadIdx.x % kParts;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    uint4 bytes[kRows][2], codes[kRows], tail[kRows];
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
        const int row = min(row0 + r, rows - 1);
        const std::uint8_t* p =
            (row < G::kLowrank
                 ? down + static_cast<std::int64_t>(row) * G::kDownRowSize
                 : inject + static_cast<std::int64_t>(row - G::kLowrank) * G::kDownRowSize) +
            block * G::kBytes;
        bytes[r][0] = ninfer::pdl::arch_load_weights(p + 32 * part);
        bytes[r][1] = ninfer::pdl::arch_load_weights(p + 32 * part + 16);
        codes[r]    = ninfer::pdl::arch_load_weights(p + G::kBlock + 16 * part);
        tail[r]     = ninfer::pdl::arch_load_weights(p + G::kBlock / 2 * 3);
    }
    uint4 words[kRows][4];
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
        const unsigned base4 = coded_base4(tail[r]);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint4& b = bytes[r][i >> 1];
            words[r][i]    = coded_words(coded_word(b, (i & 1) * 2), coded_word(b, (i & 1) * 2 + 1),
                                         coded_word(codes[r], i), base4);
        }
        place_exceptions(words[r], tail[r], 32 * part);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint4& w                                    = words[r][i];
            traded[warp][traded_vector(8 * lane + 2 * i)]     = make_uint2(w.x, w.y);
            traded[warp][traded_vector(8 * lane + 2 * i + 1)] = make_uint2(w.z, w.w);
        }
        __syncwarp();
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint2 a = traded[warp][traded_vector(lane + 64 * i)];
            const uint2 b = traded[warp][traded_vector(lane + 64 * i + 32)];
            words[r][i]   = make_uint4(a.x, a.y, b.x, b.y);
        }
        __syncwarp();
    }
    ninfer::pdl::arch_wait_release();
    const float* const xn = ninfer::pdl::arch_coherent(normalized);
    for (int group = 0; group < columns.groups(); ++group) {
        auto& sums          = partial[columns.buffer(group)];
        float acc[kRows][T] = {};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float v[kRows][8];
#pragma unroll
            for (int r = 0; r < kRows; ++r) { coded_values(words[r][i], v[r]); }
#pragma unroll
            for (int j = 0; j < T; ++j) {
                float x[8];
                const float* const from =
                    xn + columns.at(group, j) * G::kWidth + 1024 * warp + 4 * (lane + 64 * i);
                load_f32x4(from, x);
                load_f32x4(from + 128, x + 4);
#pragma unroll
                for (int r = 0; r < kRows; ++r) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) { acc[r][j] = fmaf(v[r][e], x[e], acc[r][j]); }
                }
            }
        }
        store_warp_sums(acc, sums[warp], lane);
        __syncthreads();
        if (threadIdx.x >= kRows * T) { continue; }
        const int r = threadIdx.x / T, j = threadIdx.x % T;
        const int row = row0 + r;
        if (row >= rows || !columns.holds(group, j)) { continue; }
        const std::int64_t t = columns.at(group, j);
        float v              = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) { v += sums[w][r][j]; }
        v /= kStreams;
        if (row < G::kLowrank) {
            low[t * G::kLowrank + row] = v * sigmoid_f(v);
        } else {
            inject_weights[t * kStreams + row - G::kLowrank] = 2.0f * sigmoid_f(v);
        }
    }
}

// One block per eight consecutive hidden indices: their gate rows of every stream, a thread 64
// consecutive inputs of a row, then mixed[d] = (1/n) sum_c sigmoid(gate_c) xn[c, d].
template <class G, class Columns>
__global__ void __launch_bounds__(G::kUpThreads)
    coded_up_kernel(const float* __restrict__ normalized, const float* __restrict__ low,
                    const std::uint8_t* __restrict__ up, __nv_bfloat16* __restrict__ mixed,
                    Columns columns) {
    constexpr int T      = Columns::kGroup;
    constexpr int kParts = G::kUpParts, kSubs = G::kBlock / 64;
    __shared__ float gates[kStreams][kUpRows][T][kParts];
    __shared__ __align__(16) float staged[T][G::kLowrank];
    const int c = threadIdx.x / (kUpRows * kParts), r = threadIdx.x / kParts % kUpRows;
    const int part = threadIdx.x % kParts, block = part / kSubs, sub = part % kSubs;
    const int d0 = static_cast<int>(blockIdx.x) * kUpRows;
    const std::uint8_t* p =
        up +
        (static_cast<std::int64_t>(c * G::kHidden + d0 + r) * (G::kLowrank / G::kBlock) + block) *
            G::kBytes;
    uint4 bytes[4], codes[2];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        bytes[i] = ninfer::pdl::arch_load_weights(p + 64 * sub + 16 * i);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        codes[i] = ninfer::pdl::arch_load_weights(p + G::kBlock + 32 * sub + 16 * i);
    }
    const uint4 tail     = ninfer::pdl::arch_load_weights(p + G::kBlock / 2 * 3);
    const unsigned base4 = coded_base4(tail);
    ninfer::pdl::arch_wait_release();
    normalized = ninfer::pdl::arch_coherent(normalized);
    low        = ninfer::pdl::arch_coherent(low);
    uint4 words[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint4& b = bytes[i >> 1];
        words[i]       = coded_words(coded_word(b, (i & 1) * 2), coded_word(b, (i & 1) * 2 + 1),
                                     coded_word(codes[i >> 2], i & 3), base4);
    }
    place_exceptions(words, tail, 64 * sub);
    for (int group = 0; group < columns.groups(); ++group) {
        // The group before has read its gates and inputs.
        if (group != 0) { __syncthreads(); }
        columns.template stage<G::kLowrank, kParts, G::kUpThreads>(low, group, &staged[0][0]);
        __syncthreads();
        float acc[T] = {};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float v[8];
            coded_values(words[i], v);
#pragma unroll
            for (int j = 0; j < T; ++j) {
                float x[8];
                load_f32x4(&staged[j][4 * staged_vector<kParts>(part, 2 * i)], x);
                load_f32x4(&staged[j][4 * staged_vector<kParts>(part, 2 * i + 1)], x + 4);
#pragma unroll
                for (int e = 0; e < 8; ++e) { acc[j] = fmaf(v[e], x[e], acc[j]); }
            }
        }
#pragma unroll
        for (int j = 0; j < T; ++j) { gates[c][r][j][part] = acc[j]; }
        __syncthreads();
        if (threadIdx.x >= kUpRows * T) { continue; }
        const int d = threadIdx.x / T, j = threadIdx.x % T;
        if (!columns.holds(group, j)) { continue; }
        const std::int64_t t = columns.at(group, j);
        float sum            = 0.0f;
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            float gate = 0.0f;
#pragma unroll
            for (int q = 0; q < kParts; ++q) { gate += gates[s][d][j][q]; }
            sum += sigmoid_f(gate) * normalized[t * G::kWidth + s * G::kHidden + d0 + d];
        }
        mixed[t * G::kHidden + d0 + d] = __float2bfloat16_rn(sum / kStreams);
    }
}

// A thread per 32 consecutive values.
template <int Block>
__global__ void __launch_bounds__(256)
    coded_decode_kernel(const unsigned char* __restrict__ coded, __nv_bfloat16* __restrict__ out,
                        std::int64_t runs) {
    const std::int64_t run = std::int64_t(blockIdx.x) * 256 + threadIdx.x;
    if (run < runs) { CodedRun<Block>::load(coded, run).store(out + run * 32); }
}

template <class F>
void with_geometry(int hidden, F&& f) {
    switch (hidden) {
    case 2048:
        return f(Geometry<2048>{});
    case 2560:
        return f(Geometry<2560>{});
    case 5120:
        return f(Geometry<5120>{});
    default:
        throw std::invalid_argument("hyper_connection: hidden must be 2048, 2560 or 5120");
    }
}

} // namespace

void launch_coded_down(int hidden, int tokens, const float* normalized, const void* down,
                       const void* inject, int rows, float* low, float* inject_out,
                       cudaStream_t stream) {
    with_geometry(hidden, [&](auto g) {
        with_columns(tokens, [&](auto columns) {
            using G = decltype(g);
            ninfer::pdl::launch_arch(
                dim3((rows + G::kDownRows - 1) / G::kDownRows), dim3(G::kDownThreads), 0, stream,
                coded_down_kernel<G, decltype(columns)>, normalized,
                static_cast<const std::uint8_t*>(down), static_cast<const std::uint8_t*>(inject),
                rows, low, inject_out, columns);
        });
    });
    CUDA_CHECK(cudaGetLastError());
}

void launch_coded_up(int hidden, int tokens, const float* normalized, const float* low,
                     const void* up, __nv_bfloat16* mixed, cudaStream_t stream) {
    with_geometry(hidden, [&](auto g) {
        with_columns(tokens, [&](auto columns) {
            using G = decltype(g);
            ninfer::pdl::launch_arch(dim3(G::kHidden / kUpRows), dim3(G::kUpThreads), 0, stream,
                                     coded_up_kernel<G, decltype(columns)>, normalized, low,
                                     static_cast<const std::uint8_t*>(up), mixed, columns);
        });
    });
    CUDA_CHECK(cudaGetLastError());
}

void launch_coded_decode(int block, const void* coded, std::int64_t values, __nv_bfloat16* out,
                         cudaStream_t stream) {
    const std::int64_t runs = values / 32;
    const auto grid         = static_cast<unsigned>((runs + 255) / 256);
    const auto* bytes       = static_cast<const std::uint8_t*>(coded);
    if (block == 256) {
        coded_decode_kernel<256><<<grid, 256, 0, stream>>>(bytes, out, runs);
    } else if (block == 320) {
        coded_decode_kernel<320><<<grid, 256, 0, stream>>>(bytes, out, runs);
    } else {
        throw std::invalid_argument("hyper_connection: 12-bit BF16 blocks hold 256 or 320 values");
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
