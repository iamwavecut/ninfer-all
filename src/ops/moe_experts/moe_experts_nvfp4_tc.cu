// ninfer::ops - a decode call's NVFP4 expert banks on the BF16 tensor cores (contract in
// include/ninfer/ops/moe_experts.h, the kernels' in moe_experts_nvfp4_tc.h).
//
// An NVFP4 weight is an E2M1 code times its sub-block's E4M3 scale: three significant bits times
// four, so the product is a BF16 value exactly. A thread decodes the weights it owns to BF16 pairs
// and feeds them to mma.m16n8k16 with the tokens' BF16 inputs as the other operand: no activation
// is quantized, and each row's sum is an FP32 tensor-core sum of exact products. The product does
// not care in which order a row's values meet the inputs', so a thread owns whole 64-value blocks
// of its two rows (block b of a row belongs to the thread with b % 4 == lane % 4) and reads them as
// stored; the inputs come in the order the code bytes pair the values (nvfp4_tc_prep), the down
// kernel's from the up kernel's store. RTX 50-series cards convert codes and multiply BF16 pairs in
// one instruction each; older tensor-core cards form the same BF16 operands through FP32.
#include "moe_experts_nvfp4_tc.h"

#include "core/device_launch.h"
#include "core/pdl_arch.cuh"
#include "ops/common/fixed_point.cuh"
#include "ops/common/silu.h"
#include "ops/linear/nvfp4/nvfp4_codec.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace ninfer::ops::detail {
namespace {

constexpr int kTokens     = 8;  // a decode call's
constexpr int kSlots      = 80; // its slots: eight tokens of ten routes
constexpr int kBlockBytes = 36; // an NVFP4 block: four scale bytes, 32 code bytes
constexpr int kUpWarps    = 4;
constexpr int kUpRows     = 8; // middle rows a block: its gate rows and its up rows
constexpr int kDownWarps  = 8;
constexpr int kDownRows   = 16;

// Half blocks (32 values of each of its two rows) a thread takes of rows of k values.
template <int K>
inline constexpr int kHalves = 2 * ((K / 64 + 3) / 4);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

__device__ __forceinline__ void mma_bf16(float (&d)[4], std::uint32_t a0, std::uint32_t a1,
                                         std::uint32_t a2, std::uint32_t a3, std::uint32_t b0,
                                         std::uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, "
                 "{%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// One half block of a thread's two rows. A dead half (past the row's blocks) has zero scales.
struct FragW {
    std::uint32_t wa[4], wb[4]; // code words of the lane's first and second row
    std::uint32_t sa, sb;       // their two scale bytes
};

// Loads of stored weights, issued where they are written: a kernel reads its first weights ahead
// of its grid dependency wait (core/pdl_arch.cuh).
__device__ __forceinline__ std::uint32_t weight_u32(const void* p) {
    std::uint32_t v;
    asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ std::uint32_t weight_u16(const void* p) {
    std::uint16_t v;
    asm volatile("ld.global.u16 %0, [%1];" : "=h"(v) : "l"(p));
    return v;
}

// A row as stored.
struct StoredRow {
    const std::uint8_t* row;
    __device__ __forceinline__ std::uint32_t u16(int at) const { return weight_u16(row + at); }
    __device__ __forceinline__ std::uint32_t u32(int at) const { return weight_u32(row + at); }
};

// A row copied to shared memory.
struct StagedRow {
    const std::uint8_t* row;
    __device__ __forceinline__ std::uint32_t u16(int at) const {
        return *reinterpret_cast<const std::uint16_t*>(row + at);
    }
    __device__ __forceinline__ std::uint32_t u32(int at) const {
        return *reinterpret_cast<const std::uint32_t*>(row + at);
    }
};

// A row of `Bytes` copied to shared memory `turn` bytes around: its byte b lies at
// (b + turn) % Bytes. Eight rows a whole number of 128-byte bank cycles apart, each a vector
// further around than the one before, put the same bytes of the eight in eight banks.
template <int Bytes>
struct TurnedRow {
    std::uint8_t* row;
    int turn;
    __device__ __forceinline__ std::uint8_t* at(int byte) const {
        const int moved = byte + turn;
        return row + (moved >= Bytes ? moved - Bytes : moved);
    }
    __device__ __forceinline__ std::uint32_t u16(int byte) const {
        return *reinterpret_cast<const std::uint16_t*>(at(byte));
    }
    __device__ __forceinline__ std::uint32_t u32(int byte) const {
        return *reinterpret_cast<const std::uint32_t*>(at(byte));
    }
};

// Half q of lane-in-group t: half q % 2 of block t + 4 (q / 2).
template <int K, class Row>
__device__ __forceinline__ void load_weights(FragW& f, const Row& row_a, const Row& row_b, int t,
                                             int q) {
    constexpr int kBlocks = K / 64;
    const int b = t + 4 * (q >> 1), h = q & 1;
    const bool live = q < kHalves<K> && b < kBlocks;
    const int at    = kBlockBytes * (live ? b : kBlocks - 1);
    const std::uint32_t sa = row_a.u16(at + 2 * h);
    const std::uint32_t sb = row_b.u16(at + 2 * h);
    f.sa            = live ? sa : 0u;
    f.sb            = live ? sb : 0u;
    const int codes = at + 4 + 16 * h;
#    pragma unroll
    for (int i = 0; i < 4; ++i) {
        f.wa[i] = row_a.u32(codes + 4 * i);
        f.wb[i] = row_b.u32(codes + 4 * i);
    }
}

// A staged copy's load: read-only data past the L1 cache on sm_90+ (256-byte L2 fetches).
__device__ __forceinline__ uint4 stage_load(const std::uint8_t* from) {
#    if __CUDA_ARCH__ >= 900
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(from));
    return v;
#    else
    return __ldg(reinterpret_cast<const uint4*>(from));
#    endif
}

// The same half of a column's inputs: 32 values, pairs in code-byte order; zeros without a column.
template <int K>
__device__ __forceinline__ void load_inputs(std::uint32_t (&out)[16], const std::uint32_t* x, int t,
                                            int q) {
    constexpr int kBlocks = K / 64;
    const int b = t + 4 * (q >> 1), h = q & 1;
    if (x != nullptr && q < kHalves<K> && b < kBlocks) {
        const auto* xp = reinterpret_cast<const uint4*>(x + 32 * b + 16 * h);
#    pragma unroll
        for (int v = 0; v < 4; ++v) {
            const uint4 quad = xp[v];
            out[4 * v] = quad.x, out[4 * v + 1] = quad.y, out[4 * v + 2] = quad.z,
                    out[4 * v + 3] = quad.w;
        }
    } else {
#pragma unroll
        for (int v = 0; v < 16; ++v) { out[v] = 0u; }
    }
}

// The 32 weights of a half block as 16 BF16 pairs: code byte p's two values times the scale of
// its sub-block (bytes 0 .. 7 the first scale, 8 .. 15 the second).
#    if __CUDA_ARCH__ >= 1000
__device__ __forceinline__ void decode_half(const std::uint32_t (&words)[4], std::uint32_t scales,
                                            std::uint32_t (&out)[16]) {
    std::uint32_t pair;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(pair) : "h"(static_cast<std::uint16_t>(scales)));
    const float2 scale = __half22float2(*reinterpret_cast<const __half2*>(&pair));
    const __nv_bfloat162 first  = __float2bfloat162_rn(scale.x);
    const __nv_bfloat162 second = __float2bfloat162_rn(scale.y);
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        std::uint32_t codes[4];
        asm("{\n"
            ".reg .b8 b0, b1, b2, b3;\n"
            "mov.b32 {b0, b1, b2, b3}, %4;\n"
            "cvt.rn.bf16x2.e2m1x2 %0, b0;\n"
            "cvt.rn.bf16x2.e2m1x2 %1, b1;\n"
            "cvt.rn.bf16x2.e2m1x2 %2, b2;\n"
            "cvt.rn.bf16x2.e2m1x2 %3, b3;\n"
            "}"
            : "=r"(codes[0]), "=r"(codes[1]), "=r"(codes[2]), "=r"(codes[3])
            : "r"(words[w]));
        const __nv_bfloat162 scale2 = w < 2 ? first : second;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const __nv_bfloat162 value =
                __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&codes[i]), scale2);
            out[4 * w + i] = *reinterpret_cast<const std::uint32_t*>(&value);
        }
    }
}
#    else
__device__ __forceinline__ void decode_half(const std::uint32_t (&words)[4], std::uint32_t scales,
                                            std::uint32_t (&out)[16]) {
    // The table holds each scale's half (llama.cpp's ue4m3 reading of doubled codes).
    const float first  = 2.0f * kNvfp4E4M3ScaleA16[scales & 0xFFu];
    const float second = 2.0f * kNvfp4E4M3ScaleA16[(scales >> 8) & 0xFFu];
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const float scale = w < 2 ? first : second;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 code = decode_nvfp4_e2m1x2(static_cast<std::uint8_t>(words[w] >> (8 * i)));
            const __nv_bfloat162 value = __floats2bfloat162_rn(code.x * scale, code.y * scale);
            out[4 * w + i] = *reinterpret_cast<const std::uint32_t*>(&value);
        }
    }
}
#    endif

// A half block's eight products: lane (g, t) holds rows g and g + 8 and column g; product i takes
// its code bytes 2 i and 2 i + 1 and the inputs' same pairs.
__device__ __forceinline__ void mma_frag(const FragW& f, const std::uint32_t (&x)[16],
                                         float (&d)[4]) {
    std::uint32_t a[16], b[16];
    decode_half(f.wa, f.sa, a);
    decode_half(f.wb, f.sb, b);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        mma_bf16(d, a[2 * i], b[2 * i], a[2 * i + 1], b[2 * i + 1], x[2 * i], x[2 * i + 1]);
    }
}

#endif // __CUDA_ARCH__ >= 800

__global__ void nvfp4_tc_prep_kernel(Nvfp4TcPrepArgs p) {
    ninfer::pdl::arch_enter();
    const int threads = int(gridDim.x * blockDim.x);
    const int index   = int(blockIdx.x * blockDim.x + threadIdx.x);
    const int half    = p.k / 2;
    for (int i = index; i < p.tokens * half; i += threads) {
        const int token = i / half, pair = i % half;
        const int value = 64 * (pair / 32) + 16 * ((pair % 32) / 8) + pair % 8;
        const auto* x   = reinterpret_cast<const std::uint16_t*>(p.m) + std::int64_t(token) * p.k;
        p.permuted[i]   = std::uint32_t(x[value]) | (std::uint32_t(x[value + 8]) << 16);
    }
    if (p.zero != nullptr) {
        for (int i = index; i < p.zero_count; i += threads) { p.zero[i] = 0; }
    }
}

// Where the up kernel stores middle row r: value q of a 16-value group at 2 (q % 8) + q / 8.
__device__ __forceinline__ int permuted_row(int r) {
    return (r & ~15) | (2 * (r & 7) + ((r >> 3) & 1));
}

// Staged: a block's threads copy its rows to shared memory 16 bytes each (a warp's instruction
// four whole cache lines), every load of a thread in flight before its first store, and read their
// halves from there. Read as stored, a warp's instruction takes 128 bytes from sixteen lines of
// eight rows.
template <int K, bool Staged>
__launch_bounds__(kUpWarps * 32, 6) __global__ void nvfp4_tc_up_kernel(Nvfp4TcUpArgs p) {
    // The router's ids are whole behind the wait; the down kernel may then become resident and
    // read its weights (it waits for this grid before it reads the middles).
    ninfer::pdl::arch_wait_release();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int kIters   = (kHalves<K> + kUpWarps - 1) / kUpWarps;
    constexpr bool kStaged = Staged;
    constexpr int kRow     = K / 64 * kBlockBytes; // a row's bytes
    constexpr int kTile    = kUpRows * kRow / 16;  // the vectors of a matrix's rows
    static_assert(!kStaged || kRow % 128 == 0, "staged rows are whole bank cycles");
    __shared__ uint4 stage[kStaged ? 2 * kTile : 1];
    __shared__ float sums[kStaged ? 1 : kUpWarps][32][4];
    __shared__ int pair_of[kTokens], expert_shared, owner;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int slot   = blockIdx.y;
    const int tokens = p.slots / p.per_token;
    if (warp == 0) {
        // The slot serves its expert when no earlier slot holds it; lane n finds token n's pair.
        const int e = p.ids[slot];
        bool first  = e >= 0;
        for (int base = 0; base < slot; base += 32) {
            const int q = base + lane;
            if (__any_sync(0xFFFFFFFFu, q < slot && p.ids[q] == e)) { first = false; }
        }
        int pair = -1;
        if (first && lane < tokens) {
            for (int j = 0; j < p.per_token; ++j) {
                if (p.ids[lane * p.per_token + j] == e) { pair = lane * p.per_token + j; }
            }
        }
        if (lane < kTokens) { pair_of[lane] = pair; }
        if (lane == 0) {
            expert_shared = e;
            owner         = first ? 1 : 0;
        }
    }
    __syncthreads();
    if (owner == 0) { return; }
    const int expert = expert_shared;
    const int row    = blockIdx.x * kUpRows + g;
    const std::uint32_t* x =
        g < tokens && pair_of[g] >= 0 ? p.permuted + std::int64_t(g) * (K / 2) : nullptr;
    // Every half of the thread's rows is in flight before the first product.
    FragW w[kIters];
    std::uint32_t next[16];
    // Row g of the staged gate rows lies g vectors around, and so does the up row.
    const TurnedRow<kRow> gate_staged{reinterpret_cast<std::uint8_t*>(stage) + g * kRow, 16 * g};
    const TurnedRow<kRow> up_staged{
        reinterpret_cast<std::uint8_t*>(stage) + (kUpRows + g) * kRow, 16 * g};
    if constexpr (kStaged) {
        const std::int64_t first_row = std::int64_t(blockIdx.x) * kUpRows * p.row_bytes;
        const std::uint8_t* gate_rows = p.gate[expert] + first_row;
        const std::uint8_t* up_rows   = p.up[expert] + first_row;
        constexpr int kThreads = kUpWarps * 32;
        constexpr int kCopies  = (2 * kTile + kThreads - 1) / kThreads;
        uint4 held[kCopies];
        const auto place = [&](int v) {
            const int matrix = v >= kTile ? 1 : 0, u = v - matrix * kTile;
            const int r = u / (kRow / 16), c = u - r * (kRow / 16);
            return stage + matrix * kTile + r * (kRow / 16) +
                   (c + r >= kRow / 16 ? c + r - kRow / 16 : c + r);
        };
#    pragma unroll
        for (int j = 0; j < kCopies; ++j) {
            const int v = int(threadIdx.x) + kThreads * j;
            if (v < 2 * kTile) {
                const std::uint8_t* from =
                    (v >= kTile ? up_rows + 16 * (v - kTile) : gate_rows + 16 * v);
                held[j] = stage_load(from);
            }
        }
        load_inputs<K>(next, x, t, warp);
#    pragma unroll
        for (int j = 0; j < kCopies; ++j) {
            const int v = int(threadIdx.x) + kThreads * j;
            if (v < 2 * kTile) { *place(v) = held[j]; }
        }
        __syncthreads();
#    pragma unroll
        for (int it = 0; it < kIters; ++it) {
            load_weights<K>(w[it], gate_staged, up_staged, t, warp + kUpWarps * it);
        }
    } else {
        const StoredRow gate_row{p.gate[expert] + std::int64_t(row) * p.row_bytes};
        const StoredRow up_row{p.up[expert] + std::int64_t(row) * p.row_bytes};
#    pragma unroll
        for (int it = 0; it < kIters; ++it) {
            load_weights<K>(w[it], gate_row, up_row, t, warp + kUpWarps * it);
        }
        load_inputs<K>(next, x, t, warp);
    }
    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int it = 0; it < kIters; ++it) {
        std::uint32_t current[16];
#    pragma unroll
        for (int v = 0; v < 16; ++v) { current[v] = next[v]; }
        if (it + 1 < kIters) { load_inputs<K>(next, x, t, warp + kUpWarps * (it + 1)); }
        mma_frag(w[it], current, d);
    }
    // A staged block keeps a thread's sums where the codes of its first half lay in the gate row:
    // only that thread read them.
    const auto kept = [&](int of_warp, int v) {
        return reinterpret_cast<float*>(gate_staged.at(
            kBlockBytes * (t + 4 * (of_warp >> 1)) + 4 + 16 * (of_warp & 1) + 4 * v));
    };
#pragma unroll
    for (int v = 0; v < 4; ++v) {
        if constexpr (kStaged) {
            *kept(warp, v) = d[v];
        } else {
            sums[warp][lane][v] = d[v];
        }
    }
    __syncthreads();
    if (warp != 0) { return; }
    // Lane (g, t): d[0], d[1] the gate row's sums of tokens 2 t and 2 t + 1, d[2], d[3] the up row's.
    float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int w = 0; w < kUpWarps; ++w) {
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            if constexpr (kStaged) {
                s[v] += *kept(w, v);
            } else {
                s[v] += sums[w][lane][v];
            }
        }
    }
    const bool scaled      = p.scales != nullptr;
    const float gate_scale = scaled ? p.scales[3 * expert] : 1.0f;
    const float up_scale   = scaled ? p.scales[3 * expert + 1] : 1.0f;
    const int at           = permuted_row(row);
#pragma unroll
    for (int c = 0; c < 2; ++c) {
        const int token = 2 * t + c;
        if (token >= tokens || pair_of[token] < 0) { continue; }
        // The multipliers and SiLU as swiglu_kernel applies them (moe_experts_gguf).
        const float middle = scaled ? portable_silu(s[c] * gate_scale) * (s[2 + c] * up_scale)
                                    : portable_silu(s[c]) * s[2 + c];
        p.middle[std::int64_t(pair_of[token]) * p.rows + at] = __float2bfloat16(middle);
    }
#endif
}

template <int K, bool Staged>
__launch_bounds__(kDownWarps * 32) __global__ void nvfp4_tc_down_kernel(Nvfp4TcDownArgs p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int Q        = kHalves<K>;
    constexpr int kWarps   = kDownWarps;
    constexpr bool kStaged = Staged;
    // A staged row takes one vector more than its own, which puts the eight rows of a warp's
    // lanes in eight banks.
    constexpr int kRowVectors = K / 64 * kBlockBytes / 16;
    constexpr int kStride     = kRowVectors + 1;
    static_assert(!kStaged || ((K / 64 * kBlockBytes) % 16 == 0 && (4 * kStride) % 8 == 4),
                  "staged rows are whole vectors, an odd number of them apart");
    __shared__ uint4 stage[kStaged ? kWarps : 1][kStaged ? kDownRows * kStride : 1];
    __shared__ unsigned long long totals[kStaged ? 1 : kWarps][32][4];
    using Id   = std::conditional_t<kStaged, short, int>;
    using Pair = std::conditional_t<kStaged, signed char, int>;
    __shared__ Id routed[kSlots], experts[kSlots];
    __shared__ Pair pair_of[kSlots][kTokens];
    __shared__ int unique;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, t = lane & 3;
    if (warp == 0) {
        // The slots that serve an expert, in order, each with its tokens' pairs, as the up kernel
        // takes them. The ids are the router's: the up kernel released this grid behind its own
        // wait for them, so they are whole before this grid's wait.
        for (int y = lane; y < p.slots; y += 32) {
            int e;
            asm volatile("ld.global.s32 %0, [%1];" : "=r"(e) : "l"(p.ids + y));
            routed[y] = static_cast<Id>(e);
        }
        __syncwarp();
        int count = 0;
        for (int base = 0; base < p.slots; base += 32) {
            const int y = base + lane;
            const int e = y < p.slots ? routed[y] : -1;
            bool first  = e >= 0;
            for (int q = 0; q < y && first; ++q) {
                if (routed[q] == e) { first = false; }
            }
            const unsigned set = __ballot_sync(0xFFFFFFFFu, first);
            if (first) {
                const int at = count + __popc(set & ((1u << lane) - 1u));
                experts[at]  = static_cast<Id>(e);
                for (int token = 0; token < kTokens; ++token) {
                    int pair = -1;
                    if (token < p.tokens) {
                        for (int j = 0; j < p.per_token; ++j) {
                            if (routed[token * p.per_token + j] == e) {
                                pair = token * p.per_token + j;
                            }
                        }
                    }
                    pair_of[at][token] = static_cast<Pair>(pair);
                }
            }
            count += __popc(set);
        }
        if (lane == 0) { unique = count; }
    }
    __syncthreads();
    const int count = unique;
    const int row0  = blockIdx.x * kDownRows;
    // Warp w takes experts w, w + kDownWarps, ... one after another: every half of an expert's
    // rows in flight together, the next expert's behind the current one's products.
    const int first = warp;
    const int mine  = count > warp ? (count - warp + kWarps - 1) / kWarps : 0;
    const auto load = [&](int n, FragW(&w)[Q]) {
        const StoredRow rows{p.table[experts[first + kWarps * n]] +
                             std::int64_t(row0 + g) * p.row_bytes};
        const StoredRow far{rows.row + 8 * p.row_bytes};
#    pragma unroll
        for (int q = 0; q < Q; ++q) { load_weights<K>(w[q], rows, far, t, q); }
    };
    // Staged: the warp's expert's sixteen rows, 16 bytes a lane; the lanes then read their halves.
    constexpr int kCopies = kDownRows * kRowVectors / 32;
    uint4 held[kCopies];
    const auto copy = [&](int n) {
        const std::uint8_t* rows =
            p.table[experts[first + kWarps * n]] + std::int64_t(row0) * p.row_bytes;
#    pragma unroll
        for (int j = 0; j < kCopies; ++j) {
            held[j] = stage_load(rows + 16 * (lane + 32 * j));
        }
    };
    const auto take = [&](FragW(&w)[Q]) {
#    pragma unroll
        for (int j = 0; j < kCopies; ++j) {
            const int v                      = lane + 32 * j;
            stage[warp][v + v / kRowVectors] = held[j];
        }
        __syncwarp();
        const auto* bytes = reinterpret_cast<const std::uint8_t*>(stage[warp]);
        const StagedRow rows{bytes + g * (16 * kStride)};
        const StagedRow far{bytes + (g + 8) * (16 * kStride)};
#    pragma unroll
        for (int q = 0; q < Q; ++q) { load_weights<K>(w[q], rows, far, t, q); }
        __syncwarp();
    };
    FragW next[Q];
    if (mine > 0) {
        if constexpr (kStaged) {
            copy(0);
        } else {
            load(0, next);
        }
    }
    // The first expert's weights are stored data; the middles are the up grid's.
    ninfer::pdl::arch_wait_release();
    const auto* const middle =
        reinterpret_cast<const std::uint32_t*>(ninfer::pdl::arch_coherent(p.middle));
    const float* const weights  = ninfer::pdl::arch_coherent(p.weights);
    unsigned long long total[4] = {0, 0, 0, 0};
    const auto products         = [&](int u, const FragW(&w)[Q]) {
        const int pair         = g < p.tokens ? pair_of[u][g] : -1;
        const std::uint32_t* x = pair >= 0 ? middle + std::int64_t(pair) * (K / 2) : nullptr;
        float d[4]             = {0.0f, 0.0f, 0.0f, 0.0f};
#    pragma unroll
        for (int q = 0; q < Q; ++q) {
            std::uint32_t inputs[16];
            load_inputs<K>(inputs, x, t, q);
            mma_frag(w[q], inputs, d);
        }
        // The expert's rows are whole: lane (g, t) holds rows g and g + 8 of tokens 2 t, 2 t + 1.
        const bool scaled = p.scales != nullptr;
        const float scale = scaled ? p.scales[3 * experts[u] + 2] : 1.0f;
#    pragma unroll
        for (int v = 0; v < 4; ++v) {
            const int token = 2 * t + (v & 1);
            const int pv    = token < p.tokens ? pair_of[u][token] : -1;
            if (pv >= 0) {
                total[v] += static_cast<unsigned long long>(
                    fixed_product(scaled ? d[v] * scale : d[v], weights[pv]));
            }
        }
    };
#    pragma unroll 1
    for (int n = 0; n < mine; ++n) {
        FragW current[Q];
        if constexpr (kStaged) {
            take(current);
            if (n + 1 < mine) { copy(n + 1); }
        } else {
#    pragma unroll
            for (int q = 0; q < Q; ++q) { current[q] = next[q]; }
            if (n + 1 < mine) { load(n + 1, next); }
        }
        products(first + kWarps * n, current);
    }
    // A staged block keeps a thread's totals where the codes of its first block lay in its warp's
    // rows: eight words that only it read.
    const auto kept = [&](int of_warp) {
        return reinterpret_cast<std::uint32_t*>(stage[of_warp]) + g * (4 * kStride) + 9 * t + 1;
    };
#pragma unroll
    for (int v = 0; v < 4; ++v) {
        if constexpr (kStaged) {
            kept(warp)[2 * v]     = static_cast<std::uint32_t>(total[v]);
            kept(warp)[2 * v + 1] = static_cast<std::uint32_t>(total[v] >> 32);
        } else {
            totals[warp][lane][v] = total[v];
        }
    }
    __syncthreads();
    if (warp != 0) { return; }
#pragma unroll
    for (int v = 0; v < 4; ++v) {
        const int token = 2 * t + (v & 1);
        const int row   = row0 + g + 8 * (v >> 1);
        if (token >= p.tokens || row >= p.rows) { continue; }
        unsigned long long sum = 0;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            if constexpr (kStaged) {
                sum += static_cast<unsigned long long>(kept(w)[2 * v]) |
                       (static_cast<unsigned long long>(kept(w)[2 * v + 1]) << 32);
            } else {
                sum += totals[w][lane][v];
            }
        }
        atomicAdd(p.fixed + std::int64_t(token) * p.rows + row, sum);
    }
#endif
}

void require(bool condition, const char* message) {
    if (!condition) { throw std::invalid_argument(std::string("nvfp4 tensor-core experts: ") + message); }
}

bool whole(int k, int rows, std::int64_t row_bytes) {
    return ((k == 2048 && rows == 512) || (k == 2560 && rows == 640)) &&
           row_bytes == std::int64_t(k / 64) * kBlockBytes;
}

} // namespace

bool nvfp4_tc_device() {
    // Per device: 0 unknown, 1 before sm_80, 2 sm_80 or newer.
    static std::array<std::atomic<int>, 64> tier{};
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= int(tier.size())) {
        (void)cudaGetLastError();
        return false;
    }
    int known = tier[std::size_t(device)].load(std::memory_order_relaxed);
    if (known == 0) {
        int major = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        known = major >= 8 ? 2 : 1;
        tier[std::size_t(device)].store(known, std::memory_order_relaxed);
    }
    return known == 2;
}

void nvfp4_tc_prep(const Nvfp4TcPrepArgs& args, cudaStream_t stream) {
    require(args.m != nullptr && args.permuted != nullptr && args.tokens > 0 &&
                args.tokens <= kTokens && args.k % 64 == 0,
            "the inputs are BF16 [tokens][k] of up to eight tokens, k whole blocks");
    const int work   = std::max(args.tokens * (args.k / 2), args.zero_count);
    const int blocks = std::min((work + 255) / 256, 64);
    ninfer::pdl::launch_arch(dim3(unsigned(blocks)), dim3(256), 0, stream, nvfp4_tc_prep_kernel,
                             args);
    CUDA_CHECK(cudaGetLastError());
}

void nvfp4_tc_up(const Nvfp4TcUpArgs& args, bool staged, cudaStream_t stream) {
    require(whole(args.k, args.rows, args.row_bytes), "gate and up rows are NVFP4 [width][hidden]");
    require(args.slots > 0 && args.slots <= kSlots && args.per_token > 0 &&
                args.slots % args.per_token == 0 && args.slots / args.per_token <= kTokens,
            "a decode call has up to eight tokens");
    const dim3 grid(unsigned(args.rows / kUpRows), unsigned(args.slots));
    const auto launch = [&](auto kernel) {
        ninfer::pdl::launch_arch(grid, dim3(kUpWarps * 32), 0, stream, kernel, args);
    };
    // A hidden-2560 row is not whole shared-memory bank cycles: it is read as stored.
    if (args.k != 2048) {
        launch(nvfp4_tc_up_kernel<2560, false>);
    } else if (staged) {
        launch(nvfp4_tc_up_kernel<2048, true>);
    } else {
        launch(nvfp4_tc_up_kernel<2048, false>);
    }
    CUDA_CHECK(cudaGetLastError());
}

void nvfp4_tc_down(const Nvfp4TcDownArgs& args, bool staged, cudaStream_t stream) {
    require(whole(args.rows, args.k, std::int64_t(args.rows / 64) * kBlockBytes) &&
                args.row_bytes == std::int64_t(args.k / 64) * kBlockBytes,
            "down rows are NVFP4 [hidden][width]");
    require(args.slots > 0 && args.slots <= kSlots && args.tokens > 0 && args.tokens <= kTokens,
            "a decode call has up to eight tokens");
    const dim3 grid(unsigned(args.rows / kDownRows));
    const auto launch = [&](auto kernel) {
        ninfer::pdl::launch_arch(grid, dim3(kDownWarps * 32), 0, stream, kernel, args);
    };
    // A row of 640 values is not whole 16-byte vectors: it is read as stored.
    if (args.k != 512) {
        launch(nvfp4_tc_down_kernel<640, false>);
    } else if (staged) {
        launch(nvfp4_tc_down_kernel<512, true>);
    } else {
        launch(nvfp4_tc_down_kernel<512, false>);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
