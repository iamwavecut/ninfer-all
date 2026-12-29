#include "ops/kv_cache/row128_rotate.h"

#include "ops/kv_cache/row128_codec.cuh"

#include <stdexcept>
#include <string>

namespace ninfer::ops::kv128 {
namespace {

constexpr int kWarps = 4; // warps per block, one row each

// The same deterministic diagonal sign matrix on queries and keys. Width 64
// transforms two halves independently. Width 128 uses complementary powers of
// two for Q and K so their product is exactly 1/128.
template <bool Query>
__device__ __forceinline__ void rotate(float (&v)[4], int lane, int width) {
    if (width) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned index = (lane + 32 * j) & (width - 1);
            if (__popc(index * 0x9e3779b9u) & 1) { v[j] = -v[j]; }
        }
    }
    if (width == 64) {
#pragma unroll
        for (int step = 1; step < 32; step *= 2) {
#pragma unroll
            for (float& x : v) {
                const float y = __shfl_xor_sync(0xffffffffu, x, step);
                x = (lane & step) ? y - x : x + y;
            }
        }
#pragma unroll
        for (int j = 0; j < 4; j += 2) {
            const float a = v[j], b = v[j + 1];
            v[j] = (a + b) * 0.125f;
            v[j + 1] = (a - b) * 0.125f;
        }
    } else {
        hadamard128(v, lane);
#pragma unroll
        for (float& x : v) { x = __fmul_rn(x, Query ? kRotatedQueryScale : kRotatedRowScale); }
    }
}

template <bool Signed>
__launch_bounds__(kWarps * 32) __global__ void rotate_queries_kernel(float* q, std::int64_t count,
                                                                      int width) {
    const int lane = threadIdx.x & 31;
    const std::int64_t row = std::int64_t(blockIdx.x) * kWarps + (threadIdx.x >> 5);
    if (row >= count) { return; }
    float* x = q + row * kKvRowDims;
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) { v[i] = x[lane + 32 * i]; }
    rotate<true>(v, lane, Signed ? width : 0);
#pragma unroll
    for (int i = 0; i < 4; ++i) { x[lane + 32 * i] = v[i]; }
}

__device__ std::uint8_t* codes(const KvPlaneView& p, int seq, int head, int slot) {
    return p.codes + kv_plane_offset(p, seq, head, slot, p.code_seq, p.code_head, p.code_row,
                                     p.code_page);
}

__device__ std::uint8_t* scales(const KvPlaneView& p, int seq, int head, int slot) {
    return p.scales + kv_plane_offset(p, seq, head, slot, p.scale_seq, p.scale_head, p.scale_row,
                                      p.scale_page);
}

template <KvCoding C, bool Prefix = false>
__global__ void store_kernel(KvPlaneView p, TransformRows rows) {
    const int unit = blockIdx.x * kWarps + threadIdx.x / 32;
    const int r = unit / rows.heads, head = unit % rows.heads, lane = threadIdx.x % 32;
    if (r >= rows.count) { return; }
    const int slot = rows.slots ? rows.slots[r] : rows.first + r;
    if (p.center && (slot < p.prefix) != Prefix) { return; }
    const int seq = rows.sequences ? rows.sequences[r] : rows.sequence;
    const auto* src = rows.src + head * rows.head_stride + r * kKvRowDims;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) { v[j] = __half2float(src[lane + 32 * j]); }
    // Compute the mean and the residual in the same basis as the stored prefix.
    if constexpr (C == KvCoding::Int8G64) {
        if (p.hadamard) { rotate<false>(v, lane, p.hadamard); }
    }
    if (!Prefix && p.center) {
        const auto* mean = static_cast<const __half*>(p.center) +
                           (seq * rows.heads + head) * kKvRowDims;
#pragma unroll
        for (int j = 0; j < 4; ++j) { v[j] -= __half2float(mean[lane + 32 * j]); }
    }
    encode_row<C>(v, codes(p, seq, head, slot), scales(p, seq, head, slot), lane);
}

// One block per active sequence and head. Never touch a page belonging to an
// inactive sequence or a short prefix. Read exactly the same decoded rows on
// prompt chunks, graph replays, batch changes and checkpoint restores.
template <KvCoding C>
__global__ void center_kernel(KvPlaneView p, TransformRows rows) {
    const int head = blockIdx.x, seq = rows.sequences ? int(blockIdx.y) : rows.sequence;
    const int lane = threadIdx.x;
    bool needed = false;
    if (rows.slots || rows.sequences) {
        for (int r = lane; r < rows.count; r += 32) {
            needed |= (!rows.sequences || rows.sequences[r] == seq) &&
                      (rows.slots ? rows.slots[r] : rows.first + r) >= p.prefix;
        }
        needed = __any_sync(0xffffffffu, needed);
    } else {
        needed = rows.first + rows.count > p.prefix;
    }
    if (!needed || lane >= 16) { return; }
    float sum[8] = {};
    for (int r = 0; r < p.prefix; ++r) {
        const uint4 word = chunk_word<C>(codes(p, seq, head, r),
                                                         scales(p, seq, head, r), lane);
        const auto* x = reinterpret_cast<const __half*>(&word);
#pragma unroll
        for (int j = 0; j < 8; ++j) { sum[j] += __half2float(x[j]); }
    }
    auto* out = static_cast<__half*>(p.center) + (seq * rows.heads + head) * kKvRowDims + 8 * lane;
#pragma unroll
    for (int j = 0; j < 8; ++j) { out[j] = __float2half_rn(sum[j] / p.prefix); }
}

} // namespace

void rotate_queries(float* rows, std::int64_t count, cudaStream_t stream, int signed_width) {
    if (count <= 0) { return; }
    const auto blocks = static_cast<unsigned>((count + kWarps - 1) / kWarps);
    if (signed_width) {
        rotate_queries_kernel<true><<<blocks, kWarps * 32, 0, stream>>>(rows, count, signed_width);
    } else {
        rotate_queries_kernel<false><<<blocks, kWarps * 32, 0, stream>>>(rows, count, 0);
    }
    const cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string("kv128 rotate_queries: ") +
                                 cudaGetErrorString(status));
    }
}

void store_transformed(KvPlaneView dst, TransformRows rows, cudaStream_t stream) {
    if (rows.count <= 0 || rows.heads <= 0) { return; }
    const int blocks = (rows.count * rows.heads + kWarps - 1) / kWarps;
    const bool rotate = dst.coding == KvCoding::Int8G64 &&
                        (dst.hadamard == 64 || dst.hadamard == 128);
    const bool center = dst.center && dst.heads == rows.heads && dst.sequences > 0 &&
                        (dst.prefix == 32 || dst.prefix == 64);
    if ((dst.hadamard && !rotate) || (dst.center && !center) || (!center && !rotate) ||
        (dst.coding != KvCoding::Int8G64 && dst.coding != KvCoding::Fp8Row)) {
        throw std::invalid_argument("invalid KV plane transform");
    }
    const auto store = [&]<KvCoding C>() {
        if (!center) {
            store_kernel<C><<<blocks, kWarps * 32, 0, stream>>>(dst, rows);
            return;
        }
        if (rows.slots || rows.first < dst.prefix) {
            store_kernel<C, true><<<blocks, kWarps * 32, 0, stream>>>(dst, rows);
        }
        if (rows.slots || rows.first + rows.count > dst.prefix) {
            const dim3 grid(rows.heads, rows.sequences ? dst.sequences : 1);
            center_kernel<C><<<grid, 32, 0, stream>>>(dst, rows);
            store_kernel<C><<<blocks, kWarps * 32, 0, stream>>>(dst, rows);
        }
    };
    if (dst.coding == KvCoding::Int8G64) {
        store.template operator()<KvCoding::Int8G64>();
    } else {
        store.template operator()<KvCoding::Fp8Row>();
    }
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string("kv128 store_transformed: ") + cudaGetErrorString(status));
    }
}

} // namespace ninfer::ops::kv128
