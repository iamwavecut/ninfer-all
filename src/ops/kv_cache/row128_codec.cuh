#pragma once

// Device side of the 128-wide KV planes (row128.h) over the engine's row codings
// (kv_row_codec.cuh): a warp encoding one row (one KV head of one position), and the eight-value
// chunk reads an attention's tile loader makes, the coding known at compile time or read from the
// plane. The run-time reads come in two sets: chunk_word, chunk_bits and chunk_decode cover
// Int8G64, Int4G32, Lloyd4 and Mxfp8; their _wide forms cover Int4G32, Fp8Row, Nvfp4G16, Int4E8 and
// RootE8, for kernels instantiated for those planes alone. One switch over all of them raised
// Inkling 2's prompt kernels' spills on sm_86 (far_attention_kernel<1, 2> from 16 to 104 bytes).

#include "ops/kv_cache/kv_row_codec.cuh"
#include "ops/kv_cache/row128.h"

#include <cstdint>

namespace ninfer::ops::kv128 {

using kv_row::Chunk;
using kv_row::chunk_bits;
using kv_row::chunk_decode;
using kv_row::chunk_word;
using kv_row::hadamard128;
using kv_row::mxfp8_code;
using kv_row::mxfp8_exponent;

template <class Args>
struct Mxfp8Post : Args {
    KvPlaneView k, v;
};

// The 64 threads of the normalization CTA hold one pair of halves each. Preserve the F16
// store boundary before deriving the four MXFP8 exponents for the row.
__device__ __forceinline__ void store_mxfp8_pair(const KvPlaneView& plane, int sequence, int head,
                                                 int slot, int i, float low, float high) {
    auto* codes = plane.codes + kv_plane_offset(plane, sequence, head, slot, plane.code_seq,
                                                plane.code_head, plane.code_row, plane.code_page);
    auto* scales =
        plane.scales + kv_plane_offset(plane, sequence, head, slot, plane.scale_seq,
                                       plane.scale_head, plane.scale_row, plane.scale_page);
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const float x = __half2float(__float2half_rn(r ? high : low));
        kv_row::encode_mxfp8_group(x, codes + 32 * (i / 32 + 2 * r), scales + i / 32 + 2 * r,
                                   i & 31);
    }
}

// The prefix uses the selected coding without centering. Restore only subsequent rows, after the
// normal decoder's FP16 rounding and before either the score or the value product.
__device__ __forceinline__ uint4 restore_center(uint4 word, const KvPlaneView& plane,
                                                int sequence, int head, int slot, int chunk) {
    if (plane.center && slot >= plane.prefix) {
        const auto* offset = static_cast<const __half2*>(plane.center) +
                             (sequence * plane.heads + head) * 64 + chunk * 4;
        auto* pair = reinterpret_cast<__half2*>(&word);
#pragma unroll
        for (int i = 0; i < 4; ++i) { pair[i] = __hadd2(pair[i], offset[i]); }
    }
    return word;
}

template <KvCoding C, bool CenterInt8 = false>
__device__ __forceinline__ uint4 restore_row(uint4 word, const KvPlaneView& plane, int sequence,
                                             int head, int slot, int chunk) {
    if constexpr (C == KvCoding::Fp8Row || (C == KvCoding::Int8G64 && CenterInt8)) {
        return restore_center(word, plane, sequence, head, slot, chunk);
    }
    return word;
}

// One 128-wide row per warp: lane l holds dimensions l + 32 r of the row in x[r]. Encodes x into
// the row's codes and scales; reading rows back happens in an attention's tile loader, which
// decodes eight-value chunks as it needs them. `scratch` is the warp's 128 floats of shared memory,
// which only Nvfp4G16's encoder uses.
template <KvCoding C>
__device__ __forceinline__ void encode_row(const float (&x)[4], std::uint8_t* codes,
                                           std::uint8_t* scales, int lane,
                                           float* scratch = nullptr) {
    static_assert(C != KvCoding::F16, "a quantized plane coding");
    kv_row::encode_block<C, 4>(x, codes, scales, scratch, lane);
}

// Chunk `c` of a row with the plane's coding read at run time. F16 never reaches here.
__device__ __forceinline__ uint4 chunk_word(const KvPlaneView& plane, const std::uint8_t* codes,
                                            const std::uint8_t* scales, int c) {
    switch (plane.coding) {
    case KvCoding::Int8G64: return chunk_word<KvCoding::Int8G64>(codes, scales, c);
    case KvCoding::Int4G32: return chunk_word<KvCoding::Int4G32>(codes, scales, c);
    case KvCoding::Lloyd4: return chunk_word<KvCoding::Lloyd4>(codes, scales, c);
    case KvCoding::Mxfp8: return chunk_word<KvCoding::Mxfp8>(codes, scales, c);
    default: break;
    }
    return make_uint4(0, 0, 0, 0);
}

// Chunk `c`'s stored bits (kv_row::chunk_bits) with the plane's coding read at run time, and
// chunk_word's word from them. F16 never reaches here.
__device__ __forceinline__ uint4 chunk_bits(const KvPlaneView& plane, const std::uint8_t* codes,
                                            const std::uint8_t* scales, int c) {
    switch (plane.coding) {
    case KvCoding::Int8G64: return chunk_bits<KvCoding::Int8G64>(codes, scales, c);
    case KvCoding::Int4G32: return chunk_bits<KvCoding::Int4G32>(codes, scales, c);
    case KvCoding::Lloyd4: return chunk_bits<KvCoding::Lloyd4>(codes, scales, c);
    case KvCoding::Mxfp8: return chunk_bits<KvCoding::Mxfp8>(codes, scales, c);
    default: break;
    }
    return make_uint4(0, 0, 0, 0);
}

__device__ __forceinline__ uint4 chunk_decode(const KvPlaneView& plane, uint4 bits) {
    switch (plane.coding) {
    case KvCoding::Int8G64: return chunk_decode<KvCoding::Int8G64>(bits);
    case KvCoding::Int4G32: return chunk_decode<KvCoding::Int4G32>(bits);
    case KvCoding::Lloyd4: return chunk_decode<KvCoding::Lloyd4>(bits);
    case KvCoding::Mxfp8: return chunk_decode<KvCoding::Mxfp8>(bits);
    default: break;
    }
    return make_uint4(0, 0, 0, 0);
}

// The codings only the _wide run-time reads cover.
__host__ __device__ constexpr bool wide_coding(KvCoding c) {
    return c == KvCoding::Fp8Row || c == KvCoding::Nvfp4G16 || c == KvCoding::Int4E8 ||
           c == KvCoding::RootE8;
}

__device__ __forceinline__ uint4 chunk_word_wide(const KvPlaneView& plane,
                                                 const std::uint8_t* codes,
                                                 const std::uint8_t* scales, int c) {
    switch (plane.coding) {
    case KvCoding::Int4G32: return chunk_word<KvCoding::Int4G32>(codes, scales, c);
    case KvCoding::Fp8Row: return chunk_word<KvCoding::Fp8Row>(codes, scales, c);
    case KvCoding::Nvfp4G16: return chunk_word<KvCoding::Nvfp4G16>(codes, scales, c);
    case KvCoding::Int4E8: return chunk_word<KvCoding::Int4E8>(codes, scales, c);
    case KvCoding::RootE8: return chunk_word<KvCoding::RootE8>(codes, scales, c);
    default: break;
    }
    return make_uint4(0, 0, 0, 0);
}

__device__ __forceinline__ uint4 chunk_bits_wide(const KvPlaneView& plane,
                                                 const std::uint8_t* codes,
                                                 const std::uint8_t* scales, int c) {
    switch (plane.coding) {
    case KvCoding::Int4G32: return chunk_bits<KvCoding::Int4G32>(codes, scales, c);
    case KvCoding::Fp8Row: return chunk_bits<KvCoding::Fp8Row>(codes, scales, c);
    case KvCoding::Nvfp4G16: return chunk_bits<KvCoding::Nvfp4G16>(codes, scales, c);
    case KvCoding::Int4E8: return chunk_bits<KvCoding::Int4E8>(codes, scales, c);
    case KvCoding::RootE8: return chunk_bits<KvCoding::RootE8>(codes, scales, c);
    default: break;
    }
    return make_uint4(0, 0, 0, 0);
}

__device__ __forceinline__ uint4 chunk_decode_wide(const KvPlaneView& plane, uint4 bits) {
    switch (plane.coding) {
    case KvCoding::Int4G32: return chunk_decode<KvCoding::Int4G32>(bits);
    case KvCoding::Fp8Row: return chunk_decode<KvCoding::Fp8Row>(bits);
    case KvCoding::Nvfp4G16: return chunk_decode<KvCoding::Nvfp4G16>(bits);
    case KvCoding::Int4E8: return chunk_decode<KvCoding::Int4E8>(bits);
    case KvCoding::RootE8: return chunk_decode<KvCoding::RootE8>(bits);
    default: break;
    }
    return make_uint4(0, 0, 0, 0);
}

} // namespace ninfer::ops::kv128
