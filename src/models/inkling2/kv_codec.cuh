#pragma once

// Device side of Inkling 2's quantized KV planes (kv_format.h): the engine's 128-wide row codecs
// (ops/kv_cache/row128_codec.cuh), a warp encoding or decoding one row and the eight-value chunk
// reads the attention's tile loader makes (kernels.cu).

#include "models/inkling2/kv_format.h"
#include "ops/kv_cache/row128_codec.cuh"

namespace ninfer::models::inkling2 {

namespace kv = ::ninfer::ops::kv128;
using ::ninfer::ops::kv128::chunk_bits;
using ::ninfer::ops::kv128::chunk_decode;
using ::ninfer::ops::kv128::chunk_word;
using ::ninfer::ops::kv128::wide_coding;

// Isolate centered INT8 from both run-time switches. Adding another case to the
// wide reader increases far-field spills even for unrelated formats.
enum class PlaneRead { Common, Wide, CenteredInt8 };

template <PlaneRead Read>
__device__ __forceinline__ uint4 plane_word(const KvPlaneView& plane, const std::uint8_t* codes,
                                            const std::uint8_t* scales, int c) {
    if constexpr (Read == PlaneRead::CenteredInt8) {
        return chunk_word<KvCoding::Int8G64>(codes, scales, c);
    } else if constexpr (Read == PlaneRead::Wide) {
        return kv::chunk_word_wide(plane, codes, scales, c);
    } else {
        return chunk_word(plane, codes, scales, c);
    }
}

template <PlaneRead Read>
__device__ __forceinline__ uint4 plane_bits(const KvPlaneView& plane, const std::uint8_t* codes,
                                            const std::uint8_t* scales, int c) {
    if constexpr (Read == PlaneRead::CenteredInt8) {
        return chunk_bits<KvCoding::Int8G64>(codes, scales, c);
    } else if constexpr (Read == PlaneRead::Wide) {
        return kv::chunk_bits_wide(plane, codes, scales, c);
    } else {
        return chunk_bits(plane, codes, scales, c);
    }
}

template <PlaneRead Read>
__device__ __forceinline__ uint4 plane_decode(const KvPlaneView& plane, uint4 bits) {
    if constexpr (Read == PlaneRead::CenteredInt8) {
        return chunk_decode<KvCoding::Int8G64>(bits);
    } else if constexpr (Read == PlaneRead::Wide) {
        return kv::chunk_decode_wide(plane, bits);
    } else {
        return chunk_decode(plane, bits);
    }
}

} // namespace ninfer::models::inkling2
