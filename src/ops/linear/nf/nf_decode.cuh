#pragma once

// The codes of the NF*_FP16 formats (core/qtype.h): B bits each, the first in the lowest bits, 32
// codes in B words. A code stands for one of the 2^B centroids of a normal distribution, ascending.

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::nf {

inline constexpr int kChunk = 32; // codes of B whole words

// The positive centroids of 3, 4 and 5 bits, one list after the other, ascending; code c is entry
// c - 2^(B-1) of its list, or the negative of entry 2^(B-1) - 1 - c.
__constant__ const float kCentroids[4 + 8 + 16] = {
    0.2450942F, 0.7560053F, 1.3439093F, 2.1519456F,

    0.128395F,  0.3880483F, 0.6567591F, 0.9423405F, 1.2562312F, 1.6180464F, 2.0690172F, 2.7325895F,

    0.0659805F, 0.1983227F, 0.3318240F, 0.4673115F, 0.6057003F, 0.7480425F, 0.8955948F, 1.0499164F,
    1.2130193F, 1.3876137F, 1.5775354F, 1.7885486F, 2.0300245F, 2.3189867F, 2.6922829F, 3.2617583F};

template <int B>
__device__ __forceinline__ float centroid(int code) {
    constexpr int kHalf = 1 << (B - 1), kList = kHalf - 4;
    return code >= kHalf ? kCentroids[kList + code - kHalf] : -kCentroids[kList + kHalf - 1 - code];
}

// Field `i` of `bits` bits in the little-endian stream of `words`; it may cross into the next word.
template <int kBits, int kWords>
__device__ __forceinline__ std::uint32_t field(const std::uint32_t (&words)[kWords], int i) {
    const int at = i * kBits, word = at / 32, shift = at % 32;
    std::uint32_t bits = words[word] >> shift;
    if (shift + kBits > 32) { bits = __funnelshift_r(words[word], words[word + 1], shift); }
    return bits & ((1U << kBits) - 1U);
}

} // namespace ninfer::ops::nf
