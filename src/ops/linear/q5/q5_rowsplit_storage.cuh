#pragma once

#include "ops/common/math.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace ninfer::ops::detail {

struct Q5RowSplitStorage {
    static constexpr int kGroupK             = 64;
    static constexpr int kCodeBytesPerGroup  = 32;
    static constexpr int kHighBytesPerGroup  = 8;
    static constexpr int kScaleBytesPerGroup = 2;

    // A chunk is the eight codes one thread decodes, so it spans four packed bytes.
    static constexpr int kCodeBytesPerChunk = 4;
    static constexpr int kHighBytesPerChunk =
        kHighBytesPerGroup / (kCodeBytesPerGroup / kCodeBytesPerChunk);
    static_assert(kHighBytesPerChunk * (kCodeBytesPerGroup / kCodeBytesPerChunk) ==
                      kHighBytesPerGroup,
                  "the high-bit plane must divide evenly across a group's chunks");
};

struct Q5ScalarDecodeAtom {
    static constexpr int kGroupK = Q5RowSplitStorage::kGroupK;

    __device__ static __forceinline__ void
    load_pair(const std::uint8_t* codes, const std::uint8_t* high, const std::uint8_t* scales,
              std::int64_t group_index, int lane, float& w0, float& w1) {
        decode_pair(codes, high, scales, group_index, lane, w0, w1);
    }

    __device__ static __forceinline__ void
    decode_pair(const std::uint8_t* codes, const std::uint8_t* high, const std::uint8_t* scales,
                std::int64_t group_index, int lane, float& w0, float& w1) {
        const float scale = __half2float(__ushort_as_half(*reinterpret_cast<const std::uint16_t*>(
            scales + group_index * Q5RowSplitStorage::kScaleBytesPerGroup)));
        const std::uint8_t packed =
            codes[group_index * Q5RowSplitStorage::kCodeBytesPerGroup + lane];
        const std::uint8_t high_byte =
            high[group_index * Q5RowSplitStorage::kHighBytesPerGroup + (lane >> 2)];
        const int shift = (lane & 3) * 2;
        const int q0 =
            ((static_cast<int>(packed & 0x0fu) | (((high_byte >> shift) & 1) << 4)) ^ 0x10) - 0x10;
        const int q1 =
            ((static_cast<int>(packed >> 4) | (((high_byte >> (shift + 1)) & 1) << 4)) ^ 0x10) -
            0x10;
        w0 = static_cast<float>(q0) * scale;
        w1 = static_cast<float>(q1) * scale;
    }
};

struct Q5SimtDecodeAtom {
    __device__ static __forceinline__ void decode_eight(std::uint32_t packed,
                                                        std::uint8_t high_bits,
                                                        std::uint16_t scale_bits,
                                                        float (&weights)[8]) {
        const std::uint32_t high = static_cast<std::uint32_t>(high_bits) ^ 0xffu;
        const float scale        = __half2float(__ushort_as_half(scale_bits));
        const __half2 bias       = __half2half2(__ushort_as_half(0x6410)); // 1040.0
#pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            std::uint32_t bits = ((packed >> (4 * pair)) & 0x000f000fu) | 0x64006400u;
            bits |= (((high >> pair) & 1u) << 4) | (((high >> (pair + 4)) & 1u) << 20);
            const __half2 decoded = __hsub2(half2_from_bits(bits), bias);
            const float2 values   = __half22float2(decoded);
            weights[pair]         = values.x * scale;
            weights[pair + 4]     = values.y * scale;
        }
    }
};

struct Q5MmaDecodeAtom {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    // Four packed bytes plus its high-bit byte -> four unscaled bf16 pairs in [-16, 15].
    // Every integer in [-16, 15] is exact in bf16: forming 128 + (q5 ^ 16) and subtracting 144
    // lands on it without scalar bit-unpacking or I2F conversions.
    static __device__ __forceinline__ void
    decode_eight_unscaled(unsigned word, std::uint8_t high_byte, unsigned (&out)[4]) {
        const unsigned kBias  = 0x43104310u; // bf16 144.0 in both halves
        const unsigned kMagic = 0x43004300u; // bf16 128.0 in both halves
        const unsigned h      = static_cast<unsigned>(high_byte) ^ 0xffu; // bit 4 inverted (^ 0x10)
        // Spread even high bits (0,2,4,6) to bit 4 of bytes 0..3, odd high bits (1,3,5,7) likewise.
        const unsigned h_lo = ((h & 0x01u) << 4) | ((h & 0x04u) << 10) | ((h & 0x10u) << 16) |
                              ((h & 0x40u) << 22);
        const unsigned h_hi = ((h & 0x02u) << 3) | ((h & 0x08u) << 9) | ((h & 0x20u) << 15) |
                              ((h & 0x80u) << 21);
        const unsigned lo   = (word & 0x0f0f0f0fu) | h_lo;
        const unsigned hi   = ((word >> 4) & 0x0f0f0f0fu) | h_hi;
        const unsigned even = __byte_perm(lo, hi, 0x5140);
        const unsigned odd  = __byte_perm(lo, hi, 0x7362);
        const unsigned biased[4] = {
            __byte_perm(even, kMagic, 0x7150), __byte_perm(even, kMagic, 0x7372),
            __byte_perm(odd, kMagic, 0x7150), __byte_perm(odd, kMagic, 0x7372)};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const __nv_bfloat162 value =
                __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&biased[i]),
                        *reinterpret_cast<const __nv_bfloat162*>(&kBias));
            out[i] = *reinterpret_cast<const unsigned*>(&value);
        }
    }
#endif

#if defined(NINFER_SM75_FORMS)
    // The unscaled codes as FP16 pairs, for Turing's FP16 MMA: the code in the mantissa of FP16 1024.0
    // less 1040, formed by native FP16 arithmetic where Turing has no BF16 arithmetic.
    static __device__ __forceinline__ void decode_eight_f16(unsigned word, unsigned high,
                                                            unsigned (&out)[4]) {
        const unsigned kMagic = 0x64006400u; // fp16 1024.0 in both halves
        const unsigned kBias  = 0x64106410u; // fp16 1040.0 in both halves
        const unsigned lo     = word & 0x0f0f0f0fu;
        const unsigned hi     = (word >> 4) & 0x0f0f0f0fu;
        unsigned even         = __byte_perm(lo, hi, 0x5140);
        unsigned odd          = __byte_perm(lo, hi, 0x7362);
        const unsigned inv    = ~high;
        even |= (((inv & 0xfu) * 0x00204081u) & 0x01010101u) << 4;
        odd |= ((((inv >> 4) & 0xfu) * 0x00204081u) & 0x01010101u) << 4;
        const unsigned biased[4] = {
            __byte_perm(even, kMagic, 0x7150), __byte_perm(even, kMagic, 0x7372),
            __byte_perm(odd, kMagic, 0x7150), __byte_perm(odd, kMagic, 0x7372)};
#    pragma unroll
        for (int j = 0; j < 4; ++j) {
            const __half2 value = __hsub2(half2_from_bits(biased[j]), half2_from_bits(kBias));
            out[j]              = *reinterpret_cast<const unsigned*>(&value);
        }
    }
#endif

    // Four packed bytes plus its high-bit byte -> four bf16 pairs, in weight order; out[i] holds
    // the pair decode_pair produces at lane = 4 * chunk + i.
    static __device__ __forceinline__ void
    decode_eight(unsigned word, const std::uint8_t* high_chunk, float scale, unsigned (&out)[4]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        unsigned unscaled[4];
        decode_eight_unscaled(word, high_chunk[0], unscaled);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 q =
                __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&unscaled[i]));
            const __nv_bfloat162 value = __floats2bfloat162_rn(q.x * scale, q.y * scale);
            out[i]                     = *reinterpret_cast<const unsigned*>(&value);
        }
#else
        const unsigned high = high_chunk[0];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const unsigned byte        = (word >> (8 * i)) & 0xffu;
            const int q0               = ((static_cast<int>(byte & 0x0fu) |
                                           static_cast<int>(((high >> (2 * i)) & 1u) << 4)) ^
                                          0x10) -
                                         0x10;
            const int q1               = ((static_cast<int>(byte >> 4) |
                                           static_cast<int>(((high >> (2 * i + 1)) & 1u) << 4)) ^
                                          0x10) -
                                         0x10;
            const __nv_bfloat162 value = __floats2bfloat162_rn(static_cast<float>(q0) * scale,
                                                               static_cast<float>(q1) * scale);
            out[i]                     = *reinterpret_cast<const unsigned*>(&value);
        }
#endif
    }

    static __device__ __forceinline__ __nv_bfloat162 decode_pair(const std::uint8_t* staged_codes,
                                                                 const std::uint8_t* staged_high,
                                                                 const std::uint8_t* scale_ptr,
                                                                 std::int64_t staged_group_index,
                                                                 int lane) {
        const float scale =
            __half2float(__ushort_as_half(*reinterpret_cast<const std::uint16_t*>(scale_ptr)));
        const std::uint8_t packed =
            staged_codes[staged_group_index * Q5RowSplitStorage::kCodeBytesPerGroup + lane];
        const std::uint8_t high_byte =
            staged_high[staged_group_index * Q5RowSplitStorage::kHighBytesPerGroup + (lane >> 2)];
        const int shift = (lane & 3) * 2;
        const int q0 =
            ((static_cast<int>(packed & 0x0fu) | (((high_byte >> shift) & 1) << 4)) ^ 0x10) - 0x10;
        const int q1 =
            ((static_cast<int>(packed >> 4) | (((high_byte >> (shift + 1)) & 1) << 4)) ^ 0x10) -
            0x10;
        return __floats2bfloat162_rn(static_cast<float>(q0) * scale,
                                     static_cast<float>(q1) * scale);
    }
};

} // namespace ninfer::ops::detail
