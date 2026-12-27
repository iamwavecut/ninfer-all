// ninfer::ops - decode of staged n-gram rows of unequal length (contract in
// include/ninfer/ops/ngram_rows.h).
#include "ninfer/ops/ngram_rows.h"

#include "core/device_launch.h"

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::ops {
namespace {

constexpr int kThreads  = 128;
constexpr int kRowWords = kNgramStepWidth / 4;
// A code table: for each length L the end of the codes of at most L bits, left-aligned in
// kNgramStepCodeBits bits; for each L what takes a code of L bits to its rank; the values by rank.
constexpr int kEnds = 0, kRanks = kNgramStepCodeBits, kValues = 2 * kNgramStepCodeBits;
constexpr int kStride = kValues + kNgramStepSymbols;

__device__ __forceinline__ std::uint32_t big_endian(std::uint32_t word) {
    return __byte_perm(word, 0, 0x0123);
}

// A finite E4M3 code.
__device__ __forceinline__ float e4m3(std::uint32_t code) {
    const std::uint32_t magnitude = code & 0x7f;
    const float value = magnitude < 8 ? float(magnitude) * 0x1p-9F
                                      : __uint_as_float((magnitude << 20) + (120U << 23));
    return code & 0x80 ? -value : value;
}

// A thread decodes a row. Only a code's length delays the next code, and it comes from comparisons
// with the table's ends in registers; the loads of ranks and values overlap.
__global__ void __launch_bounds__(kThreads)
    ngram_step_rows_kernel(const std::uint32_t* __restrict__ rows,
                           const std::uint32_t* __restrict__ tables, int row_count,
                           float4* __restrict__ embedding) {
    const int row = blockIdx.x * kThreads + threadIdx.x;
    if (row >= row_count) { return; }
    const std::uint32_t* words = rows + std::int64_t(row) * (kNgramStepRowBytes / 4);
    float4* out                = embedding + std::int64_t(row) * kRowWords;
    const std::uint32_t tag    = words[kRowWords];
    if (tag & kNgramStepRaw) {
        for (int i = 0; i < kRowWords; ++i) {
            const std::uint32_t codes = words[i];
            out[i]                    = make_float4(e4m3(codes & 255), e4m3((codes >> 8) & 255),
                                                    e4m3((codes >> 16) & 255), e4m3(codes >> 24));
        }
        return;
    }
    const std::uint32_t* table = tables + (tag & (kNgramStepTables - 1)) * kStride;
    std::uint32_t ends[kNgramStepCodeBits - 1];
#pragma unroll
    for (int i = 0; i < kNgramStepCodeBits - 1; ++i) { ends[i] = table[kEnds + i]; }
    // The next bits of the row from the top of `bits` on, at least 32 of them; zeros past its end.
    std::uint64_t bits =
        (std::uint64_t(big_endian(words[0])) << 32) | std::uint64_t(big_endian(words[1]));
    int held = 64, next = 2;
    const auto value = [&] {
        const auto code = static_cast<std::uint32_t>(bits >> (64 - kNgramStepCodeBits));
        int length      = 1;
#pragma unroll
        for (int i = 0; i < kNgramStepCodeBits - 1; ++i) { length += code >= ends[i]; }
        const std::uint32_t rank =
            table[kRanks + length - 1] + (code >> (kNgramStepCodeBits - length));
        bits <<= length;
        held -= length;
        if (held <= 32) {
            const std::uint32_t word = next < kRowWords ? big_endian(words[next]) : 0;
            bits |= std::uint64_t(word) << (32 - held);
            held += 32;
            ++next;
        }
        return __uint_as_float(table[kValues + (rank & (kNgramStepSymbols - 1))]);
    };
    for (int i = 0; i < kRowWords; ++i) {
        const float x = value(), y = value(), z = value(), w = value();
        out[i] = make_float4(x, y, z, w);
    }
}

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::invalid_argument(std::string("ngram_embed_step_rows: ") + message);
    }
}

} // namespace

std::vector<std::uint32_t> ngram_step_table(std::span<const std::uint8_t> code_lengths,
                                            std::span<const float> values) {
    const std::size_t count = std::size_t(kNgramStepTables) * kNgramStepSymbols;
    require(code_lengths.size() == count && values.size() == count,
            "code lengths and values are [8][256]");
    std::vector<std::uint32_t> out(kNgramStepTableWords);
    for (int t = 0; t < kNgramStepTables; ++t) {
        const std::uint8_t* lengths = code_lengths.data() + std::size_t(t) * kNgramStepSymbols;
        const float* own            = values.data() + std::size_t(t) * kNgramStepSymbols;
        std::uint32_t* table        = out.data() + std::size_t(t) * kStride;
        std::uint32_t code = 0, rank = 0;
        for (int length = 1; length <= kNgramStepCodeBits; ++length) {
            const int shift            = kNgramStepCodeBits - length;
            table[kRanks + length - 1] = rank - (code >> shift);
            for (int symbol = 0; symbol < kNgramStepSymbols; ++symbol) {
                if (lengths[symbol] != length) { continue; }
                std::memcpy(table + kValues + rank++, own + symbol, sizeof(float));
                code += 1U << shift;
            }
            require(code <= 1U << kNgramStepCodeBits, "the code lengths are of no prefix code");
            table[kEnds + length - 1] = code;
        }
        for (int symbol = 0; symbol < kNgramStepSymbols; ++symbol) {
            require(lengths[symbol] <= kNgramStepCodeBits, "a code has at most 12 bits");
        }
    }
    return out;
}

void ngram_embed_step_rows(const Tensor& rows, const Tensor& table, std::int32_t heads,
                           Tensor& embedding, cudaStream_t stream) {
    const std::int32_t tokens = embedding.ne[1];
    require(heads > 0 && tokens > 0, "heads and tokens must be positive");
    require(embedding.dtype == DType::FP32 && embedding.is_contiguous() &&
                embedding.data != nullptr &&
                reinterpret_cast<std::uintptr_t>(embedding.data) % sizeof(float4) == 0 &&
                embedding.ne[0] == heads * kNgramStepWidth && embedding.ne[2] == 1 &&
                embedding.ne[3] == 1,
            "embedding must be contiguous 16-byte aligned FP32 [heads * 96, tokens]");
    require(rows.dtype == DType::U8 && rows.is_contiguous() && rows.data != nullptr &&
                reinterpret_cast<std::uintptr_t>(rows.data) % sizeof(std::uint32_t) == 0 &&
                rows.ne[0] == kNgramStepRowBytes && rows.ne[1] == heads * tokens &&
                rows.ne[2] == 1 && rows.ne[3] == 1,
            "rows must be contiguous 4-byte aligned U8 [100, heads * tokens]");
    require(table.dtype == DType::I32 && table.is_contiguous() && table.data != nullptr &&
                table.numel() == kNgramStepTableWords,
            "table must be INT32 [kNgramStepTableWords]");
    const std::int32_t count = heads * tokens;
    ngram_step_rows_kernel<<<static_cast<unsigned>((count + kThreads - 1) / kThreads), kThreads, 0,
                             stream>>>(static_cast<const std::uint32_t*>(rows.data),
                                       static_cast<const std::uint32_t*>(table.data), count,
                                       static_cast<float4*>(embedding.data));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
