#pragma once

// FP64 oracle of the 128-wide rotated KV planes (ops/kv_cache/row128.h): H x for the 128-point
// Sylvester-Hadamard matrix H[i][j] = (-1)^popcount(i & j), evaluated naively.

#include <bit>
#include <cuda_fp16.h>
#include <vector>

namespace ninfer::test {

inline std::vector<double> hadamard128(const double* x) {
    std::vector<double> y(128, 0.0);
    for (int i = 0; i < 128; ++i) {
        for (int j = 0; j < 128; ++j) {
            y[i] += (std::popcount(unsigned(i & j)) & 1) != 0 ? -x[j] : x[j];
        }
    }
    return y;
}

// Direct block-diagonal matrix product, independent of the warp butterfly.
inline std::vector<double> signed_hadamard(const double* x, int width) {
    std::vector<double> y(128);
    for (unsigned i = 0; i < 128; ++i) {
        for (unsigned j = 0; j < unsigned(width); ++j) {
            const unsigned signs = std::popcount(i & j) + std::popcount(j * 0x9e3779b9u);
            const double v = x[(i / width) * width + j];
            y[i] += signs % 2 ? -v : v;
        }
    }
    return y;
}

inline void signed_queries(std::vector<float>& queries, int width) {
    for (std::size_t row = 0; row < queries.size(); row += 128) {
        const std::vector<double> x(queries.data() + row, queries.data() + row + 128);
        const auto y = signed_hadamard(x.data(), width);
        for (int d = 0; d < 128; ++d) {
            queries[row + d] = float(y[d] / (width == 64 ? 8.0 : 16.0));
        }
    }
}

inline float kv_half(double value) { return __half2float(__float2half(float(value))); }

// Decode the prefix from the downloaded codes. Round at the same boundaries as
// the represented FP16 values. There is one center per sequence, head and coordinate.
inline void restore_prefix_mean(std::vector<double>& values, int slots, int prefix) {
    if (!prefix || slots <= prefix) { return; }
    for (std::size_t base = 0; base < values.size(); base += slots * 128) {
        for (int d = 0; d < 128; ++d) {
            double sum = 0;
            for (int r = 0; r < prefix; ++r) {
                sum = float(sum + kv_half(values[base + r * 128 + d]));
            }
            const double offset = kv_half(sum / prefix);
            for (int r = prefix; r < slots; ++r) {
                auto& v = values[base + r * 128 + d];
                v = kv_half(kv_half(v) + offset);
            }
        }
    }
}

} // namespace ninfer::test
