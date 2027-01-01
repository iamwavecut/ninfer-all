#pragma once

// OrbitQuant's STQ products in FP64, for the tests of the Ops that run them. The oracle shares no
// code with the library: it reads the trellis bit by bit and adds the codebook's binary16 halves in
// integers, rotates the represented BF16 input in FP64 (permutation, signs, Hadamard transform),
// and applies the format's own quantization, which defines the product: INT8 codes of the weights
// and of the activation.

#include "core/weight.h"
#include "core/weight_view.h"
#include "largest_error.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

namespace ninfer::test::stq {

// --- the format ----------------------------------------------------------------------------------

// A binary16 number below 2^-11 in units of 2^-24, the finest binary16 step.
inline int half_units(std::uint32_t half) {
    const int exponent = int((half >> 10) & 31U), mantissa = int(half & 1023U);
    const int value = exponent == 0 ? mantissa : (mantissa + 1024) * (1 << (exponent - 1));
    return (half & 0x8000U) != 0 ? -value : value;
}

// The binary16 sum of a hash's two halves times 4096, rounded to nearest even as binary16 does.
inline double half_sum(std::uint32_t hash) {
    const int sum = half_units(hash & 0xFFFFU) + half_units(hash >> 16);
    int step      = 1;
    while (std::abs(sum) / step >= 2048) { step *= 2; }
    return std::nearbyint(double(sum) / step) * step / 4096.0;
}

struct Trellis {
    int rate, window, values; // bits per 16 weights, bits of a window, weights of one
    std::uint32_t hash;       // the window times this
    std::uint32_t masks[2];   // of the first and, for two weights a window, the second hash
    int turn;                 // the second hash is the first one rotated left by this
    double unit;              // codebook units to weights of unit variance
    double int8;              // codebook units to INT8 codes
};

// Every width by rate, bits per 16 weights, as the table of OrbitQuant's description of the format
// has them: rows of sushi's pair1-w16-v1 (1.5 to less than 3 bits) and spec1-w15 (the others) with
// OrbitQuant's two scales.
inline constexpr Trellis kTrellises[] = {
    {16, 15, 1, 0x84D1CF89U, {0x8FE08947U, 0U}, 0, 0.895, 48.53125},
    {18, 15, 1, 0x84C1CF49U, {0x8FE48A47U, 0U}, 0, 0.905, 46.21875},
    {20, 15, 1, 0x84D1CFE9U, {0x8FE08A47U, 0U}, 0, 0.93, 46.28125},
    {22, 15, 1, 0x84D1CFC9U, {0x8FF08B67U, 0U}, 0, 0.93, 43.78125},
    {24, 16, 2, 0x58F41BF3U, {0x8ED78C13U, 0x8EEE8C03U}, 3, 0.985, 46.545},
    {26, 16, 2, 0x58F41BF3U, {0x8ED78C13U, 0x8EEE8C03U}, 3, 0.985, 46.59375},
    {28, 16, 2, 0x7AA2BE15U, {0x8ED78C13U, 0x8ECE8C03U}, 3, 1.0, 46.545},
    {30, 16, 2, 0x7B229E11U, {0x8ED78C13U, 0x8ECE8C03U}, 3, 1.01, 46.71875},
    {32, 16, 2, 0x3B22BE15U, {0x8ED78C13U, 0x8ECE8C03U}, 3, 1.0325839, 46.545},
    {34, 16, 2, 0x46C63E17U, {0x8F9A8E6EU, 0x8E258FFEU}, 19, 0.895, 36.0625},
    {36, 16, 2, 0x46C63E17U, {0x8F9A8E6EU, 0x8E258FFEU}, 19, 0.89, 36.0625},
    {38, 16, 2, 0x46C63E17U, {0x8E6E8F9AU, 0x8E258FFEU}, 19, 0.89, 36.0625},
    {40, 16, 2, 0x46C63E17U, {0x8F9A8E6EU, 0x8E258FFEU}, 19, 0.925, 32.0},
    {42, 16, 2, 0xF75D60FFU, {0x8E6E8F9AU, 0x8E258FFEU}, 19, 0.91, 36.0625},
    {44, 16, 2, 0xF75D60FFU, {0x8E6E8F9AU, 0x8E258FFEU}, 19, 0.915, 36.0625},
    {46, 16, 2, 0xF75D60FFU, {0x8E6E8F9AU, 0x8E258FFEU}, 19, 0.925, 36.0625},
    {48, 15, 1, 0x84181FB5U, {0x8FE08F80U, 0U}, 0, 0.867, 32.0},
    {50, 15, 1, 0x84081F75U, {0x8FFA8F72U, 0U}, 0, 0.875, 33.0625},
    {52, 15, 1, 0x84081F75U, {0x8FD68FD0U, 0U}, 0, 0.865, 32.5625},
    {54, 15, 1, 0x84241F27U, {0x8FFC8FC0U, 0U}, 0, 0.87, 32.40625},
    {56, 15, 1, 0x84081F73U, {0x8FE08F80U, 0U}, 0, 0.885, 33.15625},
    {58, 15, 1, 0x84081F75U, {0x8FBE8FF0U, 0U}, 0, 0.89, 32.5},
    {60, 15, 1, 0x3FED4CEFU, {0x8FE08FE0U, 0U}, 0, 0.89, 32.375},
    {62, 15, 1, 0x3FED4CEFU, {0x8FC18FF2U, 0U}, 0, 0.885, 32.5},
    {64, 15, 1, 0x3FED4CEFU, {0x8FF08FF0U, 0U}, 0, 0.8897471, 32.0},
    {66, 15, 1, 0x3FED4CEFU, {0x8FE28FF0U, 0U}, 0, 0.895, 32.25},
    {68, 15, 1, 0x3FED4CEFU, {0x8FE08FE0U, 0U}, 0, 0.915, 32.375},
    {70, 15, 1, 0x80081B7BU, {0x8FF08FC8U, 0U}, 0, 0.91, 32.4375},
    {72, 15, 1, 0x80081B7BU, {0x8FF48FC0U, 0U}, 0, 0.935, 32.46875},
    {74, 15, 1, 0x400036CBU, {0x8F448FFFU, 0U}, 0, 0.995, 33.46875},
    {76, 15, 1, 0x400036CBU, {0x8FE48FFFU, 0U}, 0, 1.0, 32.28125},
    {78, 15, 1, 0x400036CBU, {0x8F448FF9U, 0U}, 0, 1.025, 33.46875},
    {80, 15, 1, 0x8000387BU, {0x8FE08FF7U, 0U}, 0, 1.02, 32.0},
    {82, 15, 1, 0x8000387BU, {0x8FC08FEEU, 0U}, 0, 0.98, 32.5},
    {84, 15, 1, 0x80003779U, {0x8FE88FFEU, 0U}, 0, 0.985, 32.09375},
    {86, 15, 1, 0x80003779U, {0x8FC88FFCU, 0U}, 0, 0.995, 32.375},
    {88, 15, 1, 0x80003779U, {0x8FCA8FFCU, 0U}, 0, 1.03, 32.375},
    {90, 15, 1, 0x80003779U, {0x8FCC8FFEU, 0U}, 0, 1.0, 32.375},
    {92, 15, 1, 0x80003879U, {0x8FFC8FEFU, 0U}, 0, 1.005, 32.28125},
    {94, 15, 1, 0x50003851U, {0x8FF98FFFU, 0U}, 0, 1.005, 32.125},
    {96, 15, 1, 0xD0003751U, {0x8FF98FFFU, 0U}, 0, 1.005, 32.0},
    {98, 15, 1, 0x50003851U, {0x8FF98FF6U, 0U}, 0, 1.045, 32.125},
    {100, 15, 1, 0xD0003931U, {0x8FF98FFFU, 0U}, 0, 1.025, 32.25},
    {102, 15, 1, 0xD0003931U, {0x8FF98FFAU, 0U}, 0, 1.045, 32.28125},
    {104, 15, 1, 0xD0003931U, {0x8FF48FFAU, 0U}, 0, 1.025, 32.34375},
    {106, 15, 1, 0x300031B1U, {0x8FFB8FFCU, 0U}, 0, 1.045, 32.0625},
    {108, 15, 1, 0x300031B1U, {0x8FFA8FFEU, 0U}, 0, 1.045, 32.09375},
    {110, 15, 1, 0x300031B1U, {0x8FFB8FFCU, 0U}, 0, 1.105, 32.0625},
    {112, 15, 1, 0xC00031F1U, {0x8FFE8FFAU, 0U}, 0, 1.045, 31.96875},
    {114, 15, 1, 0x400031F1U, {0x8FFE8FFEU, 0U}, 0, 1.045, 31.9375},
    {116, 15, 1, 0x400031F1U, {0x8FFE8FFEU, 0U}, 0, 1.065, 31.9375},
    {118, 15, 1, 0x40003931U, {0x8FFC8FFCU, 0U}, 0, 1.085, 32.28125},
    {120, 15, 1, 0x40003931U, {0x8FFC8FFCU, 0U}, 0, 1.045, 32.28125},
    {122, 15, 1, 0x40003931U, {0x8FF88FFEU, 0U}, 0, 1.085, 32.25},
    {124, 15, 1, 0x40003931U, {0x8FF88FFCU, 0U}, 0, 1.065, 32.28125},
    {126, 15, 1, 0x80003811U, {0x8FFC8FFCU, 0U}, 0, 1.105, 32.1875},
    {128, 15, 1, 0x80003811U, {0x8FFC8FFCU, 0U}, 0, 1.085, 32.1875},
};

inline const Trellis& trellis(int rate) {
    return *std::ranges::find(kTrellises, rate, &Trellis::rate);
}

// The 256 values of one tile in codebook units, [output][input].
inline std::vector<double> decode_tile(const std::uint8_t* tile, int rate) {
    const Trellis t = trellis(rate);
    const int total = 16 * rate, values = t.values;
    std::vector<int> stream(static_cast<std::size_t>(total));
    for (int at = 0; at < total; ++at) {
        // Little-endian 32-bit words, read from the most significant bit.
        const int word = at / 32, bit = 31 - at % 32;
        stream[std::size_t(at)] = (tile[4 * word + bit / 8] >> (bit % 8)) & 1;
    }
    std::vector<double> out(256);
    for (int slot = 0; slot < 256; ++slot) {
        const int end        = (slot / values + 1) * values * rate / 16;
        std::uint32_t window = 0;
        for (int b = t.window; b > 0; --b) {
            window = window << 1 | std::uint32_t(stream[std::size_t((end - b + total) % total)]);
        }
        const std::uint32_t hash = window * t.hash;
        const double value       = slot % values == 0 ? half_sum(hash & t.masks[0])
                                                      : half_sum(std::rotl(hash, t.turn) & t.masks[1]);
        // A tensor core's operand: lane slot / 8 holds two outputs and four inputs.
        const int lane = slot / 8, j = slot % 8;
        const int output                      = lane / 4 + 8 * (j / 4);
        const int input                       = 2 * (lane % 4) + (j % 2) + 8 * ((j / 2) % 2);
        out[std::size_t(output * 16 + input)] = value;
    }
    return out;
}

struct Basis {
    std::int32_t k = 0, rounds = 1, block = 0;
    std::vector<std::int32_t> permutation;
    std::vector<std::int8_t> signs;
    std::vector<float> boundaries; // empty: absmax
    std::vector<std::int8_t> codes;
    float code_scale = 1.0F, eps = 0.0F;
};

inline Basis make_basis(std::mt19937& rng, std::int32_t k, std::int32_t block, std::int32_t rounds,
                 int levels) {
    Basis b;
    b.k      = k;
    b.block  = block;
    b.rounds = rounds;
    for (std::int32_t round = 0; round < rounds; ++round) {
        std::vector<std::int32_t> order(static_cast<std::size_t>(k));
        std::iota(order.begin(), order.end(), 0);
        std::shuffle(order.begin(), order.end(), rng);
        b.permutation.insert(b.permutation.end(), order.begin(), order.end());
        for (std::int32_t i = 0; i < k; ++i) { b.signs.push_back((rng() & 1U) ? 1 : -1); }
    }
    if (levels > 0) {
        // Uneven cells around zero over +-3 deviations of a coordinate of a unit row.
        const double sigma = 1.0 / std::sqrt(double(k));
        for (int i = 1; i < levels; ++i) {
            const double at = 2.0 * i / levels - 1.0;
            b.boundaries.push_back(float(3.0 * sigma * at * (0.6 + 0.4 * std::fabs(at))));
        }
        for (int i = 0; i < levels; ++i) {
            const double at = (2.0 * i + 1.0) / levels - 1.0;
            b.codes.push_back(std::int8_t(std::lround(125.0 * at * (0.6 + 0.4 * std::fabs(at)))));
        }
        b.code_scale = float(3.0 * sigma / 125.0);
        b.eps        = 1e-10F;
    }
    return b;
}

// x in the basis, FP64 but for the BF16 row between two rounds.
inline std::vector<double> rotate(const Basis& b, std::vector<double> x) {
    std::vector<double> y(x.size());
    for (std::int32_t round = 0; round < b.rounds; ++round) {
        const std::size_t table = std::size_t(round) * std::size_t(b.k);
        for (std::size_t i = 0; i < x.size(); ++i) {
            y[i] = x[std::size_t(b.permutation[table + i])] * b.signs[table + i];
        }
        for (std::size_t half = 1; half < std::size_t(b.block); half *= 2) {
            for (std::size_t i = 0; i < y.size(); ++i) {
                if ((i & half) != 0) { continue; }
                const double left = y[i], right = y[i + half];
                y[i]        = left + right;
                y[i + half] = left - right;
            }
        }
        for (auto& value : y) { value /= std::sqrt(double(b.block)); }
        // A rotation returns the type of its input, so BF16 holds the row between two rounds.
        if (round + 1 < b.rounds) {
            for (auto& value : y) { value = bf16_to_f32(f32_to_bf16(float(value))); }
        }
        x = y;
    }
    return x;
}

// The fast transform of the oracle against the definition H[i][j] = (-1)^popcount(i & j).
inline int transform_definition(std::mt19937& rng) {
    const Basis b = make_basis(rng, 96, 32, 1, 0);
    std::normal_distribution<double> normal;
    std::vector<double> x(96);
    for (auto& value : x) { value = normal(rng); }
    const auto fast = rotate(b, x);
    double worst    = 0;
    for (std::size_t i = 0; i < 96; ++i) {
        double sum = 0;
        for (std::size_t j = 0; j < 32; ++j) {
            const std::size_t from = i / 32 * 32 + j;
            sum += x[std::size_t(b.permutation[from])] * b.signs[from] *
                   ((std::popcount((i % 32) & j) & 1) ? -1.0 : 1.0);
        }
        ninfer::test::keep_largest(worst, std::fabs(sum / std::sqrt(32.0) - fast[i]));
    }
    if (worst < 1e-12) { return 0; }
    std::cerr << "the oracle's Hadamard transform misses its definition by " << worst << '\n';
    return 1;
}

struct Activation {
    std::vector<double> rotated; // the unquantized input in the basis
    std::vector<int> codes;
    double scale = 0; // a code times this is the quantized value
};

inline Activation quantize(const Basis& b, const std::vector<double>& x) {
    Activation a;
    a.rotated = rotate(b, x);
    a.codes.resize(x.size());
    if (b.boundaries.empty()) {
        double peak = 0;
        for (const double v : a.rotated) { peak = std::max(peak, std::fabs(v)); }
        a.scale = std::max(peak, 1e-12) / 127.0;
        for (std::size_t i = 0; i < x.size(); ++i) {
            a.codes[i] = int(std::nearbyint(a.rotated[i] / a.scale));
        }
        return a;
    }
    double squares = 0;
    for (const double v : a.rotated) { squares += v * v; }
    const double norm = std::sqrt(squares);
    for (std::size_t i = 0; i < x.size(); ++i) {
        const double unit = a.rotated[i] / (norm + b.eps);
        std::size_t cell  = 0;
        while (cell < b.boundaries.size() && unit > double(b.boundaries[cell])) { ++cell; }
        a.codes[i] = b.codes[cell];
    }
    a.scale = norm * double(b.code_scale);
    return a;
}

// --- a matrix and its oracle ---------------------------------------------------------------------

struct Matrix {
    std::int32_t n = 0, k = 0;
    int rate = 0;
    std::vector<std::uint8_t> payload; // tiles, then the norms at the geometry's offset
    WeightGeometry geometry;
    // Decoded on demand for the compared rows: value in codebook units.
    std::vector<std::int32_t> rows;
    std::vector<double> values; // [rows.size(), k]

    double norm(std::int32_t row) const {
        const std::uint8_t* at = payload.data() + geometry.scale_offset + 2 * std::size_t(row);
        return bf16_to_f32(std::uint16_t(at[0] | at[1] << 8));
    }
};

inline Matrix make_matrix(std::mt19937& rng, std::int32_t n, std::int32_t k, int rate,
                          std::vector<std::int32_t> rows) {
    Matrix m;
    m.n        = n;
    m.k        = k;
    m.rate     = rate;
    m.geometry = weight_geometry(stq_format(rate), QuantLayout::TrellisTiles,
                                 std::vector<std::uint64_t>{std::uint64_t(n), std::uint64_t(k)});
    m.payload.resize(m.geometry.bytes);
    for (std::size_t i = 0; i + 4 <= m.geometry.code_bytes; i += 4) {
        const std::uint32_t word = rng();
        std::memcpy(m.payload.data() + i, &word, 4);
    }
    std::uniform_real_distribution<float> norm(0.4F, 2.5F);
    for (std::int32_t row = 0; row < n; ++row) {
        const std::uint16_t word = f32_to_bf16(norm(rng));
        std::memcpy(m.payload.data() + m.geometry.scale_offset + 2 * std::size_t(row), &word, 2);
    }
    m.rows = std::move(rows);
    m.values.resize(m.rows.size() * std::size_t(k));
    // The tiles of a row's band, which the rows of one band read in turn.
    std::vector<std::vector<double>> tiles(std::size_t(k / 16));
    std::int32_t held = -1;
    for (std::size_t i = 0; i < m.rows.size(); ++i) {
        const std::int32_t band = m.rows[i] / 16;
        for (std::int32_t tile = 0; tile < k / 16; ++tile) {
            auto& decoded = tiles[std::size_t(tile)];
            if (band != held) {
                const std::size_t at =
                    (std::size_t(band) * std::size_t(k / 16) + std::size_t(tile)) *
                    std::size_t(2 * rate);
                decoded = decode_tile(m.payload.data() + at, rate);
            }
            for (int j = 0; j < 16; ++j) {
                m.values[i * std::size_t(k) + std::size_t(tile * 16 + j)] =
                    decoded[std::size_t((m.rows[i] % 16) * 16 + j)];
            }
        }
        held = band;
    }
    return m;
}

// The rows an oracle compares: whole tiles at both ends and a spread of single rows.
inline std::vector<std::int32_t> sample(std::int32_t n) {
    std::vector<std::int32_t> rows;
    for (std::int32_t row = 0; row < std::min(n, 16); ++row) { rows.push_back(row); }
    for (std::int32_t i = 1; i < 12; ++i) {
        const std::int32_t row = std::int32_t(std::int64_t(n) * i / 12) + i;
        if (row > rows.back() && row < n - 16) { rows.push_back(row); }
    }
    for (std::int32_t row = std::max(n - 16, 16); row < n; ++row) { rows.push_back(row); }
    return rows;
}

struct Products {
    std::vector<double> format; // the format's own arithmetic, [columns][rows]
    std::vector<double> exact;  // represented weights times the unquantized activation
};

inline Products oracle(const Matrix& m, const std::vector<Activation>& x) {
    const Trellis t        = trellis(m.rate);
    const std::size_t rows = m.rows.size(), k = std::size_t(m.k);
    Products out{std::vector<double>(rows * x.size()), std::vector<double>(rows * x.size())};
    std::vector<int> codes(m.values.size());
    for (std::size_t i = 0; i < codes.size(); ++i) {
        codes[i] = int(std::nearbyint(m.values[i] * t.int8));
    }
    for (std::size_t c = 0; c < x.size(); ++c) {
        for (std::size_t r = 0; r < rows; ++r) {
            std::int64_t sum = 0;
            double exact     = 0;
            for (std::size_t i = 0; i < k; ++i) {
                sum += std::int64_t(codes[r * k + i]) * x[c].codes[i];
                exact += m.values[r * k + i] * x[c].rotated[i];
            }
            const double row         = m.norm(m.rows[r]) * t.unit / std::sqrt(double(m.k));
            out.format[c * rows + r] = double(sum) * x[c].scale / t.int8 * row;
            out.exact[c * rows + r]  = exact * row;
        }
    }
    return out;
}

// --- on the device ---

// The tables of a basis on the device.
struct DeviceBasis {
    DeviceBuffer permutation, signs, boundaries, codes;
    RpbhInput input;

    explicit DeviceBasis(const Basis& b)
        : permutation(to_device(b.permutation)), signs(to_device(b.signs)),
          boundaries(to_device(b.boundaries.empty() ? std::vector<float>(1) : b.boundaries)),
          codes(to_device(b.codes.empty() ? std::vector<std::int8_t>(1) : b.codes)) {
        input.permutation = static_cast<const std::int32_t*>(permutation.p);
        input.signs       = static_cast<const std::int8_t*>(signs.p);
        input.rounds      = b.rounds;
        input.block       = b.block;
        if (!b.boundaries.empty()) {
            input.boundaries = static_cast<const float*>(boundaries.p);
            input.codes      = static_cast<const std::int8_t*>(codes.p);
            input.levels     = std::int32_t(b.codes.size());
            input.code_scale = b.code_scale;
            input.eps        = b.eps;
        }
    }
};

} // namespace ninfer::test::stq
