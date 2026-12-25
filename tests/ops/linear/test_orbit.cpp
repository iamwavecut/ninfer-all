// Products of OrbitQuant's STQ matrices (ops/linear/stq/orbit_linear.h) through the public Ops,
// against an FP64 oracle that shares no code with the library. The oracle reads the trellis bit by
// bit and adds the codebook's binary16 halves in integers, rotates the represented BF16 input in
// FP64 (permutation, signs, Hadamard transform), and applies the format's own quantization, which
// defines the product: INT8 codes of the weights and of the activation. A second, wide bound holds
// the result against the product of the represented weights and the unquantized activation.
//
// Shapes are those of Qwen3.5 27B: the mixers' input [N, 5120] and output [5120, 6144], and the
// FFN's gate and up [34816, 5120] and down [5120, 17408]. A subset of rows, tiles of the first and
// last bands among them, keeps the oracle short; every column is compared.
#include "core/arena.h"
#include "core/weight_view.h"
#include "ninfer/ops/attn_input_proj.h"
#include "ninfer/ops/gdn_input_proj.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/linear_add.h"
#include "ninfer/ops/linear_swiglu.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iostream>
#include <numeric>
#include <random>
#include <span>
#include <string>
#include <variant>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::test;

// --- the format ----------------------------------------------------------------------------------

// A binary16 number below 2^-11 in units of 2^-24, the finest binary16 step.
int half_units(std::uint32_t half) {
    const int exponent = int((half >> 10) & 31U), mantissa = int(half & 1023U);
    const int value = exponent == 0 ? mantissa : (mantissa + 1024) * (1 << (exponent - 1));
    return (half & 0x8000U) != 0 ? -value : value;
}

// The binary16 sum of a hash's two halves times 4096, rounded to nearest even as binary16 does.
double half_sum(std::uint32_t hash) {
    const int sum = half_units(hash & 0xFFFFU) + half_units(hash >> 16);
    int step      = 1;
    while (std::abs(sum) / step >= 2048) { step *= 2; }
    return std::nearbyint(double(sum) / step) * step / 4096.0;
}

struct Trellis {
    int fresh, window;      // bits a step adds, bits of a window
    std::uint32_t hash;     // the window times this
    std::uint32_t masks[2]; // of the first and, for two weights a window, the second hash
    double unit;            // codebook units to weights of unit variance
    double int8;            // codebook units to INT8 codes
};

// sushi's pair1-w16-v1 (2 bits) and spec1-w15 (3 and 4 bits) tables, with OrbitQuant's two scales.
Trellis trellis(int bits) {
    switch (bits) {
    case 2:
        return {4, 16, 0x3B22BE15U, {0x8ED78C13U, 0x8ECE8C03U}, 1.0325839, 46.545};
    case 3:
        return {3, 15, 0x84181FB5U, {0x8FE08F80U, 0U}, 0.867, 32.0};
    default:
        return {4, 15, 0x3FED4CEFU, {0x8FF08FF0U, 0U}, 0.8897471, 32.0};
    }
}

// The 256 values of one tile in codebook units, [output][input].
std::vector<double> decode_tile(const std::uint8_t* tile, int bits) {
    const Trellis t = trellis(bits);
    const int total = 256 * bits, values = t.fresh / bits;
    std::vector<int> stream(static_cast<std::size_t>(total));
    for (int at = 0; at < total; ++at) {
        // Little-endian 32-bit words, read from the most significant bit.
        const int word = at / 32, bit = 31 - at % 32;
        stream[std::size_t(at)] = (tile[4 * word + bit / 8] >> (bit % 8)) & 1;
    }
    std::vector<double> out(256);
    for (int slot = 0; slot < 256; ++slot) {
        const int end        = (slot / values + 1) * t.fresh;
        std::uint32_t window = 0;
        for (int b = t.window; b > 0; --b) {
            window = window << 1 | std::uint32_t(stream[std::size_t((end - b + total) % total)]);
        }
        const std::uint32_t hash = window * t.hash;
        const double value       = slot % values == 0 ? half_sum(hash & t.masks[0])
                                                      : half_sum(std::rotl(hash, 3) & t.masks[1]);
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

Basis make_basis(std::mt19937& rng, std::int32_t k, std::int32_t block, std::int32_t rounds,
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
std::vector<double> rotate(const Basis& b, std::vector<double> x) {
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
int transform_definition(std::mt19937& rng) {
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
        worst = std::max(worst, std::fabs(sum / std::sqrt(32.0) - fast[i]));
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

Activation quantize(const Basis& b, const std::vector<double>& x) {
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
    int bits = 0;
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

QType stq_format(int bits) {
    return bits == 2   ? QType::STQ2_ROW_BF16
           : bits == 3 ? QType::STQ3_ROW_BF16
                       : QType::STQ4_ROW_BF16;
}

Matrix make_matrix(std::mt19937& rng, std::int32_t n, std::int32_t k, int bits,
                   std::vector<std::int32_t> rows) {
    Matrix m;
    m.n        = n;
    m.k        = k;
    m.bits     = bits;
    m.geometry = weight_geometry(stq_format(bits), QuantLayout::TrellisTiles,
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
    for (std::size_t i = 0; i < m.rows.size(); ++i) {
        const std::int32_t band = m.rows[i] / 16;
        for (std::int32_t tile = 0; tile < k / 16; ++tile) {
            const std::size_t at = (std::size_t(band) * std::size_t(k / 16) + std::size_t(tile)) *
                                   std::size_t(32 * bits);
            const auto decoded   = decode_tile(m.payload.data() + at, bits);
            for (int j = 0; j < 16; ++j) {
                m.values[i * std::size_t(k) + std::size_t(tile * 16 + j)] =
                    decoded[std::size_t((m.rows[i] % 16) * 16 + j)];
            }
        }
    }
    return m;
}

// The rows an oracle compares: whole tiles at both ends and a spread of single rows.
std::vector<std::int32_t> sample(std::int32_t n) {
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

Products oracle(const Matrix& m, const std::vector<Activation>& x) {
    const Trellis t        = trellis(m.bits);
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

// --- running the Ops -----------------------------------------------------------------------------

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

// A matrix on the device behind the view a loaded model holds.
struct DeviceMatrix {
    DeviceBuffer payload;
    WeightParent parent;

    explicit DeviceMatrix(const Matrix& m) : payload(to_device(m.payload)) {
        parent.geometry = m.geometry;
        parent.data     = static_cast<const std::byte*>(payload.p);
    }

    WeightView rows(std::int32_t first, std::int32_t count) const {
        const std::uint64_t k = parent.geometry.shape[1];
        return {{std::uint64_t(count), k},
                {{&parent, std::uint64_t(first) * k, std::uint64_t(first + count) * k}}};
    }
};

// Transient storage of exactly the bytes an Op asked for, between canaries.
struct Workspace {
    GuardedDeviceBuffer storage;
    WorkspaceArena arena;

    explicit Workspace(std::size_t bytes)
        : storage(std::max<std::size_t>(bytes, 256)),
          arena(DeviceSpan{storage.data(), storage.bytes()}) {}
};

struct Input {
    std::int32_t k = 0, columns = 0;
    std::vector<float> values; // [columns][k], BF16 values
    std::vector<Activation> activations;
    DeviceBuffer device;

    Input(std::mt19937& rng, const Basis& b, std::int32_t count)
        : k(b.k), columns(count), values(make(rng, b.k, count)), device(to_device_bf16(values)) {
        for (std::int32_t c = 0; c < count; ++c) {
            const auto* at = values.data() + std::size_t(c) * std::size_t(k);
            activations.push_back(quantize(b, std::vector<double>(at, at + k)));
        }
    }

    static std::vector<float> make(std::mt19937& rng, std::int32_t k, std::int32_t count) {
        // Columns of different magnitudes, each with a few outliers: what the rotation spreads.
        std::normal_distribution<float> normal;
        std::vector<float> values(std::size_t(k) * std::size_t(count));
        for (std::int32_t c = 0; c < count; ++c) {
            const float size = std::exp2(float(int(rng() % 9U)) - 4.0F);
            auto* at         = values.data() + std::size_t(c) * std::size_t(k);
            for (std::int32_t i = 0; i < k; ++i) { at[i] = normal(rng) * size; }
            for (int i = 0; i < 4; ++i) { at[rng() % std::uint32_t(k)] *= 20.0F; }
        }
        round_to_bf16(values);
        return values;
    }

    Tensor tensor(std::int32_t first, std::int32_t count) const {
        auto* data = static_cast<std::uint16_t*>(device.p) + std::int64_t(first) * k;
        return Tensor(data, DType::BF16, {k, count});
    }
};

// The compared rows of columns [0, count) of a plane [columns][stride].
std::vector<double> pick(const std::vector<double>& plane, std::int32_t stride, std::int32_t first,
                         const std::vector<std::int32_t>& rows, std::int32_t count) {
    std::vector<double> out;
    for (std::int32_t c = 0; c < count; ++c) {
        for (const std::int32_t row : rows) {
            out.push_back(plane[std::size_t(c) * std::size_t(stride) + std::size_t(first + row)]);
        }
    }
    return out;
}

// `got` against the format's product, a column at a time in units of its size: an FP32 rotation can
// move a value over the edge of a code, which moves a sum by one cell of one weight, and a BF16
// output rounds once. Against the unquantized product it is INT8 weights and activations, or the
// codebook's cells, over random operands.
int verify(const std::string& label, std::vector<double> got, std::vector<double> format,
           std::vector<double> exact, std::int32_t columns, double cell, double quantization) {
    const std::size_t rows = got.size() / std::size_t(columns);
    double error           = 0;
    for (std::size_t c = 0; c < std::size_t(columns); ++c) {
        double size = 0;
        for (std::size_t i = c * rows; i < (c + 1) * rows; ++i) { size += exact[i] * exact[i]; }
        size = std::sqrt(size / double(rows));
        for (std::size_t i = c * rows; i < (c + 1) * rows; ++i) {
            got[i] /= size;
            format[i] /= size;
            exact[i] /= size;
            error += (got[i] - exact[i]) * (got[i] - exact[i]);
        }
    }
    int failures          = verify_pointwise(label, got, format, {cell, std::ldexp(1.0, -8)});
    const double relative = std::sqrt(error / double(got.size()));
    std::cout << label << ": relative error " << relative << " against the unquantized product\n";
    if (relative > quantization) {
        std::cerr << label << ": more than " << quantization << " of the unquantized product\n";
        ++failures;
    }
    return failures;
}

template <class T>
std::vector<T> head(const std::vector<T>& values, std::size_t count) {
    return {values.begin(), values.begin() + std::ptrdiff_t(count)};
}

constexpr std::int32_t kWidths[] = {1, 3, 8, 9, 16, 17, 33, 100, 256, 300, 512, 513, 600};
constexpr std::int32_t kColumns  = 600;

int linear_case(const std::string& label, std::mt19937& rng, const Basis& b, std::int32_t n,
                int bits, double cell, double quantization) {
    const Matrix m = make_matrix(rng, n, b.k, bits, sample(n));
    const Input x(rng, b, kColumns);
    const Products want = oracle(m, x.activations);
    const DeviceBasis basis(b);
    const DeviceMatrix device(m);
    const WeightView view = device.rows(0, n);
    ops::WeightInput input{view, ops::LinearPolicy::AllowA8};
    input.basis         = basis.input;
    const auto prepared = ops::prepare_linear_weight(input);
    int failures        = 0;
    std::vector<std::uint16_t> widest;
    for (const DType type : {DType::BF16, DType::FP32}) {
        for (auto width = std::rbegin(kWidths); width != std::rend(kWidths); ++width) {
            const std::int32_t t = *width;
            const std::string at =
                label + (type == DType::BF16 ? " bf16 T=" : " fp32 T=") + std::to_string(t);
            const std::size_t outputs = std::size_t(n) * std::size_t(t);
            GuardedDeviceBuffer out(outputs * (type == DType::BF16 ? 2 : 4));
            Workspace workspace(ops::linear_workspace_capacity_bytes(prepared.weight.qtype, n, b.k,
                                                                     prepared.policy, 1, t));
            Tensor y(out.data(), type, {n, t});
            // The last columns, which start inside a block of the wider call.
            const std::int32_t first = kColumns - t;
            ops::linear(x.tensor(first, t), prepared.weight, y, prepared.policy, workspace.arena,
                        nullptr);
            cuda_synchronize();
            failures += out.verify_guards(at) + workspace.storage.verify_guards(at + " workspace");
            const std::size_t skip = std::size_t(first) * m.rows.size();
            std::vector<double> got;
            if (type == DType::BF16) {
                const auto words = from_device<std::uint16_t>(out.data(), outputs);
                if (widest.empty()) { widest = words; }
                // The sums are integers, so a column has one result at every width.
                if (!std::equal(words.begin(), words.end(),
                                widest.end() - std::ptrdiff_t(outputs))) {
                    std::cerr << at << ": a column differs from its result in the widest call\n";
                    ++failures;
                }
                got = from_device_bf16(out.data(), outputs);
            } else {
                const auto values = from_device<float>(out.data(), outputs);
                got.assign(values.begin(), values.end());
            }
            failures += verify(at, pick(got, n, 0, m.rows, t),
                               {want.format.begin() + std::ptrdiff_t(skip), want.format.end()},
                               {want.exact.begin() + std::ptrdiff_t(skip), want.exact.end()}, t,
                               cell, quantization);
        }
    }
    return failures;
}

int add_case(const std::string& label, std::mt19937& rng, const Basis& b, std::int32_t n, int bits,
             double cell, double quantization) {
    const Matrix m = make_matrix(rng, n, b.k, bits, sample(n));
    const Input x(rng, b, kColumns);
    const Products product = oracle(m, x.activations);
    const DeviceBasis basis(b);
    const DeviceMatrix device(m);
    const WeightView view = device.rows(0, n);
    ops::WeightInput input{view, ops::LinearPolicy::AllowA8};
    input.basis         = basis.input;
    const auto prepared = ops::prepare_linear_weight(input);
    std::vector<float> residual(std::size_t(n) * kColumns);
    fill_uniform(residual, rng(), -2.0F, 2.0F);
    round_to_bf16(residual);
    const auto before          = pick({residual.begin(), residual.end()}, n, 0, m.rows, kColumns);
    std::vector<double> format = product.format, exact = product.exact;
    for (std::size_t i = 0; i < before.size(); ++i) {
        format[i] += before[i];
        exact[i] += before[i];
    }
    int failures = 0;
    for (const std::int32_t t : kWidths) {
        const std::string at      = label + " T=" + std::to_string(t);
        const std::size_t outputs = std::size_t(n) * std::size_t(t);
        GuardedDeviceBuffer out(outputs * 2);
        const DeviceBuffer start = to_device_bf16(head(residual, outputs));
        cuda_check(cudaMemcpy(out.data(), start.p, outputs * 2, cudaMemcpyDeviceToDevice),
                   "residual");
        Workspace workspace(ops::linear_add_workspace_capacity_bytes(prepared.weight.qtype, n, b.k,
                                                                     prepared.policy, 1, t));
        Tensor y(out.data(), DType::BF16, {n, t});
        ops::linear_add(x.tensor(0, t), prepared.weight, y, prepared.policy, workspace.arena,
                        nullptr);
        cuda_synchronize();
        failures += out.verify_guards(at) + workspace.storage.verify_guards(at + " workspace");
        const std::size_t count = std::size_t(t) * m.rows.size();
        failures += verify(at, pick(from_device_bf16(out.data(), outputs), n, 0, m.rows, t),
                           head(format, count), head(exact, count), t, cell, quantization);
    }
    return failures;
}

int swiglu_case(const std::string& label, std::mt19937& rng, const Basis& b, std::int32_t n,
                int bits, double cell, double quantization) {
    // Gate rows, then up rows; the compared rows are the same of both halves.
    const auto half = sample(n);
    auto rows       = half;
    for (const std::int32_t row : half) { rows.push_back(n + row); }
    const Matrix m = make_matrix(rng, 2 * n, b.k, bits, rows);
    const Input x(rng, b, kColumns);
    const Products product = oracle(m, x.activations);
    const auto activate    = [&](const std::vector<double>& plane) {
        std::vector<double> out;
        for (std::size_t c = 0; c < std::size_t(kColumns); ++c) {
            for (std::size_t r = 0; r < half.size(); ++r) {
                const double gate = plane[c * rows.size() + r];
                const double up   = plane[c * rows.size() + half.size() + r];
                out.push_back(gate / (1.0 + std::exp(-gate)) * up);
            }
        }
        return out;
    };
    const auto format = activate(product.format), exact = activate(product.exact);
    const DeviceBasis basis(b);
    const DeviceMatrix device(m);
    const WeightView gate_view = device.rows(0, n), up_view = device.rows(n, n);
    ops::WeightInput gate{gate_view, ops::LinearPolicy::AllowA8};
    ops::WeightInput up{up_view, ops::LinearPolicy::AllowA8};
    gate.basis = up.basis = basis.input;
    const auto prepared = ops::prepare_linear_swiglu_weight(gate, up);
    int failures        = 0;
    for (const std::int32_t t : kWidths) {
        const std::string at      = label + " T=" + std::to_string(t);
        const std::size_t outputs = std::size_t(n) * std::size_t(t);
        GuardedDeviceBuffer out(outputs * 2);
        Workspace workspace(ops::linear_swiglu_workspace_capacity_bytes(
            prepared.weight.qtype, 2 * n, b.k, prepared.policy, 1, t));
        Tensor y(out.data(), DType::BF16, {n, t});
        ops::linear_swiglu(x.tensor(0, t), prepared.weight, y, prepared.policy, workspace.arena,
                           nullptr);
        cuda_synchronize();
        failures += out.verify_guards(at) + workspace.storage.verify_guards(at + " workspace");
        const std::size_t count = std::size_t(t) * half.size();
        failures += verify(at, pick(from_device_bf16(out.data(), outputs), n, 0, half, t),
                           head(format, count), head(exact, count), t, cell, quantization);
    }
    return failures;
}

// The inputs of a mixer: query and gate as two halves of one matrix, key and value of their own, or
// one matrix of all GDN rows.
int projection_case(const std::string& label, std::mt19937& rng, const Basis& b, bool attention,
                    std::array<int, 3> bits, double cell, double quantization) {
    const Input x(rng, b, kColumns);
    const DeviceBasis basis(b);

    struct Part {
        std::size_t matrix;
        std::int32_t first, rows, output, row; // rows of the matrix; where they land
    };

    const std::vector<Part> parts = attention ? std::vector<Part>{{0, 0, 6144, 0, 0},
                                                                  {1, 0, 1024, 2, 0},
                                                                  {0, 6144, 6144, 1, 0},
                                                                  {2, 0, 1024, 3, 0}}
                                              : std::vector<Part>{{0, 0, 2048, 0, 0},
                                                                  {0, 2048, 2048, 0, 2048},
                                                                  {0, 4096, 6144, 0, 4096},
                                                                  {0, 10240, 6144, 1, 0}};
    const std::vector<std::int32_t> heights =
        attention ? std::vector<std::int32_t>{12288, 1024, 1024} : std::vector<std::int32_t>{16384};
    std::vector<Matrix> matrices;
    std::vector<DeviceMatrix> devices;
    std::vector<Products> products;
    for (std::size_t i = 0; i < heights.size(); ++i) {
        matrices.push_back(make_matrix(rng, heights[i], b.k, bits[i], sample(heights[i])));
        devices.emplace_back(matrices.back());
        products.push_back(oracle(matrices.back(), x.activations));
    }
    std::vector<WeightView> views;
    for (const Part& part : parts) {
        views.push_back(devices[part.matrix].rows(part.first, part.rows));
    }
    std::vector<ops::WeightInput> inputs;
    for (const WeightView& view : views) {
        inputs.push_back({view, ops::LinearPolicy::AllowA8});
        inputs.back().basis = basis.input;
    }
    const auto prepared =
        attention ? ops::prepare_attn_input_proj_weights(inputs[0], inputs[1], inputs[2], inputs[3])
                  : ops::prepare_gdn_input_proj_weights(inputs[0], inputs[1], inputs[2], inputs[3]);
    const auto& weights = std::get<ops::PartProjectionWeights>(prepared);
    int failures        = 0;
    // Rows that follow one another in the matrix and in their output are one product.
    if (weights.parts.size() != (attention ? 4U : 2U)) {
        std::cerr << label << ": " << weights.parts.size() << " products\n";
        ++failures;
    }
    const std::vector<std::int32_t> sizes = attention
                                                ? std::vector<std::int32_t>{6144, 6144, 1024, 1024}
                                                : std::vector<std::int32_t>{10240, 6144};
    for (const std::int32_t t : kWidths) {
        const std::string at = label + " T=" + std::to_string(t);
        std::vector<GuardedDeviceBuffer> outs;
        std::vector<Tensor> y;
        for (const std::int32_t rows : sizes) {
            outs.emplace_back(std::size_t(rows) * std::size_t(t) * 2);
            y.emplace_back(outs.back().data(), DType::BF16,
                           std::initializer_list<std::int32_t>{rows, t});
        }
        const std::size_t bytes = attention
                                      ? ops::attn_input_proj_workspace_capacity_bytes(weights, 1, t)
                                      : ops::gdn_input_proj_workspace_capacity_bytes(weights, 1, t);
        Workspace workspace(bytes);
        if (attention) {
            ops::attn_input_proj(x.tensor(0, t), weights, y[0], y[1], y[2], y[3], workspace.arena,
                                 nullptr);
        } else {
            ops::gdn_input_proj(x.tensor(0, t), weights, y[0], y[1], workspace.arena, nullptr);
        }
        cuda_synchronize();
        failures += workspace.storage.verify_guards(at + " workspace");
        std::vector<std::vector<double>> planes;
        for (std::size_t i = 0; i < sizes.size(); ++i) {
            failures += outs[i].verify_guards(at);
            planes.push_back(
                from_device_bf16(outs[i].data(), std::size_t(sizes[i]) * std::size_t(t)));
        }
        for (std::size_t i = 0; i < heights.size(); ++i) {
            // Every compared row of the matrix, found in the output of the part that holds it.
            std::vector<double> got;
            const auto& rows = matrices[i].rows;
            for (std::int32_t c = 0; c < t; ++c) {
                for (const std::int32_t row : rows) {
                    for (const Part& part : parts) {
                        if (part.matrix != i || row < part.first || row >= part.first + part.rows) {
                            continue;
                        }
                        const auto out = std::size_t(part.output);
                        got.push_back(planes[out][std::size_t(c) * std::size_t(sizes[out]) +
                                                  std::size_t(part.row + row - part.first)]);
                    }
                }
            }
            const std::size_t count = std::size_t(t) * rows.size();
            failures +=
                verify(at + " matrix " + std::to_string(i), got, head(products[i].format, count),
                       head(products[i].exact, count), t, cell, quantization);
        }
    }
    return failures;
}

} // namespace

int main() {
    try {
        std::mt19937 rng(20261225);
        int failures = transform_definition(rng);
        if (cuda_unavailable()) { return failures ? 1 : 77; }
        // INT8 activations by absmax: a code is a 127th of the largest value.
        failures += linear_case("mixer output 5120x6144 4 bits", rng,
                                make_basis(rng, 6144, 2048, 1, 0), 5120, 4, 2e-3, 0.05);
        failures += swiglu_case("gate_up 34816x5120 4 bits", rng, make_basis(rng, 5120, 1024, 1, 0),
                                17408, 4, 4e-3, 0.08);
        failures += projection_case("attention 5120 4/2/3 bits", rng,
                                    make_basis(rng, 5120, 1024, 1, 0), true, {4, 2, 3}, 2e-3, 0.05);
        // Two rotations and a codebook of 16 cells.
        failures += projection_case("gdn 16384x5120 2 bits", rng, make_basis(rng, 5120, 256, 2, 16),
                                    false, {2, 0, 0}, 2e-2, 0.4);
        // A column of 17,408 values is wider than the shared memory of a block on GPUs before
        // Ampere.
        failures += add_case("down 5120x17408 3 bits", rng, make_basis(rng, 17408, 1024, 1, 64),
                             5120, 3, 1e-2, 0.2);
        if (failures) { std::cerr << failures << " STQ product check(s) failed\n"; }
        return failures ? 1 : 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
