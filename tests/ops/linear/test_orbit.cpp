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
#include "largest_error.h"
#include "ninfer/ops/attn_input_proj.h"
#include "ninfer/ops/gdn_input_proj.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/linear_add.h"
#include "ninfer/ops/linear_swiglu.h"
#include "ops/common/device_multiprocessors.h"
#include "ops/linear/stq/orbit_linear.h"
#include "ops/linear/stq/orbit_long_block.h"
#include "ops/linear/stq/orbit_long_rows.h"
#include "ops/linear/stq/orbit_rows.h"
#include "ops/op_tester.h"
#include "ops/stq_oracle.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <span>
#include <string>
#include <variant>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::test;
using namespace ninfer::test::stq;

// --- running the Ops -----------------------------------------------------------------------------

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
                int rate, double cell, double quantization) {
    const Matrix m = make_matrix(rng, n, b.k, rate, sample(n));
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

int add_case(const std::string& label, std::mt19937& rng, const Basis& b, std::int32_t n, int rate,
             double cell, double quantization) {
    const Matrix m = make_matrix(rng, n, b.k, rate, sample(n));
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
                int rate, double cell, double quantization) {
    // Gate rows, then up rows; the compared rows are the same of both halves.
    const auto half = sample(n);
    auto rows       = half;
    for (const std::int32_t row : half) { rows.push_back(n + row); }
    const Matrix m = make_matrix(rng, 2 * n, b.k, rate, rows);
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
                    std::array<int, 3> rates, double cell, double quantization) {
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
        matrices.push_back(make_matrix(rng, heights[i], b.k, rates[i], sample(heights[i])));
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

// Matrices of one input in one call, of several widths and bases in a mixed order and more of one
// width than a launch takes, each into its own rows of a wider output: the bits of each alone in
// calls of sixteen columns, whose kernels are others. The widest call has more columns than share
// one quantized input.
int together_case() {
    std::mt19937 rng(20261228);
    constexpr std::int32_t k = 2048, kMost = 2050, kAbove = 16, kStride = 2560;
    const std::array bases{make_basis(rng, k, 1024, 1, 0), make_basis(rng, k, 512, 2, 0)};
    const std::array device_bases{DeviceBasis(bases[0]), DeviceBasis(bases[1])};

    struct Part {
        std::int32_t rows;
        int rate, basis;
        DType type;
    };

    constexpr DType kF = DType::FP32, kB = DType::BF16;
    const std::vector<Part> parts{{2048, 80, 0, kB}, {256, 80, 0, kF},  {640, 64, 1, kB},
                                  {1024, 80, 0, kB}, {512, 48, 0, kB},  {256, 80, 0, kB},
                                  {640, 80, 0, kB},  {768, 80, 0, kF},  {512, 80, 0, kB},
                                  {1536, 64, 1, kF}, {2048, 48, 0, kF}, {256, 80, 1, kB}};
    std::vector<DeviceMatrix> matrices;
    std::vector<WeightView> views;
    std::vector<ops::SingleProjectionWeight> prepared;
    matrices.reserve(parts.size());
    for (const Part& part : parts) {
        const Basis& b = bases[std::size_t(part.basis)];
        matrices.emplace_back(make_matrix(rng, part.rows, k, part.rate, {0}));
        views.push_back(matrices.back().rows(0, part.rows));
        ops::WeightInput input{views.back(), ops::LinearPolicy::AllowA8};
        input.basis = device_bases[std::size_t(&b - bases.data())].input;
        prepared.push_back(ops::prepare_linear_weight(input));
    }
    const DeviceBuffer x = to_device_bf16(Input::make(rng, k, kMost));
    const auto columns   = [&](std::int32_t first, std::int32_t count) {
        return Tensor(static_cast<std::uint16_t*>(x.p) + std::int64_t(first) * k, kB, {k, count});
    };
    const auto capacity = [&](std::int32_t count) {
        std::size_t bytes = 0;
        for (std::size_t i = 0; i < parts.size(); ++i) {
            bytes = std::max(
                bytes, ops::linear_workspace_capacity_bytes(prepared[i].weight.qtype, parts[i].rows,
                                                            k, prepared[i].policy, 1, count) +
                           std::size_t(parts[i].rows) * std::size_t(count) * 4 + 256);
        }
        return bytes;
    };
    std::vector<std::vector<std::uint8_t>> alone;
    Workspace narrow(capacity(16));
    for (std::size_t i = 0; i < parts.size(); ++i) {
        const std::size_t width = parts[i].type == kB ? 2 : 4, row = parts[i].rows * width;
        const DeviceBuffer out(row * kMost);
        for (std::int32_t first = 0; first < kMost; first += 16) {
            const std::int32_t count = std::min(16, kMost - first), from = first + count - 16;
            Tensor y(static_cast<std::byte*>(out.p) + std::size_t(from) * row, parts[i].type,
                     {parts[i].rows, 16});
            ops::linear(columns(from, 16), prepared[i].weight, y, prepared[i].policy, narrow.arena,
                        nullptr);
        }
        cuda_synchronize();
        alone.push_back(from_device<std::uint8_t>(out.p, row * kMost));
    }
    int failures = 0;
    for (const std::int32_t t : {1, 2, 5, 8, 9, 100, kMost}) {
        const std::string at = "together T=" + std::to_string(t);
        // Qwen4 batches its requests' columns where these say so.
        if (!std::ranges::all_of(prepared, [&](const ops::SingleProjectionWeight& p) {
                return ops::linear_columns_together(p.weight, t) &&
                       ops::linear_columns_alone(p.weight, t);
            })) {
            std::cerr << at << ": an STQ matrix does not take its columns in one call\n";
            ++failures;
        }
        std::vector<DeviceBuffer> outs;
        std::vector<Tensor> y;
        y.reserve(parts.size());
        std::vector<ops::LinearInto> list;
        for (std::size_t i = 0; i < parts.size(); ++i) {
            const std::size_t bytes =
                std::size_t(kStride) * std::size_t(t) * (parts[i].type == kB ? 2 : 4);
            outs.push_back(to_device(std::vector<std::uint8_t>(bytes, 0x5A)));
            y.emplace_back(outs.back().p, parts[i].type,
                           std::initializer_list<std::int32_t>{kStride, t});
            list.push_back({&prepared[i].weight, &y.back(), prepared[i].policy, kAbove});
        }
        Workspace workspace(capacity(t));
        ops::linear_together(columns(0, t), list, workspace.arena, nullptr);
        cuda_synchronize();
        failures += workspace.storage.verify_guards(at + " workspace");
        for (std::size_t i = 0; i < parts.size(); ++i) {
            const std::size_t width = parts[i].type == kB ? 2 : 4, row = parts[i].rows * width;
            const std::size_t stride = kStride * width, above = kAbove * width;
            auto want = std::vector<std::uint8_t>(stride * std::size_t(t), 0x5A);
            for (std::size_t c = 0; c < std::size_t(t); ++c) {
                std::copy_n(alone[i].begin() + std::ptrdiff_t(c * row), row,
                            want.begin() + std::ptrdiff_t(c * stride + above));
            }
            if (from_device<std::uint8_t>(outs[i].p, want.size()) != want) {
                std::cerr << at << ": matrix " << i << " differs from its rows alone\n";
                ++failures;
            }
        }
    }
    return failures;
}

// --- decoded rows (ops/linear/stq/orbit_rows.h)
// ---------------------------------------------------

// The weight of value `v` in units of the codebook, in the basis.
double represented(const Matrix& m, std::size_t row, std::size_t input) {
    return m.values[row * std::size_t(m.k) + input] * trellis(m.rate).unit * m.norm(m.rows[row]) /
           std::sqrt(double(m.k));
}

// BF16 values against FP64 ones: one rounding, and the FP32 products before it.
int same_rounding(const std::string& label, const std::vector<double>& got,
                  const std::vector<double>& want, double slack) {
    for (std::size_t i = 0; i < want.size(); ++i) {
        if (std::fabs(got[i] - want[i]) <= std::fabs(want[i]) * std::ldexp(1.0, -8) + slack) {
            continue;
        }
        std::cerr << label << ": value " << i << " is " << got[i] << ", not " << want[i] << '\n';
        return 1;
    }
    return 0;
}

// The head matrices of Hy4-Flash: of each head's 448 rows its 192 key rows or its 256 value rows.
int decoded_rows_case(std::mt19937& rng, int rate) {
    constexpr std::int32_t kHeads = 3, kGroup = 448, kInputs = 512;
    std::vector<std::int32_t> all(std::size_t(kHeads * kGroup));
    std::iota(all.begin(), all.end(), 0);
    const Matrix m = make_matrix(rng, kHeads * kGroup, kInputs, rate, all);
    const DeviceMatrix device(m);
    const Weight weight = native_weight(device.rows(0, m.n));
    int failures        = 0;
    for (const auto& [first, count] : {std::pair{0, 192}, std::pair{192, 256}, std::pair{5, 1}}) {
        const std::string label =
            "decoded rows at " + std::to_string(rate) + "/16 bits from " + std::to_string(first);
        const std::size_t values = std::size_t(kHeads) * std::size_t(count) * kInputs;
        GuardedDeviceBuffer out(values * 2);
        ops::detail::orbit_decode_rows(weight, kGroup, first, count,
                                       static_cast<__nv_bfloat16*>(out.data()), nullptr);
        cuda_synchronize();
        std::vector<double> want;
        for (std::int32_t head = 0; head < kHeads; ++head) {
            for (std::int32_t row = first; row < first + count; ++row) {
                for (std::size_t k = 0; k < kInputs; ++k) {
                    want.push_back(represented(m, std::size_t(head * kGroup + row), k));
                }
            }
        }
        failures += out.verify_guards(label) +
                    same_rounding(label, from_device_bf16(out.data(), values), want, 0);
    }
    return failures;
}

// The kernels for Hadamard blocks beyond a device's shared memory, on every device. An FP32
// transform may move a value over the edge of its code, by one code of INT8 or one cell.
int long_block_case(std::mt19937& rng, const Basis& b) {
    constexpr std::int32_t kColumns = 5;
    const Input input(rng, b, kColumns);
    const DeviceBasis basis(b);
    const std::string label  = "long block " + std::to_string(b.k) + "/" + std::to_string(b.block) +
                               " rounds " + std::to_string(b.rounds) + " levels " +
                               std::to_string(b.codes.size());
    const std::size_t values = std::size_t(kColumns) * std::size_t(b.k);
    GuardedDeviceBuffer turned(values * 2), codes(values), scales(kColumns * sizeof(float));
    const auto* x = static_cast<const __nv_bfloat16*>(input.device.p);
    if (b.rounds == 2) {
        ops::detail::orbit_rotate_long(x, basis.input, 0, b.k, kColumns,
                                       static_cast<__nv_bfloat16*>(turned.data()), nullptr);
        x = static_cast<const __nv_bfloat16*>(turned.data());
    }
    ops::detail::orbit_quantize_long(x, basis.input, b.k, kColumns,
                                     static_cast<std::int8_t*>(codes.data()),
                                     static_cast<float*>(scales.data()), nullptr);
    cuda_synchronize();
    int failures =
        turned.verify_guards(label) + codes.verify_guards(label) + scales.verify_guards(label);
    const auto got        = from_device<std::int8_t>(codes.data(), values);
    const auto got_scales = from_device<float>(scales.data(), kColumns);
    // Codes in the order of the cells: how far apart two of them are.
    const auto cell = [&](int code) {
        return b.codes.empty() ? code : int(std::ranges::find(b.codes, code) - b.codes.begin());
    };
    std::size_t moved = 0;
    int furthest      = 0;
    double scale      = 0;
    for (std::size_t c = 0; c < std::size_t(kColumns); ++c) {
        const Activation& want = input.activations[c];
        ninfer::test::keep_largest(
            scale, std::fabs(got_scales[c] * double(b.code_scale) / want.scale - 1.0));
        for (std::size_t i = 0; i < std::size_t(b.k); ++i) {
            const int off = std::abs(cell(got[c * std::size_t(b.k) + i]) - cell(want.codes[i]));
            moved += off != 0;
            furthest = std::max(furthest, off);
        }
    }
    // Between two rounds BF16 rounds a tie either way, half a unit of 2^-8 of a value.
    const double allowed = b.rounds == 2 ? 1e-2 : 1e-3;
    std::cout << label << ": " << moved << " of " << values << " codes moved, scale off by "
              << scale << '\n';
    if (furthest > 1 || double(moved) > allowed * double(values) ||
        scale > (b.rounds == 2 ? 1e-3 : 1e-6)) {
        std::cerr << label << ": codes up to " << furthest << " apart\n";
        ++failures;
    }
    return failures;
}

int long_blocks(std::mt19937& rng) {
    int failures = 0;
    for (const auto& [k, block] : {std::pair{16384, 16384}, std::pair{32768, 16384},
                                   std::pair{32768, 32768}, std::pair{24576, 8192}}) {
        for (const int levels : {0, 16}) {
            for (const int rounds : {1, 2}) {
                failures += long_block_case(rng, make_basis(rng, k, block, rounds, levels));
            }
        }
    }
    return failures;
}

// A few long columns, whose parts several blocks turn: the codes and scales of the library's
// kernel, which turns a column in one block, bit for bit, and those of the FP64 oracle. Every
// fourth column is zero, or has an infinity or a NaN, which the oracle leaves out.
int long_rows_case(std::mt19937& rng, const Basis& b, std::int32_t columns, bool shared_out) {
    const Input input(rng, b, columns);
    const DeviceBasis basis(b);
    const std::string label = "long rows " + std::to_string(columns) + " x " + std::to_string(b.k) +
                              "/" + std::to_string(b.block) + " rounds " + std::to_string(b.rounds);
    const std::size_t k = std::size_t(b.k), values = std::size_t(columns) * k;
    std::vector<float> x = input.values;
    for (std::size_t c = 3; c < std::size_t(columns); c += 4) {
        if (c % 3 == 0) {
            std::fill_n(x.begin() + std::ptrdiff_t(c * k), k, 0.0F);
        } else {
            x[c * k + rng() % k] = c % 3 == 1 ? std::numeric_limits<float>::infinity()
                                              : std::numeric_limits<float>::quiet_NaN();
        }
    }
    const DeviceBuffer d_x = to_device_bf16(x), rotated(values * 2);
    GuardedDeviceBuffer turned(ops::detail::orbit_parts_bytes(b.k, columns)), codes(values),
        scales(std::size_t(columns) * sizeof(float));
    int failures = 0;
    // Whether the device shares these columns out at all, asked of the last round alone.
    if (ops::detail::orbit_quantize_parts(
            static_cast<const __nv_bfloat16*>(d_x.p), basis.input, b.k, columns, turned.data(),
            static_cast<std::int8_t*>(codes.data()), static_cast<float*>(scales.data()),
            nullptr) != shared_out) {
        std::cerr << label << ": " << (shared_out ? "not " : "") << "shared out\n";
        ++failures;
    }
    cuda_synchronize();
    std::vector<std::int8_t> got[2];
    std::vector<std::uint32_t> got_scales[2]; // the words of the FP32 values
    for (int i = 0; i < 2; ++i) {
        codes.fill(0x80); // no code
        scales.fill(0xa5);
        ops::detail::orbit_quantize(
            d_x.p, basis.input, b.k, columns, rotated.p, static_cast<std::int8_t*>(codes.data()),
            static_cast<float*>(scales.data()), nullptr, i == 0 ? nullptr : turned.data());
        cuda_synchronize();
        failures +=
            turned.verify_guards(label) + codes.verify_guards(label) + scales.verify_guards(label);
        got[i]        = from_device<std::int8_t>(codes.data(), values);
        got_scales[i] = from_device<std::uint32_t>(scales.data(), std::size_t(columns));
    }
    if (got[0] != got[1] || got_scales[0] != got_scales[1]) {
        std::cerr << label << ": the parts of a column have other codes than the whole\n";
        ++failures;
    }
    std::size_t moved = 0, compared = 0;
    int furthest = 0;
    double scale = 0;
    for (std::size_t c = 0; c < std::size_t(columns); ++c) {
        if (c % 4 == 3) { continue; }
        const Activation& want = input.activations[c];
        ninfer::test::keep_largest(
            scale, std::fabs(double(std::bit_cast<float>(got_scales[1][c])) / want.scale - 1));
        for (std::size_t i = 0; i < k; ++i) {
            const int off = std::abs(int(got[1][c * k + i]) - want.codes[i]);
            moved += off != 0;
            furthest = std::max(furthest, off);
        }
        compared += k;
    }
    // As in long_block_case: BF16 rounds a tie between two rounds either way.
    if (furthest > 1 || double(moved) > (b.rounds == 2 ? 1e-2 : 1e-3) * double(compared) ||
        scale > (b.rounds == 2 ? 1e-3 : 1e-6)) {
        std::cerr << label << ": " << moved << " codes moved by up to " << furthest
                  << ", scale off by " << scale << '\n';
        ++failures;
    }
    return failures;
}

int long_rows(std::mt19937& rng) {
    int failures = 0;
    // 2,048 values keep a multiprocessor busy; more columns than that go to the library.
    const std::int64_t held = std::int64_t(ops::detail::current_device_multiprocessors(1)) * 2048;
    for (const auto& [k, block] : {std::pair{19968, 512}, std::pair{17408, 1024},
                                   std::pair{12288, 4096}, std::pair{36864, 512}}) {
        for (const int rounds : {1, 2}) {
            const Basis b = make_basis(rng, k, block, rounds, 0);
            const int fit = int(std::min<std::int64_t>(held / k, 16));
            std::cout << "long rows of " << k << ": up to " << fit << " shared out\n";
            std::vector<int> counts{1, 2, 3, fit, fit + 1};
            std::sort(counts.begin(), counts.end());
            counts.erase(std::unique(counts.begin(), counts.end()), counts.end());
            for (const int columns : counts) {
                if (columns > 0) { failures += long_rows_case(rng, b, columns, columns <= fit); }
            }
        }
    }
    return failures;
}

// Rows of a token table, turned back: the rotation of a result is the stored row.
int table_case(std::mt19937& rng, int rate, const Basis& b) {
    constexpr std::int32_t kRows = 160, kStride = 4;
    const std::vector<std::int32_t> ids{0, 159, 17, 17, 96, 31};
    const Matrix m = make_matrix(rng, kRows, b.k, rate, ids);
    const DeviceMatrix device(m);
    const DeviceBasis basis(b);
    Weight weight = native_weight(device.rows(0, kRows));
    weight.rpbh   = basis.input;
    const std::string label =
        "table rows of " + std::to_string(b.k) + " at " + std::to_string(rate) + "/16 bits";
    const std::size_t stride = std::size_t(b.k) + kStride;
    const std::vector<float> filled(ids.size() * stride, -7.0F);
    const DeviceBuffer out = to_device(filled), d_ids = to_device(ids);
    ops::detail::orbit_table_rows(weight, static_cast<const std::int32_t*>(d_ids.p),
                                  std::int32_t(ids.size()), static_cast<float*>(out.p),
                                  std::int64_t(stride), nullptr);
    cuda_synchronize();
    const auto values = from_device<float>(out.p, filled.size());
    int failures      = 0;
    if (b.k <= 8192 || basis.input.rounds == 1) { // the BF16 form gives the same rows
        const DeviceBuffer words = to_device(std::vector<std::uint16_t>(filled.size(), 0x1234));
        ops::detail::orbit_table_rows(
            weight, static_cast<const std::int32_t*>(d_ids.p), std::int32_t(ids.size()),
            static_cast<__nv_bfloat16*>(words.p), std::int64_t(stride), nullptr);
        cuda_synchronize();
        const auto held = from_device<std::uint16_t>(words.p, filled.size());
        for (std::size_t i = 0; i < held.size(); ++i) {
            const std::uint16_t want =
                i % stride < std::size_t(b.k) ? f32_to_bf16(values[i]) : std::uint16_t(0x1234);
            if (held[i] != want) {
                std::cerr << label << ": the BF16 row differs at value " << i << '\n';
                return failures + 1;
            }
        }
    }
    for (std::size_t i = 0; i < ids.size(); ++i) {
        const auto* at = values.data() + i * stride;
        std::vector<double> want, got;
        double size = 0;
        for (std::size_t k = 0; k < std::size_t(b.k); ++k) {
            want.push_back(represented(m, i, k));
            size += want.back() * want.back();
            if (bf16_to_f32(f32_to_bf16(at[k])) != at[k]) {
                std::cerr << label << ": a value is no BF16 number\n";
                return failures + 1;
            }
        }
        // Each of the K values is rounded once, which the rotation spreads over all of them.
        got                = rotate(b, std::vector<double>(at, at + b.k));
        const double slack = std::ldexp(std::sqrt(size / double(b.k)), -6);
        failures += same_rounding(label + ", row " + std::to_string(ids[i]), got, want, slack);
        for (std::size_t k = std::size_t(b.k); k < stride; ++k) {
            if (at[k] != -7.0F) {
                std::cerr << label << ": wrote past a row\n";
                return failures + 1;
            }
        }
    }
    return failures;
}

// The tile of OrbitQuant's description of the 5-bit width: byte k is (37 k + 11) % 256.
int published_tile() {
    Matrix m;
    m.n = m.k  = 16;
    m.rate     = 80;
    m.geometry = weight_geometry(QType::STQ5_ROW_BF16, QuantLayout::TrellisTiles,
                                 std::vector<std::uint64_t>{16, 16});
    m.payload.resize(m.geometry.bytes);
    for (std::size_t i = 0; i < 160; ++i) { m.payload[i] = std::uint8_t(37 * i + 11); }
    const std::uint16_t four = f32_to_bf16(4.0F); // over sqrt(16)
    for (std::size_t row = 0; row < 16; ++row) {
        std::memcpy(m.payload.data() + m.geometry.scale_offset + 2 * row, &four, 2);
    }
    const double want[2][4] = {{-0.205810546875, 0.145263671875, 0.9443359375, -1.2060546875},
                               {-0.278076171875, -0.07421875, -0.94140625, -1.0302734375}};
    const auto decoded      = decode_tile(m.payload.data(), 80);
    const DeviceMatrix device(m);
    const DeviceBuffer out(256 * 2);
    ops::detail::orbit_decode_rows(native_weight(device.rows(0, 16)), 16, 0, 16,
                                   static_cast<__nv_bfloat16*>(out.p), nullptr);
    cuda_synchronize();
    const auto got = from_device_bf16(out.p, 256);
    int failures   = 0;
    for (const std::size_t at : {std::size_t(0), std::size_t(15 * 16 + 12)}) {
        const double* values = want[at == 0 ? 0 : 1];
        for (std::size_t i = 0; i < 4; ++i) {
            if (decoded[at + i] != values[i]) {
                std::cerr << "the oracle misreads the published 5-bit tile\n";
                ++failures;
            }
        }
        failures += same_rounding(
            "the published 5-bit tile",
            {got.begin() + std::ptrdiff_t(at), got.begin() + std::ptrdiff_t(at + 4)},
            {values[0] * 1.02, values[1] * 1.02, values[2] * 1.02, values[3] * 1.02}, 0);
    }
    return failures;
}

int decoded_rows(std::mt19937& rng) {
    int failures = published_tile();
    for (const Trellis& t : kTrellises) { failures += decoded_rows_case(rng, t.rate); }
    failures += table_case(rng, 80, make_basis(rng, 3072, 1024, 1, 0));
    failures += table_case(rng, 32, make_basis(rng, 1536, 512, 2, 0));
    failures += table_case(rng, 102, make_basis(rng, 1536, 512, 1, 0));
    // Wider than two copies of a row in 48 KiB of shared memory.
    failures += table_case(rng, 80, make_basis(rng, 6656, 512, 2, 0));
    failures += table_case(rng, 64, make_basis(rng, 12288, 4096, 1, 0));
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
                                make_basis(rng, 6144, 2048, 1, 0), 5120, 64, 2e-3, 0.05);
        failures += swiglu_case("gate_up 34816x5120 4 bits", rng, make_basis(rng, 5120, 1024, 1, 0),
                                17408, 64, 4e-3, 0.08);
        failures += together_case();
        failures += decoded_rows(rng);
        failures += long_blocks(rng);
        // Hy4-Flash's matrices: the output of its 64 heads, whose rotation is one Hadamard block,
        // and the pair of the dense block.
        failures += linear_case("heads output 3072x16384 5 bits", rng,
                                make_basis(rng, 16384, 16384, 1, 0), 3072, 80, 2e-3, 0.05);
        failures += swiglu_case("gate_up 27648x3072 5 bits", rng, make_basis(rng, 3072, 1024, 1, 0),
                                13824, 80, 4e-3, 0.08);
        // The widths that run in the kernels of the experts. The BF16 row between two rounds may be
        // rounded to the other side of a tie, and then an activation code differs by one. The fewer
        // the inputs, the more one code moves: 1 / 127 of a peak of 4 deviations times a weight of
        // 3 is 2.4e-3 of a sum over 1,536.
        failures += linear_case("output 3088x1536 1.5 bits", rng, make_basis(rng, 1536, 512, 1, 0),
                                3088, 24, 4e-3, 0.05);
        failures += linear_case("output 1024x3072 1.75 bits", rng,
                                make_basis(rng, 3072, 1024, 2, 0), 1024, 28, 2e-2, 0.05);
        failures += swiglu_case("gate_up 4096x2560 2.5 bits", rng, make_basis(rng, 2560, 512, 1, 0),
                                2048, 40, 4e-3, 0.08);
        failures += add_case("down 2560x2048 1.75 bits", rng, make_basis(rng, 2048, 1024, 1, 64),
                             2560, 28, 1e-2, 0.2);
        // 97 tiles of a row, which no kernel's group of tiles divides, at the widths with decoders
        // of their own.
        for (const int rate : {32, 48, 80}) {
            failures += linear_case("output 1040x1552 at " + std::to_string(rate) + "/16 bits", rng,
                                    make_basis(rng, 1552, 16, 2, 0), 1040, rate, 2e-2, 0.05);
        }
        // Widths that share one decoder.
        failures += linear_case("output 1024x1536 1 bit", rng, make_basis(rng, 1536, 512, 1, 0),
                                1024, 16, 4e-3, 0.05);
        failures += linear_case("output 1024x1536 2.375 bits", rng,
                                make_basis(rng, 1536, 512, 1, 0), 1024, 38, 4e-3, 0.05);
        failures += swiglu_case("gate_up 4096x2560 3.5 bits", rng, make_basis(rng, 2560, 512, 1, 0),
                                2048, 56, 4e-3, 0.08);
        failures += add_case("down 2560x2048 6.625 bits", rng, make_basis(rng, 2048, 1024, 1, 64),
                             2560, 106, 1e-2, 0.2);
        failures +=
            projection_case("attention 5120 8/2/1.125 bits", rng, make_basis(rng, 5120, 1024, 1, 0),
                            true, {128, 32, 18}, 2e-3, 0.05);
        failures += projection_case("attention 5120 4/2/3 bits", rng,
                                    make_basis(rng, 5120, 1024, 1, 0), true, {64, 32, 48}, 2e-3,
                                    0.05);
        // Two rotations and a codebook of 16 cells.
        failures += projection_case("gdn 16384x5120 2 bits", rng, make_basis(rng, 5120, 256, 2, 16),
                                    false, {32, 0, 0}, 2e-2, 0.4);
        // A column of 17,408 values is wider than the shared memory of a block on GPUs before
        // Ampere.
        failures += add_case("down 5120x17408 3 bits", rng, make_basis(rng, 17408, 1024, 1, 64),
                             5120, 48, 1e-2, 0.2);
        failures += long_rows(rng);
        if (failures) { std::cerr << failures << " STQ product check(s) failed\n"; }
        return failures ? 1 : 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
