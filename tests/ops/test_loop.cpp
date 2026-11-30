#include "core/arena.h"
#include "core/device_buffer.h"
#include "ninfer/ops/loop.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

// One BF16 rounding of the stored activation.
constexpr PointwiseCriterion bf16_store() { return {/*absolute*/ 2e-3, /*relative*/ 3.95e-3}; }

std::vector<float> uniform(std::size_t n, std::uint32_t seed, float lo, float hi, bool bf16 = false) {
    std::vector<float> v(n);
    fill_uniform(v, seed, lo, hi);
    if (bf16) { round_to_bf16(v); }
    return v;
}

// An FP32 result against its FP64 value: within 1e-5 of the summed magnitudes plus 1e-6.
int verify_sums(const std::string& label, const std::vector<double>& got,
                const std::vector<double>& expected, const std::vector<double>& magnitude) {
    int failures = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double limit = 1e-5 * magnitude[i] + 1e-6;
        if (!(std::abs(got[i] - expected[i]) <= limit)) {
            if (failures < 3) {
                std::cerr << label << ": element " << i << " is " << got[i] << ", expected "
                          << expected[i] << '\n';
            }
            ++failures;
        }
    }
    return failures == 0 ? 0 : 1;
}

struct Workspace {
    explicit Workspace(std::size_t bytes) : buffer(std::max<std::size_t>(bytes, 256)) {}
    DeviceBuffer buffer;
    WorkspaceArena arena() { return WorkspaceArena(DeviceSpan{buffer.p, buffer.bytes}); }
};

// --- lowrank_project ------------------------------------------------------------------------

int run_project(std::int32_t inputs, const std::vector<std::int32_t>& ranks, std::int32_t columns,
                std::uint32_t seed) {
    std::int32_t rank = 0;
    std::string label = "lowrank_project K=" + std::to_string(inputs) + " R=";
    for (const std::int32_t r : ranks) {
        label += (rank == 0 ? "" : "+") + std::to_string(r);
        rank += r;
    }
    label += " T=" + std::to_string(columns);
    const auto x = uniform(std::size_t(inputs) * columns, seed, -6.0F, 6.0F, true);
    std::vector<std::vector<float>> downs;
    for (std::size_t i = 0; i < ranks.size(); ++i) {
        downs.push_back(uniform(std::size_t(inputs) * ranks[i], seed + 1 + std::uint32_t(i), -0.05F,
                                0.05F));
    }
    std::vector<double> expected(std::size_t(rank) * columns), magnitude(expected.size());
    for (std::int32_t t = 0; t < columns; ++t) {
        std::int32_t offset = 0;
        for (std::size_t i = 0; i < ranks.size(); ++i) {
            for (std::int32_t r = 0; r < ranks[i]; ++r) {
                double sum = 0.0, size = 0.0;
                for (std::int32_t k = 0; k < inputs; ++k) {
                    const double term = double(downs[i][std::size_t(r) * inputs + k]) *
                                        double(x[std::size_t(t) * inputs + k]);
                    sum += term;
                    size += std::abs(term);
                }
                expected[std::size_t(t) * rank + offset + r]  = sum;
                magnitude[std::size_t(t) * rank + offset + r] = size;
            }
            offset += ranks[i];
        }
    }
    DeviceBuffer device_x = to_device_bf16(x);
    std::vector<DeviceBuffer> device_downs;
    std::vector<Tensor> down_tensors;
    for (std::size_t i = 0; i < ranks.size(); ++i) {
        device_downs.push_back(to_device_f32(downs[i]));
        down_tensors.emplace_back(device_downs.back().p, DType::FP32,
                                  std::initializer_list<std::int32_t>{inputs, ranks[i]});
    }
    GuardedDeviceBuffer device_u(expected.size() * sizeof(float));
    const Tensor xt(device_x.p, DType::BF16, {inputs, columns});
    Tensor ut(device_u.data(), DType::FP32, {rank, columns});
    ops::lowrank_project(xt, down_tensors, ut, nullptr);
    cuda_synchronize();
    std::vector<float> got_f(expected.size());
    device_u.copy_to_host(got_f.data(), got_f.size() * sizeof(float));
    const std::vector<double> got(got_f.begin(), got_f.end());
    int failures = verify_sums(label, got, expected, magnitude) + device_u.verify_guards(label);
    if (columns > 1 && columns <= 64) {
        // Column 0 alone gives the same values bit for bit: a decode step and a verification or
        // batch column of the same token agree.
        GuardedDeviceBuffer single_u(std::size_t(rank) * sizeof(float));
        Tensor single(single_u.data(), DType::FP32, {rank, 1});
        ops::lowrank_project(Tensor(device_x.p, DType::BF16, {inputs, 1}), down_tensors, single,
                             nullptr);
        cuda_synchronize();
        std::vector<float> alone(rank);
        single_u.copy_to_host(alone.data(), alone.size() * sizeof(float));
        if (!std::equal(alone.begin(), alone.end(), got_f.begin())) {
            std::cerr << label << ": column 0 differs from a one-column call\n";
            ++failures;
        }
    }
    return failures;
}

// --- lowrank_expand_add ---------------------------------------------------------------------

// The destination is rows [row, row + N) of a plane of `plane_rows` rows (N when 0), BF16 or, with
// `fp32`, an FP32 partial that takes the sum unrounded.
int run_expand(std::int32_t outputs, std::int32_t rank, std::int32_t u_rows, std::int32_t offset,
               std::int32_t columns, bool gated, std::uint32_t seed, std::int32_t plane_rows = 0,
               std::int32_t row = 0, bool fp32 = false) {
    const std::string label = "lowrank_expand_add N=" + std::to_string(outputs) +
                              " R=" + std::to_string(rank) + " T=" + std::to_string(columns) +
                              (gated ? " gated" : "") + (fp32 ? " FP32" : "") +
                              (plane_rows != 0 ? " of " + std::to_string(plane_rows) : "");
    if (plane_rows == 0) { plane_rows = outputs; }
    const auto u    = uniform(std::size_t(u_rows) * columns, seed, -3.0F, 3.0F);
    const auto up   = uniform(std::size_t(outputs) * rank, seed + 1, -0.2F, 0.2F);
    const auto pass = uniform(rank, seed + 2, -0.5F, 0.5F);
    const auto rem  = uniform(rank, seed + 3, -0.5F, 0.5F);
    const float scale = gated ? 2.0F : 1.5F;
    const auto dst  = uniform(std::size_t(plane_rows) * columns, seed + 4, -4.0F, 4.0F, true);
    std::vector<double> expected(dst.begin(), dst.end());
    std::vector<double> magnitude(dst.size(), 0.0);
    for (std::int32_t t = 0; t < columns; ++t) {
        for (std::int32_t n = 0; n < outputs; ++n) {
            double sum = 0.0, size = 0.0;
            for (std::int32_t r = 0; r < rank; ++r) {
                const double g =
                    double(scale) * (1.0 + (gated ? double(pass[r]) + double(rem[r]) : 0.0));
                const double term = double(up[std::size_t(n) * rank + r]) * g *
                                    double(u[std::size_t(t) * u_rows + offset + r]);
                sum += term;
                size += std::abs(term);
            }
            const std::size_t i = std::size_t(t) * plane_rows + row + n;
            expected[i] += sum;
            magnitude[i] = size + std::abs(double(dst[i]));
        }
    }
    DeviceBuffer device_u = to_device_f32(u), device_up = to_device_f32(up);
    DeviceBuffer device_pass = to_device_f32(pass), device_rem = to_device_f32(rem);
    DeviceBuffer device_dst  = fp32 ? to_device_f32(dst) : to_device_bf16(dst);
    const Tensor ut(device_u.p, DType::FP32, {u_rows, columns});
    const Tensor upt(device_up.p, DType::FP32, {rank, outputs});
    Tensor dt = Tensor(device_dst.p, fp32 ? DType::FP32 : DType::BF16, {plane_rows, columns})
                    .slice(0, row, outputs);
    ops::LowRankGate gate{.scale = scale};
    if (gated) {
        gate.pass      = Tensor(device_pass.p, DType::FP32, {rank});
        gate.remaining = Tensor(device_rem.p, DType::FP32, {rank});
    }
    ops::lowrank_expand_add(ut, offset, upt, gate, dt, nullptr);
    cuda_synchronize();
    if (fp32) {
        return verify_sums(label, from_device_f32(device_dst, dst.size()), expected, magnitude);
    }
    return verify_pointwise(label, from_device_bf16(device_dst, dst.size()), expected, bf16_store());
}

// --- gate rows ------------------------------------------------------------------------------

struct GateRow {
    std::vector<float> base, pass, remaining;
    DeviceBuffer b, p, r;
    GateRow(std::int32_t n, std::uint32_t seed, float span, bool tables)
        : base(uniform(n, seed, -span, span)),
          pass(tables ? uniform(n, seed + 1, -span, span) : std::vector<float>{}),
          remaining(tables ? uniform(n, seed + 2, -span, span) : std::vector<float>{}),
          b(to_device_f32(base)), p(to_device_f32(tables ? pass : std::vector<float>{0.0F})),
          r(to_device_f32(tables ? remaining : std::vector<float>{0.0F})) {}
    double value(std::size_t i) const {
        return double(base[i]) + (pass.empty() ? 0.0 : double(pass[i])) +
               (remaining.empty() ? 0.0 : double(remaining[i]));
    }
    ops::LoopGateRow row(std::int32_t n) const {
        ops::LoopGateRow out{.base = Tensor(b.p, DType::FP32, {n})};
        if (!pass.empty()) {
            out.pass      = Tensor(p.p, DType::FP32, {n});
            out.remaining = Tensor(r.p, DType::FP32, {n});
        }
        return out;
    }
};

double mean_square(const std::vector<double>& v) {
    double sum = 0.0;
    for (const double x : v) { sum += x * x; }
    return sum / double(v.size());
}

// --- loop_entry -----------------------------------------------------------------------------

int run_entry(std::int32_t hidden, std::int32_t rank, std::int32_t columns, bool tables,
              std::uint32_t seed) {
    const std::string label = "loop_entry H=" + std::to_string(hidden) + " R=" +
                              std::to_string(rank) + " T=" + std::to_string(columns);
    const auto anchor   = uniform(std::size_t(hidden) * columns, seed, -8.0F, 8.0F, true);
    const auto previous = uniform(std::size_t(hidden) * columns, seed + 1, -12.0F, 12.0F, true);
    const auto ws       = uniform(hidden, seed + 2, 0.2F, 1.8F);
    const auto wa       = uniform(hidden, seed + 3, 0.2F, 1.8F);
    const auto down     = uniform(std::size_t(2 * hidden) * rank, seed + 4, -0.03F, 0.03F);
    const auto up       = uniform(std::size_t(rank) * hidden, seed + 5, -0.1F, 0.1F);
    const GateRow gs(hidden, seed + 6, 0.8F, tables), gm(hidden, seed + 9, 0.5F, tables);
    std::vector<double> expected(std::size_t(hidden) * columns);
    for (std::int32_t t = 0; t < columns; ++t) {
        std::vector<double> m(hidden), a(hidden), ns(hidden), na(hidden), cat(2 * hidden);
        for (std::int32_t i = 0; i < hidden; ++i) {
            m[i] = previous[std::size_t(t) * hidden + i];
            a[i] = anchor[std::size_t(t) * hidden + i];
        }
        const double inverse_s = 1.0 / std::sqrt(mean_square(m) + 1e-5);
        const double inverse_a = 1.0 / std::sqrt(mean_square(a) + 1e-5);
        for (std::int32_t i = 0; i < hidden; ++i) {
            ns[i]              = m[i] * double(ws[i]) * inverse_s;
            na[i]              = a[i] * double(wa[i]) * inverse_a;
            cat[i]             = ns[i];
            cat[hidden + i]    = na[i];
        }
        const double match = std::sqrt(mean_square(a) + 1e-6) / std::sqrt(mean_square(ns) + 1e-6);
        std::vector<double> u(rank, 0.0);
        for (std::int32_t r = 0; r < rank; ++r) {
            for (std::int32_t k = 0; k < 2 * hidden; ++k) {
                u[r] += double(down[std::size_t(r) * 2 * hidden + k]) * cat[k];
            }
        }
        for (std::int32_t i = 0; i < hidden; ++i) {
            double delta = 0.0;
            for (std::int32_t r = 0; r < rank; ++r) {
                delta += double(up[std::size_t(i) * rank + r]) * u[r];
            }
            const double s_hat = ns[i] * match;
            expected[std::size_t(t) * hidden + i] =
                a[i] + std::tanh(gs.value(i)) * (s_hat - a[i]) + gm.value(i) * delta;
        }
    }
    DeviceBuffer da = to_device_bf16(anchor), dm = to_device_bf16(previous);
    DeviceBuffer dws = to_device_f32(ws), dwa = to_device_f32(wa);
    DeviceBuffer dd = to_device_f32(down), du = to_device_f32(up);
    GuardedDeviceBuffer dout(expected.size() * sizeof(std::uint16_t));
    Workspace scratch(ops::loop_entry_workspace_bytes(rank, columns, columns));
    WorkspaceArena arena = scratch.arena();
    Tensor out(dout.data(), DType::BF16, {hidden, columns});
    ops::loop_entry(Tensor(da.p, DType::BF16, {hidden, columns}),
                    Tensor(dm.p, DType::BF16, {hidden, columns}),
                    Tensor(dws.p, DType::FP32, {hidden}), Tensor(dwa.p, DType::FP32, {hidden}),
                    Tensor(dd.p, DType::FP32, {2 * hidden, rank}),
                    Tensor(du.p, DType::FP32, {rank, hidden}), gs.row(hidden), gm.row(hidden), out,
                    arena, nullptr);
    cuda_synchronize();
    return verify_pointwise(label, from_device_bf16(dout.data(), expected.size()), expected,
                            bf16_store()) +
           dout.verify_guards(label);
}

// --- loop_mix -------------------------------------------------------------------------------

int run_mix(std::int32_t hidden, std::int32_t rank, std::int32_t columns, bool tables,
            std::uint32_t seed) {
    const std::string label = "loop_mix H=" + std::to_string(hidden) + " R=" +
                              std::to_string(rank) + " T=" + std::to_string(columns);
    const auto x        = uniform(std::size_t(hidden) * columns, seed, -8.0F, 8.0F, true);
    const auto previous = uniform(std::size_t(hidden) * columns, seed + 1, -12.0F, 12.0F, true);
    const auto w        = uniform(hidden, seed + 2, 0.2F, 1.8F);
    const auto down     = uniform(std::size_t(hidden) * rank, seed + 4, -0.03F, 0.03F);
    const auto up       = uniform(std::size_t(rank) * hidden, seed + 5, -0.1F, 0.1F);
    const GateRow kappa(hidden, seed + 6, 0.2F, tables), gamma(hidden, seed + 9, 0.5F, tables);
    std::vector<double> expected(std::size_t(hidden) * columns);
    for (std::int32_t t = 0; t < columns; ++t) {
        std::vector<double> m(hidden);
        for (std::int32_t i = 0; i < hidden; ++i) { m[i] = previous[std::size_t(t) * hidden + i]; }
        const double inverse = 1.0 / std::sqrt(mean_square(m) + 1e-5);
        std::vector<double> u(rank, 0.0);
        for (std::int32_t r = 0; r < rank; ++r) {
            for (std::int32_t k = 0; k < hidden; ++k) {
                u[r] += double(down[std::size_t(r) * hidden + k]) * m[k] * double(w[k]) * inverse;
            }
        }
        for (std::int32_t i = 0; i < hidden; ++i) {
            double delta = 0.0;
            for (std::int32_t r = 0; r < rank; ++r) {
                delta += double(up[std::size_t(i) * rank + r]) * u[r];
            }
            const double v                        = x[std::size_t(t) * hidden + i];
            expected[std::size_t(t) * hidden + i] = v + kappa.value(i) * v + gamma.value(i) * delta;
        }
    }
    DeviceBuffer dx = to_device_bf16(x), dm = to_device_bf16(previous), dw = to_device_f32(w);
    DeviceBuffer dd = to_device_f32(down), du = to_device_f32(up);
    Workspace scratch(ops::loop_mix_workspace_bytes(rank, columns, columns));
    WorkspaceArena arena = scratch.arena();
    Tensor xt(dx.p, DType::BF16, {hidden, columns});
    ops::loop_mix(xt, Tensor(dm.p, DType::BF16, {hidden, columns}), Tensor(dw.p, DType::FP32, {hidden}),
                  Tensor(dd.p, DType::FP32, {hidden, rank}), Tensor(du.p, DType::FP32, {rank, hidden}),
                  kappa.row(hidden), gamma.row(hidden), arena, nullptr);
    cuda_synchronize();
    return verify_pointwise(label, from_device_bf16(dx, expected.size()), expected, bf16_store());
}

// --- loop_cd_hidden -------------------------------------------------------------------------

int run_cd(std::int32_t hidden, std::int32_t columns, std::int32_t row_width,
           const std::vector<float>& lane_omega, const std::vector<int>& rows, bool rms_match,
           std::uint32_t seed) {
    const std::string label = "loop_cd_hidden H=" + std::to_string(hidden) + " T=" +
                              std::to_string(columns) + (rms_match ? " rms" : "");
    const auto m         = uniform(std::size_t(hidden) * columns, seed, -10.0F, 10.0F, true);
    const auto reference = uniform(std::size_t(hidden) * columns, seed + 1, -10.0F, 10.0F, true);
    std::vector<double> expected(m.begin(), m.end());
    std::vector<bool> untouched(columns, false);
    for (std::int32_t t = 0; t < columns; ++t) {
        const int lane      = rows[t / row_width];
        const double omega  = lane >= 0 && lane < int(lane_omega.size()) ? lane_omega[lane] : 0.0;
        if (omega == 0.0) {
            untouched[t] = true;
            continue;
        }
        std::vector<double> mt(hidden), h(hidden);
        for (std::int32_t i = 0; i < hidden; ++i) {
            mt[i] = m[std::size_t(t) * hidden + i];
            h[i]  = mt[i] + omega * (mt[i] - double(reference[std::size_t(t) * hidden + i]));
        }
        const double scale =
            rms_match ? std::sqrt(mean_square(mt) + 1e-6) / std::sqrt(mean_square(h) + 1e-6) : 1.0;
        for (std::int32_t i = 0; i < hidden; ++i) {
            expected[std::size_t(t) * hidden + i] = h[i] * scale;
        }
    }
    DeviceBuffer dm = to_device_bf16(m), dr = to_device_bf16(reference);
    DeviceBuffer domega = to_device_f32(lane_omega), drows = to_device_i32(rows);
    Tensor mt(dm.p, DType::BF16, {hidden, columns});
    const ops::LoopLaneOmega lanes{
        .lane_omega = Tensor(domega.p, DType::FP32, {static_cast<std::int32_t>(lane_omega.size())}),
        .rows       = Tensor(drows.p, DType::I32, {static_cast<std::int32_t>(rows.size())}),
        .row_width  = row_width};
    ops::loop_cd_hidden(mt, Tensor(dr.p, DType::BF16, {hidden, columns}), lanes, rms_match, nullptr);
    cuda_synchronize();
    const auto got = from_device_bf16(dm, m.size());
    int failures   = verify_pointwise(label, got, expected, bf16_store());
    for (std::int32_t t = 0; t < columns; ++t) {
        if (!untouched[t]) { continue; }
        for (std::int32_t i = 0; i < hidden; ++i) {
            if (got[std::size_t(t) * hidden + i] != double(m[std::size_t(t) * hidden + i])) {
                std::cerr << label << ": a column of omega zero changed\n";
                return 1;
            }
        }
    }
    return failures;
}

// norm_reweight against x * g_to / g_from in FP64, BF16 or FP32 weights, a zero from-gain channel.
int run_reweight(std::int32_t hidden, std::int32_t columns, bool unit_offset, bool bf16_weights,
                 std::uint32_t seed) {
    const std::string label = "norm_reweight D=" + std::to_string(hidden) + " T=" +
                              std::to_string(columns) + (unit_offset ? " unit" : "") +
                              (bf16_weights ? " bf16" : " fp32");
    const auto x  = uniform(std::size_t(hidden) * columns, seed, -8.0F, 8.0F, true);
    auto from     = uniform(hidden, seed + 1, -0.9F, 2.0F, bf16_weights);
    const auto to = uniform(hidden, seed + 2, -0.9F, 2.0F, bf16_weights);
    // Channel 3's from-gain is zero.
    from[3]               = unit_offset ? -1.0F : 0.0F;
    const auto gain       = [&](float w) { return unit_offset ? 1.0 + double(w) : double(w); };
    std::vector<double> expected(x.size());
    for (std::int32_t t = 0; t < columns; ++t) {
        for (std::int32_t d = 0; d < hidden; ++d) {
            const std::size_t i = std::size_t(t) * hidden + d;
            const double g      = gain(from[d]);
            expected[i]         = g == 0.0 ? 0.0 : double(x[i]) * gain(to[d]) / g;
        }
    }
    DeviceBuffer dx = to_device_bf16(x), dout(x.size() * 2);
    DeviceBuffer dfrom = bf16_weights ? to_device_bf16(from) : to_device_f32(from);
    DeviceBuffer dto   = bf16_weights ? to_device_bf16(to) : to_device_f32(to);
    const DType wtype  = bf16_weights ? DType::BF16 : DType::FP32;
    Tensor out(dout.p, DType::BF16, {hidden, columns});
    ops::norm_reweight(Tensor(dx.p, DType::BF16, {hidden, columns}),
                       Tensor(dfrom.p, wtype, {hidden}), Tensor(dto.p, wtype, {hidden}),
                       unit_offset, out, nullptr);
    // In place.
    Tensor in_place(dx.p, DType::BF16, {hidden, columns});
    ops::norm_reweight(in_place, Tensor(dfrom.p, wtype, {hidden}), Tensor(dto.p, wtype, {hidden}),
                       unit_offset, in_place, nullptr);
    cuda_synchronize();
    int failures = verify_pointwise(label, from_device_bf16(dout, x.size()), expected, bf16_store());
    failures += verify_pointwise(label + " in place", from_device_bf16(dx, x.size()), expected,
                                 bf16_store());
    return failures;
}

int run_refusals() {
    int failures      = 0;
    const auto refuse = [&](const char* label, const std::function<void()>& call) {
        try {
            call();
            std::cerr << label << ": accepted\n";
            ++failures;
        } catch (const std::invalid_argument&) {}
    };
    DeviceBuffer a(64 * 4 * 2), f(64 * 64 * 4), u(64 * 4 * 4);
    Workspace scratch(1 << 16);
    WorkspaceArena arena = scratch.arena();
    Tensor x(a.p, DType::BF16, {64, 4});
    refuse("loop_mix previous aliases x", [&] {
        ops::loop_mix(x, x, Tensor(f.p, DType::FP32, {64}), Tensor(f.p, DType::FP32, {64, 8}),
                      Tensor(f.p, DType::FP32, {8, 64}), {}, {}, arena, nullptr);
    });
    refuse("lowrank_project rank 129", [&] {
        Tensor ut(u.p, DType::FP32, {129, 4});
        const std::array downs{Tensor(f.p, DType::FP32, {64, 64}), Tensor(f.p, DType::FP32, {64, 65})};
        ops::lowrank_project(x, downs, ut, nullptr);
    });
    refuse("lowrank_expand_add rank 6", [&] {
        Tensor dt(a.p, DType::BF16, {64, 4});
        ops::lowrank_expand_add(Tensor(u.p, DType::FP32, {6, 4}), 0,
                                Tensor(f.p, DType::FP32, {6, 64}), {}, dt, nullptr);
    });
    refuse("lowrank_expand_add rows past u", [&] {
        Tensor dt(a.p, DType::BF16, {64, 4});
        ops::lowrank_expand_add(Tensor(u.p, DType::FP32, {16, 4}), 8,
                                Tensor(f.p, DType::FP32, {16, 64}), {}, dt, nullptr);
    });
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    int failures = 0;
    // The 27B adapter's products: stacked GDN/attention inputs (R 48), MLP down (K 17408), the
    // output projections (K 6144), the mixer (R 128): row blocks over one to eight column tiles
    // (T <= 64) and the prompt tiles past them.
    for (const std::int32_t columns : {1, 7, 8, 9, 64, 65, 300}) {
        failures += run_project(5120, {16, 16, 16}, columns, 100 + columns);
    }
    failures += run_project(17408, {16}, 3, 7);
    failures += run_project(17408, {16}, 130, 8);
    failures += run_project(6144, {16}, 2, 9);
    failures += run_project(5120, {128}, 33, 11);
    failures += run_project(100, {5, 20, 3}, 3, 10); // ragged tiles
    failures += run_project(102, {5, 20, 3}, 3, 12); // K not a multiple of four: the tiles
    failures += run_expand(10240, 16, 48, 0, 1, true, 20);
    failures += run_expand(48, 16, 48, 16, 9, true, 21);
    failures += run_expand(17408, 16, 16, 0, 70, true, 22);
    failures += run_expand(5120, 16, 16, 0, 5, false, 23);
    failures += run_expand(6144, 16, 48, 32, 3, true, 24);
    // Rows of a wider plane: the up rows of a gate/up plane, the b rows of the gating plane.
    failures += run_expand(17408, 16, 16, 0, 9, true, 25, 34816, 17408);
    failures += run_expand(48, 16, 48, 32, 4, true, 26, 96, 48);
    // One lane a row (R 4), a partly idle group (R 48 over 16 lanes) and a warp a row (R 128).
    failures += run_expand(5120, 4, 4, 0, 3, true, 27);
    failures += run_expand(6144, 48, 48, 0, 2, false, 28);
    failures += run_expand(5120, 128, 128, 0, 11, true, 29);
    // A tensor-parallel rank's FP32 residual partial.
    failures += run_expand(5120, 16, 16, 0, 9, true, 30, 0, 0, true);
    failures += run_expand(5120, 16, 48, 32, 1, false, 31, 0, 0, true);
    for (const std::int32_t columns : {1, 9, 70}) {
        failures += run_entry(5120, 128, columns, columns != 9, 30 + columns);
        failures += run_mix(5120, 128, columns, columns != 9, 40 + columns);
    }
    failures += run_entry(5120, 64, 3, true, 37);
    failures += run_mix(2048, 32, 5, true, 47);
    failures += run_cd(5120, 6, 1, {0.15F, 0.0F, 0.3F}, {0, 1, 2, 0, 5, 2}, true, 50);
    failures += run_cd(5120, 8, 2, {0.15F}, {0, 0, 0, 0}, true, 51);
    failures += run_cd(5120, 3, 1, {-0.2F, 0.4F}, {0, 1, 1}, false, 52);
    failures += run_reweight(5120, 1, true, false, 60);
    failures += run_reweight(5120, 37, true, true, 61);
    failures += run_reweight(2048, 5, false, false, 62);
    failures += run_refusals();
    std::cout << (failures ? "FAIL" : "OK") << " loop\n";
    return failures ? 1 : 0;
}
