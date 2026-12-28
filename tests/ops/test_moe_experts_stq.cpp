// STQ experts of Qwen4's MoE (ops::StqMoeWeights) through the routed-expert Op of its GGUF ones,
// over random tiles of one or several widths at both geometries: whole outputs against the FP64
// oracle of tests/ops/stq_oracle.h, and the same bits from one call, from the two stages around a
// transfer of missing experts, from two devices' parts and from a call of the first tokens alone.
// The decode form of up to eight tokens, with its shared expert, a second stage and rows computed
// elsewhere, against the separate kernels.
#include "core/arena.h"
#include "core/device_launch.h"
#include "cuda_availability.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/moe_experts.h"
#include "ninfer/ops/silu_mul.h"
#include "ops/moe_experts/stq_rows.h"
#include "ops/op_tester.h"
#include "ops/stq_oracle.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace ninfer;
using namespace ninfer::test;
namespace ts = ninfer::test::stq;

// Every expert is one of kDistinct matrices, each of its own width.
constexpr int kExperts = 256, kDistinct = 5;

struct Geometry {
    int hidden, width, top;
};

void expect(bool ok, const std::string& message) {
    if (!ok) { throw std::runtime_error(message); }
}

double rounded(double x) { return bf16_to_f32(f32_to_bf16(float(x))); }

// Expert `e`'s random matrix of one width and shape, which every run reads again: its decoding for
// the oracle takes most of the test.
const ts::Matrix& matrix(int e, int rate, int rows, int columns) {
    static std::map<std::array<int, 4>, ts::Matrix> made;
    const std::array key{e, rate, rows, columns};
    if (const auto found = made.find(key); found != made.end()) { return found->second; }
    std::mt19937 rng(std::uint32_t(rows * 31 + columns * 7 + rate * 3 + e));
    std::vector<std::int32_t> all(static_cast<std::size_t>(rows));
    std::iota(all.begin(), all.end(), 0);
    return made.emplace(key, ts::make_matrix(rng, rows, columns, rate, all)).first->second;
}

struct Bank {
    std::vector<ts::Matrix> experts;
    std::vector<DeviceBuffer> device;
    std::vector<const void*> tiles;
    std::vector<std::uint64_t> norms; // bytes behind the tiles
    std::vector<QType> formats;
    DeviceBuffer d_tiles, d_norms;
    ops::StqExpertWidths widths;

    Bank(const std::vector<int>& rates, int rows, int columns) {
        for (int e = 0; e < kDistinct; ++e) {
            experts.push_back(matrix(e, rates[std::size_t(e) % rates.size()], rows, columns));
            device.push_back(to_device(experts.back().payload));
        }
        for (int e = 0; e < kExperts; ++e) {
            const auto& m = experts[std::size_t(e % kDistinct)];
            tiles.push_back(device[std::size_t(e % kDistinct)].p);
            norms.push_back(m.geometry.scale_offset);
            formats.push_back(stq_format(m.rate));
        }
        d_tiles = to_device(tiles);
        d_norms = to_device(norms);
        widths  = ops::StqExpertWidths(formats);
    }

    // The rows of `expert` for one input.
    std::vector<double> operator()(int expert, const ts::Basis& basis,
                                   const std::vector<double>& x) const {
        const auto& m = experts[std::size_t(expert % kDistinct)];
        return ts::oracle(m, {ts::quantize(basis, x)}).format;
    }

    const void* const* norm_table() const { return static_cast<const void* const*>(d_norms.p); }
};

// A matrix of the shared expert as the dense products take it.
struct SharedMatrix {
    const ts::Matrix& host;
    DeviceBuffer data;

    SharedMatrix(int rows, int columns, int rate, int e)
        : host(matrix(e, rate, rows, columns)), data(to_device(host.payload)) {}

    Weight weight(const RpbhInput& basis) const {
        Weight w;
        w.payload       = data.p;
        w.payload_bytes = host.payload.size();
        w.qtype         = stq_format(host.rate);
        w.layout        = QuantLayout::TrellisTiles;
        w.qdata         = data.p;
        w.scales        = static_cast<const std::byte*>(data.p) + host.geometry.scale_offset;
        w.n             = host.n;
        w.k             = host.k;
        w.shape[0]      = w.k;
        w.shape[1]      = w.n;
        w.ndim          = 2;
        w.rpbh          = basis;
        return w;
    }
};

void run(const Geometry& g, const std::vector<int>& rates, int tokens, std::uint32_t seed) {
    std::mt19937 rng(seed);
    const std::string name = "hidden " + std::to_string(g.hidden) + ", " +
                             std::to_string(rates.size()) + " widths, " + std::to_string(tokens) +
                             " tokens: ";
    const Bank gate_up(rates, 2 * g.width, g.hidden), down(rates, g.hidden, g.width);
    // The bases that OrbitQuant gives these widths: the largest power of two that divides one, and
    // two rounds of blocks below 512.
    const auto basis_of = [&](int columns) {
        const int block = columns & -columns;
        return ts::make_basis(rng, columns, block, block < 512 ? 2 : 1, 0);
    };
    const ts::Basis input_basis = basis_of(g.hidden), middle_basis = basis_of(g.width);
    const ts::DeviceBasis d_input(input_basis), d_middle(middle_basis);
    const ops::StqMoeWeights stq{.gate_up       = &gate_up.widths,
                                 .down          = &down.widths,
                                 .gate_up_norms = gate_up.norm_table(),
                                 .down_norms    = down.norm_table(),
                                 .input         = d_input.input,
                                 .middle        = d_middle.input};
    const ops::GgufExpertTable gates{gate_up.formats.front(),
                                     static_cast<const void* const*>(gate_up.d_tiles.p), 0},
        downs{down.formats.front(), static_cast<const void* const*>(down.d_tiles.p), 0};
    ops::GgufMoeWeights banks{gates, {}, downs, {}, {}, {}, kExperts, true};
    banks.hidden = g.hidden;
    banks.top    = g.top;
    banks.stq    = &stq;
    // The decode form takes the widths with decoders of their own, in calls of up to eight tokens
    // (three on Pascal).
    const bool own = std::none_of(rates.begin(), rates.end(), [](int rate) { return rate == 36; });
    const bool fused = ops::moe_experts_gguf_decode_supported(banks, tokens);
    expect((own ? fused || tokens > 3 : !fused) && !(fused && tokens > 8) &&
               !ops::moe_experts_gguf_wide_supported(banks, 16),
           name + "the calls that take the decode form");

    std::vector<float> x(std::size_t(tokens) * g.hidden), weights(std::size_t(tokens) * g.top);
    std::normal_distribution<float> normal;
    for (float& v : x) { v = normal(rng); }
    round_to_bf16(x);
    std::uniform_real_distribution<float> share(0.02F, 0.4F);
    for (float& w : weights) { w = share(rng); }
    std::vector<std::int32_t> ids, order(kExperts);
    for (int t = 0; t < tokens; ++t) {
        std::iota(order.begin(), order.end(), 0);
        std::shuffle(order.begin(), order.end(), rng);
        ids.insert(ids.end(), order.begin(), order.begin() + g.top);
    }
    const DeviceBuffer d_x = to_device_bf16(x), d_weights = to_device(weights);
    GuardedDeviceBuffer space(
        ops::moe_experts_stq_workspace_bytes(g.hidden, kExperts, tokens, g.top, stq));
    const auto tensor = [](const DeviceBuffer& b, DType type, int n0, int n1) {
        return Tensor(b.p, type, {n0, n1});
    };
    // `calls` stages of one call, each with its own ids.
    const auto product = [&](int n, const std::vector<std::vector<std::int32_t>>& stages) {
        WorkspaceArena arena(DeviceSpan{space.data(), space.bytes()});
        const DeviceBuffer out(std::size_t(n) * g.hidden * sizeof(float));
        const Tensor m = tensor(d_x, DType::BF16, g.hidden, n),
                     w = tensor(d_weights, DType::FP32, g.top, n);
        Tensor y       = tensor(out, DType::FP32, g.hidden, n);
        if (stages.size() == 1) {
            const DeviceBuffer d_ids = to_device(stages.front());
            ops::moe_experts_gguf(m, tensor(d_ids, DType::I32, g.top, n), w, nullptr, banks, arena,
                                  y, nullptr);
            cuda_synchronize();
        } else {
            const auto stage =
                ops::moe_experts_gguf_begin(m, arena, nullptr, g.top, nullptr, nullptr, 128, &stq);
            for (const auto& own : stages) {
                const DeviceBuffer d_ids = to_device(own);
                ops::moe_experts_gguf_add(stage, m, tensor(d_ids, DType::I32, g.top, n), w, nullptr,
                                          banks, arena, nullptr);
                cuda_synchronize();
            }
            ops::moe_experts_gguf_finish(stage, y, nullptr);
            cuda_synchronize();
        }
        expect(space.verify_guards(name + "workspace") == 0, name + "the workspace overran");
        return from_device<float>(out.p, std::size_t(n) * g.hidden);
    };
    const auto got  = product(tokens, {ids});
    const auto same = [&](const std::vector<float>& other, const std::string& what) {
        expect(std::memcmp(other.data(), got.data(), other.size() * sizeof(float)) == 0,
               name + what + " differs from the whole call");
    };

    std::vector<std::int32_t> cached(ids), missing(ids);
    for (std::size_t p = 0; p < ids.size(); ++p) { (ids[p] % 3 ? missing : cached)[p] = -1; }
    same(product(tokens, {cached, missing}), "a call in two stages");
    if (tokens > 1) {
        const int n = tokens / 2;
        same(product(n, {{ids.begin(), ids.begin() + std::ptrdiff_t(n) * g.top}}),
             "a call of the first tokens");
    }
    {
        GuardedDeviceBuffer area(
            ops::moe_experts_gguf_part_workspace_bytes(g.hidden, kExperts, tokens, false, g.top) +
            space.bytes());
        const DeviceBuffer d_ids = to_device(ids);
        std::vector<DeviceBuffer> sums;
        std::vector<Tensor> parts;
        for (const auto& [from, to] : {std::pair{0, 100}, std::pair{100, kExperts}}) {
            WorkspaceArena arena(DeviceSpan{area.data(), area.bytes()});
            sums.emplace_back(std::size_t(tokens) * g.hidden * 8);
            parts.push_back(tensor(sums.back(), DType::I64, g.hidden, tokens));
            ops::moe_experts_gguf_part(tensor(d_x, DType::BF16, g.hidden, tokens),
                                       tensor(d_ids, DType::I32, g.top, tokens),
                                       tensor(d_weights, DType::FP32, g.top, tokens), nullptr,
                                       banks, from, to, arena, parts.back(), nullptr);
        }
        const DeviceBuffer out(std::size_t(tokens) * g.hidden * sizeof(float));
        Tensor y = tensor(out, DType::FP32, g.hidden, tokens);
        ops::moe_experts_gguf_combine(parts, y, nullptr);
        cuda_synchronize();
        same(from_device<float>(out.p, std::size_t(tokens) * g.hidden), "the sum of two parts");
    }

    if (fused) {
        // The shared expert in a basis of its own for the down rows, then in one for its inputs
        // too.
        const ts::DeviceBasis d_shared(basis_of(g.width)), d_other(basis_of(g.hidden));
        const SharedMatrix gate(g.width, g.hidden, 80, 0), up(g.width, g.hidden, 80, 1),
            down_rows(g.hidden, g.width, 80, 2);
        const Tensor w = tensor(d_weights, DType::FP32, g.top, tokens);
        std::vector<float> gates(static_cast<std::size_t>(tokens));
        for (float& v : gates) { v = share(rng); }
        // Every seventh pair comes from elsewhere.
        std::vector<std::int32_t> here(ids), late(ids), elsewhere;
        for (std::size_t p = 0; p < ids.size(); ++p) {
            if (p % 7 == 3) {
                here[p] = late[p] = -1;
                elsewhere.push_back(std::int32_t(p));
            } else {
                (ids[p] % 3 ? late : here)[p] = -1;
            }
        }
        const auto count = std::int32_t(elsewhere.size());
        std::vector<float> rows(std::size_t(std::max(count, 1)) * g.hidden);
        for (float& v : rows) { v = normal(rng); }
        const DeviceBuffer d_gates = to_device(gates), d_here = to_device(here),
                           d_late = to_device(late), d_rows = to_device(rows),
                           d_pairs = to_device(elsewhere.empty() ? std::vector{0} : elsewhere),
                           d_count = to_device(std::vector{count});
        const Tensor score(d_gates.p, DType::FP32, {tokens}),
            first         = tensor(d_here, DType::I32, g.top, tokens),
            second        = tensor(d_late, DType::I32, g.top, tokens);
        cudaStream_t side = nullptr;
        cudaEvent_t fork = nullptr, join = nullptr;
        CUDA_CHECK(cudaStreamCreate(&side));
        CUDA_CHECK(cudaEventCreate(&fork));
        CUDA_CHECK(cudaEventCreate(&join));
        for (const RpbhInput& input : {d_input.input, d_other.input}) {
            const Weight wg = gate.weight(input), wu = up.weight(input),
                         wd         = down_rows.weight(d_shared.input);
            ops::StqMoeWeights with = stq;
            with.shared_gate        = &wg;
            with.shared_up          = &wu;
            with.shared_down        = &wd;
            ops::GgufMoeWeights all = banks;
            all.stq                 = &with;
            expect(ops::moe_experts_stq_shared_supported(all), name + "a shared expert of 5 bits");
            const DeviceBuffer separate(std::size_t(tokens) * g.hidden * sizeof(float)),
                together(std::size_t(tokens) * g.hidden * sizeof(float));
            const auto compare = [&](const Tensor& m) {
                {
                    WorkspaceArena arena(std::size_t{64} << 20);
                    Tensor y         = tensor(separate, DType::FP32, g.hidden, tokens);
                    const auto stage = ops::moe_experts_gguf_begin(m, arena, nullptr, g.top,
                                                                   nullptr, nullptr, 128, &with);
                    ops::moe_experts_gguf_add(stage, m, first, w, nullptr, all, arena, nullptr);
                    ops::moe_experts_gguf_add(stage, m, second, w, nullptr, all, arena, nullptr);
                    ops::moe_experts_gguf_add_products(stage, static_cast<const float*>(d_rows.p),
                                                       static_cast<const std::int32_t*>(d_pairs.p),
                                                       static_cast<const std::int32_t*>(d_count.p),
                                                       count, w, nullptr);
                    ops::moe_experts_gguf_finish(stage, y, nullptr);
                    Tensor a = arena.alloc(DType::FP32, {g.width, tokens}),
                           b = arena.alloc(DType::FP32, {g.width, tokens}),
                           c = arena.alloc(DType::BF16, {g.width, tokens}),
                           d = arena.alloc(DType::FP32, {g.hidden, tokens});
                    ops::linear(m, wg, a, ops::LinearPolicy::A16Only, arena, nullptr);
                    ops::linear(m, wu, b, ops::LinearPolicy::A16Only, arena, nullptr);
                    ops::silu_mul(a, b, c, nullptr);
                    ops::linear(c, wd, d, ops::LinearPolicy::A16Only, arena, nullptr);
                    ops::moe_experts_add_scaled(d, score, y, nullptr);
                    cuda_synchronize();
                }
                {
                    WorkspaceArena arena(DeviceSpan{space.data(), space.bytes()});
                    Tensor y = tensor(together, DType::FP32, g.hidden, tokens);
                    const ops::GgufMoeSide beside{side, fork, join};
                    const auto opened =
                        ops::moe_experts_gguf_decode_open(m, all, arena, nullptr, beside, true);
                    const auto state = ops::moe_experts_gguf_decode_begin(
                        m, first, &score, all, arena, nullptr, &beside, &opened);
                    ops::moe_experts_gguf_decode_missing(state, m, second, all, nullptr);
                    ops::moe_experts_gguf_decode_finish(
                        state, first, &second, w, all, &all, static_cast<const float*>(d_rows.p),
                        static_cast<const std::int32_t*>(d_pairs.p),
                        static_cast<const std::int32_t*>(d_count.p), y, nullptr);
                    cuda_synchronize();
                    expect(space.verify_guards(name + "decode form") == 0,
                           name + "the decode form overran its workspace");
                }
                const std::size_t values = std::size_t(tokens) * g.hidden;
                const auto a             = from_device<float>(separate.p, values),
                           b             = from_device<float>(together.p, values);
                expect(std::memcmp(a.data(), b.data(), values * sizeof(float)) == 0,
                       name + "the decode form differs from the separate kernels");
            };
            compare(tensor(d_x, DType::BF16, g.hidden, tokens));
            // A last bit of an FP32 activation shows in a BF16 one once in tens of thousands of
            // values: two million of the shared expert's.
            for (int more = 0; tokens == 8 && more < 2000000 / (tokens * g.width); ++more) {
                std::vector<float> fresh(x.size());
                for (float& v : fresh) { v = normal(rng); }
                const DeviceBuffer d_fresh = to_device_bf16(fresh);
                compare(tensor(d_fresh, DType::BF16, g.hidden, tokens));
            }
        }
        CUDA_CHECK(cudaEventDestroy(fork));
        CUDA_CHECK(cudaEventDestroy(join));
        CUDA_CHECK(cudaStreamDestroy(side));
    }

    // The first and the last token against the oracle. A sum next to a boundary of BF16 rounds to
    // either neighbor, and a value next to one of INT8 moves its code by one.
    for (const int t : {0, tokens - 1}) {
        std::vector<double> input(std::size_t(g.hidden)), want(std::size_t(g.hidden), 0);
        for (int c = 0; c < g.hidden; ++c) {
            input[std::size_t(c)] = x[std::size_t(t) * g.hidden + std::size_t(c)];
        }
        for (int k = 0; k < g.top; ++k) {
            const std::size_t p = std::size_t(t) * g.top + std::size_t(k);
            const auto rows     = gate_up(ids[p], input_basis, input);
            std::vector<double> middle(static_cast<std::size_t>(g.width));
            for (int r = 0; r < g.width; ++r) {
                const double gate = rows[std::size_t(r)], up = rows[std::size_t(g.width + r)];
                middle[std::size_t(r)] = rounded(gate / (1 + std::exp(-gate)) * up);
            }
            const auto out = down(ids[p], middle_basis, middle);
            for (int r = 0; r < g.hidden; ++r) {
                want[std::size_t(r)] += double(weights[p]) * out[std::size_t(r)];
            }
        }
        double error = 0, norm = 0;
        for (int r = 0; r < g.hidden; ++r) {
            const double own = want[std::size_t(r)];
            error += std::pow(got[std::size_t(t) * g.hidden + std::size_t(r)] - own, 2);
            norm += own * own;
        }
        expect(norm > 0 && std::sqrt(error / norm) < 2e-3,
               name + "token " + std::to_string(t) + " misses the oracle by " +
                   std::to_string(std::sqrt(error / norm)));
    }
}

} // namespace

int main() {
    int devices    = 0;
    const auto err = cudaGetDeviceCount(&devices);
    if (cuda_unavailable(err) || (err == cudaSuccess && !devices)) { return 77; }
    try {
        const Geometry a3b{2048, 512, 8}, flash{2560, 640, 10};
        // One of 2.25 bits has no decoder of its own: a layer with it takes the separate kernels.
        const std::vector<int> one{40}, several{32, 36, 40, 48, 64}, own{28, 32, 40, 48, 64};
        std::uint32_t seed = 1;
        for (const int tokens : {1, 5, 40, 700, 2200}) {
            run(a3b, several, tokens, seed++);
            run(a3b, one, tokens, seed++);
        }
        for (const int tokens : {1, 40, 300}) { run(flash, several, tokens, seed++); }
        for (const int tokens : {1, 2, 8}) {
            run(a3b, own, tokens, seed++);
            run(flash, own, tokens, seed++);
        }
        std::cout << "STQ experts of Qwen4's MoE passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
