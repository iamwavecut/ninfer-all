// A decode call's STQ experts (ops/moe_experts/stq_products.h) at the shapes of every family's
// experts. The contract is the arithmetic of the separate steps that the longer calls take: the
// products of ops::stq_expert_rows, which test_moe_stq_rows holds against the FP64 oracle, with the
// family's own activation kernel between them, and the exact fixed-point sum. So every output is
// compared bit for bit: FP32 and BF16 rows by pair and the sum, of a whole call and of one whose
// missing experts arrive while the others run, and the sum by CPU threads (models::CpuExperts).
#include "core/cpu_spin_pool.h"
#include "core/device_launch.h"
#include "cuda_availability.h"
#include "models/cpu_expert_inputs.h"
#include "models/cpu_experts.h"
#include "models/deepseek_v41/kernels.h"
#include "models/flint/kernels.h"
#include "models/gemma4/kernels.h"
#include "models/hy4_flash/kernels.h"
#include "models/inkling2/kernels.h"
#include "models/stq_cpu_experts.h"
#include "ops/common/clamped_relu2.h"
#include "ops/linear/gguf/ggml_bridge.h"
#include "ops/moe_experts/stq_products.h"
#include "ops/moe_experts/stq_rows.h"
#include "ops/op_tester.h"
#include "ops/stq_oracle.h"
// After the headers that bring the CUDA host definitions its qualifiers need.
#include "ops/common/fixed_point.cuh"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::test;
using namespace ninfer::test::stq;
using Kind = ops::StqActivation::Kind;

// Every expert is one of kDistinct matrices, each of its own width.
constexpr int kExperts = 40, kDistinct = 5;

struct Family {
    std::string name;
    Kind kind;
    int hidden, width, top;
    std::vector<int> first, down; // rates, bits per 16 weights
};

struct Bank {
    std::vector<DeviceBuffer> data;
    std::vector<std::vector<std::uint8_t>> host;
    std::vector<std::size_t> behind; // the norms, of each matrix
    std::vector<QType> formats;
    std::vector<const void*> tiles, norms;
    DeviceBuffer d_tiles, d_norms;
    ops::StqExpertWidths widths;
    std::size_t bytes = 0; // of the longest matrix

    Bank(std::mt19937& rng, const std::vector<int>& rates, int rows, int k, bool offsets) {
        for (int e = 0; e < kDistinct; ++e) {
            const Matrix m = make_matrix(rng, rows, k, rates[std::size_t(e) % rates.size()], {});
            data.push_back(to_device(m.payload));
            host.push_back(m.payload);
            bytes = std::max(bytes, m.payload.size());
            behind.push_back(m.geometry.scale_offset);
        }
        for (int e = 0; e < kExperts; ++e) {
            const auto at     = std::size_t(e % kDistinct);
            const auto* start = static_cast<const std::byte*>(data[at].p);
            formats.push_back(stq_format(rates[at % rates.size()]));
            tiles.push_back(start);
            norms.push_back(offsets ? reinterpret_cast<const void*>(behind[at])
                                    : static_cast<const void*>(start + behind[at]));
        }
        d_tiles = to_device(tiles);
        d_norms = to_device(norms);
        widths  = ops::StqExpertWidths(formats);
    }

    [[nodiscard]] ops::StqExpertBank view(bool offsets) const {
        return {static_cast<const void* const*>(d_tiles.p),
                static_cast<const void* const*>(d_norms.p), &widths, offsets};
    }
};

float bf16(float x) { return ops::bf16_value(x); }

// The sum of a call's pairs by CPU threads. `factors`: each expert's, or empty; `scales`: each
// token's, or null.
std::vector<unsigned long long> cpu_sum(const Family& f, const Bank& first, const Bank& down,
                                        const ops::StqProductBanks& banks,
                                        const std::vector<float>& factors, const float* scales,
                                        const ops::StqExpertInput& columns,
                                        const std::vector<std::int32_t>& ids, const float* weights) {
    models::CpuExpertLayer layer;
    layer.gate_up = first.formats.front();
    layer.down    = down.formats.front();
    for (const float s : factors) { layer.factors.insert(layer.factors.end(), {s, s}); }
    layer.stq = models::StqCpuBases().experts(first.formats, down.formats, banks.input,
                                              banks.middle, f.hidden, f.width);
    ops::StqActivation formula = banks.activation;
    formula.scales             = nullptr;
    models::CpuExperts cpu({layer}, {f.hidden, f.width, f.top},
                           {.formula = formula, .stq_token_scales = scales != nullptr});
    if (!cpu.supports(0)) { throw std::runtime_error(f.name + ": no CPU form"); }
    const int tokens  = int(ids.size()) / f.top;
    const auto inputs = cpu_expert_inputs(
        cpu.inputs(0, tokens, {.stq = columns, .weights = weights, .scales = scales}));

    std::vector<std::int32_t> experts;
    std::vector<std::vector<const std::byte*>> blobs;
    for (std::int32_t e = 0; e < kExperts; ++e) {
        if (std::ranges::find(ids, e) == ids.end()) { continue; }
        const auto at       = std::size_t(e % kDistinct);
        const auto* gate_up = reinterpret_cast<const std::byte*>(first.host[at].data());
        const auto* rows    = reinterpret_cast<const std::byte*>(down.host[at].data());
        experts.push_back(e);
        blobs.push_back({gate_up, rows, gate_up + first.behind[at], rows + down.behind[at]});
    }
    std::vector<std::byte> products(cpu.product_bytes());
    CpuSpinPool pool(3, false);
    ExpertCpuProducts::Work work;
    work.experts  = experts;
    work.blobs    = blobs;
    work.ids      = ids;
    work.inputs   = inputs.data();
    work.products = products.data();
    work.pool     = &pool;
    (void)cpu.compute(work);
    std::vector<unsigned long long> sum(std::size_t(tokens) * f.hidden);
    std::memcpy(sum.data(), products.data(), sum.size() * sizeof(sum[0]));
    return sum;
}

// `values` into a buffer that the work before may still read.
template <class T>
void upload(const DeviceBuffer& to, const std::vector<T>& values) {
    cuda_synchronize();
    CUDA_CHECK(cudaMemcpy(to.p, values.data(), values.size() * sizeof(T), cudaMemcpyHostToDevice));
}

// out [pairs][width] <- the middles of the first product's rows by the family's own kernel.
void activate(const ops::StqActivation& a, const float* rows, int pairs, int width,
              __nv_bfloat16* out) {
    switch (a.kind) {
    case Kind::Swiglu:
        return models::flint::kernels::swiglu_rows(rows, pairs, width, out, nullptr, nullptr);
    case Kind::Geglu:
        return models::gemma4::kernels::geglu_rows(rows, pairs, width, out, nullptr);
    case Kind::Situ:
        return models::inkling2::kernels::situ_rows(rows, 2 * std::int64_t(width), pairs, width,
                                                    a.scales, a.limit, a.up_limit, out, nullptr);
    case Kind::ClampedSwiglu:
        return models::hy4_flash::kernels::clamped_swiglu(
            rows, 2 * std::int64_t(width), pairs, width, a.limit, nullptr, 1, out, width, nullptr);
    case Kind::ClampedSwigluBf16:
        return models::deepseek_v41::kernels::clamped_swiglu(
            rows, 2 * std::int64_t(width), pairs, width, a.limit, a.scales, a.pairs_per_scale, out,
            width, nullptr);
    case Kind::ClampedRelu2: // the first product's own output (StqRowsOut::ClampedRelu2)
        break;
    }
    throw std::logic_error("no kernel of the activation");
}

int run_case(std::mt19937& rng, const Family& f, int tokens, bool offsets) {
    const std::string name = f.name + ", " + std::to_string(tokens) + " tokens";
    const bool up_alone    = f.kind == Kind::ClampedRelu2;
    const int rows = (up_alone ? 1 : 2) * f.width, pairs = tokens * f.top;
    const auto basis_of = [&](int k) {
        const int block = std::min(k & -k, 1024);
        return make_basis(rng, k, block, block < 512 ? 2 : 1, 0);
    };
    const DeviceBasis input(basis_of(f.hidden)), middle(basis_of(f.width));
    const Bank first(rng, f.first, rows, f.hidden, offsets),
        down(rng, f.down, f.hidden, f.width, offsets);

    std::normal_distribution<float> normal;
    std::uniform_real_distribution<float> share(0.02F, 0.4F), size(0.5F, 2.0F);
    std::vector<float> x(std::size_t(tokens) * f.hidden), weights(static_cast<std::size_t>(pairs));
    for (float& v : x) { v = 3.0F * normal(rng); }
    round_to_bf16(x);
    for (float& w : weights) { w = share(rng); }
    std::vector<std::int32_t> ids, order(kExperts);
    for (int t = 0; t < tokens; ++t) {
        std::iota(order.begin(), order.end(), 0);
        std::shuffle(order.begin(), order.end(), rng);
        ids.insert(ids.end(), order.begin(), order.begin() + f.top);
    }
    for (std::size_t p = 3; p < ids.size(); p += 7) { ids[p] = -1; } // another device's
    std::vector<std::int32_t> cached(ids), missing(ids);
    for (std::size_t p = 0; p < ids.size(); ++p) { (ids[p] % 3 ? missing : cached)[p] = -1; }

    ops::StqProductBanks banks;
    banks.first      = first.view(offsets);
    banks.down       = down.view(offsets);
    banks.input      = input.input;
    banks.middle     = middle.input;
    banks.activation = {.kind = f.kind, .limit = 1.5F, .up_limit = 0.75F};
    banks.hidden     = f.hidden;
    banks.width      = f.width;
    banks.top        = f.top;
    banks.experts    = kExperts;
    std::vector<float> scales, factors; // the pairs' or tokens', and the experts'
    if (f.kind == Kind::ClampedSwigluBf16) {
        banks.activation.pairs_per_scale = f.top;
        for (int t = 0; t < tokens; ++t) { scales.push_back(size(rng)); }
    }
    if (f.kind == Kind::Situ) {
        for (int e = 0; e < kExperts; ++e) { factors.push_back(size(rng)); }
        for (const std::int32_t e : ids) { scales.push_back(e < 0 ? 1 : factors[std::size_t(e)]); }
    }
    const DeviceBuffer d_scales = to_device(scales.empty() ? std::vector<float>(1) : scales);
    if (!scales.empty()) { banks.activation.scales = static_cast<const float*>(d_scales.p); }
    if (!ops::stq_products_supported(banks, tokens)) {
        std::cerr << name << ": not supported\n";
        return 1;
    }

    const DeviceBuffer d_x = to_device_bf16(x), d_weights = to_device(weights),
                       d_ids = to_device(ids), d_cached = to_device(cached),
                       d_missing = to_device(missing);
    const auto* words            = static_cast<const __nv_bfloat16*>(d_x.p);
    const auto id = [](const DeviceBuffer& b) { return static_cast<const std::int32_t*>(b.p); };

    // The separate steps.
    const float sentinel = 12345.0F;
    GuardedDeviceBuffer own(ops::stq_expert_input_bytes(tokens, f.hidden, input.input));
    const auto columns =
        ops::stq_expert_input(words, tokens, f.hidden, input.input, own.data(), nullptr);
    DeviceBuffer space(ops::gguf::moe_routing_bytes(kExperts, pairs));
    const auto routing = ops::gguf::moe_sort_routes(id(d_ids), pairs, kExperts, space.p, nullptr);
    const int active   = std::min(pairs, kExperts);
    const DeviceBuffer d_plane =
        to_device(std::vector<float>(std::size_t(pairs) * std::size_t(rows), 0.0F));
    const DeviceBuffer d_middles = to_device_bf16(std::vector<float>(std::size_t(pairs) * f.width));
    ops::stq_expert_rows(banks.first, rows, f.hidden, input.input, routing, active, pairs, columns,
                         f.top, up_alone ? d_middles.p : d_plane.p,
                         up_alone ? ops::StqRowsOut::ClampedRelu2 : ops::StqRowsOut::Fp32, nullptr);
    if (!up_alone) {
        activate(banks.activation, static_cast<const float*>(d_plane.p), pairs, f.width,
                 static_cast<__nv_bfloat16*>(d_middles.p));
    }
    GuardedDeviceBuffer turned(ops::stq_expert_input_bytes(pairs, f.width, middle.input));
    const auto inner = ops::stq_expert_input(static_cast<const __nv_bfloat16*>(d_middles.p), pairs,
                                             f.width, middle.input, turned.data(), nullptr);
    const std::size_t values  = std::size_t(pairs) * std::size_t(f.hidden);
    const DeviceBuffer d_rows = to_device(std::vector<float>(values, sentinel));
    ops::stq_expert_rows(banks.down, f.hidden, f.width, middle.input, routing, active, pairs, inner,
                         1, d_rows.p, ops::StqRowsOut::Fp32, nullptr);
    cuda_synchronize();
    const auto want = from_device<float>(d_rows.p, values);
    std::vector<std::uint16_t> want_words(values, 0x1234);
    std::vector<unsigned long long> want_sum(std::size_t(tokens) * f.hidden, 0);
    for (std::size_t i = 0; i < values; ++i) {
        const std::size_t p = i / std::size_t(f.hidden), r = i % std::size_t(f.hidden);
        if (ids[p] < 0) { continue; }
        want_words[i] = std::uint16_t(std::bit_cast<std::uint32_t>(bf16(want[i])) >> 16);
        want_sum[p / std::size_t(f.top) * std::size_t(f.hidden) + r] +=
            static_cast<unsigned long long>(ops::fixed_product(want[i], weights[p]));
    }

    // The operation.
    int failures      = 0;
    const auto expect = [&](bool same, const std::string& what) {
        if (same) { return; }
        std::cerr << name << ": " << what << " differs from the separate steps\n";
        ++failures;
    };
    // Until they arrive the missing pairs name another expert, and their experts' addresses hold
    // tiles of zeros.
    const std::vector<std::int32_t> early(ids.size(), 0);
    const DeviceBuffer blank = to_device(std::vector<std::byte>(
        std::max(first.bytes, down.bytes) + 4096)); // the longest payload of a bank
    std::array<const Bank*, 2> both{&first, &down};
    for (const bool staged : {false, true}) {
        const std::string how = staged ? " in two stages" : "";
        const auto prepare    = [&](bool arrived) {
            if (!staged) { return; }
            upload(d_missing, arrived ? missing : early);
            for (const Bank* bank : both) {
                std::vector<const void*> tiles = bank->tiles;
                for (int e = 0; e < kExperts && !arrived; ++e) {
                    if (e % 3 == 0) { tiles[std::size_t(e)] = blank.p; }
                }
                upload(bank->d_tiles, tiles);
            }
        };
        GuardedDeviceBuffer space(
            ops::stq_products_bytes(f.hidden, f.width, tokens, f.top, kExperts));
        int arrivals   = 0;
        const auto run = [&](const ops::StqProductOut& to) {
            prepare(false);
            ops::stq_products(banks, tokens, columns,
                              {.ids         = id(staged ? d_cached : d_ids),
                               .missing_ids = staged ? id(d_missing) : nullptr,
                               .arrive =
                                   [&] {
                                       ++arrivals;
                                       prepare(true);
                                   }},
                              to, space.data(), nullptr);
            cuda_synchronize();
            failures += space.verify_guards(name + how);
        };
        const DeviceBuffer out = to_device(std::vector<float>(values, sentinel));
        run({.rows = static_cast<float*>(out.p)});
        const auto got = from_device<float>(out.p, values);
        expect(std::equal(got.begin(), got.end(), want.begin(),
                          [](float a, float b) {
                              return std::bit_cast<std::uint32_t>(a) ==
                                     std::bit_cast<std::uint32_t>(b);
                          }),
               "the rows" + how);
        const DeviceBuffer short_out = to_device(std::vector<std::uint16_t>(values, 0x1234));
        run({.bf16_rows = static_cast<__nv_bfloat16*>(short_out.p)});
        expect(from_device<std::uint16_t>(short_out.p, values) == want_words,
               "the BF16 rows" + how);
        const DeviceBuffer sums =
            to_device(std::vector<unsigned long long>(want_sum.size(), 0x5555ULL));
        run({.fixed   = static_cast<unsigned long long*>(sums.p),
             .weights = static_cast<const float*>(d_weights.p)});
        expect(from_device<unsigned long long>(sums.p, want_sum.size()) == want_sum,
               "the sum" + how);
        if (arrivals != 3) {
            std::cerr << name << ": the experts arrived " << arrivals << " times in 3 calls\n";
            ++failures;
        }
    }
    failures += own.verify_guards(name + " inputs") + turned.verify_guards(name + " middles");
    if (!up_alone) {
        const bool by_token = f.kind == Kind::ClampedSwigluBf16;
        expect(cpu_sum(f, first, down, banks, factors, by_token ? scales.data() : nullptr, columns,
                       ids, weights.data()) == want_sum,
               "the CPU's sum");
    }
    double largest = 0;
    for (std::size_t i = 0; i < values; ++i) {
        if (ids[i / std::size_t(f.hidden)] >= 0) {
            largest = std::max(largest, std::fabs(double(want[i])));
        }
    }
    if (!(largest > 0) || !std::isfinite(largest)) {
        std::cerr << name << ": the rows hold no numbers\n";
        ++failures;
    }
    std::cout << name << ": " << values << " values, the largest " << largest << '\n';
    return failures;
}

} // namespace

int main() {
    try {
        if (cuda_unavailable()) { return 77; }
        std::mt19937 rng(20261228);
        const std::vector<int> mixed = {24, 40, 48, 64, 80};
        // Two have numbers of tiles that are no multiple of a group of four.
        const Family families[] = {
            {"Gemma 4, GeGLU", Kind::Geglu, 2816, 704, 8, {48}, {48}},
            {"Flint, SwiGLU", Kind::Swiglu, 2048, 1024, 8, mixed, mixed},
            {"DeepSeek-V4.1, clamped SwiGLU of BF16",
             Kind::ClampedSwigluBf16,
             4096,
             2048,
             6,
             {32},
             {40}},
            {"Inkling 2, SiTU", Kind::Situ, 2304, 1152, 8, {40}, {48}},
            {"Hy4-Flash, clamped SwiGLU", Kind::ClampedSwiglu, 1536, 1536, 16, {28}, {32}},
            {"Mistral 5 Nano, clamped ReLU^2", Kind::ClampedRelu2, 768, 4096, 10, {40}, mixed},
            {"17 tiles, SwiGLU", Kind::Swiglu, 272, 160, 3, {80}, {64}},
            {"33 tiles, GeGLU", Kind::Geglu, 528, 1040, 2, mixed, {24}},
            // Widths without a decoder of their own.
            {"other widths, SwiGLU", Kind::Swiglu, 512, 256, 4, {36, 56}, {44}},
        };
        int failures = 0;
        bool offsets = false;
        for (const Family& f : families) {
            for (const int tokens : {1, 2, 5, 8}) {
                failures += run_case(rng, f, tokens, offsets);
                offsets = !offsets;
            }
        }
        if (failures) { std::cerr << failures << " STQ product check(s) failed\n"; }
        return failures ? 1 : 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
