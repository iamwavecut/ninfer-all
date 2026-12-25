// Routed-expert products over OrbitQuant's STQ rows (ops/moe_experts/stq_rows.h) against the FP64
// oracle of tests/ops/stq_oracle.h, at the shapes of Hy4-Flash's experts: 3072 x 1536 [gate; up]
// rows whose input is a token's, and 1536 x 1536 down rows whose input is a pair's own. Every route
// this device has gives the same bits, for a call and for its first tokens alone with their own
// input, and leaves the rows of another device's pairs untouched. The CPU's products
// (ops/moe_experts/stq_expert_cpu.h) have those bits with every backend, from a host input too.
#include "ops/common/device_route.h"
#include "ops/linear/gguf/ggml_bridge.h"
#include "ops/moe_experts/stq_expert_cpu.h"
#include "ops/moe_experts/stq_rows.h"
#include "ops/op_tester.h"
#include "ops/stq_oracle.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::test;
using namespace ninfer::test::stq;

constexpr int kTopK = 16, kWidth = 1536;

struct Case {
    std::string name;
    int bits = 2, rows = kWidth, experts = 0, tokens = 0;
    int x_div = 1;
    int skew  = 1; // the tokens' experts come from the first experts / skew more often
};

std::vector<std::int32_t> route(std::mt19937& rng, const Case& c) {
    std::vector<std::int32_t> ids(std::size_t(c.tokens) * kTopK);
    std::vector<int> order(static_cast<std::size_t>(c.experts));
    for (int t = 0; t < c.tokens; ++t) {
        std::iota(order.begin(), order.end(), 0);
        std::shuffle(order.begin(), order.end(), rng);
        if (c.skew > 1) {
            std::stable_partition(order.begin(), order.begin() + 2 * kTopK,
                                  [&](int e) { return e < c.experts / c.skew; });
        }
        std::copy_n(order.begin(), kTopK, ids.begin() + std::ptrdiff_t(t) * kTopK);
    }
    // Another device's pairs.
    for (std::size_t p = 5; p < ids.size(); p += 11) { ids[p] = -1; }
    return ids;
}

int run_case(std::mt19937& rng, const Basis& basis, const Case& c) {
    const int pairs = c.tokens * kTopK, inputs = c.x_div == 1 ? pairs : c.tokens;
    const auto ids  = route(rng, c);
    const DeviceBasis device_basis(basis);

    // Every expert has weights; the oracle decodes the sampled rows of a few of them.
    std::vector<Matrix> experts;
    std::vector<DeviceBuffer> banks;
    std::vector<const void*> tiles, norms;
    std::vector<int> compared;
    for (const std::int32_t e : {ids.front(), ids[ids.size() / 2], ids.back()}) {
        if (e >= 0) { compared.push_back(e); }
    }
    for (int e = 0; e < c.experts; ++e) {
        const bool decoded = std::find(compared.begin(), compared.end(), e) != compared.end();
        experts.push_back(make_matrix(rng, c.rows, kWidth, c.bits,
                                      decoded ? sample(c.rows) : std::vector<std::int32_t>{}));
        banks.push_back(to_device(experts.back().payload));
        const auto* at = static_cast<const std::byte*>(banks.back().p);
        tiles.push_back(at);
        norms.push_back(at + experts.back().geometry.scale_offset);
    }
    std::normal_distribution<float> normal;
    std::vector<float> x(std::size_t(inputs) * kWidth);
    for (int i = 0; i < inputs; ++i) {
        const float size = std::exp2(float(int(rng() % 9U)) - 4.0F);
        for (int j = 0; j < kWidth; ++j) { x[std::size_t(i) * kWidth + j] = normal(rng) * size; }
        x[std::size_t(i) * kWidth + rng() % kWidth] *= 20.0F;
    }
    round_to_bf16(x);

    const DeviceBuffer d_x = to_device_bf16(x), d_ids = to_device(ids);
    const DeviceBuffer d_tiles = to_device(tiles), d_norms = to_device(norms);
    int failures = 0;

    const float sentinel = 12345.0F;
    const auto product   = [&](int tokens, const std::string& schedule) {
        const int n = tokens * kTopK, columns = c.x_div == 1 ? n : tokens;
        GuardedDeviceBuffer area(ops::stq_expert_input_bytes(columns, kWidth, device_basis.input));
        const ops::StqExpertInput input =
            ops::stq_expert_input(static_cast<const __nv_bfloat16*>(d_x.p), columns, kWidth,
                                  device_basis.input, area.data(), nullptr);
        const ops::DeviceRouteForce force("moe_stq_rows", schedule);
        DeviceBuffer space(ops::gguf::moe_routing_bytes(c.experts, n));
        const auto routing = ops::gguf::moe_sort_routes(static_cast<const std::int32_t*>(d_ids.p),
                                                        n, c.experts, space.p, nullptr);
        const DeviceBuffer out =
            to_device(std::vector<float>(std::size_t(n) * std::size_t(c.rows), sentinel));
        ops::stq_expert_rows(static_cast<const void* const*>(d_tiles.p),
                             static_cast<const void* const*>(d_norms.p), stq_format(c.bits), c.rows,
                             kWidth, device_basis.input, routing, std::min(n, c.experts), n, input,
                             c.x_div, static_cast<float*>(out.p), nullptr);
        cuda_synchronize();
        failures += area.verify_guards(c.name + " input");
        return from_device<float>(out.p, std::size_t(n) * std::size_t(c.rows));
    };
    const auto got  = product(c.tokens, "simt");
    const auto same = [&](const std::vector<float>& other, const std::string& what) {
        if (std::memcmp(other.data(), got.data(), other.size() * sizeof(float)) == 0) { return; }
        std::cerr << c.name << ": " << what << " differs\n";
        ++failures;
    };
    const ops::DeviceRouteForce probe("moe_stq_rows", "mma");
    const bool tensor_cores = ops::stq_rows_route(1) == ops::StqRowsRoute::Mma;
    const int part          = std::max(1, c.tokens / 3);
    same(product(part, "simt"), "a call of the first tokens");
    for (const std::string route : {"wide", "mma"}) {
        if (route == "mma" && !tensor_cores) { continue; }
        same(product(c.tokens, route), "the route " + route);
        same(product(part, route), "the route " + route + " of the first tokens");
    }

    if (ops::stq_cpu_supported(stq_format(c.bits), kWidth, device_basis.input)) {
        // Every pair of the compared experts, from the host's own rotation of the BF16 columns.
        const ops::StqCpuBasis host_basis(device_basis.input, kWidth);
        const auto words = from_device<std::uint16_t>(d_x.p, std::size_t(inputs) * kWidth);
        std::vector<std::int8_t> codes(kWidth);
        std::vector<float> space;
        std::sort(compared.begin(), compared.end());
        compared.erase(std::unique(compared.begin(), compared.end()), compared.end());
        for (const int e : compared) {
            std::vector<int> own;
            for (int p = 0; p < pairs; ++p) {
                if (ids[std::size_t(p)] == e) { own.push_back(p); }
            }
            ops::StqCpuActivation host;
            host.fit(int(own.size()), kWidth);
            for (std::size_t j = 0; j < own.size(); ++j) {
                const auto* column = words.data() + std::size_t(own[j] / c.x_div) * kWidth;
                const float scale  = host_basis.quantize(column, codes.data(), space);
                host.set(int(j), codes.data(), scale);
            }
            const auto* tiles = reinterpret_cast<const std::uint8_t*>(experts[e].payload.data());
            const ops::StqCpuMatrix matrix{
                stq_format(c.bits), tiles,
                reinterpret_cast<const std::uint16_t*>(tiles + experts[e].geometry.scale_offset),
                kWidth, ops::stq_expert_factor(stq_format(c.bits), kWidth, device_basis.input)};
            for (const auto backend : {ops::GgufCpuBackend::Scalar, ops::GgufCpuBackend::Avx2}) {
                if (!ops::gguf_cpu_backend_available(backend)) { continue; }
                std::vector<float> rows(own.size() * std::size_t(c.rows));
                ops::stq_cpu_rows(matrix, host, 0, c.rows, rows.data(), std::size_t(c.rows), backend);
                for (std::size_t j = 0; j < own.size(); ++j) {
                    if (std::memcmp(rows.data() + j * std::size_t(c.rows),
                                    got.data() + std::size_t(own[j]) * std::size_t(c.rows),
                                    std::size_t(c.rows) * sizeof(float)) != 0) {
                        std::cerr << c.name << ": the CPU's rows (" << ops::gguf_cpu_backend_name(backend)
                                  << ") of pair " << own[j] << " differ\n";
                        ++failures;
                    }
                }
            }
        }
    }

    std::size_t foreign = 0, values = 0;
    double error = 0, size = 0;
    int checked = 0;
    for (int p = 0; p < pairs; ++p) {
        const float* row = got.data() + std::size_t(p) * std::size_t(c.rows);
        if (ids[std::size_t(p)] < 0) {
            foreign += std::size_t(
                std::count_if(row, row + c.rows, [&](float v) { return v != sentinel; }));
            continue;
        }
        const Matrix& m = experts[std::size_t(ids[std::size_t(p)])];
        if (m.rows.empty() || checked >= 48) { continue; }
        ++checked;
        const float* from = x.data() + std::size_t(p / c.x_div) * kWidth;
        const Products want =
            oracle(m, {quantize(basis, std::vector<double>(from, from + kWidth))});
        for (std::size_t r = 0; r < m.rows.size(); ++r) {
            const double d = double(row[m.rows[r]]) - want.format[r];
            error += d * d;
            size += want.format[r] * want.format[r];
            ++values;
        }
    }
    // A code of the activation may fall to the other side of a tie in FP32: one step of 1536.
    const double relative = std::sqrt(error / size);
    std::cout << c.name << ": relative error " << relative << " over " << values << " values, "
              << checked << " pairs" << (tensor_cores ? ", three routes" : ", two routes") << '\n';
    if (!(relative < 2e-3) || checked == 0 || foreign != 0) {
        std::cerr << c.name << ": relative error " << relative << ", " << foreign
                  << " values of another device's pairs written\n";
        ++failures;
    }
    return failures;
}

} // namespace

int main() {
    try {
        std::mt19937 rng(20261226);
        int failures = transform_definition(rng);
        if (cuda_unavailable()) { return failures ? 1 : 77; }
        const Basis one = make_basis(rng, kWidth, 512, 1, 0);
        const Basis two = make_basis(rng, kWidth, 256, 2, 16);
        const Case cases[] = {
            {"gate_up 2 bits, 1 token", 2, 2 * kWidth, 24, 1, kTopK},
            {"down 2 bits, 1 token", 2, kWidth, 24, 1, 1},
            {"gate_up 2 bits, 5 tokens", 2, 2 * kWidth, 40, 5, kTopK},
            {"gate_up 2 bits, 96 tokens", 2, 2 * kWidth, 40, 96, kTopK, 5},
            {"down 2 bits, 96 tokens", 2, kWidth, 40, 96, 1, 5},
            {"gate_up 3 bits, 17 tokens", 3, 2 * kWidth, 32, 17, kTopK},
            {"down 4 bits, 17 tokens", 4, kWidth, 32, 17, 1},
        };
        for (const Case& c : cases) { failures += run_case(rng, one, c); }
        failures += run_case(rng, two, {"down 2 bits, two rounds and a codebook", 2, kWidth, 24, 9, 1});
        const Basis twice = make_basis(rng, kWidth, 256, 2, 0);
        failures += run_case(rng, twice, {"down 3 bits, two rounds", 3, kWidth, 24, 3, 1});
        if (failures) { std::cerr << failures << " STQ expert check(s) failed\n"; }
        return failures ? 1 : 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
