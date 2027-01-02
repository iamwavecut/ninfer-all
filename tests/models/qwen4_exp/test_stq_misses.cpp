// The CPU's share of missing STQ experts (ExpertMisses over MissLayer::stq) against the GPU's
// products of the same pairs, bit for bit: the separate steps that test_stq_products holds the
// decode calls to, whose rows test_moe_stq_rows holds to the FP64 oracle. The experts differ in
// width, at the sizes of Qwen4-35B-A3B's and Qwen3.8-Flash-Next's. Calls of one to eight tokens, a
// wide call of few pairs an expert, experts in pinned memory and two of three in a file, which a
// narrow call reads for the CPU.
#include "core/device.h"
#include "core/device_buffer.h"
#include "core/pinned_memory.h"
#include "cuda_availability.h"
#include "miss_products.h"
#include "models/flint/kernels.h"
#include "models/qwen4_exp/expert_misses.h"
#include "models/stq_cpu_experts.h"
#include "ops/linear/gguf/ggml_bridge.h"
#include "ops/moe_experts/stq_rows.h"
#include "ops/op_tester.h"
#include "ops/stq_oracle.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::test;
using namespace ninfer::models::qwen4_exp;
namespace ts = ninfer::test::stq;

// Every expert is one of kDistinct matrices, each of its own width.
constexpr int kExperts = 24, kDistinct = 5, kTop = 8;
constexpr std::array kRates{24, 28, 40, 48, 64}; // bits per 16 weights

void expect(bool ok, const std::string& message) {
    if (!ok) { throw std::runtime_error(message); }
}

// One projection's experts on the device, in pinned memory and in the test's file.
struct Bank {
    std::vector<DeviceBuffer> device;
    std::vector<std::unique_ptr<PinnedHostBuffer>> host;
    std::vector<QType> formats;
    std::vector<std::uint64_t> norms;
    std::vector<ExpertLocation> located;
    DeviceBuffer tiles_table, norms_table;
    ops::StqExpertWidths widths;
    int rows = 0;

    Bank(std::mt19937& rng, int rows_, int k, std::ofstream& file) : rows(rows_) {
        std::vector<const void*> tiles, places;
        for (int i = 0; i < kDistinct; ++i) {
            const auto m = ts::make_matrix(rng, rows, k, kRates[std::size_t(i)], {});
            const std::size_t bytes = m.geometry.scale_offset + 2 * std::size_t(rows);
            device.push_back(to_device(m.payload));
            host.push_back(std::make_unique<PinnedHostBuffer>(bytes));
            std::memcpy(host.back()->data(), m.payload.data(), bytes);
            formats.push_back(stq_format(m.rate));
            norms.push_back(m.geometry.scale_offset);
            ExpertLocation& at = located.emplace_back();
            at.runs[0]         = {0, std::uint64_t(file.tellp()), bytes};
            at.bytes           = bytes;
            at.format          = formats.back();
            at.rows            = rows;
            at.norms           = norms.back();
            file.write(reinterpret_cast<const char*>(m.payload.data()), std::streamsize(bytes));
        }
        for (int e = kDistinct; e < kExperts; ++e) {
            formats.push_back(formats[std::size_t(e % kDistinct)]);
            norms.push_back(norms[std::size_t(e % kDistinct)]);
            located.push_back(located[std::size_t(e % kDistinct)]);
        }
        for (int e = 0; e < kExperts; ++e) {
            tiles.push_back(device[std::size_t(e % kDistinct)].p);
            places.push_back(reinterpret_cast<const void*>(norms[std::size_t(e)]));
        }
        tiles_table = to_device(tiles);
        norms_table = to_device(places);
        widths      = ops::StqExpertWidths(formats);
    }

    [[nodiscard]] const void* pinned(int e) const {
        return host[std::size_t(e % kDistinct)]->data();
    }
    [[nodiscard]] ops::StqExpertBank view() const {
        return {static_cast<const void* const*>(tiles_table.p),
                static_cast<const void* const*>(norms_table.p), &widths, true};
    }
};

struct Experts {
    int hidden, width;
    ts::DeviceBasis input, middle;
    Bank gate_up, down;

    static ts::Basis basis(std::mt19937& rng, int k) {
        const int block = std::min(k & -k, 1024);
        return ts::make_basis(rng, k, block, block < 512 ? 2 : 1, 0);
    }

    Experts(std::mt19937& rng, int hidden_, int width_, std::ofstream& file)
        : hidden(hidden_), width(width_), input(basis(rng, hidden)), middle(basis(rng, width)),
          gate_up(rng, 2 * width, hidden, file), down(rng, hidden, width, file) {}

    // The FP32 down rows of every pair of `ids` over the columns `x`, by the GPU.
    [[nodiscard]] std::vector<float> products(const DeviceBuffer& ids, int tokens,
                                              const DeviceBuffer& x) const {
        const int pairs = tokens * kTop, active = std::min(pairs, kExperts);
        DeviceBuffer columns_space(ops::stq_expert_input_bytes(tokens, hidden, input.input)),
            middles_space(ops::stq_expert_input_bytes(pairs, width, middle.input)),
            routing_space(ops::gguf::moe_routing_bytes(kExperts, pairs)),
            rows(std::size_t(pairs) * 2 * width * sizeof(float)),
            middles(std::size_t(pairs) * width * 2), out(std::size_t(pairs) * hidden * 4);
        const auto columns =
            ops::stq_expert_input(static_cast<const __nv_bfloat16*>(x.p), tokens, hidden,
                                  input.input, columns_space.p, nullptr);
        const auto routing = ops::gguf::moe_sort_routes(static_cast<const std::int32_t*>(ids.p),
                                                        pairs, kExperts, routing_space.p, nullptr);
        ops::stq_expert_rows(gate_up.view(), 2 * width, hidden, input.input, routing, active, pairs,
                             columns, kTop, rows.p, ops::StqRowsOut::Fp32, nullptr);
        models::flint::kernels::swiglu_rows(static_cast<const float*>(rows.p), pairs, width,
                                            static_cast<__nv_bfloat16*>(middles.p), nullptr, nullptr);
        const auto turned =
            ops::stq_expert_input(static_cast<const __nv_bfloat16*>(middles.p), pairs, width,
                                  middle.input, middles_space.p, nullptr);
        ops::stq_expert_rows(down.view(), hidden, width, middle.input, routing, active, pairs,
                             turned, 1, out.p, ops::StqRowsOut::Fp32, nullptr);
        cuda_synchronize();
        return from_device<float>(out.p, std::size_t(pairs) * std::size_t(hidden));
    }
};

// Whether pinned memory holds expert e of a layer whose other experts are in the file.
bool held(int e) { return e % 3 == 0; }

void run(DeviceContext& device, const Experts& experts, const std::filesystem::path& path,
         bool disk, std::mt19937& rng) {
    const int hidden = experts.hidden, width = experts.width;
    std::string name = std::to_string(hidden) + "x" + std::to_string(width) +
                       (disk ? ", two of three in a file" : ", pinned");
    std::array<std::vector<ExpertLocation>, 3> located;
    MissLayer layer;
    layer.experts             = kExperts;
    layer.top                 = kTop;
    const std::array<int, 3> rows{2 * width, 2 * width, hidden}, ks{hidden, hidden, width};
    for (std::size_t p = 0; p < 3; ++p) {
        const Bank& bank = p == 2 ? experts.down : experts.gate_up;
        auto& projection = layer.projections[p];
        projection.format = bank.formats.front();
        projection.rows   = rows[p];
        projection.k      = ks[p];
        for (int e = 0; e < kExperts; ++e) {
            const auto bytes =
                p == 1 ? 0 : bank.norms[std::size_t(e)] + 2 * std::uint64_t(bank.rows);
            projection.p51.sizes.push_back(std::int64_t(bytes));
            if (!disk) {
                projection.host.push_back(bank.pinned(e));
                continue;
            }
            ExpertLocation at = bank.located[std::size_t(e)];
            if (held(e)) { at.pinned = static_cast<const std::byte*>(bank.pinned(e)); }
            if (p == 1) { // as the model binds it: the gate's place without bytes
                at.runs  = {};
                at.bytes = 0;
            }
            located[p].push_back(at);
        }
        projection.located = located[p];
    }
    layer.stq = models::StqCpuBases().experts(experts.gate_up.formats, experts.down.formats,
                                              experts.input.input, experts.middle.input, hidden,
                                              width);
    expect(layer.stq.down_basis != nullptr, name + ": the CPU takes these experts");
    layer.stq_gate_up_norms = experts.gate_up.norms;
    layer.stq_down_norms    = experts.down.norms;
    DeviceBuffer gate_table(kExperts * sizeof(void*)); // no expert is resident
    gate_table.fill(0);
    layer.gate_table = static_cast<const void* const*>(gate_table.p);

    MissOptions options;
    options.token_capacity = 24;
    options.cpu_share      = 0.5;
    options.cpu_threads    = 3;
    std::vector<MissLayer> layers;
    layers.push_back(std::move(layer));
    ExpertMisses misses(device, std::move(layers),
                        disk ? std::vector<std::filesystem::path>{path}
                             : std::vector<std::filesystem::path>{},
                        options, nullptr);
    expect(misses.cpu_enabled(), name + ": a CPU share");

    std::normal_distribution<float> normal;
    for (const int tokens : {1, 2, 5, 8, 16}) {
        const std::string label = name + ", " + std::to_string(tokens) + " tokens";
        std::vector<float> x(std::size_t(tokens) * std::size_t(hidden));
        for (float& v : x) { v = 3.0F * normal(rng); }
        round_to_bf16(x);
        // Token t to experts 5t .. 5t + 7: at most six pairs an expert in 16 tokens.
        std::vector<std::int32_t> ids;
        for (int t = 0; t < tokens; ++t) {
            for (int i = 0; i < kTop; ++i) { ids.push_back((5 * t + i) % kExperts); }
        }
        const DeviceBuffer d_x = to_device_bf16(x), d_ids = to_device(ids);
        const auto want = experts.products(d_ids, tokens, d_x);
        const Tensor routed(d_ids.p, DType::I32, {kTop, tokens});
        const Tensor m(d_x.p, DType::BF16, {hidden, tokens});
        const auto call = misses.begin(0, routed, m, tokens, ops::GgufMoeWeights{}, device.stream);
        if (std::uint32_t(tokens) > kNarrowMissTokens) {
            (void)misses.stage_wide(0, device.stream, [](const Tensor&) {});
        } else {
            misses.await(0, device.stream);
        }
        cuda_synchronize(device.stream);
        misses.raise_failure();
        std::set<std::int32_t> computed;
        for (std::int32_t i = 0; i < ninfer::test::product_count(call); ++i) {
            const std::int32_t pair = call.pairs[i];
            expect(pair >= 0 && pair < tokens * kTop, label + ": a product names a pair");
            expect(std::memcmp(call.products + std::size_t(i) * std::size_t(hidden),
                               want.data() + std::size_t(pair) * std::size_t(hidden),
                               std::size_t(hidden) * sizeof(float)) == 0,
                   label + ": the CPU's product of pair " + std::to_string(pair) +
                       " differs from the GPU's");
            computed.insert(ids[std::size_t(pair)]);
        }
        const std::set<std::int32_t> routed_experts(ids.begin(), ids.end());
        // A wide call's share is of its experts in pinned memory.
        const bool pinned_only = disk && std::uint32_t(tokens) > kNarrowMissTokens;
        const auto shared      = std::ranges::count_if(
            routed_experts, [&](std::int32_t e) { return !pinned_only || held(e); });
        expect(std::int64_t(computed.size()) == std::lround(double(shared) * 0.5),
               label + ": the CPU computed " + std::to_string(computed.size()) + " of " +
                   std::to_string(shared) + " experts");
    }
    std::cout << name << ": the CPU's products are the GPU's\n";
}

} // namespace

int main() {
    const auto path = std::filesystem::temp_directory_path() /
                      ("ninfer_stq_misses_" + std::to_string(std::random_device{}()));
    int code        = 0;
    try {
        if (cuda_unavailable()) { return 77; }
        DeviceContext device(0);
        std::mt19937 rng(20270102);
        for (const auto& [hidden, width] : {std::pair{2048, 512}, std::pair{2560, 640}}) {
            std::ofstream file(path, std::ios::binary | std::ios::trunc);
            const Experts experts(rng, hidden, width, file);
            file.close();
            expect(bool(file), "cannot write the experts' file");
            for (const bool disk : {false, true}) { run(device, experts, path, disk, rng); }
        }
        std::cout << "PASS qwen4_exp STQ misses\n";
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        code = 1;
    }
    std::error_code ignored;
    std::filesystem::remove(path, ignored);
    return code;
}
