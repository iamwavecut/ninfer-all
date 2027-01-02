// Hybrid CPU/GPU execution of Qwen4 OrbitQuant STQ routed experts in ExpertMisses:
// mixed per-expert STQ bit-widths (STQ2, STQ3, STQ4) at Qwen4-35B-A3B geometry (hidden=2048,
// width=512, top=8). Verifies bit-for-bit parity against GPU-only STQ decode across:
//   1. Narrow calls (T = 1, 4, 8): 100% CPU (eager + CUDA Graph replay), 50/50 hybrid CPU+GPU
//      (both copy engine and copy kernel), and adaptive cpu_balance.
//   2. Wide calls (T = 16): stage_wide hybrid CPU+GPU split.
//   3. Graceful GPU-only fallback when STQ CPU bases are absent (e.g. codebook basis).
#include "core/arena.h"
#include "core/device.h"
#include "core/device_buffer.h"
#include "core/pinned_memory.h"
#include "core/qtype.h"
#include "core/tensor.h"
#include "cuda_availability.h"
#include "models/qwen4_exp/expert_misses.h"
#include "models/stq_experts.h"
#include "ninfer/ops/moe_experts.h"
#include "ops/moe_experts/stq_expert_cpu.h"
#include "ops/moe_experts/stq_rows.h"
#include "ops/stq_oracle.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::models;
using namespace ninfer::models::qwen4_exp;
namespace ts = ninfer::test::stq;

constexpr int kHidden  = 2048;
constexpr int kWidth   = 512;
constexpr int kTop     = 8;
constexpr int kExperts = 16;

void require(bool condition, const std::string& message) {
    if (!condition) { throw std::runtime_error(message); }
}

struct StqFixture {
    ts::Basis input_basis;
    ts::Basis middle_basis;
    ts::DeviceBasis input_dev;
    ts::DeviceBasis middle_dev;
    std::vector<std::unique_ptr<PinnedHostBuffer>> gate_up_host;
    std::vector<std::unique_ptr<PinnedHostBuffer>> down_host;
    std::vector<DeviceBuffer> gate_up_dev;
    std::vector<DeviceBuffer> down_dev;
    DeviceBuffer gate_table_host_ptrs;
    DeviceBuffer down_table_host_ptrs;
    DeviceBuffer empty_up_table;
    DeviceBuffer gate_table_dev_ptrs;
    DeviceBuffer down_table_dev_ptrs;
    StqBank gate_up_bank;
    StqBank down_bank;
    std::unique_ptr<StqExpertPlan> plan;
    std::shared_ptr<const ops::StqCpuBasis> cpu_input_basis;
    std::shared_ptr<const ops::StqCpuBasis> cpu_middle_basis;

    StqFixture(std::mt19937& rng)
        : input_basis(ts::make_basis(rng, kHidden, 512, 1, 0)),
          middle_basis(ts::make_basis(rng, kWidth, 512, 1, 0)), input_dev(input_basis),
          middle_dev(middle_basis), gate_table_host_ptrs(kExperts * sizeof(void*)),
          down_table_host_ptrs(kExperts * sizeof(void*)), empty_up_table(kExperts * sizeof(void*)),
          gate_table_dev_ptrs(kExperts * sizeof(void*)),
          down_table_dev_ptrs(kExperts * sizeof(void*)) {
        empty_up_table.fill(0);
        const std::array<int, 3> rates{32, 48, 64}; // STQ2 (2 bpw), STQ3 (3 bpw), STQ4 (4 bpw)
        std::vector<std::int32_t> gu_rows(static_cast<std::size_t>(2 * kWidth));
        std::iota(gu_rows.begin(), gu_rows.end(), 0);
        std::vector<std::int32_t> dn_rows(static_cast<std::size_t>(kHidden));
        std::iota(dn_rows.begin(), dn_rows.end(), 0);

        std::vector<const void*> gu_host_ptrs(kExperts), dn_host_ptrs(kExperts);
        std::vector<const void*> gu_dev_ptrs(kExperts), dn_dev_ptrs(kExperts);
        for (int e = 0; e < kExperts; ++e) {
            const int gu_rate = rates[std::size_t(e) % rates.size()];
            const int dn_rate = rates[std::size_t(e + 1) % rates.size()];
            const ts::Matrix gu = ts::make_matrix(rng, 2 * kWidth, kHidden, gu_rate, gu_rows);
            const ts::Matrix dn = ts::make_matrix(rng, kHidden, kWidth, dn_rate, dn_rows);

            gate_up_host.push_back(std::make_unique<PinnedHostBuffer>(gu.payload.size()));
            std::memcpy(gate_up_host.back()->data(), gu.payload.data(), gu.payload.size());
            down_host.push_back(std::make_unique<PinnedHostBuffer>(dn.payload.size()));
            std::memcpy(down_host.back()->data(), dn.payload.data(), dn.payload.size());

            gate_up_dev.push_back(test::to_device(gu.payload));
            down_dev.push_back(test::to_device(dn.payload));

            gu_host_ptrs[std::size_t(e)] = gate_up_host.back()->data();
            dn_host_ptrs[std::size_t(e)] = down_host.back()->data();
            gu_dev_ptrs[std::size_t(e)]  = gate_up_dev.back().p;
            dn_dev_ptrs[std::size_t(e)]  = down_dev.back().p;

            gate_up_bank.formats.push_back(stq_format(gu_rate));
            gate_up_bank.norms.push_back(gu.geometry.scale_offset);
            down_bank.formats.push_back(stq_format(dn_rate));
            down_bank.norms.push_back(dn.geometry.scale_offset);
        }
        gate_table_host_ptrs.copy_from_host(gu_host_ptrs.data(), gate_table_host_ptrs.bytes);
        down_table_host_ptrs.copy_from_host(dn_host_ptrs.data(), down_table_host_ptrs.bytes);
        gate_table_dev_ptrs.copy_from_host(gu_dev_ptrs.data(), gate_table_dev_ptrs.bytes);
        down_table_dev_ptrs.copy_from_host(dn_dev_ptrs.data(), down_table_dev_ptrs.bytes);

        plan = std::make_unique<StqExpertPlan>(gate_up_bank, down_bank, input_dev.input,
                                               middle_dev.input);
        cpu_input_basis  = std::make_shared<ops::StqCpuBasis>(input_dev.input, kHidden);
        cpu_middle_basis = std::make_shared<ops::StqCpuBasis>(middle_dev.input, kWidth);
    }

    [[nodiscard]] ops::GgufMoeWeights device_banks() const {
        ops::GgufMoeWeights b{};
        b.gate            = {gate_up_bank.formats[0],
                             static_cast<const void* const*>(gate_table_dev_ptrs.p), 0, true};
        b.up              = {gate_up_bank.formats[0],
                             static_cast<const void* const*>(empty_up_table.p), 0, true};
        b.down            = {down_bank.formats[0],
                             static_cast<const void* const*>(down_table_dev_ptrs.p), 0, true};
        b.experts         = kExperts;
        b.hidden          = kHidden;
        b.top             = kTop;
        b.device_resident = true;
        b.stq             = &plan->weights;
        return b;
    }

    [[nodiscard]] ops::GgufMoeWeights host_banks() const {
        ops::GgufMoeWeights b = device_banks();
        b.gate.experts        = static_cast<const void* const*>(gate_table_host_ptrs.p);
        b.down.experts        = static_cast<const void* const*>(down_table_host_ptrs.p);
        b.device_resident     = false;
        return b;
    }

    [[nodiscard]] MissLayer miss_layer(bool with_cpu_stq) const {
        MissLayer layer{};
        layer.rank    = 0;
        layer.experts = kExperts;
        layer.top     = kTop;

        // Projection 0: joined gate_up
        auto& p0        = layer.projections[0];
        p0.format       = gate_up_bank.formats[0];
        p0.rows         = 2 * kWidth;
        p0.k            = kHidden;
        p0.expert_bytes = 0;
        for (int e = 0; e < kExperts; ++e) {
            p0.p51.sizes.push_back(std::int64_t(gate_up_host[std::size_t(e)]->size()));
            p0.host.push_back(gate_up_host[std::size_t(e)]->data());
            p0.device.push_back(gate_up_host[std::size_t(e)]->data());
        }

        // Projection 1: empty up table (joined into gate_up)
        auto& p1        = layer.projections[1];
        p1.format       = gate_up_bank.formats[0];
        p1.rows         = 0;
        p1.k            = kHidden;
        p1.expert_bytes = 0;
        p1.p51.sizes.assign(kExperts, 0);
        p1.host   = p0.host;
        p1.device = p0.device;

        // Projection 2: down
        auto& p2        = layer.projections[2];
        p2.format       = down_bank.formats[0];
        p2.rows         = kHidden;
        p2.k            = kWidth;
        p2.expert_bytes = 0;
        for (int e = 0; e < kExperts; ++e) {
            p2.p51.sizes.push_back(std::int64_t(down_host[std::size_t(e)]->size()));
            p2.host.push_back(down_host[std::size_t(e)]->data());
            p2.device.push_back(down_host[std::size_t(e)]->data());
        }

        layer.gate_table = static_cast<const void* const*>(gate_table_host_ptrs.p);
        if (with_cpu_stq) {
            layer.stq.input_basis  = cpu_input_basis;
            layer.stq.middle_basis = cpu_middle_basis;
            for (int e = 0; e < kExperts; ++e) {
                layer.stq.gate_up.push_back(
                    {gate_up_bank.formats[std::size_t(e)], gate_up_bank.norms[std::size_t(e)],
                     ops::stq_expert_factor(gate_up_bank.formats[std::size_t(e)], kHidden,
                                            input_dev.input)});
                layer.stq.down.push_back(
                    {down_bank.formats[std::size_t(e)], down_bank.norms[std::size_t(e)],
                     ops::stq_expert_factor(down_bank.formats[std::size_t(e)], kWidth,
                                            middle_dev.input)});
            }
        }
        return layer;
    }
};

struct Inputs {
    DeviceBuffer m_buf, ids_buf, w_buf;
    Tensor m, ids, w;

    Inputs(int tokens, std::mt19937& rng)
        : m_buf(std::size_t(tokens) * kHidden * 2), ids_buf(std::size_t(tokens) * kTop * 4),
          w_buf(std::size_t(tokens) * kTop * 4), m(m_buf.p, DType::BF16, {kHidden, tokens}),
          ids(ids_buf.p, DType::I32, {kTop, tokens}), w(w_buf.p, DType::FP32, {kTop, tokens}) {
        std::normal_distribution<float> dist(0.0F, 0.5F);
        std::vector<__nv_bfloat16> host_m(std::size_t(tokens) * kHidden);
        for (auto& v : host_m) { v = __float2bfloat16(dist(rng)); }
        m_buf.copy_from_host(host_m.data(), m_buf.bytes);

        std::vector<std::int32_t> host_ids(std::size_t(tokens) * kTop);
        std::vector<float> host_w(std::size_t(tokens) * kTop);
        std::vector<std::int32_t> perm(kExperts);
        std::iota(perm.begin(), perm.end(), 0);
        for (int t = 0; t < tokens; ++t) {
            std::shuffle(perm.begin(), perm.end(), rng);
            float sum = 0.0F;
            for (int r = 0; r < kTop; ++r) {
                host_ids[std::size_t(t * kTop + r)] = perm[std::size_t(r)];
                const float val                     = 0.1F + 0.05F * float(kTop - r);
                host_w[std::size_t(t * kTop + r)]   = val;
                sum += val;
            }
            for (int r = 0; r < kTop; ++r) { host_w[std::size_t(t * kTop + r)] /= sum; }
        }
        ids_buf.copy_from_host(host_ids.data(), ids_buf.bytes);
        w_buf.copy_from_host(host_w.data(), w_buf.bytes);
    }
};

std::vector<float> run_gpu_reference_narrow(const StqFixture& fix, const Inputs& in, int tokens,
                                            WorkspaceArena& ws, cudaStream_t s) {
    DeviceBuffer y_buf(std::size_t(tokens) * kHidden * 4);
    Tensor y(y_buf.p, DType::FP32, {kHidden, tokens});
    auto scope       = ws.scope();
    const auto banks = fix.device_banks();
    const auto state =
        ops::moe_experts_gguf_decode_begin(in.m, in.ids, nullptr, banks, ws, s, nullptr, nullptr);
    ops::moe_experts_gguf_decode_finish(state, in.ids, nullptr, in.w, banks, nullptr, nullptr,
                                        nullptr, nullptr, y, s);
    CUDA_CHECK(cudaStreamSynchronize(s));
    std::vector<float> out(std::size_t(tokens) * kHidden);
    y_buf.copy_to_host(out.data(), y_buf.bytes);
    return out;
}

std::vector<float> run_gpu_reference_wide(const StqFixture& fix, const Inputs& in, int tokens,
                                          WorkspaceArena& ws, cudaStream_t s) {
    DeviceBuffer y_buf(std::size_t(tokens) * kHidden * 4);
    Tensor y(y_buf.p, DType::FP32, {kHidden, tokens});
    auto scope       = ws.scope();
    const auto banks = fix.device_banks();
    const auto stage =
        ops::moe_experts_gguf_begin(in.m, ws, s, kTop, nullptr, nullptr, 128, banks.stq);
    ops::moe_experts_gguf_add(stage, in.m, in.ids, in.w, nullptr, banks, ws, s);
    ops::moe_experts_gguf_finish(stage, y, s);
    CUDA_CHECK(cudaStreamSynchronize(s));
    std::vector<float> out(std::size_t(tokens) * kHidden);
    y_buf.copy_to_host(out.data(), y_buf.bytes);
    return out;
}

void check_narrow(DeviceContext& device, const StqFixture& fix, WorkspaceArena& ws, cudaStream_t s,
                  int tokens, double cpu_share, bool cpu_balance, bool copy_kernel, bool graph,
                  bool with_cpu_stq, const std::string& label) {
    std::mt19937 rng(9000u + unsigned(tokens) * 17u + (copy_kernel ? 3u : 0u));
    const Inputs in(tokens, rng);
    const std::vector<float> ref = run_gpu_reference_narrow(fix, in, tokens, ws, s);

    MissOptions opts{};
    opts.token_capacity = std::uint32_t(std::max(tokens, 8));
    opts.cpu_share      = cpu_share;
    opts.cpu_balance    = cpu_balance;
    opts.cpu_threads    = 4;
    opts.copy_kernel    = copy_kernel;
    opts.staging_bytes  = 64ULL << 20;

    std::vector<MissLayer> layers{fix.miss_layer(with_cpu_stq)};
    ExpertMisses misses(device, std::move(layers), {}, opts, nullptr);
    require(misses.cpu_enabled() == (with_cpu_stq && (cpu_share > 0.0 || cpu_balance)),
            label + ": unexpected cpu_enabled()");

    DeviceBuffer y_buf(std::size_t(tokens) * kHidden * 4);
    Tensor y(y_buf.p, DType::FP32, {kHidden, tokens});
    const auto banks = fix.host_banks();

    const auto run_once = [&] {
        auto scope      = ws.scope();
        const auto call = misses.begin(0, in.ids, in.m, tokens, banks, s);
        const auto state = ops::moe_experts_gguf_decode_begin(in.m, call.cached_ids, nullptr, banks,
                                                              ws, s, nullptr, nullptr);
        misses.await(0, s);
        ops::moe_experts_gguf_decode_missing(state, in.m, call.missing_ids, call.missing_banks, s);
        ops::moe_experts_gguf_decode_finish(state, call.cached_ids, &call.missing_ids, in.w, banks,
                                            &call.missing_banks, call.products, call.pairs,
                                            call.count, y, s);
    };

    if (graph) {
        cudaGraph_t g       = nullptr;
        cudaGraphExec_t exe = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed));
        run_once();
        CUDA_CHECK(cudaStreamEndCapture(s, &g));
        CUDA_CHECK(cudaGraphInstantiate(&exe, g, nullptr, nullptr, 0));
        CUDA_CHECK(cudaGraphDestroy(g));
        CUDA_CHECK(cudaGraphLaunch(exe, s));
        CUDA_CHECK(cudaStreamSynchronize(s));
        CUDA_CHECK(cudaGraphExecDestroy(exe));
    } else {
        const int rounds = cpu_balance ? 4 : 1;
        for (int r = 0; r < rounds; ++r) {
            run_once();
            CUDA_CHECK(cudaStreamSynchronize(s));
        }
    }
    misses.raise_failure();

    std::vector<float> got(std::size_t(tokens) * kHidden);
    y_buf.copy_to_host(got.data(), y_buf.bytes);
    require(std::memcmp(got.data(), ref.data(), got.size() * sizeof(float)) == 0,
            label + ": output does not match GPU reference bit-for-bit");

    const MissStats stats = misses.stats();
    if (with_cpu_stq && cpu_share >= 1.0) {
        require(stats.computed > 0 && stats.cpu_pairs == std::uint64_t(tokens * kTop) &&
                    stats.staged == 0,
                label + ": expected 100% CPU computation");
    } else if (with_cpu_stq && cpu_share > 0.0) {
        require(stats.computed > 0 && stats.cpu_pairs > 0 && stats.staged > 0,
                label + ": expected hybrid CPU + GPU split");
    } else if (with_cpu_stq && cpu_balance) {
        require(stats.computed > 0 && stats.cpu_pairs > 0,
                label + ": expected adaptive cpu_balance to compute experts on CPU");
    } else if (!with_cpu_stq) {
        require(stats.computed == 0 && stats.staged > 0,
                label + ": expected GPU-only fallback");
    }
}

void check_wide(DeviceContext& device, const StqFixture& fix, WorkspaceArena& ws, cudaStream_t s) {
    constexpr int kWideTokens = 16;
    std::mt19937 rng(4242u);
    const Inputs in(kWideTokens, rng);
    const std::vector<float> ref = run_gpu_reference_wide(fix, in, kWideTokens, ws, s);

    MissOptions opts{};
    opts.token_capacity = kWideTokens;
    opts.cpu_share      = 0.5;
    opts.cpu_threads    = 4;
    opts.staging_bytes  = 64ULL << 20;

    std::vector<MissLayer> layers{fix.miss_layer(true)};
    ExpertMisses misses(device, std::move(layers), {}, opts, nullptr);
    require(misses.cpu_enabled(), "wide: expected cpu_enabled()");

    DeviceBuffer y_buf(std::size_t(kWideTokens) * kHidden * 4);
    Tensor y(y_buf.p, DType::FP32, {kHidden, kWideTokens});
    const auto banks = fix.host_banks();

    {
        auto scope      = ws.scope();
        const auto call = misses.begin(0, in.ids, in.m, kWideTokens, banks, s);
        const auto stage =
            ops::moe_experts_gguf_begin(in.m, ws, s, kTop, nullptr, nullptr, 128, banks.stq);
        ops::moe_experts_gguf_add(stage, in.m, call.cached_ids, in.w, nullptr, banks, ws, s);
        const std::int32_t computed =
            misses.stage_wide(0, s, [&](const Tensor& missing_ids) {
                ops::moe_experts_gguf_add(stage, in.m, missing_ids, in.w, nullptr,
                                          call.missing_banks, ws, s);
            });
        require(computed > 0, "wide: expected CPU to compute some few-pair STQ experts");
        ops::moe_experts_gguf_add_products(stage, call.products, call.pairs, call.count, computed,
                                           in.w, s);
        ops::moe_experts_gguf_finish(stage, y, s);
    }
    CUDA_CHECK(cudaStreamSynchronize(s));
    misses.raise_failure();

    std::vector<float> got(std::size_t(kWideTokens) * kHidden);
    y_buf.copy_to_host(got.data(), y_buf.bytes);
    double max_abs = 0.0, max_ref = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        max_abs = std::max(max_abs, std::abs(double(got[i]) - double(ref[i])));
        max_ref = std::max(max_ref, std::abs(double(ref[i])));
    }
    require(max_abs <= 1e-5 * std::max(1.0, max_ref),
            "wide: hybrid STQ output diverged from GPU reference (max_abs=" +
                std::to_string(max_abs) + ")");
}

} // namespace

int main() {
    try {
        int count                = 0;
        const cudaError_t status = cudaGetDeviceCount(&count);
        if (test::cuda_unavailable(status) || (status == cudaSuccess && count == 0)) {
            std::cout << "SKIP: no usable CUDA device\n";
            return 77;
        }
        DeviceContext device;
        RankBinding bind(device, 0);
        cudaStream_t s = nullptr;
        CUDA_CHECK(cudaStreamCreate(&s));
        WorkspaceArena ws(64ULL << 20);

        std::mt19937 rng(1856u);
        const StqFixture fix(rng);

        for (const int tokens : {1, 4, 8}) {
            check_narrow(device, fix, ws, s, tokens, 1.0, false, false, false, true,
                         "cpu_100_eager_T" + std::to_string(tokens));
            check_narrow(device, fix, ws, s, tokens, 1.0, false, false, true, true,
                         "cpu_100_graph_T" + std::to_string(tokens));
            check_narrow(device, fix, ws, s, tokens, 0.5, false, false, false, true,
                         "hybrid_50_engine_T" + std::to_string(tokens));
            check_narrow(device, fix, ws, s, tokens, 0.5, false, true, false, true,
                         "hybrid_50_kernel_T" + std::to_string(tokens));
        }
        check_narrow(device, fix, ws, s, 4, 0.0, true, false, false, true, "adaptive_balance_T4");
        check_narrow(device, fix, ws, s, 4, 0.5, false, false, false, false,
                     "fallback_no_basis_T4");
        check_wide(device, fix, ws, s);

        CUDA_CHECK(cudaStreamDestroy(s));
        std::cout << "PASS qwen4_exp STQ hybrid CPU/GPU misses\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
