// RankTeam::exchange with FP32 and rounded partials: every rank's output against the same sum on
// the host, each partial rounded first where the exchange rounds, whole and in runs of rows that
// cross on the side streams (RankTeam::exchange_piece). The ranks share device 0, and run
// on two devices where the machine has them.

#include "core/device.h"
#include "core/device_buffer.h"
#include "core/tensor_parallel.h"
#include "models/muse_glimmer/rank_team.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

namespace {

using ninfer::TensorParallelPartials;
using ninfer::models::muse_glimmer::RankTeam;

void check(cudaError_t status) {
    if (status != cudaSuccess) { throw std::runtime_error(cudaGetErrorString(status)); }
}

constexpr std::int64_t kHidden = 6656;

float rounded(float value) { return __bfloat162float(__float2bfloat16(value)); }

// Two exchanges in a row, so both slots run: one as `partials` asks, then one in FP32. In runs of
// `run_rows` rows (0: whole; 8-bit partials take runs, against a whole exchange of them), both store into the same output, the second's partials written once
// the first's run is back, as a prompt block's two exchanges do.
int run_case(const std::vector<int>& devices, std::int64_t rows, TensorParallelPartials partials,
             std::int64_t run_rows) {
    const std::int64_t values = rows * kHidden;
    ninfer::DeviceContext context(std::span<const int>(devices.data(), devices.size()));
    ninfer::TensorParallelExchangeOptions options;
    options.slot_bytes       = std::size_t(values) * sizeof(float);
    options.rounded_partials = partials;
    options.stage_pieces     = run_rows != 0;
    RankTeam team(context, options);

    const std::size_t ranks = devices.size();
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> range(-3.0F, 3.0F);
    std::vector<std::vector<float>> in(ranks, std::vector<float>(std::size_t(values)));
    for (auto& rank : in) {
        for (float& value : rank) { value = range(rng); }
    }
    std::vector<std::vector<float>> first(ranks, std::vector<float>(std::size_t(values)));
    auto second = first;
    auto whole  = first;
    team.run([&](std::size_t r) {
        const std::size_t bytes = std::size_t(values) * sizeof(float);
        float* out              = nullptr;
        check(cudaMalloc(reinterpret_cast<void**>(&out), bytes));
        const cudaStream_t stream = context.rank(r).stream;
        const auto load = [&](std::int64_t at, std::int64_t count) {
            check(cudaMemcpyAsync(team.partial(r) + at, in[r].data() + at,
                                  std::size_t(count) * sizeof(float), cudaMemcpyHostToDevice,
                                  stream));
        };
        const auto keep = [&](std::vector<float>& to, std::int64_t at, std::int64_t count) {
            check(cudaMemcpyAsync(to.data() + at, out + at, std::size_t(count) * sizeof(float),
                                  cudaMemcpyDeviceToHost, stream));
        };
        const bool int8 = partials == TensorParallelPartials::Int8;
        if (int8) {
            load(0, values);
            team.exchange(r, out, values, ranks, partials);
            keep(whole[r], 0, values);
        }
        if (run_rows == 0) {
            load(0, values);
            team.exchange(r, out, values, ranks, partials);
            keep(first[r], 0, values);
            load(0, values);
            team.exchange(r, out, values, ranks);
            keep(second[r], 0, values);
        } else {
            const std::int64_t step = run_rows * kHidden;
            const auto each         = [&](const auto& run) {
                for (std::int64_t at = 0; at < values; at += step) {
                    run(std::size_t(at / step), at, std::min(step, values - at));
                }
            };
            each([&](std::size_t i, std::int64_t at, std::int64_t count) {
                load(at, count);
                team.exchange_piece(r, {.index = i, .offset = at}, out + at, count, ranks, partials,
                                    at + count == values);
            });
            each([&](std::size_t i, std::int64_t at, std::int64_t count) {
                team.take_back(r, i);
                keep(first[r], at, count);
                load(at, count);
                team.exchange_piece(r, {.index = i, .offset = at}, out + at, count, ranks,
                                    TensorParallelPartials::Fp32, at + count == values);
            });
            each([&](std::size_t i, std::int64_t at, std::int64_t count) {
                team.take_back(r, i);
                keep(second[r], at, count);
            });
        }
        check(cudaStreamSynchronize(stream));
        check(cudaFree(out));
    });
    const bool rounds = partials == TensorParallelPartials::Bf16;
    const char* name  = partials == TensorParallelPartials::Fp32 ? "fp32" : rounds ? "bf16" : "int8";
    std::size_t wrong = 0, differs = 0;
    for (std::size_t i = 0; i < std::size_t(values); ++i) {
        float exact = in[0][i], want = rounds ? rounded(in[0][i]) : in[0][i];
        for (std::size_t r = 1; r < ranks; ++r) {
            exact += in[r][i];
            want += rounds ? rounded(in[r][i]) : in[r][i];
        }
        if (partials == TensorParallelPartials::Int8) {
            want = whole[0][i];
            // Half a code of each partial's 32-value block, whose largest magnitude is below 3.
            wrong += std::abs(want - exact) > float(ranks) * 3.01F / 254.0F;
        }
        differs += want != exact;
        for (std::size_t r = 0; r < ranks; ++r) {
            wrong += first[r][i] != want;
            wrong += second[r][i] != exact;
        }
    }
    if (wrong != 0 || (rounds && differs == 0)) {
        std::cerr << "rank team on device " << devices.back() << ", " << values << " values, "
                  << name << " partials, runs of " << run_rows
                  << " rows: " << wrong << " wrong values\n";
        return 1;
    }
    return 0;
}

} // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    try {
        std::vector<std::vector<int>> teams{{0, 0}};
        if (devices > 1) { teams.push_back({0, 1}); }
        int failures = 0;
        for (const auto& team : teams) {
            for (const auto partials :
                 {TensorParallelPartials::Fp32, TensorParallelPartials::Bf16}) {
                failures += run_case(team, 65, partials, 0);
                failures += run_case(team, 2048, partials, 0);
                failures += run_case(team, 2048, partials, 512);
                failures += run_case(team, 1500, partials, 384); // a short last run
            }
            failures += run_case(team, 2048, TensorParallelPartials::Int8, 512);
            failures += run_case(team, 1500, TensorParallelPartials::Int8, 384);
        }
        if (failures == 0) { std::cout << "Muse Glimmer rank team: ok\n"; }
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
