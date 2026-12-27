// Drafts of a Hy4-Flash artifact's DFly2 draft model for dfly2_check.py, which builds a small random
// model and checks every block against the FP64 reference:
//
//   ninfer_tests ninfer_hy4_flash_dfly2_driver --check-cuda     exit 77 without a device
//   ninfer_tests ninfer_hy4_flash_dfly2_driver ARTIFACT TOKENS.json OUTPUT.json PLACEMENT [CACHE_MIB]
//
// PLACEMENT is device, host, disk, or divided-device and divided-host over two ranks of one device.
// OUTPUT receives the token domain of the drafts and, for each block, how the target reached its
// position ("step", "round", "batch", "pieces", "restored"), the position, what the block read of the
// target (Executor::draft_state), the drafts and their confidence.

#include "artifact/reader.h"
#include "core/device.h"
#include "cuda_availability.h"
#include "models/hy4_flash/engram.h"
#include "models/hy4_flash/executor.h"
#include "models/hy4_flash/model.h"

#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <exception>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace ninfer;
namespace hy4 = models::hy4_flash;

void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

struct Run {
    hy4::Executor& executor;
    const std::vector<std::int32_t>& tokens;
    nlohmann::json blocks = nlohmann::json::array();

    // Blocks after the token that follows each sequence's position.
    void draft(const char* how, const std::vector<std::uint32_t>& sequences) {
        const std::size_t k = executor.model_drafts(), n = sequences.size();
        std::vector<std::int32_t> newest, ids(n * k), forced(n * k);
        std::vector<float> right(n * k), again(n * k);
        std::vector<ops::SamplingConfig> samplers(n);
        std::vector<std::int32_t> positions;
        for (std::size_t i = 0; i < n; ++i) {
            require(executor.can_draft(sequences[i]), "no state is kept for a draft");
            const std::uint32_t position = executor.position(sequences[i]);
            newest.push_back(tokens.at(position));
            positions.push_back(std::int32_t(position));
            // The best token alone is left to draw from.
            samplers[i].temperature = i % 2 == 0 ? 1.0F : 0.0F;
            samplers[i].top_k       = 1;
            samplers[i].draw        = ops::kSampleDrawGumbel;
        }
        const auto count = std::uint32_t(k);
        executor.draft(sequences, newest, count, ids, right);
        executor.draft(sequences, newest, count, forced, again, samplers);
        require(ids == forced && right == again, "a draw from one candidate is not the greedy draft");
        // Fewer drafts are the block's first ones.
        std::vector<std::int32_t> two(n * 2);
        std::vector<float> two_right(n * 2);
        executor.draft(sequences, newest, 2, two, two_right);
        for (std::size_t i = 0; i < n * 2; ++i) {
            const std::size_t at = i / 2 * k + i % 2;
            require(two[i] == ids[at] && two_right[i] == right[at],
                    "two drafts are not the block's first two");
        }
        for (std::size_t i = 0; i < n; ++i) {
            const auto row = [&](const auto& values) {
                return std::vector(values.begin() + std::ptrdiff_t(i * k),
                                   values.begin() + std::ptrdiff_t((i + 1) * k));
            };
            const auto state      = executor.draft_state(sequences[i]);
            nlohmann::json layers = nlohmann::json::array();
            for (const auto& layer : state.layers) {
                layers.push_back({{"positions", layer.positions}, {"rows", layer.rows}});
            }
            blocks.push_back({{"how", how},
                              {"position", positions[i]},
                              {"hidden", state.hidden},
                              {"layers", std::move(layers)},
                              {"drafts", row(ids)},
                              {"confidence", row(right)}});
        }
    }
};

void run(const char* artifact, const char* tokens_path, const char* output,
         std::string_view placement, std::uint64_t cache) {
    std::ifstream in(tokens_path);
    const std::vector<std::int32_t> tokens = nlohmann::json::parse(in);
    const auto n                           = std::uint32_t(tokens.size());
    require(n >= 48, "too few tokens");
    const std::span<const std::int32_t> all(tokens);
    const bool divided = placement.starts_with("divided-");
    DeviceContext device(std::vector<int>(divided ? 2 : 1, 0));
    device.bind_to_current_thread();
    const artifact::Reader reader(artifact);
    hy4::LoadOptions load{.artifact = artifact, .dfly2 = true};
    load.experts = placement.ends_with("host")   ? ExpertResidency::Host
                   : placement.ends_with("disk") ? ExpertResidency::Disk
                                                 : ExpertResidency::Device;
    if (placement == "divided-device") { load.expert_split = {0.6, 0.4}; }
    const auto model = hy4::load_model(reader, load, device);
    hy4::ExecutorOptions options;
    options.max_context    = 256;
    options.sequences      = 3;
    options.prefill_chunk  = 64;
    options.draft_tokens   = 7;
    options.dfly2          = true;
    options.sampled_drafts = true;
    if (load.experts != ExpertResidency::Device) { options.expert_cache_bytes = cache << 20; }
    if (placement.starts_with("paged-")) { options.kv_page_budget_bytes = std::uint64_t(64) << 20; }
    if (model->config().engram.enabled()) {
        const auto table = hy4::engram_table_source(reader, artifact, model->config(), {}, false);
        options.engram_table       = table.layout;
        options.engram_format      = table.row_format;
        options.engram_step_tables = table.step_tables;
    }
    hy4::Executor executor(*model, device, options);
    executor.warm_up();
    require(!executor.can_draft(0), "a new sequence has no state to draft from");
    Run r{executor, tokens};

    constexpr std::uint32_t kPrompt = 5;
    executor.forward(0, all.first(kPrompt), 1);
    r.draft("step", {0});
    for (std::uint32_t t = kPrompt; t + 1 < n; ++t) {
        const std::uint32_t slot = 0;
        executor.decode({&slot, 1}, all.subspan(t, 1));
        r.draft("step", {0});
    }

    executor.reset(0);
    require(!executor.can_draft(0), "reset() must forget the state");
    executor.forward(0, all.first(kPrompt), 1);
    constexpr std::array<std::uint32_t, 5> widths{4, 8, 2, 6, 8}, kept{1, 8, 2, 3, 5};
    for (std::uint32_t round = 0;; ++round) {
        const std::uint32_t slot = 0, at = executor.position(0), w = widths[round % 5],
                            keep = kept[round % 5];
        if (at + w >= n) { break; }
        executor.verify({&slot, 1}, all.subspan(at, w));
        executor.commit({&slot, 1}, {&keep, 1});
        r.draft("round", {0});
    }

    for (const auto& [slot, prompt] : {std::pair{0U, 7U}, {1U, 40U}, {2U, 22U}}) {
        executor.reset(slot);
        executor.forward(slot, all.first(prompt), 1);
    }
    const std::vector<std::uint32_t> order{2, 0, 1};
    r.draft("batch", order);
    for (int step = 0; step < 3; ++step) {
        std::vector<std::int32_t> next;
        for (const std::uint32_t slot : order) { next.push_back(tokens[executor.position(slot)]); }
        executor.decode(order, next);
        r.draft("batch", order);
    }
    // Rounds of unequal widths over the three, and one that keeps nothing of its drafts.
    std::vector<std::int32_t> verified;
    const std::vector<std::uint32_t> own{3, 1, 4}, keep{2, 1, 1};
    for (std::size_t i = 0; i < order.size(); ++i) {
        const auto part = all.subspan(executor.position(order[i]), own[i]);
        verified.insert(verified.end(), part.begin(), part.end());
    }
    executor.verify(order, verified, own);
    executor.commit(order, keep);
    r.draft("batch", order);

    executor.reset(0);
    executor.forward(0, all.first(30), 0);
    require(!executor.can_draft(0), "a call without logits leaves no state");
    executor.forward(0, all.subspan(30, 11), 1);
    r.draft("pieces", {0});
    const auto kept_there = executor.snapshot(0);
    executor.forward(0, all.subspan(41, 3), 1);
    executor.restore(0, kept_there);
    require(!executor.can_draft(0), "restore() must forget the state");
    executor.forward(0, all.subspan(41, 1), 1);
    r.draft("restored", {0});
    executor.check_experts();
    std::ofstream(output) << nlohmann::json{
        {"domain", std::min(model->resources().public_token_count, model->config().vocab_size)},
        {"blocks", r.blocks}};
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--check-cuda") {
            int devices             = 0;
            const cudaError_t error = cudaGetDeviceCount(&devices);
            if (ninfer::test::cuda_unavailable(error) || (error == cudaSuccess && devices == 0)) {
                std::cout << "SKIP: no CUDA device\n";
                return 77;
            }
            return error == cudaSuccess ? 0 : 1;
        }
        if (argc != 5 && argc != 6) {
            std::cerr << "usage: ARTIFACT TOKENS.json OUTPUT.json PLACEMENT [CACHE_MIB]\n";
            return 2;
        }
        run(argv[1], argv[2], argv[3], argv[4], argc == 6 ? std::stoull(argv[5]) : 0);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL Hy4-Flash DFly2: " << error.what() << '\n';
        return 1;
    }
}
