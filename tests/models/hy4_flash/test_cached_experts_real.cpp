// A wide prompt must preserve every routed expert's contribution: as the device cache of disk and
// host experts fills, and with the experts divided over two ranks (both on this GPU).
#include "artifact/reader.h"
#include "core/device.h"
#include "models/hy4_flash/engram.h"
#include "models/hy4_flash/executor.h"
#include "models/hy4_flash/model.h"

#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <optional>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
namespace hy4 = models::hy4_flash;

constexpr std::array<std::int32_t, 9> kPrompt{1, 7, 3, 5, 2, 8, 6, 4, 9};

struct Placement {
    std::string name;
    ExpertResidency experts = ExpertResidency::Device;
    std::vector<std::optional<std::uint64_t>> caches; // an executor each
    std::vector<double> split;                        // the ranks' shares
};

std::vector<std::uint16_t> prompt_logits(hy4::Executor& executor) {
    executor.reset(0);
    executor.forward(0, kPrompt, 1);
    const auto logits = executor.logits(1);
    std::vector<std::uint16_t> values(logits.ne[0]);
    CUDA_CHECK(cudaMemcpyAsync(values.data(), logits.data, values.size() * sizeof(values[0]),
                               cudaMemcpyDeviceToHost, executor.head_stream()));
    CUDA_CHECK(cudaStreamSynchronize(executor.head_stream()));
    return values;
}

} // namespace

int main() {
    const char* path = std::getenv("NINFER_HY4_FLASH_ARTIFACT");
    if (path == nullptr) {
        std::cout << "SKIP Hy4-Flash cached experts: NINFER_HY4_FLASH_ARTIFACT unset\n";
        return 77;
    }
    const artifact::Reader reader(path);
    std::vector<Placement> placements = {
        {"disk", ExpertResidency::Disk, {0ULL, 512ULL << 20}, {}},
        {"host", ExpertResidency::Host, {0ULL, 512ULL << 20}, {}},
    };
    // Divided experts stay on the devices: for artifacts that fit this one.
    if (std::getenv("NINFER_HY4_FLASH_DEVICE_EXPERTS") != nullptr) {
        placements.push_back({"divided", ExpertResidency::Device, {std::nullopt}, {0.6, 0.4}});
    }
    std::vector<std::uint16_t> reference;
    for (const Placement& placement : placements) {
        const std::vector<int> ranks(placement.split.empty() ? 1 : placement.split.size(), 0);
        DeviceContext device(ranks);
        device.bind_to_current_thread();
        hy4::LoadOptions load{.artifact = path, .experts = placement.experts};
        load.expert_split = placement.split;
        const auto model  = hy4::load_model(reader, load, device);
        hy4::ExecutorOptions options;
        options.max_context = options.prefill_chunk = 32;
        options.expert_dma_share                    = 1.0F;
        if (model->config().engram.enabled()) {
            const auto table = hy4::engram_table_source(reader, path, model->config(), {}, false);
            options.engram_table  = table.layout;
            options.engram_format = table.row_format;
        }
        for (const auto& cache : placement.caches) {
            options.expert_cache_bytes = cache;
            hy4::Executor executor(*model, device, options);
            executor.warm_up();
            for (int repeat = 0; repeat < 3; ++repeat) {
                const auto values = prompt_logits(executor);
                if (reference.empty()) { reference = values; }
                if (values != reference) {
                    std::cerr << "FAIL Hy4-Flash expert sum of " << placement.name << " experts at cache "
                              << cache.value_or(0) << " bytes on pass " << repeat + 1 << '\n';
                    return 1;
                }
            }
            if (cache.value_or(0) && !executor.expert_stats().hits) {
                std::cerr << "FAIL Hy4-Flash prompt did not reuse a cached expert\n";
                return 1;
            }
        }
    }
    std::cout << "PASS Hy4-Flash cached expert prompt logits, " << placements.size()
              << " placements\n";
    return 0;
}
