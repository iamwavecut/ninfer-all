// Hy4-Flash: prompt spans with host or disk experts on a real artifact (skipped without one), as
// tests/models/prompt_span_check.h checks them:
//   NINFER_HY4_FLASH_ARTIFACT  a .ninfer of the family; without its Engram table where the file
//                              holds none
//   NINFER_SPAN_EXPERTS        host (the default) or disk
//   NINFER_SPAN_CACHE_MIB      a fixed expert cache (the span's rows then stay on the device);
//                              unset, an automatic cache (elastic where the device allows), which
//                              lends a span its rows
//   NINFER_SPAN_HOLD_MIB       device memory held before the model loads, so that an automatic
//                              cache lacks experts (beside one that holds them all, spans are off)
#include "../prompt_span_check.h"
#include "artifact/reader.h"
#include "core/device.h"
#include "models/hy4_flash/engram.h"
#include "models/hy4_flash/executor.h"
#include "models/hy4_flash/model.h"

#include <cstdlib>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

int main() {
    using namespace ninfer;
    namespace hy4             = models::hy4_flash;
    const char* artifact_path = std::getenv("NINFER_HY4_FLASH_ARTIFACT");
    if (artifact_path == nullptr) {
        std::cout << "SKIP Hy4-Flash prompt spans: NINFER_HY4_FLASH_ARTIFACT unset\n";
        return 77;
    }
    DeviceContext device(0);
    device.bind_to_current_thread();
    void* held = nullptr;
    if (const char* mib = std::getenv("NINFER_SPAN_HOLD_MIB")) {
        CUDA_CHECK(cudaMalloc(&held, std::size_t(std::stoull(mib)) << 20));
    }
    const artifact::Reader reader(artifact_path);
    hy4::LoadOptions load{.artifact = artifact_path};
    const char* place = std::getenv("NINFER_SPAN_EXPERTS");
    load.experts = place != nullptr && std::string_view(place) == "disk" ? ExpertResidency::Disk
                                                                         : ExpertResidency::Host;
    // A model whose Engram table is an artifact of its own runs without it.
    load.load_engram            = reader.directory().bindings.contains("engram/table");
    auto model                  = hy4::load_model(reader, load, device);
    const std::uint32_t history = model->config().sliding_window + 100;
    hy4::ExecutorOptions options;
    options.prefill_chunk = 512;
    options.max_context   = history + 8 * options.prefill_chunk;
    options.sequences     = 1;
    if (const char* mib = std::getenv("NINFER_SPAN_CACHE_MIB")) {
        options.expert_cache_bytes = std::stoull(mib) << 20;
    }
    if (load.load_engram) {
        const auto table =
            hy4::engram_table_source(reader, artifact_path, model->config(), {}, false);
        options.engram_table  = table.layout;
        options.engram_format = table.row_format;
        options.engram_step_tables = table.step_tables;
    }
    const auto make = [&](std::optional<float> share) {
        options.expert_dma_share = share;
        auto executor            = std::make_unique<hy4::Executor>(*model, device, options);
        executor->warm_up();
        return executor;
    };
    int failures = test::prompt_span_check(*make({}), history, options.prefill_chunk);
    if (load.experts == ExpertResidency::Host) { failures += test::short_prompt_check(make); }
    std::cout << (failures == 0 ? "PASS" : "FAIL") << " Hy4-Flash prompt spans\n";
    return failures == 0 ? 0 : 1;
}
