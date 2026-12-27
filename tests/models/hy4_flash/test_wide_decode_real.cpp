// Hy4-Flash: a decode step of 9 to 16 rows on a real artifact (skipped without one), as
// tests/models/wide_decode_check.h checks it:
//   NINFER_HY4_FLASH_ARTIFACT  a .ninfer of the family; without its Engram table where the file
//                              holds none
//   NINFER_HY4_FLASH_EXPERTS   host or disk places the routed experts
#include "../real_test_env.h"
#include "../wide_decode_check.h"
#include "artifact/reader.h"
#include "core/device.h"
#include "models/hy4_flash/engram.h"
#include "models/hy4_flash/executor.h"
#include "models/hy4_flash/model.h"

#include <cstdlib>
#include <iostream>

int main() {
    using namespace ninfer;
    namespace hy4             = models::hy4_flash;
    const char* artifact_path = std::getenv("NINFER_HY4_FLASH_ARTIFACT");
    if (artifact_path == nullptr) {
        std::cout << "SKIP Hy4-Flash wide decode: NINFER_HY4_FLASH_ARTIFACT unset\n";
        return 77;
    }
    DeviceContext device(0);
    device.bind_to_current_thread();
    const artifact::Reader reader(artifact_path);
    hy4::LoadOptions load{.artifact = artifact_path};
    load.experts                       = test::experts_from_env("NINFER_HY4_FLASH_EXPERTS");
    load.load_engram                   = reader.directory().bindings.contains("engram/table");
    auto model                         = hy4::load_model(reader, load, device);
    const auto domain                  = std::int32_t(model->resources().public_token_count);
    constexpr std::uint32_t kSequences = 16;
    hy4::ExecutorOptions options;
    options.max_context   = 512;
    options.prefill_chunk = 512;
    options.sequences     = kSequences;
    if (load.load_engram) {
        const auto table =
            hy4::engram_table_source(reader, artifact_path, model->config(), {}, false);
        options.engram_table       = table.layout;
        options.engram_format      = table.row_format;
        options.engram_step_tables = table.step_tables;
    }
    hy4::Executor executor(*model, device, options);
    executor.warm_up();
    const int failures = test::wide_decode_check(executor, kSequences, domain);
    const auto stats   = executor.expert_stats();
    std::cout << stats.cpu_experts << " experts on the CPU\n";
    std::cout << (failures == 0 ? "PASS" : "FAIL") << " Hy4-Flash wide decode\n";
    return failures == 0 ? 0 : 1;
}
