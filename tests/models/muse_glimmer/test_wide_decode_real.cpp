// Muse Glimmer: a decode step of 9 to 16 rows on a real artifact (skipped without one), as
// tests/models/wide_decode_check.h checks it:
//   NINFER_MUSE_ARTIFACT  a .ninfer of the family
//   NINFER_TEST_KV        the full-attention blocks' --kv-dtype (F16 without it)
#include "core/device.h"
#include "models/muse_glimmer/executor.h"
#include "../real_test_env.h"
#include "../wide_decode_check.h"
#include "real_load.h"

#include <cstdlib>
#include <iostream>

int main() {
    using namespace ninfer;
    const char* artifact_path = std::getenv("NINFER_MUSE_ARTIFACT");
    if (artifact_path == nullptr) {
        std::cout << "SKIP Muse Glimmer wide decode: NINFER_MUSE_ARTIFACT unset\n";
        return 77;
    }
    DeviceContext device(0);
    device.bind_to_current_thread();
    const artifact::Reader reader(artifact_path);
    auto model        = test::load_muse(reader, artifact_path, device);
    const auto domain = std::int32_t(model->resources().public_token_count);
    constexpr std::uint32_t kSequences = 16;
    models::muse_glimmer::ExecutorOptions options;
    options.max_context   = 512;
    options.prefill_chunk = 512;
    options.sequences     = kSequences;
    options.kv_cache      = test::kv_from_env();
    models::muse_glimmer::Executor executor(*model, device, options);
    executor.warm_up();
    const int failures = test::wide_decode_check(executor, kSequences, domain);
    std::cout << (failures == 0 ? "PASS" : "FAIL") << " Muse Glimmer wide decode\n";
    return failures == 0 ? 0 : 1;
}
