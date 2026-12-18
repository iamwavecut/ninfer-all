// Mistral 5 Nano: a decode step of 9 to 16 rows on a real artifact (skipped without one), as
// tests/models/wide_decode_check.h checks it:
//   NINFER_MISTRAL5_ARTIFACT  a .ninfer of the family
//   NINFER_MISTRAL5_EXPERTS   host or disk places the routed experts
#include "core/device.h"
#include "models/mistral5/executor.h"
#include "../real_test_env.h"
#include "../wide_decode_check.h"
#include "real_load.h"

#include <cstdlib>
#include <iostream>

int main() {
    using namespace ninfer;
    const char* artifact_path = std::getenv("NINFER_MISTRAL5_ARTIFACT");
    if (artifact_path == nullptr) {
        std::cout << "SKIP Mistral 5 wide decode: NINFER_MISTRAL5_ARTIFACT unset\n";
        return 77;
    }
    DeviceContext device(0);
    device.bind_to_current_thread();
    const artifact::Reader reader(artifact_path);
    auto model = test::load_mistral5(reader, artifact_path,
                                     test::experts_from_env("NINFER_MISTRAL5_EXPERTS"), device);
    const auto domain = std::int32_t(model->resources().public_token_count);
    constexpr std::uint32_t kSequences = 16;
    models::mistral5::Options options;
    options.max_context   = 512;
    options.prefill_chunk = 512;
    options.sequences     = kSequences;
    models::mistral5::Executor executor(*model, device, options);
    executor.warm_up();
    const int failures = test::wide_decode_check(executor, kSequences, domain);
    std::cout << (failures == 0 ? "PASS" : "FAIL") << " Mistral 5 wide decode\n";
    return failures == 0 ? 0 : 1;
}
