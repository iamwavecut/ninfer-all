// Muse Glimmer: a decode step of 9 to 16 rows on a real artifact (skipped without one), as
// tests/models/wide_decode_check.h checks it:
//   NINFER_MUSE_ARTIFACT  a .ninfer of the family
//   NINFER_TEST_KV        the full-attention blocks' --kv-dtype (F16 without it)
#include "core/device.h"
#include "models/muse_glimmer/executor.h"
#include "../real_test_env.h"
#include "../wide_decode_check.h"
#include "../shared_prompt_check.h"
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
    options.lookup_tokens = 127;
    options.kv_cache      = test::kv_from_env();
    models::muse_glimmer::Executor executor(*model, device, options);
    executor.warm_up();
    int failures = test::wide_decode_check(executor, kSequences, domain);

    // Keep a prefix past the first warp. Changing every rejected token must
    // change neither the prefix logits nor the step after the commit.
    const std::uint32_t slot = 0, keep = 99;
    const std::span<const std::uint32_t> row(&slot, 1);
    auto run = [&](const std::vector<std::int32_t>& tokens) {
        executor.reset(slot);
        executor.forward(slot, test::wide_tokens(101, 42), 1);
        executor.verify(row, tokens);
        auto logits = test::shared_logits(executor, keep);
        executor.commit(row, std::span(&keep, 1));
        if (executor.position(slot) != 101 + keep) { ++failures; }
        executor.decode(row, test::wide_tokens(1, 45));
        logits.push_back(test::shared_logits(executor, 1).front());
        return logits;
    };
    auto tokens = test::wide_tokens(128, 43);
    const auto reference = run(tokens);
    const auto suffix = test::wide_tokens(tokens.size() - keep, 44);
    std::copy(suffix.begin(), suffix.end(), tokens.begin() + keep);
    if (run(tokens) != reference) {
        std::cerr << "FAIL rejected lookup tokens changed committed logits\n";
        ++failures;
    }
    std::cout << (failures == 0 ? "PASS" : "FAIL") << " Muse Glimmer wide decode\n";
    return failures == 0 ? 0 : 1;
}
