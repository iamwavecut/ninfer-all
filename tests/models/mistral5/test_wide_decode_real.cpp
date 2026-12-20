// Mistral 5 Nano: a decode step of 9 to 16 rows on a real artifact (skipped without one), as
// tests/models/wide_decode_check.h checks it:
//   NINFER_MISTRAL5_ARTIFACT  a .ninfer of the family
//   NINFER_MISTRAL5_EXPERTS   host or disk places the routed experts
#include "core/device.h"
#include "models/mistral5/executor.h"
#include "../real_test_env.h"
#include "../wide_decode_check.h"
#include "real_load.h"

#include <array>
#include <cstdlib>
#include <vector>
#include <iostream>

namespace {

// Three live requests among sixteen slots. Reject a draft on either side of a request that
// accepts both tokens, then rewinds to a banned-word hold. Every next logit must match a
// decode that saw only the anchors, including when slot zero is not first.
auto continue_after_round(ninfer::models::mistral5::Executor& executor, bool speculate) {
    constexpr std::array slots{15U, 0U, 6U};
    for (auto slot : slots) {
        executor.reset(slot);
        executor.forward(slot, ninfer::test::wide_tokens(24, slot + 1), 1);
    }
    if (speculate) {
        executor.verify(slots, std::array{1001, 2001, 1002, 2002, 1003, 2003},
                        std::array{2U, 2U, 2U});
        executor.hold(0, 25);
        executor.commit(slots, std::array{1U, 2U, 1U});
        ninfer::test::wide_expect(executor.rewind(0, 1), "rewind to the middle of a round");
    } else {
        executor.decode(slots, std::array{1001, 1002, 1003});
    }
    executor.decode(slots, std::array{3001, 3002, 3003});
    const auto logits = executor.logits(3);
    std::vector<std::uint16_t> bits(std::size_t(logits.ne[0]) * slots.size());
    CUDA_CHECK(cudaStreamSynchronize(executor.head_stream()));
    CUDA_CHECK(cudaMemcpy(bits.data(), logits.data, bits.size() * sizeof(bits[0]),
                          cudaMemcpyDeviceToHost));
    return bits;
}

} // namespace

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
    options.lookup_tokens = 7;
    options.trail_rows    = 7;
    options.holds         = true;
    models::mistral5::Executor executor(*model, device, options);
    executor.warm_up();
    const auto anchors = continue_after_round(executor, false);
    test::wide_expect(continue_after_round(executor, true) == anchors,
                      "rejection and rewind preserve each sequence's state");
    const int failures = test::wide_decode_check(executor, kSequences, domain);
    std::cout << (failures == 0 ? "PASS" : "FAIL") << " Mistral 5 wide decode\n";
    return failures == 0 ? 0 : 1;
}
