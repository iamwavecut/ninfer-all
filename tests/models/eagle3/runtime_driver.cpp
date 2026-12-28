// Runs a schedule of drafter runtime calls (models/dspine/runtime.h) over an EAGLE-3 drafter
// (models/eagle3/drafter.h) for runtime_check.py, which writes random weights and the schedule and
// checks every proposal against the drafter's FP64 oracle:
//
//   ninfer_tests ninfer_eagle3_runtime_driver --check-cuda     exit 77 without a device
//   ninfer_tests ninfer_eagle3_runtime_driver SCHEDULE OUTPUT
//
// SCHEDULE holds the magic and version; the drafter's component config (its byte count, then the
// JSON text padded to whole words); the target's candidate domain; the runtime options and the
// floor that ends a proposal (FP32); the target's token rows and head; the drafter's weights: FP32
// tap norms [taps, H], fusion [layers + 1, taps, H], context norms [layers + 1, H], target gate,
// draft gate, draft norm and step bias [H]; BF16 final norm, then per layer the input and
// post-attention norms, the query, key and context key norms, the query, key, value, output,
// context key, context value, gate, up and down matrices; then the features and calls of
// models/dspine/schedule.h.

#include "artifact/schema.h"
#include "core/device.h"
#include "models/dspine/schedule.h"
#include "models/eagle3/config.h"
#include "models/eagle3/drafter.h"

#include <bit>
#include <initializer_list>

namespace {

using namespace ninfer;
using namespace ninfer::test::drafter_schedule;
namespace eagle3 = ninfer::models::eagle3;

constexpr std::uint32_t kMagic   = 0x334c4745; // "EGL3"
constexpr std::uint32_t kVersion = 1;

int run(const char* schedule, const char* output_path) {
    Input in(schedule);
    if (in.word() != kMagic || in.word() != kVersion) {
        throw std::runtime_error("schedule: not an EAGLE-3 runtime schedule of this version");
    }
    const eagle3::Config c     = eagle3::parse_config(artifact::parse_json(in.text(), "schedule"));
    const std::uint32_t domain = in.word();
    dspine::RuntimeOptions options = read_options(in);
    options.draft_min_p            = std::bit_cast<float>(in.word());
    const std::uint64_t h = c.hidden_size, vocab = c.vocab_size, taps = c.taps(), d = c.head_dim;
    const std::uint64_t q = c.query_width(), kv = c.key_width(), inner = c.intermediate_size;
    const std::uint64_t rows = c.num_hidden_layers + 1;

    DeviceContext device(0);
    Weights weights(in);
    const Weight table = weights.matrix(vocab, h);
    const Weight head  = weights.matrix(vocab, h);
    eagle3::Operands p;
    p.tap_norms     = weights.values({h, taps});
    p.fusion        = weights.values({h, taps, rows});
    p.context_norms = weights.values({h, rows});
    p.target_gate   = weights.values({h});
    p.draft_gate    = weights.values({h});
    p.draft_norm    = weights.values({h});
    p.step_bias     = weights.values({h});
    p.final_norm    = weights.vector(h);
    for (std::uint32_t l = 0; l < c.num_hidden_layers; ++l) {
        eagle3::LayerOperands layer;
        layer.input_norm          = weights.vector(h);
        layer.post_attention_norm = weights.vector(h);
        layer.query_norm          = weights.vector(d);
        layer.key_norm            = weights.vector(d);
        layer.context_key_norm    = weights.vector(d);
        layer.query               = weights.projection(q, h);
        layer.key                 = weights.projection(kv, h);
        layer.value               = weights.projection(kv, h);
        layer.output              = weights.projection(h, q);
        layer.context_key         = weights.projection(kv, h);
        layer.context_value       = weights.projection(kv, h);
        layer.gate                = weights.projection(inner, h);
        layer.up                  = weights.projection(inner, h);
        layer.down                = weights.projection(h, inner);
        p.layers.push_back(std::move(layer));
    }
    const auto features = read_features(in, options.sequences, taps, h);
    dspine::Target target =
        make_target(table, head, c.num_target_layers, domain, DType::FP32, options);
    dspine::Runtime runtime(c, std::move(p), std::move(target), options);
    CUDA_CHECK(cudaStreamSynchronize(device.stream));
    const std::uint32_t calls =
        run_calls(in, runtime, features, taps, h, output_path, device.stream);
    std::cout << "ran " << calls << " EAGLE-3 runtime calls over rings of up to "
              << runtime.window() << " positions, " << runtime.device_bytes() << " device bytes\n";
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    const auto schedule = [&] { return run(argv[1], argv[2]); };
    return drafter_main(argc, argv, 2,
                        "ninfer_eagle3_runtime_driver SCHEDULE OUTPUT "
                        "(tests/models/eagle3/runtime_check.py writes them)",
                        schedule);
}
