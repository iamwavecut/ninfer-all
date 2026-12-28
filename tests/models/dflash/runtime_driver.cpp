// Runs a schedule of masked-drafter runtime calls (models/dspine/runtime.h) over a DFlash or DSpark
// drafter (models/dflash/drafter.h) for runtime_check.py, which writes random BF16 weights, the
// schedule, and checks every proposal against the drafter's FP64 oracle:
//
//   ninfer_tests ninfer_dflash_runtime_driver --check-cuda     exit 77 without a device
//   ninfer_tests ninfer_dflash_runtime_driver SCHEDULE OUTPUT
//
// SCHEDULE holds the magic and version; the drafter's component config (its byte count, then the
// JSON text padded to whole words); the target's candidate domain; the runtime options; the
// target's token rows and head; the drafter's BF16 weights (context norm, final norm, feature
// projection [H, taps * H], with a Markov head its two tables [vocab, rank], then per layer the
// input and post-attention norms, the query and key norms, the query, key, value, output, gate, up
// and down matrices as the checkpoint stores them); then the features and calls of
// models/dspine/schedule.h.

#include "artifact/schema.h"
#include "core/device.h"
#include "models/dflash/config.h"
#include "models/dflash/drafter.h"
#include "models/dspine/schedule.h"

namespace {

using namespace ninfer;
using namespace ninfer::test::drafter_schedule;
namespace dflash = ninfer::models::dflash;

constexpr std::uint32_t kMagic   = 0x534c4644; // "DFLS"
constexpr std::uint32_t kVersion = 1;

int run(const char* schedule, const char* output_path) {
    Input in(schedule);
    if (in.word() != kMagic || in.word() != kVersion) {
        throw std::runtime_error("schedule: not a DFlash runtime schedule of this version");
    }
    const dflash::Config c     = dflash::parse_config(artifact::parse_json(in.text(), "schedule"));
    const std::uint32_t domain = in.word();
    dspine::RuntimeOptions options = read_options(in);
    const std::uint64_t h = c.hidden_size, vocab = c.vocab_size, taps = c.taps();

    DeviceContext device(0);
    Weights weights(in);
    const Weight table = weights.matrix(vocab, h);
    const Weight head  = weights.matrix(vocab, h);
    dflash::Operands p;
    p.context_norm       = weights.vector(h);
    p.final_norm         = weights.vector(h);
    p.feature_projection = weights.projection(h, taps * h);
    if (c.markov_rank != 0) {
        p.markov_embedding = weights.table(vocab, c.markov_rank);
        p.markov_output    = weights.table(vocab, c.markov_rank);
    }
    for (std::uint32_t l = 0; l < c.num_hidden_layers; ++l) {
        dflash::LayerOperands layer;
        layer.input_norm          = weights.vector(h);
        layer.post_attention_norm = weights.vector(h);
        layer.query_norm          = weights.vector(c.head_dim);
        layer.key_norm            = weights.vector(c.head_dim);
        layer.query               = weights.projection(c.query_width(), h);
        layer.key                 = weights.projection(c.key_width(), h);
        layer.value               = weights.projection(c.key_width(), h);
        layer.output              = weights.projection(h, c.query_width());
        layer.gate                = weights.projection(c.intermediate_size, h);
        layer.up                  = weights.projection(c.intermediate_size, h);
        layer.down                = weights.projection(h, c.intermediate_size);
        p.layers.push_back(std::move(layer));
    }
    const auto features = read_features(in, options.sequences, taps, h);
    dspine::Target target =
        make_target(table, head, c.num_target_layers, domain, DType::FP32, options);
    dspine::Runtime runtime(c, std::move(p), std::move(target), options);
    CUDA_CHECK(cudaStreamSynchronize(device.stream));
    const std::uint32_t calls =
        run_calls(in, runtime, features, taps, h, output_path, device.stream);
    std::cout << "ran " << calls << " DFlash runtime calls over rings of up to " << runtime.window()
              << " positions, " << runtime.device_bytes() << " device bytes\n";
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    const auto schedule = [&] { return run(argv[1], argv[2]); };
    return drafter_main(argc, argv, 2,
                        "ninfer_dflash_runtime_driver SCHEDULE OUTPUT "
                        "(tests/models/dflash/runtime_check.py writes them)",
                        schedule);
}
