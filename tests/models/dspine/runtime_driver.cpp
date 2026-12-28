// Runs a schedule of DSpine runtime calls (models/dspine/runtime.h) for runtime_check.py, which
// converts a small random DSpine checkpoint, writes the schedule and checks every proposal against
// the drafter's FP64 oracle:
//
//   ninfer_tests ninfer_dspine_runtime_driver --check-cuda             exit 77 without a device
//   ninfer_tests ninfer_dspine_runtime_driver ARTIFACT SCHEDULE OUTPUT
//
// SCHEDULE holds the magic and version, the target's hidden width, vocabulary, layer count,
// candidate domain and the drafter's taps, the runtime options, the target's token rows and head,
// then the features and calls of schedule.h.

#include "core/device.h"
#include "models/dspine/model.h"
#include "models/dspine/schedule.h"

namespace {

using namespace ninfer;
using namespace ninfer::test::drafter_schedule;

constexpr std::uint32_t kMagic   = 0x4e505344; // "DSPN"
constexpr std::uint32_t kVersion = 1;

int run(const char* artifact, const char* schedule, const char* output_path) {
    Input in(schedule);
    if (in.word() != kMagic || in.word() != kVersion) {
        throw std::runtime_error("schedule: not a DSpine runtime schedule of this version");
    }
    const std::uint32_t hidden = in.word(), vocab = in.word(), layers = in.word();
    const std::uint32_t domain = in.word(), taps = in.word();
    dspine::RuntimeOptions options = read_options(in);
    DeviceContext device(0);
    Weights weights(in);
    const Weight table  = weights.matrix(vocab, hidden);
    const Weight head   = weights.matrix(vocab, hidden);
    const auto features = read_features(in, options.sequences, taps, hidden);

    const auto model        = dspine::load_model(artifact, device);
    const dspine::Config& c = model->config();
    if (c.hidden_size != hidden || c.vocab_size != vocab || c.taps() != taps ||
        c.num_target_layers != layers) {
        throw std::runtime_error("schedule: the artifact's geometry differs from the schedule's");
    }
    dspine::Target target = make_target(table, head, layers, domain, DType::BF16, options);
    dspine::Runtime runtime(*model, std::move(target), options);
    runtime.prepare(device.stream);
    CUDA_CHECK(cudaStreamSynchronize(device.stream));
    const std::uint32_t calls =
        run_calls(in, runtime, features, taps, hidden, output_path, device.stream);
    std::cout << "ran " << calls << " DSpine runtime calls over a " << runtime.window()
              << "-position ring, " << runtime.device_bytes() << " device bytes\n";
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    const auto schedule = [&] { return run(argv[1], argv[2], argv[3]); };
    return drafter_main(argc, argv, 3,
                        "ninfer_dspine_runtime_driver ARTIFACT SCHEDULE OUTPUT "
                        "(tests/models/dspine/runtime_check.py writes them)",
                        schedule);
}
