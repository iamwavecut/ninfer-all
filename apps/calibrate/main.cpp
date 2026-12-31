// Measure a full device profile or refresh the keys selected by --only.

#include "report.h"
#include "ninfer_build_id.h"

#include "calibration/device_calibration.h"
#include "calibration/route_catalog.h"
#include "core/device_launch.h"
#include "core/gpu_telemetry.h"
#include "core/io_priority.h"
#include "product/launch_config/launch_config.h"
#include "product/log_colour/log_colour.h"
#include "product/option_layers.h"
#include "runtime/engine/context_cache/context_cost.h"
#include "runtime/engine/device_profile.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#ifndef _WIN32
#include <unistd.h>
#endif

namespace {

constexpr char kDisclosure[] =
    "Optional report to the NInfer-all maintainer at https://ninfer-all.selit.ski/v1/ninfer/profiles\n"
    "for review and possible inclusion in built-in profiles. This run only.\n"
    "Sends GPU model, SM count, VRAM size, bus width, configured limit, GPU math and\n"
    "memory rates and their spread, CUDA driver and runtime versions, NInfer-all version and\n"
    "build, full or partial scope, repeats, margin, route catalog, measured bands,\n"
    "schedules, revisions, rate dependencies, stability window and check counts,\n"
    "maximum throughput drift, confirmation counts, rejections, disagreements, minimum\n"
    "gain and maximum spread. No personal data, GPU UUID, host name, paths or local\n"
    "files in the report. The service uses the network address for rate limits only.\n";

bool prompt_for_report() {
    if (!ninfer::product::log_colour::stderr_is_console()) { return false; }
#ifdef _WIN32
    DWORD mode = 0;
    if (!::GetConsoleMode(::GetStdHandle(STD_INPUT_HANDLE), &mode)) { return false; }
#else
    if (::isatty(STDIN_FILENO) != 1 || ::tcgetpgrp(STDIN_FILENO) != ::getpgrp()) { return false; }
#endif
    std::cerr << '\n' << kDisclosure << "Send this profile to the developer? [y/N] " << std::flush;
    std::string answer;
    if (!std::getline(std::cin, answer)) { return false; }
    return answer == "y" || answer == "Y" || answer == "yes" || answer == "Yes" || answer == "YES";
}

[[noreturn]] void usage(const char* program, int code) {
    std::fprintf(
        code == 0 ? stdout : stderr,
        "usage: %s [--config FILE] [--device N] [--out PATH] [--print|--print-report] [--report|--no-report] [--repeat N]\n"
        "          [--margin F] [--no-ternary] [--no-groupwise] [--no-nvfp4] [--no-attention]\n"
        "          [--no-linear-attention] [--only PREFIX] [--detail] [--quiet]\n"
        "  Times candidates against the built-in profile and saves only confirmed overrides\n"
        "  at PATH (default: $NINFER_DEVICE_PROFILES, else the user cache), stamped with\n"
        "  this build's route catalog. --only limits it to the route keys starting with\n"
        "  PREFIX (the stored entry keeps the other keys it measured before); --detail logs\n"
        "  GPU warmup, stability checks and candidates. --print writes the stored entry.\n"
        "  --config FILE reads a launch configuration (docs/cli.md#launch-configuration-files).\n"
        "  Each switch also takes its --no- form. A local retry can reuse completed groups.\n"
        "  --report and --print-report always start fresh. Reports exclude restored groups.\n"
        "  --repeat sets samples per block (default 11, minimum 3). Close comparisons\n"
        "  use three times as many samples per confirmation block. --margin sets the\n"
        "  required gain in both passes (default 0.03). Ties keep the built-in route.\n"
        "  --report sends after the local save. --no-report skips the question and upload.\n"
        "  --print-report writes this run's contribution JSON to stdout without asking or sending.\n"
        "  Do not combine it with --print or --report.\n"
        "  Otherwise only an interactive terminal asks. The default is no.\n"
        "  Only the command line can enable reporting.\n\n%s",
        program, kDisclosure);
    std::exit(code);
}

struct Arguments {
    int device = 0;
    std::filesystem::path out;
    bool print = false;
    bool print_report = false;
    std::optional<bool> report;
    bool quiet = false;
    ninfer::calibration::CalibrationOptions options;
};

// The arguments as one list. With `spans` it only splits them into options
// (ninfer::product::parse_layered).
Arguments parse_arguments(const std::vector<std::string>& arguments,
                          std::vector<ninfer::product::OptionSpan>* spans) {
    Arguments out;
    ninfer::product::OptionSpanRecorder recorder(spans);
    for (std::size_t index = 0; index < arguments.size(); ++index) {
        recorder.begin(index);
        const std::string_view arg(arguments[index]);
        const auto value = [&]() -> const char* {
            if (index + 1 >= arguments.size()) {
                throw std::invalid_argument(std::string(arg) + " needs a value");
            }
            return arguments[++index].c_str();
        };
        const auto flag = [&](std::string_view name, bool& field) {
            return ninfer::product::switch_option(arg, name, [&](bool on) { field = on; });
        };
        if (arg == "--device") {
            out.device = std::atoi(value());
        } else if (arg == "--out") {
            out.out = value();
        } else if (flag("print", out.print) || flag("print-report", out.print_report) ||
                   ninfer::product::switch_option(arg, "report", [&](bool on) { out.report = on; }) ||
                   flag("ternary", out.options.ternary) ||
                   flag("groupwise", out.options.groupwise) || flag("nvfp4", out.options.nvfp4) ||
                   flag("attention", out.options.attention) ||
                   flag("linear-attention", out.options.linear_attention) ||
                   flag("detail", out.options.detail) || flag("quiet", out.quiet)) {
        } else if (arg == "--repeat") {
            out.options.repeat = std::max(3, std::atoi(value()));
        } else if (arg == "--margin") {
            out.options.margin = std::atof(value());
            if (!(out.options.margin >= 0 && out.options.margin < 1)) {
                throw std::invalid_argument("--margin must be in [0, 1)");
            }
        } else if (arg == "--only") {
            out.options.only = value();
        } else {
            throw std::invalid_argument("unknown argument: " + std::string(arg));
        }
    }
    recorder.finish(arguments.size());
    return out;
}

} // namespace

int main(int argc, char** argv) {
    (void)ninfer::disable_power_throttling();
    Arguments arguments;
    try {
        const ninfer::product::CommandLine command_line = ninfer::product::read_command_line(
            argc, argv, ninfer::product::PositionalArtifact::None);
        if (command_line.help) { usage(argv[0], 0); }
        for (std::size_t i = 0; i + 1 < command_line.layers.size(); ++i) {
            const auto& layer = command_line.layers[i].arguments;
            if (std::ranges::find(layer, "--report") != layer.end()) {
                throw std::invalid_argument("Use --report on the command line, outside --config");
            }
        }
        arguments = ninfer::product::parse_layered(command_line.layer_arguments(), {},
                                                   parse_arguments);
        if (arguments.print_report && (arguments.print || arguments.report.value_or(false))) {
            throw std::invalid_argument("Do not combine --print-report with --print or --report");
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "ninfer-calibrate: %s\n", error.what());
        usage(argv[0], 2);
    }
    const int device                                = arguments.device;
    const std::filesystem::path& out                = arguments.out;
    const bool print                                = arguments.print;
    ninfer::calibration::CalibrationOptions& options = arguments.options;
    try {
        CUDA_CHECK(cudaSetDevice(device));
        cudaDeviceProp properties{};
        CUDA_CHECK(cudaGetDeviceProperties(&properties, device));
        if (!arguments.quiet) {
            options.log = [](const std::string& line) { std::fprintf(stderr, "%s\n", line.c_str()); };
        }
        ninfer::ops::DeviceRouteProfile references;
        ninfer::calibration::Confirmations confirmations;
        if (arguments.print_report || arguments.report.value_or(true)) {
            options.confirmations = &confirmations;
            options.report_references = &references;
        }
        ninfer::calibration::CalibrationMonitor monitor(device, options.log, options.detail);
        monitor.begin();
        options.monitor = &monitor;
        const auto tier = ninfer::ops::device_tier(device);
        const auto env = ninfer::calibration::route_environment(
            tier, monitor.baseline, monitor.power_limit);
        const std::filesystem::path path =
            out.empty() ? ninfer::runtime::default_device_profile_path() : out;
        const auto hardware = ninfer::runtime::context_cost_hardware_class(
            properties.name, properties.major, properties.minor);
        const auto catalog = ninfer::calibration::calibration_route_catalog_digest(
            tier, properties.major * 10 + properties.minor);
        const auto defaults = ninfer::runtime::compiled_device_route_profile(
            hardware, properties.multiProcessorCount, properties.memoryBusWidth);
        options.defaults = defaults ? &*defaults : nullptr;
        ninfer::runtime::CalibrationCheckpoint progress;
        progress.prepare(path, env, catalog, hardware, properties.multiProcessorCount,
                         properties.memoryBusWidth, options,
                         arguments.print_report || arguments.report.value_or(false));
        auto routes = ninfer::calibration::calibrate_device_routes(options);
        if (!arguments.quiet) {
            const auto& q = monitor.quality;
            std::fprintf(stderr, "GPU stability: %d windows, %d checks, maximum drift %.2f%%\n",
                         q.windows, q.checks, q.drift_bp / 100.0);
        }
        ninfer::runtime::DeviceProfileEntry entry =
            ninfer::runtime::calibrated_device_profile_entry(std::move(routes), catalog, env);
        entry.profile.hardware_class = hardware;
        entry.profile.origin = std::string("ninfer-calibrate on ") + properties.name;
        const ninfer::runtime::DeviceProfileEntry stored =
            ninfer::runtime::upsert_device_route_profile_atomic(path, progress.combine(entry), env);
        progress.finish();
        std::fprintf(
            stderr,
            "local profile: %zu override keys for %s (%d SMs, %d-bit memory bus, route catalog %s) in "
            "%s\n",
            stored.profile.routes.size(), stored.profile.hardware_class.c_str(),
            stored.profile.multiprocessors, stored.profile.memory_bus_bits,
            stored.calibration->route_catalog.c_str(), path.string().c_str());
        if (print) {
            std::fputs(ninfer::runtime::serialize_device_route_profiles({stored}).c_str(), stdout);
        }
        if (arguments.print_report ||
            (arguments.report ? *arguments.report : (!entry.profile.routes.empty() && monitor.quality.checks >= 3 && prompt_for_report()))) {
            try {
                const auto body = ninfer::calibrate::report_body(
                    entry, env, options, properties.totalGlobalMem, NINFER_VERSION);
                if (arguments.print_report) {
                    if (std::fwrite(body.data(), 1, body.size(), stdout) != body.size() ||
                        std::fflush(stdout) != 0) {
                        throw std::runtime_error("Cannot write the report");
                    }
                    return 0;
                }
                ninfer::calibrate::submit_report(body);
                std::fprintf(stderr, "ninfer-all.selit.ski accepted %zu measured keys.\n",
                             entry.profile.routes.size());
            } catch (const std::exception& error) {
                std::fprintf(stderr, "Profile saved locally. Report failed: %s\n", error.what());
                return 3;
            }
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "ninfer-calibrate: %s\n", error.what());
        return 1;
    }
    return 0;
}
