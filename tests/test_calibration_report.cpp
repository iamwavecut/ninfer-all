#include "report.h"

#include "calibration/device_calibration.h"
#include "runtime/engine/device_profile.h"

#include <nlohmann/json.hpp>

#include <iostream>
#include <stdexcept>

int main() {
    using namespace ninfer;
    calibration::CalibrationMonitor monitor;
    DeviceRates hot{};
    hot.simt = 70;
    hot.int8 = 625;
    hot.d2d = 456;
    DeviceRates cold = hot;
    cold.int8 = 390;
    int passes = 0;
    const auto stable = calibration::converged_probe([&] { return ++passes == 1 ? cold : hot; },
                                                     monitor.quality);
    if (passes != 4 || stable.int8 != 625) { return 1; }
    for (int i = 0; i < 3; ++i) { monitor.observe(stable, {}); }
    auto fails = [](auto fn) {
        try {
            fn();
        } catch (const std::runtime_error&) { return true; }
        return false;
    };
    GpuReading thermal{};
    thermal.clock_events = 0x40;
    GpuReading capped{};
    capped.power_limit_watts = 100;
    if (!fails([&] { monitor.observe(cold, {}); }) ||
        !fails([&] { monitor.observe(hot, thermal); }) ||
        !fails([&] { monitor.observe(hot, capped); }) ||
        !fails([&] {
            calibration::ProbeQuality q;
            calibration::converged_probe([&] { return ++passes % 2 ? cold : hot; }, q);
        })) {
        return 1;
    }
    runtime::DeviceProfileEntry entry;
    auto& p = entry.profile;
    p.hardware_class = "nvidia-test-sm86";
    p.multiprocessors = 82;
    p.memory_bus_bits = 384;
    p.origin = "/private/file";
    p.routes["attn_pv_f16/decode"] = {{1, ""}, {4, "on"}};
    auto& meta = entry.calibration.emplace();
    meta.uuid = "private-uuid";
    meta.date = "private-time";
    meta.ninfer_build = "2026-12-29.2-19-g4a3bfa7e55";
    meta.cuda_driver = 13050;
    meta.cuda_runtime = 13040;
    meta.route_catalog = "0123456789abcdef";
    meta.stamps["attn_pv_f16/decode"].revision = "1/2/abc";
    meta.stamps["attn_pv_f16/decode"].dependencies = 13;
    meta.stamps["private-old-key"].revision = "old";
    calibration::RouteEnvironment env;
    env.power_limit = 300;
    env.rates.h2d = 777777;
    env.rates.half = 420;
    calibration::CalibrationOptions options;
    options.monitor = &monitor;
    options.only = "private-filter";
    calibration::Confirmations checks = {{"attn_pv_f16/decode", {3, 1, 2, -4, 201}},
                                         {"private-old-key", {2, 0, 0, 101, 42}}};
    options.confirmations = &checks;
    auto body = [&](std::string_view version) {
        return calibrate::report_body(entry, env, options, 22ULL << 30, version);
    };
    const auto text = body("2026-12-29.2");
    const auto j = nlohmann::json::parse(text);
    if (text.find("private") != std::string::npos || text.find("777777") != std::string::npos ||
        j.at("confirmations").at("attn_pv_f16/decode") != nlohmann::json::array({3, 1, 2, -4, 201}) ||
        j.at("version") != 2 || j.at("quality") != nlohmann::json::array({4, 3, 0}) ||
        j.at("dependencies").at("attn_pv_f16/decode") != 13 ||
        j.at("full") != false || j.at("memory_mib") != 22528 || j.at("rates").at("half") != 420 ||
        j.at("revisions").size() != 1 || j.at("ninfer_build") != meta.ninfer_build ||
        j.at("ninfer_version") != "2026-12-29.2" ||
        j.at("routes").at("attn_pv_f16/decode").at(1).at(1) != "on") {
        std::cerr << "unexpected contribution or disclosure\n";
        return 1;
    }
    options.only.clear();
    meta.ninfer_build = "private-user";
    const auto clean = body("private-version");
    if (clean.find("private") != std::string::npos ||
        nlohmann::json::parse(clean).at("full") != true) {
        return 1;
    }
    p.routes.clear();
    try {
        (void)body("untagged");
    } catch (const std::invalid_argument&) {
        return 0;
    }
    return 1;
}
