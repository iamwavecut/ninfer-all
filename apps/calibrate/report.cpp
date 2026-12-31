#include "report.h"

#include "calibration/device_calibration.h"
#include "calibration/route_bands.h"
#include "submission.h"
#include "runtime/engine/device_profile.h"

#include <nlohmann/json.hpp>

#include <regex>
#include <stdexcept>

namespace ninfer::calibrate {

std::string report_body(const runtime::DeviceProfileEntry& measured,
                        const calibration::RouteEnvironment& env,
                        const calibration::CalibrationOptions& options, std::size_t memory_bytes,
                        std::string_view version) {
    using Json    = nlohmann::json;
    const auto& p = measured.profile;
    if (!measured.calibration || p.routes.empty()) {
        throw std::invalid_argument("There are no new route measurements to report");
    }
    const auto& c = *measured.calibration;
    // Keep an explicit list. Local cache entries contain a device UUID, free-form
    // provenance and possibly the user's build label. None belong in a submission.
    Json checks    = Json::object();
    Json routes    = Json::object();
    Json revisions = Json::object();
    Json dependencies = Json::object();
    for (const auto& [key, bands] : p.routes) {
        const auto& actual = calibration::defaults_for(options.report_references, key);
        const auto& defaults = actual.empty() ? calibration::defaults_for(options.defaults, key) : actual;
        for (const auto& band : calibration::resolve_bands(bands, defaults, nullptr)) {
            routes[key].push_back(Json::array({band.last, band.schedule}));
        }
        const auto& stamp = c.stamps.at(key);
        if (stamp.dependencies == 0) { throw std::invalid_argument("Unknown report route"); }
        dependencies[key] = stamp.dependencies;
        revisions[key] = stamp.revision;
        if (options.confirmations) {
            const auto it = options.confirmations->find(key);
            if (it != options.confirmations->end()) {
                const auto& s = it->second;
                checks[key] = Json::array({s.pairs, s.rejected, s.split, s.min_gain_bp,
                                           s.max_spread_bp});
            }
        }
    }
    const bool full = options.resumed.empty() && options.only.empty() && options.ternary && options.groupwise &&
                      options.nvfp4 && options.attention && options.linear_attention;
    // Build labels can be arbitrary environment strings. Recognize only the
    // release tag, git describe and commit forms used by our builds.
    static const std::regex release(R"([0-9]{4}-[0-9]{2}-[0-9]{2}(\.[0-9]{1,6})?)");
    static const std::regex build(
        R"((([0-9]{4}-[0-9]{2}-[0-9]{2}(\.[0-9]{1,6})?)(-[0-9]{1,9}-g[0-9a-f]{7,40})?|[0-9a-f]{7,40})(-dirty)?)");
    const auto& r = env.rates;
    if (!options.monitor || options.monitor->quality.checks < 3) {
        throw std::invalid_argument("Missing GPU stability checks");
    }
    const auto& q = options.monitor->quality;
    return Json{
        {"schema", report_schema},
        {"version", report_version},
        {"quality", Json::array({q.windows, q.checks, q.drift_bp})},
        {"dependencies", std::move(dependencies)},
        {"ninfer_version", std::regex_match(version.begin(), version.end(), release)
                               ? std::string(version)
                               : "untagged"},
        {"ninfer_build", std::regex_match(c.ninfer_build, build) ? c.ninfer_build : "unknown"},
        {"hardware_class", p.hardware_class},
        {"multiprocessors", p.multiprocessors},
        {"memory_bus_bits", p.memory_bus_bits},
        {"memory_mib", memory_bytes >> 20},
        {"power_limit_w", env.power_limit},
        {"cuda_driver", c.cuda_driver},
        {"cuda_runtime", c.cuda_runtime},
        {"route_catalog", c.route_catalog},
        {"rates",
         {{"simt", r.simt},
          {"half", r.half},
          {"mixed", r.mixed},
          {"bf16", r.bf16},
          {"int8", r.int8},
          {"fp8", r.fp8},
          {"d2d", r.d2d},
          {"spread", r.spread}}},
        {"full", full},
        {"repeat", options.repeat},
        {"margin", options.margin},
        {"revisions", std::move(revisions)},
        {"confirmations", std::move(checks)},
        {"routes", std::move(routes)}}
        .dump();
}

} // namespace ninfer::calibrate
