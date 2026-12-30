#include "process.h"
#include <algorithm>
#include <chrono>

namespace desktop {
namespace {
extern "C" uint32_t desktop_report_post(const char*, const char*, const char*, const char*, char*);

// Only the compact contribution from --print-report may enter the review.
// The stored profile, merged routes, logs and --print output are different data.
bool valid(const Json& j) {
    if (!j.is_object() || j.size() != 21 || j.at("schema") != ninfer::calibrate::report_schema ||
        j.at("version") != ninfer::calibrate::report_version || !j.at("full").is_boolean())
        return false;
    for (auto key : {"ninfer_version", "ninfer_build", "hardware_class", "route_catalog"})
        if (!j.at(key).is_string()) return false;
    for (auto key : {"multiprocessors", "memory_bus_bits", "memory_mib", "cuda_driver",
                     "cuda_runtime", "repeat"})
        if (!j.at(key).is_number_unsigned()) return false;
    if (!j.at("margin").is_number() || !j.at("power_limit_w").is_number()) return false;
    auto integers = [](const Json& list, size_t count) {
        return list.is_array() && list.size() == count &&
               std::all_of(list.begin(), list.end(),
                           [](const auto& n) { return n.is_number_integer(); });
    };
    auto& rates = j.at("rates");
    if (!integers(j.at("quality"), 3) || !rates.is_object() || rates.size() != 8) return false;
    for (auto key : {"simt", "half", "mixed", "bf16", "int8", "fp8", "d2d", "spread"})
        if (!rates.at(key).is_number()) return false;
    auto& routes       = j.at("routes");
    auto& checks       = j.at("confirmations");
    auto& dependencies = j.at("dependencies");
    auto& revisions    = j.at("revisions");
    if (!routes.is_object() || routes.empty() || !checks.is_object() ||
        revisions.size() != routes.size() || dependencies.size() != routes.size())
        return false;
    for (const auto& [key, bands] : routes.items()) {
        if (!revisions.at(key).is_string() || !dependencies.at(key).is_number_unsigned() ||
            !bands.is_array() || bands.empty())
            return false;
        for (const auto& band : bands)
            if (!band.is_array() || band.size() != 2 || !band[0].is_number_integer() ||
                !band[1].is_string())
                return false;
    }
    for (const auto& [key, values] : checks.items())
        if (!routes.contains(key) || !integers(values, 5)) return false;
    return true;
}
} // namespace

void CalibrationReport::prepare(string data) {
    discard();
    try {
        const auto j = Json::parse(data);
        if (!valid(j) || j.dump() != data) return;
        memory = j.at("memory_mib").get<uint64_t>();
        routes = j.at("routes").size();
        body   = std::move(data);
    } catch (const Json::exception&) {
        // A truncated or unknown payload is never available to send.
    }
}

void CalibrationReport::discard() {
    checkInput(!busy(), "Сначала завершите работу с текущим отчётом.");
    failure.reset();
    accepted = false;
    body.clear();
    routes = memory = 0;
}

string CalibrationReport::destination() {
    return string("https://") + ninfer::calibrate::report_host + ninfer::calibrate::report_path;
}

ninfer::calibrate::ReportResponse CalibrationReport::post(const string& url, const string& digest,
                                                          const string& proof, const string& body) {
    char reply[4097] = {};
    auto code =
        desktop_report_post(url.c_str(), digest.c_str(), proof.c_str(), body.c_str(), reply);
    if (code < 100 || code >= 400) throw TransferError(code, "Report submission failed");
    return {int(code), reply};
}

void CalibrationReport::send() {
    checkInput(available() && !busy(), "Отчёт ещё не готов");
    failure.reset();
    upload = std::async(std::launch::async, [data = body, transport = transport] {
        ninfer::calibrate::deliver_report(
            data, digestText(data),
            [&](const string& path, const string& digest, const string& proof,
                const string& payload) {
                return transport(string("https://") + ninfer::calibrate::report_host + path, digest,
                                 proof, payload);
            });
    });
}

bool CalibrationReport::poll() {
    if (!busy() || upload.wait_for(std::chrono::seconds(0)) != std::future_status::ready)
        return false;
    try {
        upload.get();
        discard();
        accepted = true;
    } catch (const std::exception& e) {
        failure = TransferError::capture(e, TransferError::Response);
    }
    return true;
}
} // namespace desktop
