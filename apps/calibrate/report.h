#pragma once

#include <cstddef>
#include <string>
#include <string_view>

namespace ninfer::calibration {
struct CalibrationOptions;
struct RouteEnvironment;
} // namespace ninfer::calibration

namespace ninfer::runtime {
struct DeviceProfileEntry;
}

namespace ninfer::calibrate {

// Pass only the current measurement, before the merge with other runs.
std::string report_body(const runtime::DeviceProfileEntry& measured,
                        const calibration::RouteEnvironment& env,
                        const calibration::CalibrationOptions& options, std::size_t memory_bytes,
                        std::string_view version);
void submit_report(const std::string& body);

} // namespace ninfer::calibrate
