#pragma once

#include "calibration/device_calibration.h"
#include "core/device_probe.h"

#include <filesystem>
#include <functional>
#include <string>

namespace ninfer::runtime {

// The caller binds the CUDA device and supplies only model-reachable work.
DeviceRates install_startup_profile(int device, std::string_view mode,
                                   const std::filesystem::path& path,
                                   calibration::StartupWork work, bool transfers,
                                   const std::function<void(bool, const std::string&)>& log);

} // namespace ninfer::runtime
