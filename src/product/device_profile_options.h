#pragma once

#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>

namespace ninfer::product {

inline constexpr std::string_view kDeviceProfileHelp =
    "  --device-profile auto|startup|off|calibrate\n"
    "                                auto checks model routes at startup and tests\n"
    "                                observed products when idle (default)\n"
    "                                startup disables background measurements\n"
    "                                off uses compiled routes only\n"
    "                                calibrate runs the full catalog at startup\n"
    "  --device-profile-path FILE    profile file instead of the user cache\n";

template <class Read>
bool device_profile_option(std::string_view arg, Read&& value, std::string& mode,
                           std::filesystem::path& path) {
    if (arg == "--device-profile") {
        mode = value("--device-profile");
        if (mode != "auto" && mode != "startup" && mode != "off" && mode != "calibrate") {
            throw std::invalid_argument("--device-profile must be auto, startup, off or calibrate");
        }
        return true;
    }
    if (arg == "--device-profile-path") {
        path = value("--device-profile-path");
        if (path.empty()) { throw std::invalid_argument("--device-profile-path must not be empty"); }
        return true;
    }
    return false;
}

} // namespace ninfer::product
