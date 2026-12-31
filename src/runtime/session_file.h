#pragma once

#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string_view>

namespace ninfer {

// Old slot files lack the complete adapter binding. Protect them even when a spill or
// shutdown save targets a path that changed since the last explicit operation.
inline void require_current_session_path(const std::filesystem::path& path) {
    if (path.empty() || !std::filesystem::exists(path)) { return; }
    std::ifstream input(path, std::ios::binary);
    char magic[8];
    if (!input || input.read(magic, sizeof(magic)).bad()) {
        throw std::runtime_error("cannot inspect the existing session file");
    }
    if (input.gcount() == sizeof(magic) && std::string_view(magic, sizeof(magic)) == "NINFSES1") {
        throw std::invalid_argument(
            "open this session with the previous release or use a different file for a new session");
    }
}

} // namespace ninfer
