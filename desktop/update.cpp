#include "update.h"
#include "process.h"
#include <fstream>
#include <set>
#include <regex>
#include <chrono>
#include <sstream>
#include <iomanip>

namespace desktop {
std::vector<std::pair<string, string>> archiveParts(const string& filename, const Args& hashes) {
    std::vector<std::pair<string, string>> parts;
    for (auto& [file, hash] : hashes) {
        std::ostringstream numbered;
        numbered << filename << "." << std::setw(3) << std::setfill('0') << parts.size() + 1;
        require(hash.size() == 64 && hash.find_first_not_of("0123456789abcdef") == string::npos &&
                    ((hashes.size() == 1 && file == filename) || file == numbered.str()),
                "Missing or invalid archive volume");
        parts.emplace_back(file, hash);
    }
    require(!parts.empty(), "Empty archive manifest");
    return parts;
}

void Replacement::place(const fs::path& staged, const fs::path& dest) {
    require(staged.parent_path() == stage && fs::exists(staged) && !fs::is_symlink(staged),
            "Invalid staging path");
    require(!fs::is_symlink(dest), "Cannot update a symlink");
    auto backup = stage / ("previous-" + std::to_string(entries.size()));
    require(!fs::exists(backup), "Backup already exists");
    entries.push_back({staged, dest, backup});
    if (fs::exists(dest)) fs::rename(dest, backup);
    fs::rename(staged, dest);
    entries.back().placed = true;
}

void Replacement::undo() {
    for (auto i = entries.rbegin(); i != entries.rend(); i++) {
        if (i->placed) fs::rename(i->dest, i->src);
        if (fs::exists(i->backup)) fs::rename(i->backup, i->dest);
    }
    entries.clear();
}

void Replacement::finish() {
    if (stage.empty()) return;
    require(utf8(stage.filename()).starts_with(".ninfer-stage-"), "Unexpected staging folder");
    fs::remove_all(stage);
}

void verify_package(const fs::path& dir) {
    std::set<fs::path> expected;
    for (const auto& item : fs::recursive_directory_iterator(dir)) {
        require(!item.is_symlink() && (item.is_directory() || item.is_regular_file()),
                "Unsupported package entry");
        if (item.is_regular_file()) expected.insert(item.path());
    }
    auto manifest = dir / "SHA256SUMS.txt";
    std::ifstream in(manifest);
    require(in.good() && expected.erase(manifest) && expected.contains(executable(dir)),
            "Missing package checksum manifest or executable");
    for (string line; std::getline(in, line);) {
        if (line.ends_with('\r')) line.pop_back();
        require(line.size() > 66 && line.substr(64, 2) == "  ", "Invalid runtime manifest");
        auto name = path(line.substr(66));
        require(!name.has_root_path() && expected.erase(dir / name) == 1, "Invalid runtime entry");
        file_io(1, dir / name, line.substr(0, 64));
    }
    require(in.eof() && expected.empty(), "Unlisted files in package. Choose a separate folder.");
}

string releaseTag(const string& version) {
    static const std::regex stamp(R"(\d{4}-\d\d-\d\d\.\d{1,8})");
    std::smatch current;
    return std::regex_search(version, current, stamp) ? current.str() : string{};
}

bool newerRelease(const string& version, const string& tag) {
    static const std::regex stamp(R"((\d{4}-\d\d-\d\d)\.(\d{1,8}))");
    std::smatch current, next;
    if (!std::regex_search(version, current, stamp) || !std::regex_match(tag, next, stamp))
        return false;
    return current[1].str() < next[1].str() ||
           (current[1].str() == next[1].str() && std::stoi(current[2]) < std::stoi(next[2]));
}

bool in_use(const Profile& profile, const fs::path& file) {
    if (!fs::exists(file)) return false;
    auto same = [&](const string& value) {
        std::error_code ec;
        return !value.empty() && fs::equivalent(path(value), file, ec);
    };
    if (same(profile.model)) return true;
    for (auto& [key, value] : profile.values) {
        if (key == "models-dir" || key == "models-preset" || key == "config") return true;
        for (auto& option : split(value, '\n')) {
            if (same(option)) return true;
            if (key == "graft" && same(option.substr(option.find('=') + 1))) return true;
            if (key.starts_with("lora") || key.starts_with("control-vector"))
                for (auto& item : split(option, ','))
                    if (same(key.ends_with("-scaled") ? item.substr(0, item.rfind(':')) : item))
                        return true;
        }
    }
    return false;
}
} // namespace desktop
