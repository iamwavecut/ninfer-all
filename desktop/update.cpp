#include "update.h"
#include "process.h"
#include <fstream>
#include <set>
#include <regex>
#include <chrono>
#include <sstream>
#include <iomanip>

namespace desktop {
std::vector<std::pair<string, string>> archiveParts(const string& filename,
                                                    const string& manifest) {
    std::istringstream input(manifest);
    std::vector<std::pair<string, string>> parts;
    string hash, file;
    while (input >> hash) {
        std::ostringstream numbered;
        numbered << filename << "." << std::setw(3) << std::setfill('0') << parts.size() + 1;
        require(
            (input >> file) && hash.size() == 64 &&
                hash.find_first_not_of("0123456789abcdef") == string::npos &&
                ((parts.empty() && file == filename) ||
                 (file == numbered.str() && (parts.empty() || parts.front().first != filename))),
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

Json parse_catalog(const string& body) {
    Json models = Json::array();

    struct Publication {
        string date, family;
        size_t sequence;
    };

    std::map<string, Publication> releases;
    std::set<string> names, keys;
    static const std::regex safe("[A-Za-z0-9][A-Za-z0-9_+.-]*"), hex("[0-9a-f]{64}");
    for (auto& line : split(body, '\n')) {
        if (line.ends_with('\r')) line.pop_back();
        if (line.starts_with("# published ")) {
            std::istringstream input(line.substr(12));
            string date, key, family;
            input >> date >> key;
            std::getline(input >> std::ws, family);
            static const std::regex iso(R"(\d{4}-\d\d-\d\d)");
            require(std::regex_match(date, iso) && !key.empty() && !family.empty(),
                    "Invalid model release");
            using namespace std::chrono;
            auto published = year{std::stoi(date.substr(0, 4))} / std::stoi(date.substr(5, 2)) /
                             std::stoi(date.substr(8, 2));
            require(
                published.ok() &&
                    releases.emplace(key, Publication{date, family, releases.size() + 1}).second,
                "Invalid or duplicate release: " + key);
            continue;
        }
        if (line.empty() || line[0] == '#') continue;
        auto f = split(line, '|');
        require(f.size() == 10, "Invalid model entry");
        auto repo = split(f[2], '/');
        require(repo.size() == 2 && std::regex_match(repo[0], safe) &&
                    std::regex_match(repo[1], safe) && std::regex_match(f[3], safe) &&
                    std::regex_match(f[4], safe) && f[4].ends_with(".ninfer") &&
                    std::regex_match(f[6], hex) && names.insert(f[4]).second &&
                    keys.insert(f[0]).second,
                "Invalid model metadata");
        require(!f[5].empty() && f[5].find_first_not_of("0123456789") == string::npos,
                "Invalid model size");
        Json item = f;
        item[5]   = std::stoull(f[5]);
        models.push_back(std::move(item));
    }
    require(!models.empty(), "Empty catalog");
    for (auto& entry : models) {
        if (auto it = releases.find(entry[0]); it != releases.end()) {
            require(entry[1] == "model", "Release without a base model");
            entry.push_back(it->second.date);
            entry.push_back(it->second.family);
            entry.push_back(it->second.sequence);
            releases.erase(it);
        }
        for (auto& key : split(entry[7], ','))
            require(key == "-" || keys.contains(key), "Missing model dependency");
    }
    require(releases.empty(), "Release for unknown model");
    return models;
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
