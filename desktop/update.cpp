#include "update.h"
#include "process.h"
#include <fstream>
#include <set>
#include <regex>
#include <chrono>
#include <sstream>
#include <iomanip>
#ifdef _WIN32
#    include <windows.h>
#else
#    include <cerrno>
#    include <sys/file.h>
#    include <sys/stat.h>
#    include <unistd.h>
#endif

namespace desktop {
std::vector<std::pair<string, string>> archiveParts(const string& filename, const Args& hashes) {
    std::vector<std::pair<string, string>> parts;
    for (auto& [file, hash] : hashes) {
        std::ostringstream numbered;
        numbered << filename << "." << std::setw(3) << std::setfill('0') << parts.size() + 1;
        if (hash.size() != 64 || hash.find_first_not_of("0123456789abcdef") != string::npos ||
            !((hashes.size() == 1 && file == filename) || file == numbered.str()))
            throw TransferError(TransferError::Metadata, "Missing or invalid archive volume");
        parts.emplace_back(file, hash);
    }
    if (parts.empty()) throw TransferError(TransferError::Metadata, "Empty archive manifest");
    return parts;
}

DataLock::DataLock(const fs::path& root) try {
    fs::create_directories(root);
    // A writable SDL file on Windows denies sharing. On Unix lock the open file
    // description. The child inherits it as its empty stdin at process creation.
    auto file = root / "desktop.lock";
    if (fs::is_symlink(file)) throw StartupError(StartupError::Folder);
    stream = SDL_IOFromFile(utf8(file).c_str(), "a+b");
    if (!stream) {
#ifdef _WIN32
        // SDL reports a string. Check sharing separately without creating a file.
        auto handle = CreateFileW(file.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr,
                                  OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (handle != INVALID_HANDLE_VALUE)
            CloseHandle(handle);
        else if (GetLastError() == ERROR_SHARING_VIOLATION)
            throw StartupError(StartupError::Locked);
#endif
        throw StartupError(StartupError::Folder);
    }
#ifndef _WIN32
    auto fd = int(SDL_GetNumberProperty(SDL_GetIOProperties(stream),
                                        SDL_PROP_IOSTREAM_FILE_DESCRIPTOR_NUMBER, -1));
    if (fd < 0 || flock(fd, LOCK_EX | LOCK_NB) != 0) {
        bool busy = fd >= 0 && (errno == EWOULDBLOCK || errno == EAGAIN);
        SDL_CloseIO(stream);
        throw StartupError(busy ? StartupError::Locked : StartupError::Folder);
    }
#endif
} catch (const fs::filesystem_error&) { throw StartupError(StartupError::Folder); }

DataLock::~DataLock() { SDL_CloseIO(stream); }

namespace {
// A rename preserves the file ID. Refuse to overwrite a file the user put at a
// recorded path while the application was down, even if its name and size match.
string identity(const fs::path& file) {
    auto kind = fs::symlink_status(file);
    if (!fs::exists(kind)) return {};
    require(fs::is_regular_file(kind) || fs::is_directory(kind),
            "Unexpected update path: " + utf8(file));
    std::ostringstream key;
#ifdef _WIN32
    auto handle = CreateFileW(
        file.c_str(), FILE_READ_ATTRIBUTES, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        nullptr, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
    require(handle != INVALID_HANDLE_VALUE, "Cannot identify " + utf8(file));
    BY_HANDLE_FILE_INFORMATION info{};
    auto ok = GetFileInformationByHandle(handle, &info);
    CloseHandle(handle);
    require(ok && !(info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT),
            "Unexpected update path: " + utf8(file));
    key << info.dwVolumeSerialNumber << "/" << info.nFileIndexHigh << "/" << info.nFileIndexLow;
#else
    struct stat info{};
    require(lstat(file.c_str(), &info) == 0, "Cannot identify " + utf8(file));
    key << info.st_dev << "/" << info.st_ino;
#endif
    if (fs::is_regular_file(kind))
        key << "/" << fs::file_size(file) << "/"
            << int64_t(fs::last_write_time(file).time_since_epoch().count());
    return key.str();
}

// Also track the contents of a runtime directory. A foreign file added to a
// backup does not change the directory ID, and must never be deleted with it.
Args inventory(const fs::path& file) {
    auto root = identity(file);
    if (root.empty()) return {};
    Args tree{{".", root}};
    if (fs::is_directory(file))
        for (auto& child : fs::recursive_directory_iterator(file))
            tree.emplace(utf8(child.path().lexically_relative(file)), identity(child.path()));
    return tree;
}

void discardKnown(const fs::path& file, const Args& expected) {
    auto tree = inventory(file);
    // A previous cleanup attempt may have removed some children already.
    for (auto& [key, id] : tree)
        require(expected.contains(key) && expected.at(key) == id,
                "Staged file changed: " + utf8(file) + " / " + key);
    for (auto it = tree.rbegin(); it != tree.rend(); ++it) {
        if (it->first == ".") continue;
        auto child = file / path(it->first);
        require(identity(child) == it->second, "Staged file changed: " + utf8(child));
        fs::remove(child);
    }
    if (!tree.empty()) fs::remove(file);
}

fs::path stagePath(const Json& record) {
    auto stage = path(record.at("stage"));
    if (stage.empty()) {
        require(record.at("files").empty(), "Missing staging directory");
    } else {
        require(stage.is_absolute() && utf8(stage.filename()).starts_with(".ninfer-stage-") &&
                    !record.at("id").get<string>().empty(),
                "Invalid staging directory");
    }
    return stage;
}

struct Entry {
    fs::path src, dest, backup;
    Args before, after;
};

std::vector<Entry> entries(const Json& record) {
    auto stage = stagePath(record);
    std::vector<Entry> result;
    for (auto& row : record.at("files")) {
        auto src = path(row.at("src")), dest = path(row.at("dest"));
        require(!stage.empty() && src.parent_path() == stage && src.has_filename() &&
                    src.filename() != "." && src.filename() != ".." && dest.is_absolute() &&
                    row.at("after").contains("."),
                "Invalid replacement entry");
        result.push_back({src, dest, stage / ("previous-" + std::to_string(result.size())),
                          row.at("before"), row.at("after")});
    }
    return result;
}

void checkStage(const Json& record) {
    auto stage = stagePath(record);
    require(stage.empty() || identity(stage) == record.at("id").get<string>(),
            "Staging directory changed: " + utf8(stage));
}

} // namespace

void Replacement::retire() {
    // Deletion can fail (e.g. a Windows scanner still holds the old file).
    // The durable cleanup record makes that failure retryable, never a rollback.
    try {
        Replacement::cleanup(state);
    } catch (const std::exception& e) { SDL_Log("%s", e.what()); }
}

void Replacement::cleanup(State& state) {
    auto& record = state.replacement;
    if (record.is_null()) return;
    require(record.at("phase") == "cleanup", "An unfinished update needs recovery");
    auto stage = stagePath(record);
    if (!stage.empty() && !identity(stage).empty()) {
        checkStage(record);
        for (auto& file : entries(record)) {
            discardKnown(file.src, file.after);
            discardKnown(file.backup, file.before);
        }
        fs::remove(stage);
    }
    State next       = state;
    next.replacement = nullptr;
    next.save();
    state.replacement = nullptr;
}

void Replacement::prepare(const fs::path& stage, const std::vector<Move>& moves) {
    cleanup(state);
    require(stage.empty() == moves.empty(), "Missing update files");
    Json plan = {{"phase", "applying"},
                 {"stage", utf8(stage)},
                 {"id", stage.empty() ? "" : identity(stage)},
                 {"server", utf8(state.server)},
                 {"files", Json::array()}};
    checkStage(plan);
    std::set<fs::path> paths;
    for (auto& [src, dest] : moves) {
        auto backup = stage / ("previous-" + std::to_string(plan["files"].size()));
        require(src.parent_path() == stage && dest.is_absolute() && dest.has_filename() &&
                    paths.insert(src).second && paths.insert(dest).second &&
                    paths.insert(backup).second && identity(backup).empty(),
                "Invalid replacement paths");
        auto after = inventory(src);
        require(!after.empty(), "Missing update file: " + utf8(src));
        plan["files"].push_back({{"src", utf8(src)},
                                 {"dest", utf8(dest)},
                                 {"before", inventory(dest)},
                                 {"after", after}});
    }
    State next       = state;
    next.replacement = std::move(plan);
    next.save();
    state.replacement = std::move(next.replacement);
}

void Replacement::apply() {
    checkStage(state.replacement);
    for (auto& file : entries(state.replacement)) {
        require(inventory(file.src) == file.after && inventory(file.dest) == file.before &&
                    identity(file.backup).empty(),
                "Update files changed: " + utf8(file.dest));
        if (!file.before.empty()) fs::rename(file.dest, file.backup);
        fs::rename(file.src, file.dest);
    }
}

void Replacement::finalize(bool accept) {
    State next = state;
    if (accept) {
        for (auto& [name, digest] : verified) next.digests[name] = digest;
    } else {
        next.server = path(next.replacement.at("server"));
    }
    next.replacement["phase"] = "cleanup";
    next.save();
    state = std::move(next);
}

void Replacement::commit() {
    checkStage(state.replacement);
    for (auto& file : entries(state.replacement))
        require(inventory(file.dest) == file.after && inventory(file.backup) == file.before,
                "Update files changed: " + utf8(file.dest));
    finalize(true);
}

void Replacement::undo() {
    auto& record = state.replacement;
    require(record.at("phase") == "applying", "Unexpected installation state");
    checkStage(record);
    auto files = entries(record);
    // Inspect the entire set before changing it. The same three states cover
    // interruption during forward installation and during reverse recovery.
    for (auto& file : files) {
        auto src = inventory(file.src), dest = inventory(file.dest),
             backup = inventory(file.backup);
        require((src == file.after && dest == file.before && backup.empty()) ||
                    (src == file.after && dest.empty() && backup == file.before) ||
                    (src.empty() && dest == file.after && backup == file.before),
                "Update files changed: " + utf8(file.dest));
    }
    for (auto it = files.rbegin(); it != files.rend(); ++it) {
        if (identity(it->src).empty()) fs::rename(it->dest, it->src);
        if (!identity(it->backup).empty()) fs::rename(it->backup, it->dest);
    }
    finalize(false);
}

bool Replacement::recover(State& state) {
    if (state.replacement.is_null()) return false;
    bool rollback = state.replacement.at("phase") == "applying";
    if (rollback) Replacement(state).undo();
    cleanup(state);
    return rollback;
}

void verify_package(const fs::path& dir, PackageSource source) {
    auto check = [source](bool ok, const char* reason) {
        if (!ok)
            throw TransferError(source == PackageSource::Download ? TransferError::PackageContents
                                                                  : TransferError::ServerFiles,
                                reason);
    };
    std::set<fs::path> expected;
    for (const auto& item : fs::recursive_directory_iterator(dir)) {
        check(!item.is_symlink() && (item.is_directory() || item.is_regular_file()),
              "Unsupported package entry");
        if (item.is_regular_file()) expected.insert(item.path());
    }
    auto manifest = dir / "SHA256SUMS.txt";
    std::ifstream in(manifest);
    check(in.good() && expected.erase(manifest) && expected.contains(executable(dir)),
          "Missing package checksum manifest or executable");
    for (string line; std::getline(in, line);) {
        if (line.ends_with('\r')) line.pop_back();
        check(line.size() > 66 && line.substr(64, 2) == "  ", "Invalid runtime manifest");
        auto name = path(line.substr(66));
        check(!name.has_root_path() && expected.erase(dir / name) == 1, "Invalid runtime entry");
        file_io(1, dir / name, line.substr(0, 64));
    }
    check(in.eof() && expected.empty(), "Unlisted files in package. Choose a separate folder.");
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
        if (key == "models-dir" || key == "models-preset") return true;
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
