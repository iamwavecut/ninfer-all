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
    stream.reset(SDL_IOFromFile(utf8(file).c_str(), "a+b"), [](SDL_IOStream* file) {
        if (file) SDL_CloseIO(file);
    });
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
    auto fd = int(SDL_GetNumberProperty(SDL_GetIOProperties(stream.get()),
                                        SDL_PROP_IOSTREAM_FILE_DESCRIPTOR_NUMBER, -1));
    if (fd < 0 || flock(fd, LOCK_EX | LOCK_NB) != 0) {
        bool busy = fd >= 0 && (errno == EWOULDBLOCK || errno == EAGAIN);
        throw StartupError(busy ? StartupError::Locked : StartupError::Folder);
    }
#endif
} catch (const fs::filesystem_error&) { throw StartupError(StartupError::Folder); }

namespace {
// A rename preserves the file ID. Refuse to overwrite a file the user put at a
// recorded path while the application was down, even if its name and size match.
string identity(const fs::path& file, bool withMetadata = true) {
    auto kind = fs::symlink_status(file);
    if (!fs::exists(kind)) return {};
    if (!fs::is_regular_file(kind) && !fs::is_directory(kind))
        throw UpdateError(UpdateError::Path, file);
    std::ostringstream key;
#ifdef _WIN32
    auto handle = CreateFileW(
        file.c_str(), FILE_READ_ATTRIBUTES, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        nullptr, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
    if (handle == INVALID_HANDLE_VALUE)
        throw fs::filesystem_error("Cannot identify", file,
                                   std::error_code(GetLastError(), std::system_category()));
    BY_HANDLE_FILE_INFORMATION info{};
    auto ok = GetFileInformationByHandle(handle, &info);
    auto error = GetLastError();
    CloseHandle(handle);
    if (!ok)
        throw fs::filesystem_error("Cannot identify", file,
                                   std::error_code(error, std::system_category()));
    if (info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT)
        throw UpdateError(UpdateError::Path, file);
    key << info.dwVolumeSerialNumber << "/" << info.nFileIndexHigh << "/" << info.nFileIndexLow;
#else
    struct stat info{};
    if (lstat(file.c_str(), &info) != 0)
        throw fs::filesystem_error("Cannot identify", file,
                                   std::error_code(errno, std::generic_category()));
    key << info.st_dev << "/" << info.st_ino;
#endif
    if (withMetadata && fs::is_regular_file(kind))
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

// A previous cleanup attempt may have removed some children already.
// Name the affected file even for an update of a complete server folder.
void checkFiles(const fs::path& file, const Args& tree, const Args& expected,
                bool cleanup = false) {
    if (tree == expected) return;
    for (auto& [key, id] : tree) {
        auto it = expected.find(key);
        if (it != expected.end() && it->second == id) continue;
        throw UpdateError(it == expected.end() ? UpdateError::Extra : UpdateError::Changed,
                          key == "." ? file : file / path(key));
    }
    if (!cleanup) {
        for (const auto& entry : expected)
            if (!tree.contains(entry.first))
                throw UpdateError(UpdateError::Changed,
                                  entry.first == "." ? file : file / path(entry.first));
    }
}

void discardKnown(const fs::path& file, const Args& expected) {
    auto tree = inventory(file);
    checkFiles(file, tree, expected, true);
    for (auto it = tree.rbegin(); it != tree.rend(); ++it) {
        if (it->first == ".") continue;
        auto child = file / path(it->first);
        if (identity(child) != it->second) throw UpdateError(UpdateError::Changed, child);
        fs::remove(child);
    }
    if (!tree.empty()) {
        if (identity(file) != tree.at(".")) throw UpdateError(UpdateError::Changed, file);
        fs::remove(file);
    }
}

fs::path stagePath(const Json& record) {
    auto stage = path(record.at("stage"));
    const auto& files = record.at("files");
    const auto id     = record.at("id").get<string>();
    if (!files.is_array() || !record.at("server").is_string() || stage.empty() != files.empty() ||
        stage.empty() != id.empty() ||
        (!stage.empty() &&
         (!stage.is_absolute() || !utf8(stage.filename()).starts_with(".ninfer-stage-"))))
        throw UpdateError(UpdateError::Record, {});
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
        if (stage.empty() || src.parent_path() != stage || !src.has_filename() ||
            src.filename() == "." || src.filename() == ".." || !dest.is_absolute() ||
            !dest.has_filename() || !row.at("after").contains(".") ||
            !row.at("before").is_object() ||
            (!row.at("before").empty() && !row.at("before").contains(".")))
            throw UpdateError(UpdateError::Record, {});
        result.push_back({src, dest, stage / ("previous-" + std::to_string(result.size())),
                          row.at("before"), row.at("after")});
    }
    return result;
}

void checkStage(const Json& record) {
    auto stage = stagePath(record);
    if (!stage.empty() && identity(stage) != record.at("id").get<string>())
        throw UpdateError(UpdateError::Changed, stage);
}

} // namespace

void StagedFiles::remember(const fs::path& stage, const Strings& names, bool partial) {
    auto root = identity(stage);
    if (root.empty() || !fs::is_directory(stage) ||
        !utf8(stage.filename()).starts_with(".ninfer-stage-"))
        throw UpdateError(UpdateError::Prepare, stage);
    contents = {{".", root}};
    for (const auto& name : names) {
        auto file = stage / path(name);
        if (file.parent_path() != stage || !file.has_filename())
            throw UpdateError(UpdateError::Prepare, stage);
        auto id = identity(file);
        if (id.empty() && partial) continue;
        if (id.empty()) throw UpdateError(UpdateError::Prepare, file);
        if (!fs::is_regular_file(file)) throw UpdateError(UpdateError::Path, file);
        contents.emplace(name, id);
    }
}

void StagedFiles::extractPackage(const fs::path& archive,
                                 const std::function<bool(size_t)>& advance) {
    const auto stage = archive.parent_path();
    const auto name  = utf8(archive.filename());
    if (!contents.contains(name)) throw UpdateError(UpdateError::Prepare, archive);
    check(stage);
    string writing;
    auto track = [&](const string& member) {
        auto file = stage / path(member);
        // Directories arrive once. Files arrive at creation and again after
        // close. Never adopt a replacement or inventory an unverified tree.
        if (writing.empty()) {
            auto id = identity(file, false);
            if (id.empty() || !contents.emplace(member, id).second)
                throw UpdateError(UpdateError::Extra, file);
            if (fs::is_regular_file(file)) writing = member;
        } else {
            auto& opened = contents.at(writing);
            if (member != writing || identity(file, false) != opened)
                throw UpdateError(UpdateError::Changed, file);
            opened = identity(file);
            writing.clear();
        }
    };
    extract_archive(archive, stage, track, advance);
    check(stage);
    fs::remove(archive);
    contents.erase(name);
}

void StagedFiles::check(const fs::path& stage) const {
    checkFiles(stage, inventory(stage), contents);
}

void StagedFiles::discard(const fs::path& stage) const { discardKnown(stage, contents); }

void Replacement::cleanup(State& state) {
    auto& record = state.replacement;
    if (record.is_null()) return;
    if (record.at("phase") != "cleanup") throw UpdateError(UpdateError::Pending, {});
    auto stage = stagePath(record);
    if (!stage.empty() && !identity(stage).empty()) {
        checkStage(record);
        for (auto& file : entries(record)) {
            discardKnown(file.src, file.after);
            discardKnown(file.backup, file.before);
        }
        for (auto& child : fs::directory_iterator(stage))
            throw UpdateError(UpdateError::Extra, child.path());
        fs::remove(stage);
    }
    State next       = state;
    next.replacement = nullptr;
    next.save();
    state.replacement = nullptr;
}

void Replacement::prepare(const fs::path& stage, const std::vector<Move>& moves) {
    cleanup(state);
    if (stage.empty() != moves.empty() || (!stage.empty() && !fs::is_directory(stage)))
        throw UpdateError(UpdateError::Prepare, stage);
    Json plan = {{"phase", "applying"},
                 {"stage", utf8(stage)},
                 {"id", stage.empty() ? "" : identity(stage)},
                 {"server", utf8(state.server)},
                 {"files", Json::array()}};
    std::set<fs::path> paths;
    for (auto& [src, dest] : moves) {
        auto backup = stage / ("previous-" + std::to_string(plan["files"].size()));
        if (src.parent_path() != stage || !dest.is_absolute() || !dest.has_filename() ||
            !paths.insert(src).second || !paths.insert(dest).second ||
            !paths.insert(backup).second || !identity(backup).empty())
            throw UpdateError(UpdateError::Prepare, src);
        auto after = inventory(src);
        if (after.empty()) throw UpdateError(UpdateError::Prepare, src);
        plan["files"].push_back({{"src", utf8(src)},
                                 {"dest", utf8(dest)},
                                 {"before", inventory(dest)},
                                 {"after", after}});
    }
    checkStage(plan);
    State next       = state;
    next.replacement = std::move(plan);
    next.save();
    state.replacement = std::move(next.replacement);
}

void Replacement::apply() {
    checkStage(state.replacement);
    for (auto& file : entries(state.replacement)) {
        checkFiles(file.src, inventory(file.src), file.after);
        checkFiles(file.dest, inventory(file.dest), file.before);
        if (!identity(file.backup).empty()) throw UpdateError(UpdateError::Extra, file.backup);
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
    for (auto& file : entries(state.replacement)) {
        checkFiles(file.dest, inventory(file.dest), file.after);
        checkFiles(file.backup, inventory(file.backup), file.before);
    }
    finalize(true);
}

void Replacement::undo() {
    auto& record = state.replacement;
    if (record.at("phase") != "applying") throw UpdateError(UpdateError::Record, {});
    checkStage(record);
    auto files = entries(record);
    // Inspect the entire set before changing it. The same three states cover
    // interruption during forward installation and during reverse recovery.
    for (auto& file : files) {
        auto src = inventory(file.src), dest = inventory(file.dest),
             backup = inventory(file.backup);
        if (src.empty()) {
            checkFiles(file.dest, dest, file.after);
            checkFiles(file.backup, backup, file.before);
        } else {
            checkFiles(file.src, src, file.after);
            if (backup.empty()) {
                checkFiles(file.dest, dest, file.before);
            } else {
                checkFiles(file.backup, backup, file.before);
                checkFiles(file.dest, dest, {});
            }
        }
    }
    for (auto it = files.rbegin(); it != files.rend(); ++it) {
        if (identity(it->src).empty()) fs::rename(it->dest, it->src);
        if (!identity(it->backup).empty()) fs::rename(it->backup, it->dest);
    }
    finalize(false);
}

bool Replacement::unfinished(const State& state) {
    return !state.replacement.is_null() && state.replacement.contains("phase") &&
           state.replacement.at("phase") == "applying";
}

bool Replacement::recover(State& state) try {
    if (state.replacement.is_null()) return false;
    bool rollback = unfinished(state);
    if (!rollback && state.replacement.at("phase") != "cleanup")
        throw UpdateError(UpdateError::Record, {});
    if (rollback) Replacement(state).undo();
    cleanup(state);
    return rollback;
} catch (const Json::exception&) {
    // Parser diagnostics may contain private settings.
    throw UpdateError(UpdateError::Record, {});
}

namespace {
// Inspect the manifest without hashing large files while the user edits a path.
struct PackageContents {
    uint64_t bytes = 0;
    std::map<fs::path, string> files;
    std::vector<fs::path> directories;
};

PackageContents packageContents(const fs::path& dir, PackageSource source) {
    PackageContents result;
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
        if (item.is_directory()) {
            result.directories.push_back(item.path());
        } else {
            auto size = item.file_size();
            if (size > UINT64_MAX - result.bytes)
                throw TransferError(TransferError::Space, "Package too large");
            result.bytes += size;
            expected.insert(item.path());
        }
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
        result.files.emplace(dir / name, line.substr(0, 64));
    }
    check(in.eof() && expected.empty(), "Unlisted files in package. Choose a separate folder.");
    return result;
}
} // namespace

uint64_t packageBytes(const fs::path& folder) {
    return packageContents(folder, PackageSource::Installed).bytes;
}

void verify_package(const fs::path& dir, PackageSource source, Job* job) {
    for (const auto& [file, digest] : packageContents(dir, source).files) {
        if (job)
            job->verify(file, digest);
        else
            file_io(1, file, digest);
    }
}

// Both snapshots outlive the worker. A deferred move must not switch to a
// changed copy or silently move an installation the user replaced meanwhile.
StagedFiles StagedFiles::copyPackage(const fs::path& source, const fs::path& dest, Job& job) {
    auto stage = dest.parent_path();
    remember(stage, {});
    StagedFiles original;
    original.contents = inventory(source);
    auto package      = packageContents(source, PackageSource::Installed);
    if (package.bytes > fs::space(stage).available)
        throw TransferError(TransferError::Space, "Insufficient disk space");
    auto track = [&](const fs::path& file) {
        contents.emplace(utf8(file.lexically_relative(stage)), identity(file));
    };
    auto directory = [&](const fs::path& dir) {
        if (job.cancel) throw std::runtime_error("Cancelled");
        if (!fs::create_directory(dir)) throw UpdateError(UpdateError::Extra, dir);
        track(dir);
#ifndef _WIN32
        fs::permissions(dir, fs::perms::owner_all);
#endif
    };
    directory(dest);
    for (const auto& dir : package.directories) directory(dest / dir.lexically_relative(source));
    auto copy = [&](const fs::path& file) {
        auto target = dest / file.lexically_relative(source);
        job.copy(file, target, fs::file_size(file));
        track(target);
#ifndef _WIN32
        fs::permissions(target, fs::status(file).permissions() & fs::perms::all);
#endif
    };
    copy(source / "SHA256SUMS.txt");
    for (const auto& [file, digest] : package.files) {
        job.verify(file, digest);
        copy(file);
    }
    verify_package(dest, PackageSource::Installed, &job);
#ifndef _WIN32
    // Restore directory modes from the leaves up, after writing the files.
    for (auto it = package.directories.rbegin(); it != package.directories.rend(); ++it)
        fs::permissions(dest / it->lexically_relative(source),
                        fs::status(*it).permissions() & fs::perms::all);
    fs::permissions(dest, fs::status(source).permissions() & fs::perms::all);
#endif
    original.check(source);
    check(stage);
    return original;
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
