#pragma once
#include "model.h"
#include <SDL3/SDL_iostream.h>
#include <memory>

namespace desktop {
// Only the owner of the data directory may perform startup recovery or save settings.
class DataLock {
    std::shared_ptr<SDL_IOStream> stream;
public:
    explicit DataLock(const fs::path& root);
    DataLock(const DataLock&)            = delete;
    DataLock& operator=(const DataLock&) = delete;

    std::weak_ptr<SDL_IOStream> input() const { return stream; }
};

struct UpdateError : std::runtime_error {
    enum Code { Changed, Extra, Record, Prepare, Path, Pending };

    Code code;
    fs::path file;

    UpdateError(Code code, const fs::path& file)
        : std::runtime_error("Update interrupted: " + utf8(file)), code(code), file(file) {}
};

// Track files while a confirmation or a source prompt is open, before the
// installation record exists. Only the offered files belong to this update.
struct Job;
class StagedFiles {
    Args contents;
public:
    void remember(const fs::path& stage, const Strings& names, bool partial = false);

    bool contains(const string& name) const { return contents.contains(name); }

    StagedFiles copyPackage(const fs::path& source, const fs::path& dest, Job& job);
    void extractPackage(const fs::path& archive, const std::function<bool(size_t)>& advance);
    void check(const fs::path& stage) const;
    void discard(const fs::path& stage) const;
};

// The settings file is the commit point for both installed files and their metadata.
class Replacement {
    State& state;
    void finalize(bool accept);
public:
    using Move = std::pair<fs::path, fs::path>;

    explicit Replacement(State& owner) : state(owner) {}

    Args verified;
    void prepare(const fs::path& stage, const std::vector<Move>& moves);
    void apply();
    void undo();
    void commit();
    static bool unfinished(const State& state);
    static bool recover(State& state);
    static void cleanup(State& state);
};

std::vector<std::pair<string, string>> archiveParts(const string& filename, const Args& hashes);
enum class PackageSource { Installed, Download };
uint64_t packageBytes(const fs::path& folder);
void verify_package(const fs::path& folder, PackageSource source = PackageSource::Installed,
                    Job* job = nullptr);
string releaseTag(const string& version);
bool newerRelease(const string& version, const string& tag);
bool in_use(const Profile& profile, const fs::path& file);
} // namespace desktop
