#pragma once
#include "model.h"
#include <SDL3/SDL_iostream.h>

namespace desktop {
// Only the owner of the data directory may perform startup recovery or save settings.
struct DataLockError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

class DataLock {
    SDL_IOStream* stream;
public:
    explicit DataLock(const fs::path& root);
    DataLock(const DataLock&)            = delete;
    DataLock& operator=(const DataLock&) = delete;

    SDL_IOStream* input() const { return stream; }

    ~DataLock();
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
    void retire();
    static bool recover(State& state);
    static void cleanup(State& state);
};

std::vector<std::pair<string, string>> archiveParts(const string& filename, const Args& hashes);
enum class PackageSource { Installed, Download };
void verify_package(const fs::path& folder, PackageSource source = PackageSource::Installed);
string releaseTag(const string& version);
bool newerRelease(const string& version, const string& tag);
bool in_use(const Profile& profile, const fs::path& file);
} // namespace desktop
