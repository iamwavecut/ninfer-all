#pragma once
#include "process.h"

namespace desktop {
struct DesktopBuild {
    string version, target, key;
    static DesktopBuild local();

    bool enabled() const { return !key.empty() && !target.empty(); }
};

// The installed program stays in place. Each data directory selects its own
// verified copy, including when the base program belongs to the package manager.
class LauncherUpdates {
    fs::path home, folder;
    Json selection;
    std::future<Json> transfer;
    string downloading;
    void save(Json next);
    void reject();
    fs::path verify(const Json& receipt) const;
    void clean() const;
public:
    const DesktopBuild build;
    Job job;
    std::optional<TransferError> failure;
    explicit LauncherUpdates(const fs::path& home, DesktopBuild build = DesktopBuild::local());
    ~LauncherUpdates();

    bool busy() const { return transfer.valid(); }

    string queued() const;
    string offer(const Json& release) const;
    bool automatic(const Json& release) const;
    uint64_t size(const Json& release) const;
    bool supported(const Json& release) const;
    void start(const Json& release);
    bool poll();
    void cancel();

    // Hold the startup lock until the new instance owns the data directory.
    bool dispatch(const Strings& args, bool& restored);
    bool opened(const string& requested);
};
} // namespace desktop
