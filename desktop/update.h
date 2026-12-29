#pragma once
#include "model.h"

namespace desktop {
// Stage and destination share a filesystem. Keep prior files until health is known.
class Replacement {
    fs::path stage;

    struct Entry {
        fs::path src, dest, backup;
        bool placed = false;
    };

    std::vector<Entry> entries;
public:
    explicit Replacement(fs::path directory) : stage(std::move(directory)) {}

    void place(const fs::path& staged, const fs::path& dest);
    void undo();

    bool empty() const { return stage.empty(); }

    void finish();
};

std::vector<std::pair<string,string>> archiveParts(const string& filename,const string& manifest);
void verify_package(const fs::path& folder);
string releaseTag(const string& version);
bool newerRelease(const string& version, const string& tag);
bool in_use(const Profile& profile, const fs::path& file);
} // namespace desktop
