#pragma once
#include "process.h"
#include <ctime>
#include <functional>

namespace desktop {
using MetadataGet = std::function<Response(const string&, const string&)>;

struct MetadataIssue {
    string channel;
    TransferError error;
};

struct Metadata {
    std::optional<Catalog> catalog;
    std::optional<Json> server, desktop;
    std::vector<MetadataIssue> errors;
    // Unix seconds of the last successful online check for each returned manifest.
    // Zero means the local copy has no known check time.
    std::time_t catalogChecked = 0, serverChecked = 0, desktopChecked = 0;
    bool unchanged = false;
};

// With no transport, restore only verified local copies.
Metadata readMetadata(const fs::path& root, MetadataGet get = {}, bool force = false,
                      bool releases = true);
} // namespace desktop
