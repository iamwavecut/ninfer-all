#pragma once
#include "process.h"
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
    bool unchanged = false;
};

// With no transport, restore only verified local copies.
Metadata readMetadata(const fs::path& root, MetadataGet get = {}, bool force = false,
                      bool releases = true);
} // namespace desktop
