#include "metadata.h"
#include <fstream>
#include <regex>
#include <set>

namespace desktop {
namespace {
constexpr auto origin = "https://ninfer-all.selit.ski";
constexpr auto github = "https://github.com/iamwavecut/ninfer-all/releases/";

void save(const fs::path& file, const string& text) {
    try {
        atomic_write(file, text);
    } catch (const std::exception& e) { throw TransferError(TransferError::Cache, e.what()); }
}

Json read(const fs::path& file) {
    std::ifstream input(file, std::ios::binary);
    if (!input) return {};
    return Json::parse(input, nullptr, false);
}

void schema(const Json& data) {
    require(data.at("schema").is_number_integer() && data.at("schema") == 1,
            "Unsupported metadata schema");
}

string descriptor(const string& channel, const Json& item) {
    const bool catalog  = channel == "catalog";
    const string prefix = catalog ? "/v1/catalog/" : "/v1/releases/";
    const string url    = item.at("manifest");
    static const std::regex hash("[0-9a-f]{64}"), version(R"(\d{4}-\d\d-\d\d\.[1-9]\d{0,7})");
    require(url.starts_with(prefix) && url.ends_with(".json") && url.size() == prefix.size() + 69,
            "Invalid manifest path");
    auto digest = url.substr(prefix.size(), 64);
    require(std::regex_match(digest, hash) &&
                (catalog ? item.at("sha256") == digest
                         : std::regex_match(item.at("version").get<string>(), version)),
            "Invalid manifest reference");
    return digest;
}

Json release(const string& channel, const Json& item, const string& bytes) {
    auto data = Json::parse(bytes);
    schema(data);
    auto tag = (channel == "desktop" ? "desktop-" : "") + item.at("version").get<string>();
    const auto& assets = data.at("assets");
    require(data.at("tag_name") == tag && data.at("html_url") == string(github) + "tag/" + tag &&
                assets.is_array() && !assets.empty(),
            "Unexpected release");
    static const std::regex namePattern("[A-Za-z0-9][A-Za-z0-9_+.-]*"),
        digest("sha256:[0-9a-f]{64}");
    std::set<string> names;
    for (auto& asset : assets) {
        string name = asset.at("name");
        require(std::regex_match(name, namePattern) && names.insert(name).second &&
                    asset.at("browser_download_url") ==
                        string(github) + "download/" + tag + "/" + name &&
                    asset.at("size").is_number_unsigned() && asset.at("size") > 0 &&
                    std::regex_match(asset.at("digest").get<string>(), digest),
                "Invalid release asset");
    }
    return data;
}

Json index(const fs::path& file, const MetadataGet& get, bool force, bool& unchanged) {
    auto cache = read(file);
    string etag;
    if (!force && cache.is_object() && cache.contains("index") && cache["etag"].is_string()) {
        try {
            auto& data = cache.at("index");
            schema(data);
            if (cache.at("digest") == digestText(data.dump())) etag = cache.at("etag");
        } catch (const std::exception&) {}
    }
    auto response = get(string(origin) + "/v1/updates.json", etag);
    if (response.unchanged) {
        require(!etag.empty(), "Missing cached index");
        unchanged = true;
        return cache.at("index");
    }
    auto data = Json::parse(response.body);
    schema(data);
    if (!data.contains("catalog") || !data.contains("server") || !data.contains("desktop"))
        return data; // Do not cache an incomplete index. Still process available channels.
    auto envelope =
        Json{{"index", data}, {"etag", response.etag}, {"digest", digestText(data.dump())}};
    save(file, envelope.dump());
    return data;
}
} // namespace

Metadata readMetadata(const fs::path& root, MetadataGet get, bool force, bool releases) {
    Metadata result;
    Json updates;
    if (get) {
        try {
            updates = index(root / "updates.json", get, force, result.unchanged);
        } catch (const std::exception& e) {
            result.errors.push_back({"", TransferError::capture(e, TransferError::Metadata)});
            return result;
        }
    }
    // Time is independent of the file's modification date. A 304 must not
    // rewrite the manifests. Bind each timestamp to its validated descriptor
    // so a crash between writes cannot date a different release or catalog.
    const auto historyFile = root / "checks.json";
    auto history           = read(historyFile);
    if (!history.is_object()) history = Json::object();
    bool changed = false;
    for (const string channel : {"catalog", "server", "desktop"}) {
        if (channel != "catalog" && !releases) continue;
        try {
            auto file   = root / (channel + "-manifest.json");
            auto cached = read(file);
            if (!get && cached.is_null()) continue;
            Json item = get ? updates.at(channel) : cached.at("entry");
            auto record = [&](std::time_t& checked, bool replace, const string& body) {
                const auto now = std::time(nullptr);
                if (!get) {
                    const auto previous = history.find(channel);
                    if (previous != history.end() && previous->contains("entry") &&
                        previous->at("entry") == item && previous->contains("checked") &&
                        previous->at("checked").is_number_unsigned()) {
                        auto value = previous->at("checked").get<uint64_t>();
                        if (now > 0 && value <= uint64_t(now)) checked = std::time_t(value);
                    }
                    return;
                }
                checked = now > 0 ? now : 0;
                if (replace) {
                    Json envelope = {{"entry", item}};
                    if (!item.is_null()) envelope["body"] = body;
                    save(file, envelope.dump());
                }
                history[channel] = {{"entry", item}, {"checked", checked}};
                changed          = true;
            };
            if (channel == "desktop" && item.is_null()) {
                result.desktop = Json(nullptr);
                record(result.desktopChecked,
                       !cached.contains("entry") || !cached.at("entry").is_null(), {});
                continue;
            }
            auto digest = descriptor(channel, item);
            string body;
            if (!force && cached.is_object() && cached.contains("entry") &&
                cached.at("entry") == item && cached.contains("body") &&
                cached.at("body").is_string()) {
                auto& text = cached.at("body").get_ref<const string&>();
                if (text.find('\0') == string::npos && digestText(text) == digest) body = text;
            }
            const bool downloaded = body.empty();
            if (downloaded) {
                require(bool(get), "Corrupt cached manifest");
                body = get(origin + item.at("manifest").get<string>(), {}).body;
                if (digestText(body) != digest)
                    throw TransferError(TransferError::Checksum, "Manifest SHA-256 mismatch");
            }
            if (channel == "catalog") {
                Catalog next;
                next.setModels(Json::parse(body));
                next.catalogDigest = digest;
                result.catalog     = std::move(next);
                record(result.catalogChecked, downloaded, body);
            } else {
                auto data = release(channel, item, body);
                (channel == "server" ? result.server : result.desktop) = std::move(data);
                record(channel == "server" ? result.serverChecked : result.desktopChecked,
                       downloaded, body);
            }
        } catch (const std::exception& e) {
            result.errors.push_back({channel, TransferError::capture(e, TransferError::Metadata)});
        }
    }
    if (changed) {
        try {
            save(historyFile, history.dump());
        } catch (const TransferError& e) { result.errors.push_back({"", e}); }
    }
    return result;
}
} // namespace desktop
