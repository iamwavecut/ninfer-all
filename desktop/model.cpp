#include "model.h"
#include "product/launch_config/launch_config.h"
#include "resources.inc"
#include <algorithm>
#include <charconv>
#include <cmath>
#include <fstream>
#include <sstream>
#include <set>
#ifdef _WIN32
#    include <windows.h>
#endif

namespace desktop {
Strings split(const string& s, char sep) {
    Strings lines;
    std::istringstream input(s);
    for (string line; std::getline(input, line, sep);) lines.push_back(line);
    return lines;
}

Catalog::Catalog() {
    string data;
    for (auto chunk : resources) data += chunk;
    auto all = Json::parse(data);
    for (auto& [key, v] : all.at("options").items()) {
        Option o{key, v[0], v[1], v[2], v[3]};
        if (std::find(groups.begin(), groups.end(), o.group) == groups.end())
            groups.push_back(o.group);
        options.emplace(key, std::move(o));
    }
    companions = std::move(all.at("companions"));
    setModels(std::move(all.at("models")));
    license = split(all.at("license"), '\n');
    labels = std::move(all.at("labels"));
    routes = std::move(all.at("routes"));
}

void Catalog::setModels(Json entries) {
    for (auto& row : companions.at("artifacts")) entries.push_back(row);
    models = std::move(entries);
}

Json Catalog::item(const string& key) const {
    for (auto& m : models)
        if (m.at(0) == key) return m;
    throw std::invalid_argument("Unknown catalog item " + key);
}

Json Catalog::related(const Json& model) const {
    Json out    = Json::array();
    auto& links = companions.at("links");
    for (auto& m : models) {
        if (m[1] == "adapter" && m[7] == model[0]) out.push_back(m);
        if (links.contains(m[0].get<string>())) {
            auto& names = links.at(m[0].get<string>()).at("models");
            if (std::find(names.begin(), names.end(), model[0]) != names.end()) out.push_back(m);
        }
    }
    return out;
}

Json Catalog::bundle(const Json& model, const Strings& extras) const {
    require(model.at(1) == "model", "Choose a base model");
    Json result = Json::array({model});
    if (model[7] != "-")
        for (auto& key : split(model[7], ',')) result.push_back(item(key));
    auto allowed = related(model);
    for (auto& k : extras) {
        auto part = item(k);
        require(std::find(allowed.begin(), allowed.end(), part) != allowed.end(),
                "Incompatible component " + k);
        if (std::find(result.begin(), result.end(), part) == result.end()) result.push_back(part);
    }
    return result;
}

void Profile::replaceModel(string file) {
    if (model == file) return;
    for (auto key :
         {"loop-adapter", "ngram-table", "no-ngram-table", "draft-model", "lora", "lora-scaled",
          "control-vector", "control-vector-scaled", "control-vector-layer-range", "graft",
          "default-graft", "lora-init-without-apply"})
        values.erase(key);
    if (get(values, "spec") == "dmtp" || get(values, "spec") == "dspine") values.erase("spec");
    model = std::move(file);
}

void Profile::attach(const Catalog& c, const Json& files, const fs::path& dir) {
    replaceModel(utf8(dir / path(files[0][4])));
    auto linked = c.related(files[0]);
    for (auto& entry : linked) {
        auto filename = utf8(dir / path(entry[4]));
        if (get(values, "loop-adapter") == filename) values.erase("loop-adapter");
        if (get(values, "draft-model") == filename) {
            values.erase("draft-model");
            values.erase("spec");
        }
        auto loras = split(get(values, "lora"), '\n');
        std::erase(loras, filename);
        values.erase("lora");
        for (auto& v : loras) {
            auto& list = values["lora"];
            if (!list.empty()) list += "\n";
            list += v;
        }
    }
    for (auto& part : files) {
        auto file = utf8(dir / path(part[4]));
        if (part[1] == "table") {
            values.erase("no-ngram-table");
            values["ngram-table"] = file;
        }
        if (part[1] == "adapter") values["loop-adapter"] = file;
        if (part[1] == "drafter") {
            values["draft-model"] = file;
            values["spec"]        = c.companions.at("links").at(part[0].get<string>()).at("spec");
        }
        if (part[1] == "lora") {
            auto& v = values["lora"];
            if (!v.empty()) v += "\n";
            v += file;
        }
    }
    argv(c);
}

bool Option::repeat() const {
    static const std::set<string> names = {
        "config", "lora",         "lora-scaled", "control-vector", "control-vector-scaled",
        "graft",  "banned-script"};
    return names.contains(name);
}

void atomic_write(const fs::path& file, const string& text) {
    fs::create_directories(file.parent_path());
    auto temp = file;
    temp += ".tmp";
    {
        std::ofstream out(temp, std::ios::binary | std::ios::trunc);
        out.exceptions(std::ios::failbit | std::ios::badbit);
        out << text;
        out.close();
    }
#ifdef _WIN32
    require(
        MoveFileExW(temp.c_str(), file.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH),
        "Cannot save preferences");
#else
    fs::rename(temp, file);
#endif
}

State::State(fs::path folder) : root(std::move(folder)) {
    const auto file = root / "settings.json";
    if (!fs::exists(file)) {
        profiles.emplace(active, Profile{});
        return;
    }
    auto doc = Json::parse(std::ifstream(file));
    require(doc.at("format") == 1, "Unknown settings format");
    for (auto& [name, p] : doc.at("profiles").items()) {
        auto& profile = profiles[name];
        p.at("model").get_to(profile.model);
        p.at("args").get_to(profile.values);
        profile.values.erase("api-key");
        profile.values.erase("admin-token");
    }
    theme    = doc.value("theme", "system");
    language = doc.value("language", "system");
    server   = path(doc.value("server", ""));
    close    = doc.value("close", "ask");
    hidden   = doc.value("hidden", false);
    daily    = doc.value("daily", true);
    neutral  = doc.value("neutral", false);
    digests  = doc.value("digests", Args{});
    load(doc.at("active"));
}

void State::save() const {
    Json data       = {{"format", 1},          {"active", active},       {"theme", theme},
                       {"language", language}, {"server", utf8(server)}, {"close", close},
                       {"hidden", hidden},     {"daily", daily}};
    data["digests"] = digests;
    data["neutral"] = neutral;
    for (auto& [name, p] : profiles) {
        auto args = p.values;
        args.erase("api-key");
        args.erase("admin-token");
        data["profiles"][name] = {{"model", p.model}, {"args", args}};
    }
    atomic_write(root / "settings.json", data.dump(2));
}

void State::store(const string& name) {
    require(name.find_first_not_of(" \t") != string::npos, "Enter a profile name");
    State next          = *this;
    next.profiles[name] = draft;
    next.profiles[name].values.erase("api-key");
    next.profiles[name].values.erase("admin-token");
    next.active = name;
    next.save();
    *this = std::move(next);
}

void State::load(const string& name) {
    draft  = profiles.at(name);
    active = name;
}

Args Profile::effectiveNetwork(const Catalog& schema) const {
    Args result;
    auto merge = [&](const Args& source) {
        for (auto key : {"port", "stats-port", "host", "api-key", "admin-token", "models-dir",
                         "models-preset"})
            if (source.contains(key)) result[key] = source.at(key);
    };
    for (auto& file : split(get(values, "config"), '\n')) {
        Profile layer;
        layer.import(schema, path(file));
        merge(layer.values);
    }
    merge(values);
    return result;
}

int Profile::lanes() const {
    auto spec = get(values, "spec");
    if (std::atoi(get(values, "ngram-draft-tokens").c_str()) > 15) return 1;
    static const std::set<string> block = {"dmtp",   "dflash", "dflash2", "dspark",
                                           "dspine", "dfly2",  "eagle3"};
    return block.contains(spec) ? 8 : 64;
}

namespace {
using Bounds = std::pair<double, double>;

std::optional<Bounds> range(const Profile& p, const Option& o) {
    constexpr double imax                         = 2147483647;
    static const std::map<string, Bounds> special = {{"port", {1, 65535}},
                                                     {"stats-port", {0, 65535}},
                                                     {"max-context", {1, imax}},
                                                     {"default-max-tokens", {1, imax}},
                                                     {"gpu-clock-floor", {1, 5000}},
                                                     {"top-k", {0, 64}},
                                                     {"post-thinking-top-k", {0, 64}},
                                                     {"top-p", {0, 1}},
                                                     {"min-p", {0, 1}},
                                                     {"post-thinking-top-p", {0, 1}},
                                                     {"prefill-chunk", {0, 2147483520}},
                                                     {"prefill-tail", {128, 16777216}},
                                                     {"decode-rounds-per-prefill", {0, 4096}},
                                                     {"prefill-stall-budget-ms", {0, 60000}},
                                                     {"host-cache-percent", {1, 100}},
                                                     {"rope-yarn-factor", {1, 4}},
                                                     {"rope-scaling-factor", {1, 32}},
                                                     {"default-thinking-budget", {1, 4294967295}},
                                                     {"kv-resident", {1, 4294967295}},
                                                     {"device-snapshot-slots", {1, 64}},
                                                     {"cache-taps-per-request", {0, 64}},
                                                     {"loop-passes", {1, 8}},
                                                     {"expert-tail-skip", {1, 9}},
                                                     {"expert-cpu-threads", {1, 256}},
                                                     {"vision-max-merged", {64, 16384}},
                                                     {"media-preprocess-threads", {0, 64}},
                                                     {"ngram-io-depth", {1, 1024}},
                                                     {"ngram-min-match", {4, 64}},
                                                     {"ngram-ram-mib", {0, 1073741824}},
                                                     {"cache-tap-ladder", {64, imax}},
                                                     {"cache-tap-min-gap", {64, imax}}};
    if (o.name == "max-concurrency") return Bounds{1, p.lanes()};
    if (o.name == "ngram-draft-tokens")
        return Bounds{0, get(p.values, "max-concurrency", "1") == "1" ? 63 : 15};
    if (o.name == "kv-capacity")
        return Bounds{std::max(1, std::atoi(get(p.values, "max-context", "8192").c_str())), imax};
    if (o.name == "draft-tokens")
        return get(p.values, "spec") == "dmtp" ? Bounds{2, 7} : Bounds{1, 15};
    if (special.contains(o.name)) return special.at(o.name);
    if (o.name.ends_with("-mib")) return Bounds{0, 17592186044415.};
    if (o.name != "seed" && (o.kind == "N" || o.kind.starts_with("N|"))) return Bounds{0, imax};
    return {};
}

void validate(const Profile& p, const Option& o, const string& val) {
    auto error = "Invalid --" + o.name + " " + p.limits(o);
    require(!val.empty() && val.find('\0') == string::npos, error);
    if (o.binary() || o.kind == "flag") {
        require(val == "on" || (val == "off" && o.kind != "flag"), error);
        return;
    }
    const auto choices = split(o.kind, '|');
    if (choices.size() > 1 && std::find(choices.begin(), choices.end(), val) != choices.end() &&
        val != "N" && val != "F" && val != "X")
        return;
    if (o.kind.find('|') != string::npos &&
        o.kind.find_first_of("ABCDEFGHIJKLMNOPQRSTUVWXYZ") == string::npos)
        require(false, error);
    auto bounds = range(p, o);
    if (o.name == "seed") {
        uint64_t n;
        auto [end, ec] = std::from_chars(val.data(), val.data() + val.size(), n);
        require(ec == std::errc{} && end == val.data() + val.size(), error);
        return;
    }
    if (!bounds && !o.kind.starts_with("F|") && o.kind != "F") return;
    double n;
    auto [end, ec] = std::from_chars(val.data(), val.data() + val.size(), n);
    require(ec == std::errc{} && end == val.data() + val.size() && std::isfinite(n), error);
    if (bounds) require(n >= bounds->first && n <= bounds->second, error);
    if (std::find(choices.begin(), choices.end(), "N") != choices.end())
        require(val.find_first_not_of("0123456789") == string::npos, error);
    if (o.name == "prefill-chunk") require(std::fmod(n, 128) == 0, error);
}
} // namespace

string Profile::limits(const Option& o) const {
    auto r = range(*this, o);
    if (!r) return o.kind == "switch" || o.kind == "flag" || o.kind.size() == 1 ? "" : o.kind;
    return std::to_string(int64_t(r->first)) + "–" + std::to_string(int64_t(r->second)) +
           (o.kind.find("auto") != string::npos ? " / auto" : "");
}

Strings Profile::argv(const Catalog& schema, bool masked) const {
    Strings args;
    if (!model.empty()) args.push_back(model);
    for (auto& [key, value] : values) {
        const auto& opt = schema.options.at(key);
        for (auto& item : opt.repeat() ? split(value, '\n') : Strings{value}) {
            validate(*this, opt, item);
            if (opt.kind == "switch") {
                args.push_back((item == "off" ? "--no-" : "--") + key);
            } else {
                args.push_back("--" + key);
                if (opt.kind == "flag") continue;
                if (opt.kind == "START END") {
                    auto pair = split(item, ' ');
                    require(pair.size() == 2, "Expected two layer numbers");
                    args.insert(args.end(), pair.begin(), pair.end());
                } else
                    args.push_back(masked && secret(key) ? "<redacted>" : item);
            }
        }
    }
    require(!values.contains("ngram-table") || !values.contains("no-ngram-table"),
            "Conflicting n-gram options");
    require(!values.contains("devices") || !values.contains("device"),
            "Choose --device or --devices");
    require(get(values, "stats-port", "0") != get(values, "port", "8080"),
            "API and statistics need different ports");
    return args;
}

void Profile::import(const Catalog& schema, const fs::path& file) {
    string name        = utf8(file);
    const char* args[] = {"ninfer-serve", "--config", name.c_str()};
    auto parsed =
        ninfer::product::read_command_line(3, args, ninfer::product::PositionalArtifact::Taken);
    Profile next;
    next.model = parsed.artifact.value_or("");
    if (parsed.cuda_backend) next.values["cuda-backend"] = *parsed.cuda_backend;
    for (auto& layer : parsed.layers) {
        const auto& a = layer.arguments;
        for (size_t i = 0; i < a.size(); i++) {
            auto key = a[i].substr(2);
            if (key == "vram-headroom-mib") key = "kv-headroom-mib";
            bool neg = key.starts_with("no-") && !schema.options.contains(key);
            if (neg) key.erase(0, 3);
            require(schema.options.contains(key), "Unsupported option --" + key);
            const auto& opt = schema.options.at(key);
            string v        = neg ? "off" : "on";
            if (opt.kind != "switch" && opt.kind != "flag") {
                v = a.at(++i);
                if (opt.kind == "START END") v += " " + a.at(++i);
            }
            if (opt.repeat() && next.values.contains(key)) v = next.values[key] + "\n" + v;
            next.values[key] = v;
        }
    }
    next.argv(schema);
    *this = std::move(next);
}

void Profile::export_to(const Catalog& schema, const fs::path& file) const {
    argv(schema);
    std::ostringstream text;
    auto put = [&](const string& k, const string& v) {
        require(v.find_first_of("\r\n") == string::npos, "Multiline config value");
        text << k << " = " << v << "\n";
    };
    if (!model.empty()) put("model", model);
    for (auto& [k, v] : values) {
        if (secret(k)) continue;
        require(k != "config", "Export the individual source configurations separately");
        const auto& o = schema.options.at(k);
        for (auto& item : o.repeat() ? split(v, '\n') : Strings{v})
            put(k,
                o.kind == "switch" || o.kind == "flag" ? (item == "on" ? "true" : "false") : item);
    }
    atomic_write(file, text.str());
}

string endpoint(const Args& a, bool stats) {
    auto host = get(a, "host", "127.0.0.1");
    if (host == "0.0.0.0" || host == "*") host = "127.0.0.1";
    if (host == "::" || host == "[::]") host = "::1";
    if (!host.starts_with("[") && host.find(':') != string::npos) host = "[" + host + "]";
    auto port = get(a, "port", "8080");
    if (stats && get(a, "stats-port", "0") != "0") port = a.at("stats-port");
    return "http://" + host + ":" + port;
}

fs::path executable(const fs::path& root) {
#ifdef _WIN32
    return root / "ninfer-serve.exe";
#else
    return root / "ninfer-serve";
#endif
}
} // namespace desktop
