#include "model_limits.h"
#include "ninfer/base.h"
#include "resources.inc"
#include <algorithm>
#include <charconv>
#include <cmath>
#include <chrono>
#include <fstream>
#include <limits>
#include <sstream>
#include <set>
#include <regex>
#ifdef _WIN32
#    include <winsock2.h>
#    include <ws2tcpip.h>
#    include <windows.h>
#else
#    include <arpa/inet.h>
#    include <fcntl.h>
#    include <unistd.h>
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
        Option o{key,
                 v[0],
                 v[1],
                 v[2],
                 v[3],
                 v[4].get<Strings>(),
                 v[5].get<std::map<string, Strings>>(),
                 v[6].get<Strings>(),
                 v[7].get<Strings>(),
                 v[8].get<Strings>()};
        if (std::find(groups.begin(), groups.end(), o.group) == groups.end())
            groups.push_back(o.group);
        options.emplace(key, std::move(o));
    }
    setModels(std::move(all.at("catalog")));
    catalogDigest = all.at("digest");
    license       = split(all.at("license"), '\n');
    labels        = std::move(all.at("labels"));
    for (auto& r : all.at("routes"))
        routes.push_back({r.at(0), r.at(1), r.at(2), r.at(3), r.at(4), r.at(5)});
}

void Catalog::setModels(Json document) {
    auto& rows         = document.at("artifacts");
    auto& published    = document.at("published");
    auto& links        = document.at("links");
    auto& alternatives = document.at("tables");
    require(document.at("schema").is_number_integer() && document.at("schema") == 1 &&
                rows.is_array() && !rows.empty() && published.is_array() && !published.empty() &&
                links.is_object() && alternatives.is_object(),
            "Invalid catalog schema");
    Json entries = Json::array();
    static const std::regex repo(R"([A-Za-z0-9][A-Za-z0-9_+.-]*/[A-Za-z0-9][A-Za-z0-9_+.-]*)"),
        hex("[0-9a-f]{64}"), commit("[0-9a-f]{40}"), iso(R"(\d{4}-\d\d-\d\d)");
    for (auto& r : rows) {
        string source = r.at("repo"), rev = r.at("revision"), verified = r.at("verified_commit"),
               file = r.at("file"), kind = r.at("kind"), hash = r.at("sha256"),
               title = r.at("title");
        auto& deps   = r.at("needs");
        require(std::regex_match(source, repo) && std::regex_match(verified, commit) &&
                    rev == (source.starts_with("WaveCut/") ? "main" : verified) &&
                    file.ends_with(kind == "lora" ? ".gguf" : ".ninfer") &&
                    std::regex_match(hash, hex) && r.at("bytes").is_number_unsigned() &&
                    r.at("bytes").get<uint64_t>() <= INT64_MAX && deps.is_array() &&
                    deps.size() <= 1 &&
                    (deps.empty() || (deps[0].is_string() && deps[0] != "-" &&
                                      deps[0].get<string>().find(',') == string::npos)) &&
                    (kind != "adapter" || !deps.empty()) && !title.empty() &&
                    r.at("config").is_string(),
                "Invalid artifact metadata: " + file);
        entries.push_back({r.at("id"), kind, source, rev, file, r.at("bytes"), hash,
                           deps.empty() ? "-" : deps[0].get<string>(), r.at("config"), title});
    }
    std::map<string, ModelLinks> next;
    std::set<string> names, keys;
    static const std::regex safe("[A-Za-z0-9][A-Za-z0-9_+.-]*");
    auto unique = [](string name, auto& seen) {
        for (auto& c : name)
            if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
        return std::regex_match(name, safe) && !name.ends_with('.') && seen.insert(name).second;
    };
    for (size_t i = 0; i < entries.size(); i++) {
        const auto& row = entries[i];
        string key = row.at(0), kind = row.at(1);
        require(unique(key, keys) && unique(row.at(4), names) && row.at(5).get<uint64_t>() > 0,
                "Invalid or duplicate catalog item: " + key);
        require(kind == "model" || kind == "table" || kind == "adapter" || kind == "drafter" ||
                    kind == "lora",
                "Unknown component type: " + kind);
        auto& node = next[key];
        node.index = i;
        if (kind == "drafter" || kind == "lora")
            require(links.contains(key), "Missing owners: " + key);
    }
    auto kindOf = [&](const string& key) {
        return entries.at(next.at(key).index).at(1).get<string>();
    };
    size_t sequence = 0;
    for (auto& item : published) {
        string key = item.at("id"), date = item.at("date"), family = item.at("family");
        auto& node = next.at(key);
        require(kindOf(key) == "model" && node.published.empty() && !family.empty() &&
                    std::regex_match(date, iso),
                "Invalid model publication: " + key);
        auto day = std::chrono::year{std::stoi(date.substr(0, 4))} / std::stoi(date.substr(5, 2)) /
                   std::stoi(date.substr(8, 2));
        require(day.ok() && int(day.year()) > 0, "Invalid publication date");
        node.published = date;
        node.family    = family;
        node.sequence  = ++sequence;
    }
    for (auto& [key, choices] : alternatives.items()) {
        require(kindOf(key) == "table" && choices.is_array() && !choices.empty(), "Invalid table");
        std::set<string> seen;
        for (auto& id : choices)
            require(id != key && kindOf(id) == "table" && seen.insert(id).second,
                    "Invalid alternative table");
    }
    for (auto& [key, link] : links.items()) {
        auto kind = kindOf(key);
        require((kind == "drafter"
                     ? link.at("spec") == "dmtp" || link.at("spec") == "dspine"
                     : (kind == "adapter" || kind == "lora") && !link.contains("spec")) &&
                    link.at("models").is_array() && !link.at("models").empty(),
                "Invalid component link: " + key);
    }
    auto connect = [&](string model, string component, bool required) {
        require(next.contains(model) && entries[next.at(model).index][1] == "model" &&
                    next.contains(component) && entries[next.at(component).index][1] != "model",
                "Invalid component link: " + model + " / " + component);
        auto& root   = next.at(model);
        auto& owners = next.at(component).owners;
        require(std::find(owners.begin(), owners.end(), model) == owners.end(),
                "Repeated component link");
        (required ? root.required : root.optional).push_back(component);
        owners.push_back(model);
    };
    for (const auto& row : entries) {
        string key = row[0];
        if (row[1] == "model")
            require(!next.at(key).published.empty(), "Missing publication: " + key);
        if (row[7] != "-") {
            for (auto& dep : split(row[7], ',')) {
                if (row[1] == "adapter") {
                    connect(dep, key, false);
                    continue;
                }
                require(row[1] == "model" && next.contains(dep) &&
                            entries[next.at(dep).index][1] == "table" &&
                            next.at(key).required.empty(),
                        "Invalid model dependency: " + dep);
                connect(key, dep, true);
                if (alternatives.contains(dep))
                    for (auto& alt : alternatives.at(dep)) connect(key, alt, false);
            }
        }
        if (links.contains(key))
            for (auto& owner : links.at(key).at("models")) connect(owner, key, false);
    }
    for (auto& [key, node] : next) {
        auto& row = entries[node.index];
        // A model or an overlay names its owner. Reusable components keep their
        // location even if a catalog refresh adds or removes a compatible model.
        auto dir = path("_shared") / path(key);
        if (row[1] == "model") dir = path(key);
        if (row[1] == "adapter" && node.owners.size() == 1 && !links.contains(key))
            dir = path(node.owners.front());
        node.file = dir / path(row[4]);
    }
    std::vector<size_t> order;
    for (size_t i = 0; i < entries.size(); i++)
        if (entries[i][1] == "model") order.push_back(i);
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        auto& x = next.at(entries[a][0]);
        auto& y = next.at(entries[b][0]);
        return std::tie(x.published, x.sequence) > std::tie(y.published, y.sequence);
    });
    companions = {{"links", std::move(links)}, {"tables", std::move(alternatives)}};
    newest     = std::move(order);
    models     = std::move(entries);
    graph      = std::move(next);
}

Json Catalog::item(const string& key) const { return models.at(graph.at(key).index); }

Json Catalog::related(const Json& model) const {
    Json out = Json::array();
    for (auto& key : links(model).optional) out.push_back(item(key));
    return out;
}

bool Catalog::conflict(const string& first, const string& second) const {
    auto dmtp = [&](auto& key) {
        auto& extra = companions.at("links");
        return extra.contains(key) && extra.at(key).value("spec", "") == "dmtp";
    };
    auto& a = models.at(graph.at(first).index);
    auto& b = models.at(graph.at(second).index);
    return (a[1] == "adapter" && dmtp(second)) || (b[1] == "adapter" && dmtp(first));
}

Json Catalog::bundle(const Json& model, const Strings& extras) const {
    checkInput(model.at(1) == "model", "Выберите основную модель");
    const auto& root = links(model);
    Json result      = Json::array({model});
    std::set<string> selected, roles;
    for (auto& k : extras) {
        if (!selected.insert(k).second) continue;
        checkInput(std::find(root.optional.begin(), root.optional.end(), k) != root.optional.end(),
                   "Компонент не подходит к этой модели.", k);
        for (auto& other : selected) checkInput(!conflict(other, k), "DMTP и Loop несовместимы");
        auto part = item(k);
        checkInput(part[1] == "lora" || roles.insert(part[1]).second,
                   "Выберите один компонент этого типа.", k);
        result.push_back(part);
    }
    if (!roles.contains("table"))
        for (auto& key : root.required) result.push_back(item(key));
    return result;
}

namespace {
void clearLoop(Args& values) {
    for (auto key : {"loop-passes", "loop-cd-mode", "loop-cd-omega", "loop-cd-ref", "loop-scope",
                     "loop-halt-threshold", "loop-early-exit"})
        values.erase(key);
}
} // namespace

string Profile::loopConflict(const Catalog& c, const string& owner) const {
    // The Qwen3.5 engine excludes general LoRA steering with a loop. The
    // Qwen4 and DeepSeek engines load their own direction adapters.
    auto loop = c.graph.find("looped-qwen38-27b");
    if (loop != c.graph.end()) {
        auto& targets = loop->second.owners;
        if (std::find(targets.begin(), targets.end(), owner) != targets.end() &&
            (values.contains("lora") || values.contains("lora-scaled")))
            return "--lora";
    }
    if (values.contains("control-vector") || values.contains("control-vector-scaled"))
        return "--control-vector";
    if (values.contains("graft")) return "--graft";
    return {};
}

void Profile::replaceModel(string file) {
    if (model == file) return;
    for (auto key :
         {"loop-adapter", "ngram-table", "no-ngram-table", "draft-model", "lora", "lora-scaled",
          "control-vector", "control-vector-scaled", "control-vector-layer-range", "graft",
          "default-graft", "lora-init-without-apply"})
        values.erase(key);
    clearLoop(values);
    if (get(values, "spec") == "dmtp" || get(values, "spec") == "dspine") {
        values.erase("spec");
        values.erase("draft-tokens");
    }
    model = std::move(file);
}

string Catalog::fileOption(const string& key) const {
    const auto& kind = item(key).at(1).get<string>();
    if (kind == "model") return "model";
    if (kind == "table") return "ngram-table";
    if (kind == "adapter") return "loop-adapter";
    if (kind == "drafter") return "draft-model";
    return "lora";
}

string Catalog::identify(const fs::path& dir, const string& filename) const {
    if (filename.empty()) return {};
    auto file    = path(filename).lexically_normal();
    auto key     = utf8(file.parent_path().filename());
    auto matches = [&](const string& id) {
        return graph.contains(id) && dir / graph.at(id).file == file;
    };
    if (matches(key)) return key;
    // Private overlays live next to their owner rather than in a folder named after the overlay.
    if (graph.contains(key))
        for (auto& id : graph.at(key).optional)
            if (matches(id)) return id;
    return {};
}

string Binding::family() const {
    return option.ends_with("-scaled") ? option.substr(0, option.size() - 7) : option;
}

namespace {
bool steering(const string& option) {
    return option == "lora" || option == "lora-scaled" || option == "control-vector" ||
           option == "control-vector-scaled";
}

Binding parseBinding(const string& option, string file) {
    Binding part;
    part.option = option;
    if (option.ends_with("-scaled")) {
        if (auto pos = file.rfind(':'); pos != string::npos) {
            part.scale = file.substr(pos + 1);
            file.resize(pos);
        }
    } else if (option == "graft") {
        if (auto pos = file.find('='); pos != string::npos) {
            part.alias = file.substr(0, pos);
            file.erase(0, pos + 1);
        }
    }
    part.file = std::move(file);
    return part;
}
} // namespace

std::vector<Binding> Profile::bindings(const Catalog& c, const fs::path& dir) const {
    std::vector<Binding> result;
    std::map<string, size_t> indices;
    for (const auto& [name, line] : entries(c)) {
        if (!steering(name) && name != "ngram-table" && name != "loop-adapter" &&
            name != "draft-model" && name != "graft")
            continue;
        for (auto file : steering(name) ? split(line, ',') : Strings{line}) {
            auto part  = parseBinding(name, std::move(file));
            part.key   = c.identify(dir, utf8(directory / path(part.file)));
            part.index = indices[part.family()]++;
            result.push_back(std::move(part));
        }
    }
    return result;
}

void Profile::changeBinding(const Catalog& c, const Binding& part, FileEdit edit) {
    const auto family = part.family();
    if (!part.adjustable() && family != "graft") {
        checkInput(edit == FileEdit::Remove && values.contains(family), "Файл отсутствует",
                   "--" + family);
        values.erase(family);
        if (family == "loop-adapter") clearLoop(values);
        if (family == "draft-model" &&
            (get(values, "spec") == "dmtp" || get(values, "spec") == "dspine")) {
            values.erase("spec");
            values.erase("draft-tokens");
        }
        return;
    }
    // Address occurrences, never paths. The same file can occur at several scales.
    // Split only this option family, keeping the original (possibly relative) paths.
    Entries rows;
    std::vector<size_t> positions;
    const auto scaled = family + "-scaled";
    for (auto& [name, line] : entries(c)) {
        if (name != family && name != scaled) {
            rows.emplace_back(name, line);
            continue;
        }
        for (auto& value : steering(name) ? split(line, ',') : Strings{line}) {
            positions.push_back(rows.size());
            rows.emplace_back(name, value);
        }
    }
    auto row = [&](size_t index) -> Entries::value_type& { return rows.at(positions.at(index)); };
    if (edit == FileEdit::Up || edit == FileEdit::Down) {
        std::swap(row(part.index), row(edit == FileEdit::Up ? part.index - 1 : part.index + 1));
    } else {
        const bool adding = edit == FileEdit::Add;
        if (adding && family == "lora" && positions.size() >= ninfer::kMaximumLoraAdapters)
            throw ModelConflict({"lora", "Максимум", ninfer::kMaximumLoraAdapters});
        auto old = adding ? part : parseBinding(row(part.index).first, row(part.index).second);
        if (edit == FileEdit::Remove) {
            rows.erase(rows.begin() + positions.at(part.index));
            if (positions.size() == 1) {
                if (family == "control-vector") values.erase("control-vector-layer-range");
                if (family == "lora") values.erase("lora-init-without-apply");
            }
        } else {
            auto& target = adding ? rows.emplace_back() : row(part.index);
            if (family == "graft")
                target = {family, part.alias + "=" + old.file};
            else if (part.scale.empty())
                target = {family, old.file};
            else
                target = {scaled, old.file + ":" + part.scale};
        }
        if (!adding && !old.alias.empty() && get(values, "default-graft") == old.alias) {
            if (edit == FileEdit::Remove)
                values.erase("default-graft");
            else
                values["default-graft"] = part.alias;
        }
    }
    values.erase(family);
    values.erase(scaled);
    order.clear();
    for (const auto& [name, value] : rows) {
        if (name == family || name == scaled) {
            if (values.contains(name)) values[name] += '\n';
            values[name] += value;
        }
        if (values.contains(name)) order.push_back(name);
    }
    if (std::is_sorted(order.begin(), order.end())) order.clear();
}

void Profile::selectDrafter(const Catalog& catalog, const string& file, const string& mode,
                            const string& inheritedWidth) {
    values["draft-model"] = file;
    values["spec"]        = mode;
    const auto width      = get(values, "draft-tokens", inheritedWidth);
    // Keep an explicit compatible width. DMTP defaults to seven, DSpine requires a width.
    if (width.empty()) {
        if (mode == "dspine") values["draft-tokens"] = "7";
    } else if (!validNumber(catalog.options.at("draft-tokens"), width)) {
        values["draft-tokens"] = "7";
    }
}

void Profile::setPart(const Catalog& c, const fs::path& dir, const Json& part, bool enable) {
    auto file         = utf8(dir / c.file(part));
    const string kind = part.at(1);
    auto matches      = [&](const string& value) {
        return !value.empty() &&
               c.identify(dir, utf8(directory / path(value))) == part[0].get<string>();
    };
    if (kind == "lora") {
        Args retained;
        Strings sequence;
        auto add = [&](const string& opt, const string& row) {
            auto& current = retained[opt];
            if (!current.empty()) current += '\n';
            current += row;
            sequence.push_back(opt);
        };
        bool removed = false;
        size_t count = 0;
        for (const auto& [opt, line] : entries(c)) {
            if (opt != "lora" && opt != "lora-scaled") {
                sequence.push_back(opt);
                continue;
            }
            string row;
            for (const auto& value : split(line, ',')) {
                auto name = opt == "lora-scaled" ? value.substr(0, value.rfind(':')) : value;
                if (matches(name)) {
                    if (enable) return;
                    removed = true;
                    continue;
                }
                ++count;
                if (!row.empty()) row += ",";
                row += value;
            }
            if (!row.empty()) add(opt, row);
        }
        if (enable && count >= ninfer::kMaximumLoraAdapters)
            throw ModelConflict({"lora", "Максимум", ninfer::kMaximumLoraAdapters});
        if (enable)
            add("lora", file);
        else if (!removed)
            return;
        values.erase("lora");
        values.erase("lora-scaled");
        values.merge(retained);
        if (!enable && !count) values.erase("lora-init-without-apply");
        if (std::is_sorted(sequence.begin(), sequence.end())) sequence.clear();
        order = std::move(sequence);
        return;
    }
    const auto opt = c.fileOption(part.at(0).get<string>());
    if (kind == "drafter" && enable) {
        selectDrafter(c, file, c.companions.at("links").at(part[0].get<string>()).at("spec"));
        return;
    }
    if (!enable && !matches(get(values, opt))) return;
    if (enable)
        values[opt] = file;
    else
        values.erase(opt);
    if (kind == "adapter" && !enable) clearLoop(values);
    if (kind == "table" && enable) values.erase("no-ngram-table");
    if (kind == "drafter") {
        string spec = c.companions.at("links").at(part[0].get<string>()).at("spec");
        if (get(values, "spec") == spec) {
            values.erase("spec");
            values.erase("draft-tokens");
        }
    }
}

void Profile::attach(const Catalog& c, const Json& files, const fs::path& dir) {
    auto& base = files.at(0);
    replaceModel(utf8(dir / c.file(base)));
    for (auto& row : c.related(base))
        if (std::none_of(files.begin(), files.end(), [&](auto& part) { return part[0] == row[0]; }))
            setPart(c, dir, row, false);
    for (auto& row : files)
        if (row[1] != "model") setPart(c, dir, row, true);
    if (values.contains("loop-adapter")) {
        auto conflict = loopConflict(c, base[0]);
        checkInput(conflict.empty(), "Проверьте сочетание параметров.",
                   "--loop-adapter · " + conflict);
    }
    argv(c, true);
}

void Profile::validateBundle(const Catalog& c, const fs::path& dir) const {
    if (values.contains("config") || !directory.empty()) {
        resolve(c).effective.absolute(c).validateBundle(c, dir);
        return;
    }
    const auto files = bindings(c, dir);
    for (const auto& file : files) {
        if (file.family() == "lora" && file.index >= ninfer::kMaximumLoraAdapters)
            throw ModelConflict({file.option, "Максимум", ninfer::kMaximumLoraAdapters});
        if (!file.key.empty() && file.family() != c.fileOption(file.key))
            throw ModelConflict({file.option, "Тип файла в каталоге не соответствует компоненту."});
    }
    const auto spec = get(values, "spec");
    if ((spec == "dmtp" || spec == "dspine") != values.contains("draft-model"))
        throw ModelConflict(
            {"draft-model", "Для драфтера выберите DSpine или DMTP и файл этой модели."});
    if (values.contains("control-vector-layer-range") && !values.contains("control-vector") &&
        !values.contains("control-vector-scaled"))
        throw ModelConflict({"control-vector-layer-range", "Выберите файл вектора управления."});
    auto key = c.identify(dir, model);
    if (key.empty()) return;
    auto& base = c.graph.at(key);
    checkInput(c.item(key)[1] == "model", "Выберите основную модель");
    auto present = [](const string& file) {
        checkInput(fs::is_regular_file(path(file)), "Файл отсутствует", file);
    };
    present(model);
    if (!base.required.empty())
        checkInput(values.contains("ngram-table") || values.contains("no-ngram-table"),
                   "Выберите таблицу n-грамм для этой модели.", "--ngram-table");
    if (values.contains("loop-adapter")) {
        auto conflict = loopConflict(c, key);
        checkInput(conflict.empty(), "Проверьте сочетание параметров.",
                   "--loop-adapter · " + conflict);
    }
    Strings selected;
    for (const auto& part : files) {
        if (part.key.empty()) {
            // Loop overlays also accept an OWNER/REPO[:FILE] reference.
            if (part.option != "loop-adapter" || path(part.file).is_absolute() ||
                part.file.starts_with("."))
                present(part.file);
            continue;
        }
        if (part.option == "draft-model") {
            string spec = c.companions.at("links").at(part.key).at("spec");
            checkInput(get(values, "spec") == spec, "Для этого драфтера укажите метод",
                       "--spec " + spec);
        }
        if (std::find(base.required.begin(), base.required.end(), part.key) == base.required.end())
            selected.push_back(part.key);
        present(part.file);
    }
    c.bundle(c.item(key), selected);
}

bool Option::repeat() const {
    static const std::set<string> names = {"config",
                                           "lora",
                                           "lora-scaled",
                                           "control-vector",
                                           "control-vector-scaled",
                                           "graft",
                                           "banned-script",
                                           "post-thinking-sampler"};
    return names.contains(name);
}

void atomic_write(const fs::path& file, const string& text, bool durable) {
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
    if (durable) {
        auto handle = CreateFileW(temp.c_str(), GENERIC_WRITE, FILE_SHARE_READ, nullptr,
                                  OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        require(handle != INVALID_HANDLE_VALUE, "Cannot open update record");
        bool flushed = FlushFileBuffers(handle);
        CloseHandle(handle);
        require(flushed, "Cannot flush update record");
    }
    if (!MoveFileExW(temp.c_str(), file.c_str(),
                     MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
        throw fs::filesystem_error("Cannot save preferences", file,
                                   std::error_code(GetLastError(), std::system_category()));
#else
    auto flush = [](const fs::path& path) {
        int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) return false;
        bool ok = fsync(fd) == 0;
        close(fd);
        return ok;
    };
    if (durable) require(flush(temp), "Cannot flush update record");
    fs::rename(temp, file);
    // Once rename succeeds, never tell the caller it can discard the selected slot.
    if (durable) flush(file.parent_path());
#endif
}

string readFile(const fs::path& file) {
    require(fs::is_regular_file(file), "Expected a regular file");
    std::ifstream input(file, std::ios::binary);
    input.exceptions(std::ios::failbit | std::ios::badbit);
    string bytes(fs::file_size(file), '\0');
    input.read(bytes.data(), bytes.size());
    return bytes;
}

State::State(fs::path folder, std::optional<string>* snapshot) try : root(std::move(folder)) {
    const auto file = root / "settings.json";
    if (snapshot) snapshot->reset();
    // A broken link is a settings error. A later save must not replace it.
    if (!fs::exists(fs::symlink_status(file))) {
        profiles.emplace(active, Profile{});
        return;
    }
    auto bytes = readFile(file);
    auto doc   = Json::parse(bytes);
    require(doc.at("format") == 1, "Unknown settings format");
    auto readProfile = [](const Json& p) {
        Profile profile;
        p.at("model").get_to(profile.model);
        p.at("args").get_to(profile.values);
        profile.directory = path(p.value("directory", ""));
        profile.order     = p.value("order", Strings{});
        profile = profile.saved();
        for (auto& key : p.value("ask", Strings{})) {
            require(secret(key), "Invalid session option");
            profile.values[key] = "";
        }
        return profile;
    };
    for (const auto& [name, p] : doc.at("profiles").items()) profiles.emplace(name, readProfile(p));
    theme        = doc.value("theme", "system");
    language     = doc.value("language", "system");
    server       = path(doc.value("server", ""));
    close        = doc.value("close", "ask");
    hidden       = doc.value("hidden", false);
    daily        = doc.value("daily", true);
    autoLauncher = doc.value("auto-launcher", false);
    neutral      = doc.value("neutral", false);
    catalogOrder = doc.value("catalog-order", "recent");
    digests      = doc.value("digests", Args{});
    if (doc.contains("replacement")) replacement = doc.at("replacement");
    load(doc.at("active"));
    if (doc.contains("draft") && doc.at("draft").at("profile") == active) {
        draft  = readProfile(doc.at("draft"));
        resume = draft;
    }
    if (snapshot) *snapshot = std::move(bytes);
} catch (const std::exception&) {
    // A JSON diagnostic can contain private profile values.
    throw StartupError(StartupError::Settings);
}

void State::save() const {
    Json data             = {{"format", 1},          {"active", active},       {"theme", theme},
                             {"language", language}, {"server", utf8(server)}, {"close", close},
                             {"hidden", hidden},     {"daily", daily}};
    data["catalog-order"] = catalogOrder;
    data["digests"]       = digests;
    if (!replacement.is_null()) data["replacement"] = replacement;
    data["neutral"]       = neutral;
    data["auto-launcher"] = autoLauncher;
    auto writeProfile     = [](const Profile& p) {
        Json row = {{"model", p.model}, {"args", Json::object()}};
        if (!p.directory.empty()) row["directory"] = utf8(p.directory);
        if (!p.order.empty()) row["order"] = p.order;
        for (auto& [key, val] : p.values) {
            if (secret(key))
                row["ask"].push_back(key);
            else
                row["args"][key] = val;
        }
        return row;
    };
    for (const auto& [name, profile] : profiles) data["profiles"][name] = writeProfile(profile);
    if (resume) {
        data["draft"]            = writeProfile(*resume);
        data["draft"]["profile"] = active;
    }
    auto file = root / "settings.json";
    try {
        atomic_write(file, data.dump(2));
    } catch (const std::ios_base::failure& e) {
        throw fs::filesystem_error("Cannot save preferences", file, e.code());
    }
}

void State::saveDraft(const Catalog& catalog) {
    std::optional<Profile> current;
    if (dirty(catalog)) current = draft.saved();
    if (current == resume) return;

    // Preserve the saved preferences, including when this process has temporary
    // --language or --theme overrides. Never attach a draft to a different profile.
    State disk(root);
    require(disk.active == active && disk.profiles.at(active) == profiles.at(active),
            "Saved profile changed before exit");
    disk.resume = current;
    disk.save();
    resume = std::move(current);
}

Args State::unorganized(const Catalog& catalog) const {
    Args sources;
    if (digests.empty()) return sources;
    for (auto& [key, node] : catalog.graph) {
        auto name  = node.file.filename();
        auto check = [&](fs::path candidate) {
            if (candidate == node.file || !digests.contains(utf8(candidate))) return;
            std::error_code ec;
            auto src = root / "models" / candidate;
            if (fs::is_regular_file(src, ec) && !fs::is_symlink(src, ec) &&
                !fs::is_symlink(src.parent_path(), ec) &&
                !fs::exists(root / "models" / node.file, ec) && !ec)
                sources.try_emplace(key, utf8(candidate));
        };
        if (catalog.models[node.index][1] == "adapter" && !node.owners.empty())
            check(path(node.owners.front()) / name);
        check(name);
    }
    return sources;
}

void State::organize(const Catalog& catalog, const Args& sources) {
    auto dir   = root / "models";
    State next = *this;
    Args moves;
    checkInput(!fs::is_symlink(dir), "Используйте обычный файл и папку без символических ссылок.",
               utf8(dir));
    auto available = unorganized(catalog);
    for (auto& [key, source] : sources) {
        checkInput(available.contains(key) && available.at(key) == source,
                   "Пути к моделям изменились. Проверьте список файлов.");
        auto file = catalog.graph.at(key).file;
        auto from = dir / path(source), to = dir / file;
        checkInput(fs::is_regular_file(from) && !fs::is_symlink(from) && !fs::exists(to) &&
                       !fs::is_symlink(to) && !fs::is_symlink(to.parent_path()) &&
                       !fs::is_symlink(to.parent_path().parent_path()),
                   "Пути к моделям изменились. Проверьте список файлов.", utf8(to));
        next.digests[utf8(file)] = next.digests.at(source);
        next.digests.erase(source);
        moves[utf8(from)] = utf8(to);
    }
    auto rewrite = [&](Profile& profile) {
        profile.model = get(moves, profile.model, profile.model);
        for (auto& [key, value] : profile.values) {
            if (key != "loop-adapter" && key != "ngram-table" && key != "draft-model" &&
                key != "lora" && key != "lora-scaled" && key != "control-vector" &&
                key != "control-vector-scaled" && key != "graft")
                continue;
            for (auto& [from, to] : moves) {
                for (size_t pos = 0; (pos = value.find(from, pos)) != string::npos;) {
                    auto end = pos + from.size();
                    if ((pos == 0 || string("\n,=").find(value[pos - 1]) != string::npos) &&
                        (end == value.size() || string("\n,:").find(value[end]) != string::npos)) {
                        value.replace(pos, from.size(), to);
                        pos += to.size();
                    } else
                        pos = end;
                }
            }
        }
    };
    rewrite(next.draft);
    if (next.resume) rewrite(*next.resume);
    for (auto& [_, profile] : next.profiles) rewrite(profile);
    // Keep originals until every link exists and settings point at the new paths.
    // A filesystem without hard links leaves the original library intact.
    auto current = moves.begin();
    try {
        for (; current != moves.end(); ++current) {
            auto dest = path(current->second);
            fs::create_directories(dest.parent_path());
            fs::create_hard_link(path(current->first), dest);
        }
        next.save();
    } catch (...) {
        for (auto it = moves.begin(); it != current; ++it) {
            std::error_code ec;
            fs::remove(path(it->second), ec);
        }
        throw;
    }
    *this = std::move(next);
    for (auto& [from, to] : moves)
        if (fs::equivalent(path(from), path(to))) fs::remove(path(from));
}

string Profile::missingKey() const {
    for (auto key : {"api-key", "admin-token"})
        if (values.contains(key) && values.at(key).empty()) return key;
    return {};
}

Profile Profile::saved() const {
    auto copy = *this;
    for (auto& [key, value] : copy.values)
        if (secret(key)) value.clear();
    return copy;
}

// Commit the previous profile and the new active selection in one settings write.
// A failed write must leave the unsaved draft and the active name together.
void State::activate(const string& name, bool savePrevious, bool create) {
    State next = *this;
    if (savePrevious) next.profiles.at(active) = draft.saved();
    if (create) checkInput(next.profiles.try_emplace(name).second, "Это имя уже занято");
    next.load(name);
    next.save();
    *this = std::move(next);
}

void State::store(const string& name) {
    checkInput(name.find_first_not_of(" \t") != string::npos, "Укажите имя профиля");
    State next          = *this;
    next.forgetReset();
    next.resume.reset();
    next.profiles[name] = draft.saved();
    next.active = name;
    next.save();
    *this = std::move(next);
}

void State::resetOptions(const Strings& keys) {
    Reset step;
    step.after = draft.saved();
    for (const auto& key : keys) {
        auto slot = step.after.values.extract(key);
        if (slot) step.removed.insert(std::move(slot));
    }
    if (step.removed.empty()) return;
    step.order = draft.order;
    std::erase_if(step.after.order, [&](const string& k) { return step.removed.contains(k); });
    draft.order = step.after.order;
    for (const auto& [key, _] : step.removed) draft.values.erase(key);
    lastReset = std::move(step);
}

size_t State::resetCount() {
    // Drop stale history at the next edit, including one made by a transfer.
    if (!lastReset) return 0;
    const auto& expected = lastReset->after;
    if (draft.model == expected.model && draft.directory == expected.directory &&
        draft.order == expected.order &&
        std::equal(draft.values.begin(), draft.values.end(), expected.values.begin(),
                   expected.values.end(), [](const auto& a, const auto& b) {
                       return a.first == b.first && (secret(a.first) || a.second == b.second);
                   }))
        return lastReset->removed.size();
    forgetReset();
    return 0;
}

void State::undoReset() {
    if (!resetCount()) return;
    draft.values.merge(lastReset->removed);
    draft.order = std::move(lastReset->order);
    forgetReset();
}

void State::revert() {
    forgetReset();
    auto restored = profiles.at(active);
    // Disk stores a prompt, never a secret. Keep this session's answer if
    // both versions need the key. An already removed value stays forgotten.
    for (auto key : {"api-key", "admin-token"})
        if (restored.values.contains(key)) restored.values[key] = get(draft.values, key);
    draft = std::move(restored);
}

void State::load(const string& name) {
    forgetReset();
    resume.reset();
    draft  = profiles.at(name);
    active = name;
}

int Profile::lanes() const {
    auto spec = get(values, "spec");
    if (std::atoi(get(values, "ngram-draft-tokens").c_str()) > 15) return 1;
    static const std::set<string> block = {"dmtp",   "dflash", "dflash2", "dspark",
                                           "dspine", "dfly2",  "eagle3"};
    return block.contains(spec) ? ninfer::kMaximumSpeculativeRows : ninfer::kMaximumConcurrency;
}

Option::Numeric Option::numeric() const {
    // Match whole scalar placeholders. A list, path or sampler expression has its own grammar.
    if (kind == "N" || kind == "MHZ" || kind.starts_with("N|") || kind.ends_with("|N"))
        return Numeric::Integer;
    if (kind == "F" || kind.starts_with("F|") || kind.starts_with("X|") || kind == "P" ||
        kind == "B" || kind == "C")
        return Numeric::Real;
    return Numeric::Text;
}

namespace {
using Bounds = std::pair<uint64_t, uint64_t>;

NumericBounds range(const Profile& p, const Option& o, const ModelInfo* info) {
    constexpr uint64_t imax                       = 2147483647;
    static const std::map<string, Bounds> special = {{"port", {1, 65535}},
                                                     {"stats-port", {0, 65535}},
                                                     {"max-context", {1, imax}},
                                                     {"default-max-tokens", {1, imax}},
                                                     {"gpu-clock-floor", {1, 5000}},
                                                     {"top-k", {0, 64}},
                                                     {"post-thinking-top-k", {0, 64}},
                                                     {"top-p", {0, 1}},
                                                     {"min-p", {0, 1}},
                                                     {"expert-dma-share", {0, 1}},
                                                     {"expert-route-bias", {0, 1}},
                                                     {"draft-min-p", {0, 1}},
                                                     {"draft-min-joint-p", {0, 1}},
                                                     {"draft-confidence", {0, 1}},
                                                     {"decision-max-cot-share", {0, 1}},
                                                     {"draft-tree", {1, 31}},
                                                     {"lookup-draft-tokens", {0, 127}},
                                                     {"peer-prefill-span-chunks", {0, 8}},
                                                     {"pending-timeout-ms", {1, imax}},
                                                     {"max-request-mib", {1, 17592186044415}},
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
    if (info && info->qwen35() && o.name == "lookup-draft-tokens") return Bounds{0, 0};
    const auto ceiling = info ? info->ceiling(o.name, p.values) : 0;
    if (ceiling && o.name != "draft-tokens")
        return Bounds{special.at(o.name).first, std::min(special.at(o.name).second, ceiling)};
    if (o.name == "max-concurrency") return Bounds{1, p.lanes()};
    if (o.name == "ngram-draft-tokens")
        return Bounds{0, get(p.values, "max-concurrency", "1") == "1" ? 63 : 15};
    if (o.name == "kv-capacity")
        return Bounds{std::max(1, std::atoi(get(p.values, "max-context",
                                                p.values.contains("config") ? "1" : "8192")
                                                .c_str())),
                      imax};
    if (o.name == "draft-tokens") {
        auto spec = get(p.values, "spec");
        if (spec == "dmtp") return Bounds{2, 7};
        if (spec == "dfly2" || spec == "eagle3")
            return Bounds{1, ceiling && ceiling < 7 ? ceiling : 7};
        return Bounds{1, ceiling ? ceiling : 15};
    }
    if (o.packageOnly() && o.numeric() == Option::Numeric::Integer) return Bounds{0, UINT64_MAX};
    if (o.name == "seed") return Bounds{0, UINT64_MAX};
    if (special.contains(o.name)) return special.at(o.name);
    if (o.name.ends_with("-mib")) return Bounds{0, 17592186044415};
    if (o.numeric() == Option::Numeric::Integer) return Bounds{0, imax};
    return {};
}

void validate(const Profile& p, const Option& o, const string& val) {
    if (o.kind == "unsupported") throw OptionError(o);
    if (!o.packageOnly() && o.fromPackage(val)) return;
    if (o.numeric() != Option::Numeric::Text) {
        if (!p.validNumber(o, val)) throw OptionError(o, range(p, o, nullptr));
        return;
    }
    if (val.empty() || val.find('\0') != string::npos) throw OptionError(o);
    if (const auto* error = o.compoundError(val)) throw OptionError(o, {}, error);
    if (o.binary() || o.kind == "flag") {
        if (val != "on" && (val != "off" || o.kind == "flag")) throw OptionError(o);
    } else if (o.fixedChoices()) {
        const auto choices = split(o.kind, '|');
        if (std::find(choices.begin(), choices.end(), val) == choices.end()) throw OptionError(o);
    }
}
} // namespace

bool Profile::validNumber(const Option& o, const string& val, const ModelInfo* info) const {
    if (info && !info->accepts(o.name, val)) return false;
    if (val.empty()) return false;
    if (o.kind.find('|') != string::npos) {
        for (auto& choice : split(o.kind, '|'))
            if (choice == val && choice != "N" && choice != "F" && choice != "X") return true;
    }
    auto bounds     = range(*this, o, info);
    const auto last = val.data() + val.size();
    if (o.numeric() == Option::Numeric::Integer) {
        uint64_t n;
        auto [end, ec] = std::from_chars(val.data(), last, n);
        return ec == std::errc{} && end == last && n >= bounds->first && n <= bounds->second &&
               (o.name != "prefill-chunk" || n % 128 == 0) &&
               (o.name != "progress-anchor-tokens" || n == 0 ||
                n >= ninfer::kMinimumProgressAnchorTokens);
    }
    double n;
    auto [end, ec] = std::from_chars(val.data(), last, n);
    if (ec != std::errc{} || end != last || !std::isfinite(n) ||
        std::abs(n) > std::numeric_limits<float>::max())
        return false;
    if (o.name == "loop-halt-threshold") return n >= 0 && float(n) < 1;
    if (o.name == "temperature" || o.name == "post-thinking-temperature") return n >= 0;
    return !bounds || (n >= bounds->first && n <= bounds->second);
}

string Profile::limits(const Option& o, const std::function<string(uint64_t)>& format,
                       const ModelInfo* info,
                       const std::function<string(const string&)>& choice) const {
    if (o.numeric() == Option::Numeric::Text) {
        if (o.kind == "switch" || o.kind == "flag" || o.kind.size() == 1) return {};
        if (!info || o.kind.find('|') == string::npos) return o.kind;
        string choices;
        for (auto& v : split(o.kind, '|'))
            if (info->accepts(o.name, v)) choices += (choices.empty() ? "" : "|") + v;
        return choices;
    }
    return o.numericLimits(range(*this, o, info), info, format, choice);
}

string Option::numericLimits(NumericBounds bounds, const ModelInfo* info,
                             const std::function<string(uint64_t)>& format,
                             const std::function<string(const string&)>& choice) const {
    auto show = [&](uint64_t n) { return format && !identifier() ? format(n) : std::to_string(n); };
    string result;
    if (auto r = bounds) {
        auto first = name == "progress-anchor-tokens"
                         ? "0 / " + show(ninfer::kMinimumProgressAnchorTokens)
                         : show(r->first);
        result     = first + "–" + show(r->second);
    }
    if (name == "temperature" || name == "post-thinking-temperature") result = "≥ 0";
    if (name == "loop-halt-threshold") result = "0 ≤ x < 1";
    if (name == "prefill-chunk") result += " · ×128";
    if (kind.find('|') != string::npos)
        for (auto& v : split(kind, '|'))
            if (v != "N" && v != "F" && v != "X" && (!info || info->accepts(name, v))) {
                const auto label = choice ? choice(v) : v;
                if (!label.empty()) result += (result.empty() ? "" : " / ") + label;
            }
    return result;
}

Strings Profile::argv(const Catalog& schema, bool masked) const {
    Strings args;
    checkInput(model.find('\0') == string::npos, "Укажите полный путь к файлу модели.");
    if (!model.empty()) args.push_back(model);
    for (auto& [key, item] : entries(schema)) {
        if (!schema.options.contains(key))
            throw InputError("Неизвестный параметр запуска", "--" + key);
        const auto& opt = schema.options.at(key);
        if (secret(key)) {
            checkInput(item.find_first_of("\r\n") == string::npos,
                       "Значение должно занимать одну строку.", "--" + key);
            if (masked) {
                args.insert(args.end(), {"--" + key, "<redacted>"});
                continue;
            }
        }
        checkInput(item != "--config", "Зарезервировано для файла настроек", "--config");
        validate(*this, opt, item);
        if (opt.kind == "switch") {
            args.push_back((item == "off" ? "--no-" : "--") + key);
        } else {
            args.push_back("--" + key);
            if (opt.kind == "flag") continue;
            if (opt.kind == "START END") {
                auto pair = vectorLayers(item);
                checkInput(!pair.empty(), "Введите два номера через пробел. Первый слой от 1, "
                                          "последний не меньше первого.");
                args.insert(args.end(), pair.begin(), pair.end());
            } else
                args.push_back(item);
        }
    }
    if (get(values, "spec") == "dspine" && values.contains("draft-model") &&
        !values.contains("draft-tokens") && !values.contains("config")) {
        args.insert(args.end(), {"--draft-tokens", "7"});
    }
    if (get(values, "spec") == "dmtp") {
        checkInput(!values.contains("loop-adapter"), "DMTP и Loop несовместимы");
        checkInput(vision().enabledBy.empty(), "DMTP и Vision несовместимы");
    }
    checkInput(!values.contains("ngram-table") || !values.contains("no-ngram-table"),
               "Выберите один из двух параметров.", "--ngram-table · --no-ngram-table");
    checkInput(!values.contains("devices") || !values.contains("device"),
               "Выберите один из двух параметров.", "--device · --devices");
    if (conflictingPorts(values)) throw ListenError(ListenError::SamePort, "stats-port");
    return args;
}

bool Route::advertised(const Strings& index) const {
    auto has = [&](const string& path) {
        return std::find(index.begin(), index.end(), method + " " + path) != index.end();
    };
    if (has(pattern)) return true;
    if (pattern == "/models/load" || pattern == "/models/unload" || pattern == "/models/sleep")
        return has("/models/load|unload|sleep");
    if (pattern.starts_with("/slots/") && has("/slots/{id}?action=save|restore|erase")) return true;
    auto first = pattern.find('{'), last = pattern.find('}');
    return first != string::npos && last != string::npos &&
           has(pattern.substr(0, first) + "{id}" + pattern.substr(last + 1));
}

string routeUrl(const string& pattern, const string& id) {
    auto begin = pattern.find('{'), end = pattern.find('}');
    if (begin == string::npos) return pattern;
    if (end == string::npos || id.find_first_not_of(" ") == string::npos || id == "." || id == "..")
        return {};
    auto key = pattern.substr(begin + 1, end - begin - 1);
    if (key == "slot") {
        uint32_t slot;
        auto [p, ec] = std::from_chars(id.data(), id.data() + id.size(), slot);
        if (ec != std::errc{} || p != id.data() + id.size()) return {};
    }
    if (key == "response" && id.find('/') != string::npos) return {};
    string encoded;
    constexpr char hex[] = "0123456789ABCDEF";
    for (unsigned char c : id) {
        if (c < 32 || c == 127) return {};
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
            c == '-' || c == '_' || c == '.' || c == '~')
            encoded += char(c);
        else {
            encoded += '%';
            encoded += hex[c >> 4];
            encoded += hex[c & 15];
        }
    }
    return pattern.substr(0, begin) + encoded + pattern.substr(end + 1);
}

string routeBlock(const Args& a, const string& condition) {
    if (condition.empty() || condition == "stats") return {};
    if (condition == "unsupported") return "Не поддерживается";
    if (condition == "webui") return get(a, "webui", "on") == "off" ? "--no-webui" : "";
    if (condition == "model-suspend") {
        return get(a, "model-suspend") == "on" ? "" : "--model-suspend";
    }
    if (condition == "webui-mcp-proxy") return get(a, condition) == "on" ? "" : "--" + condition;
    return get(a, condition).empty() ? "--" + condition : "";
}

string routePath(string path, bool doublePrefix) {
    if (doublePrefix && path.starts_with("/v1/") && path.size() > 4) path = "/v1" + path;
    return path;
}

int listenPort(const Args& a, bool stats) {
    auto s        = stats ? get(a, "stats-port", "0") : get(a, "port", "8080");
    const int low = stats ? 0 : 1;
    int value;
    auto [end, error] = std::from_chars(s.data(), s.data() + s.size(), value);
    return error == std::errc{} && end == s.data() + s.size() && value >= low && value <= 65535
               ? value
               : -1;
}

bool conflictingPorts(const Args& a) {
    // A lower layer can supply a non-default API port. Let the server parser resolve it.
    if (a.contains("config") && !a.contains("port")) return false;
    auto port = listenPort(a);
    return port > 0 && port == listenPort(a, true);
}

namespace {
string authority(const Args& a, bool stats, bool connect) {
    auto host  = get(a, "host", "127.0.0.1");
    auto port  = listenPort(a);
    auto extra = listenPort(a, true);
    if (host.empty() || host.size() > 253 || port < 0 || extra < 0 || port == extra) return {};
    constexpr auto safe = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-._";
    if (host.find(':') != string::npos) {
        auto zone = host.find('%');
        in6_addr ip{};
        if (host.find('\0') != string::npos ||
            inet_pton(AF_INET6, host.substr(0, zone).c_str(), &ip) != 1)
            return {};
        if (zone != string::npos) {
            if (zone + 1 == host.size() || host.find_first_not_of(safe, zone + 1) != string::npos)
                return {};
            if (connect) host.replace(zone, 1, "%25");
        }
        if (IN6_IS_ADDR_UNSPECIFIED(&ip)) host = connect ? "::1" : "::";
        host = "[" + host + "]";
    } else {
        if (host.find_first_not_of(safe) != string::npos || host.starts_with(".") ||
            host.find("..") != string::npos)
            return {};
        if (host.find_first_not_of("0123456789.") == string::npos) {
            in_addr ip{};
            if (inet_pton(AF_INET, host.c_str(), &ip) != 1) return {};
        }
        for (auto& part : split(host, '.'))
            if (part.size() > 63 || part.starts_with("-") || part.ends_with("-")) return {};
        if (connect && host == "0.0.0.0") host = "127.0.0.1";
    }
    return host + ":" + std::to_string(stats && extra ? extra : port);
}
} // namespace

string listener(const Args& a, bool stats) { return authority(a, stats, false); }

string endpoint(const Args& a, bool stats) {
    auto addr = authority(a, stats, true);
    return addr.empty() ? "" : "http://" + addr;
}

fs::path executable(const fs::path& root) {
#ifdef _WIN32
    return root / "ninfer-serve.exe";
#else
    return root / "ninfer-serve";
#endif
}
} // namespace desktop
