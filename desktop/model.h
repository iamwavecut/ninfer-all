#pragma once
#include <nlohmann/json.hpp>
#include <filesystem>
#include <functional>
#include <map>
#include <vector>
#include <utility>
#include <string>
#include <optional>
#include <stdexcept>

namespace desktop {
namespace fs = std::filesystem;
using Json   = nlohmann::json;
using std::string;
using Args    = std::map<string, string>;
using Strings = std::vector<string>;

inline string utf8(const fs::path& path) {
    auto s = path.u8string();
    return {s.begin(), s.end()};
}

inline fs::path path(const string& s) { return fs::path(std::u8string(s.begin(), s.end())); }

inline bool secret(const string& k) { return k == "admin-token" || k == "api-key"; }

inline string get(const Args& a, const string& k, string fallback = {}) {
    auto it = a.find(k);
    return it == a.end() ? fallback : it->second;
}

inline void require(bool test, const string& reason) {
    if (!test) throw std::runtime_error(reason);
}

// Keep translation keys separate from paths and option names. Values may contain credentials.
struct InputError : std::runtime_error {
    string label, subject;

    InputError(const string& label, const string& subject = {})
        : std::runtime_error(label + " " + subject), label(label), subject(subject) {}
};

inline void checkInput(bool valid, const char* label, const string& subject = {}) {
    if (!valid) throw InputError(label, subject);
}

// Only the explicit details action shows the parser's original diagnostic.
struct ParserError : std::invalid_argument {
    string label, subject;

    ParserError(const string& message, string label, string subject = {})
        : std::invalid_argument(message), label(std::move(label)), subject(std::move(subject)) {}
};

string readFile(const fs::path&);
Strings split(const string&, char separator);

struct ModelInfo;
using NumericBounds = std::optional<std::pair<uint64_t, uint64_t>>;

struct Option {
    string name, group, kind, base, help;
    Strings titles;
    std::map<string, Strings> choiceTitles;
    Strings baseTitle, hint, details;

    // A package can describe simple scalar arguments that postdate this build.
    bool packageOnly() const { return group == "Server package"; }

    Strings addedChoices{};
    Strings modes() const;
    bool fromPackage(const string& value) const;

    bool fixedChoices() const {
        return kind.find('|') != string::npos &&
               kind.find_first_of("ABCDEFGHIJKLMNOPQRSTUVWXYZ") == string::npos;
    }

    bool binary() const { return kind == "switch" || kind == "on|off" || kind == "off|on"; }

    enum class Numeric { Text, Integer, Real };
    Numeric numeric() const;
    string numericLimits(NumericBounds bounds, const ModelInfo* info,
                         const std::function<string(uint64_t)>& format,
                         const std::function<string(const string&)>& choice) const;

    bool identifier() const { return name == "port" || name == "stats-port" || name == "device"; }
    bool repeat() const;
    const char* compoundError(const string& value) const;
    bool equivalent(const string& a, const string& b) const;
};

// Keep the range from the rejected profile. The draft can have different
// limits. Never keep the rejected value or the profile in the exception.
struct OptionError : std::runtime_error {
    string key;
    NumericBounds bounds;
    const char* reason;

    explicit OptionError(const Option& option, NumericBounds bounds = {},
                         const char* reason = nullptr)
        : std::runtime_error("--" + option.name), key(option.name), bounds(bounds), reason(reason) {
    }
};

struct ModelLinks {
    string published, family;
    size_t sequence = 0;
    size_t index    = 0;
    Strings required, optional, owners;
    fs::path file;
};

struct Route {
    string method, pattern, condition, title, group, since;
    bool advertised(const Strings& index) const;
};

struct Catalog {
    std::map<string, ModelLinks> graph;

    const ModelLinks& links(const Json& row) const {
        return graph.at(row.at(0).get_ref<const string&>());
    }

    fs::path file(const Json& row) const { return links(row).file; }

    std::map<string, Option> options;
    Strings groups;
    std::vector<size_t> newest;
    Json models, labels, companions;
    string catalogDigest;
    std::vector<Route> routes;
    Strings license;
    void setModels(Json);
    Json item(const string&) const;
    string fileOption(const string& key) const;
    string identify(const fs::path& dir, const string& filename) const;
    Json related(const Json&) const;
    bool conflict(const string& first, const string& second) const;
    Json bundle(const Json&, const Strings&) const;
    Catalog();
};

// An absent help entry is advisory. Only the server can reject an option.
struct ServerHelp {
    bool recognized = false, reportPreview = false;
    static ServerHelp read(const fs::path&, const Catalog&);
    Strings unlisted(const Args&) const;
    bool listed(const string& key, const string& value = {}) const;

    string changedSyntax(const string& key) const { return get(syntax, key); }
    void apply(Catalog&) const;

    bool hasExtras() const { return !extra.empty(); }

    bool hasOmissions() const { return !absent.empty(); }
private:
    std::map<string, Option> extra;
    std::map<string, Strings> added;
    Args syntax;
    // An empty list means the option itself is missing.
    std::map<string, Strings> absent;
};

struct Binding {
    string option, file, scale, key, alias;
    size_t index = 0;
    string family() const;

    bool adjustable() const { return family() == "lora" || family() == "control-vector"; }
    bool operator==(const Binding&) const = default;
};

enum class FileEdit { Add, Update, Remove, Up, Down };
Strings vectorLayers(const string& text);

struct Configuration;

struct ProfileChanges {
    Strings keys;
    bool model = false, directory = false;
    Strings savedOrder, currentOrder;

    size_t count() const { return keys.size() + model + directory + (savedOrder != currentOrder); }
};

struct Profile {
    string model;
    Args values;
    fs::path directory;
    // Keep interleaved spellings such as --lora-scaled, --lora, --lora-scaled in adapter ID order.
    Strings order;
    using Entries = std::vector<std::pair<string, string>>;
    Entries entries(const Catalog&) const;

    struct Vision {
        string enabledBy, cpuBy;
    };

    Vision vision() const;
    Profile absolute(const Catalog&) const;
    Configuration resolve(const Catalog&, bool preview = false) const;
    bool operator==(const Profile&) const = default;
    // Keep exact equality for snapshots and cache invalidation. An edit is
    // compared by its typed value. Only a running process holds live keys.
    enum class Compare { Saved, Running };
    ProfileChanges changes(const Catalog&, const Profile& baseline, Compare = Compare::Saved) const;
    Strings argv(const Catalog& schema, bool masked = false) const;
    void import(const Catalog&, const fs::path&);
    void export_to(const Catalog&, const fs::path&) const;
    // Empty values for session-only keys mean that the user must enter them again.
    string missingKey() const;
    Profile saved() const;
    int lanes() const;
    void replaceModel(string file);
    std::vector<Binding> bindings(const Catalog&, const fs::path& dir) const;
    void selectDrafter(const Catalog&, const string& file, const string& mode,
                       const string& inheritedWidth = {});
    void changeBinding(const Catalog&, const Binding&, FileEdit);
    void setPart(const Catalog&, const fs::path& dir, const Json& part, bool enable);
    string loopConflict(const Catalog&, const string& owner) const;
    void validateBundle(const Catalog&, const fs::path& dir) const;
    void attach(const Catalog&, const Json&, const fs::path&);
    bool validNumber(const Option&, const string&, const ModelInfo* = nullptr) const;
    string limits(const Option&, const std::function<string(uint64_t)>& format = {},
                  const ModelInfo*                                   = nullptr,
                  const std::function<string(const string&)>& choice = {}) const;
};

struct Configuration {
    Profile effective;
    Args sources, inherited, inheritedSources;
    Strings reordered;
    bool pinned(const Option&, const string& value, const string& baseline) const;
    bool baselineKnown = true;
    string modelSource;
};

struct StartupError : std::runtime_error {
    enum Code { Folder, Locked, Settings };

    Code code;

    explicit StartupError(Code code)
        : std::runtime_error(code == Settings ? "Cannot load settings.json"
                             : code == Locked ? "Cannot lock the data folder"
                                              : "Cannot open the data folder"),
          code(code) {}
};

struct State {
    fs::path root, server;
    string active = "Default", theme = "system", language = "system", close = "ask";
    bool hidden = false, daily = true, neutral = false, autoLauncher = false;
    string catalogOrder = "recent";
    Args digests;
    Json replacement;
    std::map<string, Profile> profiles;
    Profile draft;
    // The updater keeps the original bytes until the first successful launch.
    explicit State(fs::path, std::optional<string>* snapshot = nullptr);
    void save() const;
    void saveDraft(const Catalog&);
    void organize(const Catalog&, const Args& sources);
    Args unorganized(const Catalog&) const;
    void store(const string& name);
    void load(const string& name);
    void activate(const string& name, bool savePrevious, bool create);

    ProfileChanges changes(const Catalog& catalog) const {
        return draft.changes(catalog, profiles.at(active));
    }

    bool dirty(const Catalog& catalog) const { return changes(catalog).count() != 0; }

    // One undo step, scoped to this draft. Undo never stores session answers.
    void resetOptions(const Strings& keys);
    size_t resetCount();
    void undoReset();

    void forgetReset() { lastReset.reset(); }

    void revert();
    void revertOption(const Catalog&, const string& key);
    void revertOrder(const Catalog&, const Strings& sequence);

private:
    struct Reset {
        Args removed;
        Strings order;
        Profile after;
    };

    // A settings write during the session must not commit an unfinished edit.
    std::optional<Profile> resume;
    std::optional<Reset> lastReset;
};

string routeUrl(const string& pattern, const string& id);
string routeBlock(const Args&, const string& condition);
string routePath(string path, bool doublePrefix);

struct ListenError : std::runtime_error {
    // Bind errors 21..23 match Fault in cpu/src/files.rs.
    enum Code { Busy = 21, Denied, Unavailable, Bind, InvalidHost, SamePort };

    Code code;
    string key, port;

    ListenError(Code code, string key, string port = {})
        : std::runtime_error("Cannot listen on --" + key + (port.empty() ? "" : " " + port)),
          code(code), key(std::move(key)), port(std::move(port)) {}
};

int listenPort(const Args&, bool stats = false);
bool conflictingPorts(const Args&);
string listener(const Args&, bool stats = false);
string endpoint(const Args&, bool stats = false);
fs::path executable(const fs::path&);
void atomic_write(const fs::path&, const string&, bool durable = false);
} // namespace desktop
