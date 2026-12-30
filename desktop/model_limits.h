#pragma once
#include "model.h"
#include <future>
#include <set>

namespace desktop {

struct ModelIssue {
    string key, reason;
    uint64_t limit = 0;
    bool warning   = false;
    bool fromHelp  = false;
};

struct ModelConflict : std::runtime_error {
    ModelIssue issue;

    explicit ModelConflict(const ModelIssue& problem)
        : std::runtime_error("--" + problem.key + ": " + problem.reason), issue(problem) {}
};

// Facts about the text component, never inferred from a file name or a catalog title.
struct ModelInfo {
    enum Family {
        Unknown,
        Qwen,
        QwenMoe,
        FlashNext,
        Qwen4,
        Gemma,
        Flint,
        DeepSeek,
        Inkling,
        Hy4,
        Mistral,
        Muse
    };

    Family family = Unknown;
    string name;
    uint64_t native = 0;
    std::set<string> components;
    std::map<string, uint64_t> blocks;
    uint64_t width = 0, vocab = 0, layers = 0, experts = 0;
    bool dmtp = false, wrongDraft = false, latent = false;
    bool actionModel = false;
    string draftKind;
    bool operator==(const ModelInfo&) const = default;

    bool known() const { return family != Unknown; }

    bool qwen35() const { return family == Qwen || family == QwenMoe; }

    bool qwen4() const { return family == FlashNext || family == Qwen4; }

    string baseline(const Option&, const Args&) const;
    bool accepts(const string& key, const string& value) const;
    uint64_t ceiling(const string& key, const Args& args) const;
    std::vector<ModelIssue> issues(const Profile&) const;
};

// Only the UI thread touches the cache. A worker owns the in-flight file and directory.
class ModelProbe {
    struct Result {
        string file;
        fs::file_time_type modified{};
        uintmax_t bytes = 0;
        string header;
        ModelInfo info;
    };

    struct Selection {
        string base, draft;

        explicit Selection(const Profile& p) : base(p.model), draft(get(p.values, "draft-model")) {}

        Selection()                             = default;
        bool operator==(const Selection&) const = default;
    };

    struct Pair {
        Result base, draft;

        bool matches(const Selection& s) const {
            return base.file == s.base && draft.file == s.draft;
        }

        ModelInfo combined() const;
    };

    Pair last;
    ModelInfo summary;
    std::future<Pair> pending;
    Selection requested;
    uint64_t next = 0;
    static Result inspect(const string&, const Result&);
    static Pair read(const Selection&, const Pair&);
public:
    bool poll(const Profile&, uint64_t now);
    const ModelInfo& current(const Profile&) const;
    // Re-check the entry before a launch or an interruption, also on a same-path update.
    void check(const Profile&);
};
} // namespace desktop
