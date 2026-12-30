#include "model.h"
#include "serve/serve_options.h"
#include "product/option_layers.h"
#include "product/post_thinking_options.h"
#include "product/steering_options.h"
#include "product/speculative_options.h"
#include "product/tensor_split_options.h"
#include <charconv>
#include <cmath>
#include <algorithm>
#include <fstream>
#include <sstream>

namespace desktop {
namespace {
using namespace ninfer;

product::CommandLine readLayer(const fs::path& file) {
    auto name          = utf8(file);
    const char* args[] = {"ninfer-serve", "--config", name.c_str()};
    try {
        return product::read_command_line(3, args, product::PositionalArtifact::Taken);
    } catch (const std::invalid_argument& e) {
        // A JSON syntax diagnostic can contain part of an unfinished key or token.
        if (string(e.what()).find("invalid launch JSON:") != string::npos)
            throw ParserError("Invalid launch JSON: " + name,
                              "Проверьте формат JSON в файле настроек.", name);
        throw ParserError(e.what(), "Проверьте файл настроек", name);
    }
}

void append(Profile& dst, const Catalog& catalog, const string& key, const string& value,
            Args* sources = nullptr) {
    // INI may repeat a switch. Disabling CPU placement does not turn off
    // Vision enabled by the earlier switch that the profile will replace.
    if (key == "vision-cpu" && value == "off" && dst.vision().enabledBy == key) {
        append(dst, catalog, "vision", "on");
        if (sources && sources->contains(key)) (*sources)["vision"] = sources->at(key);
    }
    checkInput(value.find('\0') == string::npos, "Проверьте значение параметра.", "--" + key);
    if (key == "ngram-table" || key == "no-ngram-table") {
        const string opposite = key == "ngram-table" ? "no-ngram-table" : "ngram-table";
        dst.values.erase(opposite);
        std::erase(dst.order, opposite);
    }
    if (catalog.options.at(key).repeat()) {
        checkInput(value.find_first_of("\r\n") == string::npos, "Проверьте значение параметра.",
                   "--" + key);
        if (dst.values.contains(key)) dst.values[key] += "\n";
        dst.values[key] += value;
    } else {
        std::erase(dst.order, key);
        dst.values[key] = value;
    }
    dst.order.push_back(key);
}

template <class Accept>
void decode(const Catalog& schema, const Strings& args, Accept accept) {
    for (size_t i = 0; i < args.size(); ++i) {
        checkInput(args[i].starts_with("--"), "Проверьте файл настроек");
        auto key = args[i].substr(2);
        if (key == "vram-headroom-mib") key = "kv-headroom-mib";
        bool neg = key.starts_with("no-") && !schema.options.contains(key);
        if (neg) key.erase(0, 3);
        checkInput(schema.options.contains(key), "Неизвестный параметр запуска", "--" + key);
        const auto& opt = schema.options.at(key);
        checkInput(!neg || opt.kind == "switch", "Проверьте значение параметра.", "--no-" + key);
        string v = neg ? "off" : "on";
        if (opt.kind == "switch" || opt.kind == "flag") {
            if (i + 1 < args.size() && !args[i + 1].starts_with("--")) throw OptionError(opt);
        } else {
            checkInput(i + 1 < args.size(), "Укажите значение параметра.", "--" + key);
            v = args[++i];
            if (opt.kind == "START END") {
                std::istringstream range(v);
                string first, last, extra;
                range >> first;
                if (!(range >> last)) {
                    checkInput(i + 1 < args.size(), "Введите два номера через пробел. Первый слой "
                                                    "от 1, последний не меньше первого.");
                    last = args[++i];
                }
                checkInput(!(range >> extra), "Введите два номера через пробел. Первый слой от 1, "
                                              "последний не меньше первого.");
                v = first + " " + last;
            }
        }
        accept(key, v, i);
    }
}

string absoluteFile(const fs::path& dir, const string& file, bool hub = false) {
    if (file.empty() || path(file).is_absolute()) return file;
    const auto full = dir / path(file);
    std::error_code ec;
    const auto repo = file.substr(0, file.find(':'));
    if (hub && !repo.starts_with(".") && std::count(repo.begin(), repo.end(), '/') == 1 &&
        (file != repo || !repo.ends_with(".ninfer")) && !fs::exists(full, ec))
        return file;
    return utf8(full);
}

string absoluteValue(const Option& o, const fs::path& dir, const string& value) {
    if (o.name == "loop-adapter") return absoluteFile(dir, value, true);
    if (o.kind == "PATH" || o.kind == "FILE" || o.kind == "DIR") return absoluteFile(dir, value);
    if (o.name == "graft") {
        auto sep = value.find('=');
        if (sep != string::npos)
            return value.substr(0, sep + 1) + absoluteFile(dir, value.substr(sep + 1));
    }
    if (o.name == "lora" || o.name == "control-vector" || o.name == "lora-scaled" ||
        o.name == "control-vector-scaled") {
        string result;
        for (auto& entry : split(value, ',')) {
            auto pos = o.name.ends_with("-scaled") ? entry.rfind(':') : string::npos;
            if (!result.empty()) result += ',';
            result += absoluteFile(dir, entry.substr(0, pos));
            if (pos != string::npos) result += entry.substr(pos);
        }
        return result;
    }
    return value;
}

void compactOrder(Profile& profile) {
    if (std::is_sorted(profile.order.begin(), profile.order.end())) profile.order.clear();
}
} // namespace

namespace {
struct Declaration {
    string syntax, description;
    Strings choices;
    char scalar = 0;

    void readModes() {
        // A single numeric placeholder can occur on either side of named
        // alternatives. Literal numbers in a closed list are modes, but
        // never let them bypass the bounds of an open numeric domain.
        if (syntax.empty() || syntax.ends_with('|')) return;
        Strings names;
        char number = 0;
        for (const auto& token : split(syntax, '|')) {
            if (token == "N" || token == "F" || token == "X") {
                if (number) return;
                number = token.front();
            } else {
                if (token.empty() || token.starts_with('-') ||
                    token.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789-_") !=
                        string::npos)
                    return;
                names.push_back(token);
            }
        }
        if (!number && names.size() < 2) return;
        if (number && std::any_of(names.begin(), names.end(), [](const string& name) {
                return name.front() < 'a' || name.front() > 'z';
            }))
            return;
        scalar  = number;
        choices = std::move(names);
    }
};

using Declarations = std::map<string, Declaration>;

Declarations declarations(const string& text) {
    // Match option declarations, never mentions in continuation lines or examples.
    Declarations entries;
    std::istringstream input(text);
    string line;
    while (std::getline(input, line)) {
        if (line.ends_with('\r')) line.pop_back();
        if (!line.starts_with("  --")) continue;
        auto end = line.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789-", 4);
        if (end != string::npos && line[end] != ' ' && line[end] != ',' && line[end] != '\r')
            continue;
        auto key = line.substr(4, end - 4);
        if (key.empty() || key.front() == '-' || key.size() > 96) continue;
        auto& entry       = entries[key];
        entry.description = line.substr(2);
        if (end == string::npos) {
            entry.syntax = "flag";
            continue;
        }
        if (line[end] != ' ') continue;
        auto& token = entry.syntax;
        token       = line.substr(end + 1, line.find_first_of(" \t\r", end + 1) - end - 1);
        if (token.empty()) {
            if (line.find_first_not_of(' ', end) != string::npos) token = "flag";
            continue;
        }
        // Some switches share a declaration, e.g. --embedding-q4 | --embedding-q6.
        if (token == "|" && line.compare(end, 5, " | --") == 0) {
            const auto start = end + 5;
            const auto last =
                line.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789-", start);
            auto second = line.substr(start, last - start);
            if (!second.empty() && second.front() != '-' && second.size() <= 96 &&
                (last == string::npos || line.compare(last, 2, "  ") == 0)) {
                entry.syntax    = "flag";
                entries[second] = entry;
            }
            continue;
        }
        // With two operands the first word is not a scalar declaration.
        const auto pos = end + 1 + token.size();
        if (pos + 1 < line.size() && line[pos] == ' ' &&
            std::string_view("ABCDEFGHIJKLMNOPQRSTUVWXYZ[<").find(line[pos + 1]) !=
                std::string_view::npos) {
            entry.syntax = "unsupported";
            continue;
        }
        entry.readModes();
    }
    return entries;
}
} // namespace

ServerHelp ServerHelp::read(const fs::path& folder, const Catalog& catalog) {
    ServerHelp result;
    if (folder.empty()) return result;
    // Portable launchers print the packaged command help before CUDA selection.
    std::ifstream calibration(folder / "help" / "ninfer-calibrate.txt", std::ios::binary);
    char usage[1024]{};
    if (calibration.getline(usage, sizeof usage)) {
        const std::string_view line(usage);
        result.reportPreview =
            line.starts_with("usage: ") && line.find("[--print|--print-report]") != line.npos;
    }
    const auto file = folder / "help" / "ninfer-serve.txt";
    std::error_code ec;
    if (!fs::is_regular_file(file, ec)) return result;
    const auto bytes = fs::file_size(file, ec);
    if (ec || !bytes || bytes > (1U << 20)) return result;
    string text(bytes, '\0');
    std::ifstream input(file, std::ios::binary);
    if (!input.read(text.data(), bytes) || !text.starts_with("usage: ") ||
        text.find("\nNOTES") == string::npos)
        return result;
    for (auto section : {"\nMODEL & CONTEXT", "\nNETWORK & LIMITS", "\nLOGGING"})
        if (text.find(section) == string::npos) return result;
    const auto installed = declarations(text);
    for (auto key : {"help", "version", "max-context", "port", "log-level"})
        if (!installed.contains(key)) return result;
    static const auto current = declarations(ninfer::serve::serve_usage_text("ninfer-serve"));
    result.recognized         = true;
    for (const auto& [key, option] : catalog.options) {
        if (option.packageOnly()) continue;
        auto find = [&](const Declarations& list) {
            auto pos = list.find(key);
            if (pos == list.end() && option.kind == "switch") pos = list.find("no-" + key);
            return pos;
        };
        auto expected = find(current);
        if (expected == current.end()) continue;
        auto actual = find(installed);
        if (actual == installed.end()) {
            result.absent.emplace(key, Strings{});
        } else if (expected->second.scalar != actual->second.scalar &&
                   (actual->second.scalar || !actual->second.choices.empty() ||
                    actual->second.syntax == "flag" || actual->second.syntax == "PATH" ||
                    actual->second.syntax == "FILE" || actual->second.syntax == "DIR")) {
            // A new operand type invalidates the editor itself, even when
            // one of the old modes is still present. Keep the saved spelling.
            result.absent.emplace(key, Strings{});
            result.syntax[key] = actual->second.syntax;
        } else if (expected->second.scalar == actual->second.scalar &&
                   (expected->second.scalar ||
                    (!actual->second.choices.empty() && !expected->second.choices.empty()))) {
            const auto& available = actual->second.choices;
            for (const auto& choice : expected->second.choices)
                if (std::find(available.begin(), available.end(), choice) == available.end())
                    result.absent[key].push_back(choice);
            if (option.fixedChoices() ||
                (expected->second.scalar && option.numeric() != Option::Numeric::Text &&
                 !option.identifier())) {
                auto known = split(option.kind, '|');
                for (const auto& choice : available) {
                    const auto& original = expected->second.choices;
                    if (std::find(original.begin(), original.end(), choice) == original.end() &&
                        std::find(known.begin(), known.end(), choice) == known.end())
                        result.added[key].push_back(choice);
                }
            }
            if (result.absent.contains(key) || result.added.contains(key))
                result.syntax[key] = actual->second.syntax;
        }
    }
    auto label = [&](const string& key) {
        Strings text{key};
        for (const auto& translation : catalog.labels.at(key)) text.push_back(translation);
        return text;
    };
    const bool negatable = text.find("Every switch below also takes a --no- form") != string::npos;
    for (const auto& [declared, entry] : installed) {
        auto key            = declared;
        const bool negative = key.starts_with("no-") && key.size() > 3;
        const auto other    = installed.find(negative ? key.substr(3) : "no-" + key);
        const bool paired   = other != installed.end() && other->second.syntax == "flag";
        const bool toggle   = entry.syntax == "flag" && (negatable || paired);
        if (negative && toggle) {
            if (paired) continue;
            key.erase(0, 3);
        }
        if (current.contains(declared) || current.contains(key) || key == "model" ||
            key == "artifact" || key == "vram-headroom-mib")
            continue;
        auto known = catalog.options.find(key);
        if (known != catalog.options.end() && !known->second.packageOnly()) continue;
        if (key.starts_with("no-") && catalog.options.contains(key.substr(3)) &&
            catalog.options.at(key.substr(3)).kind == "switch")
            continue;
        Option option;
        option.name  = key;
        option.group = "Server package";
        option.kind  = entry.syntax;
        // Never infer that arbitrary text, paths or multiple operands are safe
        // to expose in profiles from a fragment of command help.
        if (entry.choices.empty() && option.kind != "flag" && option.kind != "N" &&
            option.kind != "F")
            option.kind = "unsupported";
        if (entry.scalar && option.numeric() == Option::Numeric::Text) option.kind = "unsupported";
        if (toggle) option.kind = "switch";
        option.help   = entry.description;
        option.titles = label(option.kind == "unsupported"      ? "Параметр"
                              : option.kind == "flag"           ? "Включить при запуске"
                              : option.fixedChoices() || toggle ? "Выбор режима"
                              : option.numeric() == Option::Numeric::Integer ? "Целое число"
                                                                             : "Число");
        for (const auto& choice : split(option.kind, '|')) {
            if (choice == "auto") option.choiceTitles[choice] = label("Авто");
            if (choice == "on") option.choiceTitles[choice] = label("Вкл.");
            if (choice == "off") option.choiceTitles[choice] = label("Выкл.");
        }
        if (toggle) {
            option.choiceTitles["on"]  = label("Вкл.");
            option.choiceTitles["off"] = label("Выкл.");
        }
        option.baseTitle = label("Задаёт сервер");
        option.hint      = label("Параметр из справки установленного сервера");
        option.details   = label(
            option.kind == "unsupported"
                ? "Для этого формата обновите приложение. Синтаксис указан в исходной справке."
                : "Значение проверит установленный сервер. Сброс убирает аргумент из команды.");
        result.extra.emplace(key, std::move(option));
    }
    return result;
}

bool Option::fromPackage(const string& value) const {
    return packageOnly() ||
           std::find(addedChoices.begin(), addedChoices.end(), value) != addedChoices.end();
}

Strings Option::modes() const {
    if (kind == "switch") return {"on", "off"};
    Strings result;
    if (kind.find('|') != string::npos)
        for (auto& mode : split(kind, '|'))
            if (!mode.empty() && ((mode.front() >= 'a' && mode.front() <= 'z') ||
                                  (mode.front() >= '0' && mode.front() <= '9')))
                result.push_back(std::move(mode));
    result.insert(result.end(), addedChoices.begin(), addedChoices.end());
    return result;
}

void ServerHelp::apply(Catalog& schema) const {
    std::erase_if(schema.options, [](const auto& row) { return row.second.packageOnly(); });
    for (auto& [key, option] : schema.options) {
        option.addedChoices.clear();
        if (auto i = added.find(key); i != added.end()) option.addedChoices = i->second;
    }
    schema.options.insert(extra.begin(), extra.end());
}

bool ServerHelp::listed(const string& key, const string& value) const {
    auto it = absent.find(key);
    if (it == absent.end()) return true;
    const auto& choices = it->second;
    return !choices.empty() && std::find(choices.begin(), choices.end(), value) == choices.end();
}

Strings ServerHelp::unlisted(const Args& values) const {
    Strings keys;
    for (const auto& [key, choices] : absent) {
        auto it = values.find(key);
        if (it != values.end() && (choices.empty() || std::find(choices.begin(), choices.end(),
                                                                it->second) != choices.end()))
            keys.push_back(key);
    }
    return keys;
}

Strings vectorLayers(const string& text) {
    std::istringstream input(text);
    string first, last, extra;
    if (!(input >> first >> last) || (input >> extra)) return {};
    try {
        ninfer::product::SteeringFlags flags;
        const auto value = first + " " + last;
        ninfer::product::parse_steering_flag(
            "--control-vector-layer-range", [&] { return value; }, flags);
    } catch (const std::invalid_argument&) { return {}; }
    return {first, last};
}

// These fields use server syntax even with a regional decimal comma. Only
// return fixed messages here. Parser exceptions can contain the user's input.
const char* Option::compoundError(const string& value) const {
    using namespace ninfer;
    if (fromPackage(value)) return nullptr;
    try {
        if (name == "stage-layers") {
            serve::parse_stage_layers(value);
        } else if (name == "tensor-split") {
            product::parse_tensor_split(value);
        } else if (name == "batch-draft-tokens") {
            (void)product::parse_batch_draft_tokens(value);
        } else if (name == "post-thinking-sampler") {
            SamplingOverrides parsed;
            if (value.find('\n') == string::npos)
                product::apply_post_thinking_sampler(value, parsed);
            else
                for (const auto& entry : split(value, '\n'))
                    product::apply_post_thinking_sampler(entry, parsed);
        }
    } catch (const std::invalid_argument&) {
        if (name == "stage-layers")
            return "Укажите целые числа от 1 через запятую, например 16,24.";
        if (name == "tensor-split")
            return "Разделите доли запятыми, например 2,1. Для дробей используйте точку. Ноль "
                   "допустим только в начале списка для DeepSeek-V4.1.";
        if (name == "batch-draft-tokens")
            return "Укажите целые числа от 0 до 15 через запятую, например 4,2,0.";
        return "Проверьте имена и пределы полей. Используйте точку для дробей и запятые между "
               "полями.";
    }
    return nullptr;
}

bool Option::equivalent(const string& a, const string& b) const {
    if (a == b) return true;
    if (a.find('\0') != string::npos || b.find('\0') != string::npos) return false;
    auto number = []<typename T>(const string& text, T& out) {
        const auto* end   = text.data() + text.size();
        auto [pos, error] = std::from_chars(text.data(), end, out);
        return error == std::errc{} && pos == end;
    };
    if (numeric() == Numeric::Integer) {
        uint64_t x, y;
        return number(a, x) && number(b, y) && x == y;
    }
    if (numeric() == Numeric::Real) {
        double x, y;
        return number(a, x) && number(b, y) && std::isfinite(x) && x == y;
    }
    try {
        using namespace ninfer;
        if (name == "devices") return serve::parse_device_list(a) == serve::parse_device_list(b);
        if (name == "copies") {
            const auto one = serve::parse_copies(a), two = serve::parse_copies(b);
            return std::equal(one.begin(), one.end(), two.begin(), two.end(),
                              [](const auto& x, const auto& y) {
                                  return serve::parse_device_list(x) == serve::parse_device_list(y);
                              });
        }
        if (name == "stage-layers")
            return serve::parse_stage_layers(a) == serve::parse_stage_layers(b);
        if (name == "tensor-split")
            return product::parse_tensor_split(a) == product::parse_tensor_split(b);
        if (name == "batch-draft-tokens")
            return product::parse_batch_draft_tokens(a) == product::parse_batch_draft_tokens(b);
        if (name == "post-thinking-sampler") {
            // A separate flag can change one field between two occurrences.
            // Compare each occurrence in place, keeping omitted values distinct from zero.
            auto first = split(a, '\n'), second = split(b, '\n');
            return std::equal(first.begin(), first.end(), second.begin(), second.end(),
                              [](const string& left, const string& right) {
                                  SamplingOverrides x, y;
                                  product::apply_post_thinking_sampler(left, x);
                                  product::apply_post_thinking_sampler(right, y);
                                  return x.temperature == y.temperature && x.top_p == y.top_p &&
                                         x.top_k == y.top_k && x.min_p == y.min_p &&
                                         x.presence_penalty == y.presence_penalty &&
                                         x.frequency_penalty == y.frequency_penalty;
                              });
        }
        if (name == "control-vector-layer-range") {
            const auto first = vectorLayers(a), second = vectorLayers(b);
            return !first.empty() &&
                   std::equal(first.begin(), first.end(), second.begin(), second.end(),
                              [&](const string& x, const string& y) {
                                  uint64_t m, n;
                                  return number(x, m) && number(y, n) && m == n;
                              });
        }
    } catch (const std::invalid_argument&) {
        // A malformed draft must remain visible and editable.
        return false;
    }
    return false;
}

namespace {
// Aliases write to the same setting. The two compound switches below
// also set fields that can be supplied separately on the command line.
string orderGroup(const string& key) {
    auto setting = ninfer::serve::serve_option_setting(key);
    if (setting.starts_with("post-thinking-")) return "post-thinking";
    if (setting == "vision-residency") return "vision";
    return setting;
}
} // namespace

ProfileChanges Profile::changes(const Catalog& catalog, const Profile& baseline,
                                Compare mode) const {
    ProfileChanges diff;
    diff.model     = model != baseline.model;
    diff.directory = directory != baseline.directory;
    for (const auto& [key, value] : values) {
        auto old = baseline.values.find(key);
        if (old != baseline.values.end()) {
            if (value == old->second || (secret(key) && mode == Compare::Saved)) continue;
            auto opt = catalog.options.find(key);
            if (opt != catalog.options.end() && opt->second.equivalent(value, old->second))
                continue;
        }
        diff.keys.push_back(key);
    }
    for (const auto& [key, value] : baseline.values)
        if (!values.contains(key)) diff.keys.push_back(key);

    if (order != baseline.order) {
        // A reordering only matters within a setting. Compare occurrences
        // present on both sides. Otherwise adding or removing a row could
        // count twice, or moving an independent --port could demand a restart.
        const auto now = entries(catalog), then = baseline.entries(catalog);
        auto common = [](const Entries& one, const Entries& other) {
            std::map<string, Strings> groups;
            std::map<string, size_t> remaining;
            for (const auto& [key, value] : other) ++remaining[key];
            for (const auto& [key, value] : one) {
                if (remaining[key] == 0) continue;
                --remaining[key];
                groups[orderGroup(key)].push_back(key);
            }
            // The individual sampler fields and ordinary vision settings
            // commute unless a compound flag also writes to those fields.
            if (auto it = groups.find("vision"); it != groups.end()) {
                auto& keys = it->second;
                if (std::find(keys.begin(), keys.end(), "vision-cpu") == keys.end())
                    std::erase(keys, "vision");
            }
            if (auto it = groups.find("post-thinking"); it != groups.end()) {
                auto& keys = it->second;
                if (std::find(keys.begin(), keys.end(), "post-thinking-sampler") == keys.end() &&
                    std::find(keys.begin(), keys.end(), "post-thinking") == keys.end())
                    keys.clear();
            }
            return groups;
        };
        const auto current = common(now, then);
        for (const auto& [group, saved] : common(then, now)) {
            const auto& actual = current.at(group);
            if (saved == actual) continue;
            diff.savedOrder.insert(diff.savedOrder.end(), saved.begin(), saved.end());
            diff.currentOrder.insert(diff.currentOrder.end(), actual.begin(), actual.end());
        }
    }
    return diff;
}

bool Configuration::pinned(const Option& option, const string& value,
                           const string& baseline) const {
    return baselineKnown && !secret(option.name) &&
           std::find(reordered.begin(), reordered.end(), option.name) == reordered.end() &&
           option.equivalent(value, baseline);
}

void State::revertOrder(const Catalog& catalog, const Strings& sequence) {
    // Restore only the shared slots. Leave other settings and new
    // occurrences in their current positions.
    std::map<string, Strings> slots;
    std::map<string, size_t> remaining;
    for (auto it = sequence.rbegin(); it != sequence.rend(); ++it) {
        slots[orderGroup(*it)].push_back(*it);
        ++remaining[*it];
    }
    Strings order;
    for (const auto& [key, value] : draft.entries(catalog)) {
        if (remaining[key]) {
            --remaining[key];
            auto& group = slots.at(orderGroup(key));
            order.push_back(group.back());
            group.pop_back();
        } else
            order.push_back(key);
    }
    draft.order = std::move(order);
    compactOrder(draft);
}

void State::revertOption(const Catalog& catalog, const string& key) {
    const auto& saved = profiles.at(active).values;
    auto& args        = draft.values;
    if (!saved.contains(key)) {
        args.erase(key);
        return;
    }
    const auto count = [&](const Args& values) {
        auto it = values.find(key);
        return it == values.end() ? 0 : 1 + std::count(it->second.begin(), it->second.end(), '\n');
    };
    const bool restoringSlots = count(args) != count(saved);
    if (key == "ngram-table") args.erase("no-ngram-table");
    if (key == "no-ngram-table") args.erase("ngram-table");
    args[key] = saved.at(key);
    if (restoringSlots) {
        auto sequence    = changes(catalog).savedOrder;
        const auto group = orderGroup(key);
        std::erase_if(sequence, [&](const string& other) { return orderGroup(other) != group; });
        if (!sequence.empty()) revertOrder(catalog, sequence);
    }
}

namespace {
Profile::Entries ordered(const Strings& order, std::map<string, Strings> rows) {
    Profile::Entries result;
    auto take = [&](const string& key) {
        auto& list = rows.at(key);
        result.emplace_back(key, std::move(list.back()));
        list.pop_back();
    };
    for (const auto& key : order)
        if (rows.contains(key) && !rows.at(key).empty()) take(key);
    for (const auto& [key, list] : rows)
        while (!list.empty()) take(key);
    return result;
}

} // namespace

Profile::Entries Profile::entries(const Catalog& schema) const {
    std::map<string, Strings> rows;
    for (const auto& [key, val] : values) {
        auto& list = rows[key];
        list       = schema.options.contains(key) && schema.options.at(key).repeat() && !val.empty()
                         ? split(val, '\n')
                         : Strings{val};
        std::reverse(list.begin(), list.end());
    }
    return ordered(order, std::move(rows));
}

Profile::Vision Profile::vision() const {
    // The CPU switch writes two settings. A later placement can override
    // CPU execution while leaving the tower enabled.
    std::map<string, Strings> rows;
    for (auto key : {"vision", "vision-cpu", "vision-offload", "vision-residency"})
        if (auto it = values.find(key); it != values.end()) rows[key] = {it->second};
    Vision result;
    for (const auto& [key, value] : ordered(order, std::move(rows))) {
        if (key == "vision") {
            result.enabledBy = value == "on" ? key : "";
        } else if (key == "vision-cpu") {
            if (value == "on") result.enabledBy = key;
            result.cpuBy = value == "on" ? key : "";
        } else {
            result.cpuBy = value == "cpu" ? key : "";
        }
    }
    return result;
}

Profile Profile::absolute(const Catalog& schema) const {
    if (directory.empty()) return *this;
    checkInput(directory.is_absolute(), "Укажите полный путь к существующей рабочей папке.",
               utf8(directory));
    Profile result;
    result.model = absoluteFile(directory, model, true);
    for (const auto& [key, val] : entries(schema))
        append(result, schema, key, absoluteValue(schema.options.at(key), directory, val));
    compactOrder(result);
    return result;
}

void Profile::import(const Catalog& schema, const fs::path& file) {
    auto parsed = readLayer(file);
    Profile next;
    next.model = parsed.artifact.value_or("");
    decode(
        schema, parsed.layers.front().arguments,
        [&](const string& key, const string& value, size_t) { append(next, schema, key, value); });
    if (parsed.cuda_backend) next.values["cuda-backend"] = *parsed.cuda_backend;
    compactOrder(next);
    next.directory = fs::absolute(file).parent_path();
    auto expanded  = next.absolute(schema);
    if (expanded.values == next.values && expanded.model == next.model) next.directory.clear();
    next.argv(schema);
    *this = std::move(next);
}

Configuration Profile::resolve(const Catalog& schema, bool preview) const {
    using namespace ninfer;
    Configuration out;
    auto& result     = out.effective;
    result.directory = directory;
    if (!directory.empty())
        checkInput(directory.is_absolute() && fs::is_directory(directory),
                   "Укажите полный путь к существующей рабочей папке.", utf8(directory));
    product::CommandLine command;
    command.program = "ninfer-serve";
    // The parser opens these files itself. Resolve them without changing the GUI process cwd.
    bool router = false;
    // Keep scalar additions outside the embedded parser. The actual command and
    // config files still go to the installed server unchanged. Track the winning
    // layer so preview, restart checks and export see the same effective value.
    std::map<string, product::LayeredOption> extensions;
    auto addLayer = [&](product::ArgumentLayer layer) {
        auto& args = layer.arguments;
        size_t first = 0, write = 0;
        decode(schema, args, [&](const string& key, const string& value, size_t index) {
            const size_t start = first;
            first              = index + 1;
            const auto& option = schema.options.at(key);
            if (option.fromPackage(value)) {
                Profile check;
                check.values[key] = value;
                auto tokens       = check.argv(schema);
                extensions[key]   = {command.layers.size(), key, std::move(tokens)};
                return;
            }
            if (const auto* error = option.compoundError(value))
                throw OptionError(option, {}, error);
            extensions.erase(key);
            router |= key == "models-dir" || key == "models-preset";
            if (!directory.empty() && (key == "prefix-cache-file" || key == "ui-config-file"))
                args[index] = absoluteFile(directory, value);
            for (size_t i = start; i <= index; ++i, ++write)
                if (write != i) args[write] = std::move(args[i]);
        });
        args.resize(write);
        command.layers.push_back(std::move(layer));
    };
    for (const auto& file : split(get(values, "config"), '\n')) {
        auto parsed = readLayer(directory / path(file));
        if (parsed.artifact) {
            checkInput(parsed.artifact->find('\0') == string::npos,
                       "Укажите полный путь к файлу модели.");
            command.artifact = parsed.artifact;
            out.modelSource  = file;
        }
        if (parsed.cuda_backend) {
            result.values["cuda-backend"] = *parsed.cuda_backend;
            out.sources["cuda-backend"]   = file;
        }
        addLayer(std::move(parsed.layers.front()));
    }
    if (!model.empty()) {
        command.artifact = model;
        out.modelSource.clear();
    }
    result.model  = command.artifact.value_or("");
    auto evaluate = [&](bool base) {
        auto input = command;
        // Allow editing a profile before choosing a model.
        if ((base || preview) && !input.artifact && !router) input.artifact.emplace();
        std::vector<product::LayeredOption> selected;
        try {
            serve::parse_serve_options(input, &selected);
        } catch (const product::OptionConflict& e) {
            if (e.settings() == Strings{"stats-port", "port"})
                throw ListenError(ListenError::SamePort, "stats-port");
            string keys;
            for (const auto& key : e.settings()) keys += (keys.empty() ? "--" : " · --") + key;
            throw ParserError(e.what(), "Проверьте сочетание параметров.", keys);
        } catch (const std::invalid_argument& e) {
            const string diagnostic = e.what();
            // The JSON parser includes bytes read before the syntax error. Neither the
            // localized message nor the optional diagnostic should display those bytes.
            if (diagnostic.starts_with("--ui-config-file:")) {
                const auto syntax = diagnostic.find(": [json.exception.");
                if (syntax != string::npos)
                    throw ParserError(diagnostic.substr(0, syntax) + ": Invalid JSON",
                                      "Проверьте формат JSON в файле настроек.",
                                      diagnostic.substr(0, syntax));
                throw ParserError(diagnostic, "Проверьте файл настроек", "--ui-config-file");
            }
            if (diagnostic.starts_with("--")) {
                const auto key = diagnostic.substr(2, diagnostic.find_first_of(" :\t\n", 2) - 2);
                if (schema.options.contains(key))
                    throw ParserError(diagnostic, "Проверьте значение параметра.", "--" + key);
            }
            if (!input.artifact && !router)
                throw ParserError(e.what(),
                                  "Выберите модель или задайте папку либо список моделей.",
                                  "--models-dir · --models-preset");
            if (input.artifact && !input.artifact->empty() && router)
                throw ParserError(e.what(), "Для маршрутизации очистите путь к отдельной модели.",
                                  "--models-dir · --models-preset");
            throw ParserError(e.what(), "Проверьте параметры запуска");
        }
        for (const auto& [key, extra] : extensions) {
            std::erase_if(selected, [&](const auto& opt) { return opt.setting == key; });
            selected.push_back(extra);
        }
        return selected;
    };
    if (preview && !command.layers.empty()) {
        Profile inherited;
        inherited.values     = result.values;
        out.inheritedSources = out.sources;
        try {
            for (const auto& opt : evaluate(true))
                decode(schema, opt.arguments, [&](const string& key, const string& v, size_t) {
                    append(inherited, schema, key, secret(key) ? "set" : v, &out.inheritedSources);
                    out.inheritedSources[key] = command.layers.at(opt.layer).source;
                });
            out.reordered = changes(schema, inherited).currentOrder;
            out.inherited = std::move(inherited.values);
        } catch (const std::exception&) {
            // Incomplete layers can depend on the command line. Do not invent a baseline.
            out.baselineKnown = false;
            out.inheritedSources.clear();
        }
    }
    Profile direct = *this;
    if (values.contains("cuda-backend")) {
        result.values["cuda-backend"] = values.at("cuda-backend");
        out.sources.erase("cuda-backend");
        direct.values.erase("cuda-backend");
    }
    auto arguments = direct.argv(schema, preview);
    if (!model.empty()) arguments.erase(arguments.begin());
    Strings flags;
    for (size_t i = 0; i < arguments.size(); ++i) {
        if (arguments[i] == "--config")
            ++i;
        else
            flags.push_back(arguments[i]);
    }
    addLayer({"", std::move(flags)});
    for (const auto& opt : evaluate(false)) {
        const auto& source = command.layers.at(opt.layer).source;
        decode(schema, opt.arguments, [&](const string& key, const string& v, size_t) {
            append(result, schema, key, preview && secret(key) ? "set" : v, &out.sources);
            if (!source.empty()) out.sources[key] = source;
        });
    }
    compactOrder(result);
    std::erase_if(out.sources, [&](auto& kv) { return !result.values.contains(kv.first); });
    if (result.values.contains("cuda-backend")) {
        const auto& backend = result.values.at("cuda-backend");
        checkInput(backend == "auto" || backend == "12" || backend == "13",
                   "Проверьте значение параметра.", "--cuda-backend");
    }
    return out;
}

void Profile::export_to(const Catalog& schema, const fs::path& file) const {
    for (const auto& source : split(get(values, "config"), '\n')) {
        std::error_code ec;
        checkInput(!fs::equivalent(directory / path(source), file, ec),
                   "Для экспорта выберите другой файл. Этот файл используется в профиле.",
                   utf8(file));
    }
    auto flat = values.contains("config") ? resolve(schema, true).effective : *this;
    flat      = flat.absolute(schema);
    flat.argv(schema, true);
    std::ostringstream text;
    auto put = [&](const string& k, const string& v) {
        checkInput(v.find_first_of("\r\n") == string::npos, "Значение должно занимать одну строку.",
                   "--" + k);
        text << k << " = \"" << v << "\"\n";
    };
    if (!flat.model.empty()) put("model", flat.model);
    for (auto& [k, item] : flat.entries(schema)) {
        if (secret(k)) continue;
        const auto& o = schema.options.at(k);
        if (o.kind == "switch" || o.kind == "flag")
            item = item == "on" ? "true" : "false";
        else if (k != "cuda-backend") {
            Strings probe;
            ninfer::product::append_config_option(probe, k, k, item);
            checkInput(probe.size() == 2,
                       "Формат настроек не позволяет сохранить это значение как текст.", "--" + k);
        }
        put(k, item);
    }
    atomic_write(file, text.str());
}
} // namespace desktop
