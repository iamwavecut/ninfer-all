#include "window.h"
#include <algorithm>
#include <cmath>
#include <sstream>

namespace desktop {
namespace {
const Strings pages                   = {"Запуск сервера", "Изменения",   "Каталог моделей",
                                         "Обновления",     "Диагностика", "Профили",
                                         "Настройки",      "О программе", "Компоненты"};

// Keep the right edge fixed as counts grow. The returned edge bounds the adjacent label.
float countBadge(Scene& scene, const Palette& p, const Display* display, float right, float top,
                 size_t count) {
    const auto text = std::to_string(count);
    const auto advance =
        display ? display->advance(text, 12, scene.japanese, true) : textWidth(text, 12, true);
    const float width = std::max(24.f, std::ceil(advance) + 10);
    const float left  = right - width;
    const float inset = (width - advance) / 2;
    scene.box(left, top, width, 20, p.tint, 6);
    scene.text(left + inset, top + 3, width - inset, text, p.link, 12, true);
    return left;
}

// A newer package can add these modes to a setting with no built-in mode titles.
const char* commonMode(const string& value) {
    if (value == "auto") return "Авто";
    if (value == "on") return "Вкл.";
    if (value == "off") return "Выкл.";
    return nullptr;
}

// The compound sampler, individual fields and the switch can overwrite one
// another. Only an explicit edit changes which spelling takes precedence.
bool samplerPeers(const Profile& profile, const string& key) {
    auto answer = [](const string& name) {
        return name == "post-thinking" || name.starts_with("post-thinking-");
    };
    return answer(key) &&
           std::any_of(profile.values.begin(), profile.values.end(),
                       [&](const auto& pair) { return pair.first != key && answer(pair.first); });
}

void applyOption(Profile& profile, const Catalog& catalog, const string& key, string value) {
    profile.values[key] = std::move(value);
    if (!samplerPeers(profile, key)) return;
    // Keep every other flag and the edited option's own repetitions in order.
    auto entries = profile.entries(catalog);
    profile.order.clear();
    for (const auto& entry : entries)
        if (entry.first != key) profile.order.push_back(entry.first);
    profile.order.resize(entries.size(), key);
}

string commandPreview(const State& state, const Catalog& catalog) {
    auto quote = [](const string& arg) {
        string out = "'";
        for (auto c : arg) {
            if (c != '\'')
                out += c;
#ifdef _WIN32
            else
                out += "''";
#else
            else
                out += "'\\''";
#endif
        }
        return out + "'";
    };
    const auto& dir = state.draft.directory;
    string out;
#ifdef _WIN32
    if (!dir.empty())
        out = "Push-Location -LiteralPath " + quote(utf8(dir)) + " -ErrorAction Stop; try { ";
    out += "& ";
#else
    if (!dir.empty()) out = "cd " + quote(utf8(dir)) + " && ";
#endif
    out += state.server.empty() ? "ninfer-serve" : quote(utf8(executable(state.server)));
    for (auto& arg : state.draft.argv(catalog, true)) out += " " + quote(arg);
#ifdef _WIN32
    if (!dir.empty()) out += " } finally { Pop-Location }";
#endif
    return out;
}

bool onMonitor(const App& app) { return app.page == 4 && app.tab == App::Tab::Monitor; }
} // namespace

void App::nav(int next) {
    if (next == 6) {
        openSheet(Sheet::Settings);
        return;
    }
    if (sheet != Sheet::None) openSheet(Sheet::None);
    prepareReport = false;
    reportLines.clear();
    clearVersion();
    baseModel.clear();
    extras.clear();
    fromLibrary = false;
    page        = next;
    if (next == 4) {
        tab = Tab::Clients;
        routeGroup.clear();
        doublePrefix = statsPort = false;
        nextInterfaces = nextPreview = nextLog = 0;
    }
    scroll = destination = 0;
    focus                = -1;
    query.clear();
    group.clear();
    dirty = true;
}

void App::search(const string& title) {
    prompt(title, query, "Найти", [this] {
        query  = field.text();
        scroll = destination = 0;
    });
}

void App::heading(const string& label) {
    if (visible(38)) scene.text(left, y + 9, right - left, t(label), p.text, 15, true);
    y += 40;
}

void App::line(string label, string detail, string action, Action click, bool primary) {
    if (visible(63)) {
        float bw = std::clamp(textWidth(action, 13, true) + 32, 112.f, (right - left) * .45f);
        scene.box(left, y, right - left, 62, p.panel, 7);
        scene.text(left + 16, y + (detail.empty() ? 22 : 10), right - left - bw - 42,
                   std::move(label), p.text, 14, true);
        scene.text(left + 16, y + 34, right - left - bw - 42, std::move(detail), p.muted, 12);
        if (click)
            button(right - bw - 14, y + 14, bw, std::move(action), std::move(click), primary);
        else {
            scene.icon(right - bw, y + 23, CUI_ICON_CHECK, p.link, 16);
            scene.text(right - bw + 25, y + 22, bw - 32, std::move(action), p.link, 13, true);
        }
    }
    y += 65;
}

string App::optionBase(const Option& option, const Args& settings) {
    auto base = modelInfo().baseline(option, settings);
    return serverHelp.listed(option.name, base) ? base : string{};
}

string App::optionHint(const Option& option) const {
    auto syntax = serverHelp.changedSyntax(option.name);
    if (!syntax.empty()) {
        string labels;
        for (const auto& mode : split(syntax, '|')) {
            if (!labels.empty()) labels += " / ";
            if (mode == "N")
                labels += t("Целое число");
            else if (mode == "F" || mode == "X")
                labels += t("Число");
            else if (mode == "PATH")
                labels += t("Путь");
            else if (mode == "FILE")
                labels += t("Файл");
            else if (mode == "DIR")
                labels += t("Папка");
            else if (mode == "flag")
                labels += t("Включить при запуске");
            else
                labels += optionMode(option, mode);
        }
        return t("Синтаксис установленного сервера") + "   " + labels;
    }
    return option.hint.at(language);
}

string App::optionText(const Option& o, const string& value, const RegionalFormats& region) const {
    if (value.empty()) {
        if (!serverHelp.changedSyntax(o.name).empty()) return t("Задаёт сервер");
        return o.baseTitle.empty() ? t("Не задано") : o.baseTitle.at(language);
    }
    if (o.name == "device-profile") return modeTitle(value);
    if (o.name == "no-ngram-table" && value == "on") return t("Отключить при запуске");
    if (auto title = o.choiceTitles.find(value); title != o.choiceTitles.end())
        return title->second.at(language);
    if (auto title = commonMode(value); title && o.fromPackage(value)) return t(title);
    auto result = region.display(o, value);
    if (!o.base.empty() && !o.baseTitle.empty() && o.equivalent(value, o.base))
        result += " · " + o.baseTitle.at(language);
    return result;
}

string App::optionMode(const Option& option, const string& value) const {
    const auto entry = option.choiceTitles.find(value);
    if (entry == option.choiceTitles.end()) {
        if (auto title = commonMode(value)) return t(title) + " (" + value + ")";
        return value;
    }
    const auto title = optionText(option, value, formats);
    // Format names such as BF16 have the same spelling in every language.
    if (title == value || std::all_of(entry->second.begin(), entry->second.end(),
                                      [&](const auto& text) { return text == title; }))
        return value;
    return title + " (" + value + ")";
}

string App::optionLimits(const Option& o, const RegionalFormats& region, const Strings& buttons,
                         bool syntax) {
    if (!serverHelp.listed(o.name)) return {};
    const auto& info = modelInfo();
    if (o.name == "lookup-draft-tokens" && info.qwen35()) return t("Недоступно");
    if (o.packageOnly()) return o.kind == "unsupported" || o.fixedChoices() ? "" : o.kind;
    if (o.fixedChoices()) return {};
    if (o.name == "post-thinking-sampler") return t("Поля через запятую");
    if (o.name == "batch-draft-tokens") return "0–15   ·   " + t("Пример") + " 4,2,0";
    if (o.name == "stage-layers") return t("От 1") + "   ·   " + t("Пример") + " 16,24";
    if (o.name == "tensor-split") return t("Пример") + " 2,1";
    auto text = draftLaunch().limits(
        o, [&](uint64_t n) { return region.number(n); }, &info,
        [&](const string& value) {
            // The editor already displays these modes as named buttons.
            if (!serverHelp.listed(o.name, value) ||
                std::find(buttons.begin(), buttons.end(), value) != buttons.end())
                return string{};
            return syntax ? optionMode(o, value) : optionText(o, value, region);
        });
    if (o.name == "max-context" && !info.ceiling(o.name, draftSettings())) {
        if (info.native)
            return t("От 1") + " · " + t("Исходный контекст") + " " + region.number(info.native);
        return t("От 1") + " · " + t("максимум зависит от модели");
    }
    if (o.name == "prefill-chunk") {
        if (info.family == ModelInfo::DeepSeek) return "0–" + region.number(4096) + " · ×128";
        if (info.family == ModelInfo::Muse) return "0 / 512–" + region.number(4096) + " · ×128";
    }
    if (o.numeric() == Option::Numeric::Text) {
        static const Args types = {{"DIR", "Папка"},
                                   {"FILE", "Файл"},
                                   {"PATH", "Путь"},
                                   {"KEY", "Ключ"},
                                   {"NAME", "Имя"},
                                   {"SIZE", "Размер"},
                                   {"TEXT", "Текст"},
                                   {"MHZ", "МГц"},
                                   {"FNAME[,FNAME...]", "Пути через запятую"},
                                   {"FNAME[,...]", "Пути через запятую"},
                                   {"FNAME:SCALE[,...]", "Файл и вес через двоеточие"},
                                   {"START END", "Первый и последний слой"},
                                   {"PATH|OWNER/REPO[:FILE]", "Путь или репозиторий"}};
        if (text == "NAME=PATH") return t("Имя") + "=" + t("Путь");
        return types.contains(text) ? t(types.at(text)) : text;
    }
    return text;
}

Strings App::editorChoices(const Option& o) {
    const auto& key = o.name;
    auto choices    = o.modes();
    if (key == "max-context")
        choices.insert(choices.end(), {"8192", "16384", "32768", "65536", "131072"});
    if (key == "max-concurrency")
        for (int n : {1, 2, 4, 8, 16, 32, 64})
            if (n <= draftLaunch().lanes()) choices.push_back(std::to_string(n));
    const auto& info = modelInfo();
    if (key == "draft-tokens") {
        for (int n = 1; n <= 15; ++n) choices.push_back(std::to_string(n));
    }
    std::erase_if(choices, [&](const string& value) {
        return !serverHelp.listed(key, value) || !info.accepts(key, value) ||
               (o.numeric() != Option::Numeric::Text &&
                !draftLaunch().validNumber(o, value, &info));
    });
    if (key == "host") choices = {"127.0.0.1", "0.0.0.0", "::1"};
    if (key == "port") choices = {"8080", "9000", "11434"};
    return choices;
}

void App::editor(const string& key, bool customNumber) {
    if (!serverHelp.listed(key) && !serverHelp.changedSyntax(key).empty())
        return openReference(key);
    if (key == "config") return nav(9);
    if (key == "device-profile") {
        diagnosticsTab(Tab::GPU);
        return;
    }
    if (key == "devices" || key == "copies") {
        deviceGroup(key, my + 12);
        return;
    }
    if (key == "device") {
        deviceMenu(false, my + 12);
        return;
    }
    auto& o = catalog.options.at(key);
    const auto& info = modelInfo();
    auto v = get(state.draft.values, key);
    if (v.empty() && !secret(key)) v = get(draftSettings(), key);
    const auto base = optionBase(o, draftSettings());
    if (v.empty() && !base.empty() && info.accepts(key, base) &&
        (o.numeric() == Option::Numeric::Text || draftLaunch().validNumber(o, base, &info)))
        v = base;
    // A named mode is not a starting number. Do not copy its CLI token
    // into the field when the user explicitly requests a custom value.
    if (customNumber && o.numeric() != Option::Numeric::Text) {
        const auto modes = o.modes();
        if (std::find(modes.begin(), modes.end(), v) != modes.end()) v.clear();
    }
    editFormats = formats;
    prompt(
        key, editFormats.display(o, v, true),
        samplerPeers(state.draft, key) ? "Применить последним" : "Применить значение",
        [this, key] {
            Profile next = state.draft;
            if (secret(key) && field.text().empty()) return;
            if (field.text().empty()) return state.resetOptions({key});
            applyOption(next, catalog, key,
                        editFormats.argument(catalog.options.at(key), field.text()));
            if (key == "ngram-table" && !field.text().empty()) next.values.erase("no-ngram-table");
            next.argv(catalog, true);
            state.draft = std::move(next);
        },
        editorChoices(o), secret(key));
    editKey = key;
    if (key == "control-vector-layer-range")
        inputHint = [this] {
            return t("Введите два номера через пробел, например 2 8. Диапазон включает оба слоя и "
                     "действует на все векторы.");
        };
}

void App::row(const Option& o, bool first, bool last) {
    const bool full    = expert || page == 1;
    const float height = full ? 72 : 55;
    if (!visible(height)) {
        y += height + 1;
        return;
    }
    auto& values = state.draft.values;
    string k     = o.name;
    const auto firstTarget = targets.size();
    bool changed = values.contains(k);
    auto& effective = draftSettings();
    auto inherited  = preview.sources.contains(k);
    const auto& info    = modelInfo();
    auto base              = get(preview.inherited, k, optionBase(o, effective));
    const auto issue    = std::find_if(modelIssues.begin(), modelIssues.end(),
                                       [&](const ModelIssue& item) { return item.key == k; });
    const bool problem  = issue != modelIssues.end();
    auto value          = get(values, k, get(effective, k, base));
    const bool noVision = k == "vision" && value != "on" && !info.accepts(k, "on");
    const bool missing     = !serverHelp.listed(k);
    const bool disabled    = missing || o.kind == "unsupported" || noVision ||
                             (k == "lookup-draft-tokens" && info.qwen35() && !problem);
    if (secret(k))
        value = !changed && !inherited ? "—"
                : !value.empty()       ? "••••••"
                                       : t(k == "api-key" ? "Ввести ключ" : "Ввести токен");
    bool pinned            = changed && !previewFailed && preview.pinned(o, value, base);
    bool special   = k == "device" || k == "device-profile" || k == "devices" || k == "copies";
    auto modes             = o.numeric() != Option::Numeric::Text ? o.modes() : Strings{};
    std::erase_if(modes, [&](const string& mode) { return !serverHelp.listed(k, mode); });
    const bool mixed     = full && !modes.empty();
    const bool automatic = mixed && std::find(modes.begin(), modes.end(), "auto") != modes.end() &&
                           info.accepts(k, "auto");
    const bool placeholder = automatic && (value == "auto" || value.empty());
    const auto autoLabel   = automatic ? optionText(o, "auto", formats) : string{};
    const float autoWidth =
        automatic ? std::max(58.f, std::ceil(textWidth(autoLabel, 13, true)) + 20) : 0;
    const auto middle = !mixed        ? string{}
                        : placeholder ? t("Задать…")
                                      : optionText(o, value, formats);
    // Keep the menu arrow aligned. Make room on the left for translated modes
    // and grouped numbers, without pushing the option name off a small window.
    const float fieldWidth =
        special ? std::min(356.f, (right - left) * .45f)
        : mixed ? std::clamp(autoWidth + std::ceil(textWidth(middle, 13, true)) + 52, 202.f, 300.f)
                : 202.f;
    const float end = right - 52;
    const float x   = end - fieldWidth;
    const auto mid = y + height / 2;
    bool over      = mx >= left && mx < right && my >= y && my < y + height && modal.empty() &&
                     menuItems.empty();
    auto fill      = over ? (changed ? p.tint : p.raised) : changed ? p.edited : p.panel;
    scene.box(left, y, right - left, height, fill, first || last ? 9 : 0);
    if (first && !last) scene.box(left, y + height - 9, right - left, 9, fill);
    if (last && !first) scene.box(left, y, right - left, 9, fill);
    if (changed || problem)
        scene.box(left, y + 11, 3, height - 22, problem ? p.warning : p.accent, 2);
    const auto& name = o.titles.at(language);
    const auto room  = x - left - 26;
    float size       = 14;
    while (size > 12 && textWidth(name, size, true) > room) --size;
    scene.text(left + 17, y + (full ? 9 : 8), room, fit(name, room, size, true), p.text, size,
               true);
    auto pretty = [&](string v) {
        if (secret(k)) return v == o.base ? t("Не задано") : string("••••••");
        if (k == "device") return "GPU " + v;
        if (k == "devices" || k == "copies") return t("Не задано");
        return optionText(o, v, formats);
    };
    string original = t("По умолчанию");
    if (inherited)
        original = utf8(path(preview.sources.at(k)).filename());
    else if (previewFailed)
        original = t("Проверьте файл настроек");
    else if (!preview.baselineKnown)
        original = t("Из файла настроек");
    else if (changed || full) {
        if (preview.inherited.contains(k))
            original = utf8(path(preview.inheritedSources.at(k)).filename());
        original += " · " + pretty(base);
    }
    if (problem) {
        original = issueText(*issue);
        pinned   = false;
    }
    const bool standardModes = o.addedChoices.empty() && serverHelp.listed(k, "on") &&
                               serverHelp.listed(k, "off") &&
                               (o.binary() || serverHelp.listed(k, "auto"));
    const bool knownSwitch   = standardModes && o.binary() && (base == "on" || base == "off") &&
                               (value == "on" || value == "off");
    const bool editLabel =
        !disabled && (special || (!o.binary() && !o.fixedChoices() && o.kind != "flag"));
    if (full) {
        float shift = pinned ? 116 : 0;
        if (pinned) {
            scene.icon(left + 17, y + 52, CUI_ICON_CHECK, p.link, 13);
            scene.text(left + 36, y + 51, 99, t("Закреплено"), p.link, 12, true);
        }
        if (missing)
            original = t(serverHelp.changedSyntax(k).empty()
                             ? "Проверьте поддержку параметра в этой версии сервера."
                             : "Изменился формат параметра");
        else if (o.kind == "unsupported")
            original = t("Обновите приложение");
        else if (noVision)
            original = t("В этой модели нет модуля обработки изображений.");
        else if (disabled)
            original = t("Параметр несовместим с моделью.");
        scene.text(left + 17 + shift, y + 51, x - left - 24 - shift,
                   fit(original, x - left - 26 - shift, 12), problem ? p.warning : p.muted, 12);
    } else {
        string desc = optionHint(o);
        if (k == "max-context") desc = optionLimits(o, formats);
        bool unavailable = k == "device" && devices().devices.empty();
        if (unavailable) desc = t(devices().issue);
        bool showDefault = changed || inherited || (over && !unavailable);
        if (pinned) original = t("Закреплено") + "   ·   " + pretty(base);
        if (k == "host" && value != "127.0.0.1") desc = t("Адрес сервера");
        if (noVision) desc = t("В этой модели нет модуля обработки изображений.");
        if (problem) {
            desc        = original;
            showDefault = false;
        }
        float room      = x - left - 36;
        float hintWidth = showDefault ? std::min(room * .45f, textWidth(original, 12) + 8) : 0;
        scene.text(left + 17, y + 30, room - hintWidth, fit(desc, room - hintWidth - 4, 12),
                   p.muted, 12);
        if (showDefault)
            scene.endText(x - 18 - hintWidth, x - 18, mid - 8, fit(original, hintWidth - 1, 12),
                          p.muted, 12);
    }
    if (editLabel) hit(left, y, x - left, height, [this, k] { editor(k, true); }, "edit-" + k);
    if (missing || o.kind == "unsupported") {
        const auto label = changed || inherited ? pretty(value) : t("Недоступно");
        scene.endText(x, right - 54, mid - 8, fit(label, right - x - 56, 13), p.muted, 13);
    } else if (k == "config") {
        glyphButton(x, mid - 17, 202, CUI_ICON_LAYERS,
                    t("Файлы настроек") + " · " + number(split(get(values, k), '\n').size()),
                    [this] { nav(9); });
    } else if (special)
        gpuSetting(k, mid);
    else if (disabled)
        scene.endText(right - 248, right - 54, mid - 8, t("Недоступно"), p.muted, 13);
    else if (knownSwitch) {
        bool on     = value == "on";
        auto change = [this, k, on] { applyOption(state.draft, catalog, k, on ? "off" : "on"); };
        toggle(right - 94, mid - 12, on, change, k);
        scene.endText(right - 186, right - 106, mid - 8, t(on ? "Вкл." : "Выкл."),
                      on ? p.link : p.muted, 13);
    } else if (o.kind == "flag") {
        Action toggleFlag = [this, k, changed] {
            auto& args = state.draft.values;
            if (changed) {
                args.erase(k);
                return;
            }
            if (k == "no-ngram-table" && args.contains("ngram-table")) {
                if (!confirm("NInfer-all", args.at("ngram-table") + " → --no-ngram-table",
                             t("Отключить при запуске")))
                    return;
                args.erase("ngram-table");
            }
            args[k] = "on";
        };

        bool checked = changed || inherited;
        if (inherited) toggleFlag = [this] { nav(9); };
        scene.box(x, mid - 10, 20, 20,
                  checked           ? p.accent
                  : system.contrast ? p.text
                  : dark()          ? 0x48515d
                                    : 0xd7dfe9,
                  5);
        if (!checked && system.contrast) scene.box(x + 2, mid - 8, 16, 16, p.panel, 3);
        if (checked) scene.icon(x + 3, mid - 7, CUI_ICON_CHECK, p.onAccent, 15);
        const auto label = k == "no-ngram-table" ? t("Отключить при запуске")
                           : o.packageOnly()     ? t("Вкл.")
                           : k == "memory-plan"  ? t("Только расчёт")
                                                 : "--" + k;
        scene.text(x + 29, mid - 8, 173, label, p.text, 13);
        hit(left, y + 2, right - left - 50, height - 4, toggleFlag, k);
    } else if (standardModes && (o.kind == "auto|on|off" || o.binary())) {
        // An unknown default is not an explicit auto option. Both alternatives
        // stay available after the user picks one, until the source changes.
        const bool three    = !o.binary();
        const bool selected = o.choiceTitles.contains(value);
        const auto firstWidth =
            three ? std::max(64.f, textWidth(pretty("auto"), 13, true) + 18) : 0;
        const auto sideWidth = (194 - (three ? firstWidth + 2 : 0)) / 2;
        float bx = x + 3;
        scene.box(x, mid - 18, 202, 36, p.well, 7);
        for (string v : {"auto", "on", "off"}) {
            if (!three && v == "auto") continue;
            const float width = v == "auto" ? firstWidth : sideWidth;
            const auto before = targets.size();
            segment(
                bx, mid - 15, width, pretty(v),
                [this, k, v] { applyOption(state.draft, catalog, k, v); }, value == v);
            if (targets.size() != before) {
                auto& item     = targets.back();
                item.id        = k + "=" + v;
                item.modeGroup = k;
                item.tabStop   = selected ? value == v : v == (three ? "auto" : "on");
            }
            bx += width + 2;
        }
    } else {
        auto limits = optionLimits(o, formats);
        bool hint   = !limits.empty() && textWidth(limits, 11) <= fieldWidth;
        float fy  = mid - (hint && full ? 25 : 17);
        scene.box(x, fy, fieldWidth, 34, p.well, 6);
        const float arrow = end - 34;
        const float textX = x + autoWidth + 11;
        if (automatic) {
            scene.box(x, fy, autoWidth, 34, value == "auto" ? p.accent : p.tint, 5);
            scene.text(x + 10, fy + 9, autoWidth - 18, autoLabel,
                       value == "auto" ? p.onAccent : p.link, 13, true);
            hit(
                x, fy, autoWidth, 34, [this, k] { state.draft.values[k] = "auto"; },
                "automatic-" + k, nullptr, value == "auto" ? p.onAccent : p.link);
        }
        if (mixed) {
            // Keep the menu for presets, a second named mode and reset. The
            // middle field always opens the number editor in one click.
            hit(
                x + autoWidth, fy, arrow - x - autoWidth, 34, [this, k] { editor(k, true); },
                "custom-" + k);
            scene.box(arrow, fy + 6, 1, 22, p.edge);
        }
        const float space = (mixed ? arrow - 6 : end - 29) - textX;
        scene.text(textX, fy + 9, space + 2, fit(mixed ? middle : pretty(value), space, 13, true),
                   placeholder ? p.muted : p.text, 13, true);
        if (o.fixedChoices() || !modes.empty() || k == "max-context" || k == "max-concurrency" ||
            k == "draft-tokens" || k == "port" || k == "host")
            scene.icon(arrow + 12, fy + 10, CUI_ICON_CHEVRON_DOWN, p.muted, 13);
        if (hint && full)
            scene.endText(x, end, fy + 38, limits, p.muted, 11);
        else if (hint && k != "max-context")
            scene.endText(x + 85, x + 166, fy + 10, limits, p.muted, 11);
        // The title of a fixed choice opens the translated menu as well.
        const float start = o.fixedChoices() ? left : mixed ? arrow : x;
        hit(
            start, o.fixedChoices() ? y + 2 : fy, end - start, o.fixedChoices() ? height - 4 : 34,
            [this, k, end, fy, value] {
                editor(k);
                if (k == "config" || choices.empty()) return;
                auto& option = catalog.options.at(k);
                Strings items, tokens;
                int selected = -1;
                for (auto& choice : choices) {
                    if (option.equivalent(choice, value)) selected = int(items.size());
                    items.push_back(optionText(option, choice, formats));
                    tokens.push_back(option.choiceTitles.contains(choice) ? choice : "");
                }
                const bool custom = !option.fixedChoices();
                if (custom) {
                    if (selected < 0 && !value.empty()) selected = int(items.size());
                    items.push_back(t("Своё значение…"));
                }
                if (state.draft.values.contains(k)) items.push_back(t("Сбросить"));
                modal.clear();
                editKey.clear();
                field.reset();
                SDL_StopTextInput(window);
                menu(
                    end - 214, fy + 39, 218, items,
                    [this, k, raw = choices, custom](int i) {
                        if (custom && size_t(i) == raw.size()) {
                            editor(k, true);
                            return;
                        }
                        if (size_t(i) >= raw.size()) return state.resetOptions({k});
                        auto next = state.draft;
                        applyOption(next, catalog, k, raw.at(i));
                        next.argv(catalog, true);
                        state.draft = std::move(next);
                    },
                    std::move(tokens), selected);
            },
            k);
    }
    if (full) {
        // Register help last so it takes precedence over the clickable label.
        const string flag     = "--" + k;
        const float flagWidth = textWidth(flag, 12);
        const float span      = std::min(room, flagWidth + 24);
        const bool point      = over && hover(left + 10, y + 28, span + 8, 21);
        const bool showInfo   = over || int(targets.size()) == focus;
        const auto ink        = point || int(targets.size()) == focus ? p.link : p.muted;
        scene.text(left + 17, y + 32, room, flag, ink, 12);
        if (showInfo && flagWidth + 24 <= room)
            scene.icon(left + 17 + span - 18, y + 32, CUI_ICON_INFO, ink, 13);
        hit(left + 10, y + 28, span + 8, 21, [this, k] { openReference(k); }, "reference-" + k);
    }
    if (changed) {
        scene.icon(right - 34, mid - 8, CUI_ICON_ROTATE_CCW, p.link, 16);
        hit(right - 47, mid - 20, 44, 40, [this, k] { state.resetOptions({k}); }, "reset-" + k);
    }
    for (size_t i = firstTarget; i < targets.size(); ++i) targets[i].option = true;
    y += height + 1;
}

string App::issueText(const ModelIssue& issue) const {
    auto message = t(issue.reason);
    if (issue.limit) message += " " + number(issue.limit);
    return message;
}

void App::changesPage(const ProfileChanges& edits) {
    auto& args = state.draft.values;
    draftLaunch();
    modelIssues        = launchIssues();
    const bool unknown = previewFailed || !preview.baselineKnown;
    Strings different;
    for (const auto& [key, value] : args) {
        auto it = catalog.options.find(key);
        if (unknown || it == catalog.options.end() ||
            !preview.pinned(it->second, value,
                            get(preview.inherited, key, optionBase(it->second, draftSettings()))))
            different.push_back(key);
    }
    const Strings names  = {t("Задано вручную") + " · " + number(args.size()),
                            t("Отличаются") + " · " + (unknown ? "?" : number(different.size())),
                            t("Не сохранено") + " · " + number(edits.count())};
    const bool comparing = filterDiff == 2;
    const auto action    = t(comparing ? "Вернуть сохранённое" : "Сбросить все параметры");
    const auto width     = std::ceil(textWidth(action, 13, true)) + 48;
    float x              = left;
    for (int i = 0; i < int(names.size()); ++i) {
        const float span = std::ceil(textWidth(names[i], 13, true)) + 34;
        button(
            x, top, span, names[i],
            [this, i] {
                filterDiff = i;
                scroll = destination = 0;
            },
            filterDiff == i);
        targets.back().id = "filter-" + std::to_string(i);
        x += span + 6;
    }
    if (comparing ? edits.count() != 0 : !args.empty()) {
        if (right - width < x) top += 40;
        glyphButton(
            right - width, top, width, CUI_ICON_ROTATE_CCW, action,
            [this, comparing] {
                if (comparing) {
                    if (confirm(profileTitle(state.active), t("Отменить правки?"),
                                t("Вернуть сохранённое")))
                        state.revert();
                } else
                    reviewReset();
            },
            false, true);
        targets.back().id = comparing ? "revert-profile" : "reset-all";
    }
    top += 48;
    scene.clip(top, bottom);
    y = top - scroll;
    if (comparing)
        compareProfile(edits);
    else {
        if (filterDiff == 1 && unknown) {
            scene.text(left, y + 3, right - left,
                       t("Не удалось сравнить с файлом настроек. Показаны все параметры профиля."),
                       p.warning, 13);
            y += 30;
        }
        for (const auto& [key, value] : args) {
            if (filterDiff == 1 && !std::binary_search(different.begin(), different.end(), key))
                continue;
            auto it = catalog.options.find(key);
            if (it != catalog.options.end())
                row(it->second);
            else
                line("--" + key, "?", t("Сбросить"), [this, key] { state.resetOptions({key}); });
        }
    }
    heading("Команда запуска");
    try {
        const auto command = commandPreview(state, catalog);
        const auto label   = t("Скопировать команду");
        const auto buttonWidth =
            std::clamp(textWidth(label, 13, true) + 32, 112.f, (right - left) * .45f);
        line(
            "ninfer-serve", fit(command, right - left - buttonWidth - 48, 12), label,
            [this, command] { copyText(command); }, false);
    } catch (const std::exception& e) {
        line("ninfer-serve", failureText(e), t("Эксперт"), [this] {
            expert = true;
            nav(0);
        });
    }
}

void App::options(const Display* display) {
    modelIssues             = launchIssues();
    auto& args              = state.draft.values;
    const auto resetSection = t("Сбросить раздел");
    const auto resetWidth   = textWidth(resetSection, 13, true) + 47;
    auto sectionReset       = [&](const string& title, const Strings& section, const Strings& shown,
                                  float pos) {
        Strings keys, hidden;
        for (const auto& k : section) {
            if (!args.contains(k)) continue;
            if (std::find(shown.begin(), shown.end(), k) == shown.end())
                hidden.push_back(k);
            else
                keys.push_back(k);
        }
        if (keys.empty() && hidden.empty()) return;
        keys.insert(keys.end(), hidden.begin(), hidden.end());
        auto before = targets.size();
        glyphButton(
            right - resetWidth, pos, resetWidth, CUI_ICON_ROTATE_CCW, resetSection,
            [this, title, keys, hidden] { reviewReset(title, keys, hidden); }, false, true);
        if (targets.size() != before) {
            targets.back().id     = "reset-section-" + title;
            targets.back().option = true;
        }
    };
    if (!expert) {
        auto section = [&](string title, const char* glyph, Strings keys) {
            if (visible(40)) {
                scene.icon(left + 1, y + 12, glyph, p.muted, 16);
                scene.text(left + 25, y + 11, 300, t(title), p.text, 14, true);
                sectionReset(title, keys, keys, y + 3);
            }
            y += 40;
            for (size_t i = 0; i < keys.size(); ++i)
                row(catalog.options.at(keys[i]), i == 0, i + 1 == keys.size());
        };
        section("Вычисления", CUI_ICON_CPU,
                {"device", "max-context", "max-concurrency", "thinking", "vision"});
        section("Подключение", CUI_ICON_GLOBE, {"host", "port"});
        if (args.empty()) return;
        if (visible(49)) {
            glyphButton(
                left, y + 9, 243, CUI_ICON_ARROW_RIGHT,
                t("Задано вручную") + " · " + std::to_string(args.size()),
                [this] {
                    filterDiff = 0;
                    nav(1);
                },
                false, true);
            const auto caption = t("Сбросить все параметры");
            const auto width   = textWidth(caption, 13, true) + 47;
            const auto before  = targets.size();
            glyphButton(
                right - width, y + 9, width, CUI_ICON_ROTATE_CCW, caption,
                [this] { reviewReset(); }, false, true);
            if (targets.size() != before) targets.back().id = "reset-all";
        }
        y += 49;
        return;
    }
    static const Strings common = {"thinking",        "vision",         "prefix-reuse",
                                   "expert-direct",   "no-ngram-table", "max-context",
                                   "max-concurrency", "kv-capacity",    "kv-dtype",
                                   "device",          "host",           "port"};
    static const std::vector<std::pair<string, Strings>> standard = {
        {"Частые", {}},
        {"Контекст и KV",
         {"Context length and KV allocation", "KV formats and residency",
          "Concurrency and prefill"}},
        {"Сервер и API", {"Network and identity", "Protocol options", "Web interface"}},
        {"GPU и CUDA",
         {"Devices and parallelism", "Graphs and device clocks", "Projection and state precision"}},
        {"Генерация", {"Sampling", "Token budgets", "Output constraints and reasoning"}},
        {"Черновики", {"Speculative decoding", "Copy proposals"}},
        {"Кэш префиксов",
         {"Host cache and state slots", "Prefix caching", "Slot files and disk cache",
          "Cache policy"}},
        {"MoE и эксперты", {"Expert placement and execution"}},
        {"Модели и сон", {"Several models and model suspend"}},
        {"Изображения", {"Vision", "Media limits"}},
        {"Адаптеры", {"Loop adapters", "Reasoning and adapters"}},
        {"Таблицы n-грамм", {"N-gram tables"}},
        {"Журнал и лимиты", {"Request logs and response storage", "Continuations and anchors"}},
        {"Загрузка и расчёт", {"Diagnostics", "Calibration"}}};
    static const auto extended = [] {
        auto list = standard;
        list.insert(list.begin() + 1, {"В этой версии", {"Server package"}});
        return list;
    }();
    const auto& categories = serverHelp.hasExtras() ? extended : standard;
    if (!serverHelp.hasExtras() && group == "В этой версии") group.clear();
    auto show = [&](const string& key) {
        return serverHelp.listed(key) || args.contains(key) || preview.sources.contains(key) ||
               !query.empty();
    };
    const auto count =
        std::count_if(catalog.options.begin(), catalog.options.end(),
                      [&](const auto& entry) { return serverHelp.listed(entry.first); });
    float start = left;
    scene.box(left, top, right - left - 177, 36, p.well, 7);
    scene.icon(left + 12, top + 9, CUI_ICON_SEARCH, p.muted, 16);
    scene.text(left + 37, top + 9, right - left - 293,
               query.empty() ? t("Поиск параметров") + "   ·   --kv-capacity" : query, p.muted, 14);
    scene.text(right - 223, top + 10, 45, number(count), p.muted, 12);
    hit(left, top, right - left - 177, 36, [this] { search("Поиск параметров"); }, "option-search");
    glyphButton(right - 165, top, 165, CUI_ICON_PACKAGE, t("Компоненты"), [this] { nav(8); });
    top += 51;
    if (group.empty()) group = categories.front().first;
    float rowHeight = std::min(35.f, (bottom - top) / categories.size());
    std::map<string, Strings> fields;
    for (auto& category : categories) fields[category.first] = {};
    for (const auto& key : common)
        if (show(key)) fields[categories.front().first].push_back(key);
    for (auto& [key, o] : catalog.options) {
        if (!show(key)) continue;
        string bucket = categories.back().first;
        for (auto& [label, groups] : categories)
            if (std::find(groups.begin(), groups.end(), o.group) != groups.end()) {
                bucket = label;
                break;
            }
        fields[bucket].push_back(key);
    }
    float py = top;
    for (auto& [title, groups] : categories) {
        auto& keys  = fields.at(title);
        bool active = title == group && query.empty();
        if (active || (mx >= left && mx < left + 181 && my >= py && my < py + rowHeight))
            scene.box(left, py, 181, rowHeight - 2, p.tint, 7);
        if (groups.empty())
            scene.icon(left + 10, py + rowHeight / 2 - 9, CUI_ICON_SLIDERS_HORIZONTAL, p.link, 16);
        int n =
            std::count_if(keys.begin(), keys.end(), [&](auto& key) { return args.contains(key); });
        const float label = left + (groups.empty() ? 34 : 10);
        const float edge =
            n ? countBadge(scene, p, display, left + 173, py + rowHeight / 2 - 11, n) - 6
              : left + 173;
        scene.text(label, py + rowHeight / 2 - 10, edge - label,
                   fit(t(title), edge - label, 13, active), active ? p.link : p.text, 13, active);
        hit(left, py, 181, rowHeight - 1, [this, title] {
            query.clear();
            group  = title;
            scroll = destination = 0;
        });
        py += rowHeight;
    }
    left += 202;
    scene.clip(top, bottom);
    y         = top - scroll;
    auto results = [&](const string& title, const Strings& keys) {
        const bool common = title == categories.front().first;
        if (visible(42)) {
            const auto heading = t(common ? "Частые настройки" : title) +
                                 (query.empty() ? "" : " · " + number(keys.size()));
            const float room   = right - left - (common ? 0 : resetWidth + 8);
            scene.text(left, y + 8, room, fit(heading, room - 4, 15, true), p.text, 15, true);
            if (!common) sectionReset(title, fields.at(title), keys, y);
        }
        y += 43;
        if (keys.empty()) {
            scene.text(left, y + 8, right - left, t("Недоступно"), p.muted, 13);
            y += 32;
        }
        for (size_t i = 0; i < keys.size(); ++i)
            row(catalog.options.at(keys[i]), i == 0, i + 1 == keys.size());
    };
    if (query.empty())
        results(group, fields.at(group));
    else {
        // Search is global. Keep each result with its original section, so
        // a reset cannot apply to matches from unrelated sections.
        auto matches = [&](const string& text) {
            return SDL_strcasestr(text.c_str(), query.c_str()) != nullptr;
        };
        std::vector<std::pair<string, Strings>> found;
        for (const auto& [title, groups] : categories) {
            if (groups.empty()) continue;
            Strings keys;
            bool exact = false;
            for (const auto& key : fields.at(title)) {
                const auto& opt = catalog.options.at(key);
                auto words      = key;
                std::replace(words.begin(), words.end(), '-', ' ');
                if (query == "--" + key || (opt.kind == "switch" && query == "--no-" + key)) {
                    exact = true;
                    keys.insert(keys.begin(), key);
                } else if (matches("--" + key) || matches(words) || matches(opt.titles[0]) ||
                           matches(opt.titles[1]) || matches(opt.titles.at(language)) ||
                           (opt.kind == "switch" && matches("--no-" + key)))
                    keys.push_back(key);
            }
            if (!keys.empty())
                found.emplace(exact ? found.begin() : found.end(), title, std::move(keys));
        }
        if (found.empty()) heading("Ничего не найдено");
        for (const auto& [title, keys] : found) results(title, keys);
    }
    left = start;
}

void App::setup(const Display* display) {
    launchModel();
    options(display);
}

void App::settings(float trim) {
    const float width = right - left;
    auto separator    = [&] {
        y += 14 - trim;
        scene.box(left, y, width, 1, p.back);
        y += 16 - trim;
    };
    auto label = [&](const string& text) { scene.text(left, y, width, t(text), p.text, 14, true); };
    auto select = [&](string key, float bw, string value, Strings labels,
                      std::function<void(int)> set) {
        float x   = right - bw;
        bool over = hover(left, y, width, 38);
        scene.text(left, y + 10, width - bw - 12, t(key), p.text, 14, true);
        scene.box(x, y + 1, bw, 36, over ? p.tint : p.well, 6);
        scene.text(x + 12, y + 10, bw - 40, value, p.text, 14);
        scene.icon(right - 26, y + 11, CUI_ICON_CHEVRON_DOWN, p.muted, 15);
        hit(
            left, y, width, 38,
            [this, x, bw, pos = y + 40, labels, set] { menu(x, pos, bw, labels, set); }, key);
        y += 38;
    };
    static const Strings codes = {"system", "ru", "en", "de", "es", "fr", "pt", "zh", "ja"};
    Strings languages          = {t("Как в системе"), "Русский",   "English", "Deutsch", "Español",
                                  "Français",         "Português", "中文",    "日本語"};
    auto code                  = [](const string& selected) {
        auto it = std::find(codes.begin(), codes.end(), selected);
        return it == codes.end() ? 0 : int(it - codes.begin());
    };
    languages[0] += " · " + languages[code(locale)];
    select("Язык приложения", 272, languages[code(state.language)], languages, [this](int i) {
        state.language = codes.at(i);
        theme();
        state.save();
        refreshTray(true);
    });
    y += 12 - trim;
    scene.box(left, y, width, 42, p.well, 6);
    auto sample = [&](float x, float w, const string& label, const string& value) {
        const auto room       = w - 24;
        const auto valueWidth = textWidth(value, 13) + 6;
        // Keep both regional examples aligned, including dates with a weekday.
        if (w < width || textWidth(label, 13, true) + 8 + valueWidth > room) {
            scene.text(x + 12, y + 4, room, fit(label, room - 3, 12, true), p.muted, 12, true);
            scene.text(x + 12, y + 21, room, fit(value, room - 3, 13), p.text, 13);
            return;
        }
        const auto end = x + w - 12;
        scene.text(x + 12, y + 13, room - valueWidth - 6, label, p.muted, 13, true);
        scene.endText(end - valueWidth, end, y + 13, value, p.muted);
    };
    auto example = number(12345) + formats.decimal + "67";
    if (formats.numbers == formats.dates) {
        sample(left, width, t("Форматы ОС") + "   ·   " + formats.numbers,
               example + "   ·   " + formats.percent(85) + "   ·   " + formats.example + "   ·   " +
                   formats.elapsed(34496));
    } else {
        scene.box(left + width / 2, y + 10, 1, 22, p.panel);
        sample(left, width / 2, t("Числа") + " · " + formats.numbers, example);
        sample(left + width / 2, width / 2, t("Дата") + " · " + formats.dates, formats.example);
    }
    y += 62 - trim;
    auto radio = [&](float x, float bw, string text, bool active, Action choose) {
        if (hover(x, y, bw, 34)) scene.box(x - 6, y, bw, 34, p.tint, 6);
        scene.box(x, y + 9, 16, 16, active ? p.accent : p.muted, 8);
        if (active)
            scene.box(x + 5, y + 14, 6, 6, p.onAccent, 3);
        else
            scene.box(x + 1, y + 10, 14, 14, p.panel, 7);
        scene.text(x + 24, y + 8, bw - 27, t(text), p.text, 14, active);
        hit(x - 6, y, bw, 34, std::move(choose), text);
    };
    label("Тема окна");
    scene.endText(left + 214, right, y + 1, t(dark() ? "Тёмная" : "Светлая"), p.muted);
    y += 25;
    auto mode = [&](float x, float bw, string text, string value) {
        radio(x, bw, text, state.theme == value, [this, value] {
            state.theme = value;
            theme();
            state.save();
        });
    };
    mode(left, 186, "Как в системе", "system");
    mode(left + 186, 152, "Светлая", "light");
    mode(left + 338, width - 338, "Тёмная", "dark");
    y += 44 - trim;
    label("Акцентный цвет");
    y += 24;
    auto accent = [this](bool neutral) {
        state.neutral = neutral;
        theme();
        state.save();
    };
    radio(left, 186, "Системный", !state.neutral, [accent] { accent(false); });
    radio(left + 186, width - 186, "Без акцента", state.neutral, [accent] { accent(true); });
    y += 34;
    separator();
    label("Папка сервера");
    if (!state.server.empty()) {
        auto copy = t("Скопировать путь");
        auto span = textWidth(copy, 13, true) + 18;
        button(
            right - span, y - 5, span, copy, [this] { copyText(utf8(state.server)); }, false, true,
            26);
    }
    y += 24;
    auto folder =
        state.server.empty() ? t("Сервер не настроен") : fitPath(utf8(state.server), width - 4, 13);
    scene.text(left, y, width, folder, p.muted, 13);
    y += 26;
    if (!verifying)
        glyphButton(left, y, 237, CUI_ICON_FOLDER_OPEN, t("Подключить из папки…"),
                    [this] { choose(1); });
    if (verifying)
        scene.text(left, y + 8, width, t("Проверка версии сервера…"), p.link, 13, true);
    else if (state.server.empty())
        glyphButton(
            left + 247, y, width - 247, CUI_ICON_DOWNLOAD, t("Установить сервер"),
            [this] { nav(3); }, false, true);
    else
        glyphButton(left + 247, y, width - 247, CUI_ICON_MOVE, t("Перенести сервер…"),
                    [this] { reviewDestination(true); });
    y += 36;
    separator();
    label("Окно и системный трей");
    y += 28 - trim;
    if (tray) {
        Strings actions = {t("Спрашивать"), t("Свернуть в трей"), t("Выйти из приложения")};
        select("Если сервер остановлен", 232,
               actions[state.close == "ask"    ? 0
                       : state.close == "tray" ? 1
                                               : 2],
               actions, [this](int i) {
                   state.close = i == 0 ? "ask" : i == 1 ? "tray" : "exit";
                   state.save();
               });
        y += 7;
        Action hidden = [this] {
            state.hidden = !state.hidden;
            state.save();
        };
        toggle(left, y + 6, state.hidden, hidden);
        scene.text(left + 54, y + 9, width - 54, t("Запускать сразу в трее"), p.text, 14);
        hit(left + 52, y, width - 52, 36, hidden);
        y += 42;
    } else {
        scene.text(left, y, width, t("Системный трей недоступен"), p.muted, 13);
        y += 22;
    }
    scene.text(left, y, width, t("При работающем сервере всегда спрашивать перед выходом."),
               p.muted, 13);
    y += 18;
    separator();
    auto daily = [this] {
        state.daily = !state.daily;
        state.save();
        if (state.daily) nextCheck = 0;
    };
    scene.text(left, y, width - 60, t("Проверка обновлений сервера и лаунчера"), p.text, 14, true);
    scene.text(left, y + 23, width - 60, t(state.daily ? "Раз в сутки" : "Только вручную"), p.muted,
               13);
    hit(left, y, width - 48, 42, daily, "daily-releases");
    toggle(right - 42, y + 9, state.daily, daily);
    y += 52 - trim;
}

void App::logo(float x, float pos, float height) {
    // The three paths in site/logo.svg use a 47 × 24 view box after cropping.
    const float unit = height / 24;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < height; ++j)
            scene.box(x + (14 * i + 10) * unit - (j + .5f) * 10 / 24, pos + j, 9 * unit, 1,
                      i == 2 ? 0x007d72 : 0x2059d7);
}

void App::about(const Display* display) {
    const float span = right - left;
    logo(left, y + 20, 40);
    scene.text(left + 96, y + 8, span - 96, "NInfer-all", p.text, 30, true);
    scene.text(left + 96, y + 50, span - 96, t("Локальный сервер для языковых моделей"), p.muted);
    y += 92;
    const string tag = release ? release->tag : "";
    const bool newer = newerRelease(version, tag);
    auto versionRow  = [&](const char* glyph, string title, string hint, const string& value,
                           Ink color, TextField& row, const char* id) {
        const float column = span * .46f;
        const float end    = right - 20;
        if (row.text() != value) {
            if (selectedVersion == &row) clearVersion();
            row.reset(value);
        }
        float x = end - 14;
        if (value.empty()) {
            scene.endText(end - column, end, y + 17, "—", p.muted, 14, true);
        } else {
            x = row.drawLabel(scene, p, display, end - column, y + 17, column,
                              selectedVersion == &row);
            if (selectedVersion != &row && hover(x - 6, y + 5, end - x + 14, 42))
                scene.box(x, y + 36, end - x, 1, p.link);
            hit(
                x - 6, y + 5, end - x + 14, 42,
                [this, &row] {
                    clearVersion();
                    selectedVersion = &row;
                    row.selectAll();
                },
                id, &row);
        }
        scene.icon(left + 20, y + 18, glyph, p.link);
        scene.text(left + 50, y + 17, 176, t(title), p.text, 14, true);
        scene.endText(left + 234, std::min(right - 205, x - 28), y + 18, hint, color, 13, true);
        y += 52;
    };
    scene.box(left, y, span, 156, p.panel, 9);
    versionRow(CUI_ICON_MONITOR, "Лаунчер", "", launcher.build.version, p.muted, launcherVersion,
               "version");
    scene.box(left + 18, y, span - 36, 1, p.back);
    string build = server.sample.version.empty() ? version : server.sample.version;
    if (build.starts_with("ninfer-serve ")) build.erase(0, 13);
    const bool live = server.active() && server.sample.healthy();
    versionRow(CUI_ICON_SERVER, "Сервер",
               t(live                                               ? "Запущен"
                 : server.active() || server.exitStatus.value_or(0) ? server.status()
                 : verifying                                        ? "Проверка…"
                 : version.empty()                                  ? "Сервер не настроен"
                                                                    : "Остановлен"),
               build, live ? p.green : p.muted, serverVersion, "server-version");
    const bool over = hover(left, y, span, 52);
    scene.box(left, y, span, 52, over ? p.raised : p.tint, 8);
    scene.box(left, y, span, 8, over ? p.raised : p.tint);
    scene.icon(left + 20, y + 18, CUI_ICON_DOWNLOAD, p.link);
    scene.text(left + 50, y + 17, span - 310,
               prepared          ? t("Готово к установке")
               : verifying       ? t("Проверка версий")
               : newer           ? t("Доступно обновление сервера") + " · " + tag
               : version.empty() ? t("Установить сервер")
                                 : t("Проверка версий"),
               p.link, 14, true);
    scene.endText(right - 265, right - 48, y + 18, t("Открыть обновления"), p.link, 13, true);
    scene.icon(right - 35, y + 18, CUI_ICON_ARROW_RIGHT, p.link);
    hit(left, y, span, 52, [this] { nav(3); }, "open-updates");
    y += 80;
    const float col   = std::floor((span - 22) / 2);
    const float start = y;
    auto section      = [&](float x, const string& title) {
        y = start;
        scene.text(x, y, col, t(title), p.text, 16, true);
        y += 32;
        scene.box(x, y, col, 208, p.panel, 9);
    };
    auto link = [&](float x, const char* icon, string label, string detail, string url) {
        if (y > start + 32) scene.box(x + 18, y, col - 36, 1, p.back);
        const bool over = hover(x, y, col, 52);
        if (over) scene.box(x + 4, y + 3, col - 8, 46, p.tint, 6);
        scene.icon(x + 20, y + 18, icon, p.link);
        const float labelWidth = textWidth(label, 14, true);
        scene.text(x + 50, y + 17, col - 96, label, over ? p.link : p.text, 14, true);
        if (labelWidth + 114 + textWidth(detail, 13) <= col)
            scene.endText(x + 60 + labelWidth, x + col - 49, y + 18, detail, p.muted);
        scene.icon(x + col - 34, y + 18,
                   url.empty() ? CUI_ICON_ARROW_RIGHT : CUI_ICON_ARROW_UP_RIGHT,
                   over ? p.link : p.muted);
        hit(
            x, y, col, 52,
            [this, url] {
                if (url.empty())
                    openSheet(Sheet::License);
                else if (!SDL_OpenURL(url.c_str()))
                    showError(t("Не удалось открыть ссылку. Проверьте браузер по умолчанию.") +
                              "\n" + url);
            },
            url.empty() ? "license" : url);
        y += 52;
    };
    section(left, "Проект");
    const string project = "https://github.com/iamwavecut/ninfer-all";
    link(left, CUI_ICON_CODE, "GitHub", "iamwavecut/ninfer-all", project);
    link(left, CUI_ICON_BOOKMARK, t("Документация"), "",
         "https://iamwavecut.github.io/ninfer-all/docs/");
    link(left, CUI_ICON_USERS, t("Участники проекта"), "",
         project + "/blob/master/CONTRIBUTORS.md");
    link(left, CUI_ICON_FILE_TEXT, t("Лицензия"), "Apache 2.0", "");
    auto x = right - col;
    section(x, "Автор и контакты");
    link(x, CUI_ICON_GLOBE, "Valeriy Selitskiy", "selit.ski", "https://selit.ski/");
    link(x, CUI_ICON_SEND, "Telegram", "@WaveCut", "https://t.me/WaveCut");
    link(x, CUI_ICON_BRIEFCASE, "LinkedIn", "/in/wavecut", "https://www.linkedin.com/in/wavecut/");
    link(x, CUI_ICON_CODE, "GitHub", "@iamwavecut", "https://github.com/iamwavecut");
    y += 18;
}

void App::start(LaunchMode mode) {
    if (!server.active()) checkRecovery();
    const bool planning = mode != LaunchMode::Serve;
    if (planning) {
        require(!server.active(), t("Сначала остановите сервер"));
        require(!pending && !prepared && !retry, t("Дождитесь завершения обновления"));
    }
    require(!installing, t("Установка сервера"));
    require(!calibrator.active(), t("Идёт калибровка GPU"));
    if (server.active()) {
        if (verifying) verifying->cancel.request_stop();
        restoreOnLaunchError = {};
        server.requestStop();
        dirty = true;
    } else if (version.empty())
        nav(3);
    else {
        require(!task.valid(), t("Проверка файлов"));
        if (auto key = state.draft.missingKey(); !key.empty()) return editor(key);
        state.draft.validateBundle(catalog, state.root / "models");
        if (serverHelp.hasOmissions()) {
            auto values = state.draft.resolve(catalog).effective.values;
            if (mode == LaunchMode::Estimate) {
                values["memory-plan"] = "on";
                values["log-level"]   = "info";
            }
            auto note = helpNote(serverHelp, values);
            if (!note.empty() && !confirm("NInfer-all", profileTitle(state.active) + note,
                                          t(planning ? "Рассчитать память" : "Запустить сервер")))
                return;
        }
        if (!planning) {
            server.start(state.server, catalog, state.draft, state.active);
            estimate.reset();
            return;
        }
        const bool inForm = mode == LaunchMode::Estimate;
        std::optional<Estimate> inputs;
        if (inForm) {
            nextPreview           = 0;
            const auto& selection = draftLaunch();
            inputs                = Estimate{previewSource, selection, state.server, version, {}};
            auto watch            = [&](const fs::path& file) {
                inputs->files.emplace(file, Estimate::stamp(file));
            };
            watch(executable(state.server));
            watch(path(selection.model));
            for (const auto& part : selection.bindings(catalog, state.root / "models"))
                watch(path(part.file));
            for (const auto& file : split(get(state.draft.values, "config"), '\n'))
                watch(state.draft.directory / path(file));
        }
        planner.start(state.server, catalog, state.draft, state.active, mode);
        estimate         = std::move(inputs);
        nextInputCheck   = 0;
        planModel        = utf8(path(planner.effective.model).filename());
        planStarted      = std::time(nullptr);
        const auto level = get(planner.network, "log-level", "info");
        quietPlan        = level != "info" && level != "trace" && level != "debug";
        planSummary      = {};
        showPlanLog      = false;
        notice.clear();
        if (!inForm) diagnosticsTab(Tab::Log);
    }
}

void App::requestStart(LaunchMode mode) {
    try {
        if (!server.active() || mode != LaunchMode::Serve) return start(mode);
        require(!verifying, t("Проверка версии сервера…"));
        require(!server.launching() && !server.cancelling(), t("Дождитесь готовности сервера."));
        require(!task.valid(), t("Проверка файлов"));
        if (auto key = state.draft.missingKey(); !key.empty()) return editor(key);
        useVersion(version);
        state.draft.validateBundle(catalog, state.root / "models");
        auto next = state.draft.resolve(catalog).effective.absolute(catalog);
        require(!next.values.contains("memory-plan"), t("Сначала остановите сервер"));
        server.models.check(next);
        server.checkListeners(next.values);
        require(!pending, t("Дождитесь готовности сервера."));
        if (!confirm("NInfer-all",
                     t("Активные запросы прервутся.") + "\n" + profileTitle(state.active) +
                         helpNote(serverHelp, next.values),
                     t("Остановить и перезапустить")))
            return;
        Action restore = [this, before = server.launch, name = server.name] {
            server.start(state.server, catalog, before, name);
        };
        // The user can keep editing while the old process releases its ports.
        // Launch exactly the selection that the user approved.
        afterStop = [this, profile = state.draft, name = state.active,
                     restore = std::move(restore)]() mutable {
            try {
                profile.validateBundle(catalog, state.root / "models");
                server.start(state.server, catalog, profile, name);
                estimate.reset();
            } catch (...) {
                restore();
                throw;
            }
            restoreOnLaunchError = std::move(restore);
        };
        server.requestStop();
        dirty = true;
    } catch (const ListenError& error) {
        editor(error.key);
        if (!error.port.empty()) field.reset(error.port, true);
        if (error.code == ListenError::SamePort && !state.draft.values.contains(error.key))
            field.reset("");
        rejectedValue = field.text();
        editWarning   = error.code;
    }
}

void App::commandButton(float x, float y) {
    glyphButton(x, y, 181, CUI_ICON_TERMINAL, t("Команда запуска"), [this] {
        prompt("Команда запуска", commandPreview(state, catalog), "Копировать",
               [this] { copyText(field.text()); });
    });
}

void App::memoryDock(float base) {
    const bool running     = planner.active();
    const bool unsupported = !running && modelInfo().actionModel;
    float edge             = right;
    auto action            = [&](const char* glyph, const string& title, string id, Action click,
                                 bool primary) {
        const float width = textWidth(title, 13, true) + 52;
        glyphButton(edge - width, base + 16, width, glyph, title, std::move(click), primary);
        targets.back().id = std::move(id);
        edge -= width + 12;
    };
    if (running) {
        if (!planner.cancelling())
            action(
                CUI_ICON_X, t(planner.launching() ? "Отменить запуск" : "Остановить"), "stop-plan",
                [this] {
                    if (planner.active() &&
                        confirm("NInfer-all", t("Остановить расчёт памяти?"), t("Остановить"))) {
                        planner.requestStop();
                    }
                },
                false);
        if (page != 4 || tab != Tab::Log)
            action(
                CUI_ICON_FILE_TEXT, t("Журнал"), "show-plan", [this] { diagnosticsTab(Tab::Log); },
                false);
    } else {
        const auto key = state.draft.missingKey();
        if (!unsupported)
            action(
                key.empty() ? CUI_ICON_CPU : CUI_ICON_KEY_ROUND,
                t(key.empty()        ? "Рассчитать память"
                  : key == "api-key" ? "Ввести ключ"
                                     : "Ввести токен"),
                "start-plan", [this] { requestStart(LaunchMode::MemoryPlan); }, true);
        const bool inherited =
            preview.inherited.contains("memory-plan") || preview.sources.contains("memory-plan");
        action(
            CUI_ICON_SLIDERS_HORIZONTAL, t(inherited ? "Файлы настроек" : "К запуску сервера"),
            "leave-plan",
            [this, inherited] {
                if (inherited) return nav(9);
                state.draft.values.erase("memory-plan");
                nav(0);
            },
            false);
        if (edge - left >= 538) {
            commandButton(edge - 181, base + 16);
            edge -= 193;
        }
    }
    const auto room = edge - left - 56;
    scene.box(left, base + 15, 38, 38, p.tint, 12);
    scene.icon(left + 9, base + 24, running ? CUI_ICON_CLOCK : CUI_ICON_CPU, p.link, 20);
    const auto title  = running ? planStatus() : t("Расчёт памяти");
    const auto detail = running       ? planModel
                        : unsupported ? t("Для Dexter расчёт памяти недоступен.")
                                      : t("Без запуска сервера и открытия порта");
    scene.text(left + 49, base + 13, room, fit(title, room, 15, true), p.text, 15, true);
    scene.text(left + 49, base + 36, room, fit(detail, room, 13), p.muted, 13);
}

void App::dock() {
    auto& s     = server.sample;
    auto active = server.active();
    float base  = bottom + 8;

    scene.box(side, base, w - side, h - base, p.panel);
    if (verifying && !active) {
        const auto room = right - left - 56;
        scene.box(left, base + 15, 38, 38, p.tint, 12);
        scene.icon(left + 9, base + 24, CUI_ICON_CLOCK, p.link, 20);
        scene.text(left + 49, base + 13, room, t("Проверка версии сервера…"), p.link, 15, true);
        scene.text(left + 49, base + 36, room, fitPath(utf8(verifying->folder), room, 13), p.muted,
                   13);
        return;
    }
    if (installing) {
        const auto room = right - left - 56 - (page == 3 ? 0 : 205);
        scene.box(left, base + 15, 38, 38, p.tint, 12);
        scene.icon(left + 9, base + 24, CUI_ICON_PACKAGE, p.link, 20);
        auto title  = t(job.cancel ? "Отмена операции…" : "Установка сервера");
        auto detail = t(interrupted ? "Перезапуск с прежними настройками"
                                    : "После установки запустите сервер вручную.");
        scene.text(left + 49, base + 13, room, fit(title, room, 15, true), p.text, 15, true);
        scene.text(left + 49, base + 36, room, fit(detail, room, 13), p.muted, 13);
        if (page != 3) {
            glyphButton(right - 189, base + 16, 189, CUI_ICON_DOWNLOAD, t("Обновления"),
                        [this] { nav(3); });
            targets.back().id = "installation-progress";
        }
        return;
    }
    if (!active && !pending && Replacement::unfinished(state)) {
        auto action = t("Повторить проверку");
        auto width  = textWidth(action, 13, true) + 60;
        auto room   = right - left - 65 - width;
        scene.icon(left + 8, base + 23, CUI_ICON_TRIANGLE_ALERT, p.warning, 21);
        scene.text(left + 49, base + 13, room, t("Обновление прервано"), p.text, 15, true);
        scene.text(left + 49, base + 36, room, t("Сервер остановлен"), p.muted, 13);
        glyphButton(
            right - width, base + 16, width, CUI_ICON_REFRESH_CW, action,
            [this] { rollback(false); }, true);
        targets.back().id = "recover-update";
        return;
    }
    const bool planning = draftSettings().contains("memory-plan");
    if (planner.active() || (planning && !active && !version.empty())) return memoryDock(base);
    const bool waiting = s.phase == Sample::Phase::Starting || s.phase == Sample::Phase::Loading;
    auto color         = !active ? p.muted : waiting ? p.link : s.healthy() ? p.green : p.warning;
    scene.box(left, base + 15, 38, 38, active ? p.tint : p.well, 12);
    if (active)
        scene.icon(left + 9, base + 24, waiting ? CUI_ICON_CLOCK : CUI_ICON_ACTIVITY, color, 20);
    else
        scene.box(left + 13, base + 28, 12, 12, p.muted, 2);
    const bool monitoring = active && onMonitor(*this);
    const bool restart =
        active && !verifying && !server.launching() && !server.cancelling() && !planning &&
        (state.draft.changes(catalog, server.launch, Profile::Compare::Running).count() ||
         (state.draft.values.contains("config") &&
          (previewFailed || draftLaunch().changes(catalog, server.effective).count())));
    const bool wide =
        right - left > (monitoring && restart ? 920 : 845) && (page != 0 || expert) && page != 3;
    // The full monitor already shows the readings. Its footer keeps the process
    // controls available even when scrolling through several devices.
    float controls = active ? 325 : 189;
    if (monitoring) controls = restart ? 390 : 189;
    float commandLeft = right - controls - 193;
    const auto room   = (wide ? commandLeft : right - controls) - left - 64;
    auto status = afterStop ? t("Перезапуск сервера…")
                  : monitoring && s.healthy()
                      ? "PID " + std::to_string(server.pid())
                      : t(!active && version.empty() ? "Сервер не настроен" : server.status());
    scene.text(left + 49, base + 13, room, fit(status, room, 15, true),
               active                          ? color
               : server.exitStatus.value_or(0) ? p.warning
                                               : p.text,
               15, true);
    const auto statusWidth = textWidth(status, 15, true);
    if (active && room > statusWidth + 114) {
        auto seconds = (SDL_GetTicks() - server.started) / 1000;
        auto elapsed   = formats.elapsed(seconds);
        auto available = room - statusWidth - 16;
        if (textWidth(elapsed, 13, true) <= available)
            scene.text(left + 65 + statusWidth, base + 14, available, elapsed, p.muted, 13, true);
    }
    auto address     = listener(network());
    auto api         = t("Адреса API");
    float target     = std::min(room * .45f, textWidth(api, 13, true) + 28);
    auto bind        = address.empty() ? t("Неверный адрес") : address;
    if (active && !monitoring &&
        textWidth(bind + "   ·   " + profileTitle(server.name), 13) < room - target - 8)
        bind += "   ·   " + profileTitle(server.name);
    bind = fit(bind, room - target - 8, 13);
    scene.text(left + 49, base + 36, room - target, bind, p.muted, 13);
    float apiX = left + 65 + textWidth(bind, 13);
    scene.text(apiX, base + 36, target - 17, api, p.link, 13, true);
    scene.icon(apiX + target - 18, base + 38, CUI_ICON_ARROW_RIGHT, p.link, 13);
    hit(
        apiX - 4, base + 31, target + 6, 30, [this] { diagnosticsTab(Tab::Clients); },
        "api-addresses");
    if (server.cancelling()) {
        if (server.pid())
            scene.endText(right - 189, right - 12, base + 25, "PID " + std::to_string(server.pid()),
                          p.muted, 13);
    } else if (active) {
        scene.box(right - 189, base + 16, 189, 36,
                  system.contrast ? p.button
                  : dark()        ? 0x493438
                                  : 0xf9e4e6,
                  7);
        auto red = system.contrast ? p.buttonText : dark() ? 0xff9a9b : 0xaf2833;
        scene.box(right - 175, base + 29, 10, 10, red, 2);
        auto action = t(server.launching() ? "Отменить запуск" : "Остановить сервер");
        scene.text(right - 155, base + 25, 150, fit(action, 150, 13, true), red, 13, true);
        hit(right - 189, base + 16, 189, 36, [this] { start(); }, "stop-server");
    } else if (page == 3 && version.empty()) {
        glyphButton(right - 205, base + 16, 205, CUI_ICON_SLIDERS_HORIZONTAL,
                    t("К настройкам запуска"), [this] { nav(0); }, false, true);
    } else if (auto key = state.draft.missingKey(); !version.empty() && !key.empty()) {
        glyphButton(
            right - 189, base + 16, 189, CUI_ICON_KEY_ROUND,
            t(key == "api-key" ? "Ввести ключ" : "Ввести токен"), [this] { start(); }, true);
    } else {
        glyphButton(
            right - 189, base + 16, 189, version.empty() ? CUI_ICON_DOWNLOAD : CUI_ICON_PLAY,
            t(version.empty() ? "Установить сервер" : "Запустить сервер"),
            [this] { requestStart(); }, true);
        targets.back().id = version.empty() ? "install-server" : "start-server";
    }
    if (active && !monitoring)
        glyphButton(right - 325, base + 16, 124, CUI_ICON_ACTIVITY, t("Монитор"),
                    [this] { diagnosticsTab(Tab::Monitor); });
    if (wide) commandButton(commandLeft, base + 16);
    const float width = (right - left - 63) / 4;
    if (active && !monitoring) {
        // Keep the columns still across samples. At narrow widths the percentage
        // needs less room than the memory counts and the translated speed.
        const auto speedWidth  = std::max(width, 192.f);
        const auto memoryWidth = s.gpus.empty() ? 2 * width - speedWidth : std::max(width, 203.f);
        const auto loadWidth   = 3 * width - memoryWidth - speedWidth;
        float x                = left;
        auto bar               = [&](float span, string label, int count, int limit, Ink color,
                                     bool utilization = false) {
            const string reading = count < 0     ? "—"
                                   : utilization ? formats.percent(count)
                                                 : number(count) + " / " + number(limit);
            auto available       = span - textWidth(reading, 13, true) - 8;
            scene.text(x, base + 73, available, label, p.muted, 13);
            scene.endText(x, x + span, base + 73, reading, p.text, 13, true);
            scene.box(x, base + 100, span, 6, p.well, 3);
            if (limit > 0 && count > 0)
                scene.box(x, base + 100, span * std::min(1.f, float(count) / limit), 6, color, 3);
            x += span + 21;
        };
        bar(width, t("Занято мест"), s.running, s.capacity, p.accent);
        if (s.capacity > 1 && s.capacity <= 24)
            for (int j = 1; j < s.capacity; j++)
                scene.box(left + width * j / s.capacity - 1, base + 99, 2, 8, p.panel);
        double used = 0, total = 0;
        for (auto& [id, gpu] : s.gpus)
            if (gpu.used >= 0 && gpu.total > 0) {
                used += gpu.used;
                total += gpu.total;
            }
        if (!s.gpus.empty())
            bar(loadWidth, "GPU " + s.gpus.begin()->first, int(s.gpus.begin()->second.utilization),
                100, p.green, true);
        else
            bar(loadWidth, t("Очередь"), s.running < 0 ? -1 : s.waiting, s.queue, p.green);
        bar(memoryWidth, "VRAM · " + t("МиБ"), total ? int(used / 1048576) : -1,
            int(total / 1048576), p.link);
        auto rate      = tokenRate(s.rate);
        auto available = speedWidth - textWidth(rate, 13, true) - 8;
        scene.text(x, base + 73, available, fit(t("Генерация"), available, 13), p.muted, 13);
        scene.endText(x, right, base + 73, rate, p.text, 13, true);
    }
    if (active && planning && !monitoring) {
        auto hint = t("Для расчёта сначала остановите сервер.");
        scene.endText(left, right, base + 115, hint, p.warning, 12, true);
    }
    if (restart)
        button(
            monitoring ? right - controls : right - width, base + (monitoring ? 16 : 93),
            monitoring ? 189 : width, t("Нужен перезапуск"), [this] { requestStart(); }, false,
            !monitoring, monitoring ? 36 : 26);
}

void App::render(float width, float height, const Display* display) {
    if (w != width || h != height) {
        // A popup can flip sides and reuse the pressed row for a different item.
        if (!menuItems.empty()) pressed = -1;
        dragging = false;
    }
    w = width;
    h = height;
    // A new override can insert a reset action before the focused control,
    // or remove that row from Changes. Never move Space to another setting.
    string keepFocus;
    if (focus >= 0 && focus < int(targets.size()) && targets[focus].option)
        keepFocus = targets[focus].id;
    targets.clear();
    scene  = {};
    scene.japanese = interfaceLanguage() == "ja";
    side   = 204;
    left   = side + 38;
    right  = w - 38;
    top    = 81;
    const bool stats = server.active() && !onMonitor(*this);
    bottom           = h - (stats ? (draftSettings().contains("memory-plan") ? 150 : 138) : 80);
    scene.box(0, 0, w, h, p.back);
    scene.box(0, 0, side, h, p.side);
    scene.box(side - 1, 0, 1, h, p.edge);
    logo(23, 27, 19);
    scene.text(67, 22, 131, "NInfer-all", p.text, 20, true);
    const char* icons[] = {CUI_ICON_SERVER,   CUI_ICON_GIT_BRANCH, CUI_ICON_PACKAGE,
                           CUI_ICON_DOWNLOAD, CUI_ICON_ACTIVITY,   CUI_ICON_FILE_TEXT,
                           CUI_ICON_MONITOR,  CUI_ICON_INFO};
    int index           = 0;
    for (auto& title : pages) {
        int i = index++;
        if (i == 5 || i == 8) continue;
        float pos   = i >= 6 ? h - 106 + (i - 6) * 42 : 72 + i * 41;
        bool active =
            page == i || (page == 8 && i == (baseModel.empty() ? 0 : 2)) || (page == 9 && i == 0);
        if (active || (mx >= 10 && mx < side - 10 && my >= pos && my < pos + 38))
            scene.box(10, pos, side - 20, 38, p.tint, 8);
        if (active) scene.box(10, pos + 8, 3, 22, p.accent, 2);
        scene.icon(23, pos + 11, icons[i], active ? p.link : p.muted, 16);
        float edge = side - 14;
        if (i == 1 && !state.draft.values.empty())
            edge = countBadge(scene, p, display, side - 20, pos + 9, state.draft.values.size()) - 6;
        scene.text(49, pos + 10, edge - 49, fit(t(title), edge - 49, 13, active),
                   active ? p.link : p.text, 13, active);
        if (i == 3 && cleanupError && !state.replacement.is_null() && !pending)
            scene.box(side - 30, pos + 15, 8, 8, p.warning, 4);
        else if (i == 3 && (prepared || !launcher.queued().empty()))
            scene.box(side - 30, pos + 15, 8, 8, p.accent, 4);
        hit(10, pos, side - 20, 38, [this, i] { nav(i); });
    }
    const bool launch = page == 0 || page == 1;
    auto title        = page == 9 ? t("Файлы настроек") : t(pages.at(page));
    constexpr float launchActions = 417;
    // Keep the two headers aligned and leave 72 px for the localized default profile name.
    constexpr float compactProfile = 64 + 72;
    float titleWidth = launch ? std::min(std::max(204.f, textWidth(title, 21, true) + 25),
                                         right - left - launchActions - compactProfile)
                       : page == 2 || page == 8 ? 211
                                                : right - left - 218;
    const auto edits = launch ? state.changes(catalog) : ProfileChanges{};
    scene.text(left, launch ? 11 : 21, titleWidth, fit(title, titleWidth - 12, 21, true), p.text,
               21, true);
    if (launch) {
        const auto count = edits.count();
        const auto text  = count ? t("Не сохранено") + " · " + number(count) : t("Сохранено");
        const auto color = count ? p.warning : p.muted;
        const auto width = std::min(titleWidth - 31, std::ceil(textWidth(text, 12, true)) + 3);
        scene.text(left, 40, width, fit(text, width, 12, true), color, 12, true);
        scene.icon(left + width + 3, 41, CUI_ICON_ARROW_RIGHT, color, 13);
        hit(
            left, 35, width + 22, 27,
            [this] {
                filterDiff = 2;
                nav(1);
            },
            count ? "unsaved" : "saved");
    }
    if (launch || page == 2 || page == 8) {
        auto name     = profileTitle(state.active);
        auto label    = t("Профиль") + "   " + name;
        float px      = left + titleWidth;
        float desired = std::clamp(textWidth(label, 13, true) + 70, 194.f, 340.f);
        float pw      = std::min(desired, right - px - (page == 0 ? launchActions : 222));
        if (pw > 92) {
            raised(px, 18, pw, 34, p.raised);
            scene.icon(px + 11, 27, CUI_ICON_FILE_TEXT, p.link, 15);
            scene.text(px + 34, 27, pw - 61,
                       fit(textWidth(label, 13, true) <= pw - 64 ? label : name, pw - 64, 13, true),
                       p.text, 13, true);
            scene.icon(px + pw - 22, 28, CUI_ICON_CHEVRON_DOWN, p.text, 14);
            hit(
                px, 18, pw, 34,
                [this, px] {
                    profileX = px;
                    openSheet(Sheet::Profiles);
                },
                "choose-profile");
        }
        if (page == 0) {
            scene.box(right - 401, 16, 178, 38,
                      system.contrast ? p.panel
                      : dark()        ? 0x292f38
                                      : 0xe1e7ee,
                      8);
            segment(
                right - 398, 20, 91, t("Основные"),
                [this] {
                    expert = false;
                    nav(0);
                },
                !expert);
            segment(
                right - 305, 20, 79, t("Эксперт"),
                [this] {
                    expert = true;
                    nav(0);
                },
                expert);
        }
        if (launch) {
            scene.box(right - 208, 18, 208, 34, p.raised, 7);
            glyphButton(right - 208, 18, 174, CUI_ICON_SAVE, t("Сохранить профиль"), [this] {
                state.store(state.active);
                toast(t("Профиль сохранён"));
            });
            scene.box(right - 32, 18, 1, 34, p.edge);
            scene.icon(right - 23, 28, CUI_ICON_CHEVRON_DOWN, p.text, 14);
            hit(
                right - 32, 18, 32, 34,
                [this] {
                    menu(right - 265, 57, 265,
                         {t("Сохранить копию профиля…"), t("Новый профиль"), t("Импорт профиля"),
                          t("Экспорт профиля"), t("Файлы настроек")},
                         [this](int i) {
                             if (i == 4) return nav(9);
                             if (i >= 2) {
                                 choose(i);
                                 return;
                             }
                             createProfile(i == 0);
                         });
                },
                "save-menu");
        } else if (!fromLibrary)
            glyphButton(
                right - 200, 18, 200, CUI_ICON_SLIDERS_HORIZONTAL, t("К настройкам запуска"),
                [this] { nav(0); }, false, true);
    }
    if (page == 8 && fromLibrary)
        glyphButton(
            right - 203, 18, 203, CUI_ICON_ARROW_LEFT, t("В каталог"), [this] { backToLibrary(); },
            false, true);
    if (page == 7 || page == 4 || page == 9)
        glyphButton(
            right - 200, 18, 200, CUI_ICON_SLIDERS_HORIZONTAL, t("К настройкам запуска"),
            [this] { nav(0); }, false, true);
    const float viewScroll = scroll;
    if (sheet != Sheet::None) scroll = pageScroll;
    y      = top - scroll;
    inBody = true;
    scene.clip(top, bottom);
    switch (page) {
    case 0:
        setup(display);
        break;
    case 1:
        changesPage(edits);
        break;
    case 2:
        catalogView();
        break;
    case 3:
        manage();
        break;
    case 4:
        diagnostic();
        break;
    case 7:
        about(display);
        break;
    case 9:
        layers();
        break;
    case 8:
        components();
        break;
    }
    inBody = false;
    scene.clip();
    max_scroll = std::max(0.f, y + scroll - bottom);
    if (sheet == Sheet::None) scrollbar(w);
    dock();
    const auto reset = state.resetCount();
    if (launch && reset) resetUndo(reset);
    // Status messages belong to the underlying page. Keep them out of the
    // sheet's scroll area so they cannot cover its last row of controls.
    if (!notice.empty()) {
        raised(left, bottom - 41, right - left, 40, p.raised);
        scene.text(left + 12, bottom - 31, right - left - 24, notice, p.text, 13, true);
    }
    if (sheet != Sheet::None) {
        scroll = viewScroll;
        if (sheet == Sheet::Profiles)
            profiles(display);
        else
            panel();
    }
    destination = std::clamp(destination, 0.f, max_scroll);
    bool redraw = scroll > max_scroll + .1f;
    if (redraw) scroll = max_scroll;
    if (!modal.empty() && sheet != Sheet::Reference) dialog(display);
    if (!menuItems.empty()) popup();
    if (!keepFocus.empty() && focus >= 0 &&
        (focus >= int(targets.size()) || targets[focus].id != keepFocus)) {
        const auto item = std::find_if(targets.begin(), targets.end(), [&](const Target& t) {
            return t.option && t.id == keepFocus;
        });
        focus           = item == targets.end() ? -1 : int(item - targets.begin());
        redraw          = true;
    }
    if (redraw) return render(width, height, display);
    dirty = false;
}
} // namespace desktop
