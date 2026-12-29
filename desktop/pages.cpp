#include "window.h"
#include <algorithm>
#include <cmath>
#include <sstream>

namespace desktop {
namespace {
const Strings pages                   = {"Запуск сервера", "Изменения",   "Каталог моделей",
                                         "Обновления",     "Диагностика", "Профили",
                                         "Настройки",      "О программе", "Компоненты"};
const std::map<string, string> labels = {{"max-context", "Размер контекста"},
                                         {"max-concurrency", "Одновременные запросы"},
                                         {"thinking", "Рассуждения"},
                                         {"vision", "Обработка изображений"},
                                         {"port", "Порт"},
                                         {"host", "Адрес сервера"},
                                         {"device", "Видеокарта"},
                                         {"no-ngram-table", "Таблица n-грамм"},
                                         {"expert-direct", "Прямое чтение с NVMe · Linux"},
                                         {"kv-capacity", "Ёмкость KV-кэша"},
                                         {"kv-dtype", "Формат KV-кэша"},
                                         {"prefix-reuse", "Повторное использование префикса"}};

string lower(string s) {
    for (auto& c : s)
        if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
    return s;
}

string displayName(string k) {
    if (labels.contains(k)) return labels.at(k);
    std::replace(k.begin(), k.end(), '-', ' ');
    if (!k.empty()) k[0] = char(std::toupper(static_cast<unsigned char>(k.front())));
    return k;
}

string joined(const Strings& args) {
    string out = "ninfer-serve";
    for (auto& a : args) {
        out += " '";
        for (auto c : a) out += c == '\'' ? "'\\''" : string(1, c);
        out += "'";
    }
    return out;
}
} // namespace

void App::nav(int next) {
    if (next == 6) {
        openSheet(Sheet::Settings);
        return;
    }
    if (sheet != Sheet::None) openSheet(Sheet::None);
    selectedVersion.clear();
    baseModel.clear();
    extras.clear();
    fromLibrary = false;
    page        = next;
    scroll = destination = 0;
    focus                = -1;
    query.clear();
    group.clear();
    dirty = true;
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

void App::editor(const string& key) {
    auto& o = catalog.options.at(key);
    Strings choices;
    if (o.kind.find('|') != string::npos)
        for (auto& v : split(o.kind, '|')) {
            if ((v[0] >= 'a' && v[0] <= 'z') || std::isdigit(static_cast<unsigned char>(v[0])))
                choices.push_back(v);
        }
    if (o.binary()) choices = {"on", "off"};
    if (key == "max-context") choices = {"8192", "16384", "32768", "65536", "131072"};
    if (key == "max-concurrency")
        for (int n : {1, 2, 4, 8, 16, 32, 64})
            if (n <= state.draft.lanes()) choices.push_back(std::to_string(n));
    if (key == "host") choices = {"127.0.0.1", "0.0.0.0", "::1"};
    if (key == "port") choices = {"8080", "9000", "11434"};
    auto v = get(state.draft.values, key);
    if (v.empty() && o.base.find_first_of(" \n") == string::npos && o.base != "unset" &&
        o.base != "off" && o.base != "none")
        v = o.base;
    prompt(
        "--" + key, v, t("Применить значение"),
        [this, key] {
            Profile next = state.draft;
            if (input.empty())
                next.values.erase(key);
            else
                next.values[key] = input;
            if (key == "ngram-table" && !input.empty()) next.values.erase("no-ngram-table");
            next.argv(catalog);
            state.draft = std::move(next);
        },
        choices);
    editKey = key;
}

void App::row(const Option& o, bool first, bool last) {
    const bool full    = expert || page == 1;
    const float height = full ? 76 : 64;
    if (!visible(height)) {
        y += height + 1;
        return;
    }
    auto& values = state.draft.values;
    string k     = o.name;
    bool changed = values.contains(k);
    auto value   = get(values, k, o.base);
    if (secret(k)) value = changed ? "••••••" : "—";
    bool pinned    = changed && value == o.base;
    const auto x   = right - 254;
    const auto mid = y + height / 2;
    bool over      = mx >= left && mx < right && my >= y && my < y + height && modal.empty() &&
                     menuItems.empty();
    auto fill      = changed ? p.tint : over ? (dark() ? 0x2a3038 : 0xf9fbfe) : p.panel;
    scene.box(left, y, right - left, height, fill, first || last ? 9 : 0);
    if (first && !last) scene.box(left, y + height - 9, right - left, 9, fill);
    if (last && !first) scene.box(left, y, right - left, 9, fill);
    if (changed) scene.box(left, y + 9, 4, height - 18, p.accent, 2);
    auto name = t(displayName(k));
    scene.text(left + 17, y + 11, x - left - 24, name, changed ? p.link : p.text, 14, true);
    auto pretty = [&](string v) {
        if (v == "on" || v == "off" || v == "auto")
            return t(v == "on" ? "Вкл." : v == "off" ? "Выкл." : "Авто");
        if (v.size() > 3 && v.size() < 16 && v.find_first_not_of("0123456789") == string::npos &&
            k != "port" && k != "stats-port")
            return number(std::stoull(v));
        return v;
    };
    string original = t("По умолчанию");
    if (changed || full) original += " · " + pretty(o.base.size() > 38 ? "auto" : o.base);
    if (full) {
        scene.text(left + 17, y + 32, x - left - 25, "--" + k, p.muted, 12);
        float shift = pinned ? 116 : 0;
        if (pinned) {
            scene.icon(left + 17, y + 52, CUI_ICON_CHECK, p.link, 13);
            scene.text(left + 36, y + 51, 99, t("Закреплено"), p.link, 12, true);
        }
        scene.text(left + 17 + shift, y + 51, x - left - 24 - shift, original, p.muted, 12);
        hit(left, y, x - left, height, [this, k] { editor(k); });
    } else {
        static const std::map<string, string> help = {
            {"device", "На какой видеокарте запустить модель."},
            {"max-context", "Общий лимит токенов для запроса и ответа."},
            {"max-concurrency", "Сколько запросов модель обрабатывает параллельно."},
            {"thinking", "Разрешить модели рассуждать перед ответом."},
            {"vision", "Принимать изображения вместе с текстом."},
            {"host", "127.0.0.1 доступен только на этом компьютере."},
            {"port", "Порт для подключения клиентов к API."}};
        string desc = t(help.at(k));
        float last  = x - std::min(176.f, std::max(120.f, (x - left) * .26f));
        scene.text(left + 17, y + 33, last - left - 24, desc, p.muted, 12);
        scene.endText(last, x - 18, mid - 8, original, p.muted, 12);

        hit(left, y, x - left, height, [this, k] { editor(k); });
    }
    if (o.binary() && (value == "on" || value == "off")) {
        bool on     = value == "on";
        auto change = [this, k, on] { state.draft.values[k] = on ? "off" : "on"; };
        toggle(right - 154, mid - 12, on, change);
        hit(right - 103, mid - 18, 54, 36, change);
        scene.text(right - 103, mid - 8, 54, t(on ? "Вкл." : "Выкл."), on ? p.link : p.text, 13,
                   true);
    } else if (o.kind == "flag") {
        auto toggleFlag = [this, k, changed] {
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

        scene.box(x, mid - 10, 20, 20, changed ? p.accent : dark() ? 0x48515d : 0xd7dfe9, 5);
        if (changed) scene.icon(x + 3, mid - 7, CUI_ICON_CHECK, p.onAccent, 15);
        scene.text(x + 29, mid - 8, 173,
                   k == "no-ngram-table" ? t("Отключить при запуске") : "--" + k, p.text, 13);
        hit(x, y, 202, height, toggleFlag);
    } else if (o.kind == "auto|on|off" || o.binary()) {
        float bx = x + 3;
        scene.box(x, mid - 18, 202, 36, p.well, 7);
        for (string v : {"auto", "on", "off"}) {
            if (v == "auto" && o.binary()) continue;
            segment(
                bx, mid - 15, 64, pretty(v), [this, k, v] { state.draft.values[k] = v; },
                value == v);
            bx += 66;
        }
    } else {
        auto limits = state.draft.limits(o);
        if (k == "max-context") limits = t("От 1") + " · " + t("максимум зависит от модели");
        if (k == "kv-capacity") limits = "≥ " + get(values, "max-context", "8192") + " / auto";
        if (k == "device") limits = t("Номера GPU от 0");
        if (k == "max-concurrency" && state.draft.lanes() == 64) limits = t("1–64 или авто");
        if (k == "port") limits = "1–" + number(65535);
        if (o.kind == "N" && limits == "0–2147483647") limits = "≥ 0";
        bool hint = !limits.empty() && limits.size() < 65;
        float fy  = mid - (hint ? 25 : 17);
        const bool automatic =
            full && o.kind.find("auto") != string::npos && o.kind.starts_with("N");

        scene.box(x, fy, 202, 34, p.well, 6);
        if (automatic) {
            scene.box(x, fy, 60, 34, value == "auto" ? p.accent : p.tint, 5);
            scene.text(x + 10, fy + 8, 47, t("Авто"), value == "auto" ? p.onAccent : p.link, 13,
                       true);
            hit(x, fy, 60, 34, [this, k] { state.draft.values[k] = "auto"; });
        }
        auto offset = automatic ? 70 : 11;
        scene.text(x + offset, fy + 9, 176 - offset,
                   value == "auto" && automatic ? t("Своё значение…") : pretty(value),
                   value == "auto" && automatic ? p.muted : p.text, 13, true);
        scene.icon(x + 180, fy + 10, CUI_ICON_CHEVRON_DOWN, p.muted, 13);
        if (hint) scene.endText(x, x + 202, fy + 38, limits, p.muted, 11);
        hit(
            x + (automatic ? 61 : 0), fy, automatic ? 141 : 202, 34,
            [this, k, x, fy] {
                editor(k);
                if (choices.empty()) return;
                auto items = choices;
                items.push_back(t("Своё значение…"));
                if (state.draft.values.contains(k)) items.push_back(t("Сбросить"));
                modal.clear();
                SDL_StopTextInput(window);
                menu(x - 12, fy + 39, 218, items, [this, k, items](int i) {
                    auto v = items.at(i);
                    if (v == t("Своё значение…")) {
                        editor(k);
                        return;
                    }
                    auto next = state.draft;
                    if (v == t("Сбросить"))
                        next.values.erase(k);
                    else
                        next.values[k] = v;
                    next.argv(catalog);
                    state.draft = std::move(next);
                    editKey.clear();
                });
            },
            k);
    }
    if (changed) {
        scene.icon(right - 34, mid - 8, CUI_ICON_ROTATE_CCW, p.link, 16);
        hit(right - 47, mid - 20, 44, 40, [this, k] { state.draft.values.erase(k); });
    }
    y += height + 1;
}

void App::options() {
    auto& args = state.draft.values;
    if (page == 1) {
        if (visible(42)) {
            button(
                left, y, 195, t("Задано вручную") + " · " + std::to_string(args.size()),
                [this] { filterDiff = false; }, !filterDiff);
            button(
                left + 201, y, 140, t("Отличаются"), [this] { filterDiff = 1; }, filterDiff == 1);
            button(
                left + 347, y, 168, t("Изменено в профиле"), [this] { filterDiff = 2; },
                filterDiff == 2);
            button(right - 220, y, 220, t("Сбросить все параметры"), [this] {
                if (confirm("NInfer-all", t("Сбросить все параметры?"), t("Сбросить")))
                    state.draft.values.clear();
            });
        }
        y += 50;
        const auto& saved = state.profiles.at(state.active);
        for (auto& [key, v] : args) {
            auto it = catalog.options.find(key);
            if (it == catalog.options.end()) {
                line("--" + key, "?", t("Сбросить"),
                     [this, key] { state.draft.values.erase(key); });
                continue;
            }
            const auto& opt = it->second;
            if (!filterDiff || (filterDiff == 1 && v != opt.base) ||
                (filterDiff == 2 && get(saved.values, key) != v))
                row(opt);
        }
        if (filterDiff == 2) {
            for (auto& [key, v] : saved.values)
                if (!args.contains(key))
                    line("--" + key, t("По умолчанию"), t("Отменить правки?"),
                         [this, key, v] { state.draft.values[key] = v; });
            if (saved.model != state.draft.model)
                line(t("Файл модели"), state.draft.model, t("Отменить правки?"),
                     [this] { state.draft.model = state.profiles.at(state.active).model; });
        }
        heading("Команда запуска");
        try {
            const auto command = joined(state.draft.argv(catalog, true));
            line(
                "ninfer-serve", command, t("Скопировать команду"),
                [command] { SDL_SetClipboardText(command.c_str()); }, false);
        } catch (const std::exception& e) {
            line("ninfer-serve", e.what(), t("Эксперт"), [this] {
                expert = true;
                nav(0);
            });
        }
        return;
    }
    if (!expert) {
        auto section = [&](string title, const char* glyph, Strings keys) {
            if (visible(48)) {
                scene.icon(left, y + 16, glyph, p.link, 16);
                scene.text(left + 25, y + 15, 300, t(title), p.text, 14, true);
                glyphButton(
                    right - 156, y + 7, 156, CUI_ICON_ROTATE_CCW, t("Сбросить раздел"),
                    [this, keys] {
                        for (auto& k : keys) state.draft.values.erase(k);
                    },
                    false, true);
            }
            y += 48;
            for (size_t i = 0; i < keys.size(); ++i)
                row(catalog.options.at(keys[i]), i == 0, i + 1 == keys.size());
        };
        section("Вычисления", CUI_ICON_CPU,
                {"device", "max-context", "max-concurrency", "thinking", "vision"});
        section("Подключение", CUI_ICON_GLOBE, {"host", "port"});
        if (visible(49)) {
            glyphButton(
                left, y + 9, 243, CUI_ICON_ARROW_RIGHT,
                t("Задано вручную") + " · " + std::to_string(args.size()),
                [this] {
                    filterDiff = 0;
                    nav(1);
                },
                false, true);
            glyphButton(
                right - 211, y + 9, 211, CUI_ICON_ROTATE_CCW, t("Сбросить все параметры"),
                [this] {
                    if (confirm("NInfer-all", t("Сбросить все параметры?"), t("Сбросить")))
                        state.draft.values.clear();
                },
                false, true);
        }
        y += 49;
        return;
    }
    static const Strings common = {"thinking",        "vision",         "prefix-reuse",
                                   "expert-direct",   "no-ngram-table", "max-context",
                                   "max-concurrency", "kv-capacity",    "kv-dtype",
                                   "device",          "host",           "port"};
    static const std::vector<std::pair<string, Strings>> categories = {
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
    float start = left;
    scene.box(left, top, right - left - 177, 36, p.well, 7);
    scene.icon(left + 12, top + 9, CUI_ICON_SEARCH, p.muted, 16);
    scene.text(left + 37, top + 9, right - left - 293,
               query.empty() ? t("Поиск параметров") + "   ·   --kv-capacity" : query, p.muted, 14);
    scene.text(right - 223, top + 10, 45, std::to_string(catalog.options.size()), p.muted, 12);
    hit(left, top, right - left - 177, 36, [this] {
        prompt(t("Поиск параметров"), query, "OK", [this] {
            query  = input;
            scroll = destination = 0;
        });
    });
    glyphButton(right - 165, top, 165, CUI_ICON_PACKAGE, t("Компоненты"), [this] { nav(8); });
    top += 51;
    if (group.empty()) group = categories.front().first;
    float rowHeight = std::min(35.f, (bottom - top) / categories.size());
    std::map<string, Strings> fields;
    fields[categories.front().first] = common;
    for (auto& [key, o] : catalog.options) {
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
        scene.text(left + (groups.empty() ? 34 : 10), py + rowHeight / 2 - 10, n ? 137 : 170,
                   t(title), active ? p.link : p.text, 13, active);
        if (n) {
            scene.box(left + 150, py + rowHeight / 2 - 11, 23, 20, p.tint, 6);
            scene.text(left + 155, py + rowHeight / 2 - 9, 20, std::to_string(n), p.link, 12, true);
        }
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
    auto keys = fields.at(group);
    if (!query.empty()) {
        keys.clear();
        for (auto& [k, opt] : catalog.options)
            if (lower("--" + k + " " + displayName(k) + " " + t(displayName(k)) +
                      (opt.kind == "switch" ? " --no-" + k : ""))
                    .find(lower(query)) != string::npos)
                keys.push_back(k);
    }
    if (visible(42)) {
        scene.text(left, y + 8, right - left - 155,
                   query.empty() ? t(group == categories.front().first ? "Частые настройки" : group)
                                 : query + " · " + std::to_string(keys.size()),
                   p.text, 15, true);
        glyphButton(
            right - 156, y, 156, CUI_ICON_ROTATE_CCW, t("Сбросить раздел"),
            [this, keys] {
                for (auto& k : keys) state.draft.values.erase(k);
            },
            false, true);
    }
    y += 43;
    for (size_t i = 0; i < keys.size(); ++i)
        row(catalog.options.at(keys[i]), i == 0, i + 1 == keys.size());
    left = start;
}

void App::setup() {
    if (!expert) {
        auto& model = state.draft.model;
        if (visible(70)) {
            scene.box(left, y, right - left, 70, p.panel, 9);
            scene.box(left, y, 57, 70, p.tint, 9);
            scene.icon(left + 13, y + 20, CUI_ICON_PACKAGE, p.link, 29);
            scene.text(left + 68, y + 13, right - left - 414,
                       model.empty() ? t("Файл модели") : utf8(path(model).filename()), p.text, 16,
                       true);
            scene.text(left + 68, y + 39, right - left - 412,
                       model.empty() ? ".ninfer   ·   Hugging Face" : model, p.muted, 12);
            glyphButton(
                right - 330, y + 18, 153,
                model.empty() ? CUI_ICON_BOX : CUI_ICON_SLIDERS_HORIZONTAL,
                t(model.empty() ? "Открыть каталог" : "Компоненты"),
                [this] { nav(state.draft.model.empty() ? 2 : 8); }, false, true);
            glyphButton(right - 169, y + 18, 155, CUI_ICON_FOLDER_OPEN, t("Выбрать модель"),
                        [this] { choose(0); });
            hit(left, y, right - left - 335, 70, [this] {
                prompt(t("Выбрать модель"), state.draft.model, "OK",
                       [this] { changeModel(input); });
            });
        }
        y += 70;
    }
    options();
}

void App::profiles() {
    auto store = [this](bool copy) {
        prompt(t(copy ? "Сохранить копию профиля…" : "Новый профиль"), "", t("Сохранить профиль"),
               [this, copy] {
                   require(!state.profiles.contains(input), "Profile name already in use");
                   if (!copy && state.dirty() &&
                       !confirm("NInfer-all", t("Отменить правки?"), t("Новый профиль")))
                       return;
                   auto next = state;
                   if (!copy) next.draft = {};
                   next.store(input);
                   state = std::move(next);
                   nav(0);
               });
    };
    if (visible(39)) {
        button(left, y, 172, t("Новый профиль"), [store] { store(false); }, true);
        button(left + 180, y, 242, t("Сохранить копию профиля…"), [store] { store(true); });
    }
    y += 51;
    for (auto& [name, profile] : state.profiles)
        line(
            name, profile.model, t("Выбрать профиль"),
            [this, name] {
                if (name != state.active) {
                    if (state.dirty() &&
                        !confirm(name, t("Отменить правки?"), t("Выбрать профиль")))
                        return;
                    state.load(name);
                    state.save();
                }
                nav(0);
            },
            name == state.active);
    heading("INI / JSON");
    line(t("Профиль"), "INI / JSON", t("Импорт профиля"), [this] { choose(2); });
    line(t("Профиль"), "INI", t("Экспорт профиля"), [this] { choose(3); });
}

void App::settings() {
    const float width = right - left;
    auto separator    = [&] {
        y += 14;
        scene.box(left, y, width, 1, p.back);
        y += 16;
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
        newTray();
    });
    y += 12;
    scene.box(left, y, width, 42, p.well, 6);
    scene.text(left + 12, y + 13, width / 2, t("Форматы ОС") + "   ·   " + region, p.muted, 13,
               true);
    scene.endText(left + width / 2, right - 12, y + 13,
                  number(12345) + decimal + "67   ·   " + number(1234567), p.muted);
    y += 62;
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
    y += 44;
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
    y += 24;
    auto folder = state.server.empty() ? t("Сервер не настроен") : utf8(state.server);
    scene.text(left, y, width, folder, p.muted, 13);
    y += 26;
    glyphButton(left, y, 237, CUI_ICON_FOLDER_OPEN, t("Подключить из папки…"),
                [this] { choose(1); });
    if (state.server.empty())
        glyphButton(
            left + 247, y, width - 247, CUI_ICON_DOWNLOAD, t("Установить сервер"),
            [this] { nav(3); }, false, true);
    else
        glyphButton(left + 247, y, width - 247, CUI_ICON_MOVE, t("Перенести сервер…"), [this] {
            prompt(t("Перенести сервер"), "", t("Перенести сервер"),
                   [this] { install(path(input), true); });
        });
    y += 36;
    separator();
    label("Окно и системный трей");
    y += 28;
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
    scene.text(left, y, width - 60, t("Проверка версий"), p.text, 14, true);
    scene.text(left, y + 23, width - 60, t(state.daily ? "Раз в сутки" : "Только вручную"), p.muted,
               13);
    hit(left, y, width - 48, 42, daily);
    toggle(right - 42, y + 9, state.daily, daily);
    y += 52;
}

void App::calibration() {
    heading("Профилирование GPU");
    line(t("Профиль видеокарты"),
         "--device-profile   ·   " + get(state.draft.values, "device-profile", "auto"),
         t("Настроить режим"), [this] { editor("device-profile"); });
    if (calibrator.active()) {
        line("ninfer-calibrate", t("В работе"), t("Остановить"), [this] {
            if (confirm("ninfer-calibrate", t("Остановить профилирование?"), t("Остановить")))
                calibrator.stop();
        });
    } else {
        line("ninfer-calibrate", t("Для измерения освободите GPU"), t("Измерить заново"), [this] {
            require(!server.active() && !pending && !task.valid(), t("Сначала остановите сервер"));
            sendReport = false;
            prompt(t("Номер GPU"), get(state.draft.values, "device", "0"), t("Продолжить"),
                   [this] {
                       bool send   = sendReport;
                       auto device = input;
                       sendReport  = false;
                       auto info   = t("Для измерения освободите GPU") + "\nGPU " + device + "\n";
                       if (send)
                           info += "https://ninfer-all.selit.ski/v1/ninfer/profiles\n" +
                                   t("Отчёт содержит модель GPU, версии CUDA и результаты "
                                     "измерений. Согласие действует один раз.");
                       if (confirm("ninfer-calibrate", info,
                                   t(send ? "Измерить и отправить отчёт" : "Только локально")))
                           calibrator.calibrate(state.server, device, send);
                   },
                   {"0", "1", "2"});
        });
    }
}

void App::diagnostic() {
    auto& a     = server.active() ? server.network : state.draft.values;
    string root = endpoint(a);
    auto copy   = [this](const string& value) {
        SDL_SetClipboardText(value.c_str());
        toast(t("Скопировано"));
    };
    if (server.active()) {
        const auto& sample = server.sample;
        if (sample.running >= 0)
            heading(t("Очередь") + "   " + number(sample.waiting) + " / " + number(sample.queue));
        heading("GPU · VRAM");
        for (auto& [id, gpu] : sample.gpus) {
            if (visible(60)) {
                const auto load =
                    gpu.utilization < 0 ? "—" : std::to_string(int(gpu.utilization)) + " %";
                const auto memory =
                    gpu.used < 0 || gpu.total <= 0
                        ? "—"
                        : amount(uint64_t(gpu.used)) + " / " + amount(uint64_t(gpu.total));
                scene.text(left, y, right - left,
                           "GPU " + id + "    " + load + "     ·     VRAM    " + memory, p.text, 14,
                           true);
                scene.box(left, y + 29, right - left, 6, p.raised, 3);
                if (gpu.used > 0 && gpu.total > 0)
                    scene.box(left, y + 29, (right - left) * std::min(1., gpu.used / gpu.total), 6,
                              p.accent, 3);
            }
            y += 60;
        }
        if (sample.gpus.empty()) heading("—");
        if (!sample.error.empty()) heading(sample.error);
    }
    calibration();
    heading("Журнал");
    auto lines = split(server.log + "\n" + calibrator.log, '\n');
    if (visible(105)) {
        scene.box(left, y, right - left, 100, p.well, 7);
        for (int i = 0; i < 4 && i < int(lines.size()); i++)
            scene.text(left + 12, y + 10 + i * 20, right - left - 168,
                       lines[std::max(0, int(lines.size()) - 4) + i], p.text, 12);
        button(right - 150, y + 32, 135, t("Копировать"),
               [this, copy] { copy(server.log + "\n" + calibrator.log); });
    }
    y += 110;
    heading("Клиенты");
    auto address = [&](string name, string value) {
        if (visible(54)) {
            const bool over = hover(left, y, right - left, 54);
            scene.box(left, y, right - left, 53, over ? p.tint : p.panel, 4);
            scene.text(left + 16, y + 8, right - left - 194, name, p.text, 14, true);
            scene.text(left + 16, y + 28, right - left - 194, value, p.muted, 13);
            scene.endText(right - 184, right - 46, y + 18, t("Копировать URL"), p.link, 13, true);
            scene.icon(right - 34, y + 18, CUI_ICON_COPY, p.link, 16);
        }
        hit(left, y, right - left, 54, [this, copy, value] {
            auto begin = value.find('{'), end = value.find('}');
            if (begin == string::npos || end == string::npos) {
                copy(value);
                return;
            }
            prompt(value.substr(begin + 1, end - begin - 1), "", t("Копировать URL"),
                   [this, copy, value, begin, end] {
                       require(!input.empty(), "Enter an identifier");
                       string id;
                       constexpr char hex[] = "0123456789ABCDEF";
                       for (unsigned char c : input) {
                           if (std::isalnum(c) || c == '-' || c == '_' || c == '.' || c == '~')
                               id += char(c);
                           else {
                               id += '%';
                               id += hex[c >> 4];
                               id += hex[c & 15];
                           }
                       }
                       copy(value.substr(0, begin) + id + value.substr(end + 1));
                   });
        });
        y += 54;
    };
    address("OpenAI", root + "/v1");
    address("Anthropic", root);
    heading("Все маршруты");
    for (auto& item : catalog.routes) {
        string url = item[1], condition = item[2];
        if (condition == "stats" && endpoint(a, true) != root)
            address("Stats  ·  " + url, endpoint(a, true) + url);
        address(item[0].get<string>() + "  " + url, root + url);
    }
}

void App::logo(float x, float pos, float height) {
    // The three paths in site/logo.svg use a 47 × 24 view box after cropping.
    const float unit = height / 24;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < height; ++j)
            scene.box(x + (14 * i + 10) * unit - (j + .5f) * 10 / 24, pos + j, 9 * unit, 1,
                      i == 2 ? 0x007d72 : 0x2059d7);
}

void App::about() {
    const float span = right - left;
    logo(left, y + 20, 40);
    scene.text(left + 96, y + 8, span - 96, "NInfer-all", p.text, 30, true);
    scene.text(left + 96, y + 50, span - 96, t("Локальный сервер для языковых моделей"), p.muted);
    y += 92;
    const string tag = release.is_object() ? release.value("tag_name", "") : "";
    const bool newer = newerRelease(version, tag);
    auto versionRow  = [&](const char* glyph, string title, string hint, string value, Ink color) {
        float width   = std::min(span * .46f, textWidth(value, 14, true));
        const float x = right - 20 - width;
        scene.icon(left + 20, y + 18, glyph, p.link);
        scene.text(left + 50, y + 17, 176, t(title), p.text, 14, true);
        scene.endText(left + 234, std::min(right - 205, x - 28), y + 18, hint, color, 13, true);
        if (!value.empty()) {
            if (value == selectedVersion || hover(x - 6, y + 5, width + 14, 42))
                scene.box(x - 6, y + 10, width + 12, 31, p.tint, 5);
            scene.endText(x, right - 20, y + 17, value, p.text, 14, true);
            hit(
                x - 6, y + 5, width + 14, 42, [this, value] { selectedVersion = value; },
                "version");
        }
        y += 52;
    };
    scene.box(left, y, span, 156, p.panel, 9);
    versionRow(CUI_ICON_MONITOR, "Лаунчер", "", DESKTOP_VERSION, p.muted);
    scene.box(left + 18, y, span - 36, 1, p.back);
    string build = server.sample.version.empty() ? version : server.sample.version;
    if (build.starts_with("ninfer-serve ")) build.erase(0, 13);
    const bool live = server.active() && server.sample.healthy;
    versionRow(CUI_ICON_SERVER, "Сервер",
               t(live              ? "Запущен"
                 : server.active() ? "Запускается"
                 : version.empty() ? "Сервер не настроен"
                                   : "Остановлен"),
               build.empty() ? "—" : build, live ? p.green : p.muted);
    const bool over = hover(left, y, span, 52);
    scene.box(left, y, span, 52, over ? p.raised : p.tint, 8);
    scene.box(left, y, span, 8, over ? p.raised : p.tint);
    scene.icon(left + 20, y + 18, CUI_ICON_DOWNLOAD, p.link);
    scene.text(left + 50, y + 17, span - 310,
               prepared          ? t("Готово к установке")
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
                    showError(SDL_GetError());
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

void App::start() {
    require(!installing, t("Установка сервера"));
    require(!calibrator.active(), "GPU profiling in progress");
    if (server.active()) {
        server.stop();
        if (pending) rollback(false);
    } else if (version.empty())
        nav(3);
    else
        server.start(state.server, catalog, state.draft, state.active);
}

void App::dock() {
    auto& s     = server.sample;
    auto active = server.active();
    float base  = bottom + 8;

    scene.box(side, base, w - side, h - base, p.panel);
    auto color = active ? (s.healthy ? p.green : p.warning) : p.muted;
    scene.box(left, base + 15, 38, 38, active ? p.tint : p.well, 12);
    if (active)
        scene.icon(left + 9, base + 24, CUI_ICON_ACTIVITY, color, 20);
    else
        scene.box(left + 13, base + 28, 12, 12, p.muted, 2);
    const bool wide = right - left > 845;
    scene.text(left + 49, base + 13, right - left - 432,
               t(active            ? (s.healthy ? "Сервер запущен" : "Сервер запускается")
                 : version.empty() ? "Сервер не настроен"
                                   : "Сервер остановлен"),
               active ? color : p.text, 15, true);
    if (active && right - left > 934) {
        auto seconds = (SDL_GetTicks() - server.started) / 1000;
        auto time    = [](uint64_t t) { return (t < 10 ? "0" : "") + std::to_string(t); };
        scene.text(left + 240, base + 14, 122,
                   time(seconds / 3600) + ":" + time(seconds / 60 % 60) + ":" + time(seconds % 60),
                   p.muted, 13, true);
    }
    scene.text(left + 49, base + 36, right - left - (wide ? 565 : 403),
               active            ? endpoint(server.network) + "   ·   " + server.name
               : version.empty() ? "NInfer-all Runtime"
                                 : endpoint(state.draft.values),
               p.muted, 13);
    if (active) {
        scene.box(right - 189, base + 16, 189, 36, dark() ? 0x493438 : 0xf9e4e6, 7);
        auto red = dark() ? 0xff9a9b : 0xaf2833;
        scene.box(right - 175, base + 29, 10, 10, red, 2);
        scene.text(right - 155, base + 25, 150, t("Остановить сервер"), red, 13, true);
        hit(right - 189, base + 16, 189, 36, [this] { start(); });
    } else
        glyphButton(
            right - 189, base + 16, 189, version.empty() ? CUI_ICON_DOWNLOAD : CUI_ICON_PLAY,
            t(version.empty() ? "Установить сервер" : "Запустить сервер"), [this] { start(); },
            true);
    glyphButton(right - 325, base + 16, 124, CUI_ICON_ACTIVITY, t("Монитор"), [this] { nav(4); });
    if (wide)
        glyphButton(right - 518, base + 16, 181, CUI_ICON_TERMINAL, t("Команда запуска"), [this] {
            prompt(t("Команда запуска"), joined(state.draft.argv(catalog, true)), t("Копировать"),
                   [this] {
                       SDL_SetClipboardText(input.c_str());
                       toast(t("Скопировано"));
                   });
        });
    if (active) {
        float width = (right - left - 63) / 4;
        auto bar    = [&](int i, string label, int count, int limit, Ink color) {
            auto x               = left + i * (width + 21);
            const string reading = count < 0
                                       ? "—"
                                       : number(count) + (limit == 100 && i == 1 && !s.gpus.empty()
                                                              ? " %"
                                                              : " / " + number(limit));
            auto available       = width - textWidth(reading, 13, true) - 8;
            scene.text(x, base + 73, available, label, p.muted, 13);
            scene.endText(x, x + width, base + 73, reading, p.text, 13, true);
            scene.box(x, base + 100, width, 6, p.well, 3);
            if (limit > 0 && count > 0)
                scene.box(x, base + 100, width * std::min(1.f, float(count) / limit), 6, color, 3);
            if (i == 0 && limit > 1 && limit <= 24)
                for (int j = 1; j < limit; j++)
                    scene.box(x + width * j / limit - 1, base + 99, 2, 8, p.panel);
        };
        bar(0, t("Занято мест"), s.running, s.capacity, p.accent);
        double used = 0, total = 0;
        for (auto& [id, gpu] : s.gpus)
            if (gpu.used >= 0 && gpu.total > 0) {
                used += gpu.used;
                total += gpu.total;
            }
        if (!s.gpus.empty())
            bar(1, "GPU " + s.gpus.begin()->first, int(s.gpus.begin()->second.utilization), 100,
                p.green);
        else
            bar(1, t("Очередь"), s.running < 0 ? -1 : s.waiting, s.queue, p.green);
        bar(2, "VRAM · MiB", total ? int(used / 1048576) : -1, int(total / 1048576),
            dark() ? 0x4abde4 : 0x0076a7);
        auto rate =
            s.running < 0 ? "—" : number(uint64_t(std::max(0., std::round(s.rate)))) + " tok/s";
        scene.text(right - width, base + 73, width - textWidth(rate, 13, true) - 8, t("Генерация"),
                   p.muted, 13);
        scene.endText(right - width, right, base + 73, rate, p.text, 13, true);
        if (server.launch != state.draft)
            button(
                left + 3 * (width + 21), base + 93, width, t("Нужен перезапуск"),
                [this] {
                    state.draft.argv(catalog);
                    require(!pending, "Waiting for server readiness");
                    if (!confirm("NInfer-all",
                                 t("Активные запросы прервутся.") + "\n" + state.active,
                                 t("Остановить и перезапустить")))
                        return;
                    auto before = server.launch;
                    auto name   = server.name;
                    server.stop();
                    try {
                        start();
                    } catch (...) {
                        server.start(state.server, catalog, before, name);
                        throw;
                    }
                },
                false, true, 26);
    }
}

void App::render(float width, float height) {
    w = width;
    h = height;
    targets.clear();
    scene  = {};
    side   = 204;
    left   = side + 38;
    right  = w - 38;
    top    = 81;
    bottom = h - (server.active() ? 138 : 80);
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
        bool active = page == i || (page == 8 && i == 2);
        if (active || (mx >= 10 && mx < side - 10 && my >= pos && my < pos + 38))
            scene.box(10, pos, side - 20, 38, p.tint, 8);
        if (active) scene.box(10, pos + 8, 3, 22, p.accent, 2);
        scene.icon(23, pos + 11, icons[i], active ? p.link : p.muted, 16);
        scene.text(49, pos + 10, side - 63, t(title), active ? p.link : p.text, 13, active);
        if (i == 3 && prepared) scene.box(side - 30, pos + 15, 8, 8, p.accent, 4);
        if (i == 1 && !state.draft.values.empty()) {
            scene.box(side - 43, pos + 9, 22, 20, p.tint, 6);
            scene.text(side - 38, pos + 11, 20, std::to_string(state.draft.values.size()), p.link,
                       12, true);
        }
        hit(10, pos, side - 20, 38, [this, i] { nav(i); });
    }
    const bool launch = page == 0 || page == 1;
    scene.text(left, launch ? 10 : 21, right - left, t(pages.at(page)), p.text, 22, true);
    if (launch) {
        auto changes = state.dirty();
        scene.icon(left, 44, changes ? CUI_ICON_PENCIL : CUI_ICON_CHECK,
                   changes ? p.warning : p.muted, 14);
        scene.text(left + 20, 42, 196, t(changes ? "Правки в профиле" : "Профиль сохранён"),
                   changes ? p.warning : p.muted, 12);
    }
    if (launch || page == 2 || page == 8) {
        float px = left + (page == 2 ? 211 : 184), pw = std::min(194.f, right - px - 407);
        if (pw > 92) {
            raised(px, 18, pw, 34, p.raised);
            scene.icon(px + 11, 27, CUI_ICON_FILE_TEXT, p.link, 15);
            scene.text(px + 34, 27, pw - 61, (pw > 168 ? t("Профиль") + "   " : "") + state.active,
                       p.text, 13, true);
            scene.icon(px + pw - 22, 28, CUI_ICON_CHEVRON_DOWN, p.text, 14);
            hit(px, 18, pw, 34, [this, px] {
                Strings names;
                for (auto& [key, profile] : state.profiles) {
                    if (names.size() == 9) break;
                    names.push_back(key);
                }
                names.push_back(t("Профили") + "…");
                menu(px, 58, 264, names, [this, names](int i) {
                    if (i == int(names.size()) - 1) {
                        nav(5);
                        return;
                    }
                    if (state.active != names[i] &&
                        (!state.dirty() ||
                         confirm(names[i], t("Отменить правки?"), t("Выбрать профиль")))) {
                        state.load(names[i]);
                        state.save();
                        nav(0);
                    }
                });
            });
        }
        if (page == 0) {
            scene.box(right - 401, 16, 178, 38, dark() ? 0x292f38 : 0xe1e7ee, 8);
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
            hit(right - 32, 18, 32, 34, [this] {
                menu(right - 265, 57, 265,
                     {t("Сохранить копию профиля…"), t("Новый профиль"), t("Импорт профиля"),
                      t("Экспорт профиля")},
                     [this](int i) {
                         if (i >= 2) {
                             choose(i);
                             return;
                         }
                         prompt(t(i ? "Новый профиль" : "Сохранить копию профиля…"), "",
                                t("Сохранить профиль"), [this, i] {
                                    require(!state.profiles.contains(input),
                                            "Profile name already in use");
                                    if (i && state.dirty() &&
                                        !confirm("NInfer-all", t("Отменить правки?"),
                                                 t("Новый профиль")))
                                        return;
                                    auto next = state;
                                    if (i) next.draft = {};
                                    next.store(input);
                                    state = std::move(next);
                                    nav(0);
                                });
                     });
            });
        } else if (!fromLibrary)
            glyphButton(
                right - 200, 18, 200, CUI_ICON_SLIDERS_HORIZONTAL, t("К настройкам запуска"),
                [this] { nav(0); }, false, true);
    }
    if (page == 8 && fromLibrary)
        glyphButton(
            right - 203, 18, 203, CUI_ICON_ARROW_LEFT, t("В каталог"), [this] { backToLibrary(); },
            false, true);
    if (page == 7)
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
        setup();
        break;
    case 1:
        options();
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
    case 5:
        profiles();
        break;
    case 7:
        about();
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
    if (sheet != Sheet::None) {
        scroll = viewScroll;
        panel();
    }
    destination = std::clamp(destination, 0.f, max_scroll);
    if (scroll > max_scroll + .1f) {
        scroll = max_scroll;
        render(width, height);
        return;
    }
    if (!notice.empty()) {
        raised(left, bottom - 41, right - left, 40, p.raised);
        scene.text(left + 12, bottom - 31, right - left - 24, notice, p.text, 13, true);
    }
    if (!modal.empty()) dialog();
    if (!menuItems.empty()) popup();
    dirty = false;
}
} // namespace desktop
