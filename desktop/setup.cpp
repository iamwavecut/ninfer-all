#include "window.h"
#include <algorithm>

namespace desktop {
namespace {
string summary(const App& app, const Profile& profile) {
    string label;
    auto add = [&](string name) {
        if (!label.empty()) label += "   ·   ";
        label += name;
    };
    for (auto& part : profile.bindings(app.catalog, app.state.root / "models")) {
        if (part.option == "draft-model")
            add(part.key.empty() ? get(profile.values, "spec", app.t("Драфтер"))
                                 : modelTitle(app.catalog.item(part.key)));
        else if (part.option == "loop-adapter")
            add("Loop");
        else if (part.option == "ngram-table")
            add(part.key.empty() ? app.t("Таблица n-грамм")
                                 : modelTitle(app.catalog.item(part.key)));
        else if (part.option.starts_with("lora"))
            add("LoRA");
        else
            add("--" + part.option);
    }
    if (profile.values.contains("config")) add("--config");
    return label;
}
} // namespace

void App::modelMenu(float anchor) {
    Strings keys, labels;
    auto dir     = state.root / "models";
    auto current = catalog.identify(dir, state.draft.model);
    size_t limit = std::max(3, int((h - 48) / 36) - 3);
    for (auto index : catalog.newest) {
        auto& row = catalog.models[index];
        if (!stored(row)) continue;
        if (keys.size() >= limit) break;
        string key = row[0];
        keys.push_back(key);
        labels.push_back(fit(modelTitle(row), 400, 14) + "   ·   " +
                         row[2].get<string>().substr(0, row[2].get<string>().find('/')) +
                         (current == key ? "   ✓" : ""));
    }
    if (keys.size() == limit) labels.push_back(t("Все модели на диске"));
    labels.push_back(t("Открыть каталог"));
    labels.push_back(t("Ввести путь…"));
    menu(left, anchor, 566, labels, [this, keys, limit](int i) {
        if (size_t(i) < keys.size()) {
            auto row = catalog.item(keys.at(i));
            acquire(catalog.bundle(row, selectedExtras(row)), true);
        } else if (size_t(i) == keys.size() && keys.size() == limit) {
            catalogTab = 1;
            nav(2);
        } else if (size_t(i) == keys.size() + (keys.size() == limit)) {
            catalogTab = 0;
            nav(2);
        } else
            prompt(t("Файл модели"), state.draft.model, t("Выбрать модель"),
                   [this] { changeModel(input); });
    });
}

void App::choosePart(const Json& part, bool enable) {
    auto dir     = state.root / "models";
    auto next    = state.draft;
    string key   = part[0];
    auto owner   = catalog.identify(dir, next.model);
    auto& owners = catalog.links(part).owners;
    require(std::find(owners.begin(), owners.end(), owner) != owners.end(),
            t("Выберите основную модель"));
    next.setPart(catalog, dir, part, enable);
    if (!enable) {
        state.draft = std::move(next);
        return;
    }
    if (next.values.contains("loop-adapter")) {
        auto conflict = next.loopConflict(catalog, owner);
        require(conflict.empty(), t("Конфликт") + "   Loop   ·   " + conflict);
    }
    next.argv(catalog, true);
    for (string option : {"loop-adapter", "ngram-table", "draft-model", "spec"}) {
        auto old = get(state.draft.values, option);
        if (old.empty() || old == get(next.values, option)) continue;
        if (option == "ngram-table" && !catalog.identify(dir, old).empty()) continue;
        if (!confirm(t("Компоненты"),
                     "--" + option + "   " + old + "\n→ " + get(next.values, option),
                     t("Заменить")))
            return;
        break;
    }
    ensureFiles(Json::array({part}), next, false);
}

void App::launchModel() {
    auto& profile      = state.draft;
    const auto dir     = state.root / "models";
    const auto id      = catalog.identify(dir, profile.model);
    const bool managed = !id.empty() && catalog.item(id)[1] == "model";
    const auto parts   = profile.bindings(catalog, dir);
    const float span   = right - left;
    const bool empty   = profile.model.empty();
    auto base          = managed ? catalog.item(id) : Json{};
    if (expert) y = top;
    if (task.valid()) progress();
    if (visible(72)) {
        const auto width = span - 342;
        const bool over  = hover(left, y, width, 68);
        scene.box(left, y, span, 68, p.panel, 9);
        if (over) scene.box(left, y, width, 68, p.tint, 9);
        scene.icon(left + 16, y + 22,
                   managed ? CUI_ICON_PACKAGE
                   : empty ? CUI_ICON_BOX
                           : CUI_ICON_FILE,
                   p.link, 23);
        auto name = managed ? modelTitle(base)
                    : empty ? t("Выбрать модель")
                            : utf8(path(profile.model).filename());
        auto hint = managed ? (catalog.links(base).family == name ? amount(base[5])
                                                                  : catalog.links(base).family) +
                                  "   ·   " + t(stored(base) ? "На диске" : "Файл отсутствует")
                    : empty ? t("Модели из каталога или локальный файл")
                            : profile.model;
        auto list = summary(*this, profile);
        if (expert && !list.empty())
            hint = managed ? t(stored(base) ? "На диске" : "Файл отсутствует") + "   ·   " + list
                           : list;
        scene.text(left + 53, y + 12, width - 98, fit(name, width - 100, 16, true), p.text, 16,
                   true);
        scene.text(left + 53, y + 37, width - 98, fit(hint, width - 100, 13), p.muted, 13);
        scene.icon(left + width - 31, y + 26, CUI_ICON_CHEVRON_DOWN, p.link, 16);
        hit(left, y, width, 68, [this, anchor = y + 72] { modelMenu(anchor); }, "launch-model");
        glyphButton(
            right - 334, y + 17, 174, CUI_ICON_PACKAGE, t("Каталог моделей"),
            [this] {
                catalogTab = 0;
                nav(2);
            },
            empty, !empty);
        glyphButton(right - 154, y + 17, 141, CUI_ICON_FOLDER_OPEN, t("Выбрать файл"),
                    [this] { choose(0); });
    }
    y += 72;
    if (server.active() &&
        (server.launch.model != profile.model || server.launch.bindings(catalog, dir) != parts ||
         get(server.launch.values, "spec") != get(profile.values, "spec"))) {
        if (visible(33)) {
            scene.icon(left + 6, y + 9, CUI_ICON_CLOCK, p.warning, 15);
            auto running = catalog.identify(dir, server.launch.model);
            auto caption = running.empty() ? utf8(path(server.launch.model).filename())
                                           : modelTitle(catalog.item(running));
            auto active  = summary(*this, server.launch);
            if (!active.empty()) caption += "   ·   " + active;
            auto msg = t("Сейчас запущено") + "   " + caption;
            scene.text(left + 30, y + 8, span - 34, fit(msg, span - 40, 13, true), p.warning, 13,
                       true);
        }
        y += 33;
    }
    if (expert) {
        top = y + 9;
        return;
    }
    if (empty && parts.empty()) return;
    bool noExtras =
        parts.empty() && (!managed || (stored(base) && catalog.links(base).optional.empty() &&
                                       catalog.links(base).required.empty()));
    if (noExtras) {
        if (visible(38))
            glyphButton(
                right - 215, y + 3, 215, CUI_ICON_PLUS, t("Добавить компоненты"),
                [this] { nav(8); }, false, true);
        y += 38;
        return;
    }
    if (visible(41)) {
        scene.icon(left, y + 13, CUI_ICON_LAYERS, p.link, 16);
        scene.text(left + 25, y + 11, span - 235, t("Компоненты запуска"), p.text, 14, true);
        glyphButton(
            right - 200, y + 3, 200, CUI_ICON_SLIDERS_HORIZONTAL, t("Настроить файлы"),
            [this] { nav(8); }, false, true);
    }
    y += 41;
    auto row = [&](const char* icon, string label, string detail, string status, bool on,
                   Ink color) {
        scene.box(left, y, span, 53, p.panel, 7);
        scene.icon(left + 18, y + 17, icon, on ? p.link : p.muted, 18);
        scene.text(left + 51, y + 7, span - 403, fit(label, span - 408, 14, true), p.text, 14,
                   true);
        scene.text(left + 51, y + 28, span - 403, fit(detail, span - 408, 12), p.muted, 12);
        scene.endText(right - 342, right - 203, y + 18, status, color, 13, true);
    };
    Strings shown;
    if (managed) {
        const auto& node = catalog.links(base);
        Strings tables   = node.required, optional;
        for (auto& key : node.optional) {
            if (catalog.item(key)[1] == "table")
                tables.push_back(key);
            else
                optional.push_back(key);
        }
        if (!stored(base)) {
            if (visible(55)) {
                row(CUI_ICON_BOX, t("Модель"), base[4], t("Файл отсутствует"), false, p.warning);
                if (!task.valid())
                    glyphButton(
                        right - 185, y + 9, 171, CUI_ICON_DOWNLOAD, t("Скачать модель"),
                        [this, base] { ensureFiles(Json::array({base}), std::nullopt, false); });
            }
            y += 56;
        }
        if (!tables.empty()) {
            auto file     = get(profile.values, "ngram-table");
            auto key      = catalog.identify(dir, file);
            bool known    = std::find(tables.begin(), tables.end(), key) != tables.end();
            auto table    = catalog.item(known ? key : tables.front());
            bool disabled = profile.values.contains("no-ngram-table");
            if (known) shown.push_back(key);
            if (visible(55)) {
                string name = known          ? modelTitle(table)
                              : file.empty() ? t(disabled ? "Отключено" : "Выберите формат")
                                             : utf8(path(file).filename());
                auto text   = t("Таблица n-грамм") + "   ·   " + name;
                std::error_code ec;
                bool present =
                    !file.empty() && (known ? stored(table) : fs::is_regular_file(path(file), ec));
                row(CUI_ICON_DATABASE, text, known ? utf8(path(file).filename()) : amount(table[5]),
                    t(disabled  ? "Отключено"
                      : present ? "Обязательно"
                                : "Нужен файл"),
                    present, present ? p.green : p.warning);
                if (!task.valid()) {
                    auto choose = [this, tables, anchor = y + 47] {
                        Strings labels;
                        for (auto& k : tables) {
                            auto part = catalog.item(k);
                            labels.push_back(modelTitle(part) + "   ·   " + amount(part[5]) +
                                             "   ·   " + t(stored(part) ? "На диске" : "Скачать"));
                        }
                        menu(right - 425, anchor, 425, labels, [this, tables](int i) {
                            choosePart(catalog.item(tables.at(i)), true);
                        });
                    };
                    glyphButton(right - 190, y + 9, 176, CUI_ICON_CHEVRON_DOWN, t("Формат"),
                                choose);
                    hit(left, y, span - 199, 53, choose, "launch-table");
                }
            }
            y += 56;
        }
        for (auto& key : optional) {
            auto part = catalog.item(key);
            auto it =
                std::find_if(parts.begin(), parts.end(), [&](auto& b) { return b.key == key; });
            bool on = it != parts.end();
            if (on) shown.push_back(key);
            string kind = part[1];
            bool draft = kind == "drafter", loop = kind == "adapter";
            string spec =
                draft ? catalog.companions.at("links").at(key).at("spec").get<string>() : "";
            bool vision       = spec == "dmtp" && get(profile.values, "vision") == "on";
            bool conflict     = (loop && get(profile.values, "spec") == "dmtp") ||
                                (spec == "dmtp" && profile.values.contains("loop-adapter"));
            auto incompatible = loop ? profile.loopConflict(catalog, id) : string{};
            bool blocked      = !on && (vision || conflict || !incompatible.empty());
            bool present      = stored(part);
            auto label        = (draft  ? t("Драфтер")
                                 : loop ? t("Адаптер Loop")
                                        : "LoRA") +
                                "   ·   " + modelTitle(part);
            string detail     = t(draft  ? "Предлагает токены для проверки основной моделью."
                                  : loop ? "Повторяет часть слоёв модели."
                                         : "Изменяет поведение модели.");
            if (on && !it->scale.empty()) label += "   × " + it->scale;
            if (on && draft && spec == "dspine" &&
                (!profile.values.contains("config") || profile.values.contains("draft-tokens")))
                label += "   ·   " + t("Глубина") + " " + get(profile.values, "draft-tokens", "7");
            if (on && kind == "lora" && profile.values.contains("lora-init-without-apply"))
                detail += "   ·   " + t("Без применения");
            bool invalid = on && (vision || conflict || !incompatible.empty() ||
                                  (draft && get(profile.values, "spec") != spec));
            if (!incompatible.empty())
                detail = t("Конфликт") + "   ·   " + incompatible;
            else if (vision || conflict)
                detail = t(vision ? "DMTP и Vision несовместимы" : "DMTP и Loop несовместимы");
            if (visible(55)) {
                auto status = invalid   ? t("Конфликт")
                              : present ? (on ? string{} : t("На диске"))
                                        : amount(part[5]);
                row(draft  ? CUI_ICON_ZAP
                    : loop ? CUI_ICON_REPEAT
                           : CUI_ICON_LAYERS,
                    label, detail, status, on,
                    invalid          ? p.warning
                    : present && on  ? p.green
                    : !present && on ? p.warning
                                     : p.muted);
                if (blocked)
                    scene.icon(right - 52, y + 18, CUI_ICON_LOCK, p.warning, 16);
                else if (!task.valid()) {
                    auto change = [this, part, on] { choosePart(part, !on); };
                    if (present || on) {
                        toggle(right - (present ? 94 : 65), y + 15, on, change);
                        if (on && !present)
                            glyphButton(
                                right - 192, y + 9, 113, CUI_ICON_DOWNLOAD, t("Скачать"),
                                [this, part] { choosePart(part, true); }, false, true);
                    } else
                        glyphButton(right - 195, y + 9, 181, CUI_ICON_DOWNLOAD,
                                    t("Скачать и включить"), change, false, true);
                    hit(left, y, span - 201, 53, change, "launch-" + key);
                }
            }
            y += 56;
        }
    }
    for (auto& part : parts) {
        if ((managed && part.option == "ngram-table" && !catalog.links(base).required.empty()) ||
            std::find(shown.begin(), shown.end(), part.key) != shown.end())
            continue;
        if (visible(55)) {
            auto name = part.option.starts_with("lora")             ? "LoRA"
                        : part.option == "draft-model"              ? t("Драфтер")
                        : part.option == "loop-adapter"             ? t("Адаптер Loop")
                        : part.option == "ngram-table"              ? t("Таблица n-грамм")
                        : part.option.starts_with("control-vector") ? t("Вектор управления")
                                                                    : "Graft";
            row(CUI_ICON_FILE, name + "   ·   " + utf8(path(part.file).filename()),
                "--" + part.option + (part.scale.empty() ? "" : "   × " + part.scale),
                t("Локальный файл"), true, p.link);
            glyphButton(
                right - 190, y + 9, 176, CUI_ICON_PENCIL, t("Изменить"),
                [this, k = part.option] { editor(k); }, false, true);
        }
        y += 56;
    }
}
} // namespace desktop
