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
                                 : app.modelTitle(app.catalog.item(part.key)));
        else if (part.option == "loop-adapter")
            add("Loop");
        else if (part.option == "ngram-table")
            add(part.key.empty() ? app.t("Таблица n-грамм")
                                 : app.modelTitle(app.catalog.item(part.key)));
        else if (part.option.starts_with("lora"))
            add("LoRA");
        else
            add("--" + part.option);
    }
    return label;
}
} // namespace

void App::modelMenu(float anchor) {
    Strings keys, labels;
    auto dir     = state.root / "models";
    auto current = catalog.identify(dir, draftLaunch().model);
    int selected = -1;
    for (auto index : catalog.newest) {
        auto& row = catalog.models[index];
        if (!stored(row)) continue;
        string key = row[0];
        if (current == key) selected = int(keys.size());
        keys.push_back(key);
        labels.push_back(fit(modelTitle(row), 400, 14) + "   ·   " +
                         row[2].get<string>().substr(0, row[2].get<string>().find('/')));
    }
    if (!keys.empty()) labels.push_back(t("Все модели на диске"));
    const int openCatalog = int(labels.size());
    labels.push_back(t("Открыть каталог"));
    labels.push_back(t("Ввести путь…"));
    menu(
        left, anchor, 566, std::move(labels),
        [this, keys = std::move(keys), openCatalog](int i) {
            if (size_t(i) < keys.size()) {
                auto row = catalog.item(keys.at(i));
                acquire(catalog.bundle(row, selectedExtras(row)), true);
            } else if (i <= openCatalog) {
                catalogTab = i == openCatalog ? 0 : 1;
                nav(2);
            } else
                prompt("Файл модели", state.draft.model, "Выбрать модель",
                       [this] { changeModel(field.text()); });
        },
        {}, selected, MenuAnchor::Left);
}

void App::choosePart(const Json& part, bool enable) {
    auto dir     = state.root / "models";
    auto next    = state.draft;
    string key   = part[0];
    auto owner   = catalog.identify(dir, draftLaunch().model);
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

bool App::memoryEstimate(bool noExtras) {
    const auto& args = preview.effective.values;
    if (estimate &&
        (previewFailed || estimate->source != previewSource ||
         estimate->effective != preview.effective || state.active != planner.name ||
         estimate->runtime != state.server || estimate->version != version || server.active()))
        estimate.reset();
    if (verifying || server.active() || args.contains("memory-plan") ||
        preview.effective.model.empty() || routerMode(args) || args.contains("copies") ||
        modelInfo().actionModel || previewFailed)
        return false;

    // Keep room for both connection controls on a standard desktop. On narrow
    // windows the component action has its own row below the estimate.
    const bool paired      = !expert && right - left >= 940;
    constexpr float height = 46;
    const auto pos         = y;
    const bool shown       = visible(height);
    y += height;
    if (!shown) return paired;

    const bool busy   = planner.active();
    const bool report = estimate && !busy;
    const auto label  = t(version.empty() ? "Установить сервер" : "Рассчитать память");
    // Keep the component action out of the estimate button's hit area while
    // the child runs. A second click must never open the component editor.
    const auto width = textWidth(label, 13, true) + 52;
    auto span        = right - left - width - 8;
    if (paired) {
        const auto title       = t(noExtras ? "Добавить компоненты" : "Компоненты запуска");
        const auto buttonWidth = textWidth(title, 13, true) + 52;
        span -= buttonWidth + 8;
        glyphButton(
            left + span + 8, pos + 6, buttonWidth,
            noExtras ? CUI_ICON_PLUS : CUI_ICON_SLIDERS_HORIZONTAL, title, [this] { nav(8); },
            false, true);
    }
    if (!busy) {
        const auto before = targets.size();
        glyphButton(
            right - width, pos + 6, width,
            version.empty() ? CUI_ICON_PACKAGE
            : report        ? CUI_ICON_REFRESH_CW
                            : CUI_ICON_CPU,
            label,
            [this] {
                if (version.empty()) return nav(3);
                requestStart(LaunchMode::Estimate);
            },
            false, true);
        if (before != targets.size())
            targets.back().id = version.empty() ? "estimate-install" : "estimate-memory";
    }
    if (report) {
        if (hover(left, pos, span, height)) scene.box(left, pos, span, height, p.tint, 7);
        scene.icon(left + span - 22, pos + 16, CUI_ICON_CHEVRON_RIGHT, p.link, 14);
        hit(left, pos, span, height, [this] { diagnosticsTab(Tab::Log); }, "estimate-report");
    }
    const auto& plan = planSummary;
    if (report && planner.exitStatus == 0 && (!plan.vram.empty() || plan.tokens)) {
        auto vram = planSize(plan.vram);
        if (auto approx = plan.approximateBuffers(args)) vram = amount(*approx);
        auto title = t("Буферы в VRAM");
        if (plan.devices.size() > 1) title += " · " + number(plan.devices.size()) + " GPU";
        const auto part = (span - 44) / 3;
        auto cell       = [&](int i, const string& caption, const string& value) {
            const float x = left + 14 + i * part;
            scene.text(x, pos + 4, part - 6, fit(caption, part - 8, 12), p.muted, 12);
            scene.text(x, pos + 21, part - 6, fit(value, part - 8, 15, true), i ? p.text : p.link,
                       15, true);
        };
        cell(0, title, vram == "—" ? vram : "≈ " + vram);
        cell(1, t("KV-кэш"), plan.kv.empty() ? t("Нет в отчёте") : planSize(plan.kv));
        cell(2, t("Токены в KV-кэше"), plan.tokens ? number(plan.tokens) : "—");
        return paired;
    }
    const bool failed = report && planner.exitStatus.value_or(0) != 0;
    scene.icon(left + 15, pos + 14,
               busy     ? CUI_ICON_CLOCK
               : failed ? CUI_ICON_TRIANGLE_ALERT
                        : CUI_ICON_INFO,
               failed ? p.warning : p.muted, 17);
    const auto hint =
        report
            ? (planner.exitStatus == 0 ? t("Нет в отчёте") : planStatus()) + "   ·   " + t("Журнал")
        : busy            ? planStatus() + "   ·   " + planModel
        : version.empty() ? t("Для оценки VRAM и KV-кэша нужен сервер.")
                          : t("VRAM и KV-кэш · Проверка временно занимает память GPU.");
    scene.text(left + 44, pos + 14, span - 76, fit(hint, span - 78, 13),
               failed   ? p.warning
               : report ? p.link
                        : p.muted,
               13);
    return paired;
}

void App::launchModel() {
    auto& profile      = draftLaunch();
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
        if (!empty && !managed && modelInfo().known()) hint = modelInfo().name + "   ·   " + hint;
        auto list = summary(*this, profile);
        if (!preview.modelSource.empty())
            hint = t("Из файла настроек") + "   ·   " + utf8(path(preview.modelSource).filename()) +
                   (managed ? "   ·   " + t(stored(base) ? "На диске" : "Файл отсутствует") : "");
        if (expert && !list.empty())
            hint = managed ? t(stored(base) ? "На диске" : "Файл отсутствует") + "   ·   " + list
                           : list;
        const bool local    = !empty && !managed;
        const bool pathHint = local && preview.modelSource.empty() && (!expert || list.empty());
        scene.text(left + 53, y + 12, width - 98,
                   local ? fitPath(name, width - 102, 16, true) : fit(name, width - 100, 16, true),
                   p.text, 16, true);
        scene.text(left + 53, y + 37, width - 98,
                   pathHint ? fitPath(hint, width - 102, 13) : fit(hint, width - 100, 13), p.muted,
                   13);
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
    const auto& info = modelInfo();
    auto issues      = launchIssues();
    if (!issues.empty()) {
        auto& problem = issues.front();
        if (visible(46)) {
            const auto key = problem.key;
            const bool inherited =
                key == "model" ? !preview.modelSource.empty() : preview.sources.contains(key);
            const auto color = problem.warning ? p.link : p.warning;
            const auto label = key == "model"
                                   ? issueText(problem)
                                   : (problem.fromHelp ? t("Сервер") : info.name) + "   ·   --" +
                                         key + "   ·   " + issueText(problem);
            if (hover(left, y, span, 43)) scene.box(left, y, span, 43, p.tint, 7);
            scene.icon(left + 15, y + 13, problem.warning ? CUI_ICON_INFO : CUI_ICON_TRIANGLE_ALERT,
                       color, 17);
            scene.text(left + 44, y + 13, span - 86, fit(label, span - 88, 13, true), color, 13,
                       true);
            scene.icon(right - 32, y + 14, CUI_ICON_CHEVRON_RIGHT, color, 14);
            hit(
                left, y, span, 43,
                [this, key, inherited] {
                    if (inherited)
                        nav(9);
                    else if (key == "model")
                        choose(0);
                    else
                        editor(key);
                },
                "model-issue");
        }
        y += 46;
    }
    if (state.draft.values.contains("config") || !state.draft.directory.empty()) {
        if (visible(38)) {
            auto count = split(get(state.draft.values, "config"), '\n').size();
            string title =
                count ? t("Файлы настроек") + "  ·  " + number(count) : t("Рабочая папка");
            auto color = previewFailed ? p.warning : p.link;
            if (hover(left, y, span, 38)) scene.box(left, y, span, 38, p.tint, 7);
            scene.icon(left + 16, y + 11, CUI_ICON_LAYERS, color, 16);
            float offset = std::min(span * .45f, textWidth(title, 13, true) + 22);
            scene.text(left + 44, y + 10, offset, fit(title, offset - 6, 13, true), color, 13,
                       true);
            scene.text(left + 44 + offset, y + 10, span - offset - 93,
                       previewFailed ? fit(t("Проверьте файл настроек"), span - offset - 96, 13)
                                     : fitPath(utf8(state.draft.directory), span - offset - 97, 13),
                       previewFailed ? p.warning : p.muted, 13);
            scene.icon(right - 32, y + 11, CUI_ICON_CHEVRON_RIGHT, p.link, 16);
            hit(left, y, span, 38, [this] { nav(9); }, "open-layers");
        }
        y += 40;
    }
    auto changedOptions = [&] {
        for (auto key : {"spec", "draft-tokens", "loop-passes", "default-graft",
                         "lora-init-without-apply", "control-vector-layer-range"})
            if (get(server.effective.values, key) != get(profile.values, key)) return true;
        return false;
    };
    if (server.active() && (server.effective.model != profile.model ||
                            server.effective.bindings(catalog, dir) != parts || changedOptions())) {
        if (visible(33)) {
            scene.icon(left + 6, y + 9, CUI_ICON_CLOCK, p.warning, 15);
            auto running = catalog.identify(dir, server.effective.model);
            auto caption = running.empty() ? utf8(path(server.effective.model).filename())
                                           : modelTitle(catalog.item(running));
            auto active  = summary(*this, server.effective);
            if (!active.empty()) caption += "   ·   " + active;
            auto msg = t("Сейчас запущено") + "   " + caption;
            scene.text(left + 30, y + 8, span - 34, fit(msg, span - 40, 13, true), p.warning, 13,
                       true);
        }
        y += 33;
    }
    const bool noExtras = !expert && parts.empty() &&
                          (!managed || (stored(base) && catalog.links(base).optional.empty() &&
                                        catalog.links(base).required.empty()));
    const bool paired   = memoryEstimate(noExtras);
    if (expert) {
        top = y + 9;
        return;
    }
    if (empty && parts.empty()) return;
    if (noExtras) {
        if (paired) return;
        if (visible(38))
            glyphButton(
                right - 215, y + 3, 215, CUI_ICON_PLUS, t("Добавить компоненты"),
                [this] { nav(8); }, false, true);
        y += 38;
        return;
    }
    if (!paired && visible(41)) {
        scene.icon(left, y + 13, CUI_ICON_LAYERS, p.link, 16);
        scene.text(left + 25, y + 11, span - 235, t("Компоненты запуска"), p.text, 14, true);
        glyphButton(
            right - 200, y + 3, 200, CUI_ICON_SLIDERS_HORIZONTAL, t("Настроить файлы"),
            [this] { nav(8); }, false, true);
    }
    if (!paired) y += 41;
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
                string source = get(preview.sources, disabled ? "no-ngram-table" : "ngram-table");
                row(CUI_ICON_DATABASE, text,
                    !source.empty() ? utf8(path(source).filename())
                    : known         ? utf8(path(file).filename())
                                    : amount(table[5]),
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
            bool vision       = spec == "dmtp" && !profile.vision().enabledBy.empty();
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
            if (on && kind == "lora")
                label = "LoRA #" + number(it->index) + "   ·   " + modelTitle(part);
            if (on && draft && spec == "dspine")
                label += "   ·   " + t("Глубина") + " " + get(profile.values, "draft-tokens", "7");
            if (on && kind == "lora" && get(profile.values, "lora-init-without-apply") == "on")
                detail += "   ·   " + t("Без применения");
            bool invalid = on && (vision || conflict || !incompatible.empty() ||
                                  (draft && get(profile.values, "spec") != spec));
            if (!incompatible.empty())
                detail = t("Конфликт") + "   ·   " + incompatible;
            else if (vision || conflict)
                detail = t(vision ? "DMTP и Vision несовместимы" : "DMTP и Loop несовместимы");
            bool inherited = on && preview.sources.contains(it->option);
            if (inherited && !invalid)
                detail = t("Из файла настроек") + "   ·   " +
                         utf8(path(preview.sources.at(it->option)).filename());
            if (visible(55)) {
                auto status = invalid   ? t("Конфликт")
                              : present ? (on ? string{} : t("На диске"))
                                        : amount(part[5]);
                if (on && kind == "lora" && present && !invalid && !inherited) status.clear();
                row(draft  ? CUI_ICON_ZAP
                    : loop ? CUI_ICON_REPEAT
                           : CUI_ICON_LAYERS,
                    label, detail, status, on,
                    invalid          ? p.warning
                    : present && on  ? p.green
                    : !present && on ? p.warning
                                     : p.muted);
                if (inherited) {
                    if (!present && !task.valid())
                        glyphButton(right - 190, y + 9, 176, CUI_ICON_DOWNLOAD, t("Скачать"),
                                    [this, part] {
                                        ensureFiles(Json::array({part}), std::nullopt, false);
                                    });
                    else
                        scene.icon(right - 52, y + 18, CUI_ICON_LOCK, p.link, 16);
                    hit(
                        left, y, present ? span : span - 197, 53, [this] { nav(9); },
                        "source-" + key);
                } else if (blocked)
                    scene.icon(right - 52, y + 18, CUI_ICON_LOCK, p.warning, 16);
                else if (!task.valid()) {
                    auto change = [this, part, on] { choosePart(part, !on); };
                    if (present || on) {
                        if (on && present && kind == "lora") {
                            auto edit = [this, file = *it] { componentEditor(file, false); };
                            button(right - 198, y + 9, 96, "× " + coefficient(*it), edit, false,
                                   true);
                        }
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
        componentRow(part, std::count_if(parts.begin(), parts.end(), [&](const auto& file) {
                         return file.family() == part.family();
                     }));
    }
}

namespace {
string sourceName(const string& filename) { return utf8(path(filename).filename()); }

void setLayers(Profile& profile, const Strings& files) {
    profile.values.erase("config");
    for (auto& file : files) {
        auto& current = profile.values["config"];
        if (!current.empty()) current += '\n';
        current += file;
    }
}
} // namespace

void App::editLayer(size_t index, float anchor) {
    auto files = split(get(state.draft.values, "config"), '\n');
    Strings labels, actions;
    auto add = [&](string key, string title) {
        labels.push_back(t(title));
        actions.push_back(key);
    };
    if (index) add("up", "Переместить выше");
    if (index + 1 < files.size()) add("down", "Переместить ниже");
    add("copy", "Скопировать путь");
    add("remove", "Убрать из профиля");
    menu(right - 260, anchor, 260, labels, [this, index, files, actions](int choice) mutable {
        auto action = actions.at(choice);
        if (action == "copy") return copyText(utf8(state.draft.directory / path(files.at(index))));
        if (action == "remove")
            files.erase(files.begin() + index);
        else
            std::swap(files[index], files[action == "up" ? index - 1 : index + 1]);
        setLayers(state.draft, files);
    });
}

void App::layers() {
    auto& profile    = draftLaunch();
    auto& draft      = state.draft;
    auto files       = split(get(draft.values, "config"), '\n');
    const float span = right - left;
    auto dir         = draft.directory.empty() ? fs::current_path() : draft.directory;
    if (visible(68)) {
        scene.box(left, y, span, 62, p.panel, 8);
        scene.icon(left + 16, y + 20, CUI_ICON_FOLDER_OPEN, p.link, 20);
        scene.text(left + 50, y + 10, span - 255, t("Рабочая папка"), p.text, 14, true);
        scene.text(left + 50, y + 33, span - 255, fitPath(utf8(dir), span - 259, 13), p.muted, 13);
        glyphButton(right - 188, y + 14, 175, CUI_ICON_FOLDER, t("Сменить папку"),
                    [this] { choose(7); });
        hit(left, y, span - 195, 62, [this] { choose(7); }, "working-directory");
    }
    y += 72;
    if (visible(59)) {
        scene.text(left, y + 5, span - 235, t("Порядок применения"), p.text, 15, true);
        scene.text(
            left, y + 28, span - 235,
            fit(t("Следующий файл заменяет предыдущие значения. Профиль применяется последним."),
                span - 235, 13),
            p.muted, 13);
        glyphButton(
            right - 213, y + 6, 213, CUI_ICON_PLUS, t("Добавить файл"), [this] { choose(8); },
            true);
    }
    y += 57;
    for (size_t i = 0; i < files.size(); ++i) {
        if (visible(57)) {
            auto file = dir / path(files[i]);
            std::error_code ec;
            bool available = fs::is_regular_file(file, ec);
            scene.box(left, y, span, 55, hover(left, y, span, 55) ? p.raised : p.panel, 7);
            scene.text(left + 17, y + 18, 36, number(i + 1), p.link, 15, true);
            scene.text(left + 53, y + 8, span - 113,
                       fitPath(sourceName(files[i]), span - 117, 14, true), p.text, 14, true);
            scene.text(left + 53, y + 29, span - 113,
                       available ? fitPath(utf8(file.parent_path()), span - 117, 12)
                                 : fit(t("Файл отсутствует"), span - 113, 12),
                       available ? p.muted : p.warning, 12);
            scene.icon(right - 40, y + 17, CUI_ICON_ELLIPSIS, p.link, 20);
            hit(
                left, y, span, 55, [this, i, anchor = y + 43] { editLayer(i, anchor); },
                "layer-" + std::to_string(i));
        }
        y += 57;
    }
    if (files.empty()) return;
    if (previewFailed) {
        line(t("Проверьте файл настроек"), "--config", t("Повторить проверку"), [this] {
            nextPreview = 0;
            state.draft.resolve(catalog, true);
        });
        return;
    }
    y += 12;
    if (visible(51)) {
        scene.text(left, y + 11, span - 324, t("Параметры запуска"), p.text, 15, true);
        glyphButton(right - 318, y + 2, 318, CUI_ICON_COPY, t("Перенести значения в профиль"),
                    [this] {
                        if (!confirm(t("Перенести значения в профиль"),
                                     t("Связь с файлами будет удалена. Исходные файлы сохранятся. "
                                       "Ключи из файлов потребуется ввести заново."),
                                     t("Применить значение")))
                            return;
                        auto next = state.draft.resolve(catalog, true).effective;
                        for (auto& [key, v] : next.values)
                            if (secret(key)) v = get(state.draft.values, key);
                        state.draft = std::move(next);
                        nav(0);
                    });
        if (!targets.empty()) targets.back().id = "detach-layers";
    }
    y += 44;
    auto item = [&](const string& label, string value, const string& source) {
        if (visible(38)) {
            const float name = span * .31f, tag = span * .26f;
            scene.box(left, y, span, 37, p.panel, 4);
            scene.text(left + 14, y + 10, name - 22, fit(label, name - 22, 13), p.muted, 13);
            scene.text(left + name, y + 10, span - name - tag - 18,
                       fit(value, span - name - tag - 18, 13, true), p.text, 13, true);
            scene.endText(right - tag, right - 15, y + 10,
                          fit(source.empty() ? t("Профиль") : sourceName(source), tag - 18, 13),
                          source.empty() ? p.link : p.muted, 13);
        }
        y += 38;
    };
    if (!profile.model.empty()) item(t("Модель"), sourceName(profile.model), preview.modelSource);
    for (const auto& [key, value] : profile.entries(catalog)) {
        const auto& opt = catalog.options.at(key);
        auto shown      = secret(key) ? "••••••" : optionText(opt, value, formats);
        if (opt.kind == "PATH" || opt.kind == "FILE" || key == "loop-adapter" || key == "lora" ||
            key == "control-vector")
            shown = sourceName(value);
        item("--" + key, shown, get(preview.sources, key));
    }
}

} // namespace desktop
