#include "window.h"
#include "ninfer/base.h"
#include <algorithm>

namespace desktop {
namespace {
// The file picker posts the index of the selected type back to the window.
const Strings types = {"lora",         "control-vector", "graft",
                       "loop-adapter", "draft-model",    "ngram-table"};

const Option scaleOption = [] {
    Option value;
    value.kind = "F";
    return value;
}();

bool inherited(const Configuration& preview, const string& family) {
    return preview.sources.contains(family) || preview.sources.contains(family + "-scaled");
}

size_t countFiles(const std::vector<Binding>& files, const string& family) {
    return std::count_if(files.begin(), files.end(),
                         [&](const auto& file) { return file.family() == family; });
}
} // namespace

string App::componentTitle(const string& key) const {
    if (key == "lora") return "LoRA";
    if (key == "graft") return "Graft";
    if (key == "draft-model") return t("Драфтер");
    if (key == "loop-adapter") return t("Адаптер Loop");
    if (key == "ngram-table") return t("Таблица n-грамм");
    return t("Вектор управления");
}

void App::addComponent(int kind, const string& file) {
    Binding part;
    part.option = types.at(kind - 10);
    part.file   = file;
    draftLaunch();
    if (inherited(preview, part.option) || previewFailed) return nav(9);
    require(!file.empty() && file.find_first_of("\r\n") == string::npos,
            t("Проверьте доступ к файлу и папке"));
    const auto key = catalog.identify(state.root / "models", file);
    if (!key.empty() && part.option != catalog.fileOption(key))
        throw ModelConflict({part.option, "Тип файла в каталоге не соответствует компоненту."});
    if (part.adjustable())
        require(file.find(',') == string::npos, t("Выберите файл без запятой в пути."));
    if (part.option == "lora" && countFiles(draftLaunch().bindings(catalog, state.root / "models"),
                                            "lora") >= ninfer::kMaximumLoraAdapters)
        throw ModelConflict({"lora", "Максимум", ninfer::kMaximumLoraAdapters});
    if (part.option == "draft-model") {
        Strings modes, titles;
        const auto width = get(draftSettings(), "draft-tokens");
        for (string mode : {"dspine", "dmtp"}) {
            if (!key.empty() && catalog.companions.at("links").at(key).at("spec") != mode) continue;
            if (!modelInfo().accepts("spec", mode)) continue;
            if (mode == "dmtp" && (draftSettings().contains("loop-adapter") ||
                                   !draftLaunch().vision().enabledBy.empty()))
                continue;
            modes.push_back(mode);
            auto next = state.draft;
            next.selectDrafter(catalog, file, mode, width);
            auto chosen  = get(next.values, "draft-tokens", width);
            string label = mode == "dspine" ? "DSpine" : "DMTP";
            if (!width.empty() && width != chosen)
                label += "   ·   " + t("Глубина") + " " + width + " → " + chosen;
            titles.push_back(label + "   ·   " + utf8(path(file).filename()));
        }
        require(!modes.empty(), t("Драфтер не подходит к этой модели."));
        menu(right - 400, top + 110, 400, titles, [this, modes, file, width](int index) {
            auto next = state.draft;
            next.selectDrafter(catalog, file, modes.at(index), width);
            next.argv(catalog, true);
            state.draft = std::move(next);
        });
        return;
    }
    if (part.option == "graft") part.alias = utf8(path(file).stem());
    if (part.adjustable() || part.option == "graft") return componentEditor(part, true);
    editor(part.option);
    field.reset(file);
}

void App::componentEditor(Binding part, bool adding) {
    const bool graft  = part.option == "graft";
    const auto family = part.family();
    Strings presets;
    editFormats = formats;
    if (!graft)
        for (auto s : {"0", "0.5", "1", "1.5"})
            presets.push_back(editFormats.display(scaleOption, s));
    auto initial = graft ? part.alias
                         : editFormats.display(scaleOption, part.scale.empty() ? "1" : part.scale);
    prompt(
        graft ? "Имя Graft" : "Коэффициент", initial,
        adding ? "Добавить файл" : "Применить значение",
        [this, part, graft, adding]() mutable {
            if (graft)
                part.alias = field.text();
            else {
                auto value = editFormats.argument(scaleOption, field.text());
                part.scale = scaleOption.equivalent(value, "1") ? string{} : value;
            }
            state.draft.changeBinding(catalog, part, adding ? FileEdit::Add : FileEdit::Update);
        },
        presets);
    inputDetail = utf8(path(part.file).filename());
    if (!graft) inputFamily = family;
    inputHint = [this, graft, family] {
        if (graft) return catalog.options.at("default-graft").hint.at(language);
        if (family == "lora" && get(draftSettings(), "lora-init-without-apply") == "on")
            return catalog.options.at("lora-init-without-apply").hint.at(language);
        return t("При 1 используется исходная сила. При 0 файл загружается без применения.");
    };
    inputError = [this, family, part, adding, graft]() -> string {
        const auto files = draftLaunch().bindings(catalog, state.root / "models");
        if (previewFailed || inherited(preview, family)) return t("Проверьте файл настроек");
        if (!adding && std::find(files.begin(), files.end(), part) == files.end())
            return t("Проверьте параметры запуска");
        if (!modelInfo().accepts(family, part.file)) return t("Параметр несовместим с моделью.");
        if (graft) {
            const auto& name = field.text();
            if (name.find_first_not_of(" \t") == string::npos ||
                name.find_first_of("=\r\n") != string::npos || name == "--config")
                return t("Укажите уникальное имя без знака равенства.");
            for (const auto& file : files)
                if (file.option == "graft" && (adding || file.index != part.index) &&
                    file.alias == name)
                    return t("Укажите уникальное имя без знака равенства.");
        } else if (!state.draft.validNumber(scaleOption,
                                            editFormats.argument(scaleOption, field.text())))
            return t("Проверьте число и допустимые пределы.");
        return {};
    };
}

void App::componentMenu(Binding part, size_t count, float anchor) {
    const auto family    = part.family();
    const bool isDefault = family == "graft" && !part.alias.empty() &&
                           get(draftSettings(), "default-graft") == part.alias;
    Strings labels;
    std::vector<Action> actions;
    auto add = [&](string text, Action action) {
        labels.push_back(t(text));
        actions.push_back(std::move(action));
    };
    if (family == "graft") {
        add(isDefault ? "Снять выбор по умолчанию" : "Использовать по умолчанию",
            [this, part, isDefault] {
                if (isDefault)
                    state.draft.values.erase("default-graft");
                else
                    state.draft.values["default-graft"] = part.alias;
            });
    }
    if (part.index)
        add("Переместить выше",
            [this, part] { state.draft.changeBinding(catalog, part, FileEdit::Up); });
    if (part.index + 1 < count)
        add("Переместить ниже",
            [this, part] { state.draft.changeBinding(catalog, part, FileEdit::Down); });
    if (!part.scale.empty())
        add("Сбросить коэффициент", [this, part]() mutable {
            part.scale.clear();
            state.draft.changeBinding(catalog, part, FileEdit::Update);
        });
    add("Скопировать путь", [this, part] { copyText(part.file); });
    add("Убрать из профиля",
        [this, part] { state.draft.changeBinding(catalog, part, FileEdit::Remove); });
    menu(right - 290, anchor, 290, labels, [this, part, actions](int choice) {
        const auto files = draftLaunch().bindings(catalog, state.root / "models");
        if (inherited(preview, part.family()) ||
            std::find(files.begin(), files.end(), part) == files.end())
            return nav(9);
        actions.at(choice)();
    });
}

string App::coefficient(const Binding& part) const {
    return formats.display(scaleOption, part.scale.empty() ? "1" : part.scale);
}

void App::componentRow(const Binding& part, size_t count) {
    if (visible(56)) {
        const auto family = part.family();
        auto label        = componentTitle(family);
        if (family == "lora") label += " #" + number(part.index);
        if (family == "graft") label += "   ·   " + part.alias;
        const auto id       = family + "-" + std::to_string(part.index);
        bool locked         = inherited(preview, family);
        string file         = utf8(path(part.file).filename());
        string detail       = locked ? t("Из файла настроек") + "   ·   " +
                                           utf8(path(preview.sources.at(part.option)).filename())
                                     : utf8(path(part.file).parent_path());
        const bool selected = family == "graft" && !part.alias.empty() &&
                              get(draftSettings(), "default-graft") == part.alias;
        const bool inactive =
            family == "lora" && get(draftSettings(), "lora-init-without-apply") == "on";
        if (selected || inactive)
            detail = t(selected ? "По умолчанию" : "Без применения") +
                     (detail.empty() ? "" : "   ·   " + detail);
        const bool changed = !locked && (selected || !part.scale.empty());
        const float span   = right - left;
        auto icon          = part.adjustable()          ? CUI_ICON_LAYERS
                             : family == "draft-model"  ? CUI_ICON_ZAP
                             : family == "loop-adapter" ? CUI_ICON_REPEAT
                                                        : CUI_ICON_FILE;
        const bool over    = menuItems.empty() && modal.empty() && hover(left, y, span - 54, 53);
        scene.box(left, y, span, 53, over ? p.tint : changed ? p.edited : p.panel, 7);
        if (changed) scene.box(left, y + 11, 3, 31, p.accent, 2);
        scene.icon(left + 16, y + 17, icon, p.link, 18);
        const auto textSpace = span - 374;
        scene.text(left + 48, y + (detail.empty() ? 17 : 7), textSpace,
                   fit(label + "   ·   " + file, textSpace, 14, true), p.text, 14, true);
        scene.text(left + 48, y + 28, textSpace, fit(detail, textSpace, 12), p.muted, 12);
        string action = t("Изменить");
        if (part.adjustable()) {
            const auto value = "× " + coefficient(part);
            action           = t("Коэффициент") + "   " + value;
            if (textWidth(action, 13, true) > 226) action = value;
        }
        if (family == "graft") action = t("Имя Graft");
        if (locked) {
            scene.icon(right - 40, y + 17, CUI_ICON_LOCK, p.link, 17);
            scene.endText(right - 318, right - 58, y + 18,
                          part.adjustable() ? action : t("Файлы настроек"), p.link, 13, true);
            hit(left, y, span, 53, [this] { nav(9); }, "source-" + id);
        } else {
            auto edit = [this, part] {
                if (part.adjustable() || part.option == "graft")
                    componentEditor(part, false);
                else
                    editor(part.option);
            };
            scene.endText(right - 318, right - 86, y + 18, fit(action, 230, 13, true), p.link, 13,
                          true);
            scene.icon(right - 76, y + 19, CUI_ICON_PENCIL, p.link, 14);
            hit(left, y, span - 52, 53, edit, "file-" + id);
            if (hover(right - 50, y + 6, 40, 40)) scene.box(right - 50, y + 6, 40, 40, p.tint, 6);
            scene.icon(right - 40, y + 17, CUI_ICON_ELLIPSIS, p.link, 20);
            hit(
                right - 52, y, 52, 53,
                [this, part, count, anchor = y + 48] { componentMenu(part, count, anchor); },
                "more-" + id);
        }
    }
    y += 56;
}

void App::components() {
    progress();
    if (!baseModel.empty()) {
        modelDetails(catalog.item(baseModel));
        return;
    }
    const auto& profile = draftLaunch();
    const auto dir      = state.root / "models";
    const auto id       = catalog.identify(dir, profile.model);
    const bool managed  = !id.empty() && catalog.item(id)[1] == "model";
    const auto files    = profile.bindings(catalog, dir);
    line(managed ? modelTitle(catalog.item(id)) : t("Файл модели"), profile.model,
         t(managed ? "Файлы модели" : "Открыть каталог"), [this, managed, id] {
             if (managed)
                 configure(catalog.item(id));
             else
                 nav(2);
         });
    if (modelInfo().family == ModelInfo::Muse && modelInfo().components.contains("ablation")) {
        const auto note = t("В модель уже встроена правка. Для LoRA выберите исходную модель.");
        if (visible(34))
            scene.text(left + 3, y + 7, right - left - 6, fit(note, right - left - 8, 13), p.link,
                       13);
        y += 34;
    }
    if (visible(48)) {
        const auto span = right - left;
        scene.text(left, y + 15, span - 218, t("Компоненты запуска"), p.text, 15, true);
        auto add = [this, anchor = y + 43] {
            Strings labels;
            std::vector<int> kinds;
            for (size_t i = 0; i < types.size(); ++i) {
                const auto& type = types[i];
                const auto& info = modelInfo();
                if (!info.accepts(type, "")) continue;
                if (info.qwen35() &&
                    (info.components.contains("loop") ||
                     draftSettings().contains("loop-adapter")) &&
                    (type == "lora" || type == "control-vector" || type == "graft"))
                    continue;
                if (type == "draft-model" && !info.accepts("spec", "dspine") &&
                    !info.accepts("spec", "dmtp"))
                    continue;
                auto label = componentTitle(type);
                if (type == "lora") {
                    const auto files = draftLaunch().bindings(catalog, state.root / "models");
                    label += "   ·   " + number(countFiles(files, type)) + " / " +
                             number(ninfer::kMaximumLoraAdapters);
                }
                if (inherited(preview, type)) label += "   ·   " + t("Из файла настроек");
                labels.push_back(label);
                kinds.push_back(int(i) + 10);
            }
            menu(right - 350, anchor, 350, labels, [this, kinds](int choice) {
                const int kind = kinds.at(choice);
                if (inherited(preview, types.at(kind - 10)) || previewFailed) return nav(9);
                choose(kind);
            });
        };
        glyphButton(right - 200, y + 7, 200, CUI_ICON_PLUS, t("Добавить файл"), add, files.empty());
        if (!targets.empty()) targets.back().id = "add-component";
    }
    y += 50;
    if (files.empty()) {
        const auto hint =
            t("Выберите тип компонента и его файл. Для другой версии модели смените саму модель.");
        auto lines = wrapText(hint, right - left - 36, 14, false, 3);
        if (visible(26 + 20 * lines.size())) {
            scene.box(left, y, right - left, 26 + 20 * lines.size(), p.panel, 7);
            for (size_t i = 0; i < lines.size(); ++i)
                scene.text(left + 18, y + 13 + 20 * i, right - left - 36, lines[i], p.muted, 14);
        }
        y += 30 + 20 * lines.size();
    }
    for (const auto& family : types) {
        size_t count = countFiles(files, family);
        for (const auto& part : files)
            if (part.family() == family) componentRow(part, count);
    }
    const auto& args = profile.values;
    if (countFiles(files, "lora")) {
        const string key = "lora-init-without-apply";
        const auto& opt  = catalog.options.at(key);
        if (visible(62)) {
            const bool on    = get(args, key) == "on";
            const float span = right - left;
            scene.box(left, y, span, 61, p.panel, 7);
            scene.text(left + 16, y + 9, span - 120, opt.titles.at(language), p.text, 14, true);
            scene.text(left + 16, y + 33, span - 120, fit(opt.hint.at(language), span - 124, 12),
                       p.muted, 12);
            if (inherited(preview, key)) {
                scene.icon(right - 40, y + 22, CUI_ICON_LOCK, p.link, 17);
                scene.endText(right - 110, right - 52, y + 22,
                              optionText(opt, get(args, key), formats), p.link, 13, true);
                hit(left, y, span, 61, [this] { nav(9); }, "source-" + key);
            } else {
                auto change = [this, on, key] {
                    if (on && get(preview.inherited, key) != "on")
                        state.draft.values.erase(key);
                    else
                        state.draft.values[key] = on ? "off" : "on";
                };
                toggle(right - 74, y + 19, on, change);
                hit(left, y, span - 82, 61, change, key);
            }
        }
        y += 64;
    }
    auto setting = [&](string key) {
        const auto& option = catalog.options.at(key);
        bool locked        = inherited(preview, key);
        string value =
            optionText(option, get(args, key, modelInfo().baseline(option, args)), formats);
        if (key == "control-vector-layer-range") {
            if (const auto range = vectorLayers(get(args, key)); !range.empty())
                value = range.front() + "–" + range.back();
        }
        line(option.titles.at(language), value,
             t(locked                                ? "Файлы настроек"
               : key == "control-vector-layer-range" ? "Изменить диапазон"
                                                     : "Своё значение…"),
             [this, key, locked] {
                 if (locked)
                     nav(9);
                 else
                     editor(key);
             });
    };
    if (countFiles(files, "control-vector") || args.contains("control-vector-layer-range"))
        setting("control-vector-layer-range");
    if (args.contains("draft-model") || get(args, "spec") == "dmtp" ||
        get(args, "spec") == "dspine") {
        setting("spec");
        setting("draft-tokens");
    }
    if (args.contains("loop-adapter") || args.contains("loop-passes")) setting("loop-passes");
    if (args.contains("default-graft") &&
        std::none_of(files.begin(), files.end(), [&](const auto& part) {
            return part.option == "graft" && part.alias == args.at("default-graft");
        }))
        setting("default-graft");
}

} // namespace desktop
