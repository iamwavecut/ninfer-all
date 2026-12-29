#include "window.h"
#include <algorithm>

namespace desktop {
namespace {
string fold(string text) {
    for (char& c : text)
        if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
    return text;
}

string title(const Json& item) {
    auto name = item.at(9).get<string>();
    if (auto pos = name.find(", the official artifact"); pos != string::npos) name.resize(pos);
    if (item[1] == "adapter" || item[1] == "drafter" || item[1] == "table") {
        for (auto text : {" n-gram table for ", " drafter for ", " for Qwen", " for DeepSeek"})
            if (auto pos = name.find(text); pos != string::npos) name.resize(pos);
        if (name.starts_with("Loop adapter ")) name.erase(0, 13);
    }
    return name;
}

bool changed(const App& app, const Json& item) {
    auto key    = utf8(app.catalog.file(item));
    auto digest = get(app.state.digests, key);
    return !digest.empty() && digest != item[6].get<string>() &&
           fs::is_regular_file(app.state.root / "models" / path(key));
}
} // namespace

bool App::stored(const Json& item) const {
    auto dest = state.root / "models" / catalog.file(item);
    std::error_code ec;
    return fs::is_regular_file(dest, ec) && fs::file_size(dest, ec) == item[5].get<uint64_t>() &&
           !ec;
}

uint64_t App::missingBytes(const Json& files) const {
    uint64_t bytes = 0;
    for (const auto& part : files)
        if (!stored(part) || changed(*this, part)) bytes += part[5].get<uint64_t>();
    return bytes;
}

bool App::different(const Json& item) const {
    if (changed(*this, item)) return true;
    if (item[1] != "model" || state.digests.empty() || !stored(item)) return false;
    auto& node = catalog.links(item);
    auto stale = [&](const string& k) { return changed(*this, catalog.item(k)); };
    return std::any_of(node.required.begin(), node.required.end(), stale) ||
           std::any_of(node.optional.begin(), node.optional.end(), stale);
}

Strings App::selectedExtras(const Json& model) const {
    Strings keys;
    auto root = state.root / "models";
    if (state.draft.model != utf8(root / catalog.file(model))) return keys;
    auto& args = state.draft.values;
    auto loras = split(get(args, "lora"), '\n');
    for (auto& part : catalog.related(model)) {
        auto file = utf8(root / catalog.file(part));
        if (file == get(args, "draft-model") || file == get(args, "loop-adapter") ||
            file == get(args, "ngram-table") ||
            std::find(loras.begin(), loras.end(), file) != loras.end())
            if (std::none_of(keys.begin(), keys.end(),
                             [&](auto& other) { return catalog.conflict(other, part[0]); }))
                keys.push_back(part[0]);
    }
    return keys;
}

void App::configure(const Json& item) {
    const bool library = page == 2;
    if (library) {
        libraryQuery  = query;
        libraryOffset = scroll;
    }
    nav(8);
    fromLibrary = library;
    baseModel   = item[0];
    extras      = selectedExtras(item);
}

void App::backToLibrary() {
    nav(2);
    query  = libraryQuery;
    scroll = destination = libraryOffset;
}

void App::progress() {
    if (!task.valid()) return;
    auto total = job.total.load(), done = job.bytes.load();
    line(status, total ? amount(done) + " / " + amount(total) : t("Проверка файлов"),
         t(total ? "Отменить загрузку" : "Отмена"), [this] { job.cancel = true; });
    if (total && visible(5)) {
        scene.box(left, y, right - left, 4, p.well, 2);
        scene.box(left, y, (right - left) * std::min(1., double(done) / total), 4, p.accent, 2);
    }
    y += 12;
}

void App::organize(const Strings& keys) {
    require(!server.active(), t("Сначала остановите сервер"));
    if (!confirm(t("Разложить по папкам"),
                 utf8(state.root / "models") + "\n" +
                     t("Пути в профилях будут обновлены. Проверьте внешние конфигурации."),
                 t("Разложить по папкам")))
        return;
    std::map<fs::path, string> checks;
    for (auto& key : keys) {
        auto name                            = catalog.graph.at(key).file.filename();
        checks[state.root / "models" / name] = state.digests.at(utf8(name));
    }
    run(
        t("Проверка файлов"),
        [this, checks] {
            for (auto& [file, digest] : checks) {
                if (job.cancel) break;
                file_io(1, file, digest);
            }
            return fs::path{};
        },
        [this, keys] {
            require(!server.active(), t("Сначала остановите сервер"));
            state.organize(catalog, keys);
            toast(t("Файлы готовы"));
        });
}

void App::catalogView() {
    progress();
    if (!task.valid()) {
        auto flat = state.flatFiles(catalog);
        if (!flat.empty())
            line(t("Файлы без папок") + "   ·   " + number(flat.size()),
                 utf8(state.root / "models"), t("Разложить по папкам"),
                 [this, flat] { organize(flat); });
    }
    const float span = right - left;
    if (visible(38)) {
        scene.box(left, y, span - 222, 36, p.well, 7);
        scene.icon(left + 12, y + 10, CUI_ICON_SEARCH, p.muted, 16);
        scene.text(left + 37, y + 9, span - 300,
                   query.empty() ? t("Название, файл или репозиторий") : query,
                   query.empty() ? p.muted : p.text, 14);
        hit(left, y, span - 262, 36, [this] {
            prompt(t("Каталог моделей"), query, "OK", [this] {
                query  = input;
                scroll = destination = 0;
            });
        });
        if (!query.empty()) {
            scene.icon(right - 249, y + 11, CUI_ICON_X, p.muted, 14);
            hit(right - 262, y, 40, 36, [this] {
                query.clear();
                scroll = destination = 0;
            });
        }
        glyphButton(right - 210, y, 210, CUI_ICON_REFRESH_CW, t("Проверить обновления"),
                    [this] { check(); });
    }
    y += 49;
    std::vector<const Json*> rows;
    auto needle = fold(query);
    for (const auto& item : catalog.models) {
        if (item[1] != "model") continue;
        if (!needle.empty() && fold(item[9].get<string>() + " " + item[2].get<string>() + " " +
                                    item[4].get<string>() + " " + item[0].get<string>())
                                       .find(needle) == string::npos)
            continue;
        if (catalogTab == 1 && !stored(item)) continue;
        if (catalogTab == 2 && catalog.links(item).optional.empty()) continue;
        if (catalogTab == 3 && !different(item)) continue;
        rows.push_back(&item);
    }
    if (visible(40)) {
        const float tab = std::min(150.f, (span - 135) / 4);
        scene.box(left, y, 4 * tab + 6, 38, p.well, 8);
        int i = 0;
        for (auto text : {"Модели", "На диске", "С дополнениями", "Обновления"}) {
            segment(
                left + 4 + i * tab, y + 4, tab - 2, t(text),
                [this, i] {
                    catalogTab = i;
                    scroll = destination = 0;
                },
                catalogTab == i);
            ++i;
        }
        scene.endText(right - 128, right, y + 10, t("Найдено") + " · " + number(rows.size()),
                      p.muted, 13, true);
    }
    y += 54;
    if (rows.empty()) heading(catalogTab == 3 ? "Нет обновлений" : "Модели не найдены");
    for (auto* ptr : rows) {
        if (visible(78)) {
            const auto& item = *ptr;
            const auto& node = catalog.links(item);
            auto files       = catalog.bundle(item, selectedExtras(item));
            bool update      = false;
            if (catalogTab == 3) {
                files = Json::array();
                for (auto& part : catalog.bundle(item, {}))
                    if (changed(*this, part)) files.push_back(part);
                for (auto& part : catalog.related(item))
                    if (changed(*this, part)) files.push_back(part);
                update = true;
            } else {
                for (auto& part : files) update |= changed(*this, part);
            }
            auto remaining   = missingBytes(files);
            const bool ready = remaining == 0;
            const bool over  = hover(left, y, span - 201, 76);
            auto label       = item[2].get<string>();
            label            = label.substr(0, label.find('/'));
            if (ready)
                label = t("На диске") + "   ·   " + label;
            else if (update)
                label = t("Обновления") + "   ·   " + label;
            if (!node.required.empty() && !update) label += "   ·   " + t("С таблицей");
            for (auto& k : node.optional) {
                auto& type = catalog.models[catalog.graph.at(k).index][1];
                if (type == "table") continue;
                auto tag = type == "adapter" ? "Loop" : type == "lora" ? "LoRA" : t("Драфтер");
                if (label.find(tag) == string::npos) label += "   ·   " + tag;
            }
            scene.box(left, y, span, 76, over ? p.tint : p.panel, 8);
            scene.icon(left + 17, y + 27, ready ? CUI_ICON_FOLDER_OPEN : CUI_ICON_BOX,
                       ready ? p.green : p.link, 22);
            const float details = right - 335;
            scene.text(left + 54, y + 15, details - left - 67, title(item), p.text, 15, true);
            scene.text(left + 54, y + 42, details - left - 67, label, update ? p.warning : p.muted,
                       13);
            scene.endText(details, details + 119, y + 15,
                          amount(ready ? item[5].get<uint64_t>() : remaining), p.text, 13, true);
            auto caption = t("Состав");
            scene.endText(details, details + 98, y + 42, caption, p.link, 13, true);
            scene.icon(details + 104, y + 43, CUI_ICON_CHEVRON_RIGHT, p.link, 14);
            hit(
                left, y, span - 201, 76, [this, item] { configure(item); },
                "details-" + item[0].get<string>());
            if (!task.valid()) {
                glyphButton(
                    right - 190, y + 21, 174,
                    ready    ? CUI_ICON_CHECK
                    : update ? CUI_ICON_REFRESH_CW
                             : CUI_ICON_DOWNLOAD,
                    t(ready    ? "Выбрать модель"
                      : update ? "Обновить файлы"
                               : "Скачать модель"),
                    [this, files, ready] { acquire(files, ready); }, ready || update || over);
            }
        }
        y += 80;
    }
}

void App::modelDetails(const Json& model) {
    auto files       = catalog.bundle(model, extras);
    auto remaining   = missingBytes(files);
    auto& root       = catalog.links(model);
    const float span = right - left;
    uint64_t total   = 0;
    for (auto& part : files) total += part[5].get<uint64_t>();
    if (visible(96)) {
        scene.box(left, y, span, 94, p.panel, 10);
        scene.icon(left + 18, y + 20, CUI_ICON_FOLDER, p.link, 21);
        scene.text(left + 52, y + 15, span - 304, title(model), p.text, 18, true);
        scene.text(left + 52, y + 48, span - 304, utf8(path("models") / root.file.parent_path()),
                   p.muted, 13);
        scene.endText(right - 240, right - 18, y + 14, t("Всего") + "   " + amount(total), p.text,
                      13, true);
        if (!task.valid())
            glyphButton(
                right - 232, y + 42, 214, remaining ? CUI_ICON_DOWNLOAD : CUI_ICON_CHECK,
                remaining ? t("Скачать") + "   " + amount(remaining) : t("Выбрать комплект"),
                [this, files, remaining] { acquire(files, !remaining); }, true);
    }
    y += 103;
    auto note = remaining ? t("Загрузка не меняет профиль")
                          : t("Выбрать для профиля") + "   ·   " + state.active;
    if (visible(23)) scene.text(left + 3, y, span - 6, note, p.muted, 13);
    y += 29;
    heading("Обязательные файлы");
    auto row = [&](const Json& part, bool optional) {
        const auto& node = catalog.links(part);
        string key = part[0], kind = part[1];
        const bool on = !optional || std::find(extras.begin(), extras.end(), key) != extras.end();
        const bool shared = node.file.begin()->string() == "_shared";
        const bool blocked =
            optional && std::any_of(extras.begin(), extras.end(),
                                    [&](auto& other) { return catalog.conflict(other, key); });
        const bool expanded = shared && group == key;
        const bool table    = kind == "table";
        const bool chooseTable =
            table && std::any_of(root.optional.begin(), root.optional.end(), [&](auto& k) {
                return catalog.models[catalog.graph.at(k).index][1] == "table";
            });
        if (visible(78)) {
            bool exists = stored(part), update = changed(*this, part);
            auto status        = t(update ? "Обновления" : exists ? "На диске" : "К загрузке");
            string label       = kind == "model"     ? t("Модель")
                                 : table             ? t("Таблица n-грамм")
                                 : kind == "drafter" ? t("Драфтер")
                                 : kind == "adapter" ? "Loop"
                                                     : "LoRA";
            string description = kind == "model" ? part[4].get<string>() : title(part);
            auto tint          = on && optional ? p.tint : p.panel;
            scene.box(left, y, span, 74, tint, 7);
            scene.icon(left + 17, y + 26,
                       shared            ? CUI_ICON_SHARE_2
                       : kind == "model" ? CUI_ICON_BOX
                                         : CUI_ICON_LAYERS,
                       on ? p.link : p.muted, 20);
            scene.text(left + 52, y + 13, span - 330, label + "   ·   " + description, p.text, 14,
                       true);
            string hint = shared ? t("Общий файл") + "   ·   " + t("Совместимых моделей") + " " +
                                       number(node.owners.size())
                                 : t("В папке модели");
            if (optional || table)
                hint += "    ·    " + string(table               ? "--ngram-table"
                                             : kind == "adapter" ? "--loop-adapter"
                                             : kind == "drafter" ? "--draft-model"
                                                                 : "--lora");
            if (blocked) hint = t("DMTP и Loop несовместимы");
            scene.text(left + 52, y + 40, span - 330, hint,
                       blocked  ? p.warning
                       : shared ? p.link
                                : p.muted,
                       13);
            if (shared) {
                scene.icon(left + 16, y + 49,
                           expanded ? CUI_ICON_CHEVRON_UP : CUI_ICON_CHEVRON_DOWN, p.link, 14);
                hit(
                    left, y, span - 277, 74, [this, key, expanded] { group = expanded ? "" : key; },
                    "owners-" + key);
            }
            scene.endText(right - 268, right - 131, y + 13, amount(part[5]), p.text, 13, true);
            if (on || exists || update)
                scene.endText(right - 268, right - 131, y + 39, status,
                              update   ? p.warning
                              : exists ? p.green
                                       : p.link,
                              12, true);
            if (chooseTable) {
                glyphButton(right - 120, y + 20, 107, CUI_ICON_CHEVRON_DOWN, t("Формат"),
                            [this, anchor = y + 57] {
                                auto& node   = catalog.graph.at(baseModel);
                                Strings keys = node.required, labels;
                                for (auto& k : node.optional)
                                    if (catalog.item(k)[1] == "table") keys.push_back(k);
                                for (auto& k : keys) {
                                    auto row = catalog.item(k);
                                    labels.push_back(amount(row[5]) + "   ·   " + title(row));
                                }
                                menu(right - 490, anchor, 490, labels, [this, keys](int i) {
                                    std::erase_if(extras, [this](auto& k) {
                                        return catalog.item(k)[1] == "table";
                                    });
                                    if (i) extras.push_back(keys.at(i));
                                });
                            });
            } else if (blocked) {
                scene.icon(right - 58, y + 27, CUI_ICON_LOCK, p.warning, 17);
            } else if (optional) {
                auto change = [this, key, kind, on] {
                    if (on)
                        std::erase(extras, key);
                    else {
                        if (kind != "lora")
                            std::erase_if(extras,
                                          [&](auto& k) { return catalog.item(k)[1] == kind; });
                        extras.push_back(key);
                    }
                };
                toggle(right - 70, y + 24, on, change);
                hit(shared ? right - 277 : left, y, shared ? 187 : span - 90, 74, change,
                    "include-" + key);
            } else
                scene.icon(right - 58, y + 27, CUI_ICON_LOCK, p.muted, 17);
        }
        y += 78;
        if (expanded) {
            if (visible(38)) {
                scene.icon(left + 19, y + 8, CUI_ICON_FOLDER_OPEN, p.link, 16);
                scene.text(left + 52, y + 8, span - 70, utf8(path("models") / node.file), p.link,
                           13, true);
            }
            y += 35;
            for (auto& owner : node.owners) {
                if (visible(27)) {
                    auto& base   = catalog.models[catalog.graph.at(owner).index];
                    bool current = base[0] == model[0];
                    scene.icon(left + 52, y + 4, current ? CUI_ICON_CHECK : CUI_ICON_DOT,
                               current ? p.link : p.muted, 14);
                    scene.text(left + 78, y + 2, span - 207, title(base),
                               current ? p.text : p.muted, 13, current);
                    if (stored(base))
                        scene.endText(right - 121, right - 16, y + 3, t("На диске"), p.green, 12,
                                      true);
                }
                y += 27;
            }
            y += 10;
        }
    };
    for (auto& part : files)
        if (part[1] == "model" || part[1] == "table") row(part, false);
    bool first = true;
    for (auto& part : catalog.related(model)) {
        if (part[1] == "table") continue;
        if (first) {
            y += 8;
            heading("По желанию");
            first = false;
        }
        row(part, true);
    }
    y += 8;
}
} // namespace desktop
