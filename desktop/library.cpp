#include "window.h"
#include <algorithm>

namespace desktop {
namespace {
string fold(string text) {
    for (char& c : text)
        if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
    return text;
}

// Localize the descriptive parts used by the shared catalog. Keep model names,
// technical identifiers and unknown titles verbatim.
string catalogName(const App& app, string name, int lang) {
    auto t     = [&](const string& text) { return translate(app.catalog, lang, text); };
    auto strip = [&](const string& suffix) {
        if (name.size() <= suffix.size() || !name.ends_with(suffix)) return false;
        name.resize(name.size() - suffix.size());
        return true;
    };
    string note;
    if (strip(" (recommended)"))
        note = " (" + t("рекомендуем") + ")";
    else if (strip(" (work in progress)"))
        note = " (" + t("в разработке") + ")";
    if (strip(", the official artifact")) return name + " · " + t("официальная версия") + note;
    if (strip(", mouse control")) return name + " · " + t("управление мышью") + note;
    auto qualifier = [&](const string& prefix, const string& suffix) -> string {
        const auto pos = name.rfind(prefix);
        if (pos == string::npos || pos == 0 || !name.ends_with(suffix)) return {};
        const auto first = pos + prefix.size();
        const auto end   = name.size() - suffix.size();
        if (first >= end) return {};
        auto value = name.substr(first, end - first);
        if (value.find_first_of(" ,") != string::npos) return {};
        return value;
    };
    if (auto method = qualifier(", with Vision and ", ""); method.starts_with("DFly")) {
        strip(", with Vision and " + method);
        note = " · " + t("Изображения") + " · " + t("Драфтер") + " " + method + note;
    } else if (auto method = qualifier(", with ", " drafts"); !method.empty()) {
        note = " · " + t("Драфтер") + " " + method + note;
        strip(", with " + method + " drafts");
    }
    auto bits = qualifier(", ", " bits");
    if (!bits.empty() && bits.front() != '.' && bits.back() != '.' &&
        bits.find('.') == bits.rfind('.') &&
        bits.find_first_not_of("0123456789.") == string::npos) {
        strip(", " + bits + " bits");
        if (auto dot = bits.find('.'); dot != string::npos)
            bits.replace(dot, 1, app.formats.decimal);
        return name + " · " + bits + " " + t("бит") + note;
    }
    return name + note;
}

// Keep the variant and component descriptions intact in a narrow catalog.
// Only break between descriptors, never inside a model or drafter name.
bool catalogTitle(App& app, const string& title, float x, float y, float width, float font) {
    const string divider = " · ";
    if (textWidth(title, font, true) > width) {
        auto at = title.rfind(divider);
        while (at != string::npos && at) {
            auto first = title.substr(0, at), last = title.substr(at + divider.size());
            if (textWidth(first, font, true) <= width && textWidth(last, font, true) <= width) {
                app.scene.text(x, y - 7, width + 4, first, app.p.text, font, true);
                app.scene.text(x, y + 12, width + 4, last, app.p.text, font, true);
                return true;
            }
            at = title.rfind(divider, at - 1);
        }
    }
    app.scene.text(x, y, width + 4, fit(title, width, font, true), app.p.text, font, true);
    return false;
}

} // namespace

string App::modelTitle(const Json& item) const {
    const auto& kind = item.at(1);
    auto name = item.at(9).get<string>();
    if (kind == "model") return catalogName(*this, name, language);
    auto before = [&](const string& marker) {
        auto at = name.find(marker);
        return at == 0 ? name : name.substr(0, at);
    };
    if (kind == "drafter") return before(" drafter for ");
    if (kind == "adapter") {
        const string prefix = "Loop adapter ";
        if (name.starts_with(prefix + "for ") && name.size() > prefix.size() + 4)
            return name.substr(prefix.size() + 4);
        if (name.starts_with(prefix + "v") && name.find(" for ") != string::npos)
            return before(" for ").substr(prefix.size());
        return before("'s loop adapter for ");
    }
    if (kind == "table") {
        const auto format = name.find(" n-gram table for ") != string::npos
                                ? before(" n-gram table for ")
                                : before(" table for ");
        if (format != name && name.ends_with(" (recommended)"))
            return format + " (" + t("рекомендуем") + ")";
        return format;
    }
    return name;
}

// A transfer can contain only a component. Outside the model card, include
// its role and the base named by the publisher, even for shared components.
string App::fileTitle(const Json& item) const {
    const auto& kind = item.at(1);
    const auto title = modelTitle(item);
    if (kind == "model") return title;
    const auto role = kind == "table"     ? t("Таблица n-грамм")
                      : kind == "adapter" ? t("Адаптер Loop")
                      : kind == "drafter" ? t("Драфтер")
                                          : "LoRA";
    auto result     = role + " · " + title;
    const auto& raw = item.at(9).get_ref<const string&>();
    const auto at   = raw.rfind(" for ");
    if (kind == "lora" || title == raw || at == string::npos) return result;
    auto target         = raw.substr(at + 5);
    const string suffix = " (recommended)";
    if (target.ends_with(suffix)) target.resize(target.size() - suffix.size());
    if (target.empty() || target == title) return result;
    if (auto join = target.find(" and "); join != string::npos) target.replace(join, 5, " / ");
    return result + " · " + catalogName(*this, target, language);
}

string fit(string text, float width, float size, bool bold) {
    if (textWidth(text, size, bold) <= width) return text;
    const auto suffix = textWidth("…", size, bold);
    while (!text.empty() && textWidth(text, size, bold) + suffix > width) {
        auto pos = text.size() - 1;
        while (pos > 0 && (text[pos] & 0xc0) == 0x80) --pos;
        text.resize(pos);
    }
    return text + "…";
}

namespace {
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

Strings App::selectedExtras(const Json& model) {
    auto& profile = draftLaunch();
    Strings keys;
    auto root  = state.root / "models";
    auto& node = catalog.links(model);
    if (catalog.identify(root, profile.model) == model[0].get<string>()) {
        for (auto& part : profile.bindings(catalog, root)) {
            if (std::find(node.optional.begin(), node.optional.end(), part.key) ==
                node.optional.end())
                continue;
            if (std::none_of(keys.begin(), keys.end(), [&](auto& k) {
                    auto kind = catalog.item(k)[1];
                    return catalog.conflict(k, part.key) ||
                           (kind != "lora" && catalog.item(part.key)[1] == kind);
                }))
                keys.push_back(part.key);
        }
    } else if (!node.required.empty() && !stored(catalog.item(node.required.front()))) {
        for (auto& key : node.optional) {
            auto row = catalog.item(key);
            if (row[1] == "table" && stored(row)) {
                keys.push_back(key);
                break;
            }
        }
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

string App::progressText(Job::Progress state, bool cancelling) const {
    if (cancelling) return t("Отмена операции…");
    using Phase = Job::Progress;
    if (state.phase == Phase::Extract) return t("Распаковано") + "   ·   " + amount(state.done);
    if (state.phase == Phase::Transfer && !state.size) return t("Проверка файлов");
    const auto phase = state.phase == Phase::Verify     ? "Проверка SHA-256"
                       : state.phase == Phase::Copy     ? "Копирование"
                       : state.phase == Phase::Assemble ? "Сборка архива"
                       : state.done < state.size        ? "Скачивание"
                                                        : "Завершение загрузки";
    auto detail      = t(phase);
    if (state.size)
        detail += "   ·   " + formats.percent(uint64_t(state.fraction() * 100)) + "   ·   " +
                  amount(state.done) + " / " + amount(state.size);
    return detail;
}

string App::cancelText(Job::Progress state) const {
    using Phase = Job::Progress;
    return t(state.phase == Phase::Verify     ? "Отменить проверку"
             : state.phase == Phase::Copy     ? "Отменить копирование"
             : state.phase == Phase::Assemble ? "Отменить сборку"
             : state.phase == Phase::Extract  ? "Отменить распаковку"
             : state.size                     ? "Отменить загрузку"
                                              : "Отмена");
}

void App::progress(bool showHint) {
    if (!task.valid()) return;
    auto frame = job.progress();
    auto title = status.artifact.is_null() ? t(status.key) : fileTitle(status.artifact);
    if (!status.name.empty()) title += "   ·   " + status.name;
    line(title, progressText(frame, job.cancel), cancelText(frame), [this] { job.cancel = true; });
    if (frame.size && visible(5)) {
        scene.box(left, y, right - left, 4, p.well, 2);
        scene.box(left, y, (right - left) * frame.fraction(), 4, p.accent, 2);
    }
    y += 12;
    using Phase = Job::Progress;
    if (!showHint || job.cancel || (!job.total && frame.phase != Phase::Extract)) return;
    const auto hint = frame.phase == Phase::Extract
                          ? "После отмены распаковки архив придётся скачать заново."
                      : frame.phase == Phase::Verify
                          ? "При отмене скачанные файлы сохранятся. При следующей попытке "
                            "проверка начнётся заново."
                      : frame.phase == Phase::Copy
                          ? "При отмене исходный файл сохранится. Неполная копия будет удалена."
                      : frame.phase == Phase::Assemble
                          ? "При отмене скачанные части сохранятся. При следующей попытке архив "
                            "будет собран заново."
                          : "Чтобы продолжить, выберите ту же загрузку. Скачанные данные "
                            "сохранятся после выхода.";
    for (const auto& text : wrapText(t(hint), right - left - 32, 12, false)) {
        if (visible(18)) scene.text(left + 16, y, right - left - 32, text, p.muted, 12);
        y += 18;
    }
    y += 12;
}

void App::organize(const Args& sources) {
    checkRecovery();
    require(!server.active(), t("Сначала остановите сервер"));
    if (!confirm(t("Разложить по папкам"),
                 utf8(state.root / "models") + "\n" +
                     t("Пути в профилях будут обновлены. Проверьте внешние конфигурации."),
                 t("Разложить по папкам")))
        return;
    std::map<fs::path, string> checks;
    for (auto& [key, name] : sources)
        checks[state.root / "models" / path(name)] = state.digests.at(name);
    run(
        {"Проверка файлов", {}},
        [this, checks] {
            for (auto& [file, digest] : checks) {
                if (job.cancel) break;
                job.verify(file, digest);
            }
            return fs::path{};
        },
        [this, sources] {
            require(!server.active(), t("Сначала остановите сервер"));
            state.organize(catalog, sources);
            toast(t("Файлы готовы"));
        });
}

void App::catalogView() {
    y = top;
    progress();
    if (!task.valid()) {
        auto flat = state.unorganized(catalog);
        if (!flat.empty())
            line(t("Файлы для переноса") + "   ·   " + number(flat.size()),
                 utf8(state.root / "models"), t("Разложить по папкам"),
                 [this, flat] { organize(flat); });
    }
    const float span   = right - left;
    const bool grouped = state.catalogOrder == "family", alpha = state.catalogOrder == "name";
    const float sortX = right - 418;
    scene.box(left, y, sortX - left - 12, 36, p.well, 7);
    scene.icon(left + 12, y + 10, CUI_ICON_SEARCH, p.muted, 16);
    scene.text(left + 37, y + 9, sortX - left - 80,
               query.empty() ? t("Название, файл или репозиторий") : query,
               query.empty() ? p.muted : p.text, 14);
    hit(left, y, sortX - left - 52, 36, [this] { search("Найти модель"); }, "model-search");
    if (!query.empty()) {
        scene.icon(sortX - 39, y + 11, CUI_ICON_X, p.muted, 14);
        hit(sortX - 52, y, 40, 36, [this] {
            query.clear();
            scroll = destination = 0;
        });
    }
    const Strings orders = {t("Сначала новые"), t("По семействам"), t("По названию")};
    const auto sortLabel = orders[grouped ? 1 : alpha ? 2 : 0];
    scene.box(sortX, y, 196, 35, hover(sortX, y, 196, 35) ? p.tint : p.raised, 7);
    scene.icon(sortX + 13, y + 10,
               grouped ? CUI_ICON_LAYERS
               : alpha ? CUI_ICON_LIST
                       : CUI_ICON_CALENDAR,
               p.link, 16);
    scene.text(sortX + 38, y + 9, 131, sortLabel, p.text, 13, true);
    scene.icon(sortX + 169, y + 11, CUI_ICON_CHEVRON_DOWN, p.muted, 14);
    hit(
        sortX, y, 196, 35,
        [this, sortX, anchor = y + 41, orders] {
            menu(sortX, anchor, 220, orders, [this](int i) {
                state.catalogOrder = i == 1 ? "family" : i == 2 ? "name" : "recent";
                scroll = destination = 0;
                collapsed.clear();
                state.save();
            });
        },
        "catalog-order");
    glyphButton(right - 210, y, 210, CUI_ICON_REFRESH_CW, t("Проверить обновления"),
                [this] { check(); });
    y += 49;
    std::vector<const Json*> rows;
    auto matches = [&](const Json& item) {
        if (query.empty()) return true;
        const auto& key     = item[0].get_ref<const string&>();
        auto [it, inserted] = searchTitles.try_emplace(key);
        if (inserted) {
            const auto& raw = item[9].get_ref<const string&>();
            auto& text      = it->second;
            text = raw + " " + item[2].get<string>() + " " + item[4].get<string>() + " " + key +
                   " " + catalog.links(item).family;
            // Keep the result set when the user changes language with a filter active.
            for (int lang = 0; lang < 8; ++lang) {
                auto title = catalogName(*this, raw, lang);
                if (title == raw) continue;
                if (text.find(title) == string::npos) text += "\n" + title;
            }
        }
        return SDL_strcasestr(it->second.c_str(), query.c_str()) != nullptr;
    };
    for (auto index : catalog.newest) {
        const auto& item = catalog.models[index];
        if (!matches(item)) continue;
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
    top = y + 54;
    scene.clip(top, bottom);
    y = top - scroll;
    if (alpha)
        std::stable_sort(rows.begin(), rows.end(), [this](auto* a, auto* b) {
            return fold(modelTitle(*a)) < fold(modelTitle(*b));
        });
    // Families follow their newest visible release. Keep the date order inside each family.
    std::map<string, size_t> rank, counts;
    auto family = [&](const Json* row) -> const string& { return catalog.links(*row).family; };
    if (grouped) {
        for (auto* row : rows) {
            rank.emplace(family(row), rank.size());
            ++counts[family(row)];
        }
        std::stable_sort(rows.begin(), rows.end(),
                         [&](auto* a, auto* b) { return rank.at(family(a)) < rank.at(family(b)); });
    }
    if (catalogTab == 3) {
        if (visible(28))
            scene.text(left, y + 3, span,
                       t("Каталог моделей") + " · " +
                           (checking.valid() ? t("Проверка версий") + "…"
                                             : checkLabel(catalogCheck, true)),
                       p.muted, 13);
        y += 28;
    }
    if (rows.empty() && (catalogTab != 3 || !checking.valid()))
        heading(catalogTab != 3 || !query.empty() ? "Модели не найдены"
                : catalogCheck.source == LastCheck::Online
                    ? "Нет обновлений"
                    : "В этом каталоге обновлений не найдено");
    std::optional<string> previous;
    for (auto* ptr : rows) {
        if (grouped) {
            auto& name = family(ptr);
            bool hide  = query.empty() &&
                         std::find(collapsed.begin(), collapsed.end(), name) != collapsed.end();
            if (previous != name) {
                if (previous) y += 7;
                if (visible(42)) {
                    if (hover(left, y, span, 39)) scene.box(left, y, span, 39, p.tint, 7);
                    if (query.empty())
                        scene.icon(left + 6, y + 11,
                                   hide ? CUI_ICON_CHEVRON_RIGHT : CUI_ICON_CHEVRON_DOWN, p.link,
                                   16);
                    scene.text(left + (query.empty() ? 33 : 5), y + 9, span - 120,
                               name.empty() ? t("Другие") : name, p.text, 16, true);
                    scene.endText(right - 83, right - 15, y + 10, number(counts.at(name)), p.link,
                                  14, true);
                    if (query.empty())
                        hit(
                            left, y, span, 39,
                            [this, name, hide] {
                                if (hide)
                                    std::erase(collapsed, name);
                                else
                                    collapsed.push_back(name);
                            },
                            "family-" + name);
                }
                y += 43;
                previous = name;
            }
            if (hide) continue;
        }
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
            auto [date, inserted] = displayDates.try_emplace(node.published);
            if (inserted) date->second = regionalDate(node.published);
            label = date->second + "   ·   " + label;
            scene.box(left, y, span, 76, over ? p.tint : p.panel, 8);
            scene.icon(left + 17, y + 27, ready ? CUI_ICON_FOLDER_OPEN : CUI_ICON_BOX,
                       ready ? p.green : p.link, 22);
            const float details    = right - 335;
            const float labelWidth = details - left - 34;
            const auto name        = modelTitle(item);
            const auto font        = textWidth(name, 15, true) > labelWidth ? 14.f : 15.f;
            if (textWidth(label, 13) > labelWidth) {
                for (size_t pos = 0; (pos = label.find("   ·   ", pos)) != string::npos;)
                    label.replace(pos, string("   ·   ").size(), " · ");
            }
            const bool twoLines =
                catalogTitle(*this, name, left + 54, y + 15, labelWidth - 5, font);
            scene.text(left + 54, y + (twoLines ? 50 : 42), labelWidth,
                       fit(label, labelWidth - 5, 13), update ? p.warning : p.muted, 13);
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
        const auto name = modelTitle(model);
        const auto font = textWidth(name, 18, true) > span - 312 ? 15.f : 18.f;
        const bool twoLines = catalogTitle(*this, name, left + 52, y + 15, span - 312, font);
        scene.text(left + 52, y + (twoLines ? 57 : 48), span - 304,
                   fitPath(utf8(path("models") / root.file.parent_path()), span - 308, 13), p.muted,
                   13);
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
                          : t("Выбрать для профиля") + "   ·   " + profileTitle(state.active);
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
                                 : kind == "adapter" ? t("Адаптер Loop")
                                                     : "LoRA";
            string description = kind == "model" ? part[4].get<string>() : modelTitle(part);
            auto tint          = on && optional ? p.tint : p.panel;
            scene.box(left, y, span, 74, tint, 7);
            scene.icon(left + 17, y + 26,
                       shared            ? CUI_ICON_SHARE_2
                       : kind == "model" ? CUI_ICON_BOX
                                         : CUI_ICON_LAYERS,
                       on ? p.link : p.muted, 20);
            const auto prefix = label + "   ·   ";
            const auto room   = span - 334 - textWidth(prefix, 14, true);
            auto display      = kind == "model" ? fitPath(description, room, 14, true)
                                                : fit(description, room, 14, true);
            scene.text(left + 52, y + 13, span - 330, prefix + display, p.text, 14, true);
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
                                    labels.push_back(amount(row[5]) + "   ·   " + modelTitle(row));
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
                scene.text(left + 52, y + 8, span - 70,
                           fitPath(utf8(path("models") / node.file), span - 74, 13, true), p.link,
                           13, true);
            }
            y += 35;
            for (auto& owner : node.owners) {
                if (visible(27)) {
                    auto& base   = catalog.models[catalog.graph.at(owner).index];
                    bool current = base[0] == model[0];
                    scene.icon(left + 52, y + 4, current ? CUI_ICON_CHECK : CUI_ICON_DOT,
                               current ? p.link : p.muted, 14);
                    scene.text(left + 78, y + 2, span - 207, modelTitle(base),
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
