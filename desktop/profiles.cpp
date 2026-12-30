#include "window.h"
#include <algorithm>
#include <cmath>

namespace desktop {
namespace {
constexpr float rowHeight    = 56;
constexpr float chromeHeight = 151;

// Scrolling, paging and clipping all use the same height, independent of the animated
// origin. Computing both edges separately can admit a fraction of an eighth row and
// move the pressed target.
float profileViewport(float height, size_t count) {
    const float rows = std::clamp(float(count), 1.f, 7.f);
    return std::min(height - 80 - chromeHeight, rows * rowHeight);
}

// Compare the values the server receives. Keep the directory as a separate
// setting even after resolving relative paths for the comparison.
std::optional<Configuration> launchPreview(const Catalog& catalog, const Profile& profile) {
    try {
        auto result                = profile.resolve(catalog, true);
        result.effective           = result.effective.absolute(catalog);
        result.effective.directory = profile.directory;
        return result;
    } catch (const std::exception&) {
        // A missing file in the old draft must not prevent importing its replacement.
        return {};
    }
}

// The review holds no key values. A key can change without altering a
// masked argument, so check both direct inputs and the linked files.
Strings importDigests(const Profile& draft, const Profile& incoming) {
    Strings digests;
    for (const auto* profile : {&draft, &incoming})
        for (const auto& [key, value] : profile->values)
            if (secret(key)) digests.push_back(digestText(value));
    for (const auto& file : split(get(draft.values, "config"), '\n')) {
        try {
            digests.push_back(digestText(readFile(draft.directory / path(file))));
        } catch (const std::exception&) {
            // Missing or unreadable files already disable launch comparison.
            digests.emplace_back();
        }
    }
    return digests;
}

bool samePreview(const std::optional<Configuration>& a, const std::optional<Configuration>& b) {
    if (!a || !b) return !a && !b;
    return a->effective == b->effective && a->sources == b->sources &&
           a->modelSource == b->modelSource;
}
} // namespace

void App::reviewImport(fs::path file, Profile incoming) {
    ImportReview review;
    review.file         = std::move(file);
    review.profile      = state.active;
    review.snapshot     = state.draft.saved();
    review.incoming     = incoming.saved();
    review.inputDigests = importDigests(state.draft, incoming);
    review.entries      = review.incoming.entries(catalog);
    review.before       = launchPreview(catalog, state.draft);
    review.after        = launchPreview(catalog, incoming);
    if (review.before && review.after) {
        const auto& old  = review.before->effective;
        const auto& next = review.after->effective;
        review.changes   = next.changes(catalog, old);
        // Preview masks both values. Show each replacement, even when both
        // sides require a key. Never compare or render the keys themselves.
        for (const auto& [key, _] : next.values)
            if (secret(key) && old.values.contains(key)) review.changes.keys.push_back(key);
    } else {
        review.fileView = true;
    }
    importReview = std::move(review);
    openSheet(Sheet::Import);
}

void App::applyImport() {
    auto& review = *importReview;
    auto choice  = draftChoice();
    if (choice == DraftChoice::Cancel) return;
    Profile incoming;
    incoming.import(catalog, review.file);
    if (review.profile != state.active || review.snapshot != state.draft.saved() ||
        review.incoming != incoming.saved() ||
        review.inputDigests != importDigests(state.draft, incoming) ||
        !samePreview(review.before, launchPreview(catalog, state.draft)) ||
        !samePreview(review.after, launchPreview(catalog, incoming))) {
        reviewImport(review.file, std::move(incoming));
        importReview->changed = true;
        return;
    }
    if (choice == DraftChoice::Save) state.store(state.active);
    state.forgetReset();
    state.draft = std::move(incoming);
    nav(0);
}

Strings App::importNotes() const {
    const auto& review = *importReview;
    Strings lines;
    auto note = [&](const string& text) {
        for (auto& line : wrapText(t(text), 836, 13, false)) lines.push_back(std::move(line));
    };
    if (review.changed) note("Настройки изменились. Проверьте список ещё раз.");
    if (!review.before || !review.after)
        note("Не удалось сравнить параметры запуска. Проверьте настройки в файле перед импортом.");
    if (review.snapshot.values.contains("config"))
        note("Файлы настроек будут отключены. Сами файлы останутся на диске.");
    return lines;
}

void App::importHeader(float pos) {
    auto& review       = *importReview;
    const auto title   = profileTitle(review.profile);
    const auto profile = t("Профиль") + " · " + title;
    const auto space   = (right - left) / 2;
    scene.text(left, pos + 54, space - 8,
               fitPath(utf8(review.file.filename()), space - 12, 14, true), p.text, 14, true);
    scene.endText(left + space, right, pos + 54, fit(profile, space - 8, 14, true), p.muted, 14,
                  true);
    if (!review.before || !review.after) return;
    scene.box(left, pos + 85, right - left, 36, p.back, 7);
    for (bool file : {false, true}) {
        const auto count = file ? review.rows() : review.changes.count();
        const auto label = t(file ? "Параметры файла" : "Что изменится") + " · " + number(count);
        segment(
            left + 3 + (file ? space : 0), pos + 88, space - 6, label,
            [this, file] {
                importReview->fileView = file;
                scroll = destination = 0;
            },
            file == review.fileView);
        auto& control     = targets.back();
        control.id        = file ? "import-file" : "import-changes";
        control.modeGroup = "import";
        control.tabStop   = file == review.fileView;
    }
}

void App::reviewReset(string section, Strings keys, Strings hidden) {
    if (section.empty())
        for (const auto& [key, _] : state.draft.values) keys.push_back(key);
    if (keys.empty()) return;
    resetReview = {state.active, std::move(section), state.draft.saved(), std::move(keys),
                   std::move(hidden)};
    openSheet(Sheet::Reset);
}

void App::applyReset() {
    // A transfer can finish while the list is open.
    if (state.active != resetReview.profile || state.draft.saved() != resetReview.snapshot)
        toast(t("Настройки изменились. Проверьте список ещё раз."));
    else
        state.resetOptions(resetReview.keys);
    openSheet(Sheet::None);
}

Strings App::resetNotes() const {
    const auto& keys = resetReview.keys;
    Strings lines;
    auto add = [&](const string& text) {
        for (auto& line : wrapText(t(text), 686, 13, false)) lines.push_back(std::move(line));
    };
    add("Изменится только черновик.");
    if (std::find(keys.begin(), keys.end(), "config") != keys.end())
        add("Файлы настроек будут отключены. Сами файлы останутся на диске.");
    if (std::any_of(keys.begin(), keys.end(), secret))
        add("После отмены сброса ключи нужно ввести заново.");
    return lines;
}

void App::resetList() {
    const auto& review    = resetReview;
    const auto badge      = t("Вне поиска");
    const auto badgeWidth = std::ceil(textWidth(badge, 12, true)) + 20;
    for (size_t i = 0; i < review.keys.size(); ++i) {
        if (visible(52)) {
            const bool hidden = i >= review.keys.size() - review.hidden.size();
            const auto& key   = review.keys[i];
            const auto item   = catalog.options.find(key);
            const auto name   = item == catalog.options.end() ? t("Неизвестный параметр запуска")
                                                              : item->second.titles.at(language);
            // Show only understood numeric values and named modes. Free text,
            // paths and credentials do not belong in the reset list.
            string value;
            if (item != catalog.options.end() && !secret(key)) {
                const auto& option = item->second;
                const auto& raw    = review.snapshot.values.at(key);
                if (option.choiceTitles.contains(raw) ||
                    (option.numeric() != Option::Numeric::Text && raw.size() <= 32 &&
                     review.snapshot.validNumber(option, raw)))
                    value = optionText(option, raw, formats);
            }
            const auto edge = right - 14 - (hidden ? badgeWidth + 10 : 0);
            const auto span =
                value.empty() ? 0.f : std::min(235.f, std::ceil(textWidth(value, 13, true)) + 15);
            const auto room = edge - left - 16 - span;
            scene.box(left, y, right - left, 50, p.back, 6);
            scene.text(left + 13, y + 6, room, fit(name, room - 3, 14, true), p.text, 14, true);
            scene.text(left + 13, y + 27, room, "--" + key, p.muted, 12);
            if (!value.empty())
                scene.endText(edge - span, edge, y + 17, fit(value, span - 10, 13, true), p.text,
                              13, true);
            if (hidden) {
                scene.box(right - badgeWidth - 12, y + 13, badgeWidth, 24, p.tint, 6);
                scene.text(right - badgeWidth - 2, y + 18, badgeWidth - 13, badge, p.link, 12,
                           true);
            }
        }
        y += 52;
    }
}

void App::resetUndo(size_t count) {
    // Keep the action out of the list so a reset never moves the next row.
    const auto pos   = h - 176;
    const auto label = t("Отменить сброс");
    scene.box(10, pos, side - 20, 58, hover(10, pos, side - 20, 58) ? p.tint : p.raised, 8);
    scene.icon(20, pos + 21, CUI_ICON_ROTATE_CCW, p.link, 16);
    scene.text(46, pos + 10, side - 66, t("Сброшено") + " · " + number(count), p.muted, 12);
    scene.text(46, pos + 30, side - 66, label, p.link, 13, true);
    hit(
        10, pos, side - 20, 58,
        [this] {
            state.undoReset();
            focus = -1;
        },
        "undo-reset");
}

void App::compareProfile(const ProfileChanges& edits, const ImportReview* review) {
    const bool file = review && review->fileView;
    if (file ? !review->rows() : !edits.count()) {
        heading(file ? "Нет параметров в файле" : "Нет изменений");
        return;
    }
    const auto& draft = !review ? state.draft : file ? review->incoming : review->after->effective;
    const auto pending     = review && !file ? state.changes(catalog) : ProfileChanges{};
    const auto action      = t("Вернуть");
    const auto buttonWidth = review ? 0.f : std::ceil(textWidth(action, 13, true)) + 42;
    const float span       = right - left - buttonWidth - 36;
    const float titleWidth = std::min(span * .37f, 322.f);
    const float cell       = (span - titleWidth) / (file ? 1 : 2);
    const float a = left + 16, b = a + titleWidth, c = b + cell;
    scene.text(a, top, titleWidth - 12, t("Параметр"), p.muted, 13, true);
    if (!file)
        scene.text(b, top, cell - 12, t(review ? "Черновик" : "Сохранено"), p.muted, 13, true);
    scene.text(file ? b : c, top, cell - 12,
               t(!review ? "Черновик"
                 : file  ? "Из файла настроек"
                         : "После импорта"),
               p.muted, 13, true);
    top += 26;
    scene.clip(top, bottom);
    y = top - scroll;

    auto entry = [&](const string& id, const string& title, const string& oldValue,
                     const string& newValue, Action undo, const string& flag = {}) {
        auto lines = [&](const string& text) {
            if (text.empty()) return Strings{t("Не задано")};
            if (text.find('\n') == string::npos && textWidth(text, 13) <= cell - 19)
                return Strings{text};
            return wrapText(text, cell - 19, 13, false);
        };
        auto oldLines = file ? Strings{} : lines(oldValue), newLines = lines(newValue);
        string source;
        if (review && !file && !oldValue.empty() && (!flag.empty() || id == "model")) {
            const auto& before = *review->before;
            auto origin        = flag.empty() ? before.modelSource : get(before.sources, flag);
            const bool edited  = flag.empty() ? pending.model
                                              : std::find(pending.keys.begin(), pending.keys.end(),
                                                          flag) != pending.keys.end();
            source             = origin.empty() ? t(edited ? "В черновике" : "Задано в профиле")
                                                : utf8(path(origin).filename());
        }
        const float height = std::max(
            62.f, 24.f + 19 * std::max(oldLines.size() + !source.empty(), newLines.size()));
        if (visible(height)) {
            scene.box(left, y, right - left, height, review ? p.back : p.panel, 8);
            scene.text(a, y + (flag.empty() ? height / 2 - 9 : 11), titleWidth - 12,
                       fit(title, titleWidth - 15, 14, true), p.text, 14, true);
            auto first = targets.size();
            if (!flag.empty()) {
                scene.text(a, y + 34, titleWidth - 12, fit("--" + flag, titleWidth - 15, 12),
                           review ? p.muted : p.link, 12);
                if (!review)
                    hit(
                        left, y, titleWidth, height, [this, flag] { openReference(flag); },
                        "reference-" + flag);
            }
            auto paint = [&](float x, const Strings& text, Ink ink, const string& caption = {}) {
                float pos = y + (height - (text.size() + !caption.empty()) * 19) / 2 + 1;
                for (const auto& line : text) {
                    if (pos + 19 > top && pos < bottom)
                        scene.text(x, pos, cell - 16, line, ink, 13);
                    pos += 19;
                }
                if (!caption.empty())
                    scene.text(x, pos, cell - 16, fit(caption, cell - 19, 12), p.muted, 12);
            };
            if (!file) paint(b, oldLines, review ? p.text : p.muted, source);
            paint(file ? b : c, newLines, review && !file && !newValue.empty() ? p.link : p.text);
            if (!review) {
                const auto before = targets.size();
                glyphButton(right - buttonWidth - 10, y + height / 2 - 17, buttonWidth,
                            CUI_ICON_ROTATE_CCW, action, std::move(undo), false, true);
                if (targets.size() != before) targets.back().id = "revert-" + id;
                for (size_t i = first; i < targets.size(); ++i) targets[i].option = true;
            }
        }
        y += height + 3;
    };
    if (file) {
        if (!draft.model.empty()) entry("model", t("Файл модели"), {}, draft.model, {});
        if (!draft.directory.empty())
            entry("directory", t("Рабочая папка"), {}, utf8(draft.directory), {});
        for (const auto& [key, raw] : review->entries) {
            const auto& option = catalog.options.at(key);
            entry(key, option.titles.at(language), {},
                  secret(key) ? t("Ключ из файла") : optionText(option, raw, formats), {}, key);
        }
        return;
    }
    const auto& saved = review ? review->before->effective : state.profiles.at(state.active);
    if (edits.model)
        entry("model", t("Файл модели"), saved.model, draft.model,
              [this] { state.draft.model = state.profiles.at(state.active).model; });
    if (edits.directory)
        entry("directory", t("Рабочая папка"), utf8(saved.directory), utf8(draft.directory),
              [this] { state.draft.directory = state.profiles.at(state.active).directory; });
    if (edits.savedOrder != edits.currentOrder) {
        auto describe = [](const Strings& keys) {
            string text;
            for (auto& key : keys) text += (text.empty() ? "--" : " · --") + key;
            return text;
        };
        entry("order", t("Порядок аргументов"), describe(edits.savedOrder),
              describe(edits.currentOrder),
              [this, order = edits.savedOrder] { state.revertOrder(catalog, order); });
    }
    for (const auto& key : edits.keys) {
        const auto opt   = catalog.options.find(key);
        const bool known = opt != catalog.options.end();
        auto show        = [&](const Profile& profile) {
            auto it = profile.values.find(key);
            if (it == profile.values.end()) return string{};
            if (secret(key)) {
                if (!review) return t("При запуске сервера");
                return &profile == &draft ? t("Ключ из файла") : string("••••••");
            }
            if (!known) return string("••••••");
            return optionText(opt->second, it->second, formats);
        };
        entry(
            key, known ? opt->second.titles.at(language) : "--" + key, show(saved), show(draft),
            [this, key] { state.revertOption(catalog, key); }, known ? key : "");
    }
}

App::DraftChoice App::draftChoice() {
    if (!state.dirty(catalog)) return DraftChoice::Discard;
    const int choice = prompt(
        "NInfer-all", t("Сохранить правки в текущем профиле?") + "\n" + profileTitle(state.active),
        {t("Отмена"), t("Сохранить профиль"), t("Отбросить правки")});
    return choice == 1   ? DraftChoice::Save
           : choice == 2 ? DraftChoice::Discard
                         : DraftChoice::Cancel;
}

void App::selectProfile(const string& name, bool create) {
    if (!create && name == state.active) {
        openSheet(Sheet::None);
        return;
    }
    const auto choice = draftChoice();
    if (choice == DraftChoice::Cancel) return;
    state.activate(name, choice == DraftChoice::Save, create);
    nav(0);
}

void App::createProfile(bool copy) {
    if (sheet == Sheet::Profiles) openSheet(Sheet::None);
    prompt(copy ? "Сохранить копию профиля…" : "Новый профиль", "", "Сохранить профиль",
           [this, copy] {
               require(field.text().find_first_not_of(" \t\r\n") != string::npos &&
                           field.text().find_first_of("\r\n") == string::npos,
                       t("Укажите имя профиля"));
               require(!state.profiles.contains(field.text()) &&
                           (!state.profiles.contains("Default") ||
                            field.text() != profileTitle("Default")),
                       t("Это имя уже занято"));
               if (!copy) return selectProfile(field.text(), true);
               state.store(field.text());
               nav(0);
           });
}

void App::filterProfiles() {
    matches.clear();
    auto add = [&](const string& key, const Profile& profile) {
        auto title = profileTitle(key);
        auto id    = catalog.identify(
            state.root / "models",
            profile.model.empty() ? string{} : utf8(profile.directory / path(profile.model)));
        auto model = !id.empty() ? modelTitle(catalog.item(id))
                     : profile.model.empty() && profile.values.contains("config")
                         ? t("Из файла настроек")
                     : profile.model.empty() ? t("Модель не выбрана")
                                             : utf8(path(profile.model).filename());
        if (!field.text().empty() && !SDL_strcasestr(title.c_str(), field.text().c_str()) &&
            !SDL_strcasestr(model.c_str(), field.text().c_str()) &&
            !SDL_strcasestr(profile.model.c_str(), field.text().c_str()))
            return;
        matches.push_back({key, title, model});
    };
    add(state.active, state.draft);
    for (auto& [key, profile] : state.profiles)
        if (key != state.active) add(key, profile);
    scroll = destination = 0;
    profileCursor        = matches.empty() ? -1 : 0;
    focus = pressed = -1;
}

bool App::profileKey(SDL_Keycode key) {
    if (key == SDLK_ESCAPE && !field.text().empty()) {
        field.reset();
        filterProfiles();
        return true;
    }
    if ((key == SDLK_RETURN || key == SDLK_KP_ENTER) && focus < 0) {
        if (profileCursor >= 0) selectProfile(matches.at(profileCursor).key);
        return true;
    }
    const auto viewport = profileViewport(h, matches.size());
    const int step      = std::max(1, int(viewport / rowHeight));
    const int last      = int(matches.size()) - 1;
    int n               = profileCursor;
    if (key == SDLK_UP)
        --n;
    else if (key == SDLK_DOWN)
        ++n;
    else if (key == SDLK_PAGEUP)
        n -= step;
    else if (key == SDLK_PAGEDOWN)
        n += step;
    else if (key == SDLK_HOME)
        n = 0;
    else if (key == SDLK_END)
        n = last;
    else
        return false;
    if (last < 0) return true;
    focus            = -1;
    profileCursor    = std::clamp(n, 0, last);
    const auto first = profileCursor * rowHeight;
    scrollTo(std::clamp(destination, first - std::max(0.f, viewport - rowHeight), first));
    return true;
}

void App::profiles(const Display* display) {
    targets.clear();
    const float width  = std::min(w - 26, 384.f);
    const float x      = std::clamp(profileX, 13.f, w - width - 13);
    const auto elapsed = SDL_GetTicks() - transition;
    float pos          = 58;
    if (system.motion && elapsed < 130) {
        pos -= 6 * std::pow(1 - elapsed / 130.f, 2);
        animating = true;
    }
    const float viewport = profileViewport(h, matches.size());
    const float height   = viewport + chromeHeight;
    auto close           = [this] { openSheet(Sheet::None); };
    hit(0, 0, w, h, close);
    hit(x, pos, width, height, [] {});
    raised(x, pos, width, height, p.panel, 10);
    const float edge = x + width;
    scene.text(x + 16, pos + 15, width - 64, t("Выбор профиля"), p.text, 17, true);
    if (hover(edge - 44, pos + 6, 36, 36)) scene.box(edge - 44, pos + 6, 36, 36, p.tint, 6);
    scene.icon(edge - 35, pos + 15, CUI_ICON_X, p.muted, 18);
    hit(edge - 44, pos + 6, 36, 36, close, "close-picker");
    scene.box(x + 14, pos + 48, width - 28, 36, p.well, 6);
    scene.icon(x + 24, pos + 58, CUI_ICON_SEARCH, p.muted, 16);
    field.draw(scene, p, window, display, x + 48, pos + 58, width - 98, 13, focus < 0,
               t("Поиск по профилю или модели"));
    hit(x + 14, pos + 48, width - 28, 36, [this] { focus = -1; }, "text-input");
    if (!field.text().empty()) {
        scene.icon(edge - 40, pos + 59, CUI_ICON_X, p.link, 14);
        hit(edge - 50, pos + 48, 36, 36, [this] { profileKey(SDLK_ESCAPE); }, "clear-profiles");
    }

    top        = pos + 93;
    bottom     = top + viewport;
    max_scroll = std::max(0.f, rowHeight * matches.size() - viewport);
    inBody     = true;
    scene.clip(top, bottom);
    if (matches.empty())
        scene.text(x + 24, top + 18, width - 48, t("Ничего не найдено"), p.muted, 14);
    for (int i = int(scroll / rowHeight); i < int(matches.size()); ++i) {
        const float offset = rowHeight * i - scroll;
        if (offset >= viewport) break;
        const float row    = top + offset;
        const auto& item   = matches[i];
        const bool current = item.key == state.active;
        const bool active =
            hover(x + 12, row, width - 28, rowHeight) || (focus < 0 && profileCursor == i);
        if (current || active)
            scene.box(x + 12, row + 1, width - 28, rowHeight - 2, current ? p.tint : p.raised, 7);
        scene.icon(x + 23, row + 19, CUI_ICON_FILE_TEXT, current ? p.link : p.muted, 17);
        scene.text(x + 50, row + 9, width - 106, fit(item.title, width - 106, 14, true), p.text, 14,
                   true);
        scene.text(x + 50, row + 31, width - 106, fitPath(item.model, width - 110, 12), p.muted,
                   12);
        if (current) scene.icon(edge - 45, row + 19, CUI_ICON_CHECK, p.link, 17);
        hit(
            x + 12, row, width - 28, rowHeight, [this, key = item.key] { selectProfile(key); },
            "profile-" + item.key);
    }
    scene.clip();
    inBody = false;
    scrollbar(edge);
    scene.box(x + 15, bottom + 7, width - 30, 1, p.back);
    const auto newTitle = t("Новый профиль");
    const auto newWidth = std::min(width - 135, textWidth(newTitle, 13, true) + 52);
    if (hover(x + 14, bottom + 15, newWidth, 34))
        scene.box(x + 14, bottom + 15, newWidth, 34, p.tint, 6);
    scene.icon(x + 23, bottom + 24, CUI_ICON_PLUS, p.link, 16);
    scene.text(x + 49, bottom + 24, newWidth - 35, newTitle, p.link, 13, true);
    hit(x + 14, bottom + 15, newWidth, 34, [this] { createProfile(false); }, "new-profile");
    scene.endText(edge - 128, edge - 23, bottom + 24,
                  number(matches.size()) + " / " + number(state.profiles.size()), p.muted, 12);
}
} // namespace desktop
