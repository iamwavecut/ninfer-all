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
} // namespace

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

void App::compareProfile(const ProfileChanges& edits) {
    if (!edits.count()) {
        heading("Нет изменений");
        return;
    }
    const auto& saved      = state.profiles.at(state.active);
    const auto& draft      = state.draft;
    const auto action      = t("Вернуть");
    const auto buttonWidth = std::ceil(textWidth(action, 13, true)) + 42;
    const float span       = right - left - buttonWidth - 36;
    const float titleWidth = std::min(span * .37f, 322.f);
    const float cell       = (span - titleWidth) / 2;
    const float a = left + 16, b = a + titleWidth, c = b + cell;
    scene.text(a, top, titleWidth - 12, t("Параметр"), p.muted, 13, true);
    scene.text(b, top, cell - 12, t("Сохранено"), p.muted, 13, true);
    scene.text(c, top, cell - 12, t("Черновик"), p.muted, 13, true);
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
        auto oldLines = lines(oldValue), newLines = lines(newValue);
        const float height = std::max(62.f, 24.f + 19 * std::max(oldLines.size(), newLines.size()));
        if (visible(height)) {
            scene.box(left, y, right - left, height, p.panel, 8);
            scene.text(a, y + (flag.empty() ? height / 2 - 9 : 11), titleWidth - 12,
                       fit(title, titleWidth - 15, 14, true), p.text, 14, true);
            auto first = targets.size();
            if (!flag.empty()) {
                scene.text(a, y + 34, titleWidth - 12, fit("--" + flag, titleWidth - 15, 12),
                           p.link, 12);
                hit(
                    left, y, titleWidth, height, [this, flag] { openReference(flag); },
                    "reference-" + flag);
            }
            auto paint = [&](float x, const Strings& text, Ink ink) {
                float pos = y + (height - text.size() * 19) / 2 + 1;
                for (const auto& line : text) {
                    if (pos + 19 > top && pos < bottom)
                        scene.text(x, pos, cell - 16, line, ink, 13);
                    pos += 19;
                }
            };
            paint(b, oldLines, p.muted);
            paint(c, newLines, p.text);
            const auto before = targets.size();
            glyphButton(right - buttonWidth - 10, y + height / 2 - 17, buttonWidth,
                        CUI_ICON_ROTATE_CCW, action, std::move(undo), false, true);
            if (targets.size() != before) targets.back().id = "revert-" + id;
            for (size_t i = first; i < targets.size(); ++i) targets[i].option = true;
        }
        y += height + 3;
    };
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
            if (secret(key)) return t("При запуске сервера");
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
        scene.text(x + 50, row + 31, width - 106, fit(item.model, width - 106, 12), p.muted, 12);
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
