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

App::DraftChoice App::draftChoice() {
    if (!state.dirty()) return DraftChoice::Discard;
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
    prompt(t(copy ? "Сохранить копию профиля…" : "Новый профиль"), "", t("Сохранить профиль"),
           [this, copy] {
               require(input.find_first_not_of(" \t\r\n") != string::npos &&
                           input.find_first_of("\r\n") == string::npos,
                       t("Укажите имя профиля"));
               require(!state.profiles.contains(input) && (!state.profiles.contains("Default") ||
                                                           input != profileTitle("Default")),
                       t("Это имя уже занято"));
               if (!copy) return selectProfile(input, true);
               state.store(input);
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
        if (!input.empty() && !SDL_strcasestr(title.c_str(), input.c_str()) &&
            !SDL_strcasestr(model.c_str(), input.c_str()) &&
            !SDL_strcasestr(profile.model.c_str(), input.c_str()))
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
    if (key == SDLK_ESCAPE && !input.empty()) {
        input.clear();
        selectAll = false;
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

void App::profiles() {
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
    if (selectAll && !input.empty()) scene.box(x + 44, pos + 53, width - 94, 26, p.tint, 4);
    const auto label = input.empty() ? t("Поиск по профилю или модели") : input;
    scene.text(x + 48, pos + 58, width - 98, fit(label, width - 98, 13),
               input.empty() ? p.muted : p.text, 13);
    hit(x + 14, pos + 48, width - 28, 36, [this] {
        selectAll = false;
        focus     = -1;
    });
    if (!input.empty()) {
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
