#include "window.h"
#include <algorithm>
#include <cmath>
#include <memory>
#include <sstream>
#include <fstream>

namespace desktop {
// Respect the OS scale while a complete layout fits. Smaller work areas
// still need the same logical space for menus, fields and confirmation sheets.
float layoutScale(int width, int height, float scale) {
    if (width <= 0 || height <= 0) return scale;
    return std::min({scale, float(width) / layoutWidth, float(height) / layoutHeight});
}

bool workAreaEvent(const SDL_Event& e, SDL_WindowID window) {
    if (e.type >= SDL_EVENT_DISPLAY_FIRST && e.type <= SDL_EVENT_DISPLAY_LAST) return true;
    return (e.type == SDL_EVENT_WINDOW_DISPLAY_CHANGED ||
            e.type == SDL_EVENT_WINDOW_DISPLAY_SCALE_CHANGED || e.type == SDL_EVENT_WINDOW_SHOWN ||
            e.type == SDL_EVENT_WINDOW_RESTORED) &&
           e.window.windowID == window;
}

SDL_Point WindowFit::size(SDL_DisplayID screen, SDL_Point current, SDL_Point area, float units,
                          bool wayland, bool initial) {
    auto frame = [units](int n) { return static_cast<int>(std::ceil(n * units)); };
    int width  = std::max(1, area.x - frame(20));
    int height = std::max(1, area.y - frame(56));
    // Restore a constrained size only on its original display. Growing on
    // entry to another output can move a Wayland surface back across the
    // boundary and trigger alternating enter/leave events indefinitely.
    if (initial)
        preferred = {std::min(width, frame(1280)), std::min(height, frame(864))};
    else if (screen != display || current.x != fitted.x || current.y != fitted.y)
        preferred = current;
    display = screen;
    fitted  = preferred;
    // On Wayland a tile can occupy the entire output. Only constrain
    // oversize surfaces there. Elsewhere allow room for the native frame.
    if (!wayland || preferred.x > area.x || preferred.y > area.y) {
        // A Wayland compositor can keep the old origin when the output
        // shrinks. Allow some space since clients cannot center a top-level.
        if (wayland) {
            width  = std::min(width, area.x - area.x / 8);
            height = std::min(height, area.y - area.y / 8);
        }
        fitted = {std::min(width, preferred.x), std::min(height, preferred.y)};
    }
    return fitted;
}

void WindowFit::update(SDL_Window* window, bool initial) {
    const auto flags = SDL_GetWindowFlags(window);
    if (flags & (SDL_WINDOW_MINIMIZED | SDL_WINDOW_MAXIMIZED | SDL_WINDOW_FULLSCREEN)) return;
    const auto screen = SDL_GetDisplayForWindow(window);
    SDL_Rect bounds{};
    if (!SDL_GetDisplayUsableBounds(screen, &bounds)) {
        if (initial) SDL_SetWindowMinimumSize(window, layoutWidth, layoutHeight);
        return;
    }
    int w, h;
    if (!SDL_GetWindowSize(window, &w, &h) || w <= 0 || h <= 0 || bounds.w <= 0 || bounds.h <= 0)
        return;
    auto units = SDL_GetWindowDisplayScale(window) / SDL_GetWindowPixelDensity(window);
    if (!(units > 0) || !std::isfinite(units)) units = 1;
    // A single RandR mode switch can send multiple display notifications
    // before X11 applies our first resize. The old size is not a user edit.
    const bool same = screen == display && SDL_RectsEqual(&work, &bounds);
    if (same && previousUnits == units) return;
    const bool changed = screen == display && !same;
    work               = bounds;
    previousUnits      = units;
    const bool wayland = SDL_GetPointerProperty(SDL_GetWindowProperties(window),
                                                SDL_PROP_WINDOW_WAYLAND_SURFACE_POINTER, nullptr);
    const auto target  = size(screen, {w, h}, {bounds.w, bounds.h}, units, wayland, initial);
    const int minW     = std::min(layoutWidth, target.x);
    const int minH     = std::min(layoutHeight, target.y);
    // SDL also submits a resize when changing the minimum size.
    int oldW, oldH;
    if (SDL_GetWindowMinimumSize(window, &oldW, &oldH) && (oldW != minW || oldH != minH))
        SDL_SetWindowMinimumSize(window, minW, minH);
    if (initial || w != target.x || h != target.y) {
        SDL_SetWindowSize(window, target.x, target.y);
        if (!wayland)
            SDL_SetWindowPosition(window, SDL_WINDOWPOS_CENTERED_DISPLAY(screen),
                                  SDL_WINDOWPOS_CENTERED_DISPLAY(screen));
    } else if (changed && !wayland) {
        // A smaller desktop can cut off a window that still fits at its
        // current size. Move it only as far as necessary to expose the frame.
        int x, y, top, left, bottom, right;
        if (SDL_GetWindowPosition(window, &x, &y)) {
            SDL_GetWindowBordersSize(window, &top, &left, &bottom, &right);
            int nextX = std::max(bounds.x + left, std::min(x, bounds.x + bounds.w - w - right));
            int nextY = std::max(bounds.y + top, std::min(y, bounds.y + bounds.h - h - bottom));
            if (nextX != x || nextY != y) SDL_SetWindowPosition(window, nextX, nextY);
        }
    }
    if (initial && (target.x < layoutWidth * units || target.y < layoutHeight * units))
        SDL_MaximizeWindow(window);
}

float windowScale(SDL_Window* window) {
    int w = 0, h = 0;
    SDL_GetWindowSizeInPixels(window, &w, &h);
    return layoutScale(w, h, SDL_GetWindowDisplayScale(window));
}

namespace {
#ifdef _WIN32
extern "C" bool desktop_tray_registered(SDL_Tray* tray);
#endif

bool registered(SDL_Tray* tray) {
#ifdef _WIN32
    return desktop_tray_registered(tray);
#else
    return tray != nullptr;
#endif
}

Ink mix(Ink a, Ink b, int amount) {
    Ink result = 0;
    for (int shift : {0, 8, 16})
        result |= ((((a >> shift) & 255) * (100 - amount) + ((b >> shift) & 255) * amount) / 100)
                  << shift;
    return result;
}

// Compare sRGB colours after linearization, including the offset in the contrast ratio.
double brightness(Ink color) {
    auto channel = [](unsigned byte) {
        const double s = (byte & 255) / 255.0;
        return s <= .04045 ? s / 12.92 : std::pow((s + .055) / 1.055, 2.4);
    };
    return .05 + .2126 * channel(color >> 16) + .7152 * channel(color >> 8) +
           .0722 * channel(color);
}

double contrast(Ink a, Ink b) {
    const auto x = brightness(a), y = brightness(b);
    return std::max(x, y) / std::min(x, y);
}

Ink readable(Ink ink, Ink toward, std::initializer_list<Ink> surfaces, double minimum) {
    for (int step = 0; step < 100; step += 2) {
        const auto color = mix(ink, toward, step);
        if (std::all_of(surfaces.begin(), surfaces.end(),
                        [&](Ink surface) { return contrast(color, surface) >= minimum; }))
            return color;
    }
    return toward;
}

struct Selection {
    Uint32 event;
    int kind;
};

void SDLCALL selected(void* data, const char* const* files, int) {
    std::unique_ptr<Selection> s(static_cast<Selection*>(data));
    SDL_Event e{};
    e.type      = s->event;
    e.user.code = s->kind;
    // SDL returns an empty list on cancellation and a null list on failure.
    // Only the latter should offer the manual path field on the UI thread.
    if (files && !files[0]) return;
    if (files) e.user.data1 = SDL_strdup(files[0]);
    if (!SDL_PushEvent(&e)) SDL_free(e.user.data1);
}
} // namespace

void Palette::apply(bool d, const Appearance& a, bool neutral) {
    back   = d ? 0x14171c : 0xf5f6f8;
    side   = d ? 0x191e25 : 0xeef2f7;
    panel  = d ? 0x22272e : 0xffffff;
    well   = d ? 0x171b20 : 0xeff2f5;
    raised = d ? 0x353c46 : 0xe9edf2;
    text   = d ? 0xf0f3f8 : 0x192331;
    muted  = d ? 0xb7bfca : 0x526170;
    edge   = d ? 0x11151c : 0xd9e0e9;
    if (a.colors) {
        const auto& c = *a.colors;
        back = panel = side = well = c.background;
        muted = edge = text = c.foreground;
        button              = c.button;
        buttonText          = c.buttonText;
        accent              = c.highlight;
        onAccent            = c.highlightText;
        link                = c.link;
    } else {
        if (a.contrast) {
            panel = back = side = well = d ? 0 : 0xffffff;
            muted = edge = text = d ? 0xffffff : 0;
        }
        button     = raised;
        buttonText = text;
        const Ink base =
            neutral && !a.contrast ? (d ? 0xb9c3cf : 0x455362) : a.accent.value_or(text);
        // Keep the OS colour unless a filled control disappears against its surface.
        accent   = readable(base, text, {back, panel, well, side}, a.contrast ? 4.5 : 3.0);
        onAccent = contrast(accent, 0xffffff) >= 4.5 ? 0xffffff : 0;
        link     = a.contrast ? accent : mix(base, text, d ? 47 : 38);
    }
    if (a.contrast) {
        // The highlight pair is for selected controls. Secondary actions and other
        // text use the user's button and window pairs, even on a non-grey desktop.
        raised = mix(panel, text, 12);
        if (!a.colors) button = raised;
        offTrack = text;
        offThumb = panel;
    } else {
        offTrack = d ? 0x454e5a : 0xdce2e9;
        offThumb = d ? 0xffffff : 0x556171;
    }
    tint                = mix(panel, accent, d ? 17 : 10);
    edited              = mix(panel, accent, d ? 6 : 4);
    const auto surfaces = {back, side, panel, well, raised, tint, edited};
    link                = readable(link, text, surfaces, 4.5);
    selection           = readable(mix(panel, link, d ? 50 : 39), panel, {text}, 4.5);
    green   = a.contrast ? text : readable(d ? 0x52dca4 : 0x077454, text, surfaces, 4.5);
    warning = a.contrast ? text : readable(d ? 0xffba57 : 0x994504, text, surfaces, 4.5);
}

App::App(SDL_Window* win, fs::path folder, const string& languageOverride, DesktopBuild build)
    : window(win), directoryLock(folder), state(std::move(folder)),
      launcher(state.root, std::move(build)), system(appearance.read(true)),
      formats(regionalFormats()), locale(preferred_language()) {
    deviceProbe = std::async(std::launch::async, detectDevices);
    fileEvent   = SDL_RegisterEvents(1);
    if (!languageOverride.empty()) state.language = languageOverride;
    theme();
    while (!state.replacement.is_null()) {
        try {
            if (Replacement::recover(state)) toast(t("Восстановлена предыдущая версия"));
        } catch (const std::exception& e) {
            // A damaged record needs a fresh read of settings on the next launch.
            auto issue = dynamic_cast<const UpdateError*>(&e);
            Strings actions{t("Закрыть")};
            if ((issue && issue->code != UpdateError::Record) ||
                dynamic_cast<const fs::filesystem_error*>(&e))
                actions.push_back(t("Повторить проверку"));
            if (prompt("NInfer-all", failureText(e), actions) != 1) throw;
        }
    }
    refreshTray(true);
    useMetadata(readMetadata(state.root), true);
    if (!state.server.empty()) {
        try {
            connect(state.server, VersionSource::Startup);
        } catch (const std::exception& e) { toast(failureText(e)); }
    }
    if (notice.empty() && state.dirty(catalog)) toast(t("Черновик восстановлен"));
    if (state.hidden && tray) SDL_HideWindow(window);
}

App::~App() {
    if (verifying) verifying->cancel.request_stop();
    job.cancel = true;
    // If someone changed a staged file, leave the folder intact.
    try {
        if (task.valid()) {
            task.wait();
            if (!job.staging.empty()) workFiles.discard(job.staging);
        }
        discardPrepared();
        cancelRetry();
    } catch (const std::exception& e) { SDL_Log("%s", e.what()); }
    if (tray) SDL_DestroyTray(tray);
}

int languageIndex(const string& code) {
    static const Strings langs = {"ru", "en", "de", "es", "fr", "pt", "zh", "ja"};
    auto it                    = std::find(langs.begin(), langs.end(), code);
    return it == langs.end() ? 1 : int(it - langs.begin());
}

bool App::refreshAppearance(bool force) {
    auto updated = appearance.read(force);
    if (system == updated) return false;
    system = updated;
    theme();
    return true;
}

void App::theme() {
    const int previous = language;
    language           = languageIndex(interfaceLanguage());
    if (sheet == Sheet::Reference && previous != language) {
        referenceOriginal = false;
        layoutReference();
    }
    p.apply(dark(), system, state.neutral);
    title_theme(window, dark());
    dirty = true;
}

string App::t(const string& key) const { return translate(catalog, language, key); }

string translate(const Catalog& catalog, int language, const string& key) {
    if (!language) return key;
    auto it = catalog.labels.find(key);
    if (it != catalog.labels.end()) return it->at(language - 1).get<string>();
    return key;
}

void App::refreshCheckTimes() {
    for (auto* check : {&catalogCheck, &serverCheck, &desktopCheck}) {
        auto date = regionalTimestamp(check->when);
        if (date != check->date) {
            check->date = std::move(date);
            dirty       = true;
        }
    }
}

void App::refreshLocale() {
    refreshCheckTimes();
    auto next = regionalFormats();
    if (formats != next) {
        formats = std::move(next);
        displayDates.clear();
        searchTitles.clear();
        dirty = true;
    }
    auto lang = preferred_language();
    if (lang == locale) return;
    locale = std::move(lang);
    dirty  = true;
    if (state.language == "system") {
        if (!menuItems.empty()) chooseMenu(-1);
        theme();
        refreshTray(true);
    }
}

void App::newTray(bool host) {
    if (tray) SDL_DestroyTray(tray);
    tray      = nullptr;
    auto icon = SDL_CreateSurface(32, 32, SDL_PIXELFORMAT_RGBA32);
    if (!icon) return;
    SDL_ClearSurface(icon, 0, 0, 0, 0);
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 20; j++) {
            SDL_Rect r{8 + i * 8 - j / 3, 6 + j, 5, 1};
            SDL_FillSurfaceRect(icon, &r, SDL_MapSurfaceRGB(icon, 34, 105 + i * 29, 228 - i * 40));
        }
    SDL_SetWindowIcon(window, icon);
    if (host) tray = SDL_CreateTray(icon, "NInfer-all");
    SDL_DestroySurface(icon);
    if (!tray) return;
    auto menu = registered(tray) ? SDL_CreateTrayMenu(tray) : nullptr;
    if (!menu) {
        SDL_DestroyTray(tray);
        tray = nullptr;
        return;
    }
    auto add = [&](string text, SDL_TrayCallback cb) {
        auto entry = SDL_InsertTrayEntryAt(menu, -1, text.c_str(), SDL_TRAYENTRY_BUTTON);
        if (entry) SDL_SetTrayEntryCallback(entry, cb, this);
        return entry != nullptr;
    };
    if (!add(t("Показать окно"), [](void* self, SDL_TrayEntry*) { static_cast<App*>(self)->show(); })) {
        SDL_DestroyTray(tray);
        tray = nullptr;
        return;
    }
    add(t("Адреса API"), [](void* self, SDL_TrayEntry*) {
        auto& app = *static_cast<App*>(self);
        app.show();
        app.diagnosticsTab(Tab::Clients);
    });
    add(t("Выйти из приложения"), [](void* self, SDL_TrayEntry*) {
        SDL_Event event{};
        event.type = SDL_EVENT_QUIT;
        SDL_PushEvent(&event);
    });
}

void App::refreshTray(bool rebuild) {
    // A fast panel restart can leave both the old XEmbed fallback and
    // the new StatusNotifier icon visible. Rebind once to the new owner.
    auto owner = trayHost(window);
    if (owner != trayOwner) {
        trayOwner     = std::move(owner);
        nextTrayRetry = 0;
        rebuild       = true;
    }
    const bool host = !trayOwner.empty();
    if (!rebuild && (!host || (tray ? registered(tray) : SDL_GetTicks() < nextTrayRetry))) return;
    // A shell can already own the panel but still refuse the icon. Retry on
    // the next desktop check, then back off if the tray backend is missing.
    const bool wasHidden = tray && (SDL_GetWindowFlags(window) & SDL_WINDOW_HIDDEN);
    newTray(host);
    nextTrayRetry = host && !tray ? SDL_GetTicks() + (nextTrayRetry ? 30000 : 3000) : 0;
    dirty = true;
    if (!tray && wasHidden) {
        show();
        toast(t("Системный трей недоступен"));
    }
}

void App::hideToTray() {
    // The host may have disappeared while the confirmation was open.
    refreshTray();
    if (tray && SDL_HideWindow(window)) return;
    show();
    toast(t("Системный трей недоступен"));
}

void App::show() {
    SDL_ShowWindow(window);
    if (SDL_GetWindowFlags(window) & SDL_WINDOW_MINIMIZED) SDL_RestoreWindow(window);
    SDL_RaiseWindow(window);
    dirty = true;
}

void App::toast(string text) {
    notice    = std::move(text);
    noticeEnd = SDL_GetTicks() + 4500;
    dirty     = true;
}

void App::close(bool exit) {
    if (closingProcess) return;
    refreshTray();
    if (!server.active() && !exit && state.close == "tray") {
        if (tray) return hideToTray();
        if (!confirm("NInfer-all", t("Системный трей недоступен"), t("Выйти из приложения")))
            return;
    }
    if (server.active() || (!exit && tray && state.close == "ask")) {
        Strings actions{t("Отмена"),
                        t(server.active() ? "Остановить сервер и выйти" : "Выйти из приложения")};
        if (tray) actions.push_back(t("Свернуть в трей"));
        const bool starting = server.launching() || server.cancelling();
        string body         = starting ? t(server.status()) + "\n" + profileTitle(server.name)
                              : server.active() ? t("Сервер работает") + "\n" + interruption()
                                                : t("Свернуть в трей") + "?";
        int id              = prompt("NInfer-all", body, actions, server.active() && !starting);
        if (id < 1) return;
        if (id == 2) return hideToTray();
    }
    if (calibrator.report.busy()) {
        toast(t("Отправка отчёта…"));
        return;
    }
    if ((task.valid() || launcher.busy()) &&
        !confirm("NInfer-all", t(installing ? "Отменить обновление" : "Отменить загрузку") + "?",
                 t("Выйти из приложения")))
        return;
    if (planner.active() &&
        !confirm("NInfer-all", t("Остановить расчёт памяти?"), t("Выйти из приложения")))
        return;
    if (calibrator.active() &&
        !confirm("NInfer-all", t("Остановить профилирование?"), t("Выйти из приложения")))
        return;
    try {
        state.saveDraft(catalog);
    } catch (const std::exception&) {
        if (!confirm("NInfer-all",
                     t("Не удалось записать черновик. При следующем запуске могут открыться "
                       "прежние настройки.") +
                         "\n\n" + utf8(state.root / "settings.json"),
                     t("Выйти без сохранения")))
            return;
    }
    job.cancel = true;
    // A folder check can overlap one active server. Wait for both before
    // releasing the directory lease or undoing an unfinished replacement.
    if (verifying) verifying->cancel.request_stop();
    if (server.requestStop() || planner.requestStop() || calibrator.requestStop() || verifying) {
        afterStop            = {};
        restoreOnLaunchError = {};
        closingProcess = dirty = true;
        return;
    }
    if (pending) rollback(false);
    quit = true;
}

void App::choose(int kind) {
    auto* context = new Selection{fileEvent, kind};
    if (kind == 0 || kind == 2 || kind == 6 || kind == 8 || kind >= 10)
        SDL_ShowOpenFileDialog(selected, context, window, nullptr, 0, nullptr, false);
    else if (kind == 3)
        SDL_ShowSaveFileDialog(selected, context, window, nullptr, 0, "profile.ini");
    else
        SDL_ShowOpenFolderDialog(selected, context, window, nullptr, false);
}

void App::chosen(int kind, const string& value) {
    if (kind == 7) {
        require(path(value).is_absolute() && fs::is_directory(path(value)),
                t("Проверьте доступ к файлу и папке"));
        state.draft.directory = path(value);
    }
    if (kind == 8) {
        auto& draft = state.draft;
        require(value.find_first_of("\r\n") == string::npos, t("Проверьте файл настроек"));
        if (draft.directory.empty()) draft.directory = path(value).parent_path();
        auto& files = draft.values["config"];
        if (!files.empty()) files += '\n';
        files += value;
    }
    if (kind == 6 && retry) restartTransfer(value);
    if (kind == 0) changeModel(value);
    if (kind >= 10) addComponent(kind, value);
    if (kind == 1)
        connect(path(value), manualPath == 1 ? VersionSource::Manual : VersionSource::Picker);
    if (kind == 2) {
        Profile imported;
        imported.import(catalog, path(value));
        reviewImport(path(value), std::move(imported));
    }
    if (kind == 3) state.draft.export_to(catalog, path(value));
    if ((kind == 4 || kind == 5) && !modal.empty()) field.reset(value);
    dirty = true;
}

void App::hit(float x, float pos, float width, float height, Action action, string id,
              TextField* selectable, std::optional<Ink> focusInk) {
    if (inBody) {
        auto end = std::min(pos + height, scene.bottom);
        pos      = std::max(pos, scene.top);
        height   = end - pos;
        if (height <= 0) return;
    }
    if (int(targets.size()) == focus)
        scene.box(x + 6, pos + height - 3, std::min(28.f, width - 12), 2, focusInk.value_or(p.link),
                  1);
    targets.push_back({x, pos, width, height, std::move(action), std::move(id), selectable});
}

bool App::hover(float x, float pos, float width, float height) const {
    return mx >= x && mx < x + width && my >= pos && my < pos + height;
}

int App::hoverTarget() const {
    for (int i = int(targets.size()) - 1; i >= 0; --i) {
        const auto& b = targets[i];
        if (hover(b.x, b.y, b.w, b.h)) return i;
    }
    return -1;
}

void App::raised(float x, float y, float width, float height, Ink color, float radius) {
    // Only floating surfaces cast a shadow. Inline controls use a change of fill.
    if (system.contrast && height > 60)
        scene.box(x - 1, y - 1, width + 2, height + 2, p.edge, radius + 1);
    else if (height > 60)
        scene.shadow(x, y, width, height, radius, 22, 7, dark() ? .32f : .14f);
    scene.box(x, y, width, height, color, radius);
}

void App::button(float x, float pos, float width, string label, Action action, bool primary,
                 bool flat, float height) {
    const bool over = hover(x, pos, width, height);
    const bool down = over && pressed == int(targets.size());
    auto fill       = primary ? p.accent : flat ? p.tint : p.button;
    auto ink        = primary ? p.onAccent : flat ? p.link : p.buttonText;
    if (!flat || primary || over) {
        // A hover colour must not wash out the label. Leave forced colour pairs intact.
        if (!system.contrast && over && !flat)
            fill = mix(fill, brightness(ink) > brightness(fill) ? 0 : 0xffffff, down ? 12 : 5);
        scene.box(x, pos, width, height, fill, 6);
    }
    auto offset = std::max(8.f, (width - textWidth(label, 13, true)) / 2);
    scene.text(x + offset, pos + (height - 16) / 2 + down, width - offset - 5, label, ink, 13,
               true);
    hit(x, pos, width, height, std::move(action), label, nullptr, ink);
}

void App::glyphButton(float x, float y, float width, const char* glyph, string label,
                      Action callback, bool primary, bool flat) {
    const bool down = hover(x, y, width, 34) && pressed == int(targets.size());
    button(x, y, width, "", std::move(callback), primary, flat);
    auto color   = primary ? p.onAccent : flat ? p.link : p.buttonText;
    float offset = std::max(8.f, (width - 23 - textWidth(label, 13, true)) / 2);
    scene.icon(x + offset, y + 9 + down, glyph, color, 15);
    scene.text(x + offset + 23, y + 9 + down, width - offset - 27, label, color, 13, true);
}

void App::segment(float x, float y, float width, string label, Action click, bool selected) {
    const bool accent = system.contrast || (inBody && page == 0 && expert);
    if (selected || hover(x, y, width, 30))
        scene.box(x, y, width, 30, selected ? (accent ? p.accent : p.raised) : p.tint, 5);
    float offset = std::max(4.f, (width - textWidth(label, 13, true)) / 2);
    scene.text(x + offset, y + 7, width - offset - 2, label,
               selected ? (accent ? p.onAccent : p.link) : p.muted, 13, true);
    hit(x, y, width, 30, std::move(click), {}, nullptr, selected && accent ? p.onAccent : p.link);
}

void App::toggle(float x, float pos, bool on, Action action, string option) {
#ifdef _WIN32
    constexpr float size = 22, pad = 4;
#else
    constexpr float size = 24, pad = 3;
#endif
    float progress = on ? 1 : 0;
    float t        = std::min(1.f, (SDL_GetTicks() - toggleTime) / 150.f);
    if (toggleTime && system.motion && toggleX == x && std::abs(toggleY - pos) < 1 && t < 1) {
        float ease = (1 - t) * (1 - t) * (1 - t);
        progress   = on ? 1 - ease : ease;
        animating  = true;
    }
    scene.box(x, pos, 42, size, mix(p.offTrack, p.accent, int(100 * progress)), size / 2);
    scene.box(x + (42 - size) * progress + pad, pos + pad, size - 2 * pad, size - 2 * pad,
              mix(p.offThumb, p.onAccent, int(100 * progress)), size / 2);
    auto change = [this, x, pos, action] {
        toggleTime = SDL_GetTicks();
        toggleX    = x;
        toggleY    = pos;
        action();
    };
    if (option.empty())
        hit(x - 5, pos - 5, 56, size + 10, change);
    else
        // One keyboard stop for the label, value and switch.
        hit(left, pos - 14, x + 50 - left, 52, change, std::move(option));
}

void App::scrollTo(float value) {
    if (menuItems.empty()) {
        destination = std::clamp(value, 0.f, max_scroll);
        if (!system.motion) scroll = destination;
    } else {
        menuFocus       = -1;
        menuDestination = std::clamp(value, 0.f, menuLimit);
        if (!system.motion) menuScroll = menuDestination;
    }
    animating = dirty = true;
}

void App::scrollFrame() {
    const auto now = SDL_GetTicksNS();
    float delta    = frameTime ? std::min(.032f, float(now - frameTime) * 1e-9f) : .016f;
    frameTime      = now;
    if (!animating) return;
    animating = false;
    dirty     = true;
    auto& position  = menuItems.empty() ? scroll : menuScroll;
    const auto goal = menuItems.empty() ? destination : menuDestination;
    if (std::abs(goal - position) < .12f || !system.motion)
        position = goal;
    else {
        position += (goal - position) * (1 - std::exp(-delta * 22.f));
        animating = true;
    }
}

void App::menu(float x, float y, float width, Strings labels, std::function<void(int)> callback,
               Strings tokens, int selected, MenuAnchor anchor) {
    destination = scroll;
    dragging    = false;
    menuScroll = menuDestination = menuLimit = 0;
    menuRows                                 = 0;
    menuFocus                                = -1;
    menuTokens   = std::move(tokens);
    menuSelected = selected >= 0 && size_t(selected) < labels.size() ? selected : -1;
    if (!menuTokens.empty()) {
        menuTokens.resize(labels.size());
        for (size_t i = 0; i < labels.size(); ++i) {
            if (labels[i] == menuTokens[i]) menuTokens[i].clear();
            width = std::max(width, 78.f + textWidth(labels[i], 14) + textWidth(menuTokens[i], 12));
        }
    }
    menuItems  = std::move(labels);
    selectItem = std::move(callback);
    focus      = -1;
    menuWidth  = width;
    menuSource.clear();
    menuAnchor = anchor;
    menuX      = anchor == MenuAnchor::Right ? w - x : x;
    menuY      = y;
    transition = SDL_GetTicks();
}

constexpr float menuRow = 36;

void App::chooseMenu(int index) {
    auto fn     = std::move(selectItem);
    auto source = std::move(menuSource);
    menuItems.clear();
    focus = pressed = -1;
    dragging        = false;
    if (index >= 0) fn(index);
    // A follow-up GPU choice still belongs to the original form control.
    if (!menuItems.empty()) menuSource = std::move(source);
}

bool App::menuSelectionVisible() const {
    return menuSelected >= 0 && menuSelected * menuRow >= menuScroll &&
           (menuSelected + 1) * menuRow <= menuScroll + menuRows * menuRow;
}

void App::revealMenu(int index) {
    auto first = index * menuRow;
    menuScroll = menuDestination = std::clamp(menuScroll, first - (menuRows - 1) * menuRow, first);
}

void App::menuKey(const SDL_KeyboardEvent& key) {
    const int count    = int(menuItems.size());
    const int pageSize = std::max(1, menuRows - 1);
    int current        = menuFocus;
    if (current < 0 && menuSelectionVisible()) current = menuSelected;
    pressed = -1;
    if (key.key == SDLK_ESCAPE) return chooseMenu(-1);
    if (dragging || !menuRows) return;
    switch (key.key) {
    case SDLK_RETURN:
    case SDLK_KP_ENTER:
    case SDLK_SPACE:
        // Confirming an untouched default must not turn it into an override.
        if (!key.repeat && current >= 0) chooseMenu(menuFocus);
        return;
    case SDLK_HOME:
        menuFocus = 0;
        break;
    case SDLK_END:
        menuFocus = count - 1;
        break;
    case SDLK_PAGEUP:
    case SDLK_PAGEDOWN: {
        int step = key.key == SDLK_PAGEUP ? -pageSize : pageSize;
        if (current < 0) current = int(menuScroll / menuRow);
        menuFocus  = std::clamp(current + step, 0, count - 1);
        menuScroll = std::clamp(menuScroll + step * menuRow, 0.f, menuLimit);
        break;
    }
    case SDLK_TAB:
    case SDLK_UP:
    case SDLK_DOWN: {
        bool back = key.key == SDLK_UP || (key.key == SDLK_TAB && (key.mod & SDL_KMOD_SHIFT));
        if (current >= 0)
            menuFocus = (current + (back ? count - 1 : 1)) % count;
        else
            menuFocus = back ? int((menuScroll + menuRows * menuRow) / menuRow) - 1
                             : int(std::ceil(menuScroll / menuRow));
        break;
    }
    default:
        return;
    }
    revealMenu(menuFocus);
}

void App::popup() {
    // A toolbar can wrap onto two lines while the menu stays open.
    if (!menuSource.empty()) {
        auto source = std::find_if(targets.begin(), targets.end(),
                                   [this](const Target& t) { return t.id == menuSource; });
        if (source != targets.end()) menuY = source->y + menuGap;
    }
    targets.clear();
    hit(0, 0, w, h, [this] { chooseMenu(-1); });
    const auto width = std::min(menuWidth, w - 30.f);
    const auto edge =
        std::clamp(menuAnchor == MenuAnchor::Right ? w - menuX : menuX, 15.f, w - width - 15);
    const int count = int(menuItems.size());
    // Keep the source control visible. Leave a margin at the window edge and
    // show complete rows on the side with more space if the list does not fit.
    const float anchor = std::clamp(menuY, 12.f, h);
    const float below = h - anchor - 24, above = anchor - 46 - 24;
    const int preferred = std::min(12, count);
    const bool upwards  = below < preferred * menuRow && above > below;
    const int rows      = std::clamp(int((upwards ? above : below) / menuRow), 1, preferred);
    menuLimit           = (count - rows) * menuRow;
    if (rows != menuRows) {
        const bool opening       = menuRows == 0;
        const bool keepSelection = menuSelectionVisible();
        menuRows                 = rows;
        menuScroll = menuDestination = std::min(menuScroll, menuLimit);
        if (menuFocus >= 0)
            revealMenu(menuFocus);
        else if (keepSelection)
            revealMenu(menuSelected);
        else if (opening && menuSelected >= 0)
            menuScroll = menuDestination =
                std::clamp((menuSelected - rows / 2) * menuRow, 0.f, menuLimit);
    }
    float height        = menuRow * rows;
    float pos           = upwards ? anchor - 46 - 12 - height : anchor;
    const auto fraction = std::min(1.f, (SDL_GetTicks() - transition) / 130.f);
    if (system.motion && fraction < 1) {
        pos += (upwards ? 7 : -7) * (1 - fraction) * (1 - fraction);
        animating = true;
    }
    raised(edge, pos, width, 12 + height, p.panel, 10);
    const float start = menuTokens.empty() && menuSelected < 0 ? 17 : 38;
    const float end   = edge + width - (menuLimit > 0 ? 18 : 6);
    const float first = pos + 6;
    scene.clip(first, first + height);
    inBody = true;
    for (int i = int(menuScroll / menuRow); i < count; ++i) {
        float row = first + i * menuRow - menuScroll;
        if (row >= first + height) break;
        if (menuFocus == i || (menuFocus < 0 && !dragging && hover(edge, row, end - edge, menuRow)))
            scene.box(edge + 6, row, end - edge - 6, menuRow - 1, p.tint, 6);
        if (menuFocus == i) scene.box(edge + 6, row + 8, 3, 20, p.link, 1.5f);
        if (menuSelected == i) scene.icon(edge + 14, row + 10, CUI_ICON_CHECK, p.link, 15);
        float room = end - 11 - (edge + start);
        if (!menuTokens.empty() && !menuTokens[i].empty()) {
            auto token = fit(menuTokens[i], room * .48f, 12);
            auto size  = textWidth(token, 12) + 2;
            scene.endText(end - 11 - size, end - 11, row + 10, token, p.muted, 12);
            room -= size + 18;
        }
        scene.text(edge + start, row + 9, room, fit(menuItems[i], room, 14), p.text, 14);
        hit(edge + 6, row, end - edge - 6, menuRow, [this, i] { chooseMenu(i); });
    }
    inBody = false;
    scene.clip();
    scrollbar(edge + width, first, first + height, menuScroll, menuLimit);
}

void App::prompt(string title, string value, string label, Action apply, Strings items,
                 bool password) {
    clearVersion();
    transition = SDL_GetTicks();
    previewPattern.clear();
    manualPath = -1;
    installPrompt.reset();
    modal      = std::move(title);
    field.reset(std::move(value), true, password);
    choices    = std::move(items);
    submitText = std::move(label);
    submit     = std::move(apply);
    editKey.clear();
    rejectedValue.clear();
    editWarning.reset();
    inputFamily.clear();
    inputHint = {};
    inputDetail.clear();
    inputError = {};
    focus = -1;
    field.focus(window, true);
    dirty = true;
}

// Keep the default, range and each source together when a translation needs a second line.
// Resolve these on display because the model or an external configuration can change while open.
App::ReferenceFacts App::referenceFacts() {
    const auto& key    = referenceKey;
    const auto& option = catalog.options.at(key);
    const auto& draft  = draftLaunch();
    const auto base    = optionBase(option, draft.values);
    const bool numeric = option.numeric() != Option::Numeric::Text;
    ReferenceFacts facts;
    auto append = [](Strings& rows, const string& part, float width = 684) {
        if (part.empty()) return;
        if (!rows.empty()) {
            auto combined = rows.back() + "   ·   " + part;
            if (textWidth(combined, 13, true) <= width) {
                rows.back() = std::move(combined);
                return;
            }
        }
        rows.push_back(part);
    };
    facts.defaults.push_back("--" + key);
    if (referenceOriginal) append(facts.defaults, t("Оригинал на английском"));
    append(facts.defaults, t("По умолчанию") + "   " + optionText(option, base, formats));
    if (numeric) append(facts.defaults, optionLimits(option, formats, {}, true));

    // Only show typed scalars and known choices. Never echo paths, free text or credentials.
    auto source = [&](string label, const string& value) {
        if (!secret(key) && (option.choiceTitles.contains(value) ||
                             (numeric && value.size() <= 32 && draft.validNumber(option, value))))
            label += "   " + optionText(option, value, formats);
        append(facts.sources, label, 660);
    };
    if (previewFailed)
        append(facts.sources, t("Проверьте файл настроек"), 660);
    else if (preview.inherited.contains(key))
        source(t("Из файла настроек"), preview.inherited.at(key));
    else if (preview.sources.contains(key))
        source(t("Из файла настроек"), get(draft.values, key));
    if (auto entry = state.draft.values.find(key); entry != state.draft.values.end()) {
        const auto pinned = !previewFailed && preview.pinned(option, entry->second,
                                                             get(preview.inherited, key, base));
        const auto edits  = state.changes(catalog);
        const bool changed =
            std::find(edits.keys.begin(), edits.keys.end(), key) != edits.keys.end();
        source(t(pinned    ? "Закреплено"
                 : changed ? "В черновике"
                           : "Задано в профиле"),
               entry->second);
    }
    return facts;
}

void App::layoutReference() {
    const auto& option = catalog.options.at(referenceKey);
    auto hint          = optionHint(option);
    if (!serverHelp.changedSyntax(referenceKey).empty())
        hint += "\n" + t("Встроенная справка описывает другую версию сервера.");
    referenceHint = wrapText(hint, 684, 15, false);
    referenceModes.clear();
    if (!referenceOriginal && referenceKey == "device-profile") layoutModes();
    referenceLines =
        wrapText(referenceOriginal ? option.help : option.details.at(language), 684, 14, false);
    scroll = destination = 0;
}

void App::openReference(const string& key) {
    referenceKey      = key;
    referenceOriginal = false;
    openSheet(Sheet::Reference);
    layoutReference();
}

void App::openSheet(Sheet next) {
    if (sheet == Sheet::None) pageScroll = scroll;
    if (sheet == Sheet::Reset && next != Sheet::Reset) resetReview = {};
    if (sheet == Sheet::Import && next != Sheet::Import) importReview.reset();
    if (sheet == Sheet::Profiles) {
        SDL_StopTextInput(window);
        field.reset();
        matches.clear();
    }
    if (next == Sheet::Reference) {
        if (!modal.empty()) field.focus(window, false);
    } else if (sheet == Sheet::Reference) {
        referenceKey.clear();
        referenceHint.clear();
        referenceLines.clear();
        referenceModes.clear();
        if (!modal.empty()) field.focus(window, true);
    }
    sheet = next;
    if (sheet == Sheet::Profiles) {
        field.reset();
        editKey.clear();
        filterProfiles();
        field.focus(window, true);
    }
    focus = pressed = -1;
    clearVersion();
    menuItems.clear();
    scroll = destination = next == Sheet::None ? pageScroll : 0;
    dragging             = false;
    transition           = SDL_GetTicks();
    dirty                = true;
}

void App::clearVersion() {
    if (selectedVersion) selectedVersion->release();
    selectedVersion = nullptr;
}

void App::dragVersion(float x) {
    if (std::abs(x - versionPressX) >= 2) selectOnRelease = false;
    if (!selectOnRelease) selectedVersion->drag(x);
}

void App::scrollbar(float edge) {
    if (menuItems.empty()) scrollbar(edge, top, bottom, scroll, max_scroll);
}

void App::scrollbar(float edge, float first, float last, float position, float limit) {
    thumbX = edge;
    trackTop    = first;
    trackBottom = last;
    if (limit <= 0) return;
    auto track  = last - first;
    thumbHeight = std::max(40.f, track * track / (limit + track));
    thumbTop    = first + (track - thumbHeight) * position / limit;
    bool over   = dragging || hover(edge - 18, first, 18, track);
    scene.box(edge - (over ? 12 : 9), thumbTop, over ? 8 : 4, thumbHeight,
              mix(p.panel, p.muted, over ? 82 : 50), 4);
}

void App::dragScroll() {
    float limit  = menuItems.empty() ? max_scroll : menuLimit;
    float travel = std::max(1.f, trackBottom - trackTop - thumbHeight);
    auto next    = std::clamp((my - thumbOffset - trackTop) / travel, 0.f, 1.f) * limit;
    if (menuItems.empty())
        scroll = destination = next;
    else
        menuScroll = menuDestination = next;
}

void App::panel() {
    const bool prefs  = sheet == Sheet::Settings;
    const bool reference = sheet == Sheet::Reference;
    const bool reset     = sheet == Sheet::Reset;
    const bool importing = sheet == Sheet::Import;
    const auto notes     = reset ? resetNotes() : importing ? importNotes() : Strings{};
    const float width    = prefs ? 558 : importing ? 892 : 742;
    // At 660 px keep the last switch above the footer, including with a tray.
    // Reduce only whitespace: 4 units outside, 5 in the header/footer and
    // 11 in the body (three separators and five gaps). Smaller viewports scroll.
    float full = prefs ? 535 + (tray ? 65 : 0) : 570;
    ReferenceFacts facts;
    if (reference) {
        facts      = referenceFacts();
        float body = 36 + facts.height() + 22 * referenceHint.size();
        for (const auto& mode : referenceModes) body += mode.height();
        for (const auto& line : referenceLines) body += line.empty() ? 12 : 21;
        full = std::min(570.f, body);
    }
    if (reset) full = std::min(570.f, 52.f * resetReview.keys.size());
    const float trim   = prefs ? std::clamp(std::ceil((full + 180 - h) / 20), 0.f, 6.f) : 0;
    const bool tabs    = importing && importReview->before && importReview->after;
    if (importing) {
        // Keep the tabs still when switching views. Size for launch changes
        // and allow the complete assignment list to scroll independently.
        const auto rows =
            std::max(importReview->changes.count(), std::min<size_t>(6, importReview->rows()));
        full = 26.f + 65 * std::clamp<size_t>(rows, 2, 8);
    }
    const float header  = importing ? (tabs ? 137 : 88) + 19 * notes.size()
                          : reset   ? 98 + 19 * notes.size()
                                    : 64 - 2 * trim;
    const float footer  = 68 - 3 * trim;
    const float content = full - 11 * trim;
    const float height  = std::min(h - 48 + 4 * trim, header + content + footer);
    float x = std::round((w - width) / 2), pos = std::round((h - height) / 2);
    targets.clear();
    for (auto& item : scene.items) item.color = mix(item.color, 0x06090d, dark() ? 48 : 25);
    raised(x, pos, width, height, p.panel, 14);
    left   = x + 26;
    right  = x + width - 26;
    top    = pos + header;
    bottom = pos + height - footer;
    const float titleY = pos + (reset || importing ? 32 : header / 2);
    scene.text(left, titleY - 11, width - 104,
               reset
                   ? t(resetReview.section.empty() ? "Сбросить все параметры?" : "Сбросить раздел?")
               : importing ? t("Импорт профиля")
               : prefs     ? t("Настройки")
               : reference ? catalog.options.at(referenceKey).titles.at(language)
                           : "Apache License 2.0",
               p.text, 20, true);
    auto closePanel = [this] { openSheet(Sheet::None); };
    if (reset) {
        const auto scope   = resetReview.section.empty() ? profileTitle(resetReview.profile)
                                                         : t(resetReview.section);
        const auto outside = resetReview.hidden.empty()
                                 ? ""
                                 : t("Вне поиска") + " · " + number(resetReview.hidden.size());
        const auto space   = right - left - textWidth(outside, 13, true) - 24;
        scene.text(left, pos + 54, space, fit(scope, space - 4, 15, true), p.text, 15, true);
        scene.endText(left, right, pos + 55, outside, p.link, 13, true);
    }
    if (!notes.empty()) {
        float noteY = top - 19 * notes.size() - (reset ? 0 : 6);
        for (const auto& line : notes) {
            scene.text(left, noteY, right - left, line,
                       importing && (!tabs || importReview->changed) ? p.warning : p.muted, 13);
            noteY += 19;
        }
    }
    const float closeY = titleY - 18;
    if (hover(right - 25, closeY, 36, 36)) scene.box(right - 25, closeY, 36, 36, p.tint, 6);
    scene.icon(right - 16, closeY + 9, CUI_ICON_X, p.muted, 18);
    hit(right - 25, closeY, 36, 36, closePanel, "close-panel");
    if (importing) importHeader(pos);
    inBody = true;
    scene.clip(top, bottom);
    if (prefs) {
        const float limit = std::max(0.f, content - (bottom - top));
        scroll            = std::min(scroll, limit);
        destination       = std::min(destination, limit);
    }
    y = top - scroll;
    if (reset)
        resetList();
    else if (importing)
        compareProfile(importReview->changes, &*importReview);
    else if (prefs)
        settings(trim);
    else {
        if (reference) {
            for (const auto& line : referenceHint) {
                if (visible(21)) scene.text(left, y, right - left, line, p.text, 15);
                y += 22;
            }
            y += 14;
            for (const auto& fact : facts.defaults) {
                if (visible(20)) scene.text(left, y, right - left, fact, p.link, 13, true);
                y += 20;
            }
            if (!facts.sources.empty()) {
                const float block = 10 + 20 * facts.sources.size();
                if (visible(block + 4)) {
                    scene.box(left, y + 2, right - left, block, p.edited, 6);
                    scene.box(left, y + 6, 3, block - 8, previewFailed ? p.warning : p.accent, 2);
                    float line = y + 7;
                    for (const auto& source : facts.sources) {
                        scene.text(left + 12, line, right - left - 24, source, p.text, 13, true);
                        line += 20;
                    }
                }
                y += block + 4;
            }
            y += 6;
            for (const auto& mode : referenceModes) {
                if (visible(mode.height())) {
                    scene.text(left, y + 6, 212, mode.title, p.text, 14, true);
                    scene.text(left, y + 26, 212, mode.key, p.muted, 13);
                    float lineY = y + 6;
                    for (const auto& line : mode.lines) {
                        scene.text(left + 224, lineY, right - left - 224, line, p.text, 14);
                        lineY += 20;
                    }
                    scene.box(left, y + mode.height() - 3, right - left, 1, p.back);
                }
                y += mode.height();
            }
            if (!referenceModes.empty()) y += 8;
        }
        for (auto& line : reference ? referenceLines : catalog.license) {
            if (visible(20))
                scene.text(left, y, right - left, line, reference ? p.muted : p.text, 14);
            y += line.empty() ? 12 : 21;
        }
    }
    inBody = false;
    scene.clip();
    max_scroll = std::max(0.f, y + scroll - bottom);
    scrollbar(x + width - 2);
    const float fy = pos + height - std::round(footer / 2) - 17;
    if (reset || importing) {
        const auto label  = importing ? t("Заменить черновик")
                                      : t("Сбросить") + " · " + number(resetReview.keys.size());
        const auto cancel = t("Отмена");
        const auto span   = std::max(124.f, std::ceil(textWidth(label, 13, true)) + 36);
        const auto other  = std::max(104.f, std::ceil(textWidth(cancel, 13, true)) + 36);
        button(right - span - other - 10, fy, other, cancel, closePanel);
        targets.back().id = importing ? "cancel-import" : "cancel-reset";
        if (importing)
            scene.text(left, fy + 9, right - left - span - other - 30,
                       t("Изменится только черновик."), p.muted, 13);
        button(
            right - span, fy, span, label,
            [this, importing] {
                if (importing)
                    applyImport();
                else
                    applyReset();
            },
            true);
        targets.back().id = importing ? "confirm-import" : "confirm-reset";
        return;
    }
    if (prefs)
        glyphButton(
            right - 368, fy, 255, CUI_ICON_ROTATE_CCW, t("Вернуть тему и акцент ОС"),
            [this] {
                state.theme   = "system";
                state.neutral = false;
                theme();
                state.save();
            },
            false, true);
    else if (reference) {
        auto label = t(referenceOriginal ? "К описанию параметра" : "Оригинал на английском");
        button(
            left - 8, fy, textWidth(label, 13, true) + 16, label,
            [this] {
                referenceOriginal = !referenceOriginal;
                layoutReference();
            },
            false, true);
    } else
        glyphButton(
            left, fy, 242, CUI_ICON_EXTERNAL_LINK, t("Лицензия на GitHub"),
            [] { SDL_OpenURL("https://github.com/iamwavecut/ninfer-all/blob/master/LICENSE"); },
            false, true);
    button(right - 104, fy, 104, t("Готово"), closePanel, true);
}

namespace {
static constexpr struct {
    const char* token;
    const char* name;
} samplerSettings[] = {{"temp", "temperature"},
                       {"top_p", "top-p"},
                       {"top_k", "top-k"},
                       {"min_p", "min-p"},
                       {"presence", "presence-penalty"},
                       {"frequency", "frequency-penalty"}};

// A later occurrence of a key wins. If any occurrence is invalid, take the
// user to the first one that needs repair. Keep byte offsets in the original text.
struct SamplerValue {
    size_t begin = string::npos, end = string::npos;
    bool invalid = false;
};

SamplerValue samplerValue(const Option& option, const string& text, const string& key) {
    SamplerValue result;
    const auto prefix = key + "=";
    for (size_t start = 0; start < text.size();) {
        const auto first = text.find_first_not_of(" \t", start);
        if (first == string::npos) break;
        const auto next = text.find_first_of(",\n", first);
        if (text.compare(first, prefix.size(), prefix) == 0) {
            const auto end = text.find_last_not_of(" \t", next - 1) + 1;
            result         = {first + prefix.size(), end,
                              option.compoundError(text.substr(first, end - first)) != nullptr};
            if (result.invalid) return result;
        }
        if (next == string::npos) break;
        start = next + 1;
    }
    return result;
}
} // namespace

void App::samplerFields(float x, float y, float width) {
    const auto column = (width + 8) / 3;
    int index         = 0;
    for (const auto& setting : samplerSettings) {
        const auto& option = catalog.options.at(setting.name);
        const auto& label  = option.titles.at(language);
        const string key   = setting.token;
        const auto left = x + index % 3 * column, top = y + index / 3 * 60, span = column - 8;
        const auto part       = samplerValue(catalog.options.at(editKey), field.text(), key);
        const bool present    = part.begin != string::npos;
        const auto range      = optionLimits(option, editFormats);
        const auto detail     = key + "   ·   " + (range.empty() ? t("Число") : range);
        const bool hoverField = hover(left, top, span, 52);
        scene.box(left, top, span, 52, hoverField ? p.tint : present ? p.edited : p.button, 6);
        const int size = textWidth(label, 13, true) > span - 19 ? 12 : 13;
        scene.text(left + 10, top + 8, span - 18, fit(label, span - 19, size, true), p.text, size,
                   true);
        scene.text(left + 10, top + 28, span - 35, detail, part.invalid ? p.warning : p.muted, 12);
        const auto glyph = part.invalid ? CUI_ICON_CIRCLE_ALERT
                           : present    ? CUI_ICON_CHECK
                                        : CUI_ICON_PLUS;
        scene.icon(left + span - 24, top + 28, glyph, part.invalid ? p.warning : p.link, 14);
        hit(
            left, top, span, 52,
            [this, key] {
                field.cancelComposition(window);
                const auto& text = field.text();
                const auto value = samplerValue(catalog.options.at(editKey), text, key);
                if (value.begin == string::npos) {
                    const auto end   = text.find_last_not_of(" \t");
                    const bool comma = end != string::npos && text[end] != ',' && text[end] != '\n';
                    field.selectBytes(text.size(), text.size());
                    field.replace((comma ? "," : "") + key + "=");
                } else {
                    field.selectBytes(value.begin, value.end);
                }
                focus = -1;
                field.focus(window, true);
            },
            "sampler-" + key);
        ++index;
    }
}

void App::dialog(const Display* display) {
    targets.clear();
    float width = std::min(630.f, w - 70), x = (w - width) / 2;
    const int columns = choices.size() > 24 || (inputError && choices.size() == 4) ? 4 : 3;
    int rows          = (int(choices.size()) + columns - 1) / columns;
    if (!previewPattern.empty()) rows += 2;
    const bool sampler = editKey == "post-thinking-sampler";
    const bool folder = installPrompt || movePrompt();
    const float baseHeight =
        (manualPath >= 0 || !previewPattern.empty() ? 210.f : 180.f) + (folder ? 155.f : 0.f);
    const float space      = width - 48;
    string limits, detail = inputDetail;
    if (!editKey.empty()) {
        const auto& opt = catalog.options.at(editKey);
        limits          = secret(editKey) ? "" : optionLimits(opt, editFormats, choices);
        const auto base = optionText(opt, optionBase(opt, draftSettings()), editFormats);
        detail          = secret(editKey) ? "--" + editKey : t("По умолчанию") + " · " + base;
        if (opt.numeric() == Option::Numeric::Real)
            detail += "     " + t("Пример") + " " +
                      editFormats.display(opt, editKey.starts_with("rope-") ? "1.5" : "0.75");
    }
    const float limitWidth = textWidth(limits, 13, true) + 4;
    const bool stacked = !limits.empty() && textWidth(detail, 13, true) + 20 + limitWidth > space;
    const float hintHeight = editKey.empty() && !inputHint ? 0 : stacked ? 99 : 78;
    const float ordinary   = baseHeight + rows * 39 + hintHeight;
    const bool shortcuts   = sampler && ordinary + 148 <= h;
    float height = std::min(ordinary + (shortcuts ? 124 : 0), h - 24), pos = (h - height) / 2;
    auto elapsed = SDL_GetTicks() - transition;
    if (elapsed < 160 && system.motion) {
        pos += 12 * std::pow(1 - elapsed / 160.f, 3);
        animating = true;
    }
    for (auto& item : scene.items) item.color = mix(item.color, 0x040608, dark() ? 46 : 24);
    raised(x, pos, width, height, p.panel, 12);
    auto title = editKey.empty() ? t(modal) : catalog.options.at(editKey).titles.at(language);
    if (!inputFamily.empty()) title += "   ·   " + componentTitle(inputFamily);
    auto titleWidth = width - 48;
    if (!editKey.empty() && !secret(editKey)) {
        const auto flag      = "--" + editKey;
        const auto remaining = titleWidth - textWidth(flag, 12) - 16;
        if (remaining >= textWidth(title, 18, true)) {
            titleWidth = remaining;
            scene.endText(x + 24 + remaining, x + width - 24, pos + 27, flag, p.muted, 12);
        }
    }
    const auto size = !editKey.empty() && textWidth(title, 20, true) > titleWidth ? 18 : 20;
    scene.text(x + 24, pos + 21, titleWidth, title, p.text, size, true);
    float lineY = pos + 60;
    // SDL can deliver a text change and Enter before another frame is drawn.
    // Use the current value for both the visual state and the action.
    auto optionError = [this]() -> string {
        if (editKey.empty()) return inputError ? inputError() : string{};
        if (editWarning && field.text() == rejectedValue) return listenMessage(*editWarning);
        if (field.text().empty()) return {};
        const auto& opt  = catalog.options.at(editKey);
        const auto& info = modelInfo();
        const auto value = editFormats.argument(opt, field.text());
        if (serverHelp.listed(editKey) && !serverHelp.listed(editKey, value))
            return t(
                "В справке сервера нет этого режима. Измените значение или сбросьте параметр.");
        if (opt.fixedChoices() || opt.binary()) {
            auto values = opt.modes();
            if (std::find(values.begin(), values.end(), value) == values.end())
                return t("Выберите одно из доступных значений.");
        }
        if (!info.accepts(editKey, value)) return t("Параметр несовместим с моделью.");
        if (opt.numeric() != Option::Numeric::Text && !draftLaunch().validNumber(opt, value, &info))
            return t("Проверьте число и допустимые пределы.");
        if (const auto* problem = opt.compoundError(value)) {
            if (editKey == "post-thinking-sampler") {
                for (const auto& setting : samplerSettings) {
                    if (!samplerValue(opt, value, setting.token).invalid) continue;
                    const auto& spec = catalog.options.at(setting.name);
                    auto range       = optionLimits(spec, editFormats);
                    if (!range.empty()) range = "   ·   " + range;
                    return spec.titles.at(language) + "   ·   " +
                           t(spec.name == "top-k" ? "Целое число" : "Число") + range;
                }
            }
            return t(problem);
        }
        if (editKey == "control-vector-layer-range" && vectorLayers(value).empty())
            return t(
                "Введите два номера через пробел. Первый слой от 1, последний не меньше первого.");
        if (editKey == "host" && listener({{"host", value}}).empty())
            return listenMessage(ListenError::InvalidHost);
        if (editKey == "port" || editKey == "stats-port") {
            auto direct     = state.draft.values;
            direct[editKey] = value;
            if (conflictingPorts(direct)) return listenMessage(ListenError::SamePort);
        }
        return {};
    };
    const auto errorText = optionError();
    if (hintHeight) {
        const auto detailWidth = stacked || limits.empty() ? space : space - limitWidth - 16;
        scene.text(x + 24, lineY, detailWidth, fit(detail, detailWidth, 13, true), p.link, 13,
                   true);
        if (stacked)
            scene.text(x + 24, lineY + 21, space, limits, p.link, 13, true);
        else if (!limits.empty())
            scene.endText(x + width - 24 - limitWidth, x + width - 24, lineY, limits, p.link, 13,
                          true);
        auto hint =
            secret(editKey)
                ? t("Только для этого сеанса. Введите напрямую или вставьте текст. IME отключён.")
            : !errorText.empty() ? errorText
            : inputHint          ? inputHint()
                                 : optionHint(catalog.options.at(editKey));
        auto lines = wrapText(hint, space, 13, false, 3);
        for (size_t i = 0; i < std::min<size_t>(2, lines.size()); ++i) {
            if (i == 1 && lines.size() > 2) lines[i] = fit(lines[i] + "…", space, 13);
            scene.text(x + 24, lineY + (stacked ? 44 : 23) + i * 19, space, lines[i],
                       !errorText.empty() ? p.warning : p.muted, 13);
        }
        lineY += hintHeight;
    }
    if (folder) {
        auto detail = installPrompt
                          ? installPrompt->tag + "   ·   " + installPrompt->platform +
                                "   ·   " + installPrompt->cuda + "   ·   " + amount(installPrompt->bytes)
                          : version + "   ·   " + utf8(state.server);
        scene.text(x + 24, lineY - 5, space, fit(detail, space, 13, true), p.link, 13, true);
        scene.text(x + 24, lineY + 27, space,
                   t(installPrompt ? "Папка сервера" : "Новая папка сервера"), p.text, 13, true);
        lineY += 51;
        showDestination(x + 24, lineY + (manualPath >= 0 ? 91 : 61), space);
    }
    const bool browse = folder && manualPath < 0;
    const auto iw     = width - 48 - (browse ? 117 : 0);
    if (manualPath >= 0) {
        const bool directory = folder || manualPath == 1 || manualPath == 7;
        auto message = t(directory ? "Выбор папки недоступен. Введите полный путь к папке."
                                   : "Выбор файла недоступен. Введите полный путь к файлу.");
        scene.text(x + 24, lineY + 51, iw, fit(message, iw, 13), p.muted, 13);
    }
    scene.box(x + 24, lineY, iw, 40, p.well, 7);
    field.draw(scene, p, window, display, x + 35, lineY + 10, iw - 22, 14, focus < 0);
    hit(x + 24, lineY, iw, 40, [this] { focus = -1; }, "text-input");
    if (shortcuts) samplerFields(x + 24, lineY + 52, iw);
    if (!previewPattern.empty()) {
        auto url = routeUrl(previewPattern, field.text());
        if (url.empty())
            scene.text(x + 24, lineY + 57, iw, t("Введите корректный ID"), p.warning, 14);
        else {
            for (int i = 0; i < 4 && !url.empty(); i++) {
                auto count = std::min<size_t>(url.size(), 100);
                while (count > 1 && textWidth(url.substr(0, count), 13) > iw - 4) --count;
                auto line = i == 3 ? fit(url, iw - 4, 13) : url.substr(0, count);
                scene.text(x + 24, lineY + 53 + i * 19, iw, line, p.link, 13);
                url.erase(0, count);
            }
        }
    }
    if (browse) button(x + width - 130, lineY + 3, 105, t("Обзор…"), [this] { choose(4); });
    int i = 0;
    for (auto& c : choices) {
        auto bw  = (width - 40 - columns * 8) / columns;
        float cy = lineY + 52 + (i / columns) * 39;
        if (cy > pos + height - 100) break;
        auto label = c, raw = c;
        if (!editKey.empty()) {
            const auto& opt = catalog.options.at(editKey);
            label           = optionText(opt, c, editFormats);
            raw             = editFormats.display(opt, c, true);
        }
        button(
            x + 24 + (i % columns) * (bw + 8), cy, bw, label,
            [this, raw] { field.reset(raw, true, secret(editKey)); }, field.text() == raw);
        i++;
    }
    auto dismiss = [this] { dismissEntry(); };
    if (!editKey.empty() && (!secret(editKey) || state.draft.values.contains(editKey)))
        button(
            x + 20, pos + height - 56, secret(editKey) ? 205 : 124,
            t(secret(editKey) ? "Убрать из профиля" : "Сбросить"),
            [this, dismiss] {
                state.resetOptions({editKey});
                dismiss();
            },
            false, true);
    if (!editKey.empty() && !secret(editKey) && !catalog.options.at(editKey).help.empty())
        button(
            x + 152, pos + height - 56, 153, t("Документация"), [this] { openReference(editKey); },
            false, true);
    string actionText = t(submitText);
    if (manualPath == 1 && verifying) actionText = t("Проверка…");
    if (installPrompt && destinationReady() && destinationInfo.disk &&
        destinationInfo.disk->download)
        actionText = t(version.empty() ? "Скачать и установить" : "Загрузить обновление");
    const auto actionWidth = folder ? std::max(176.f, textWidth(actionText, 13, true) + 32) : 176.f;
    const auto actionX = x + width - 24 - actionWidth;
    button(actionX - 108, pos + height - 56, 100, t("Отмена"), dismiss);
    auto allowed = [this] {
        if (manualPath == 1 && verifying) return false;
        if (installPrompt || movePrompt())
            return destinationReady() && destinationInfo.disk && destinationInfo.issue.empty();
        if (!editKey.empty() && field.text().empty()) {
            const auto& option = catalog.options.at(editKey);
            if (option.numeric() != Option::Numeric::Text && !option.modes().empty())
                return false; // Removing the option has its own Reset action.
        }
        if (secret(editKey) &&
            (field.text().empty() || field.text().find_first_of("\r\n") != string::npos))
            return false;
        return previewPattern.empty() || !routeUrl(previewPattern, field.text()).empty();
    };
    auto apply = [this, dismiss, allowed, optionError] {
        if (modal.empty() || !allowed() || !optionError().empty()) return;
        if (manualPath >= 0 && manualPath != 4 && manualPath != 5) {
            const auto kind  = manualPath;
            const auto value = field.text();
            auto file        = path(value);
            const auto error = t("Проверьте доступ к файлу и папке");
            require(file.is_absolute() && value.find_first_of("\r\n") == string::npos, error);
            if (kind == 3) {
                require(file.has_filename() && fs::is_directory(file.parent_path()), error);
                if (fs::exists(file)) {
                    require(fs::is_regular_file(file), error);
                    if (!confirm(t("Заменить существующий файл?"), value, t("Заменить"))) return;
                }
            } else {
                require(kind == 1 || kind == 7 ? fs::is_directory(file) : fs::is_regular_file(file),
                        error);
            }
            // A component opens its own editor, which must keep text input.
            if (kind >= 10) dismiss();
            chosen(kind, value);
            if (kind < 10 && kind != 1) dismiss();
            return;
        }
        Action action = submit;
        action();
        dismiss();
    };
    if (!allowed() || !errorText.empty()) {
        scene.text(actionX + 16, pos + height - 47, actionWidth - 24, actionText, p.muted, 13,
                   true);
        hit(actionX, pos + height - 56, actionWidth, 34, apply);
        return;
    }
    button(actionX, pos + height - 56, actionWidth, actionText, apply, true);
}

void App::dismissEntry() {
    if (verifying && verifying->source == VersionSource::Manual) verifying->cancel.request_stop();
    installPrompt.reset();
    manualPath = -1;
    modal.clear();
    field.reset();
    editKey.clear();
    SDL_StopTextInput(window);
    focus = -1;
}

void App::event(const SDL_Event& e) {
    if (closingProcess) {
        if (e.type == fileEvent) SDL_free(e.user.data1);
        if (e.type == SDL_EVENT_WINDOW_EXPOSED || e.type == SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED)
            dirty = true;
        return;
    }
    auto invoke = [this](int i) {
        if (i < 0 || i >= int(targets.size())) return;
        auto fn = targets[i].click;
        const bool fromPage = menuItems.empty();
        fn();
        if (fromPage && !menuItems.empty() && i < int(targets.size())) {
            menuSource = targets[i].id;
            menuGap    = menuY - targets[i].y;
        }
        dirty = true;
    };
    dirty = true;
    const bool searching = sheet == Sheet::Profiles && modal.empty();
    const bool editing   = (!modal.empty() && sheet != Sheet::Reference) || searching;
    const bool typing    = editing && focus < 0;
    if (e.type == fileEvent) {
        std::unique_ptr<char, decltype(&SDL_free)> picked(static_cast<char*>(e.user.data1),
                                                          SDL_free);
        const int kind = e.user.code;
        if (picked)
            chosen(kind, picked.get());
        else if (kind == 4 || kind == 5) {
            // Browse is part of the existing installation or move dialog.
            if (!modal.empty() && editKey.empty()) {
                manualPath = kind;
                focus      = -1;
            }
        } else if (modal.empty()) {
            const char* title = kind == 0   ? "Файл модели"
                                : kind == 1 ? "Папка сервера"
                                : kind == 2 ? "Импорт профиля"
                                : kind == 3 ? "Экспорт профиля"
                                : kind == 7 ? "Рабочая папка"
                                : kind == 8 ? "Файлы настроек"
                                            : "Локальный файл";
            prompt(title, {},
                   kind == 0   ? "Выбрать модель"
                   : kind == 8 ? "Добавить файл"
                               : "Продолжить",
                   {});
            manualPath = kind;
        }
    } else if (e.type == SDL_EVENT_QUIT || e.type == SDL_EVENT_WINDOW_CLOSE_REQUESTED)
        close(e.type == SDL_EVENT_QUIT);
    else if (e.type == SDL_EVENT_LOCALE_CHANGED)
        refreshLocale();
    else if (e.type == SDL_EVENT_SYSTEM_THEME_CHANGED) {
        refreshAppearance(true);
    } else if (e.type == SDL_EVENT_MOUSE_MOTION || e.type == SDL_EVENT_MOUSE_BUTTON_DOWN) {
        float factor = SDL_GetWindowPixelDensity(window) / windowScale(window);
        mx           = (e.type == SDL_EVENT_MOUSE_MOTION ? e.motion.x : e.button.x) * factor;
        my           = (e.type == SDL_EVENT_MOUSE_MOTION ? e.motion.y : e.button.y) * factor;
        if (selectedVersion && selectedVersion->dragging() && e.type == SDL_EVENT_MOUSE_MOTION) {
            dragVersion(mx);
            return;
        }
        if (field.dragging() && e.type == SDL_EVENT_MOUSE_MOTION) {
            field.drag(mx);
            return;
        }
        if (dragging && e.type == SDL_EVENT_MOUSE_MOTION) return dragScroll();
        if (e.type == SDL_EVENT_MOUSE_MOTION && (e.motion.xrel || e.motion.yrel)) menuFocus = -1;
        if (e.type == SDL_EVENT_MOUSE_BUTTON_DOWN && e.button.button == SDL_BUTTON_LEFT) {
            if (field.composing()) {
                field.cancelComposition(window);
                pressed = -1;
                return;
            }
            const bool popupOpen = !menuItems.empty();
            auto limit           = popupOpen ? menuLimit : max_scroll;
            auto position        = popupOpen ? menuScroll : scroll;
            if (popupOpen) menuDestination = menuScroll;
            if ((modal.empty() || sheet == Sheet::Reference || popupOpen) && limit > 0 &&
                mx >= thumbX - 18 && mx <= thumbX && my >= trackTop && my < trackBottom) {
                pressed = focus = menuFocus = -1;
                if (my >= thumbTop && my < thumbTop + thumbHeight) {
                    dragging    = true;
                    thumbOffset = my - thumbTop;
                    if (!popupOpen) destination = scroll;
                } else {
                    auto distance = std::max(1.f, trackBottom - trackTop - 36);
                    scrollTo(position + (my < thumbTop ? -distance : distance));
                }
                return;
            }
            focus = pressed = -1;
            const int target = hoverTarget();
            TextField* row   = target >= 0 ? targets[target].selectable : nullptr;
            const bool extend =
                row && row == selectedVersion && (SDL_GetModState() & SDL_KMOD_SHIFT);
            clearVersion();
            if (row) {
                selectedVersion = row;
                versionPressX   = mx;
                selectOnRelease = !extend;
                row->press(mx, 1, extend);
                return;
            }
            if (editing && target >= 0 && targets[target].id == "text-input")
                field.press(mx, e.button.clicks, SDL_GetModState() & SDL_KMOD_SHIFT);
            else
                pressed = target;
        }
    } else if (e.type == SDL_EVENT_MOUSE_BUTTON_UP && e.button.button == SDL_BUTTON_LEFT) {
        float factor = SDL_GetWindowPixelDensity(window) / windowScale(window);
        mx           = e.button.x * factor;
        my           = e.button.y * factor;
        if (selectedVersion && selectedVersion->dragging()) {
            dragVersion(mx);
            selectedVersion->release();
            if (selectOnRelease) {
                const int target = hoverTarget();
                if (target >= 0 && targets[target].selectable == selectedVersion)
                    selectedVersion->selectAll();
                else
                    clearVersion();
            }
            return;
        }
        if (field.dragging()) {
            field.release();
            return;
        }
        if (dragging) {
            dragging = false;
            return dragScroll();
        }
        int i    = pressed;
        pressed  = -1;
        if (i >= 0 && i < int(targets.size())) {
            const auto& b = targets[i];
            if (b.option ? hoverTarget() == i : hover(b.x, b.y, b.w, b.h)) invoke(i);
        }
    } else if (e.type == SDL_EVENT_WINDOW_FOCUS_LOST) {
        field.release();
        if (selectedVersion) selectedVersion->release();
        field.cancelComposition(window);
        dragging = false;
        pressed  = -1;
    } else if (e.type == SDL_EVENT_MOUSE_WHEEL && (modal.empty() || sheet == Sheet::Reference)) {
        pressed = -1;
        if (dragging || e.wheel.y == 0 || (!menuItems.empty() && menuLimit <= 0)) return;
        // SDL already supplies the direction chosen in OS settings.
#ifdef __APPLE__
        float step = 16.f;
#else
        float step = 43.f;
#endif
        scrollTo((menuItems.empty() ? destination : menuDestination) - e.wheel.y * step);
        focus = -1;
    } else if (e.type == SDL_EVENT_TEXT_EDITING && typing && SDL_TextInputActive(window)) {
        field.compose(e.edit);
    } else if (e.type == SDL_EVENT_TEXT_INPUT && typing && SDL_TextInputActive(window) &&
               e.text.text && *e.text.text) {
        field.replace(e.text.text);
        focus = -1;
        if (searching) filterProfiles();
    } else if (e.type == SDL_EVENT_DROP_FILE && e.drop.data && sheet != Sheet::Reset &&
               sheet != Sheet::Import)
        chosen(0, e.drop.data);
    else if (e.type == SDL_EVENT_KEY_DOWN) {
        if (!menuItems.empty()) return menuKey(e.key);
        auto key = e.key.key;
        bool mod = e.key.mod & (SDL_KMOD_CTRL | SDL_KMOD_GUI);
        if (searching && (key == SDLK_RETURN || key == SDLK_KP_ENTER) && e.key.repeat) return;
        if (editing && field.composing()) {
            if (key == SDLK_ESCAPE) field.cancelComposition(window);
            return;
        }
        const bool listEdge =
            searching && field.text().empty() && (key == SDLK_HOME || key == SDLK_END);
        if (typing && !listEdge) {
            const auto before = searching ? field.text() : string{};
            if (field.key(e.key)) {
                if (searching && before != field.text()) filterProfiles();
                focus = -1;
                return;
            }
        }
        if (searching && profileKey(key)) return;
        if (selectedVersion) {
            if (key == SDLK_ESCAPE) {
                clearVersion();
                focus = -1;
                return;
            }
            if (key == SDLK_TAB) {
                // A pointer selection has no keyboard focus indicator. Resume
                // traversal at the selected row even if the layout changed.
                focus = -1;
                for (int i = 0; i < int(targets.size()); ++i)
                    if (targets[i].selectable == selectedVersion) {
                        focus = i;
                        break;
                    }
                clearVersion();
            } else if (selectedVersion->key(e.key, true))
                return;
        }
        if (key == SDLK_ESCAPE) {
            if (sheet == Sheet::Reference) {
                openSheet(Sheet::None);
            } else if (!modal.empty()) {
                dismissEntry();
            } else if (sheet != Sheet::None) {
                openSheet(Sheet::None);
            } else if (page == 9) {
                nav(0);
            } else if (page == 8 && fromLibrary) {
                backToLibrary();
            } else {
                if (page == 4 && tab == Tab::GPU) reportLines.clear();
                query.clear();
                group.clear();
                scroll = destination = 0;
            }
            focus = -1;
        } else if (focus >= 0 && focus < int(targets.size()) && !targets[focus].modeGroup.empty() &&
                   (key == SDLK_LEFT || key == SDLK_RIGHT || key == SDLK_UP || key == SDLK_DOWN)) {
            const auto& group = targets[focus].modeGroup;
            int first = focus, last = focus;
            while (first > 0 && targets[first - 1].modeGroup == group) --first;
            while (last + 1 < int(targets.size()) && targets[last + 1].modeGroup == group) ++last;
            const bool backwards = key == SDLK_LEFT || key == SDLK_UP;
            focus                = backwards ? (focus == first ? last : focus - 1)
                                             : (focus == last ? first : focus + 1);
            invoke(focus);
        } else if (!targets.empty() && key == SDLK_TAB) {
            if (editing) {
                // -1 is the active editor. Skip popup backdrops and map the
                // text target back to -1 when cycling through the buttons.
                const bool backwards = e.key.mod & SDL_KMOD_SHIFT;
                const int end        = int(targets.size());
                int next             = focus;
                if (next < 0) {
                    auto fieldTarget =
                        std::find_if(targets.begin(), targets.end(),
                                     [](const Target& t) { return t.id == "text-input"; });
                    next = int(fieldTarget - targets.begin());
                }
                for (int i = 0; i < end; ++i) {
                    next = (next + (backwards ? end - 1 : 1)) % end;
                    if (targets[next].id == "text-input") {
                        focus = -1;
                        break;
                    }
                    if (!targets[next].id.empty()) {
                        focus = next;
                        break;
                    }
                }
                field.focus(window, focus < 0);
                return;
            }
            const int end        = int(targets.size());
            const bool backwards = e.key.mod & SDL_KMOD_SHIFT;
            for (int i = 0; i < end; ++i) {
                focus = backwards ? (focus <= 0 || focus >= end ? end - 1 : focus - 1)
                                  : (focus < 0 || focus + 1 >= end ? 0 : focus + 1);
                if (targets[focus].tabStop) break;
            }
        } else if (key == SDLK_RETURN || key == SDLK_KP_ENTER ||
                   (key == SDLK_SPACE && focus >= 0)) {
            if (e.key.repeat) return;
            if (typing && !modal.empty() && key == SDLK_RETURN && (e.key.mod & SDL_KMOD_SHIFT) &&
                !editKey.empty() && catalog.options.at(editKey).repeat()) {
                field.replace("\n");
            } else
                invoke(focus < 0 && !modal.empty() ? int(targets.size()) - 1 : focus);
        } else if (editing) {
            return;
        } else if (mod && key == SDLK_Z && !e.key.repeat && sheet == Sheet::None &&
                   (page == 0 || page == 1) && !(e.key.mod & SDL_KMOD_SHIFT)) {
            state.undoReset();
            focus = -1;
        } else if (mod && key == SDLK_S && sheet == Sheet::None)
            state.store(state.active);
        else if (key == SDLK_PAGEDOWN || key == SDLK_PAGEUP)
            scrollTo(destination + (key == SDLK_PAGEDOWN ? 1 : -1) * (bottom - top - 50));
        else if (key == SDLK_HOME || key == SDLK_END)
            scrollTo(key == SDLK_HOME ? 0 : max_scroll);
    }
}
} // namespace desktop
