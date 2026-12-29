#include "window.h"
#include <algorithm>
#include <cmath>
#include <memory>
#include <sstream>
#include <fstream>

namespace desktop {
namespace {
Ink mix(Ink a, Ink b, int amount) {
    Ink result = 0;
    for (int shift : {0, 8, 16})
        result |= ((((a >> shift) & 255) * (100 - amount) + ((b >> shift) & 255) * amount) / 100)
                  << shift;
    return result;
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
    if (!files || !files[0]) return;
    e.user.data1 = SDL_strdup(files[0]);
    if (!SDL_PushEvent(&e)) SDL_free(e.user.data1);
}
} // namespace

void Palette::apply(bool d, Appearance a) {
    back   = d ? 0x14171c : 0xf5f6f8;
    side   = d ? 0x191e25 : 0xeef2f7;
    panel  = d ? 0x23282f : 0xffffff;
    well   = d ? 0x171b20 : 0xeff2f5;
    raised = d ? 0x363d47 : 0xffffff;
    text   = d ? 0xf0f3f8 : 0x192331;
    muted  = d ? 0xb7bfca : 0x526170;
    edge   = d ? 0x11151c : 0xd9e0e9;
    if (a.contrast) {
        panel = back = side = well = d ? 0 : 0xffffff;
        muted = edge = text = d ? 0xffffff : 0;
    }
    accent = a.accent ? a.accent : 0x3584e4;
    const auto luma =
        ((accent >> 16) * 299 + ((accent >> 8) & 255) * 587 + (accent & 255) * 114) / 1000;
    onAccent = luma > 150 ? 0x101419 : 0xffffff;
    tint     = mix(panel, accent, d ? 17 : 10);
    link     = mix(accent, text, d ? 47 : 38);
    green    = d ? 0x52dca4 : 0x077454;
    warning  = d ? 0xffba57 : 0x994504;
}

App::App(SDL_Window* win, fs::path folder)
    : window(win), state(std::move(folder)), system(appearance(win)), locale(preferred_language()) {
    fileEvent = SDL_RegisterEvents(1);
    theme();
    newTray();
    auto cache = state.root / "catalog.txt";
    if (fs::is_regular_file(cache)) {
        std::ifstream input(cache);
        try {
            catalog.setModels(parse_catalog(string(std::istreambuf_iterator<char>(input), {})));
        } catch (const std::exception& e) { toast(e.what()); }
    }
    if (!state.server.empty()) {
        try {
            version = check_server(state.server);
        } catch (const std::exception& e) { toast(e.what()); }
    }
    if (state.hidden && tray) SDL_HideWindow(window);
}

App::~App() {
    job.cancel = true;
    if (task.valid()) {
        task.wait();
        if (!job.staging.empty()) {
            std::error_code ec;
            fs::remove_all(job.staging, ec);
        }
    }
    if (prepared) {
        std::error_code ec;
        fs::remove_all(prepared->stage, ec);
    }
    if (tray) SDL_DestroyTray(tray);
}

void App::theme() {
    static const Strings langs = {"ru", "en", "de", "es", "fr", "pt", "zh", "ja"};
    auto lang                  = state.language == "system" ? locale : state.language;
    auto it                    = std::find(langs.begin(), langs.end(), lang);
    language                   = it == langs.end() ? 1 : int(it - langs.begin());
    p.apply(dark(), system);
    title_theme(window, dark());
    dirty = true;
}

string App::t(const string& key) const {
    if (!language) return key;
    auto it = catalog.labels.find(key);
    if (it != catalog.labels.end()) return it->at(language - 1).get<string>();
    return key;
}

string App::number(uint64_t value) const {
    auto n           = std::to_string(value);
    string separator = language == 0 || language == 4                    ? " "
                       : language == 2 || language == 3 || language == 5 ? "."
                                                                         : ",";
    for (int i = int(n.size()) - 3; i > 0; i -= 3) n.insert(i, separator);
    return n;
}

void App::newTray() {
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
    tray = SDL_CreateTray(icon, "NInfer-all");
    SDL_DestroySurface(icon);
    if (!tray) return;
    auto menu = SDL_CreateTrayMenu(tray);
    if (!menu) {
        SDL_DestroyTray(tray);
        tray = nullptr;
        return;
    }
    auto add = [&](string text, SDL_TrayCallback cb) {
        auto entry = SDL_InsertTrayEntryAt(menu, -1, text.c_str(), SDL_TRAYENTRY_BUTTON);
        if (entry) SDL_SetTrayEntryCallback(entry, cb, this);
    };
    add("NInfer-all", [](void* self, SDL_TrayEntry*) { static_cast<App*>(self)->show(); });
    add(t("Выйти из приложения"), [](void* self, SDL_TrayEntry*) {
        SDL_Event event{};
        event.type = SDL_EVENT_QUIT;
        SDL_PushEvent(&event);
    });
}

void App::show() {
    SDL_ShowWindow(window);
    SDL_RestoreWindow(window);
    SDL_RaiseWindow(window);
    dirty = true;
}

void App::showError(const string& message) {
    SDL_ShowSimpleMessageBox(SDL_MESSAGEBOX_ERROR, "NInfer-all", message.c_str(), window);
    dirty = true;
}

void App::toast(string text) {
    notice    = std::move(text);
    noticeEnd = SDL_GetTicks() + 4500;
    dirty     = true;
}

bool App::confirm(const string& title, const string& question, const string& yes) {
    auto no                            = t("Отмена");
    SDL_MessageBoxButtonData buttons[] = {{SDL_MESSAGEBOX_BUTTON_ESCAPEKEY_DEFAULT, 0, no.c_str()},
                                          {0, 1, yes.c_str()}};
    SDL_MessageBoxData box{
        SDL_MESSAGEBOX_WARNING, window, title.c_str(), question.c_str(), 2, buttons, nullptr};
    int id = -1;
    return SDL_ShowMessageBox(&box, &id) && id == 1;
}

void App::close(bool exit) {
    if (!server.active() && !exit && tray && state.close == "tray") {
        SDL_HideWindow(window);
        return;
    }
    if (server.active() || (!exit && tray && state.close == "ask")) {
        auto cancel = t("Отмена"), hide = t("Свернуть в трей"),
             stop = t(server.active() ? "Остановить сервер и выйти" : "Выйти из приложения");
        SDL_MessageBoxButtonData buttons[] = {
            {SDL_MESSAGEBOX_BUTTON_ESCAPEKEY_DEFAULT, 0, cancel.c_str()},
            {0, 1, stop.c_str()},
            {0, 2, hide.c_str()}};
        string body = t("Сервер работает") + "\n" + server.name + "   " + endpoint(server.network) +
                      "\n" + t("Активные запросы прервутся.");
        if (!server.active()) body = t("Свернуть в трей") + "?";
        SDL_MessageBoxData box{SDL_MESSAGEBOX_WARNING, window,  "NInfer-all", body.c_str(),
                               tray ? 3 : 2,           buttons, nullptr};
        int id = -1;
        if (!SDL_ShowMessageBox(&box, &id) || id < 1) return;
        if (id == 2) {
            SDL_HideWindow(window);
            return;
        }
    }
    if (task.valid() &&
        !confirm("NInfer-all", t(installing ? "Отменить обновление" : "Отменить загрузку") + "?",
                 t("Выйти из приложения")))
        return;
    if (state.dirty() &&
        !confirm("NInfer-all", t("При выходе несохранённые правки будут потеряны."),
                 t("Выйти из приложения")))
        return;
    if (calibrator.active()) {
        if (!confirm("NInfer-all", t("Остановить профилирование?"), t("Выйти из приложения")))
            return;
        calibrator.stop();
    }
    job.cancel = true;
    server.stop();
    if (pending) rollback(false);
    quit = true;
}

void App::choose(int kind) {
    auto* context = new Selection{fileEvent, kind};
    if (kind == 0 || kind == 2 || kind >= 10)
        SDL_ShowOpenFileDialog(selected, context, window, nullptr, 0, nullptr, false);
    else if (kind == 3)
        SDL_ShowSaveFileDialog(selected, context, window, nullptr, 0, "profile.ini");
    else
        SDL_ShowOpenFolderDialog(selected, context, window, nullptr, false);
}

void App::chosen(int kind, const string& value) {
    if (kind == 0) changeModel(value);
    if (kind >= 10) {
        static const Strings types = {
            "loop-adapter",          "lora",        "lora-scaled", "control-vector",
            "control-vector-scaled", "draft-model", "ngram-table", "graft"};
        auto key     = types.at(kind - 10);
        auto current = get(state.draft.values, key);
        if (!current.empty() && catalog.options.at(key).repeat())
            current += "\n";
        else
            current.clear();
        editor(key);
        input     = current + (kind == 17 ? utf8(path(value).stem()) + "=" : "") + value +
                    (kind == 12 || kind == 14 ? ":1" : "");
        selectAll = false;
    }
    if (kind == 1) connect(path(value));
    if (kind == 2) {
        if (!state.dirty() || confirm("NInfer-all", t("Отменить правки?"), t("Выбрать профиль")))
            state.draft.import(catalog, path(value));
    }
    if (kind == 3) state.draft.export_to(catalog, path(value));
    if ((kind == 4 || kind == 5) && !modal.empty()) input = value;
    dirty = true;
}

void App::hit(float x, float pos, float width, float height, Action action, string id) {
    if (inBody) {
        auto end = std::min(pos + height, scene.bottom);
        pos      = std::max(pos, scene.top);
        height   = end - pos;
        if (height <= 0) return;
    }
    if (int(targets.size()) == focus) { scene.box(x, pos + height - 2, width, 2, p.link, 1); }
    targets.push_back({x, pos, width, height, std::move(action), std::move(id)});
}

void App::raised(float x, float y, float width, float height, Ink color, float radius) {
    if (!system.contrast) {
        if (height > 60) {
            scene.shadow(x, y, width, height, radius, 18, 6, dark() ? .38f : .14f);
            scene.shadow(x, y, width, height, radius, 4, 1, dark() ? .2f : .08f);
        } else if (height <= 31) {
            scene.shadow(x, y, width, height, radius, 2, 1, dark() ? .16f : .10f);
        } else {
            scene.shadow(x, y, width, height, radius, 4, 1.5f, dark() ? .20f : .11f);
            scene.shadow(x, y, width, height, radius, 1, 0.5f, dark() ? .14f : .08f);
        }
    }
    scene.box(x, y, width, height, color, radius);
}

void App::button(float x, float pos, float width, string label, Action action, bool primary,
                 bool flat, float height) {
    bool over = mx >= x && mx < x + width && my >= pos && my < pos + height;
    if (!flat || primary)
        raised(x, pos, width, height,
               primary ? (over ? mix(p.accent, p.text, 9) : p.accent)
               : over  ? mix(p.raised, p.text, 6)
                       : p.raised);
    else if (over)
        scene.box(x, pos, width, height, p.tint, 7);
    scene.text(x + 11, pos + (height - 17) / 2, width - 20, label,
               primary ? p.onAccent
               : flat  ? p.link
                       : p.text,
               13, true);
    hit(x, pos, width, height, std::move(action), label);
}

void App::glyphButton(float x, float y, float width, const char* glyph, string label,
                      Action callback, bool primary, bool flat) {
    button(x, y, width, "", std::move(callback), primary, flat);
    auto color = primary ? p.onAccent : flat ? p.link : p.text;
    scene.icon(x + 11, y + 9, glyph, color, 15);
    scene.text(x + 34, y + 9, width - 39, label, color, 13, true);
}

void App::segment(float x, float y, float width, string label, Action click, bool selected) {
    bool hover = mx >= x && mx < x + width && my >= y && my < y + 31;
    if (selected)
        raised(x, y, width, 30, p.raised, 6);
    else if (hover)
        scene.box(x, y, width, 30, p.tint, 6);
    scene.text(x + 10, y + 7, width - 12, label, selected ? p.link : p.muted, 13, true);
    hit(x, y, width, 31, std::move(click));
}

void App::toggle(float x, float pos, bool on, Action action) {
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
    scene.box(x, pos, 42, size, mix(dark() ? 0x454e5a : 0xdce2e9, p.accent, int(100 * progress)),
              size / 2);
    scene.shadow(x + (42 - size) * progress + pad, pos + pad, size - 2 * pad, size - 2 * pad,
                 (size - 2 * pad) / 2, 2, 1, .16f);
    scene.box(x + (42 - size) * progress + pad, pos + pad, size - 2 * pad, size - 2 * pad,
              mix(dark() ? 0xffffff : 0x556171, p.onAccent, int(100 * progress)), size / 2);
    hit(x - 5, pos - 5, 56, size + 10, [this, x, pos, action] {
        toggleTime = SDL_GetTicks();
        toggleX    = x;
        toggleY    = pos;
        action();
    });
}

void App::scrollTo(float value) {
    destination = std::clamp(value, 0.f, max_scroll);
    if (!system.motion) scroll = destination;
    animating = dirty = true;
}

void App::scrollFrame() {
    const auto now = SDL_GetTicksNS();
    float delta    = frameTime ? std::min(.032f, float(now - frameTime) * 1e-9f) : .016f;
    frameTime      = now;
    if (!animating) return;
    animating = false;
    dirty     = true;
    if (std::abs(destination - scroll) < .12f || !system.motion)
        scroll = destination;
    else {
        scroll += (destination - scroll) * (1 - std::exp(-delta * 22.f));
        animating = true;
    }
}

void App::menu(float x, float y, float width, Strings labels, std::function<void(int)> callback) {
    menuItems  = std::move(labels);
    selectItem = std::move(callback);
    focus      = -1;
    menuWidth  = width;
    menuX      = std::min(w - width - 15, x);
    menuY      = std::clamp(y, 12.f, std::max(12.f, h - 24 - menuItems.size() * 36.f));
    transition = SDL_GetTicks();
}

void App::popup() {
    auto items = menuItems;
    targets.clear();
    hit(0, 0, w, h, [this] {
        menuItems.clear();
        focus = -1;
    });
    auto fraction = std::min(1.f, (SDL_GetTicks() - transition) / 130.f);
    float pos     = menuY;
    if (system.motion && fraction < 1) {
        pos -= 7 * (1 - fraction) * (1 - fraction);
        animating = true;
    }
    raised(menuX, pos, menuWidth, 12 + 36 * items.size(), p.panel, 10);
    int i = 0;
    for (auto& text : items) {
        float row = pos + 6 + i * 36;
        if (mx >= menuX && mx < menuX + menuWidth && my >= row && my < row + 36)
            scene.box(menuX + 6, row, menuWidth - 12, 35, p.tint, 6);
        scene.text(menuX + 17, row + 9, menuWidth - 32, text, p.text, 14);
        hit(menuX + 6, row, menuWidth - 12, 36, [this, i] {
            auto fn = selectItem;
            menuItems.clear();
            focus = -1;
            fn(i);
        });
        ++i;
    }
}

void App::prompt(string title, string value, string label, Action apply, Strings items) {
    transition = SDL_GetTicks();
    modal      = std::move(title);
    input      = std::move(value);
    choices    = std::move(items);
    submitText = std::move(label);
    submit     = std::move(apply);
    selectAll  = true;
    editKey.clear();
    focus = -1;
    SDL_StartTextInput(window);
    dirty = true;
}

void App::dialog() {
    targets.clear();
    float width = std::min(630.f, w - 70), x = (w - width) / 2;
    const int columns = choices.size() > 24 ? 4 : 3;
    int rows          = (int(choices.size()) + columns - 1) / columns;
    if (modal == t("Номер GPU")) rows += 2;
    float height = std::min(220.f + rows * 39 + (editKey.empty() ? 0 : 58), h - 24),
          pos    = (h - height) / 2;
    auto elapsed = SDL_GetTicks() - transition;
    if (elapsed < 160 && system.motion) {
        pos += 12 * std::pow(1 - elapsed / 160.f, 3);
        animating = true;
    }
    for (auto& item : scene.items) item.color = mix(item.color, 0x040608, dark() ? 46 : 24);
    raised(x, pos, width, height, p.panel, 12);
    scene.text(x + 24, pos + 21, width - 48, modal, p.text, 20, true);
    float lineY = pos + 60;
    if (!editKey.empty()) {
        const auto& opt = catalog.options.at(editKey);
        scene.text(x + 24, lineY, width - 48,
                   t("По умолчанию") + " · " + opt.base + "     " + state.draft.limits(opt), p.link,
                   13, true);
        scene.text(x + 24, lineY + 23, width - 48, opt.help, p.muted, 13);
        lineY += 58;
    }
    const bool folder = modal == t("Перенести сервер") || modal == t("Установить сервер") ||
                        modal == t("Обновить сервер");
    const auto iw     = width - 48 - (folder ? 117 : 0);
    scene.box(x + 24, lineY, iw, 40, p.well, 7);
    scene.box(x + 26, lineY + 37, iw - 4, 2, p.accent);
    string shown = secret(editKey) ? string(input.size(), '*') : input;
    std::replace(shown.begin(), shown.end(), '\n', ';');
    if (selectAll && !shown.empty()) scene.box(x + 31, lineY + 6, iw - 14, 27, p.tint, 3);
    scene.text(x + 35, lineY + 10, iw - 20, shown + (selectAll ? "" : "│"), p.text);
    hit(x + 24, lineY, iw, 40, [this] {
        selectAll = false;
        focus     = -1;
    });
    if (folder) button(x + width - 130, lineY + 3, 105, t("Обзор…"), [this] { choose(4); });
    int i = 0;
    for (auto& c : choices) {
        auto bw  = (width - 40 - columns * 8) / columns;
        float cy = lineY + 52 + (i / columns) * 39;
        if (cy > pos + height - 100) break;
        button(
            x + 24 + (i % columns) * (bw + 8), cy, bw, c,
            [this, c] {
                input     = c;
                selectAll = true;
            },
            input == c);
        i++;
    }
    if (modal == t("Номер GPU")) {
        auto row = lineY + 106;
        scene.box(x + 24, row, 20, 20, sendReport ? p.accent : p.well, 4);
        if (sendReport) scene.icon(x + 26, row + 2, CUI_ICON_CHECK, p.onAccent, 15);
        scene.text(x + 54, row, width - 80, t("Отправить отчёт разработчику после измерения"),
                   p.text, 14);
        hit(x + 24, row, width - 48, 25, [this] { sendReport = !sendReport; });
    }
    if (!editKey.empty())
        button(
            x + 20, pos + height - 56, 160, t("Сбросить"),
            [this] {
                state.draft.values.erase(editKey);
                modal.clear();
                SDL_StopTextInput(window);
            },
            false, true);
    button(x + width - 308, pos + height - 56, 100, t("Отмена"), [this] {
        modal.clear();
        SDL_StopTextInput(window);
    });
    button(
        x + width - 200, pos + height - 56, 176, submitText,
        [this] {
            Action action = submit;
            action();
            modal.clear();
            input.clear();
            editKey.clear();
            SDL_StopTextInput(window);
            focus = -1;
        },
        true);
}

void App::event(const SDL_Event& e) {
    auto invoke = [this](int i) {
        if (i < 0 || i >= int(targets.size())) return;
        auto fn = targets[i].click;
        fn();
        dirty = true;
    };
    dirty = true;
    if (e.type == fileEvent) {
        std::unique_ptr<char, decltype(&SDL_free)> picked(static_cast<char*>(e.user.data1),
                                                          SDL_free);
        if (picked) chosen(e.user.code, picked.get());
    } else if (e.type == SDL_EVENT_QUIT || e.type == SDL_EVENT_WINDOW_CLOSE_REQUESTED)
        close(e.type == SDL_EVENT_QUIT);
    else if (e.type == SDL_EVENT_SYSTEM_THEME_CHANGED) {
        system = appearance(window);
        theme();
    } else if (e.type == SDL_EVENT_MOUSE_MOTION || e.type == SDL_EVENT_MOUSE_BUTTON_DOWN) {
        float factor = SDL_GetWindowPixelDensity(window) / SDL_GetWindowDisplayScale(window);
        mx           = (e.type == SDL_EVENT_MOUSE_MOTION ? e.motion.x : e.button.x) * factor;
        my           = (e.type == SDL_EVENT_MOUSE_MOTION ? e.motion.y : e.button.y) * factor;
        if (dragging && e.type == SDL_EVENT_MOUSE_MOTION) {
            scroll = destination = std::clamp((my - thumbOffset - top) * max_scroll /
                                                  std::max(1.f, bottom - top - thumbHeight),
                                              0.f, max_scroll);
            return;
        }
        if (e.type == SDL_EVENT_MOUSE_BUTTON_DOWN && e.button.button == SDL_BUTTON_LEFT) {
            if (modal.empty() && menuItems.empty() && mx >= w - 18 && my >= thumbTop &&
                my < thumbTop + thumbHeight && max_scroll > 0) {
                dragging    = true;
                thumbOffset = my - thumbTop;
                return;
            }
            focus = -1;
            for (int i = int(targets.size()) - 1; i >= 0; i--) {
                const auto& b = targets[i];
                if (mx >= b.x && mx < b.x + b.w && my >= b.y && my < b.y + b.h) {
                    invoke(i);
                    break;
                }
            }
        }
    } else if (e.type == SDL_EVENT_MOUSE_BUTTON_UP)
        dragging = false;
    else if (e.type == SDL_EVENT_MOUSE_WHEEL && modal.empty()) {
        if (!menuItems.empty()) {
            menuItems.clear();
            return;
        }
        // SDL already supplies the direction chosen in OS settings.
#ifdef __APPLE__
        float step = 16.f;
#else
        float step = 43.f;
#endif
        scrollTo(destination - e.wheel.y * step);
        focus = -1;
    } else if (e.type == SDL_EVENT_TEXT_INPUT && !modal.empty()) {
        if (selectAll) input.clear();
        selectAll = false;
        input += e.text.text;
    } else if (e.type == SDL_EVENT_DROP_FILE && e.drop.data)
        chosen(0, e.drop.data);
    else if (e.type == SDL_EVENT_KEY_DOWN) {
        auto key = e.key.key;
        bool mod = e.key.mod & (SDL_KMOD_CTRL | SDL_KMOD_GUI);
        if (key == SDLK_ESCAPE) {
            if (!menuItems.empty()) {
                menuItems.clear();
                focus = -1;
                return;
            }
            if (!modal.empty()) {
                modal.clear();
                input.clear();
                editKey.clear();
                SDL_StopTextInput(window);
            } else {
                query.clear();
                group.clear();
                scroll = destination = 0;
            }
            focus = -1;
        } else if (key == SDLK_TAB && !targets.empty()) {
            int n = int(targets.size());
            focus = (focus + (e.key.mod & SDL_KMOD_SHIFT ? n - 1 : 1)) % n;
        } else if (key == SDLK_RETURN || key == SDLK_KP_ENTER ||
                   (key == SDLK_SPACE && focus >= 0)) {
            if (e.key.repeat) return;
            if (!modal.empty() && key == SDLK_RETURN && (e.key.mod & SDL_KMOD_SHIFT) &&
                !editKey.empty() && catalog.options.at(editKey).repeat()) {
                input += "\n";
                selectAll = false;
            } else
                invoke(focus < 0 && !modal.empty() ? int(targets.size()) - 1 : focus);
        } else if (!modal.empty()) {
            if (key == SDLK_BACKSPACE || key == SDLK_DELETE) {
                if (selectAll)
                    input.clear();
                else if (!input.empty()) {
                    auto i = input.size() - 1;
                    while (i > 0 && (input[i] & 0xc0) == 0x80) --i;
                    input.resize(i);
                }
                selectAll = false;
            } else if (mod && key == SDLK_A)
                selectAll = true;
            else if (mod && key == SDLK_C && !secret(editKey))
                SDL_SetClipboardText(input.c_str());
            else if (mod && key == SDLK_V) {
                char* v = SDL_GetClipboardText();
                if (v) {
                    if (selectAll) input.clear();
                    input += v;
                    SDL_free(v);
                }
                selectAll = false;
            }
        } else if (mod && key == SDLK_S)
            state.store(state.active);
        else if (key == SDLK_PAGEDOWN || key == SDLK_PAGEUP)
            scrollTo(destination + (key == SDLK_PAGEDOWN ? 1 : -1) * (bottom - top - 50));
        else if (key == SDLK_HOME || key == SDLK_END)
            scrollTo(key == SDLK_HOME ? 0 : max_scroll);
    }
}
} // namespace desktop
