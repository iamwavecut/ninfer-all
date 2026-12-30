#include "window.h"
#include <SDL3/SDL_main.h>
#include <algorithm>
#include <iostream>
#include <memory>
#include <cmath>
#include <exception>
#include <string_view>
#include <utility>

namespace desktop {
namespace {
struct Host {
    SDL_Window* window = nullptr;

    ~Host() {
        SDL_DestroyWindow(window);
        SDL_Quit();
    }
};

// Cocoa and Windows enter a nested native loop while dragging the frame.
// SDL sends live expose events there, before WaitEventTimeout can return.
struct WindowFrames {
    SDL_Window* window;
    SDL_WindowID id;
    App& app;
    Display& display;
    bool pumping        = false;
    unsigned liveFrames = 0;
    std::exception_ptr failure;
    std::unique_ptr<SDL_Cursor, decltype(&SDL_DestroyCursor)> textCursor{
        SDL_CreateSystemCursor(SDL_SYSTEM_CURSOR_TEXT), SDL_DestroyCursor};

    WindowFrames(SDL_Window* win, App& a, Display& d)
        : window(win), id(SDL_GetWindowID(win)), app(a), display(d) {
        require(SDL_AddEventWatch(onEvent, this), SDL_GetError());
    }

    ~WindowFrames() { SDL_RemoveEventWatch(onEvent, this); }

    WindowFrames(const WindowFrames&)            = delete;
    WindowFrames& operator=(const WindowFrames&) = delete;

    bool draw(const string& file = {}) {
        int w, h;
        if (!SDL_GetWindowSizeInPixels(window, &w, &h)) return false;
        auto dpi = layoutScale(w, h, SDL_GetWindowDisplayScale(window));
        if (w <= 0 || h <= 0 || dpi <= 0) return false;
        app.render(w / dpi, h / dpi, &display);
        if (textCursor && SDL_GetMouseFocus() == window) {
            const auto target = app.hoverTarget();
            const bool text =
                app.field.dragging() || (app.selectedVersion && app.selectedVersion->dragging()) ||
                (target >= 0 &&
                 (app.targets[target].id == "text-input" || app.targets[target].selectable));
            auto cursor = text ? textCursor.get() : SDL_GetDefaultCursor();
            if (SDL_GetCursor() != cursor) SDL_SetCursor(cursor);
        }
        bool shown = display.present(app.scene, dpi, file);
        if (!shown) app.dirty = true;
        return shown;
    }

    static bool SDLCALL onEvent(void* context, SDL_Event* event) noexcept {
        if (event->type != SDL_EVENT_WINDOW_EXPOSED || event->window.data1 != 1 ||
            !SDL_IsMainThread())
            return true;
        auto& self = *static_cast<WindowFrames*>(context);
        if (!self.pumping || self.failure || event->window.windowID != self.id ||
            SDL_GetWindowFlags(self.window) & (SDL_WINDOW_HIDDEN | SDL_WINDOW_MINIMIZED))
            return true;
        // Never run input dispatch, server control or a second frame reentrantly.
        self.pumping = false;
        try {
            if (self.draw()) ++self.liveFrames;
        } catch (...) { self.failure = std::current_exception(); }
        self.pumping = true;
        return true;
    }

    template <class Pump>
    bool pump(Pump fn) {
        pumping              = true;
        const bool available = fn();
        pumping              = false;
        if (failure) std::rethrow_exception(std::exchange(failure, {}));
        return available;
    }
};

fs::path dataFolder(const string& directory) {
    if (!directory.empty()) return fs::absolute(path(directory));
    std::unique_ptr<char, decltype(&SDL_free)> pref(SDL_GetPrefPath("WaveCut", "NInfer-all"),
                                                    SDL_free);
    if (!pref) throw StartupError(StartupError::Folder);
    return path(pref.get());
}

int run(int argc, char** argv) {
    bool cpu = false, help = false, version = false;
    string pictures, language, theme, child, directory;
    std::optional<string> invalid;
    for (int i = 1; i < argc; i++) {
        string arg = argv[i];
        if (i == 1 && arg == "--desktop-child" && i + 1 < argc) {
            child = argv[++i];
            require(child == DESKTOP_VERSION && DesktopBuild::local().enabled(),
                    "Launcher version mismatch");
        } else if (arg == "--cpu")
            cpu = true;
        else if (arg == "--help" || arg == "-h")
            help = true;
        else if (arg == "--version")
            version = true;
        else {
            auto* value                 = arg == "--capture"    ? &pictures
                                          : arg == "--data-dir" ? &directory
                                          : arg == "--language" ? &language
                                          : arg == "--theme"    ? &theme
                                                                : nullptr;
            const std::string_view next = i + 1 < argc ? argv[i + 1] : "";
            if (value && !next.empty() && !next.starts_with("--") && next != "-h")
                *value = argv[++i];
            else if (!invalid)
                invalid = arg;
        }
    }

    // Help and argument errors must also work without a display or a data directory.
    auto languageId = [&language, &directory] {
        auto code = language;
        if (code.empty()) {
            try {
                code = State(dataFolder(directory)).language;
            } catch (const std::exception&) {
                // A settings or directory error must not prevent access to help.
            }
        }
        return languageIndex(code.empty() || code == "system" ? preferred_language() : code);
    };
    if (invalid || help) {
        const Catalog catalog;
        const int id = languageId();
        auto t       = [&](const string& key) { return translate(catalog, id, key); };
        if (invalid) {
            std::cerr << "NInfer-all: " << t("Неизвестный параметр или пропущено значение") << "  "
                      << *invalid << "\n";
            return 1;
        }
        auto option = [&](const string& syntax, const string& description) {
            std::cout << "  " << syntax << "\n      " << t(description) << "\n";
        };
        std::cout << "NInfer-all " << DESKTOP_VERSION << "\n";
        option("--data-dir <" + t("Папка") + ">", "Папка для профилей и загрузок");
        option("--language system|ru|en|de|es|fr|pt|zh|ja",
               "Язык интерфейса и справки. Для языка системы укажите system.");
        option("--theme system|dark|light", "Тема окна. Для темы системы укажите system.");
        option("--capture <" + t("Папка") + ">",
               "Проверить окно, сохранить снимки в указанной папке и выйти.");
        option("--cpu", "Использовать программную отрисовку для диагностики.");
        option("--version", "Показать версию приложения и выйти.");
        option("--help, -h", "Показать эту справку и выйти.");
        return 0;
    }
    if (version) {
        std::cout << "NInfer-all " << DESKTOP_VERSION << "\n";
        return 0;
    }
    fs::path home;
    auto videoError = [&](const string& key) {
        const string detail = SDL_GetError();
        return std::runtime_error(translate(Catalog{}, languageId(), key) + " " + detail);
    };
    SDL_SetAppMetadata("NInfer-all", DESKTOP_VERSION, "org.ninfer.all");
    SDL_SetHint(SDL_HINT_FRAMEBUFFER_ACCELERATION, "0");
    // Draw preedit in the field and leave the candidate window to the OS.
    SDL_SetHint(SDL_HINT_IME_IMPLEMENTED_UI, "composition");
    SDL_SetHint(SDL_HINT_QUIT_ON_LAST_WINDOW_CLOSE, "0");
    if (!pictures.empty()) SDL_SetHint(SDL_HINT_WINDOW_ACTIVATE_WHEN_SHOWN, "0");
    Host host;
    if (!SDL_Init(SDL_INIT_VIDEO)) throw videoError("Не удалось открыть графическую сессию.");
    auto* window = host.window =
        SDL_CreateWindow("NInfer-all", 1280, 864,
                         SDL_WINDOW_HIGH_PIXEL_DENSITY | SDL_WINDOW_RESIZABLE | SDL_WINDOW_HIDDEN);
    if (!window) throw videoError("Не удалось создать окно приложения.");
    const auto screen = SDL_GetDisplayForWindow(window);
    SDL_Rect bounds{};
    if (SDL_GetDisplayUsableBounds(screen, &bounds)) {
        // Leave room for the native window frame. Center the final size,
        // not the larger hidden window that SDL created initially.
        auto units = SDL_GetWindowDisplayScale(window) / SDL_GetWindowPixelDensity(window);
        if (!(units > 0)) units = 1;
        auto frame       = [units](int n) { return static_cast<int>(std::ceil(n * units)); };
        const int width  = std::clamp(bounds.w - frame(20), 1, frame(1280));
        const int height = std::clamp(bounds.h - frame(56), 1, frame(864));
        SDL_SetWindowMinimumSize(window, std::min(width, layoutWidth),
                                 std::min(height, layoutHeight));
        SDL_SetWindowSize(window, width, height);
        SDL_SetWindowPosition(window, SDL_WINDOWPOS_CENTERED_DISPLAY(screen),
                              SDL_WINDOWPOS_CENTERED_DISPLAY(screen));
        if (width < frame(layoutWidth) || height < frame(layoutHeight)) SDL_MaximizeWindow(window);
    } else {
        SDL_SetWindowMinimumSize(window, layoutWidth, layoutHeight);
    }
    bool restored = false;
    std::unique_ptr<App> application;
    try {
        home = dataFolder(directory);
        std::optional<DataLock> starting;
        if (pictures.empty() && child.empty() && DesktopBuild::local().enabled()) {
            starting.emplace(home / "launcher");
            if (LauncherUpdates(home).dispatch(Strings(argv + 1, argv + argc), restored)) return 0;
        }
        application = std::make_unique<App>(window, home, language);
    } catch (const StartupError& e) {
        showStartupError(window, e.code, home, language, theme);
        return 1;
    }
    auto& app = *application;
    if (!theme.empty()) app.state.theme = theme;
    app.theme();
    if (!app.state.hidden || !app.tray || !pictures.empty())
        require(SDL_ShowWindow(window), SDL_GetError());
    Display display(window, !cpu);
    WindowFrames presenter(window, app, display);
    auto draw = [&](const string& file = {}) { return presenter.draw(file); };
    if (!pictures.empty()) {
        fs::create_directories(path(pictures));
        for (int i = 0; i < 8; i++) {
            SDL_PumpEvents();
            SDL_Delay(24);
        }
        require(draw(), "First presentation failed");
        bool gpu  = display.accelerated();
        auto shot = [&](const string& name) {
            SDL_PumpEvents();
            require(draw(utf8(path(pictures) / (name + ".png"))), "Presentation failed");
            std::cout << name << " " << app.scene.items.size() << " commands\n";
        };
        auto captureVersion = [&](const string& name) {
            app.nav(7);
            shot(name);
            const auto& value = app.launcher.build.version;
            const auto at     = value.rfind('.');
            if (at == string::npos || at + 1 == value.size()) return;
            for (const auto& t : app.targets) {
                if (t.id != "version") continue;
                const auto scale = windowScale(window) / SDL_GetWindowPixelDensity(window);
                const float end = app.right - 20;
                SDL_Event e{};
                e.type          = SDL_EVENT_MOUSE_BUTTON_DOWN;
                e.button.button = SDL_BUTTON_LEFT;
                e.button.x      = end * scale;
                e.button.y      = (t.y + t.h / 2) * scale;
                app.event(e);
                e.type     = SDL_EVENT_MOUSE_BUTTON_UP;
                e.button.x = scale * (end - display.advance(value, 14, app.scene.japanese, true) +
                                      display.advance(value.substr(0, at + 1), 14,
                                                      app.scene.japanese, true));
                app.event(e);
                break;
            }
            require(app.selectedVersion, "Cannot select the launcher version");
            shot(name + "-selection");
            app.mx = app.my = -1;
        };
        app.refreshDevices();
        shot(gpu ? "cui" : "cpui");
        auto resize = [&] {
            int initialWidth, initialHeight;
            SDL_GetWindowSize(window, &initialWidth, &initialHeight);
            const auto before = presenter.liveFrames;
            int lastWidth = 0, distinct = 0;
            for (int step : {3, 2, 1, 0}) {
                require(
                    SDL_SetWindowSize(
                        window,
                        std::max(std::min(layoutWidth, initialWidth), initialWidth - 60 * step),
                        std::max(std::min(layoutHeight, initialHeight), initialHeight - 36 * step)),
                    SDL_GetError());
                SDL_SyncWindow(window);
                SDL_PumpEvents();
                SDL_Event expose{};
                expose.type            = SDL_EVENT_WINDOW_EXPOSED;
                expose.window.windowID = SDL_GetWindowID(window);
                expose.window.data1    = 1;
                // Do not drain the queue. Each frame must be visible inside the pump.
                require(presenter.pump([&] { return SDL_PushEvent(&expose); }), SDL_GetError());
                int pw, ph;
                SDL_GetWindowSizeInPixels(window, &pw, &ph);
                float scale = windowScale(window);
                require(std::abs(app.w * scale - pw) < 1 && std::abs(app.h * scale - ph) < 1,
                        "Layout did not follow live window dimensions");
                if (pw != lastWidth) ++distinct;
                lastWidth = pw;
            }
            std::cout << "Live resize: " << presenter.liveFrames - before << " frames, " << distinct
                      << " distinct widths\n";
            require(presenter.liveFrames - before == 4, "Deferred live resize");
        };
        resize();
        app.expert                                = true;
        app.state.draft.values["max-concurrency"] = "8";
        app.state.draft.values["vision"]          = "on";
        app.state.draft.values["expert-direct"]   = "auto";
        shot("expert");
        app.query = "--auto-prefix-grid";
        app.openReference("auto-prefix-grid");
        shot("auto-prefix-grid");
        app.openSheet(App::Sheet::None);
        app.query.clear();
        if (gpu) {
            app.nav(6);
            shot("settings-gpu");
            app.openSheet(App::Sheet::None);
            app.openReference("device-profile");
            shot("profile-reference-gpu");
            app.openSheet(App::Sheet::None);
            captureVersion("about-gpu");
        }
        app.nav(2);
        SDL_PumpEvents();
        require(draw(), "Cannot present model catalog");
        SDL_Event swipe{};
        swipe.type    = SDL_EVENT_MOUSE_WHEEL;
        swipe.wheel.y = -14.3f;
        app.event(swipe);
        auto initial = SDL_GetTicksNS();
        int frames   = 0;
        float last   = 0;
        while (app.animating && frames < 150) {
            SDL_PumpEvents();
            app.scrollFrame();
            require(app.scroll >= last && app.scroll <= app.destination, "Non-monotonic scroll");
            last = app.scroll;
            require(draw(), "Frame not presented");
            frames++;
            SDL_Delay(6);
        }
        require(!app.animating && app.scroll == app.destination &&
                    (!app.system.motion || frames > 1),
                "Scroll did not finish");
        std::cout << "Scroll " << frames << " frames, " << last << " px, "
                  << (SDL_GetTicksNS() - initial) * 1e-6 << " ms\n";
        shot("catalog-offset");
        app.nav(0);
        app.createProfile(false);
        SDL_Event name{};
        name.type      = SDL_EVENT_TEXT_INPUT;
        name.text.text = "Qwen3.8 27B · ";
        app.event(name);
        SDL_Event composing{};
        composing.type        = SDL_EVENT_TEXT_EDITING;
        composing.edit.text   = "日本語";
        composing.edit.length = 3;
        app.event(composing);
        SDL_Delay(170);
        shot("composition");
        SDL_Event cancel{};
        cancel.type    = SDL_EVENT_KEY_DOWN;
        cancel.key.key = SDLK_ESCAPE;
        app.event(cancel);
        require(!app.modal.empty() && app.field.text() == name.text.text && !app.field.composing(),
                "Cancelling composition dismissed the editor or changed its text");
        app.event(cancel);
        app.editor("port");
        SDL_Event edit{};
        edit.type      = SDL_EVENT_TEXT_INPUT;
        edit.text.text = "9444";
        app.event(edit);
        SDL_Delay(170);
        shot("draft");
        SDL_Event select{};
        select.type    = SDL_EVENT_KEY_DOWN;
        select.key.key = SDLK_LEFT;
        select.key.mod = SDL_KMOD_SHIFT;
        app.event(select);
        app.event(select);
        shot("selection");
        const auto start = SDL_GetPerformanceCounter();
        display.fallback();
        shot("recovered");
        require(app.field.text() == "9444" && app.state.draft.values.at("max-concurrency") == "8",
                "Draft lost");
        std::cout << "CPUI after "
                  << (SDL_GetPerformanceCounter() - start) * 1000.0 / SDL_GetPerformanceFrequency()
                  << " ms (including PNG)\n";
        select.key.key = SDLK_END;
        select.key.mod = 0;
        app.event(select);
        SDL_Event accept{};
        accept.type    = SDL_EVENT_KEY_DOWN;
        accept.key.key = SDLK_RETURN;
        app.event(accept);
        require(app.state.draft.values.at("port") == "9444", "Input lost");
        if (gpu) resize();
        app.nav(1);
        shot("changes");
        const auto edits = app.state.draft.saved();
        app.reviewReset();
        shot("reset-review");
        app.applyReset();
        require(app.state.draft.values.empty() && app.state.resetCount() == edits.values.size(),
                "Reset missed part of the draft");
        shot("reset-undo");
        app.state.undoReset();
        require(app.state.draft == edits, "Undo lost profile settings");
        Profile incoming;
        incoming.values = {{"port", "9100"},
                           {"max-concurrency", "4"},
                           {"vision", "off"},
                           {"auto-prefix-grid", "on"}};
        app.reviewImport("local.ini", std::move(incoming));
        shot("import-review");
        app.openSheet(App::Sheet::None);
        app.openReference("port");
        shot("port-reference");
        app.openSheet(App::Sheet::None);
        app.nav(4);
        shot("diagnostics");
        app.diagnosticsTab(App::Tab::Routes);
        app.query = "responses";
        shot("routes");
        app.query.clear();
        auto snapshot                        = app.state.draft;
        app.state.draft.values["stats-port"] = "9100";
        app.render(app.w, app.h);
        app.statsPort = true;
        shot("stats");
        app.state.draft = snapshot;
        app.diagnosticsTab(App::Tab::Log);
        shot("logs");
        app.diagnosticsTab(App::Tab::GPU);
        shot("gpu-profiles");
        app.openReference("gpu-clock-floor");
        shot("clock-reference");
        app.openSheet(App::Sheet::None);
        captureVersion("about");
        app.openSheet(App::Sheet::License);
        shot("license");
        app.openSheet(App::Sheet::None);
        app.nav(0);
        app.nav(6);
        shot("settings");
        app.openSheet(App::Sheet::None);
        app.nav(2);
        shot("catalog");
        auto order             = app.state.catalogOrder;
        app.state.catalogOrder = "family";
        shot("families");
        app.state.catalogOrder = order;
        SDL_Event wheel{};
        wheel.type    = SDL_EVENT_MOUSE_WHEEL;
        wheel.wheel.y = -5;
        app.event(wheel);
        app.scrollFrame();
        require(!app.system.motion || (app.scroll > 0 && app.scroll < app.destination),
                "Missing scroll easing");
        for (int i = 0; i < 100 && app.animating; i++) {
            SDL_Delay(5);
            app.scrollFrame();
        }
        require(app.scroll > 0 && std::abs(app.scroll - app.destination) < 0.2f,
                "Scroll position lost");
        shot("scroll");
        app.configure(app.catalog.item("qwen38-27b"));
        shot("qwen38");
        app.group  = "qwen38-27b-dspine";
        app.extras = {"qwen38-27b-dspine", "looped-qwen38-27b"};
        shot("qwen38-shared");
        app.backToLibrary();
        app.configure(app.catalog.item("qwen4-35b-a3b-ud-iq4_xs"));
        app.extras = {"qwen4-35b-a3b-openuncensored"};
        shot("components");
        app.nav(0);
        app.expert = false;
        auto draft = app.state.draft;
        app.state.draft        = {};
        app.state.draft.model  = "Qwen3.8-27B.ninfer";
        app.state.draft.values = {{"lora-scaled", "adapters/tone.gguf:0.75"},
                                  {"lora", "adapters/style.gguf"},
                                  {"control-vector-scaled", "vectors/focus.gguf:-0.25"},
                                  {"control-vector-layer-range", "2 8"},
                                  {"graft", "support=grafts/dialog.bin"},
                                  {"default-graft", "support"}};
        app.nav(8);
        shot("component-files");
        app.nav(0);
        app.state.draft = draft;
        app.state.draft.attach(app.catalog,
                               app.catalog.bundle(app.catalog.item("qwen38-27b"),
                                                  {"qwen38-27b-dspine", "looped-qwen38-27b"}),
                               app.state.root / "models");
        shot("launch-missing");
        app.state.draft = draft;
        draw();
        for (auto& t : app.targets)
            if (t.id == "port") {
                auto click = t.click;
                click();
                break;
            }
        require(!app.menuItems.empty(), "Options menu did not open");
        SDL_Delay(150);
        shot("popup");
        app.menuItems.clear();
        app.nav(3);
        shot("updates");
        return 0;
    }
    if (!child.empty()) {
        require(draw(), "Cannot present the updated launcher");
        restored = app.launcher.opened(child);
    }
    if (restored)
        app.showError(app.t("Сбой обновления. Восстановлена предыдущая версия лаунчера."));
    app.check(false);
    while (!app.quit) {
        SDL_Event event{};
        try {
            // Hidden windows keep their dirty flag until they can draw again.
            // Wait at the normal idle rate while still processing tray events.
            const bool hidden =
                SDL_GetWindowFlags(window) & (SDL_WINDOW_HIDDEN | SDL_WINDOW_MINIMIZED);
#ifdef __linux__
            display.trimBuffers(hidden);
#endif
            const int timeout = hidden ? 100 : app.animating ? 7 : app.dirty ? 16 : 100;
            if (presenter.pump([&] { return SDL_WaitEventTimeout(&event, timeout); })) {
                do {
                    app.event(event);
                    if (event.type != SDL_EVENT_MOUSE_MOTION && event.type != SDL_EVENT_MOUSE_WHEEL)
                        break;
                } while (presenter.pump([&] { return SDL_PollEvent(&event); }));
            }
            if (app.quit) break;
            app.scrollFrame();
            app.tick();
        } catch (const OptionError& e) {
            // The rejected option can be different from the one currently being edited.
            app.showError(e);
        } catch (const ParserError& e) {
            if (app.prompt("NInfer-all", app.failureText(e),
                           {app.t("Закрыть"), app.t("Текст ошибки на английском")}) == 1)
                app.showError(e.what());
        } catch (const std::exception& e) { app.showError(app.failureText(e)); }
        if (app.dirty && !(SDL_GetWindowFlags(window) & (SDL_WINDOW_HIDDEN | SDL_WINDOW_MINIMIZED)))
            draw();
    }
    return 0;
}
} // namespace
} // namespace desktop

int main(int argc, char** argv) {
    try {
        return desktop::run(argc, argv);
    } catch (const std::exception& e) {
        SDL_LogError(SDL_LOG_CATEGORY_APPLICATION, "%s", e.what());
        return 1;
    }
}
