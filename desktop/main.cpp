#include "window.h"
#include <SDL3/SDL_main.h>
#include <algorithm>
#include <iostream>
#include <cmath>

namespace desktop {
namespace {
struct Host {
    SDL_Window* window = nullptr;

    ~Host() {
        SDL_DestroyWindow(window);
        SDL_Quit();
    }
};

int run(int argc, char** argv) {
    bool cpu = false;
    string pictures, language, theme;
    fs::path home;
    for (int i = 1; i < argc; i++) {
        string arg = argv[i];
        if (arg == "--cpu")
            cpu = true;
        else if (arg == "--capture" && i + 1 < argc)
            pictures = argv[++i];
        else if (arg == "--data-dir" && i + 1 < argc)
            home = fs::absolute(path(argv[++i]));
        else if (arg == "--language" && i + 1 < argc)
            language = argv[++i];
        else if (arg == "--theme" && i + 1 < argc)
            theme = argv[++i];
        else if (arg == "--help" || arg == "-h") {
            std::cout << "NInfer-all desktop " << DESKTOP_VERSION << "\n"
                      << "  --data-dir DIR    Store profiles and downloads here\n"
                      << "  --language CODE   system, ru, en, de, es, fr, pt, zh or ja\n"
                      << "  --theme NAME      system, dark or light\n"
                      << "  --capture DIR     Exercise and capture the window, then exit\n"
                      << "  --cpu             Use software drawing for diagnostics\n";
            return 0;
        } else if (arg == "--version") {
            std::cout << "NInfer-all " << DESKTOP_VERSION << "\n";
            return 0;
        } else
            throw std::invalid_argument("Unknown or incomplete option: " + arg);
    }
    SDL_SetAppMetadata("NInfer-all", DESKTOP_VERSION, "org.ninfer.all");
    SDL_SetHint(SDL_HINT_FRAMEBUFFER_ACCELERATION, "0");
    SDL_SetHint(SDL_HINT_QUIT_ON_LAST_WINDOW_CLOSE, "0");
    if (!pictures.empty()) SDL_SetHint(SDL_HINT_WINDOW_ACTIVATE_WHEN_SHOWN, "0");
    Host host;
    if (!SDL_Init(SDL_INIT_VIDEO))
        throw std::runtime_error(string("Cannot open a graphical session: ") + SDL_GetError());
    if (home.empty()) {
        auto* pref = SDL_GetPrefPath("WaveCut", "NInfer-all");
        if (!pref) throw std::runtime_error(SDL_GetError());
        home = path(pref);
        SDL_free(pref);
    }
    fs::create_directories(home);
    auto* window = host.window =
        SDL_CreateWindow("NInfer-all", 1280, 864,
                         SDL_WINDOW_HIGH_PIXEL_DENSITY | SDL_WINDOW_RESIZABLE | SDL_WINDOW_HIDDEN);
    if (!window) throw std::runtime_error(SDL_GetError());
    SDL_SetWindowMinimumSize(window, 1020, 660);
    SDL_Rect bounds;
    if (SDL_GetDisplayUsableBounds(SDL_GetDisplayForWindow(window), &bounds))
        SDL_SetWindowSize(window, std::min(1280, bounds.w), std::min(864, bounds.h - 56));
    App app(window, home);
    if (!language.empty()) app.state.language = language;
    if (!theme.empty()) app.state.theme = theme;
    app.theme();
    if (!app.state.hidden || !app.tray || !pictures.empty()) SDL_ShowWindow(window);
    Display display(window, !cpu);
    auto draw = [&](string file = {}) {
        int w, h;
        SDL_GetWindowSizeInPixels(window, &w, &h);
        auto dpi = SDL_GetWindowDisplayScale(window);
        if (w <= 0 || h <= 0 || dpi <= 0) return false;
        app.render(w / dpi, h / dpi);
        bool shown = display.present(app.scene, dpi, file);
        if (!shown) app.dirty = true;
        return shown;
    };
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
        shot(gpu ? "cui" : "cpui");
        app.expert                                = true;
        app.state.draft.values["max-concurrency"] = "8";
        app.state.draft.values["vision"]          = "on";
        app.state.draft.values["expert-direct"]   = "auto";
        shot("expert");
        app.nav(2);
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
        app.editor("port");
        SDL_Event edit{};
        edit.type      = SDL_EVENT_TEXT_INPUT;
        edit.text.text = "9444";
        app.event(edit);
        SDL_Delay(170);
        shot("draft");
        const auto start = SDL_GetPerformanceCounter();
        display.fallback();
        shot("recovered");
        require(app.input == "9444" && app.state.draft.values.at("max-concurrency") == "8",
                "Draft lost");
        std::cout << "CPUI after "
                  << (SDL_GetPerformanceCounter() - start) * 1000.0 / SDL_GetPerformanceFrequency()
                  << " ms (including PNG)\n";
        SDL_Event accept{};
        accept.type    = SDL_EVENT_KEY_DOWN;
        accept.key.key = SDLK_RETURN;
        app.event(accept);
        require(app.state.draft.values.at("port") == "9444", "Input lost");
        app.nav(1);
        shot("changes");
        app.nav(4);
        shot("diagnostics");
        app.nav(7);
        shot("about");
        app.nav(6);
        shot("settings");
        app.nav(2);
        shot("catalog");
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
        app.configure(app.catalog.item("qwen4-35b-a3b-ud-iq4_xs"));
        app.extras = {"qwen4-35b-a3b-openuncensored"};
        shot("components");
        app.nav(0);
        app.expert = false;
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
    while (!app.quit) {
        SDL_Event event{};
        try {
            if (SDL_WaitEventTimeout(&event, app.animating ? 7 : app.dirty ? 16 : 100)) {
                do {
                    app.event(event);
                    if (event.type != SDL_EVENT_MOUSE_MOTION && event.type != SDL_EVENT_MOUSE_WHEEL)
                        break;
                } while (SDL_PollEvent(&event));
            }
            app.scrollFrame();
            app.tick();
        } catch (const std::exception& e) { app.showError(e.what()); }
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
