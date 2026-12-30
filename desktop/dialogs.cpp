#include "window.h"
#include <algorithm>
#include <cmath>
#include <memory>

namespace desktop {
Strings wrapText(const string& body, float width, float size, bool bold, size_t limit) {
    Strings lines;
    auto* start = body.c_str();
    while (*start && lines.size() < limit) {
        const char *end = start, *split = nullptr;
        Uint32 previous = 0;
        while (*end && *end != '\n') {
            auto* next = end;
            const auto cp = SDL_StepUTF8(&next, nullptr);
            // Han and kana do not need spaces to wrap. A Latin model name
            // before a long Japanese phrase must not consume a line by itself.
            const bool hanOrKana = (cp >= 0x4e00 && cp <= 0x9fff) ||
                                   (cp >= 0x3041 && cp <= 0x3096) || (cp >= 0x30a1 && cp <= 0x30fa);
            if (end != start && hanOrKana && previous != U'「' && previous != U'（' &&
                previous != U'『' && previous != U'(')
                split = end;
            previous = cp;
            if (end != start && textWidth(string(start, next), size, bold) > width) {
                if (split) end = split;
                break;
            }
            if (*end == ' ' || *end == '/' || *end == '\\') split = next;
            end = next;
        }
        lines.emplace_back(start, end);
        start = *end == '\n' ? end + 1 : end;
    }
    return lines;
}

#ifdef __linux__
namespace {
// SDL's X11 message box may fall back to drawing UTF-8 bytes as Latin-1.
// Keep the system frame and render the contents with the launcher's fonts.
constexpr float pad = 20, line = 23, gap = 9, button = 36;

struct ActionButton {
    float x, y, w, h;
    Strings lines;
};

struct Dialog {
    const Palette& p;
    bool japanese;
    Uint32 fileEvent;
    SDL_WindowID parent;
    float width, height, scale, area;
    Strings lines, alert;
    std::vector<ActionButton> buttons;
    int offset = 0, focus = 0, over = -1, down = -1, rows;
    bool warning;

    Dialog(SDL_Window* window, const Palette& palette, bool jp, Uint32 event, const string& body,
           const Strings& options, const string& caution)
        : p(palette), japanese(jp), fileEvent(event), parent(SDL_GetWindowID(window)) {
        auto display = SDL_GetDisplayForWindow(window);
        SDL_Rect bounds{};
        if (!SDL_GetDisplayUsableBounds(display, &bounds)) bounds = {0, 0, 1024, 768};
        scale = SDL_GetWindowDisplayScale(window) / SDL_GetWindowPixelDensity(window);
        if (!(scale > 0)) scale = 1;
        width           = std::clamp(bounds.w / scale - 48, 300.f, 570.f);
        float available = width - 2 * pad;
        float total     = -gap;
        for (auto& text : options) {
            float w = std::max(98.f, std::ceil(textWidth(text, 13, true)) + 36);
            total += w + gap;
            buttons.push_back({0, 0, w, button, {text}});
        }
        float footer = button + 2 * pad;
        if (total > available) {
            footer = 2 * pad - gap;
            for (auto& b : buttons) {
                b.lines = wrapText(b.lines.front(), available - 28, 13, true);
                b.h += 18 * std::max(0, int(b.lines.size()) - 1);
                b.x = pad;
                b.w = available;
                b.y = footer - pad + gap;
                footer += b.h + gap;
            }
        } else {
            float x = width - pad - total;
            for (auto& b : buttons) {
                b.x = x;
                b.y = pad;
                x += b.w + gap;
            }
        }
        lines             = wrapText(body, available - 44, 14, false);
        alert             = wrapText(caution, available - 44, 14, true);
        float alertHeight = alert.size() * line;
        float limit       = std::min(500.f, bounds.h / scale - 90) - alertHeight;
        rows =
            std::clamp(int((limit - 2 * pad - footer) / line), 1, std::max(1, int(lines.size())));
        area   = rows * line + 2 * pad + alertHeight;
        height = area + footer;
        for (auto& b : buttons) b.y += area;
        warning = options.size() == 1 || !alert.empty();
    }

    int hit(float x, float y) const {
        for (int i = 0; i < int(buttons.size()); ++i) {
            auto& b = buttons[i];
            if (x >= b.x && y >= b.y && x < b.x + b.w && y < b.y + b.h) return i;
        }
        return -1;
    }

    int last() const { return std::max(0, int(lines.size()) - rows); }

    void draw(Scene& s) const {
        s.japanese = japanese;
        s.box(0, 0, width + 1, height + 1, p.panel);
        s.icon(pad, pad + 1, warning ? CUI_ICON_TRIANGLE_ALERT : CUI_ICON_INFO,
               warning ? p.warning : p.link, 19);
        for (int i = 0; i < rows && offset + i < int(lines.size()); ++i) {
            s.text(pad + 32, pad + 2 + i * line, width - 2 * pad - 32, lines[offset + i], p.text);
        }
        for (size_t i = 0; i < alert.size(); ++i) {
            s.text(pad + 32, pad + 2 + (rows + i) * line, width - 2 * pad - 32, alert[i], p.warning,
                   14, true);
        }
        if (last()) {
            float track = rows * line;
            float size  = std::max(14.f, track * rows / lines.size());
            s.box(width - 10, pad + (track - size) * offset / last(), 4, size, p.muted, 2);
        }
        s.box(0, area, width + 1, height - area + 1, p.back);
        for (int i = 0; i < int(buttons.size()); ++i) {
            auto& b        = buttons[i];
            bool highlight = focus == i;
            Ink fill       = highlight ? p.accent : over == i ? p.tint : p.button;
            Ink ink        = highlight ? p.onAccent : over == i ? p.link : p.buttonText;
            float press    = (over == i && down == i) ? 1 : 0;
            s.box(b.x, b.y + press, b.w, b.h - press, fill, 7);
            float y = b.y + 10 + press;
            for (auto& text : b.lines) {
                float dx = std::max(4.f, (b.w - textWidth(text, 13, true)) / 2);
                s.text(b.x + dx, y, b.w - dx - 2, text, ink, 13, true);
                y += 18;
            }
        }
    }

    int run(SDL_Window* child, const string& body, const std::function<bool()>& refresh) {
        Display display(child, false);
        bool dirty      = true;
        const int count = int(buttons.size());
        for (;;) {
            if (refresh()) dirty = true;
            if (dirty) {
                Scene s;
                draw(s);
                int pw = 0, ph = 0;
                SDL_GetWindowSizeInPixels(child, &pw, &ph);
                if (pw > 0 && ph > 0)
                    dirty = !display.present(s, std::min(pw / width, ph / height));
            }
            SDL_Event e{};
            if (!SDL_WaitEventTimeout(&e, dirty ? 32 : 250)) continue;
            if (e.type == SDL_EVENT_QUIT) {
                SDL_PushEvent(&e);
                return 0;
            }
            if (e.type == fileEvent || e.type == SDL_EVENT_SYSTEM_THEME_CHANGED ||
                e.type == SDL_EVENT_LOCALE_CHANGED || workAreaEvent(e, parent)) {
                pending.push_back(e);
                continue;
            }
            if (SDL_GetWindowFromEvent(&e) != child) continue;
            const int previous = over;
            if (e.type != SDL_EVENT_MOUSE_MOTION) dirty = true;
            if (e.type == SDL_EVENT_WINDOW_CLOSE_REQUESTED) return 0;
            if (e.type == SDL_EVENT_WINDOW_FOCUS_LOST) down = over = -1;
            if (e.type == SDL_EVENT_WINDOW_MOUSE_LEAVE) over = -1;
            if (e.type == SDL_EVENT_KEY_DOWN) {
                auto k = e.key.key;
                if (k == SDLK_ESCAPE) return 0;
                if (k == SDLK_PAGEDOWN) offset += rows;
                if (k == SDLK_PAGEUP) offset -= rows;
                if (k == SDLK_HOME) offset = 0;
                if (k == SDLK_END) offset = last();
                if (k == SDLK_C && (e.key.mod & SDL_KMOD_CTRL)) SDL_SetClipboardText(body.c_str());
                if (k == SDLK_TAB || k == SDLK_LEFT || k == SDLK_RIGHT || k == SDLK_UP ||
                    k == SDLK_DOWN) {
                    bool back = k == SDLK_LEFT || k == SDLK_UP ||
                                (k == SDLK_TAB && (e.key.mod & SDL_KMOD_SHIFT));
                    focus     = (focus + count + (back ? -1 : 1)) % count;
                }
                if (!e.key.repeat && (k == SDLK_RETURN || k == SDLK_KP_ENTER || k == SDLK_SPACE))
                    return focus;
            } else if (e.type == SDL_EVENT_MOUSE_WHEEL) {
                float delta = e.wheel.direction == SDL_MOUSEWHEEL_FLIPPED ? -e.wheel.y : e.wheel.y;
                offset -= int(std::copysign(std::ceil(std::abs(delta * 3)), delta));
            } else if (e.type == SDL_EVENT_MOUSE_MOTION ||
                       ((e.type == SDL_EVENT_MOUSE_BUTTON_UP ||
                         e.type == SDL_EVENT_MOUSE_BUTTON_DOWN) &&
                        e.button.button == SDL_BUTTON_LEFT)) {
                bool motion = e.type == SDL_EVENT_MOUSE_MOTION;
                int w = 0, h = 0;
                if (!SDL_GetWindowSize(child, &w, &h) || w <= 0 || h <= 0) continue;
                float zoom = std::min(w / width, h / height);
                over       = hit((motion ? e.motion.x : e.button.x) / zoom,
                                 (motion ? e.motion.y : e.button.y) / zoom);
                if (previous != over) dirty = true;
                if (e.type == SDL_EVENT_MOUSE_BUTTON_DOWN) down = over;
                if (e.type == SDL_EVENT_MOUSE_BUTTON_UP) {
                    if (down >= 0 && down == over) return down;
                    down = -1;
                }
            }
            offset = std::clamp(offset, 0, last());
        }
    }

    // The file picker transfers ownership of the path through the event queue.
    // Deliver it after the decision, without dispatching parent actions recursively.
    std::vector<SDL_Event> pending;

    ~Dialog() {
        for (auto& e : pending)
            if (!SDL_PushEvent(&e) && e.type == fileEvent) SDL_free(e.user.data1);
    }
};

std::optional<int> linuxDialog(SDL_Window* window, const Palette& p, bool jp, Uint32 fileEvent,
                               const string& title, const string& message, const Strings& buttons,
                               const string& caution, const string& body,
                               const std::function<bool()>& refresh) {
    try {
        Dialog dialog(window, p, jp, fileEvent, message, buttons, caution);
        std::unique_ptr<SDL_Window, decltype(&SDL_DestroyWindow)> child(
            SDL_CreateWindow(title.c_str(), int(std::ceil(dialog.width * dialog.scale)),
                             int(std::ceil(dialog.height * dialog.scale)),
                             SDL_WINDOW_HIGH_PIXEL_DENSITY | SDL_WINDOW_HIDDEN),
            SDL_DestroyWindow);
        if (child) {
            if (!(SDL_GetWindowFlags(window) & (SDL_WINDOW_HIDDEN | SDL_WINDOW_MINIMIZED))) {
                SDL_SetWindowParent(child.get(), window);
                SDL_SetWindowModal(child.get(), true);
            }
            if (SDL_ShowWindow(child.get())) return dialog.run(child.get(), body, refresh);
        }
    } catch (const std::exception& e) {
        SDL_LogError(SDL_LOG_CATEGORY_APPLICATION, "%s", e.what());
    }
    return {};
}
} // namespace
#endif

int App::prompt(const string& title, const string& message, const Strings& buttons,
                bool interrupts) {
    auto caution = interrupts ? t("Активные запросы прервутся.") : string{};
    auto body    = interrupts ? message + "\n" + caution : message;
    dirty        = true;
    dragging     = false;
    pressed      = -1;
#ifdef __linux__
    if (auto choice = linuxDialog(window, p, interfaceLanguage() == "ja", fileEvent, title, message,
                                  buttons, caution, body, [this] { return refreshAppearance(); }))
        return *choice;
#endif
    if (buttons.size() == 1) {
        SDL_ShowSimpleMessageBox(SDL_MESSAGEBOX_ERROR, title.c_str(), body.c_str(), window);
        return 0;
    }
    std::vector<SDL_MessageBoxButtonData> actions;
    for (auto& text : buttons) {
        SDL_MessageBoxButtonData item{};
        if (actions.empty())
            item.flags =
                SDL_MESSAGEBOX_BUTTON_ESCAPEKEY_DEFAULT | SDL_MESSAGEBOX_BUTTON_RETURNKEY_DEFAULT;
        item.buttonID = int(actions.size());
        item.text     = text.c_str();
        actions.push_back(item);
    }
    SDL_MessageBoxData box{SDL_MESSAGEBOX_WARNING, window,         title.c_str(), body.c_str(),
                           int(actions.size()),    actions.data(), nullptr};
    int id = 0;
    return SDL_ShowMessageBox(&box, &id) ? id : 0;
}

void showStartupError(SDL_Window* window, StartupError::Code code, const fs::path& home,
                      string language, string theme) {
    // A competing instance must never write the directory it failed to acquire.
    [[maybe_unused]] bool neutral = false;
    if (code == StartupError::Locked) {
        try {
            State settings(home);
            if (language.empty()) language = settings.language;
            if (theme.empty()) theme = settings.theme;
            neutral = settings.neutral;
        } catch (const StartupError&) {}
    }
    if (language.empty() || language == "system") language = preferred_language();
    Catalog catalog;
    auto t    = [&](const string& key) { return translate(catalog, languageIndex(language), key); };
    string body;
    switch (code) {
    case StartupError::Locked:
        body = t("Закройте другой лаунчер или сервер, который использует эту папку. Проверьте "
                 "права доступа.");
        break;
    case StartupError::Folder:
        body = t("Не удалось открыть папку данных. Проверьте путь и права на чтение и запись.");
        break;
    case StartupError::Settings:
        body = t("Не удалось загрузить настройки. Проверьте доступ к файлу. Если он повреждён, "
                 "восстановите его из резервной копии.");
        break;
    }
    if (!home.empty())
        body += "\n" + utf8(code == StartupError::Settings ? home / "settings.json" : home);
#ifdef __linux__
    AppearanceSource appearance;
    std::optional<Appearance> last;
    Palette p;
    auto refresh = [&] {
        auto updated = appearance.read();
        if (last == updated) return false;
        last = updated;
        p.apply(theme.empty() || theme == "system" ? updated.dark : theme == "dark", updated,
                neutral);
        return true;
    };
    if (linuxDialog(window, p, language == "ja", 0, "NInfer-all", body, {t("Закрыть")}, {}, body,
                    refresh))
        return;
#endif
    SDL_ShowSimpleMessageBox(SDL_MESSAGEBOX_ERROR, "NInfer-all", body.c_str(), nullptr);
}

void App::showError(const string& message) { prompt("NInfer-all", message, {t("Закрыть")}); }

void App::showError(const OptionError& error) {
    auto message = failureText(error);
    if (secret(error.key)) return showError(message);
    if (prompt("NInfer-all", message, {t("Закрыть"), t("Документация")}) == 1)
        openReference(error.key);
}

bool App::confirm(const string& title, const string& question, const string& yes, bool interrupts) {
    return prompt(title, question, {t("Отмена"), yes}, interrupts) == 1;
}
} // namespace desktop
