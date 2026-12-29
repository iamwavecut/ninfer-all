#include "system.h"
#include <array>
#ifdef _WIN32
#    include <windows.h>
#    include <dwmapi.h>
#    ifdef _MSC_VER
#        include <winrt/Windows.UI.ViewManagement.h>
#    endif
#elif defined(__linux__)
#    include <dbus/dbus.h>
#    include <algorithm>
#elif defined(__APPLE__)
extern "C" unsigned cocoa_accent();
extern "C" bool cocoa_motion();
#endif

namespace desktop {
std::string preferred_language() {
    int count        = 0;
    auto list        = SDL_GetPreferredLocales(&count);
    std::string lang = "en";
    for (int i = 0; i < count; ++i) {
        std::string code = list[i]->language;
        if (code == "en" || code == "ru" || code == "de" || code == "fr" || code == "es" ||
            code == "pt" || code == "zh" || code == "ja") {
            lang = code;
            break;
        }
    }
    SDL_free(list);
    return lang;
}

void title_theme(SDL_Window* window, bool dark) {
#ifdef _WIN32
    HWND hwnd  = static_cast<HWND>(SDL_GetPointerProperty(
        SDL_GetWindowProperties(window), SDL_PROP_WINDOW_WIN32_HWND_POINTER, nullptr));
    BOOL value = dark;
    DwmSetWindowAttribute(hwnd, 20, &value, sizeof value);
#endif
}
#ifdef __linux__
static void portal(Appearance& a) {
    auto bus = dbus_bus_get(DBUS_BUS_SESSION, nullptr);
    if (!bus) return;
    dbus_connection_set_exit_on_disconnect(bus, false);
    auto msg = dbus_message_new_method_call("org.freedesktop.portal.Desktop",
                                            "/org/freedesktop/portal/desktop",
                                            "org.freedesktop.portal.Settings", "ReadAll");
    const char* names[] = {"org.freedesktop.appearance"};
    const char** list   = names;
    dbus_message_append_args(msg, DBUS_TYPE_ARRAY, DBUS_TYPE_STRING, &list, 1, DBUS_TYPE_INVALID);
    auto reply = dbus_connection_send_with_reply_and_block(bus, msg, 150, nullptr);
    dbus_message_unref(msg);
    dbus_connection_unref(bus);
    if (!reply) return;
    if (dbus_message_has_signature(reply, "a{sa{sv}}")) {
        DBusMessageIter outer, dict, section, items, pair, v;
        dbus_message_iter_init(reply, &outer);
        dbus_message_iter_recurse(&outer, &dict);
        if (dbus_message_iter_get_arg_type(&dict) == DBUS_TYPE_DICT_ENTRY) {
            dbus_message_iter_recurse(&dict, &section);
            dbus_message_iter_next(&section);
            dbus_message_iter_recurse(&section, &items);
            while (dbus_message_iter_get_arg_type(&items) == DBUS_TYPE_DICT_ENTRY) {
                dbus_message_iter_recurse(&items, &pair);
                const char* key = nullptr;
                dbus_message_iter_get_basic(&pair, &key);
                dbus_message_iter_next(&pair);
                dbus_message_iter_recurse(&pair, &v);
                if (dbus_message_iter_get_arg_type(&v) == DBUS_TYPE_UINT32) {
                    unsigned value;
                    dbus_message_iter_get_basic(&v, &value);
                    if (std::string(key) == "color-scheme" && value) a.dark = value == 1;
                    if (std::string(key) == "contrast") a.contrast = value == 1;
                } else if (std::string(key) == "accent-color" &&
                           dbus_message_iter_get_arg_type(&v) == DBUS_TYPE_STRUCT) {
                    DBusMessageIter channels;
                    dbus_message_iter_recurse(&v, &channels);
                    Ink rgb = 0;
                    for (int i = 0;
                         i < 3 && dbus_message_iter_get_arg_type(&channels) == DBUS_TYPE_DOUBLE;
                         i++) {
                        double part;
                        dbus_message_iter_get_basic(&channels, &part);
                        if (!(part >= 0 && part <= 1)) break;
                        rgb = (rgb << 8) | unsigned(part * 255 + .5);
                        if (i == 2) a.accent = rgb;
                        dbus_message_iter_next(&channels);
                    }
                }
                dbus_message_iter_next(&items);
            }
        }
    }
    dbus_message_unref(reply);
}
#endif
Appearance appearance(SDL_Window* window) {
    Appearance a;
    a.dark = SDL_GetSystemTheme() == SDL_SYSTEM_THEME_DARK;
#ifdef __APPLE__
    a.accent = cocoa_accent();
    a.motion = cocoa_motion();
#elif defined(_WIN32)
    auto c   = GetSysColor(COLOR_HIGHLIGHT);
    a.accent = GetRValue(c) * 65536 + GetGValue(c) * 256 + GetBValue(c);
    DWORD accent;
    BOOL opaque, animation;
    if (SUCCEEDED(DwmGetColorizationColor(&accent, &opaque))) a.accent = accent & 0xffffff;
    if (SystemParametersInfoW(SPI_GETCLIENTAREAANIMATION, 0, &animation, 0)) a.motion = animation;
    HIGHCONTRASTW hc{sizeof(hc)};
    a.contrast = SystemParametersInfoW(SPI_GETHIGHCONTRAST, sizeof(hc), &hc, 0) &&
                 (hc.dwFlags & HCF_HIGHCONTRASTON);
#    ifdef _MSC_VER
    try {
        winrt::Windows::UI::ViewManagement::UISettings settings;
        using Type  = winrt::Windows::UI::ViewManagement::UIColorType;
        auto accent = settings.GetColorValue(Type::Accent);
        auto bg     = settings.GetColorValue(Type::Background);
        a.dark      = bg.R + bg.G + bg.B < 384;
        a.accent    = (accent.R << 16) | (accent.G << 8) | accent.B;
        a.motion    = settings.AnimationsEnabled();
    } catch (const winrt::hresult_error&) {}
#    endif
#elif defined(__linux__)
    portal(a);
#endif
    return a;
}
} // namespace desktop
