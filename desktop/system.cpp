#ifdef _WIN32
#    include <winsock2.h>
#    include <ws2tcpip.h>
#    include <iphlpapi.h>
#else
#    include <arpa/inet.h>
#    include <ifaddrs.h>
#    include <net/if.h>
#endif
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
#    include <X11/Xlib.h>
#    include <algorithm>
#elif defined(__APPLE__)
extern "C" unsigned cocoa_accent();
extern "C" bool cocoa_motion();
#endif

namespace desktop {
std::vector<LocalAddress> addresses(bool ipv6) {
    std::vector<LocalAddress> result;
    const auto family = ipv6 ? AF_INET6 : AF_INET;
    auto add          = [&](const sockaddr* sa, const std::string& name, unsigned index) {
        if (!sa || sa->sa_family != family) return;
        char buf[INET6_ADDRSTRLEN]{};
        unsigned zone = 0;
        if (ipv6) {
            auto& addr = *reinterpret_cast<const sockaddr_in6*>(sa);
            if (IN6_IS_ADDR_UNSPECIFIED(&addr.sin6_addr) || IN6_IS_ADDR_LOOPBACK(&addr.sin6_addr) ||
                IN6_IS_ADDR_MULTICAST(&addr.sin6_addr) ||
                !inet_ntop(family, &addr.sin6_addr, buf, sizeof(buf)))
                return;
            if (IN6_IS_ADDR_LINKLOCAL(&addr.sin6_addr)) {
                zone = addr.sin6_scope_id ? addr.sin6_scope_id : index;
                if (!zone) return;
            }
        } else {
            auto& addr = reinterpret_cast<const sockaddr_in*>(sa)->sin_addr;
            if (!inet_ntop(family, &addr, buf, sizeof(buf)) || !addr.s_addr ||
                std::string(buf).starts_with("127."))
                return;
        }
        auto host = std::string(buf) + (zone ? "%" + std::to_string(zone) : "");
        if (std::none_of(result.begin(), result.end(),
                         [&](auto& entry) { return entry.host == host; }))
            result.push_back({name, host});
    };
#ifdef _WIN32
    ULONG bytes = 16384;
    for (int tries = 0; tries < 3; tries++) {
        std::vector<unsigned char> data(bytes);
        auto list   = reinterpret_cast<IP_ADAPTER_ADDRESSES*>(data.data());
        auto status = GetAdaptersAddresses(
            family, GAA_FLAG_SKIP_ANYCAST | GAA_FLAG_SKIP_MULTICAST | GAA_FLAG_SKIP_DNS_SERVER,
            nullptr, list, &bytes);
        if (status == ERROR_BUFFER_OVERFLOW) continue;
        if (status != NO_ERROR) break;
        for (auto* adapter = list; adapter; adapter = adapter->Next) {
            if (adapter->OperStatus != IfOperStatusUp ||
                adapter->IfType == IF_TYPE_SOFTWARE_LOOPBACK)
                continue;
            char label[1024]{};
            if (adapter->FriendlyName)
                WideCharToMultiByte(CP_UTF8, 0, adapter->FriendlyName, -1, label, sizeof(label),
                                    nullptr, nullptr);
            for (auto* a = adapter->FirstUnicastAddress; a; a = a->Next)
                if (a->DadState == IpDadStatePreferred)
                    add(a->Address.lpSockaddr, label, adapter->Ipv6IfIndex);
        }
        break;
    }
#else
    ifaddrs* list = nullptr;
    if (!getifaddrs(&list)) {
        for (auto* a = list; a; a = a->ifa_next)
            if ((a->ifa_flags & IFF_UP) && (a->ifa_flags & IFF_RUNNING) &&
                !(a->ifa_flags & IFF_LOOPBACK))
                add(a->ifa_addr, a->ifa_name, ipv6 ? if_nametoindex(a->ifa_name) : 0);
        freeifaddrs(list);
    }
#endif
    return result;
}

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
// AppIndicator can create its menu without a desktop to display it. Check
// the panel separately. A watcher can also exist before a host registers.
static bool indicatorHost() {
    auto bus = dbus_bus_get(DBUS_BUS_SESSION, nullptr);
    if (!bus) return false;
    dbus_connection_set_exit_on_disconnect(bus, false);
    const char* watcher = "org.kde.StatusNotifierWatcher";
    const char* registered = "IsStatusNotifierHostRegistered";
    auto request = dbus_message_new_method_call(watcher, "/StatusNotifierWatcher",
                                                DBUS_INTERFACE_PROPERTIES, "Get");
    DBusMessage* reply = nullptr;
    if (request) {
        dbus_message_set_auto_start(request, false);
        if (dbus_message_append_args(request, DBUS_TYPE_STRING, &watcher, DBUS_TYPE_STRING,
                                     &registered, DBUS_TYPE_INVALID))
            reply = dbus_connection_send_with_reply_and_block(bus, request, 100, nullptr);
        dbus_message_unref(request);
    }
    dbus_connection_unref(bus);
    if (!reply) return false;
    dbus_bool_t available = false;
    if (dbus_message_has_signature(reply, "v")) {
        DBusMessageIter outer, value;
        dbus_message_iter_init(reply, &outer);
        dbus_message_iter_recurse(&outer, &value);
        if (dbus_message_iter_get_arg_type(&value) == DBUS_TYPE_BOOLEAN)
            dbus_message_iter_get_basic(&value, &available);
    }
    dbus_message_unref(reply);
    return available;
}

// GTK can also use an XEmbed tray. Keep Xlib optional on Wayland.
static bool xembedHost(SDL_Window* window) {
    auto props = SDL_GetWindowProperties(window);
    auto* display = static_cast<::Display*>(
        SDL_GetPointerProperty(props, SDL_PROP_WINDOW_X11_DISPLAY_POINTER, nullptr));
    if (!display) return false;
    auto* x11 = SDL_LoadObject("libX11.so.6");
    if (!x11) return false;
    auto intern = reinterpret_cast<decltype(&XInternAtom)>(SDL_LoadFunction(x11, "XInternAtom"));
    auto owner = reinterpret_cast<decltype(&XGetSelectionOwner)>(
        SDL_LoadFunction(x11, "XGetSelectionOwner"));
    auto screen = SDL_GetNumberProperty(props, SDL_PROP_WINDOW_X11_SCREEN_NUMBER, 0);
    auto name = "_NET_SYSTEM_TRAY_S" + std::to_string(screen);
    auto selection = intern ? intern(display, name.c_str(), True) : None;
    bool available = selection && owner && owner(display, selection) != None;
    SDL_UnloadObject(x11);
    return available;
}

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
bool trayHost(SDL_Window* window) {
#ifdef __linux__
    return indicatorHost() || xembedHost(window);
#elif defined(_WIN32)
    // SDL registers the icon again when Explorer broadcasts TaskbarCreated.
    return FindWindowW(L"Shell_TrayWnd", nullptr) != nullptr;
#else
    return true;
#endif
}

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
