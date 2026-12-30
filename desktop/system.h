#pragma once
#include "display.h"
#include <ctime>
#include <optional>
#ifdef __linux__
struct DBusConnection;
#endif
#include <string>

namespace desktop {
struct ContrastColors {
    Ink background, foreground, button, buttonText, highlight, highlightText, link;
    bool operator==(const ContrastColors&) const = default;
};

struct Appearance {
    std::optional<Ink> accent;
    std::optional<ContrastColors> colors;
    bool dark = false, contrast = false, motion = true;
    bool operator==(const Appearance&) const = default;
};

struct LocalAddress {
    std::string name, host;
    bool operator==(const LocalAddress&) const = default;
};
std::vector<LocalAddress> addresses(bool ipv6);

// Own the settings subscription for the lifetime of the window, including its modal loop.
class AppearanceSource {
public:
    AppearanceSource();
    ~AppearanceSource();
    AppearanceSource(const AppearanceSource&)            = delete;
    AppearanceSource& operator=(const AppearanceSource&) = delete;
    Appearance read(bool refresh = false);

private:
    Appearance value;
#ifdef __linux__
    DBusConnection* bus = nullptr;
    uint32_t serial     = 0;
    bool initial        = true;
    uint64_t nextCheck = 0, retry = 0;
    std::optional<bool> dark;
    void disconnect();
#elif defined(_WIN32)
    bool changed = true;
#endif
};

// Empty if there is no tray. Linux distinguishes panel replacements between checks.
std::string trayHost(SDL_Window* window);
void title_theme(SDL_Window* window, bool dark);

struct Option;
struct RegionalFormats {
    std::string numbers, dates, decimal, separator, example;
    std::vector<unsigned> groups;
    std::string percentPrefix, percentSuffix = "%";
    std::string afterHours = ":", afterMinutes = ":", afterSeconds;
    bool operator==(const RegionalFormats&) const = default;
    std::string number(uint64_t value) const;
    std::string percent(uint64_t value) const;
    std::string elapsed(uint64_t seconds) const;
    std::string display(const Option&, std::string value, bool editing = false) const;
    std::string argument(const Option&, const std::string& value) const;
};

RegionalFormats regionalFormats();
std::string regionalDate(const std::string& iso);
std::string regionalTimestamp(std::time_t when);
std::string selectLanguage(const std::vector<std::string>& candidates);
std::string preferred_language();
} // namespace desktop
