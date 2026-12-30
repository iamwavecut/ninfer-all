#pragma once
#include "display.h"
#include <ctime>
#include <string>

namespace desktop {
struct Appearance {
    Ink accent = 0;
    bool dark = false, contrast = false, motion = true;
    bool operator==(const Appearance&) const = default;
};

struct LocalAddress {
    std::string name, host;
    bool operator==(const LocalAddress&) const = default;
};
std::vector<LocalAddress> addresses(bool ipv6);

Appearance appearance(SDL_Window* window);
bool trayHost(SDL_Window* window);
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
