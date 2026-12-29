#pragma once
#include "display.h"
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
std::string preferred_language();
} // namespace desktop
