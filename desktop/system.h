#pragma once
#include "display.h"
#include <string>

namespace desktop {
struct Appearance {
    Ink accent = 0;
    bool dark = false, contrast = false, motion = true;
    bool operator==(const Appearance&) const = default;
};

Appearance appearance(SDL_Window* window);
void title_theme(SDL_Window* window, bool dark);
std::string preferred_language();
} // namespace desktop
