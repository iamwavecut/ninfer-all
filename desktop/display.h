#pragma once
#include <SDL3/SDL.h>
#include <cui/cui.h>
#include <cui/cui_render.h>
#include <cstdint>
#include <algorithm>
#ifdef __linux__
#    include <array>
#    include <memory>
#    include <wayland-client.h>
#endif
#include <string>
#include <deque>
#include <vector>

namespace desktop {
using Ink = std::uint32_t;

struct Item {
    float x, y, w, h, radius;
    Ink color;
    const char* text;
    float size;
    bool bold, icon, alignEnd;
    float top, bottom;
    float blur = 0, offset = 0, opacity = 1;
};

float textWidth(const std::string& value, float size, bool bold = false);

struct Scene {
    std::deque<std::string> strings;
    std::vector<Item> items;
    float top = 0, bottom = 65536;
    bool japanese = false;

    void clip(float start = 0, float end = 65536) {
        top    = start;
        bottom = end;
    }

    void icon(float x, float y, const char* glyph, Ink color, float size = 16) {
        if (glyph)
            items.push_back({x, y, size + 4, size * 1.5f, 0, color, glyph, size, false, true, false,
                             top, bottom});
    }

    void shadow(float x, float y, float width, float height, float radius, float blur, float offset,
                float opacity) {
        items.push_back({x, y, width, height, radius, 0, nullptr, 0, false, false, false, top,
                         bottom, blur, offset, opacity});
    }

    void box(float x, float y, float w, float h, Ink color, float radius = 0) {
        if (w > 0 && h > 0)
            items.push_back(
                {x, y, w, h, radius, color, nullptr, 0, false, false, false, top, bottom});
    }

    void endText(float left, float end, float y, const std::string& label, Ink color,
                 float size = 13, bool bold = false) {
        // Each renderer measures the shaped run in its own font. Keep the
        // full layout slot for the clip, including the last digit of a port.
        text(left, y, end - left, label, color, size, bold, true);
    }

    void text(float x, float y, float w, std::string label, Ink color, float size = 14,
              bool bold = false, bool alignEnd = false) {
        if (w <= 0 || label.empty()) return;
        items.push_back({x, y, w, size * 1.65f, 0, color,
                         strings.emplace_back(std::move(label)).c_str(), size, bold, false,
                         alignEnd, top, bottom});
    }
};
#ifdef __linux__
class WaylandPresenter {
    struct Buffer;
    std::array<std::unique_ptr<Buffer>, 3> frames;
    wl_shm* shm        = nullptr;
    uint64_t lastFrame = 0;
    void bind(wl_display*);

public:
    WaylandPresenter();
    ~WaylandPresenter();
    bool busy() const;
    void trim(bool hidden);
    bool present(SDL_Window*, const uint32_t*, int, int);
};
#endif
class Display {
#ifdef __linux__
    WaylandPresenter wayland;
#endif
    SDL_Window* window;
    cui_x11_window linux_window{};
    cui_ctx* ui           = nullptr;
    cui_gpu_renderer* gpu = nullptr;
    void* cpu             = nullptr;
    int pw = 0, ph = 0;
    float scale = 0;
    bool first  = true;
    bool cpuJapanese = false;
    cui_font japaneseBody = -1, japaneseBold = -1;
public:
    explicit Display(SDL_Window* window, bool allow_gpu);
    ~Display();
    Display(const Display&)            = delete;
    Display& operator=(const Display&) = delete;

    bool accelerated() const { return gpu != nullptr; }

    bool usesCpuFont(bool japanese) const { return !gpu && cpu && japanese == cpuJapanese; }

    float advance(const std::string& value, float size, bool japanese, bool bold = false) const;
#ifdef __linux__
    void trimBuffers(bool hidden) { wayland.trim(hidden); }
#endif
    void fallback();
    bool present(const Scene& scene, float dpi, const std::string& capture = {});
};
} // namespace desktop
