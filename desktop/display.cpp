#include "display.h"
#include <stdexcept>
#include <memory>
#ifdef _WIN32
#    include <windows.h>
#endif

namespace desktop {
extern "C" {
const uint8_t* desktop_font(uint8_t, size_t*);
void* cpu_create(float, float, float, bool);
const uint32_t* cpu_draw(void*, const Item*, size_t, uint32_t*, uint32_t*);
void cpu_drop(void*);
float cpu_advance(const void*, const char*, float, bool);
int desktop_present(cui_gpu_renderer*, const cui_draw_data*);
#ifdef __APPLE__
bool cocoa_pixels(void*, const void*, int, int);
#endif
}

namespace {
cui_ctx* fontContext(cui_font* japaneseBody = nullptr, cui_font* japaneseBold = nullptr) {
    cui_ctx_desc desc{};
    desc.no_default_fonts = true;
    std::unique_ptr<cui_ctx, decltype(&cui_destroy)> ui(cui_create(&desc), cui_destroy);
    if (!ui) throw std::bad_alloc();
    auto load = [&](uint8_t role) {
        size_t length = 0;
        auto bytes    = desktop_font(role, &length);
        auto font     = cui_font_load_memory(ui.get(), bytes, length, false);
        if (font < 0) throw std::runtime_error("Cannot load an embedded interface font");
        return font;
    };
    cui_font_set_role(ui.get(), CUI_FONT_BODY, load(0));
    cui_font_set_role(ui.get(), CUI_FONT_MEDIUM, load(1));
    cui_font_set_role(ui.get(), CUI_FONT_ICONS, load(2));
    auto chinese = load(3), japanese = load(4);
    for (auto role : {CUI_FONT_BODY, CUI_FONT_MEDIUM}) {
        cui_font_add_fallback(ui.get(), role, chinese);
        cui_font_add_fallback(ui.get(), role, japanese);
    }
    auto system = cui_font_add_system_fallback(ui.get());
    // The fallback order of a loaded face is fixed. Load two handles to the
    // same Inter bytes so a language change does not recreate the GPU atlas.
    if (japaneseBody && japaneseBold) {
        *japaneseBody = load(0);
        *japaneseBold = load(1);
        for (auto font : {*japaneseBody, *japaneseBold}) {
            cui_font_add_fallback(ui.get(), font, japanese);
            cui_font_add_fallback(ui.get(), font, chinese);
            if (system >= 0) cui_font_add_fallback(ui.get(), font, system);
        }
    }
    return ui.release();
}

struct Canvas {
    const Scene* scene;
    cui_font body, bold;
};

void draw(cui_ctx* ui, cui_rect area, void* data) {
    const auto& canvas = *static_cast<const Canvas*>(data);
    const auto& scene  = *canvas.scene;
    for (const auto& item : scene.items) {
        const auto color = item.color;
        const cui_color ink{uint8_t(color >> 16), uint8_t(color >> 8), uint8_t(color), 255};
        const cui_rect rect{area.x + item.x, area.y + item.y, item.w, item.h};
        const auto r = item.radius;
        bool crop    = item.y - 2 * item.blur < item.top ||
                       item.y + item.h + item.offset + 2 * item.blur > item.bottom;
        if (crop) cui_push_clip(ui, {area.x, area.y + item.top, area.w, item.bottom - item.top});
        if (item.blur > 0) {
            cui_draw_shadow(ui, rect, {r, r, r, r}, item.blur, 0, {0, item.offset},
                            {0, 0, 0, uint8_t(255 * item.opacity)});
        } else if (!item.text)
            cui_draw_rect(ui, rect, {r, r, r, r}, ink);
        else {
            cui_push_clip(ui, rect);
            auto font = item.icon ? CUI_FONT_ICONS : item.bold ? canvas.bold : canvas.body;
            float x   = rect.x;
            if (item.alignEnd) {
                auto width =
                    cui_measure_text(ui, font, item.size, item.text, int(SDL_strlen(item.text)))
                        .width;
                x += std::max(0.f, rect.w - width);
            }
            cui_draw_text(ui, font, item.size, {x, rect.y}, ink, item.text, -1);
            cui_pop_clip(ui);
        }
        if (crop) cui_pop_clip(ui);
    }
}

void save(const std::string& path, const void* pixels, int w, int h, SDL_PixelFormat format) {
    if (path.empty()) return;
    SDL_Surface* image = SDL_CreateSurfaceFrom(w, h, format, const_cast<void*>(pixels), w * 4);
    const bool ok      = image && SDL_SavePNG(image, path.c_str());
    SDL_DestroySurface(image);
    if (!ok) throw std::runtime_error(SDL_GetError());
}
} // namespace

float textWidth(const std::string& value, float size, bool bold) {
    // Layout and hit testing use the embedded fonts even on software-only hosts.
    static const std::unique_ptr<cui_ctx, decltype(&cui_destroy)> fonts(fontContext(), cui_destroy);
    return cui_measure_text(fonts.get(), bold ? CUI_FONT_MEDIUM : CUI_FONT_BODY, size,
                            value.c_str(), static_cast<int>(value.size()))
        .width;
}

Display::Display(SDL_Window* win, bool allow_gpu) : window(win) {
    if (!allow_gpu) return;
    const auto props = SDL_GetWindowProperties(win);
    auto pointer = [&](const char* name) { return SDL_GetPointerProperty(props, name, nullptr); };
    void* handle = nullptr;
#ifdef _WIN32
    for (auto dll : {L"d3d12.dll", L"dxgi.dll", L"d3dcompiler_47.dll"}) {
        if (!LoadLibraryExW(dll, nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32)) return;
    }
    handle = pointer(SDL_PROP_WINDOW_WIN32_HWND_POINTER);
#elif defined(__APPLE__)
    handle = pointer(SDL_PROP_WINDOW_COCOA_WINDOW_POINTER);
#else
    linux_window.wl_surface = pointer(SDL_PROP_WINDOW_WAYLAND_SURFACE_POINTER);
    linux_window.display = pointer(linux_window.wl_surface ? SDL_PROP_WINDOW_WAYLAND_DISPLAY_POINTER
                                                           : SDL_PROP_WINDOW_X11_DISPLAY_POINTER);
    linux_window.window  = SDL_GetNumberProperty(props, SDL_PROP_WINDOW_X11_WINDOW_NUMBER, 0);
    SDL_GetWindowSizeInPixels(win, &linux_window.width, &linux_window.height);
    if (linux_window.display && (linux_window.wl_surface || linux_window.window))
        handle = &linux_window;
#endif
    if (!handle) return;
    ui  = fontContext(&japaneseBody, &japaneseBold);
    gpu = cui_gpu_create(handle, true);
    if (!gpu) {
        fallback();
        return;
    }
    auto renderer = cui_gpu_iface(gpu);
    cui_set_renderer(ui, &renderer);
}

float Display::advance(const std::string& value, float size, bool japanese, bool bold) const {
    if (gpu && ui) {
        const auto font = japanese ? (bold ? japaneseBold : japaneseBody)
                                   : (bold ? CUI_FONT_MEDIUM : CUI_FONT_BODY);
        return cui_measure_text(ui, font, size, value.c_str(), static_cast<int>(value.size()))
            .width;
    }
    if (usesCpuFont(japanese)) return cpu_advance(cpu, value.c_str(), size, bold);
    return textWidth(value, size, bold);
}

void Display::fallback() {
    if (ui) cui_set_renderer(ui, nullptr);
    if (gpu) cui_gpu_destroy(gpu);
    if (ui) cui_destroy(ui);
    gpu = nullptr;
    ui  = nullptr;
}

Display::~Display() {
    fallback();
    cpu_drop(cpu);
}

bool Display::present(const Scene& scene, float dpi, const std::string& capture) {
    int w, h;
    if (!SDL_GetWindowSizeInPixels(window, &w, &h) || w <= 0 || h <= 0 ||
        SDL_GetWindowFlags(window) & SDL_WINDOW_MINIMIZED)
        return false;
    // A tray start can verify the first frame without attaching a buffer to
    // an unmapped Wayland surface or presenting a hidden swap chain.
    const bool hidden = SDL_GetWindowFlags(window) & SDL_WINDOW_HIDDEN;
    if (gpu && !hidden) {
        linux_window.width  = w;
        linux_window.height = h;
        cui_set_viewport(ui, w / dpi, h / dpi, dpi);
        cui_begin_frame(ui, 1.0f / 60);
        Canvas commands{&scene, scene.japanese ? japaneseBody : CUI_FONT_BODY,
                        scene.japanese ? japaneseBold : CUI_FONT_MEDIUM};
        cui_canvas(ui, "desktop", CUI_FILL, CUI_FILL, draw, &commands, sizeof(commands));
        cui_end_frame(ui);
        auto data = cui_get_draw_data(ui);
        if (!capture.empty()) {
            std::vector<uint32_t> pixels(size_t(data->width_px) * data->height_px);
            if (!cui_gpu_render_capture(gpu, data, pixels.data()))
                throw std::runtime_error("CUI capture failed");
            save(capture, pixels.data(), data->width_px, data->height_px, SDL_PIXELFORMAT_RGBA32);
            first = false;
            return true;
        }
        const int status = desktop_present(gpu, data);
        if (status > 0) {
            first = false;
            return true;
        }
        if (!first && status == 0) return false;
        SDL_Log("CUI unavailable, switching to CPUI");
        fallback();
    }
    if (!cpu || w != pw || h != ph || scale != dpi || cpuJapanese != scene.japanese) {
        cpu_drop(cpu);
        cpuJapanese = scene.japanese;
        cpu         = cpu_create(w / dpi, h / dpi, dpi, cpuJapanese);
        if (!cpu) throw std::runtime_error("CPUI could not initialise the font system");
        pw    = w;
        ph    = h;
        scale = dpi;
    }
    uint32_t width, height;
    const auto* pixels = cpu_draw(cpu, scene.items.data(), scene.items.size(), &width, &height);
    if (width != uint32_t(w) || height != uint32_t(h))
        throw std::runtime_error("CPUI surface size mismatch");
    save(capture, pixels, w, h, SDL_PIXELFORMAT_ARGB8888);
    if (hidden) return true;
#ifdef __APPLE__
    return cocoa_pixels(SDL_GetPointerProperty(SDL_GetWindowProperties(window),
                                               SDL_PROP_WINDOW_COCOA_WINDOW_POINTER, nullptr),
                        pixels, w, h);
#else
#    ifdef __linux__
    if (SDL_GetPointerProperty(SDL_GetWindowProperties(window),
                               SDL_PROP_WINDOW_WAYLAND_SURFACE_POINTER, nullptr)) {
        // A slow compositor must not pin an unlimited number of full frames.
        // The window and dialog loops retry a missed draw with the latest scene.
        // A requested capture already has its pixels, even without a display pump.
        if (wayland.busy()) return !capture.empty();
        if (!wayland.present(window, pixels, w, h))
            throw std::runtime_error("Wayland shm presentation failed");
        return true;
    }
#    endif
    auto* out = SDL_GetWindowSurface(window);
    if (!out) throw std::runtime_error(SDL_GetError());
    if (out->w != w || out->h != h) return false;
    return SDL_ConvertPixels(w, h, SDL_PIXELFORMAT_ARGB8888, pixels, w * 4, out->format,
                             out->pixels, out->pitch) &&
           SDL_UpdateWindowSurface(window);
#endif
}
} // namespace desktop
