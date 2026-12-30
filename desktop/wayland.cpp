#include "display.h"
#include <wayland-client.h>
#include <sys/mman.h>
#include <unistd.h>
#include <cstring>
#include <climits>
#include <cerrno>

namespace desktop {
// SDL has no software window surface on Wayland. SDL owns the display,
// scale and viewport. This presenter owns only its wl_shm binding and buffers.
void WaylandPresenter::bind(wl_display* display) {
    auto* registry = wl_display_get_registry(display);
    if (!registry) return;
    static const wl_registry_listener listener{
        [](void* data, wl_registry* registry, uint32_t name, const char* iface, uint32_t) {
            auto& out = static_cast<WaylandPresenter*>(data)->shm;
            if (!out && std::strcmp(iface, wl_shm_interface.name) == 0)
                out = static_cast<wl_shm*>(wl_registry_bind(registry, name, &wl_shm_interface, 1));
        },
        [](void*, wl_registry*, uint32_t) {}};
    wl_registry_add_listener(registry, &listener, this);
    wl_display_roundtrip(display);
    wl_registry_destroy(registry);
}

// Each slot owns a separate file. Only a release from the compositor
// makes its pixels writable again, including during a resize.
struct WaylandPresenter::Buffer {
    wl_buffer* handle = nullptr;
    void* memory      = MAP_FAILED;
    int width, height;
    bool pending = false;

    Buffer(int w, int h) : width(w), height(h) {}

    ~Buffer() {
        if (handle) wl_buffer_destroy(handle);
        if (memory != MAP_FAILED) munmap(memory, size());
    }

    size_t size() const { return size_t(width) * height * 4; }

    bool create(wl_shm* shm) {
        if (size() > INT_MAX) return false;
        int fd = memfd_create("ninfer-cpui", MFD_CLOEXEC);
        if (fd < 0) return false;
        if (ftruncate(fd, size()) == 0)
            memory = mmap(nullptr, size(), PROT_WRITE, MAP_SHARED, fd, 0);
        auto* pool = memory == MAP_FAILED ? nullptr : wl_shm_create_pool(shm, fd, int(size()));
        close(fd);
        if (!pool) return false;
        handle =
            wl_shm_pool_create_buffer(pool, 0, width, height, width * 4, WL_SHM_FORMAT_XRGB8888);
        wl_shm_pool_destroy(pool);
        static const wl_buffer_listener listener{
            [](void* data, wl_buffer*) { static_cast<Buffer*>(data)->pending = false; }};
        return handle && wl_buffer_add_listener(handle, &listener, this) == 0;
    }
};

WaylandPresenter::WaylandPresenter() = default;

WaylandPresenter::~WaylandPresenter() {
    frames = {};
    if (shm) wl_shm_destroy(shm);
}

bool WaylandPresenter::busy() const {
    return std::all_of(frames.begin(), frames.end(),
                       [](const auto& frame) { return frame && frame->pending; });
}

void WaylandPresenter::trim(bool hidden) {
    if (!shm || (!hidden && SDL_GetTicks() - lastFrame < 1000)) return;
    for (auto& frame : frames)
        if (frame && !frame->pending) frame.reset();
}

bool WaylandPresenter::present(SDL_Window* window, const uint32_t* pixels, int w, int h) {
    auto props    = SDL_GetWindowProperties(window);
    auto* display = static_cast<wl_display*>(
        SDL_GetPointerProperty(props, SDL_PROP_WINDOW_WAYLAND_DISPLAY_POINTER, nullptr));
    auto* surface = static_cast<wl_surface*>(
        SDL_GetPointerProperty(props, SDL_PROP_WINDOW_WAYLAND_SURFACE_POINTER, nullptr));
    if (!display || !surface) return false;
    if (!shm) bind(display);
    if (!shm || w <= 0 || h <= 0) return false;
    Buffer* next = nullptr;
    for (auto& frame : frames) {
        if (!frame || frame->pending) continue;
        if (frame->width != w || frame->height != h)
            frame.reset();
        else
            next = frame.get();
    }
    if (!next) {
        auto slot = std::find(frames.begin(), frames.end(), nullptr);
        if (slot == frames.end()) return false;
        auto frame = std::make_unique<Buffer>(w, h);
        if (!frame->create(shm)) return false;
        next  = frame.get();
        *slot = std::move(frame);
    }
    std::memcpy(next->memory, pixels, next->size());
    next->pending = true;
    lastFrame     = SDL_GetTicks();
    wl_surface_attach(surface, next->handle, 0, 0);
    wl_surface_damage(surface, 0, 0, INT_MAX, INT_MAX);
    wl_surface_commit(surface);
    return wl_display_flush(display) >= 0 || errno == EAGAIN;
}
} // namespace desktop
