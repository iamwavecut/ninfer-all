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

WaylandPresenter::~WaylandPresenter() {
    for (auto* buffer : pending) wl_buffer_destroy(buffer);
    if (shm) wl_shm_destroy(shm);
}

bool WaylandPresenter::present(SDL_Window* window, const uint32_t* pixels, int w, int h) {
    auto props    = SDL_GetWindowProperties(window);
    auto* display = static_cast<wl_display*>(
        SDL_GetPointerProperty(props, SDL_PROP_WINDOW_WAYLAND_DISPLAY_POINTER, nullptr));
    auto* surface = static_cast<wl_surface*>(
        SDL_GetPointerProperty(props, SDL_PROP_WINDOW_WAYLAND_SURFACE_POINTER, nullptr));
    if (!display || !surface) return false;
    if (!shm) bind(display);
    const size_t size = size_t(w) * h * 4;
    if (!shm || size > INT_MAX) return false;
    int fd = memfd_create("ninfer-cpui", MFD_CLOEXEC);
    if (fd < 0) return false;
    if (ftruncate(fd, size) != 0) {
        close(fd);
        return false;
    }
    void* memory = mmap(nullptr, size, PROT_WRITE, MAP_SHARED, fd, 0);
    if (memory == MAP_FAILED) {
        close(fd);
        return false;
    }
    std::memcpy(memory, pixels, size);
    munmap(memory, size);
    auto* pool = wl_shm_create_pool(shm, fd, int(size));
    close(fd);
    if (!pool) return false;
    auto* buffer = wl_shm_pool_create_buffer(pool, 0, w, h, w * 4, WL_SHM_FORMAT_XRGB8888);
    wl_shm_pool_destroy(pool);
    if (!buffer) return false;
    // Weston can lose an entire frame if the client destroys the buffer
    // immediately after commit. Keep its proxy until the compositor releases it.
    static const wl_buffer_listener listener{[](void* data, wl_buffer* released) {
        auto& pending = static_cast<WaylandPresenter*>(data)->pending;
        std::erase(pending, released);
        wl_buffer_destroy(released);
    }};
    if (wl_buffer_add_listener(buffer, &listener, this) != 0) {
        wl_buffer_destroy(buffer);
        return false;
    }
    pending.push_back(buffer);
    wl_surface_attach(surface, buffer, 0, 0);
    wl_surface_damage(surface, 0, 0, INT_MAX, INT_MAX);
    wl_surface_commit(surface);
    return wl_display_flush(display) >= 0 || errno == EAGAIN;
}
} // namespace desktop
