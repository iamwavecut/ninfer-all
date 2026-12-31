#include "ops/common/device_route.h"

#include "ops/common/device_route_scope.h"
#include "core/work_observer.h"

#include <cuda_runtime.h>

#include <array>
#include <atomic>
#include <mutex>
#include <utility>
#include <vector>

namespace ninfer::ops {
namespace {
constexpr int kMaxDevices = 64;
} // namespace

struct DeviceRouteScope::Profiles {
    std::array<std::shared_ptr<const DeviceRouteProfile>, kMaxDevices> devices{};
};

namespace {
thread_local DeviceRouteScope::Snapshot active;

struct Forced {
    std::string key;
    std::string schedule;
};

std::mutex& install_mutex() {
    static std::mutex mutex;
    return mutex;
}

// Standalone Op callers without an Engine scope retain their installed profiles: a replaced profile stays alive, so a lookup that loaded its
// pointer just before the replacement never reads freed memory. Profiles are installed a handful
// of times per process.
std::vector<std::shared_ptr<const DeviceRouteProfile>>& installed_storage() {
    static std::vector<std::shared_ptr<const DeviceRouteProfile>> profiles;
    return profiles;
}

std::array<std::shared_ptr<const DeviceRouteProfile>, kMaxDevices>& current_storage() {
    static std::array<std::shared_ptr<const DeviceRouteProfile>, kMaxDevices> profiles;
    return profiles;
}

std::array<std::atomic<const DeviceRouteProfile*>, kMaxDevices>& installed_pointers() {
    static std::array<std::atomic<const DeviceRouteProfile*>, kMaxDevices> pointers{};
    return pointers;
}

int current_device() {
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    return device;
}

// A forced route is set only by the calibration tool, on one thread, around synchronous timings.
Forced*& forced_route() {
    static thread_local Forced* forced = nullptr;
    return forced;
}

const DeviceRouteProfile* lookup(int device) {
    if (active) { return active->devices[device].get(); }
    return installed_pointers()[static_cast<std::size_t>(device)].load(std::memory_order_acquire);
}

} // namespace

void bind_kernel_work_observer(WorkObserver* target) noexcept {
    WorkObserver::current = target;
}

DeviceRouteScope::DeviceRouteScope() : DeviceRouteScope(std::make_shared<Profiles>()) {}

DeviceRouteScope::DeviceRouteScope(Snapshot profiles)
    : previous_(std::exchange(active, std::move(profiles))) {}

DeviceRouteScope::~DeviceRouteScope() { active = std::move(previous_); }

DeviceRouteScope::Snapshot DeviceRouteScope::capture() {
    return active ? std::make_shared<Profiles>(*active) : nullptr;
}

void install_device_route_profile(int device, std::shared_ptr<const DeviceRouteProfile> profile) {
    if (device < 0 || device >= kMaxDevices) { return; }
    if (active) {
        active->devices[device] = std::move(profile);
        return;
    }
    const std::lock_guard lock(install_mutex());
    if (profile) { installed_storage().push_back(profile); }
    installed_pointers()[static_cast<std::size_t>(device)].store(profile.get(),
                                                                 std::memory_order_release);
    current_storage()[static_cast<std::size_t>(device)] = std::move(profile);
}

void install_device_route_profile(std::shared_ptr<const DeviceRouteProfile> profile) {
    install_device_route_profile(current_device(), std::move(profile));
}

std::shared_ptr<const DeviceRouteProfile> installed_device_route_profile() {
    const int device = current_device();
    if (device < 0 || device >= kMaxDevices) { return nullptr; }
    if (active) { return active->devices[device]; }
    const std::lock_guard lock(install_mutex());
    return current_storage()[static_cast<std::size_t>(device)];
}

std::string_view device_route_schedule(std::string_view key, std::int32_t width) {
    if (const Forced* forced = forced_route(); forced != nullptr && forced->key == key) {
        return forced->schedule;
    }
    const int device = current_device();
    if (device < 0 || device >= kMaxDevices) { return {}; }
    const DeviceRouteProfile* profile = lookup(device);
    if (profile == nullptr) { return {}; }
    const auto entry = profile->routes.find(key);
    if (entry == profile->routes.end()) { return {}; }
    for (const DeviceRouteBand& band : entry->second) {
        if (width <= band.last) {
            return band.schedule == "builtin" ? std::string_view{} : std::string_view(band.schedule);
        }
    }
    return {};
}

bool device_route_measured(std::string_view key, std::int32_t width) {
    if (const Forced* forced = forced_route(); forced != nullptr && forced->key == key) {
        return true;
    }
    const int device = current_device();
    if (device < 0 || device >= kMaxDevices) { return false; }
    const DeviceRouteProfile* profile = lookup(device);
    if (profile == nullptr) { return false; }
    const auto entry = profile->routes.find(key);
    if (entry == profile->routes.end()) { return false; }
    for (const auto& band : entry->second) {
        if (width <= band.last) { return band.schedule != "builtin"; }
    }
    return false;
}

bool device_route_takes(std::string_view key, std::string_view schedule, std::int32_t first,
                        std::int32_t last) {
    if (first > last) { return false; }
    if (const Forced* forced = forced_route(); forced != nullptr && forced->key == key) {
        return forced->schedule == schedule;
    }
    const int device = current_device();
    if (device < 0 || device >= kMaxDevices) { return false; }
    const DeviceRouteProfile* profile = lookup(device);
    if (profile == nullptr) { return false; }
    const auto entry = profile->routes.find(key);
    if (entry == profile->routes.end()) { return false; }
    std::int32_t after = 0; // the band's widths are after + 1 .. band.last
    for (const DeviceRouteBand& band : entry->second) {
        if (after >= last) { break; }
        if (band.last >= first && band.schedule == schedule) { return true; }
        after = band.last;
    }
    return false;
}

DeviceRouteForce::DeviceRouteForce(std::string key, std::string schedule) {
    delete forced_route();
    forced_route() = new Forced{std::move(key), std::move(schedule)};
}

DeviceRouteForce::~DeviceRouteForce() {
    delete forced_route();
    forced_route() = nullptr;
}

} // namespace ninfer::ops
