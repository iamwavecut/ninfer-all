#include "devices.h"
#include "../apps/launcher/selection.h"
#include <fstream>
#ifdef _WIN32
#    include <windows.h>
#elif defined(__linux__)
#    include <dlfcn.h>
#endif

namespace desktop {
Inventory detectDevices() {
    Inventory result;
#if defined(_WIN32) || defined(__linux__)
    // Same driver, environment and logical ordinals as apps/launcher/main.cpp.
    // Keep the module loaded for the lifetime of the driver's worker threads.
#    ifdef _WIN32
    static auto driver = LoadLibraryExW(L"nvcuda.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    auto symbol        = [](const char* name) { return GetProcAddress(driver, name); };
#    else
    static auto driver = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    auto symbol        = [](const char* name) { return dlsym(driver, name); };
#    endif
    if (!driver) return {0, {}, "Драйвер NVIDIA не найден"};
    auto init      = reinterpret_cast<int (*)(unsigned)>(symbol("cuInit"));
    auto version   = reinterpret_cast<int (*)(int*)>(symbol("cuDriverGetVersion"));
    auto count     = reinterpret_cast<int (*)(int*)>(symbol("cuDeviceGetCount"));
    auto getDevice = reinterpret_cast<int (*)(int*, int)>(symbol("cuDeviceGet"));
    auto attribute = reinterpret_cast<int (*)(int*, int, int)>(symbol("cuDeviceGetAttribute"));
    auto getName   = reinterpret_cast<int (*)(char*, int, int)>(symbol("cuDeviceGetName"));
    int n          = 0;
    if (!init || !version || !count || !getDevice || !attribute || !getName)
        return {0, {}, "Не удалось опросить драйвер NVIDIA"};
    int status = init(0);
    if (status == 100) return {0, {}, "Нет доступных видеокарт NVIDIA"};
    if (status || version(&result.driver) || count(&n))
        return {0, {}, "Не удалось опросить драйвер NVIDIA"};
    for (int ordinal = 0; ordinal < n; ++ordinal) {
        char name[256]{};
        int device = 0, major = 0, minor = 0, mode = 0;
        // Compute capability major/minor and compute mode (2 prohibits compute).
        if (getDevice(&device, ordinal) || attribute(&major, 75, device) ||
            attribute(&minor, 76, device) || attribute(&mode, 20, device) || mode == 2 ||
            getName(name, sizeof(name) - 1, device) || !*name)
            continue;
        result.devices.push_back({ordinal, name, major * 10 + minor});
    }
    if (result.devices.empty()) result.issue = "Нет доступных видеокарт NVIDIA";
#else
    result.issue = "Сервер с CUDA доступен в Windows и Linux";
#endif
    return result;
}

Inventory compatibleDevices(Inventory inventory, const fs::path& root, const string& requested) {
    if (!inventory.issue.empty()) return inventory;
    using namespace ninfer::launcher;
    std::vector<Backend> backends;
    std::error_code ec;
    bool portable = !root.empty() && fs::exists(root / "backends", ec);
    for (auto backend : {cuda12, cuda13}) {
        if (requested != "auto" && requested != std::to_string(backend.major)) continue;
        if (portable) {
            auto dir = root / "backends" / ("cuda" + std::to_string(backend.major));
#ifdef _WIN32
            auto runtime = dir / "ninfer-runtime.dll";
#else
            auto runtime = dir / "libninfer-runtime.so";
#endif
            if (!fs::is_regular_file(runtime, ec)) continue;
            std::ifstream manifest(dir / "architectures.txt");
            std::vector<int> targets;
            string target;
            while (manifest >> target) {
                auto it = std::find_if(
                    backend.architectures.begin(), backend.architectures.end(),
                    [&](int sm) { return target == (sm == 120 ? "120a" : std::to_string(sm)); });
                if (it == backend.architectures.end())
                    return {inventory.driver, {}, "Проверьте установку сервера"};
                targets.push_back(*it);
            }
            if (targets.empty()) return {inventory.driver, {}, "Проверьте установку сервера"};
            backend.architectures = std::move(targets);
        }
        backends.push_back(std::move(backend));
    }
    for (auto& gpu : inventory.devices) {
        gpu.backends = 0;
        for (auto& b : backends)
            if (supports(b, inventory.driver, {gpu.architecture})) gpu.backends |= 1u << b.major;
    }
    std::erase_if(inventory.devices, [](const Device& gpu) { return !gpu.backends; });
    std::sort(inventory.devices.begin(), inventory.devices.end(),
              [](auto& a, auto& b) { return a.ordinal < b.ordinal; });
    if (inventory.devices.empty()) inventory.issue = "Нет совместимых GPU для этой версии CUDA";
    return inventory;
}
} // namespace desktop
