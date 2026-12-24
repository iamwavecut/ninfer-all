#pragma once

// Where a process's cgroup limits stand: the walk over its cgroup's levels that the memory probes
// (host_memory.h) and the CPU pool (cpu_spin_pool.h) share.

#include <algorithm>
#include <cstddef>
#include <filesystem>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>

namespace ninfer {

// The least value over every level from the process's own cgroup up to the root of its hierarchies,
// because a limit may sit on any ancestor (a container runtime's or a systemd scope's cgroup), of
// `controller`'s limits ("memory", "cpu"). `cgroup_root` is the cgroup mount (normally
// /sys/fs/cgroup), `proc_self_cgroup` the contents of /proc/self/cgroup. `measure(dir, v2)` gives
// one level's value as an optional, empty where the directory sets no limit or does not exist.
// Handles cgroup v2, v1 and hybrid.
template <typename Measure>
[[nodiscard]] auto cgroup_tightest(const std::filesystem::path& cgroup_root,
                                   std::string_view proc_self_cgroup, std::string_view controller,
                                   const Measure& measure) {
    decltype(measure(cgroup_root, true)) best;
    const auto walk = [&](const std::filesystem::path& base, std::string path, bool v2) {
        if (const auto deleted = path.find(" (deleted)"); deleted != std::string::npos) {
            path.erase(deleted);
        }
        std::filesystem::path dir = base;
        std::istringstream parts(path);
        std::string part;
        for (bool more = true; more;) {
            if (const auto value = measure(dir, v2)) {
                best = best ? std::min(*best, *value) : *value;
            }
            do {
                more = static_cast<bool>(std::getline(parts, part, '/'));
            } while (more && part.empty());
            if (more) { dir /= part; }
        }
    };
    std::istringstream lines{std::string(proc_self_cgroup)};
    std::string line;
    while (std::getline(lines, line)) {
        // "<hierarchy>:<controllers>:<path>"; the path may itself contain colons.
        const std::size_t first  = line.find(':');
        const std::size_t second = first == std::string::npos ? first : line.find(':', first + 1);
        if (second == std::string::npos) { continue; }
        const std::string controllers = ',' + line.substr(first + 1, second - first - 1) + ',';
        if (line.compare(0, first, "0") == 0 && controllers == ",,") {
            walk(cgroup_root, line.substr(second + 1), true);
        } else if (controllers.find(',' + std::string(controller) + ',') != std::string::npos) {
            walk(cgroup_root / controller, line.substr(second + 1), false);
        }
    }
    return best;
}

} // namespace ninfer
