#ifdef _WIN32
#    include <winsock2.h>
#    include <ws2tcpip.h>
#    include <iphlpapi.h>
#else
#    include <arpa/inet.h>
#    ifdef __APPLE__
#        include <libproc.h>
#    else
#        include <charconv>
#        include <fstream>
#        include <set>
#        include <sstream>
#    endif
#endif
#include "process.h"
#include <cstring>

namespace desktop {
namespace {
// The launcher loads the backend in its own process. Only probe TCP listeners of the
// child we actually started, even if a different server won the race after preflight.
struct Sockets {
    const Args& args;
    int api, stats;
    MonitorTargets result;
    bool ambiguous = false;
    bool checkOverlap = false, overlap = false, foreign = false;

    bool wanted(int port) const { return port == api || port == stats; }

    void add(int family, const void* address, int port, bool child = true) {
        if (!wanted(port) || (!child && !checkOverlap)) return;
        char ip[INET6_ADDRSTRLEN]{};
        if (!inet_ntop(family, address, ip, sizeof ip)) return;
        // Pin a hostname to the address the child bound. Never resolve it again for
        // the authenticated requests. Preserve an explicit IPv6 interface scope.
        string host = get(args, "host", "127.0.0.1");
        auto zone = host.find('%');
        in6_addr expected{};
        for (auto af : {AF_INET, AF_INET6}) {
            if (inet_pton(af, host.substr(0, zone).c_str(), &expected) != 1) continue;
            if (af != family) return;
            auto size = af == AF_INET ? 4 : 16;
            if (checkOverlap) {
                in6_addr any{};
                if (!std::memcmp(&expected, &any, size) || !std::memcmp(address, &any, size)) break;
            }
            if (std::memcmp(&expected, address, size)) return;
        }
        if (checkOverlap) {
            if (child)
                overlap = true;
            else
                foreign = true;
            return;
        }
        auto& target = port == api ? result.api : result.stats;
        if (!target.empty()) ambiguous = true;
        target = endpoint({{"host", string(ip) + (zone == string::npos ? "" : host.substr(zone))},
                           {"port", std::to_string(port)}});
    }
};

#ifdef _WIN32
void listeners(uint32_t pid, Sockets& sockets) {
    for (auto family : {AF_INET, AF_INET6}) {
        DWORD size = 0;
        std::vector<uint8_t> bytes;
        for (int attempt = 0; attempt < 3; ++attempt) {
            auto status = GetExtendedTcpTable(bytes.empty() ? nullptr : bytes.data(), &size, FALSE,
                                              family, TCP_TABLE_OWNER_PID_LISTENER, 0);
            if (status == ERROR_INSUFFICIENT_BUFFER) {
                bytes.resize(size);
                continue;
            }
            if (status != NO_ERROR || bytes.empty()) break;
            if (family == AF_INET) {
                auto* table = reinterpret_cast<const MIB_TCPTABLE_OWNER_PID*>(bytes.data());
                for (DWORD i = 0; i < table->dwNumEntries; ++i) {
                    auto& row = table->table[i];
                    sockets.add(family, &row.dwLocalAddr, ntohs(u_short(row.dwLocalPort)),
                                row.dwOwningPid == pid);
                }
            } else {
                auto* table = reinterpret_cast<const MIB_TCP6TABLE_OWNER_PID*>(bytes.data());
                for (DWORD i = 0; i < table->dwNumEntries; ++i) {
                    auto& row = table->table[i];
                    sockets.add(family, row.ucLocalAddr, ntohs(u_short(row.dwLocalPort)),
                                row.dwOwningPid == pid);
                }
            }
            break;
        }
    }
}
#elif defined(__APPLE__)
void listeners(uint32_t pid, Sockets& sockets) {
    int size = proc_pidinfo(pid, PROC_PIDLISTFDS, 0, nullptr, 0);
    if (size <= 0) return;
    std::vector<proc_fdinfo> fds(size / sizeof(proc_fdinfo) + 16);
    size = proc_pidinfo(pid, PROC_PIDLISTFDS, 0, fds.data(), int(fds.size() * sizeof(proc_fdinfo)));
    if (size <= 0) return;
    for (size_t i = 0; i < size_t(size) / sizeof(proc_fdinfo); ++i) {
        if (fds[i].proc_fdtype != PROX_FDTYPE_SOCKET) continue;
        socket_fdinfo fd{};
        if (proc_pidfdinfo(pid, fds[i].proc_fd, PROC_PIDFDSOCKETINFO, &fd, sizeof fd) !=
                sizeof fd ||
            fd.psi.soi_kind != SOCKINFO_TCP)
            continue;
        auto& tcp = fd.psi.soi_proto.pri_tcp;
        if (tcp.tcpsi_state != TSI_S_LISTEN) continue;
        auto& addr = tcp.tcpsi_ini.insi_laddr;
        auto port  = ntohs(uint16_t(tcp.tcpsi_ini.insi_lport));
        if (fd.psi.soi_family == AF_INET)
            sockets.add(AF_INET, &addr.ina_46.i46a_addr4, port);
        else if (fd.psi.soi_family == AF_INET6)
            sockets.add(AF_INET6, &addr.ina_6, port);
    }
}
#else
void listeners(uint32_t pid, Sockets& sockets) {
    // net/tcp describes the network namespace. Intersect with this child's open
    // descriptors; the network table alone would also match unrelated processes.
    const auto root = fs::path("/proc") / std::to_string(pid);
    std::set<string> owned;
    std::error_code ec;
    for (auto& fd : fs::directory_iterator(root / "fd", ec)) {
        auto link = fs::read_symlink(fd.path(), ec).string();
        if (link.starts_with("socket:[") && link.ends_with(']'))
            owned.insert(link.substr(8, link.size() - 9));
    }
    if (owned.empty()) return;
    for (auto family : {AF_INET, AF_INET6}) {
        std::ifstream table(root / "net" / (family == AF_INET ? "tcp" : "tcp6"));
        string line;
        std::getline(table, line);
        while (std::getline(table, line)) {
            std::istringstream row(line);
            string skip, local, state, inode;
            if (!(row >> skip >> local >> skip >> state)) continue;
            if (state != "0A") break; // procfs lists listening sockets first.
            if (!(row >> skip >> skip >> skip >> skip >> skip >> inode)) continue;
            const auto child = owned.contains(inode);
            if (!child && !sockets.checkOverlap) continue;
            // Each eight-digit address word is printed in native byte order.
            size_t digits = family == AF_INET ? 8 : 32;
            if (local.size() != digits + 5 || local[digits] != ':') continue;
            auto parse = [&](size_t i, size_t count, uint32_t& word) {
                auto last         = local.data() + i + count;
                auto [end, error] = std::from_chars(local.data() + i, last, word, 16);
                return error == std::errc{} && end == last;
            };
            uint32_t words[4]{}, port;
            if (!parse(digits + 1, 4, port) || !sockets.wanted(port)) continue;
            size_t i = 0;
            while (i < digits && parse(i, 8, words[i / 8])) i += 8;
            if (i == digits) sockets.add(family, words, port, child);
        }
    }
}
#endif
} // namespace

bool childOwnsConflict(uint32_t pid, const Args& target, int port) {
    if (!pid) return false;
    // A wildcard can overlap both the server and another process on a different interface.
    // Only the child can release its own listener on restart.
    Sockets sockets{target, port, 0, {}};
    sockets.checkOverlap = true;
    listeners(pid, sockets);
    return sockets.overlap && !sockets.foreign;
}

MonitorTargets monitorTargets(uint32_t pid, const Args& args) {
    if (!pid) return {};
    Sockets sockets{args, listenPort(args), listenPort(args, true), {}};
    listeners(pid, sockets);
    if (sockets.ambiguous) return {};
    if (!sockets.stats) sockets.result.stats = sockets.result.api;
    return sockets.result;
}
} // namespace desktop
