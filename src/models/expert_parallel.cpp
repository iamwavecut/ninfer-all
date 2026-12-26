#include "models/expert_parallel.h"

#include "core/tensor_split.h"

#include <algorithm>
#include <cstdio>
#include <functional>
#include <numeric>
#include <set>
#include <stdexcept>

namespace ninfer::models {

std::uint64_t stored_bytes(const artifact::Reader& reader,
                           const std::function<bool(std::string_view)>& picked) {
    std::set<std::size_t> objects;
    for (const auto& [name, binding] : reader.directory().bindings) {
        if (!picked(name)) { continue; }
        for (const auto& part : binding.parts) { objects.insert(part.object.index); }
    }
    std::uint64_t total = 0;
    for (const std::size_t index : objects) {
        total += artifact::object_bytes(reader.directory().object(artifact::ObjectHandle{index}));
    }
    return total;
}

std::vector<double> expert_capacities(std::span<const std::uint64_t> free_bytes,
                                      std::uint64_t first, std::uint64_t divided,
                                      std::optional<std::uint64_t> reserve) {
    // Beside the weights: the sequences' state, KV and the activation planes on rank 0, a peer's
    // planes, workspace and exchange buffers.
    constexpr std::uint64_t kFirstMargin = 3ULL << 30, kPeerMargin = 1ULL << 30;
    // Devices that hold the weights but not the margins too divide what is left in the margins'
    // proportion: narrower prompt chunks and a shorter context may still fit there.
    double granted = 1.0;
    if (!reserve) {
        const auto total = std::accumulate(free_bytes.begin(), free_bytes.end(), std::uint64_t{0});
        const auto margins = kFirstMargin + kPeerMargin * (free_bytes.size() - 1);
        const auto weights = first + divided;
        if (total > weights && total - weights < margins) {
            granted = double(total - weights) / double(margins);
        }
    }
    std::vector<double> capacity(free_bytes.size());
    double peers = 0.0;
    for (std::size_t rank = free_bytes.size(); rank-- > 0;) {
        std::uint64_t room       = free_bytes[rank];
        const std::uint64_t kept =
            rank == 0 && reserve
                ? *reserve
                : std::uint64_t(granted * double(rank == 0 ? kFirstMargin : kPeerMargin));
        room -= std::min(room, kept);
        if (rank == 0) { room -= std::min(room, first); }
        capacity[rank] = double(room) / double(divided);
        if (rank != 0) { peers += capacity[rank]; }
    }
    if (!capacity.empty()) {
        // An expert on every rank, and with `reserve` on rank 0 what the peers leave (past their
        // room by more than the sum's rounding).
        capacity.front() =
            std::max(capacity.front(), (reserve ? std::max(0.0, 1.0 - peers) : 0.0) + 1e-6);
    }
    return capacity;
}

std::vector<double> default_expert_split(const artifact::Reader& reader,
                                         const std::function<bool(std::string_view)>& loaded,
                                         const std::function<bool(std::string_view)>& expert,
                                         std::span<const std::uint64_t> free_bytes,
                                         std::span<const double> speed,
                                         std::optional<std::uint64_t> reserve) {
    if (free_bytes.size() < 2 || speed.size() != free_bytes.size()) {
        throw std::invalid_argument("an expert split needs the free bytes and speed of each rank");
    }
    const std::uint64_t divided =
        stored_bytes(reader, [&](std::string_view name) { return loaded(name) && expert(name); });
    const std::uint64_t first =
        stored_bytes(reader, [&](std::string_view name) { return loaded(name) && !expert(name); });
    if (divided == 0) { return std::vector<double>(speed.begin(), speed.end()); }
    return fill_shares(speed, expert_capacities(free_bytes, first, divided, reserve));
}

std::vector<int> relieve_first_rank(std::span<const std::uint64_t> bytes, std::uint64_t need,
                                    std::span<const std::uint64_t> free_bytes,
                                    std::uint64_t peer_room) {
    std::vector<int> ranks(bytes.size(), 0);
    std::vector<std::uint64_t> room(free_bytes.begin(), free_bytes.end());
    for (std::size_t i = 0; i < bytes.size() && room.size() > 1 && need > free_bytes[0]; ++i) {
        const auto most = std::max_element(room.begin() + 1, room.end());
        if (*most < peer_room || *most - peer_room < bytes[i]) { continue; }
        *most -= bytes[i];
        need -= bytes[i];
        ranks[i] = int(most - room.begin());
    }
    return ranks;
}

std::vector<std::uint64_t> expert_bytes(const artifact::Reader& reader,
                                        std::span<const std::string> names, std::uint32_t experts) {
    std::vector<std::uint64_t> out(experts, 0);
    for (const std::string& name : names) {
        const auto& binding        = reader.directory().bindings.at(name);
        const std::uint64_t values = binding.elements / experts;
        std::size_t e              = 0;
        for (const auto& part : binding.parts) {
            const auto& shape = reader.geometry(part.object).shape;
            const double size = double(artifact::object_bytes(reader.directory().object(part.object))) /
                                double(std::accumulate(shape.begin(), shape.end(), std::uint64_t{1},
                                                       std::multiplies<>()));
            for (auto left = (part.end - part.begin) / values; left > 0; --left) {
                out.at(e++) += std::uint64_t(size * double(values));
            }
        }
        if (e != experts || binding.elements % experts != 0) {
            throw artifact::ArtifactError(name + ": its parts are not whole experts");
        }
    }
    return out;
}

ExpertOwners place_experts(std::uint32_t experts, std::size_t layers,
                           std::span<const std::uint64_t> ends,
                           std::span<const std::vector<std::uint64_t>> counts,
                           std::span<const std::vector<std::uint64_t>> bytes) {
    if (ends.size() < 2 || ends.front() != 0 || ends.back() != experts) {
        throw std::invalid_argument("expert placement: the shares do not cover the experts");
    }
    for (std::size_t r = 0; r + 1 < ends.size(); ++r) {
        if (ends[r + 1] <= ends[r]) {
            throw std::invalid_argument("expert placement: every rank needs an expert");
        }
    }
    if (!counts.empty() && counts.size() != layers) {
        throw std::invalid_argument("expert placement: the routing profile has " +
                                    std::to_string(counts.size()) + " layers, the model " +
                                    std::to_string(layers));
    }
    if (!bytes.empty() && bytes.size() != layers) {
        throw std::invalid_argument("expert placement: sizes of " + std::to_string(bytes.size()) +
                                    " layers, the model has " + std::to_string(layers));
    }
    const std::size_t ranks = ends.size() - 1;
    ExpertOwners owners(layers, std::vector<std::vector<std::uint32_t>>(ranks));
    std::vector<std::uint32_t> order(experts);
    std::vector<double> shares;
    for (std::size_t r = 0; r < ranks; ++r) { shares.push_back(double(ends[r + 1] - ends[r])); }
    for (std::size_t layer = 0; layer < layers; ++layer) {
        std::iota(order.begin(), order.end(), 0U);
        if (!counts.empty()) {
            const auto& routed = counts[layer];
            if (routed.size() != experts) {
                throw std::invalid_argument("expert placement: a profile layer of " +
                                            std::to_string(routed.size()) + " experts, the model's " +
                                            std::to_string(experts));
            }
            std::stable_sort(order.begin(), order.end(), [&](std::uint32_t a, std::uint32_t b) {
                return routed[a] > routed[b];
            });
        }
        std::vector<std::uint64_t> cuts(ends.begin(), ends.end());
        if (!bytes.empty()) {
            std::vector<std::uint64_t> filled; // the bytes of the order's first i + 1 experts
            for (const std::uint32_t e : order) {
                filled.push_back((filled.empty() ? 0 : filled.back()) + bytes[layer].at(e));
            }
            const auto at = split_shares(filled.back(), std::span(filled).first(experts - 1), shares);
            for (std::size_t r = 1; r < ranks; ++r) {
                cuts[r] = std::uint64_t(std::ranges::lower_bound(filled, at[r]) - filled.begin()) + 1;
            }
        }
        for (std::size_t r = 0; r < ranks; ++r) {
            auto& held = owners[layer][r];
            held.assign(order.begin() + std::ptrdiff_t(cuts[r]),
                        order.begin() + std::ptrdiff_t(cuts[r + 1]));
            std::sort(held.begin(), held.end());
        }
    }
    return owners;
}

std::string describe_expert_owners(const ExpertOwners& owners,
                                   std::span<const std::vector<std::uint64_t>> counts) {
    if (owners.empty()) { return {}; }
    const std::size_t ranks = owners.front().size();
    const auto consecutive  = [](const std::vector<std::uint32_t>& held) {
        return !held.empty() && held.back() - held.front() + 1 == held.size();
    };
    bool runs = true;
    for (const auto& layer : owners) {
        for (std::size_t r = 0; r < ranks; ++r) {
            runs = runs && consecutive(layer[r]) && layer[r] == owners.front()[r];
        }
    }
    std::string out;
    if (runs) {
        for (std::size_t r = 0; r < ranks; ++r) {
            const auto& held = owners.front()[r];
            out += (r == 0 ? "" : ", ") + std::to_string(held.front()) + "-" +
                   std::to_string(held.back());
        }
        return out;
    }
    std::vector<double> share(ranks, 0.0);
    double total = 0;
    for (std::size_t layer = 0; layer < owners.size() && layer < counts.size(); ++layer) {
        for (std::size_t r = 0; r < ranks; ++r) {
            for (const std::uint32_t e : owners[layer][r]) {
                share[r] += double(counts[layer][e]);
                total += double(counts[layer][e]);
            }
        }
    }
    for (std::size_t r = 0; r < ranks; ++r) {
        std::size_t least = owners.front()[r].size(), most = least;
        for (const auto& layer : owners) {
            least = std::min(least, layer[r].size());
            most  = std::max(most, layer[r].size());
        }
        out += (r == 0 ? "" : ", ") + std::to_string(least) +
               (most != least ? " to " + std::to_string(most) : "");
        if (counts.empty()) { continue; }
        char percent[32];
        std::snprintf(percent, sizeof(percent), "%.1f%%", total > 0 ? 100.0 * share[r] / total : 0.0);
        out += r == 0 ? " (" + std::string(percent) + " of the profile's routes)"
                      : " (" + std::string(percent) + ")";
    }
    return counts.empty() ? out + " a block" : out;
}

} // namespace ninfer::models
