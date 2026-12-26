#pragma once

#include "artifact/reader.h"

#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::models {

// The stored bytes of the parameters whose names `picked` takes, each object counted once.
[[nodiscard]] std::uint64_t stored_bytes(const artifact::Reader& reader,
                                         const std::function<bool(std::string_view)>& picked);

// The fraction of the routed experts' `divided` bytes each rank has room for in its free memory:
// rank 0 beside `first` bytes of other weights and `reserve` bytes for the requests' state, KV and
// workspace, a peer beside 1 GiB. Without `reserve` rank 0 keeps 3 GiB, and where that and the
// peers' 1 GiB are more than the weights leave free, each keeps its part of what they leave. Rank
// 0's fraction is never zero, and with `reserve` at least what the peers leave, so the largest
// reserve gives rank 0 as few experts as the peers' memory allows.
[[nodiscard]] std::vector<double> expert_capacities(std::span<const std::uint64_t> free_bytes,
                                                    std::uint64_t first, std::uint64_t divided,
                                                    std::optional<std::uint64_t> reserve);

// Expert parallelism's split when --tensor-split gives none: each rank's share of the routed
// experts in proportion to its speed, except that a rank takes no more experts than fit in its free
// memory beside what it holds anyway (rank 0 every other parameter the load binds) and a margin for
// state, workspace and the exchange (expert_capacities). `loaded` picks the logical parameters a
// load binds to the device and `expert` those of the routed experts, by the artifact's parameter
// names.
[[nodiscard]] std::vector<double> default_expert_split(
    const artifact::Reader& reader, const std::function<bool(std::string_view)>& loaded,
    const std::function<bool(std::string_view)>& expert, std::span<const std::uint64_t> free_bytes,
    std::span<const double> speed, std::optional<std::uint64_t> reserve = {});

// Host or disk experts: the ranks of weights of `bytes` that need not lie on rank 0. While rank 0
// needs more than its free memory (`need`, these weights among it), the next of them moves to the
// peer with the most free memory, the lower rank first, where that leaves `peer_room`; a weight
// that no peer has room for stays.
[[nodiscard]] std::vector<int> relieve_first_rank(std::span<const std::uint64_t> bytes,
                                                  std::uint64_t need,
                                                  std::span<const std::uint64_t> free_bytes,
                                                  std::uint64_t peer_room);

// The routed experts each rank holds in each MoE layer: owners[layer][rank], ascending expert ids.
using ExpertOwners = std::vector<std::vector<std::vector<std::uint32_t>>>;

// Rank r holds ends[r + 1] - ends[r] of the `experts` experts of each of `layers` layers (ends as
// split_shares gives them). Without `counts`: experts [ends[r], ends[r + 1]). With a routing
// profile's counts (counts[layer][expert], one row per layer): each layer's experts ranked by count,
// the higher id after on a tie, dealt in rank order, so rank 0 holds the layer's most routed.
// With the experts' sizes (bytes[layer][expert]) the shares are of each layer's bytes instead: a
// rank takes the experts, in the same order, whose bytes come nearest to its share, which is the
// same count where a layer's experts are equal.
[[nodiscard]] ExpertOwners place_experts(std::uint32_t experts, std::size_t layers,
                                         std::span<const std::uint64_t> ends,
                                         std::span<const std::vector<std::uint64_t>> counts,
                                         std::span<const std::vector<std::uint64_t>> bytes = {});

// The stored bytes of each of a layer's `experts` experts in the parameters `names`, each of which
// holds every expert's rows in order, in objects of one format or of several.
[[nodiscard]] std::vector<std::uint64_t> expert_bytes(const artifact::Reader& reader,
                                                      std::span<const std::string> names,
                                                      std::uint32_t experts);

// The ranks' experts for the startup line: "0-25, 26-127" for runs of consecutive experts, else
// each rank's count a layer and the share of the profile's routes it holds ("26 (51.3% of the
// profile's routes), 102 (48.7%)"), or without a profile the counts alone ("60 to 66, 62 to 68 a
// block").
[[nodiscard]] std::string describe_expert_owners(
    const ExpertOwners& owners, std::span<const std::vector<std::uint64_t>> counts);

} // namespace ninfer::models
