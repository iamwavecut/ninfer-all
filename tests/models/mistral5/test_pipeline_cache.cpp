#include "models/mistral5/pipeline_cache.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

int failures = 0;

void check(bool condition, const char* label) {
    if (condition) { return; }
    std::cerr << "expectation failed: " << label << '\n';
    ++failures;
}

template <class Fn>
void check_throws(Fn&& fn, const char* label) {
    try {
        fn();
    } catch (const std::exception&) { return; }
    std::cerr << "expectation failed: " << label << " (nothing was thrown)\n";
    ++failures;
}

using Part = std::pair<std::size_t, std::optional<std::uint32_t>>;

} // namespace

int main() {
    using namespace ninfer;
    using namespace ninfer::models::mistral5;

    const std::array<PipelineImageRank, 2> ranks{{
        {656, 100},
        {1280, 200},
    }};
    const auto layout = pipeline_image_layout(ranks, 3072, true);
    const std::uint64_t expected_bytes =
        std::uint64_t(656) * 3072 + 100 + std::uint64_t(1280) * 3072 + 200;
    const std::uint64_t expected_stable = std::uint64_t(656 + 1280) * 2 * kImageBlockTokens;
    check(layout.bytes == expected_bytes, "the image size includes every rank and fixed state");
    check(layout.stable_bytes == expected_stable, "all ranks' whole blocks form the stable prefix");
    check(pipeline_image_layout(ranks, 1024, true).stable_bytes == 0,
          "a position before the first complete later block has no stable blocks");
    check(pipeline_image_layout(ranks, 1025, true).stable_bytes ==
              std::uint64_t(656 + 1280) * kImageBlockTokens,
          "the first complete block is shared at position 1025");
    check(pipeline_image_layout(ranks, 3072, false).stable_bytes == 0,
          "disabling host-cache sharing disables the stable prefix");
    check(pipeline_image_layout(ranks, 0, true).bytes == 300,
          "a zero-position image contains only fixed state");

    const std::array<bool, 2> grants{{true, true}};
    check(pipeline_page_grants_fit(std::span<const bool>(grants)),
          "all rank page grants can be preflighted");
    const std::array<bool, 2> denied{{true, false}};
    check(!pipeline_page_grants_fit(std::span<const bool>(denied)),
          "one rank refusing a grant rejects the whole preflight");
    check_throws([] { (void)pipeline_page_grants_fit(std::span<const bool>{}); },
                 "an empty page-grant set is rejected");

    std::array<ImageFloors, 2> floor_state;
    std::array<ImageFloors*, 2> floors{{&floor_state[0], &floor_state[1]}};
    floor_state[0].assign(1);
    floor_state[1].assign(1);
    floor_state[0].loaded(0);
    floor_state[1].loaded(0);
    floor_state[0].lower(0, 100);
    floor_state[1].lower(0, 40);
    check(take_pipeline_image_floor(std::span<ImageFloors*>(floors), 0) == 40,
          "the lowest rank floor protects shared pages after a rewind");
    floor_state[0].loaded(0);
    floor_state[1].lower(0, 20);
    check(take_pipeline_image_floor(std::span<ImageFloors*>(floors), 0) == 20,
          "a rank with no floor does not hide its peer's rewind");
    floor_state[0].lower(0, 10);
    floor_state[1].loaded(0);
    check(take_pipeline_image_floor(std::span<ImageFloors*>(floors), 0) == 10,
          "the other rank order is conservative too");
    check(take_pipeline_image_floor(std::span<ImageFloors*>(floors), 0) ==
              std::numeric_limits<std::uint32_t>::max(),
          "taking both ranks clears both floors");
    floor_state[0].lower(0, 7);
    std::array<ImageFloors*, 2> missing{{floors[0], nullptr}};
    check_throws([&] { (void)take_pipeline_image_floor(std::span<ImageFloors*>(missing), 0); },
                 "a missing rank floor is rejected before taking another rank");
    check(take_pipeline_image_floor(std::span<ImageFloors*>(&floors[0], 1), 0) == 7,
          "a rejected rank list does not consume the valid rank floor");
    check_throws([] { (void)take_pipeline_image_floor(std::span<ImageFloors*>{}, 0); },
                 "an empty rank floor set is rejected");

    std::vector<Part> parts;
    for_each_pipeline_image_part(2, 3072, true,
                                 [&](std::size_t rank, std::optional<std::uint32_t> block) {
                                     parts.emplace_back(rank, block);
                                 });
    const std::array<Part, 6> expected{{
        {0, 0},
        {1, 0},
        {0, 1},
        {1, 1},
        {0, std::nullopt},
        {1, std::nullopt},
    }};
    check(parts.size() == expected.size() &&
              std::equal(parts.begin(), parts.end(), expected.begin()),
          "whole blocks are interleaved rank by rank before both ranks' rest");

    parts.clear();
    for_each_pipeline_image_part(1, 2048, true,
                                 [&](std::size_t rank, std::optional<std::uint32_t> block) {
                                     parts.emplace_back(rank, block);
                                 });
    check(parts.size() == 2 && parts[0] == Part{0, 0} && parts[1] == Part{0, std::nullopt},
          "the single-rank order remains block then rest");

    parts.clear();
    for_each_pipeline_image_part(2, 3072, false,
                                 [&](std::size_t rank, std::optional<std::uint32_t> block) {
                                     parts.emplace_back(rank, block);
                                 });
    check(parts.size() == 2 && parts[0] == Part{0, std::nullopt} &&
              parts[1] == Part{1, std::nullopt},
          "without blocks only the rank-local rest is copied");

    const StagePlan one(10);
    check(pipeline_cache_identity(one).empty(), "single-stage cache identity stays compatible");
    const StagePlan even = StagePlan::even(10, 2);
    const std::array<std::uint32_t, 2> counts{3, 7};
    const StagePlan split =
        StagePlan::from_layer_counts(10, std::span<const std::uint32_t>(counts));
    check(pipeline_cache_identity(even) == "-pp2-5-10", "PP2 identity names its stage boundaries");
    check(pipeline_cache_identity(split) == "-pp2-3-10",
          "explicit PP2 cuts have their own identity");
    check(pipeline_cache_identity(even) != pipeline_cache_identity(split),
          "different pipeline topologies cannot share a cache profile");

    check_throws([] { (void)pipeline_image_layout({}, 10, true); },
                 "an empty rank set is rejected");
    check_throws(
        [] {
            for_each_pipeline_image_part(0, 10, true,
                                         [](std::size_t, std::optional<std::uint32_t>) {});
        },
        "an empty image iteration is rejected");
    const std::array<PipelineImageRank, 1> huge{{
        {std::numeric_limits<std::uint64_t>::max(), 0},
    }};
    check_throws([&] { (void)pipeline_image_layout(huge, 2, true); },
                 "image size overflow is rejected");

    if (failures) { return 1; }
    std::cout << "Mistral 5 pipeline context-image layout and identity checks passed\n";
    return 0;
}
