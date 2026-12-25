#include "models/mistral5/model.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>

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
    } catch (const std::exception&) {
        return;
    }
    std::cerr << "expectation failed: " << label << " (nothing was thrown)\n";
    ++failures;
}

} // namespace

int main() {
    using ninfer::StagePlan;
    using ninfer::models::mistral5::plan_stages;

    const StagePlan one = plan_stages(10, 1);
    check(one.single_stage() && one.layer_count() == 10, "one rank keeps the identity plan");
    check(one.placement(7).stage == 0 && one.placement(7).local == 7,
          "the identity plan preserves local layer indices");

    const StagePlan even = plan_stages(10, 2);
    check(even.stages() == 2 && even.stage_layers(0) == 5 && even.stage_layers(1) == 5,
          "two ranks use an even contiguous split by default");
    check(even.placement(4).stage == 0 && even.placement(5).stage == 1,
          "the even cut assigns layers to their owning rank");
    check(even.crosses_after(4) && !even.crosses_after(5), "only the stage boundary crosses");

    const std::array<std::uint32_t, 2> counts{3, 7};
    const StagePlan split = plan_stages(10, 2, std::span<const std::uint32_t>(counts));
    check(split.stage_begin(0) == 0 && split.stage_end(0) == 3 && split.stage_end(1) == 10,
          "explicit per-rank counts are honored");
    check(split.placement(2).stage == 0 && split.placement(3).stage == 1 &&
              split.placement(9).local == 6,
          "explicit placement and local indices are correct");

    check_throws([] { (void)plan_stages(10, 0); }, "zero ranks are rejected");
    check_throws([] { (void)plan_stages(10, 3); }, "PP2 rejects more than two ranks");
    check_throws([] {
        const std::array<std::uint32_t, 1> counts{10};
        (void)plan_stages(10, 1, std::span<const std::uint32_t>(counts));
    }, "stage counts require two ranks");
    check_throws([] {
        const std::array<std::uint32_t, 1> counts{10};
        (void)plan_stages(10, 2, std::span<const std::uint32_t>(counts));
    }, "one count per rank is required");
    check_throws([] {
        const std::array<std::uint32_t, 2> counts{4, 5};
        (void)plan_stages(10, 2, std::span<const std::uint32_t>(counts));
    }, "counts must cover every layer");
    check_throws([] {
        const std::array<std::uint32_t, 2> counts{0, 10};
        (void)plan_stages(10, 2, std::span<const std::uint32_t>(counts));
    }, "empty stages are rejected");
    check_throws([] { (void)plan_stages(1, 2); }, "more ranks than layers are rejected");

    for (const char* pattern : {ninfer::models::mistral5::Nano::pattern,
                                ninfer::models::mistral5::Flash::pattern}) {
        const std::string text(pattern);
        const auto layers = static_cast<std::uint32_t>(
            text.size() - std::size_t(std::count(text.begin(), text.end(), 'E')));
        const StagePlan plan = plan_stages(layers, 2);
        std::uint32_t covered = 0;
        for (std::size_t stage = 0; stage < plan.stages(); ++stage) {
            check(plan.stage_layers(stage) > 0, "every geometry rank owns a layer");
            covered += plan.stage_layers(stage);
        }
        check(covered == layers && plan.layer_count() == layers,
              "geometry stage ranges cover every stored layer exactly once");
    }

    if (failures) { return 1; }
    std::cout << "Mistral 5 PP2 stage-plan checks passed\n";
    return 0;
}
