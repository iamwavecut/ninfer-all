#include "models/mistral5/model.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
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
    } catch (const std::exception&) {
        return;
    }
    std::cerr << "expectation failed: " << label << " (nothing was thrown)\n";
    ++failures;
}

void check_stage_views() {
    using namespace ninfer;
    using namespace ninfer::models::mistral5;
    Model model;
    model.placement = ExpertResidency::Device;
    const std::array<std::uint32_t, 2> counts{2, 4};
    model.stages = plan_stages(6, 2, std::span<const std::uint32_t>(counts));
    model.coded = true;
    model.coded_values = 999;
    model.embedding = reinterpret_cast<const void*>(0x1);
    model.readout = reinterpret_cast<const void*>(0x2);
    model.norm = reinterpret_cast<const void*>(0x3);
    model.head.data = reinterpret_cast<const void*>(0x999);
    model.head.coded = true;
    model.head.values = 999;
    model.recurrent = 3;
    model.attention = 2;
    model.routed = 4;
    const std::array<int, 6> banks{0, 1, -1, 2, -1, 3};
    for (std::size_t i = 0; i < 6; ++i) {
        Layer layer;
        layer.kind = i == 0 || i == 3 || i == 5 ? 'M' : (i == 2 ? '-' : '*');
        layer.state = layer.kind == '-' ? -1
                        : layer.kind == 'M' ? (i == 0 ? 0 : (i == 3 ? 1 : 2))
                                            : (i == 1 ? 0 : 1);
        layer.bank = banks[i];
        layer.q.data = reinterpret_cast<const void*>(0x1000 + i);
        layer.q.coded = i == 0;
        layer.q.values = 100 + static_cast<std::int64_t>(i);
        model.layers.push_back(layer);
    }

    auto first = model.stage_view(0);
    auto second = model.stage_view(1);
    check(first.layers.size() == 2 && second.layers.size() == 4,
          "rank-local views contain only their assigned layers");
    check(first.recurrent == 1 && first.attention == 1 && first.routed == 2 &&
              second.recurrent == 2 && second.attention == 1 && second.routed == 2,
          "rank-local recurrent, attention and routed counts are rebased");
    check(first.layers[0].state == 0 && first.layers[0].bank == 0 &&
              first.layers[1].state == 0 && first.layers[1].bank == 1 &&
              second.layers[0].state == -1 && second.layers[0].bank == -1 &&
              second.layers[1].state == 0 && second.layers[1].bank == 0 &&
              second.layers[2].state == 0 && second.layers[2].bank == -1 &&
              second.layers[3].state == 1 && second.layers[3].bank == 1,
          "rank-local state and bank indices are contiguous");
    check(first.embedding == model.embedding && first.head.data == model.head.data &&
              second.embedding == nullptr && second.head.data == nullptr,
          "embedding and head remain only on rank zero");
    check(first.layers[1].q.data == model.layers[1].q.data &&
              second.layers[3].q.data == model.layers[5].q.data,
          "rank-local views preserve immutable weight pointers");
    check(first.coded && first.coded_values == 100 && !second.coded && second.coded_values == 0,
          "coded workspace metadata is rank-local and excludes the remote head");
    check(first.stages == model.stages && second.stages == model.stages,
          "rank-local views retain the global stage plan");
    model.mtp.emplace();
    model.mtp->layer.kind = '*';
    model.mtp->layer.state = 2;
    model.mtp->layer.bank = 4;
    model.mtp->linear.data = reinterpret_cast<const void*>(0x555);
    model.mtp->linear.coded = true;
    model.mtp->linear.values = 500;
    model.mtp->head.emplace();
    model.mtp->head->payload = reinterpret_cast<const void*>(0x888);
    model.vision.emplace();
    model.vision->patch.data = reinterpret_cast<const void*>(0x777);
    model.vision->patch.coded = true;
    model.vision->patch.values = 700;
    auto featured_first = model.stage_view(0);
    auto featured_second = model.stage_view(1);
    check(featured_first.mtp && featured_first.vision && !featured_second.mtp &&
              !featured_second.vision,
          "rank zero owns MTP and Vision while rank one omits them");
    check(featured_first.mtp->layer.state == 1 && featured_first.mtp->layer.bank == 2 &&
              featured_first.attention == 2 && featured_first.routed == 3 &&
              featured_second.attention == 1 && featured_second.routed == 2,
          "MTP cache and bank indices follow the rank-local target layers");
    check(featured_first.mtp->head && featured_first.mtp->head->payload ==
                  model.mtp->head->payload &&
              featured_first.vision->patch.data == model.vision->patch.data,
          "MTP and Vision weight pointers are preserved on rank zero");
    check(featured_first.coded_values == 700 && !featured_second.coded,
          "feature workspace metadata is rank-local");
    check_throws([&] { (void)model.stage_view(2); }, "a rank past the plan is rejected");
}

void check_stage_expert_banks() {
    using namespace ninfer;
    using namespace ninfer::models::mistral5;
    Model model;
    model.placement = ExpertResidency::Host;
    const std::array<std::uint32_t, 2> counts{2, 2};
    model.stages    = plan_stages(4, 2, std::span<const std::uint32_t>(counts));
    model.routed    = 4;
    model.banks.resize(4);
    for (std::size_t i = 0; i < model.banks.size(); ++i) {
        auto& experts = model.banks[i].delivery.experts;
        experts.resize(2);
        for (auto& blobs : experts) { blobs.resize(2); }
        experts[0][0].bytes = 100 + i;
        experts[0][1].bytes = 200 + i;
    }
    const std::array<int, 4> banks{0, -1, 1, 2};
    for (std::size_t i = 0; i < banks.size(); ++i) {
        Layer layer;
        layer.kind = '-';
        layer.bank = banks[i];
        model.layers.push_back(layer);
    }
    model.mtp.emplace();
    model.mtp->layer.kind = '*';
    model.mtp->layer.state = 0;
    model.mtp->layer.bank  = 3;

    auto first  = model.stage_view(0);
    auto second = model.stage_view(1);
    check(first.banks.size() == 2 && second.banks.size() == 2,
          "each stage view owns only its target and rank-zero MTP banks");
    check(first.bank_sources == std::vector<std::size_t>{0, 3} &&
              second.bank_sources == std::vector<std::size_t>{1, 2},
          "stage bank maps retain global profile and statistics positions");
    check(first.banks[0].delivery.experts[0][0].bytes == 100 &&
              first.banks[1].delivery.experts[0][0].bytes == 103 &&
              second.banks[0].delivery.experts[0][0].bytes == 101 &&
              second.banks[1].delivery.experts[0][0].bytes == 102,
          "stage delivery sources are the selected global banks");
    check(first.layers[0].bank == 0 && first.layers[1].bank == -1 &&
              first.mtp->layer.bank == 1 && second.layers[0].bank == 0 &&
              second.layers[1].bank == 1,
          "stage delivery layer indices are contiguous after bank selection");

    model.banks.pop_back();
    check_throws([&] { (void)model.stage_view(0); },
                 "a stage view rejects incomplete global bank metadata");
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

    check_stage_views();
    check_stage_expert_banks();
    if (failures) { return 1; }
    std::cout << "Mistral 5 PP2 stage-plan and rank-view checks passed\n";
    return 0;
}
