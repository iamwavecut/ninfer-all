#include "models/mistral5/pipeline_experts.h"

#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>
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

} // namespace

int main() {
    using namespace ninfer::models;
    using namespace ninfer::models::mistral5;

    const ExpertRouteCounts global{{1, 2}, {3, 4}, {5, 6}, {7, 8}};
    const std::array<std::size_t, 2> first_sources{0, 3};
    const auto first = pipeline_expert_profile(global, first_sources);
    check(first == ExpertRouteCounts{{1, 2}, {7, 8}},
          "a stage profile selects exactly its global banks");
    check(pipeline_expert_profile(global, std::span<const std::size_t>{}).empty(),
          "a stage without experts has an empty profile");
    check_throws([&] {
        const std::array<std::size_t, 1> bad{4};
        (void)pipeline_expert_profile(global, bad);
    }, "a profile bank past the global model is rejected");

    ExpertRouteCounts out(4, std::vector<std::uint64_t>(2, 0));
    std::vector<unsigned char> seen(out.size(), 0);
    merge_pipeline_expert_totals(out, first_sources, ExpertRouteCounts{{9, 10}, {11, 12}}, seen);
    const std::array<std::size_t, 2> second_sources{1, 2};
    merge_pipeline_expert_totals(out, second_sources, ExpertRouteCounts{{13, 14}, {15, 16}}, seen);
    check(out == ExpertRouteCounts{{9, 10}, {13, 14}, {15, 16}, {11, 12}},
          "both stages restore route counts to global bank order");
    check(seen == std::vector<unsigned char>{1, 1, 1, 1},
          "every global bank is claimed once");

    check_throws([&] {
        merge_pipeline_expert_totals(out, first_sources, ExpertRouteCounts{{1, 2}, {3, 4}}, seen);
    }, "two stages cannot claim one global bank");
    check_throws([&] {
        ExpertRouteCounts wrong_width{{1}};
        const std::array<std::size_t, 1> source{0};
        std::vector<unsigned char> fresh(out.size(), 0);
        merge_pipeline_expert_totals(out, source, wrong_width, fresh);
    }, "a local route row must retain its bank width");
    check_throws([&] {
        const std::array<std::size_t, 1> source{4};
        std::vector<unsigned char> fresh(out.size(), 0);
        merge_pipeline_expert_totals(out, source, ExpertRouteCounts{{1, 2}}, fresh);
    }, "a route bank past the global model is rejected");
    check_throws([&] {
        merge_pipeline_expert_totals(out, first_sources, ExpertRouteCounts{}, seen);
    }, "a route map with the wrong layer count is rejected");

    check(!prompt_chunk_streams(15, 10, 160),
          "a prompt below the grouped-pair boundary keeps the CPU path");
    check(prompt_chunk_streams(16, 10, 160),
          "a prompt at the grouped-pair boundary streams its experts");
    check(!prompt_chunk_streams(159, 1, 160) && prompt_chunk_streams(160, 1, 160),
          "the streaming boundary follows routes rather than a fixed token count");
    check(!prompt_chunk_streams(0, 10, 160) && !prompt_chunk_streams(-1, 10, 160) &&
              !prompt_chunk_streams(16, 0, 160) && !prompt_chunk_streams(16, 10, 0),
          "invalid prompt dimensions never request streaming");

    if (failures) { return 1; }
    std::cout << "Mistral 5 PP2 expert profile and route-map checks passed\n";
    return 0;
}
