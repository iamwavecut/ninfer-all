#include "runtime/prefix_cache/block_hash.h"
#include "runtime/prefix_cache/block_prefix_tree.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <span>
#include <stdexcept>
#include <vector>

namespace {

int failures = 0;

void check(bool condition, const char* label) {
    if (condition) { return; }
    std::cerr << "expectation failed: " << label << "\n";
    ++failures;
}

std::vector<ninfer::TokenId> tokens(std::size_t count, ninfer::TokenId first) {
    std::vector<ninfer::TokenId> out(count);
    for (std::size_t i = 0; i < count; ++i) { out[i] = first + static_cast<ninfer::TokenId>(i); }
    return out;
}

std::vector<std::uint64_t> hashes(const std::vector<ninfer::TokenId>& input) {
    return ninfer::runtime::prefix_cache::block_lookup_hashes(
        input, std::span<const std::uint64_t>{});
}

} // namespace

int main() {
    using namespace ninfer;
    using namespace ninfer::runtime::prefix_cache;

    const auto system = tokens(2 * kBlockTokens, 100);
    auto with_a       = system;
    const auto tail_a = tokens(kBlockTokens, 1000);
    with_a.insert(with_a.end(), tail_a.begin(), tail_a.end());
    auto with_b       = system;
    const auto tail_b = tokens(kBlockTokens, 2000);
    with_b.insert(with_b.end(), tail_b.begin(), tail_b.end());
    auto with_c       = system;
    const auto tail_c = tokens(kBlockTokens, 3000);
    with_c.insert(with_c.end(), tail_c.begin(), tail_c.end());

    BlockPrefixTree tree;
    check(tree.longest_prefix(std::span<const std::uint64_t>{}) == 0,
          "an empty index has no prefix");
    tree.insert(hashes(with_a));
    tree.insert(hashes(with_b));
    tree.insert(hashes(with_a)); // duplicate paths do not change lookup
    check(tree.longest_prefix(hashes(with_a)) == 3 * kBlockTokens,
          "a complete indexed prompt matches");
    check(tree.longest_prefix(hashes(with_c)) == 2 * kBlockTokens,
          "a shared system prefix survives divergent tool tails");
    check(tree.longest_prefix(hashes(system)) == 2 * kBlockTokens,
          "a prompt ending at a trie node matches");

    auto partial = system;
    partial.resize(kBlockTokens - 1);
    partial.push_back(9999);
    check(tree.longest_prefix(hashes(partial)) == 0,
          "a divergent partial first block is not a hit");
    check(tree.longest_prefix(hashes(tokens(kBlockTokens - 1, 100))) == 0,
          "a partial block alone has no score");
    check(tree.longest_prefix(hashes(tokens(kBlockTokens, 9000))) == 0,
          "an unrelated block has no score");

    tree.clear();
    check(tree.longest_prefix(hashes(with_a)) == 0, "clear removes every path");

    const std::array<std::uint32_t, 3> zero{0, 0, 0};
    check(cache_aware_choice(zero) == 0, "zero scores retain FIFO");
    const std::array<std::uint32_t, 3> tied{64, 128, 128};
    check(cache_aware_choice(tied) == 1, "equal cache benefits retain FIFO");
    const std::array<std::uint32_t, 3> later{0, 192, 64};
    check(cache_aware_choice(later) == 1, "a later cached request can go first");
    bool empty_rejected = false;
    try {
        (void)cache_aware_choice(std::span<const std::uint32_t>{});
    } catch (const std::invalid_argument&) {
        empty_rejected = true;
    }
    check(empty_rejected, "an empty admission set is rejected");

    if (failures) { return 1; }
    std::cout << "Mistral 5 PP2 prefix scheduling checks passed\n";
    return 0;
}
