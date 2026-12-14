#include "models/qwen4_exp/kv_pages.h"

#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <vector>

using ninfer::models::qwen4_exp::KvPages;

int main() {
    KvPages pool;
    pool.allocate(4, 8);
    const auto check = [](bool ok) {
        if (!ok) { throw std::runtime_error("shared KV page invariant failed"); }
    };
    const auto no_copy = [](auto, auto) { throw std::runtime_error("unexpected page copy"); };
    auto prefix = pool.capture(0, 5);
    for (unsigned s = 1; s < 4; ++s) {
        pool.remap(s, pool.resident(prefix), &prefix, false, no_copy);
        check(std::equal(pool.row(s).begin(), pool.row(s).begin() + 5, pool.row(0).begin()));
        for (unsigned t = 0; t < s; ++t) { check(pool.row(s)[5] != pool.row(t)[5]); }
    }
    check(pool.shared() == 15);
    // The writer is the first to branch, inside page 2. Readers still see all five pages.
    int copies = 0;
    pool.remap(0, 2, nullptr, true, [&](auto from, auto to) {
        check(from == 2 && to != from);
        ++copies;
    });
    check(copies == 1 && pool.row(0)[2] != 2 && pool.resident(prefix) == 5);
    check(pool.shared() == 12);
    for (unsigned s = 1; s < 4; ++s) { pool.remap(s, 0, nullptr, false, no_copy); }
    check(pool.shared() == 0 && pool.resident(prefix) == 2);
    pool.remap(0, 0, nullptr, false, no_copy);
    auto next = pool.capture(0, 5);
    check(pool.resident(prefix) == 0 && pool.resident(next) == 5);
    KvPages other;
    other.allocate(4, 8);
    check(other.resident(next) == 0);
    std::vector<int> owners(32);
    for (unsigned s = 0; s < 4; ++s) {
        for (auto page : pool.row(s)) { check(++owners.at(page) == 1); }
    }
    std::puts("Qwen4 KV pages passed");
    return 0;
}
