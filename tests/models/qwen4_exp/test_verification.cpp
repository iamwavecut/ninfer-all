#include "models/qwen4_exp/verification.h"

#include <array>
#include <cstdint>
#include <cstdio>

int main() {
    using ninfer::models::qwen4_exp::device_mtp_drafts;
    // Includes the four-row case where three columns per row used a different
    // reduction, and the five-row boundary where the anchors alone exhaust the budget.
    constexpr std::array<std::uint32_t, 8> expected{7, 3, 1, 1, 0, 0, 0, 0};
    for (std::size_t rows = 1; rows <= expected.size(); ++rows) {
        const auto count = device_mtp_drafts(rows, 7);
        if (count != expected[rows - 1] || device_mtp_drafts(rows, 0) != 0 ||
            (rows > 1 && (device_mtp_drafts(rows, 15) + 1) * rows > 8)) {
            std::fprintf(stderr, "Unexpected verification budget for %zu rows\n", rows);
            return 1;
        }
    }
    if (device_mtp_drafts(1, 15) != 15 || device_mtp_drafts(2, 1) != 1) {
        std::fputs("Verification ignored the requested width\n", stderr);
        return 1;
    }
    ninfer::models::qwen4_exp::CopyWindow window;
    if (window.limit(63, 63, 0, 100) != 31) { return 1; }
    window.observe(31, 31);
    if (window.limit(63, 63, 37, 100) != 63 || window.limit(63, 63, 38, 100) != 31 ||
        window.limit(45, 63, 0, 100) != 31 || window.limit(9, 63, 0, 100) != 9 ||
        window.limit(31, 31, 0, 100) != 31) {
        std::fputs("Copy crossed the prompt, ignored a limit or missed a full round\n", stderr);
        return 1;
    }
    window.observe(63, 62);
    if (window.limit(63, 63, 0, 100) != 31) {
        std::fputs("Copy stayed wide after rejection\n", stderr);
        return 1;
    }
    return 0;
}
