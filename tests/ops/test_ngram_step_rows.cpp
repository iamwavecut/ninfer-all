// ngram_embed_step_rows against rows of 96 symbols encoded bit by bit here: random canonical codes
// of 1 to 12 bits in every code table, a row that fills its 96 bytes to the last bit and one of the
// shortest codes, raw rows of every finite E4M3 code, anything between a row and its table number,
// one row and thousands; and the refusal of lengths that are no prefix code.
#include "ninfer/ops/ngram_rows.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

constexpr int kSymbols = ops::kNgramStepSymbols, kWidth = ops::kNgramStepWidth;

double decode_e4m3(std::uint8_t code) {
    const int exponent     = (code >> 3) & 0xf;
    const int mantissa     = code & 0x7;
    const double magnitude = exponent == 0 ? std::ldexp(mantissa / 8.0, -6)
                                           : std::ldexp(1.0 + mantissa / 8.0, exponent - 7);
    return code >> 7 ? -magnitude : magnitude;
}

struct Codes {
    std::vector<std::uint8_t> lengths = std::vector<std::uint8_t>(8 * kSymbols);
    std::vector<float> values         = std::vector<float>(8 * kSymbols);
    std::vector<int> words            = std::vector<int>(8 * kSymbols); // each symbol's code
};

// The words of the lengths by the rule of the format: ascending by length, then by symbol.
void assign_words(Codes& codes, int table) {
    std::vector<int> order(kSymbols);
    std::iota(order.begin(), order.end(), 0);
    const auto* lengths = codes.lengths.data() + table * kSymbols;
    std::stable_sort(order.begin(), order.end(),
                     [&](int a, int b) { return lengths[a] < lengths[b]; });
    int word = 0, last = 0;
    for (const int symbol : order) {
        if (lengths[symbol] == 0) { continue; }
        word <<= lengths[symbol] - last;
        last                                   = lengths[symbol];
        codes.words[table * kSymbols + symbol] = word++;
    }
}

Codes random_codes(std::mt19937& random) {
    Codes codes;
    std::uniform_real_distribution<float> value(-448.0F, 448.0F);
    for (auto& v : codes.values) { v = value(random); }
    for (int table = 0; table < 8; ++table) {
        std::vector<int> leaves{1, 1}; // code lengths of a full tree
        // Table 0 has 8 bits a symbol; the others differ in symbols and depth.
        if (table == 0) { leaves.assign(kSymbols, 8); }
        const std::size_t count =
            table == 0 ? kSymbols : std::size_t(3 + random() % (kSymbols - 2));
        while (leaves.size() < count) {
            // Mostly the deepest leaves, so that codes of 12 bits stand beside ones of 1 and 2.
            std::size_t at = random() % leaves.size();
            if (random() % 3 != 0) { at = leaves.size() - 1; }
            if (leaves[at] == ops::kNgramStepCodeBits) {
                at = std::size_t(std::min_element(leaves.begin(), leaves.end()) - leaves.begin());
            }
            const int depth = ++leaves[at];
            leaves.push_back(depth);
        }
        std::vector<int> symbols(kSymbols);
        std::iota(symbols.begin(), symbols.end(), 0);
        std::shuffle(symbols.begin(), symbols.end(), random);
        for (std::size_t i = 0; i < leaves.size(); ++i) {
            codes.lengths[table * kSymbols + symbols[i]] = static_cast<std::uint8_t>(leaves[i]);
        }
        assign_words(codes, table);
    }
    return codes;
}

int run(int heads, int tokens, std::uint32_t seed) {
    std::mt19937 random(seed);
    const Codes codes = random_codes(random);
    const int rows    = heads * tokens;
    std::vector<std::uint8_t> staged(std::size_t(rows) * ops::kNgramStepRowBytes);
    std::vector<double> expected(std::size_t(rows) * kWidth);
    int raw_rows = 0, full_rows = 0;
    for (int r = 0; r < rows; ++r) {
        std::uint8_t* row = staged.data() + std::size_t(r) * ops::kNgramStepRowBytes;
        double* out       = expected.data() + std::size_t(r) * kWidth;
        const int table   = r % 8;
        for (int i = 0; i < ops::kNgramStepRowBytes; ++i) {
            row[i] = static_cast<std::uint8_t>(random());
        }
        std::vector<int> known;
        for (int s = 0; s < kSymbols; ++s) {
            if (codes.lengths[table * kSymbols + s] != 0) { known.push_back(s); }
        }
        std::stable_sort(known.begin(), known.end(), [&](int a, int b) {
            return codes.lengths[table * kSymbols + a] < codes.lengths[table * kSymbols + b];
        });
        // Row by row: any symbols, only the shortest codes, mostly short ones.
        const std::size_t pick = r % 3 == 0   ? known.size()
                                 : r % 3 == 1 ? std::size_t(1)
                                              : std::max<std::size_t>(1, known.size() / 4);
        std::vector<int> symbols(kWidth);
        int bits = 0;
        for (auto& symbol : symbols) {
            symbol = known[random() % pick];
            bits += codes.lengths[table * kSymbols + symbol];
        }
        if (bits > 8 * kWidth || r % 11 == 10) {
            ++raw_rows;
            row[kWidth] = static_cast<std::uint8_t>(ops::kNgramStepRaw | table);
            for (int i = 0; i < kWidth; ++i) {
                std::uint8_t code = static_cast<std::uint8_t>(raw_rows * kWidth + i);
                if ((code & 0x7f) == 0x7f) { code ^= 1; } // NaN
                row[i] = code;
                out[i] = decode_e4m3(code);
            }
            continue;
        }
        full_rows += bits == 8 * kWidth;
        row[kWidth] = static_cast<std::uint8_t>(table);
        int at      = 0;
        for (int i = 0; i < kWidth; ++i) {
            const int length = codes.lengths[table * kSymbols + symbols[i]];
            const int word   = codes.words[table * kSymbols + symbols[i]];
            for (int b = length - 1; b >= 0; --b, ++at) {
                const int shift = 7 - at % 8;
                row[at / 8]     = static_cast<std::uint8_t>((row[at / 8] & ~(1 << shift)) |
                                                            (((word >> b) & 1) << shift));
            }
            out[i] = codes.values[table * kSymbols + symbols[i]];
        }
    }
    const std::vector<std::uint32_t> table = ops::ngram_step_table(codes.lengths, codes.values);
    GuardedDeviceBuffer d_rows(staged.size()), d_table(table.size() * 4),
        d_out(expected.size() * 4);
    d_rows.copy_from_host(staged.data(), staged.size());
    d_table.copy_from_host(table.data(), table.size() * 4);
    Tensor t_rows(d_rows.data(), DType::U8, {ops::kNgramStepRowBytes, rows});
    Tensor t_table(d_table.data(), DType::I32, {ops::kNgramStepTableWords});
    Tensor t_out(d_out.data(), DType::FP32, {heads * kWidth, tokens});
    ops::ngram_embed_step_rows(t_rows, t_table, heads, t_out, nullptr);
    cuda_synchronize();
    const auto values = from_device<float>(d_out.data(), expected.size());
    const std::vector<double> got(values.begin(), values.end());
    int failures =
        verify_pointwise("ngram step rows of " + std::to_string(rows), got, expected, {0.0, 0.0});
    if (rows > 1000 && (raw_rows == 0 || full_rows == 0)) {
        std::cerr << "no raw row or none that fills its bytes among " << rows << '\n';
        ++failures;
    }
    failures += d_rows.verify_guards("ngram step rows input");
    failures += d_table.verify_guards("ngram step rows table");
    failures += d_out.verify_guards("ngram step rows output");
    return failures;
}

int run_refusals() {
    int failures      = 0;
    const auto refuse = [&](auto&& change, const char* what) {
        std::mt19937 random(5U);
        Codes codes = random_codes(random);
        change(codes);
        try {
            (void)ops::ngram_step_table(codes.lengths, codes.values);
        } catch (const std::invalid_argument&) { return; }
        std::cerr << "ngram_step_table accepted " << what << '\n';
        ++failures;
    };
    refuse([](Codes& c) { c.lengths[kSymbols + 3] = 13; }, "a code of 13 bits");
    refuse([](Codes& c) { std::fill_n(c.lengths.begin(), 3, std::uint8_t(1)); }, "no prefix code");
    refuse([](Codes& c) { c.lengths.pop_back(); }, "a short table");
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    int failures = 0;
    failures += run(16, 1, 8100U);
    failures += run(1, 1, 8101U);
    failures += run(16, 9, 8102U);
    failures += run(16, 2048, 8103U);
    failures += run_refusals();
    std::cout << (failures == 0 ? "PASS" : "FAIL") << " ngram_embed_step_rows\n";
    return failures == 0 ? 0 : 1;
}
