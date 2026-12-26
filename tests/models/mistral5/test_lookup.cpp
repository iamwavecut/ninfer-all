#include "models/mistral5/pipeline_trail.h"
#include "models/qwen3_5/program/ngram_proposer.h"
#include "product/speculative_options.h"
#include "runtime/contract/draft_round.h"
#include "runtime/contract/lookup_draft.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <span>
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
    using namespace ninfer;
    using namespace ninfer::models::mistral5;
    using ninfer::models::qwen3_5::detail::NgramProposer;

    const auto rebased = pipeline_trail_layout(200, 100, 1000, 40, 400, 2);
    check(rebased.offset == 80 && rebased.stride == 40,
          "rank-local trail offset follows row number, not byte offset");
    check(pipeline_trail_layout(300, 100, 1000, 40, 400, 2).offset == 120,
          "wide verification keeps all rollback rows in range");
    check_throws([] { (void)pipeline_trail_layout(150, 100, 1000, 40, 400, 1); },
                 "misaligned parent trail is rejected");
    check_throws([] { (void)pipeline_trail_layout(0, 0, 1000, 40, 400, 1); },
                 "zero parent stride is rejected");
    check_throws([] { (void)pipeline_trail_layout(0, 100, 100, 40, 400, 2); },
                 "parent capacity covers every rollback row");
    check_throws([] { (void)pipeline_trail_layout(0, 100, 1000, 40, 40, 2); },
                 "child capacity covers every rollback row");
    check_throws([] {
        (void)pipeline_trail_layout(2, 1, 10, std::numeric_limits<std::size_t>::max(),
                                    std::numeric_limits<std::size_t>::max(), 0);
    }, "child offset overflow is rejected");

    SpeculativeOptions speculative;
    speculative.lookup_ngram = 8;
    const auto widths = runtime::lookup_widths(speculative, 7, 7, "test");
    check(widths.copies == 7 && widths.rows == 7, "default lookup width is preserved");
    const auto pp2_widths = runtime::lookup_widths(speculative, 31, 7, "test");
    check(pp2_widths.copies == 7 && pp2_widths.rows == 31,
          "PP2 rows use the wide verification without widening copies");
    speculative.lookup_draft_tokens = 3;
    const auto narrow = runtime::lookup_widths(speculative, 7, 7, "test");
    check(narrow.copies == 3 && narrow.rows == 3, "explicit lookup width is preserved");
    check(runtime::verification_rows(8, 7) == 7 && runtime::verification_rows(8, 15) == 15,
          "verification trail sizing includes the widest drafting source");
    SpeculativeOptions defaulted;
    defaulted.backend = SpeculativeBackend::Mtp;
    product::apply_default_draft_widths(defaulted, false, false);
    check(defaulted.ngram_draft_tokens == 15, "MTP defaults the n-gram width to 15");
    SpeculativeOptions disabled;
    disabled.backend             = SpeculativeBackend::Mtp;
    disabled.ngram_draft_tokens = 0;
    product::apply_default_draft_widths(disabled, false, true);
    check(disabled.ngram_draft_tokens == 0, "explicit zero disables default n-gram drafting");

    std::vector<int> source(256);
    std::iota(source.begin(), source.end(), 100);
    NgramProposer proposer(256, 1024);
    proposer.ingest(source);
    const auto history = std::span<const int>(source).first(64);
    const auto match = proposer.propose_for_round(history, 15, 2, 12);
    check(match.tokens.size() == 15, "n-gram round fills its copy window");
    check(std::equal(match.tokens.begin(), match.tokens.end(), source.begin() + 64),
          "n-gram round preserves source order");
    check(proposer.propose_for_round(history, 0, 2, 12).tokens.empty(),
          "zero n-gram width disables proposals");
    check(proposer.propose_for_round(history, 15, 2, 1000).tokens.empty(),
          "match threshold is enforced");

    if (failures) { return 1; }
    std::cout << "Mistral 5 PP2 lookup and trail checks passed\n";
    return 0;
}
