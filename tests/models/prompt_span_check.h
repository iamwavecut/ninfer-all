#pragma once

// A prompt span (a forward() of more than prefill_chunk tokens, Executor::prompt_step) on a family
// executor with host or disk experts: one call runs its chunks block by block, so each block's
// missing experts cross the bus once for all of them, and each chunk computes the bits it would in
// a call of its own. After a history longer than the attention window, a span whose last chunk is
// wide and one whose last chunk has vector width (its rows in q8_1) leave the logit row, the
// sequence's position and the decode step after them that the same chunks leave one call after
// another, bit for bit, and copy fewer expert bytes to the device than those chunks.

#include "shared_prompt_check.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::test {

// Returns the number of failed expectations. `history` and the spans fit the executor's
// max_context; `chunk` is its prefill_chunk.
template <typename Executor>
int prompt_span_check(Executor& executor, std::uint32_t history, std::uint32_t chunk) {
    int failures      = 0;
    const auto expect = [&](bool ok, const std::string& what) {
        if (!ok) {
            std::cerr << "FAIL " << what << '\n';
            ++failures;
        }
    };
    const std::uint32_t step = executor.prompt_step();
    std::cout << "prompt step " << step << " tokens, chunk " << chunk << '\n';
    expect(step > chunk, "the executor runs prompt spans");
    if (step <= chunk) { return failures; }
    const std::array<std::uint32_t, 2> lengths{std::min(step, 3 * chunk + 37),
                                               std::min(step, 2 * chunk + 5)};
    const std::vector<std::int32_t> before = wide_tokens(history, 77);
    const std::int32_t next                = wide_tokens(1, 301)[0];
    struct Result {
        std::vector<float> logits, decoded;
        std::uint32_t position = 0;
        std::uint64_t copied   = 0; // expert bytes the prompt copied to the device
    };
    for (std::size_t i = 0; i < lengths.size(); ++i) {
        const std::vector<std::int32_t> prompt = wide_tokens(lengths[i], 400 + std::uint32_t(i));
        const auto run = [&](bool span) {
            executor.reset(0);
            const std::span<const std::int32_t> past(before);
            for (std::size_t at = 0; at < past.size(); at += chunk) {
                executor.forward(0, past.subspan(at, std::min<std::size_t>(chunk, past.size() - at)),
                                 0);
            }
            const std::span<const std::int32_t> tokens(prompt);
            const std::uint64_t copied = executor.expert_stats().copied_bytes;
            if (span) {
                executor.forward(0, tokens, 1);
            } else {
                for (std::size_t at = 0; at < tokens.size(); at += chunk) {
                    const std::size_t n = std::min<std::size_t>(chunk, tokens.size() - at);
                    executor.forward(0, tokens.subspan(at, n), at + n == tokens.size() ? 1 : 0);
                }
            }
            Result r;
            r.logits   = shared_logits(executor, 1)[0];
            r.copied   = executor.expert_stats().copied_bytes - copied;
            r.position = executor.position(0);
            const std::array<std::uint32_t, 1> rows{0};
            executor.decode(rows, std::span<const std::int32_t>(&next, 1));
            r.decoded = shared_logits(executor, 1)[0];
            return r;
        };
        const Result spanned = run(true), chunked = run(false);
        const std::string what = "a span of " + std::to_string(lengths[i]) + " tokens";
        expect(spanned.position == history + lengths[i] && chunked.position == spanned.position,
               what + " ends at its last token");
        expect(spanned.logits == chunked.logits, what + ": its logit row equals the chunks'");
        expect(spanned.decoded == chunked.decoded,
               what + ": the decode step after it equals the chunks'");
        // Each chunk routes to nearly every expert; the span copies a layer's misses once.
        expect(4 * spanned.copied < 3 * chunked.copied,
               what + ": copies fewer expert bytes than its chunks one after another");
        std::cout << what << " after " << history << ": logits "
                  << (spanned.logits == chunked.logits ? "equal" : "differ") << ", next decode "
                  << (spanned.decoded == chunked.decoded ? "equal" : "differ") << ", copied "
                  << (spanned.copied >> 20) << " MiB against " << (chunked.copied >> 20)
                  << " MiB chunk by chunk\n";
    }
    return failures;
}

// Prompts of 9 to 100 tokens on a family executor with host experts: the CPU computes a
// share of the experts the cache lacks, as in a decode step, in the prompts themselves for up to 64
// tokens. The logit row and the decode step
// after it are the same bits with every missing expert on the CPU and with nine of ten copied to
// the device, in an empty cache and beside what other prompts left in it. `make(share)` gives an
// executor that copies `share` of the missing experts; one exists at a time.
template <typename Make>
int short_prompt_check(Make&& make) {
    int failures = 0;
    const std::array<std::uint32_t, 5> lengths{9, 17, 33, 64, 100};
    const std::int32_t next = wide_tokens(1, 302)[0];
    const auto run          = [&](float share) {
        auto executor = make(share);
        std::vector<std::vector<float>> rows;
        std::uint64_t in_prompts = 0; // the CPU's experts in the prompts of up to 64 tokens
        const auto read          = [&](std::uint32_t length) {
            executor->reset(0);
            const std::uint64_t before = executor->expert_stats().cpu_experts;
            executor->forward(0, wide_tokens(length, 500 + length), 1);
            rows.push_back(shared_logits(*executor, 1)[0]);
            if (length <= 64) { in_prompts += executor->expert_stats().cpu_experts - before; }
            const std::array<std::uint32_t, 1> row{0};
            executor->decode(row, std::span<const std::int32_t>(&next, 1));
            rows.push_back(shared_logits(*executor, 1)[0]);
        };
        for (const std::uint32_t length : lengths) { read(length); }
        for (std::size_t i = lengths.size(); i-- > 0;) { read(lengths[i]); }
        const auto stats = executor->expert_stats();
        std::cout << "short prompts, " << share << " of the misses copied: " << stats.cpu_experts
                  << " experts on the CPU, " << in_prompts << " of them in prompts of up to 64"
                  << " tokens, " << (stats.copied_bytes >> 20) << " MiB copied\n";
        return std::pair{std::move(rows), in_prompts};
    };
    const auto [cpu, most]     = run(0.0F);
    const auto [copied, fewer] = run(0.9F);
    const auto expect          = [&](bool ok, const std::string& what) {
        if (!ok) {
            std::cerr << "FAIL " << what << '\n';
            ++failures;
        }
    };
    expect(most > fewer && fewer > 0, "the CPU computes the share of a short prompt it is given");
    for (std::size_t i = 0; i < lengths.size(); ++i) {
        const std::string what = "a prompt of " + std::to_string(lengths[i]) + " tokens";
        const std::size_t back = 2 * (2 * lengths.size() - 1 - i);
        for (std::size_t j = 0; j < 2; ++j) {
            const auto& first = cpu[2 * i + j];
            expect(first == copied[2 * i + j] && first == cpu[back + j] &&
                       first == copied[back + j],
                   what + (j == 0 ? ": the same logits" : ": the same decode step") +
                       " for either share and in any cache");
        }
    }
    return failures;
}

} // namespace ninfer::test
