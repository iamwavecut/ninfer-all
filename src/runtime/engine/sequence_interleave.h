#pragma once

#include "ninfer/base.h"
#include "runtime/engine/prefill_policy.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>

namespace ninfer::runtime {

// A prompt step of this length or less may advance between another prompt's layers.
inline constexpr std::uint32_t kBetweenPromptTokens = 8192;
inline constexpr std::uint32_t kBetweenStepTokens   = 2048;

// The most tokens a prompt may have left for its next step to share a pass with other prompts'.
// Such a pass does not pause, so with pauses a longer prompt reads on its own: beside a decoding
// request from kBetweenStepTokens, otherwise from one prompt chunk.
[[nodiscard]] constexpr std::uint32_t shared_pass_tokens(bool interleave, bool decoding,
                                                         std::uint32_t chunk) {
    if (!interleave) { return std::numeric_limits<std::uint32_t>::max(); }
    return decoding ? std::min(chunk, kBetweenStepTokens) : chunk;
}

// What a family executor offers the shared prompt interleaver. The seam keeps the family-specific
// memory work in the executor and the scheduling decisions here, where host tests can drive them
// with a mock executor.
template <class Executor>
struct InterleaveTraits {
    static constexpr bool kPauses = requires { typename Executor::Between; };
    static constexpr std::uint32_t kLendTokens = []() constexpr -> std::uint32_t {
        if constexpr (requires { Executor::kLendTokens; }) {
            return Executor::kLendTokens;
        } else {
            return 0;
        }
    }();
    static constexpr bool kHasKeptTokens = requires(const Executor& executor) {
        executor.kept_tokens();
    };
    static constexpr bool kHasBackBytes = requires(const Executor& executor) {
        executor.back_bytes(std::uint32_t{0}, std::uint32_t{0});
    };
    static constexpr bool kHasHeadroom = requires(const Executor& executor) {
        executor.can_map(std::size_t{0});
        executor.back_bytes(std::uint32_t{0}, std::uint32_t{0});
    };

    [[nodiscard]] static constexpr std::uint32_t kept_tokens(const Executor& executor) {
        if constexpr (kPauses && kHasKeptTokens) { return executor.kept_tokens(); }
        return 0;
    }

    // A prompt step between another prompt's layers stays within the executor's kept memory and
    // never grows into another span. A family without kept_tokens() still gets the hard 2048 cap.
    [[nodiscard]] static constexpr std::uint32_t between_step_limit(std::uint32_t step,
                                                                    const Executor& executor) {
        step = std::min(step, kBetweenStepTokens);
        if constexpr (kPauses && kHasKeptTokens) {
            step = std::min(step, executor.kept_tokens());
        }
        return step;
    }

    // A step of `tokens` of a plain prompt pauses between its layers when the option is on and
    // another request is decoding, or when it is wider than the executor's kept memory. A step
    // inside another pause, a lone slot, media, a non-plain prompt, and a step below kLendTokens
    // never pause.
    [[nodiscard]] static constexpr bool interleaves(bool enabled, bool between,
                                                    std::size_t slot_count, bool plain,
                                                    bool has_media, std::uint32_t tokens,
                                                    bool other_decoding,
                                                    const Executor& executor) {
        if constexpr (!kPauses) {
            return false;
        } else {
            if (!enabled || between || slot_count <= 1 || !plain || has_media ||
                tokens < kLendTokens) {
                return false;
            }
            return other_decoding || tokens > kept_tokens(executor);
        }
    }
};

// Prompt call shapes the shared scheduler dispatches to; the order matches SequenceCore::forward.
enum class PromptCallShape : std::uint8_t {
    WholeUnits,
    NextPromptCall,
    CarriesImages,
    StateAt,
    ThreeArg,
};

template <class Instance>
[[nodiscard]] constexpr PromptCallShape prompt_call_shape() {
    using Executor = typename Instance::Executor;
    if constexpr (requires { &Instance::forward_units; }) {
        return PromptCallShape::WholeUnits;
    } else if constexpr (requires { typename Instance::NextPromptCall; }) {
        return PromptCallShape::NextPromptCall;
    } else if constexpr (requires { typename Instance::ImageRows; }) {
        return PromptCallShape::CarriesImages;
    } else if constexpr (requires(Executor& executor, std::span<const TokenId> chunk,
                                  std::uint32_t rows, std::uint32_t state) {
                             executor.forward(std::uint32_t{0}, chunk, rows, state);
                         }) {
        return PromptCallShape::StateAt;
    } else {
        return PromptCallShape::ThreeArg;
    }
}

// A pause callback exists only when the scheduler decided to pause; option-off paths construct no
// Between object at all.
template <class Between, class Handler>
[[nodiscard]] std::optional<Between> make_between(bool pause, Handler&& handler) {
    if (!pause) { return std::nullopt; }
    return Between(std::forward<Handler>(handler));
}

// Pause state of one SequenceCore worker. A prompt step waits for its decode rounds whether it
// pauses or not (SequenceCore::decode_rounds_before), a short prompt's step at a pause too, and the
// rounds that run between its layers count towards the next step's: the decoding requests are never
// behind what they had without the pauses, and the prompt pays only for the rounds inside its last
// step and for the short prompts that go first. The rounds keep the decoding requests' tokens coming
// and no more: a round inside a step runs beside an expert cache that has lent the step its memory,
// and a prompt of one step waits for every one of them.
struct InterleaveState {
    using Clock = std::chrono::steady_clock;
    // The step runs at least this many times as long as the last round before the next one.
    static constexpr int kStepPerRound = 3;

    bool between = false;
    bool between_decode_error = false;
    double round_due = 0.0;     // the part of a round that the layers since the last one have earned
    Clock::time_point resumed;  // when the step began, or went on after a round
    Clock::duration round{};    // the last round's time

    void begin_prompt_step(Clock::time_point now) noexcept {
        round_due = 0.0;
        resumed   = now;
    }

    void reset_after_recovery() noexcept {
        round_due = 0.0;
        between_decode_error = false;
    }

    // After `share` of the layers of a step that waits for `rounds` decode rounds.
    void paused(double share, std::uint32_t rounds) noexcept {
        round_due = std::min(round_due + share * double(rounds), 1.0);
    }

    [[nodiscard]] bool has_due_round(Clock::time_point now) const noexcept {
        return round_due >= 1.0 - 1e-9 && now - resumed >= kStepPerRound * round;
    }

    // A decode round took from `from` to `to`, inside a step or between two: the last one says how
    // long the next will take, so one slow round (a first graph, cold experts) is soon forgotten.
    void timed_round(Clock::time_point from, Clock::time_point to) noexcept { round = to - from; }

    void ran_round(Clock::time_point to) noexcept {
        round_due = 0.0;
        resumed   = to;
    }

    // Admissions and another prompt's step at a pause are not the paused step's own time.
    void ran_others(Clock::duration time) noexcept { resumed += time; }

    void decode_failed() noexcept {
        round_due = 0.0;
        between_decode_error = true;
    }

    [[nodiscard]] bool consume_decode_error() noexcept {
        if (!between_decode_error) { return false; }
        between_decode_error = false;
        return true;
    }
};

// Whether every ready decoder's next tile fits beside what a paused prompt has borrowed. Families
// without elastic-cache headroom checks have no headroom refusal.
template <class Executor, class Slots, class Ready>
[[nodiscard]] bool between_decode_headroom(const Executor& executor, const Slots& slots,
                                           std::uint32_t max_context,
                                           std::uint32_t widest_drafts,
                                           Ready&& ready_to_decode) {
    if constexpr (!InterleaveTraits<Executor>::kHasHeadroom) {
        return true;
    } else {
        std::size_t need = 0;
        for (std::size_t s = 0; s < slots.size(); ++s) {
            const auto& slot = slots[s];
            if (!ready_to_decode(slot)) { continue; }
            const auto& request = slot.request;
            const std::uint32_t advance = std::max(
                {1U, widest_drafts + 1U, static_cast<std::uint32_t>(request->feed.size())});
            const std::uint32_t end = std::min<std::uint32_t>(
                max_context, request->position + advance);
            const std::size_t bytes =
                executor.back_bytes(static_cast<std::uint32_t>(s), end);
            need = bytes > SIZE_MAX - need ? SIZE_MAX : need + bytes;
        }
        return need == 0 || executor.can_map(need);
    }
}

// Sets `between` for the duration of one pause and restores it on every exit, including throws.
struct BetweenScope {
    bool& flag;
    explicit BetweenScope(bool& flag) : flag(flag) { flag = true; }
    ~BetweenScope() { flag = false; }
    BetweenScope(const BetweenScope&) = delete;
    BetweenScope& operator=(const BetweenScope&) = delete;
};

// Admits queued work at a pause and primes its host images, in the same order as the main loop.
template <class Admit, class Prepare, class Publish>
bool admit_while_paused(bool waiting, Admit&& admit, Prepare&& prepare, Publish&& publish) {
    if (!waiting) { return false; }
    if (!admit()) { return false; }
    prepare();
    publish();
    return true;
}

// A short prompt that advances inside a pause: its own request error ends that prompt; an engine
// error propagates to the paused step's exception handling.
template <class Run, class FailPrompt>
void run_between_prefill(Run&& run, FailPrompt&& fail_prompt) {
    try {
        run();
    } catch (...) {
        fail_prompt(std::current_exception());
    }
}

// A decode step inside a pause: an exception belongs to the decoder, not to the paused prompt, and
// is flagged so the paused prompt's catch block rethrows it without failing the prompt.
template <class State, class Run>
void run_between_decode(State& state, Run&& run) {
    try {
        run();
    } catch (...) {
        state.decode_failed();
        throw;
    }
}

// Wraps the paused prompt's own step: a decode error escapes unchanged; a prompt error is handed
// to the prompt's fail path.
template <class State, class Run, class FailPrompt>
void run_prompt_step(State& state, Run&& run, FailPrompt&& fail_prompt) {
    try {
        run();
    } catch (...) {
        if (state.consume_decode_error()) { throw; }
        fail_prompt(std::current_exception());
    }
}

} // namespace ninfer::runtime
