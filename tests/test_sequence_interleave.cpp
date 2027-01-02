#include "runtime/engine/sequence_interleave.h"
#include "ninfer/request.h"

#include <cstdint>
#include <chrono>
#include <exception>
#include <functional>
#include <iostream>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

using ninfer::TokenId;
using ninfer::runtime::BetweenScope;
using ninfer::runtime::InterleaveState;
using ninfer::runtime::InterleaveTraits;
using ninfer::runtime::PromptCallShape;
using ninfer::runtime::admit_while_paused;
using ninfer::runtime::between_decode_headroom;
using ninfer::runtime::make_between;
using ninfer::runtime::prompt_call_shape;
using ninfer::runtime::run_between_decode;
using ninfer::runtime::run_between_prefill;
using ninfer::runtime::run_prompt_step;

struct CountingBetween {
    static inline int constructed = 0;
    static inline int invoked     = 0;

    std::function<void(double)> handler;

    CountingBetween() { ++constructed; }
    template <class Handler>
    explicit CountingBetween(Handler&& value) : handler(std::forward<Handler>(value)) {
        ++constructed;
    }
    CountingBetween(const CountingBetween& other) : handler(other.handler) { ++constructed; }
    CountingBetween(CountingBetween&& other) noexcept : handler(std::move(other.handler)) {
        ++constructed;
    }
    ~CountingBetween() = default;
    CountingBetween& operator=(const CountingBetween&) = delete;
    CountingBetween& operator=(CountingBetween&&)      = delete;

    void operator()(double share) {
        ++invoked;
        if (handler) { handler(share); }
    }
};

struct PauseExecutor {
    using Between = std::function<void(double)>;
    static constexpr std::uint32_t kLendTokens = 512;

    std::uint32_t kept = 512;
    std::size_t headroom = 0;

    [[nodiscard]] std::uint32_t kept_tokens() const { return kept; }
    [[nodiscard]] bool can_map(std::size_t bytes) const { return bytes <= headroom; }
    [[nodiscard]] std::size_t back_bytes(std::uint32_t, std::uint32_t) const { return headroom; }
};

struct NoPauseExecutor {
    std::uint32_t kept = 4096;
    [[nodiscard]] std::uint32_t kept_tokens() const { return kept; }
};

struct HeadroomExecutor {
    using Between = std::function<void(double)>;
    static constexpr std::uint32_t kLendTokens = 512;

    struct BackCall {
        std::uint32_t sequence = 0;
        std::uint32_t end      = 0;
    };

    mutable std::vector<BackCall> calls;
    std::size_t bytes    = 100;
    std::size_t capacity = 50;

    [[nodiscard]] std::uint32_t kept_tokens() const { return 512; }
    [[nodiscard]] std::size_t back_bytes(std::uint32_t sequence, std::uint32_t end) const {
        calls.push_back({sequence, end});
        return bytes;
    }
    [[nodiscard]] bool can_map(std::size_t need) const { return need <= capacity; }
};

struct HeadroomRequest {
    std::vector<std::uint32_t> feed;
    std::uint32_t position = 0;
};

struct HeadroomSlot {
    std::shared_ptr<HeadroomRequest> request;
    bool ready = true;
};

struct WholeInstance {
    using Executor = PauseExecutor;
    double forward_units() { return 0.0; }
};
struct NextInstance {
    using Executor = PauseExecutor;
    using NextPromptCall = int;
};
struct NextAndImagesInstance {
    using Executor = PauseExecutor;
    using NextPromptCall = int;
    using ImageRows = int;
};
struct ImagesInstance {
    using Executor = PauseExecutor;
    using ImageRows = int;
};
struct StateAtExecutor {
    void forward(std::uint32_t, std::span<const TokenId>, std::uint32_t, std::uint32_t) {}
};
struct StateAtInstance {
    using Executor = StateAtExecutor;
};
struct ThreeArgExecutor {
    void forward(std::uint32_t, std::span<const TokenId>, std::uint32_t) {}
};
struct ThreeArgInstance {
    using Executor = ThreeArgExecutor;
};

} // namespace

int main() {
    int failures = 0;

    // Option off: no Between callback is created, and a meeting of the thresholds never makes one.
    {
        const int before = CountingBetween::constructed;
        auto off = make_between<CountingBetween>(false, [](double) {});
        failures += check(!off && CountingBetween::constructed == before,
                          "option off constructed a pause callback");
        auto on = make_between<CountingBetween>(true, [](double) {});
        failures += check(on && CountingBetween::constructed > before,
                          "option on did not construct a pause callback");
        if (on) {
            const int invoked = CountingBetween::invoked;
            (*on)(0.25);
            failures += check(CountingBetween::invoked == invoked + 1,
                              "pause callback was not invocable");
        }
        PauseExecutor executor;
        failures += check(!InterleaveTraits<PauseExecutor>::interleaves(
                              false, false, 2, true, false, 4096, true, executor),
                          "option off still allowed a pause");
    }

    // Thresholds, lone-prompt kept memory, and the family capability trait.
    {
        using Traits = InterleaveTraits<PauseExecutor>;
        failures += check(Traits::kPauses && Traits::kLendTokens == 512 && Traits::kHasKeptTokens &&
                              Traits::kHasBackBytes && Traits::kHasHeadroom,
                          "pause executor traits look wrong");
        PauseExecutor executor; // kept_tokens = 512
        failures += check(!Traits::interleaves(true, false, 2, true, false, 511, true, executor),
                          "a step below kLendTokens paused");
        failures += check(Traits::interleaves(true, false, 2, true, false, 512, true, executor),
                          "a busy decoder did not let a 512-token step pause");
        failures += check(!Traits::interleaves(true, false, 2, true, false, 512, false, executor),
                          "a lone prompt paused at kept_tokens");
        failures += check(Traits::interleaves(true, false, 2, true, false, 513, false, executor),
                          "a lone prompt above kept_tokens did not pause");
        failures += check(!Traits::interleaves(true, true, 2, true, false, 512, true, executor),
                          "a nested pause paused again");
        failures += check(!Traits::interleaves(true, false, 1, true, false, 512, true, executor),
                          "a single-slot core paused");
        failures += check(!Traits::interleaves(true, false, 2, false, false, 512, true, executor),
                          "a non-plain prompt paused");
        failures += check(!Traits::interleaves(true, false, 2, true, true, 512, true, executor),
                          "a prompt with media paused");

        executor.kept = 2048;
        failures += check(!Traits::interleaves(true, false, 2, true, false, 2048, false, executor),
                          "a lone prompt paused at kept_tokens 2048");
        failures += check(Traits::interleaves(true, false, 2, true, false, 2049, false, executor),
                          "a lone prompt above kept_tokens 2048 did not pause");
        failures += check(ninfer::runtime::shared_pass_tokens(true, true, 8192) == 2048 &&
                              ninfer::runtime::shared_pass_tokens(true, true, 1024) == 1024 &&
                              ninfer::runtime::shared_pass_tokens(true, false, 8192) == 8192 &&
                              ninfer::runtime::shared_pass_tokens(false, true, 2048) > 1U << 20,
                          "which prompts may share a pass that does not pause");
        failures += check(!InterleaveTraits<NoPauseExecutor>::kPauses &&
                              !InterleaveTraits<NoPauseExecutor>::interleaves(
                                  true, false, 2, true, false, 4096, true, NoPauseExecutor{}),
                          "a family without Between paused");
    }

    // Between-step cap: never past the executor's kept memory, nor past the hard 2048 fallback.
    {
        PauseExecutor kept512;
        kept512.kept = 512;
        PauseExecutor kept2048;
        kept2048.kept = 2048;
        PauseExecutor kept4096;
        kept4096.kept = 4096;
        using Traits   = InterleaveTraits<PauseExecutor>;
        failures += check(Traits::between_step_limit(4096, kept512) == 512,
                          "kept_tokens 512 did not cap a between step");
        failures += check(Traits::between_step_limit(1024, kept2048) == 1024,
                          "a short between step grew past its planned size");
        failures += check(Traits::between_step_limit(4096, kept2048) == 2048,
                          "kept_tokens 2048 did not cap a between step");
        failures += check(Traits::between_step_limit(4096, kept4096) == 2048,
                          "the hard 2048 between step cap was ignored");
        failures += check(InterleaveTraits<NoPauseExecutor>::between_step_limit(4096,
                                                                                 NoPauseExecutor{}) == 2048,
                          "a family without kept_tokens ignored the hard 2048 cap");
    }

    // Headroom: back_bytes() of every ready decoder's next tile is summed, then can_map() decides.
    {
        HeadroomExecutor executor;
        std::vector<HeadroomSlot> slots(2);
        slots[0].request = std::make_shared<HeadroomRequest>();
        slots[0].request->position = 100;
        slots[0].request->feed.assign(4, 7);
        slots[1].request = std::make_shared<HeadroomRequest>();
        slots[1].request->position = 50;
        slots[1].request->feed.assign(1, 7);
        slots[1].ready = false;
        const auto ready = [](const HeadroomSlot& slot) { return slot.ready; };

        failures += check(!between_decode_headroom(executor, slots, 32768, 2, ready) &&
                              executor.calls.size() == 1 && executor.calls[0].sequence == 0 &&
                              executor.calls[0].end == 104,
                          "between headroom did not sum the ready decoder's next tile");
        executor.capacity = 200;
        executor.calls.clear();
        slots[1].ready = true;
        failures += check(between_decode_headroom(executor, slots, 32768, 2, ready) &&
                              executor.calls.size() == 2 && executor.calls[1].end == 53,
                          "between headroom ignored a second ready decoder or its can_map result");
        executor.capacity = 0;
        executor.calls.clear();
        slots[0].ready = false;
        slots[1].ready = false;
        failures += check(between_decode_headroom(executor, slots, 32768, 2, ready) &&
                              executor.calls.empty(),
                          "between headroom checked memory with no ready decoder");
    }

    // Decode rounds inside a prompt step: each is earned by the step's layers, at most one a pause,
    // and waits until the step has run kStepPerRound times as long as the last one.
    {
        using namespace std::chrono_literals;
        InterleaveState state;
        const InterleaveState::Clock::time_point start{};
        state.begin_prompt_step(start);
        failures += check(!state.has_due_round(start), "a step earned a round before its layers ran");
        state.paused(0.125, 4);
        failures += check(!state.has_due_round(start + 1s), "half a round was due");
        state.paused(0.125, 4);
        failures += check(state.has_due_round(start + 1s), "the layers' round was not due");
        state.paused(0.5, 400);
        failures += check(state.round_due == 1.0, "a pause earned more than one round");
        state.timed_round(start + 1s, start + 1s + 10ms);
        state.ran_round(start + 1s + 10ms);
        failures += check(!state.has_due_round(start + 2s), "a round was due twice");
        state.paused(0.25, 4);
        failures += check(!state.has_due_round(start + 1s + 39ms) &&
                              state.has_due_round(start + 1s + 40ms),
                          "a round did not wait for its share of the step");
        // Another prompt's step at a pause is not the paused step's time.
        state.ran_others(20ms);
        failures += check(!state.has_due_round(start + 1s + 59ms) &&
                              state.has_due_round(start + 1s + 60ms),
                          "another prompt's step earned a round");
        // One slow round is forgotten after the next, which may run between two steps.
        state.timed_round(start, start + 2s);
        failures += check(!state.has_due_round(start + 2s), "a round followed a slow one at once");
        state.timed_round(start, start + 10ms);
        failures += check(state.has_due_round(start + 2s), "a slow round was not forgotten");
        state.begin_prompt_step(start + 2s);
        failures += check(!state.has_due_round(start + 3s),
                          "a round that the last step earned was due in the next one");
        for (int layer = 0; layer < 30; ++layer) { state.paused(1.0 / 30, 1); }
        failures += check(state.has_due_round(start + 3s),
                          "a whole step did not earn the one round it waits for");
    }

    // Exception ownership: a nested decode error escapes the paused prompt without failing it;
    // nested prompt errors go to the prompt's fail path.
    {
        InterleaveState state;
        bool threw = false;
        try {
            run_between_decode(state, [] { throw std::runtime_error("decode failed"); });
        } catch (const std::runtime_error&) { threw = true; }
        failures += check(threw && state.between_decode_error && state.round_due == 0.0,
                          "nested decode error was not marked and rethrown");

        bool fail_called = false;
        bool rethrown    = false;
        try {
            run_prompt_step(
                state, [&] { run_between_decode(state, [] {
                              throw std::runtime_error("decode failed again");
                          }); },
                [&](std::exception_ptr) { fail_called = true; });
        } catch (const std::runtime_error&) { rethrown = true; }
        failures += check(rethrown && !fail_called && !state.between_decode_error,
                          "nested decode error failed the paused prompt or left its flag set");

        InterleaveState prompt_state;
        bool prompt_failed = false;
        run_between_prefill(
            [] {
                throw ninfer::RequestError(ninfer::RequestErrorKind::Unavailable,
                                           "short prompt failed");
            },
            [&](std::exception_ptr error) {
                prompt_failed = true;
                try {
                    std::rethrow_exception(error);
                } catch (const ninfer::RequestError&) {}
            });
        failures += check(prompt_failed,
                          "nested prefill RequestError did not reach the prompt's fail path");

        bool engine_failed = false;
        bool propagated    = false;
        try {
            run_between_prefill(
                [] { throw std::runtime_error("engine read failed"); },
                [&](std::exception_ptr error) {
                    engine_failed = true;
                    std::rethrow_exception(error);
                });
        } catch (const std::runtime_error&) { propagated = true; }
        failures += check(engine_failed && propagated,
                          "nested prefill engine error was swallowed");

        bool prompt_error_failed = false;
        run_prompt_step(
            prompt_state,
            [] {
                throw ninfer::RequestError(ninfer::RequestErrorKind::Unavailable,
                                           "paused prompt failed");
            },
            [&](std::exception_ptr) { prompt_error_failed = true; });
        failures += check(prompt_error_failed && !prompt_state.between_decode_error,
                          "paused prompt RequestError did not go to its own fail path");
    }

    // Pause scope and admission ordering.
    {
        bool flag = false;
        bool reset = false;
        try {
            BetweenScope scope{flag};
            failures += check(flag, "BetweenScope did not set the flag");
            throw 1;
        } catch (int) { reset = !flag; }
        failures += check(reset, "BetweenScope did not clear the flag on throw");

        std::string order;
        bool admitted = admit_while_paused(
            false, [&] { order += 'a'; return true; }, [&] { order += 'p'; },
            [&] { order += 's'; });
        failures += check(!admitted && order.empty(),
                          "no waiting request still called admit/prepare/publish");

        order.clear();
        admitted = admit_while_paused(
            true, [&] { order += 'a'; return false; }, [&] { order += 'p'; },
            [&] { order += 's'; });
        failures += check(!admitted && order == "a",
                          "a refused pause-time admit prepared or published");

        order.clear();
        admitted = admit_while_paused(
            true, [&] { order += 'a'; return true; }, [&] { order += 'p'; },
            [&] { order += 's'; });
        failures += check(admitted && order == "aps",
                          "pause-time admit did not prepare images before publishing");
    }

    // Prompt call shapes used by SequenceCore::forward.
    {
        static_assert(prompt_call_shape<WholeInstance>() == PromptCallShape::WholeUnits);
        static_assert(prompt_call_shape<NextInstance>() == PromptCallShape::NextPromptCall);
        static_assert(prompt_call_shape<NextAndImagesInstance>() == PromptCallShape::NextPromptCall);
        static_assert(prompt_call_shape<ImagesInstance>() == PromptCallShape::CarriesImages);
        static_assert(prompt_call_shape<StateAtInstance>() == PromptCallShape::StateAt);
        static_assert(prompt_call_shape<ThreeArgInstance>() == PromptCallShape::ThreeArg);
        failures += check(prompt_call_shape<WholeInstance>() == PromptCallShape::WholeUnits &&
                              prompt_call_shape<NextInstance>() == PromptCallShape::NextPromptCall,
                          "kWholeUnits or NextPromptCall dispatch shape changed");
    }

    if (failures == 0) { std::cout << "sequence interleave tests passed\n"; }
    return failures == 0 ? 0 : 1;
}
