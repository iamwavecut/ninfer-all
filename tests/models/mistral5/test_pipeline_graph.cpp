#include "models/mistral5/pipeline_graph.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

struct Event {
    std::string name;
    std::size_t slot;
    cudaStream_t stream;
};

struct FakeLink {
    std::string name;
    std::vector<Event>* events;
    std::string fail_on;

    void record(const char* operation, std::size_t slot, cudaStream_t stream) {
        events->push_back({name + "." + operation, slot, stream});
        if (fail_on == operation) { throw std::runtime_error("injected fence failure"); }
    }
    void wait_drained(std::size_t slot, cudaStream_t stream) { record("wait_drained", slot, stream); }
    void mark_filled(std::size_t slot, cudaStream_t stream) { record("mark_filled", slot, stream); }
    void wait_filled(std::size_t slot, cudaStream_t stream) { record("wait_filled", slot, stream); }
    void mark_drained(std::size_t slot, cudaStream_t stream) { record("mark_drained", slot, stream); }
};

int failures = 0;

void check(bool condition, const char* label) {
    if (condition) { return; }
    std::cerr << "expectation failed: " << label << '\n';
    ++failures;
}

} // namespace

int main() {
    using ninfer::models::mistral5::launch_pipeline_graphs;
    const auto from = reinterpret_cast<cudaStream_t>(std::uintptr_t{0x1000});
    const auto to   = reinterpret_cast<cudaStream_t>(std::uintptr_t{0x2000});
    std::vector<Event> events;
    FakeLink forward{"forward", &events, {}};
    FakeLink backward{"backward", &events, {}};

    launch_pipeline_graphs(
        forward, backward, from, to, 7,
        [&] { events.push_back({"forward.graph", 7, from}); },
        [&] { events.push_back({"middle.graph", 7, to}); },
        [&] { events.push_back({"head.graph", 7, from}); });

    const std::array<const char*, 10> names{
        "forward.wait_drained", "forward.graph",       "forward.mark_filled",
        "forward.wait_filled",  "middle.graph",        "forward.mark_drained",
        "backward.mark_filled", "backward.wait_filled", "head.graph",
        "backward.mark_drained"};
    const std::array<cudaStream_t, 10> streams{
        from, from, from, to, to, to, to, from, from, from};
    check(events.size() == names.size(), "all fence and graph halves run once");
    if (events.size() == names.size()) {
        for (std::size_t i = 0; i < events.size(); ++i) {
            check(events[i].name == names[i], "fence and graph order is capture-safe");
            check(events[i].slot == 7, "the selected StageLink slot reaches every fence");
            check(events[i].stream == streams[i], "each fence uses the owning rank stream");
        }
    }

    events.clear();
    forward.fail_on = "mark_filled";
    bool caught     = false;
    try {
        launch_pipeline_graphs(
            forward, backward, from, to, 0,
            [&] { events.push_back({"forward.graph", 0, from}); },
            [&] { events.push_back({"middle.graph", 0, to}); },
            [&] { events.push_back({"head.graph", 0, from}); });
    } catch (const std::runtime_error&) {
        caught = true;
    }
    check(caught, "a fence error reaches the caller");
    check(events.size() == 3 && events.back().name == "forward.mark_filled",
          "an error stops every later graph and fence");

    using ninfer::models::mistral5::ScopedPipelinePrompt;
    bool rank_zero = false;
    bool rank_one  = true;
    {
        ScopedPipelinePrompt owner(rank_zero, true);
        check(rank_zero, "the owner enters prompt mode");
        {
            ScopedPipelinePrompt child(rank_one, rank_zero);
            check(rank_one, "the child inherits the owner's prompt mode");
        }
        check(rank_one, "the child restores its previous true prompt mode");
        check(rank_zero, "the child scope does not change the owner");
    }
    check(!rank_zero && rank_one, "both ranks restore their previous prompt modes");

    rank_zero = false;
    rank_one  = false;
    bool prompt_failed = false;
    try {
        ScopedPipelinePrompt owner(rank_zero, true);
        ScopedPipelinePrompt child(rank_one, rank_zero);
        throw std::runtime_error("injected prompt failure");
    } catch (const std::runtime_error&) {
        prompt_failed = true;
    }
    check(prompt_failed, "the injected prompt failure reaches the caller");
    check(!rank_zero && !rank_one, "an exception restores both ranks' prompt modes");

    {
        using ninfer::models::mistral5::PipelineCallGate;
        PipelineCallGate gate;
        constexpr int thread_count = 4;
        constexpr int rounds       = 16;
        std::atomic<int> active{0};
        std::atomic<bool> overlapped{false};
        std::atomic<std::size_t> event_count{0};
        std::vector<std::thread> threads;
        for (int thread = 0; thread < thread_count; ++thread) {
            threads.emplace_back([&] {
                for (int round = 0; round < rounds; ++round) {
                    gate.run([&] {
                        if (active.fetch_add(1) != 0) { overlapped.store(true); }
                        std::this_thread::yield();
                        std::vector<Event> local_events;
                        FakeLink forward{"forward", &local_events, {}};
                        FakeLink backward{"backward", &local_events, {}};
                        const auto from = reinterpret_cast<cudaStream_t>(std::uintptr_t{0x3000});
                        const auto to   = reinterpret_cast<cudaStream_t>(std::uintptr_t{0x4000});
                        launch_pipeline_graphs(
                            forward, backward, from, to, 0,
                            [&] { local_events.push_back({"forward.graph", 0, from}); },
                            [&] { local_events.push_back({"middle.graph", 0, to}); },
                            [&] { local_events.push_back({"head.graph", 0, from}); });
                        event_count.fetch_add(local_events.size());
                        active.fetch_sub(1);
                    });
                }
            });
        }
        for (auto& thread : threads) { thread.join(); }
        check(!overlapped.load(), "the pipeline call gate serializes concurrent graph launches");
        check(event_count.load() == std::size_t(thread_count * rounds * 10),
              "every serialized graph launch preserves all fence halves");

        int nested = 0;
        gate.run([&] {
            ++nested;
            gate.run([&] { ++nested; });
        });
        check(nested == 2, "the gate permits nested Executor calls");

        bool gate_error = false;
        try {
            gate.run([]() -> void { throw std::runtime_error("injected gate failure"); });
        } catch (const std::runtime_error&) {
            gate_error = true;
        }
        check(gate_error, "a callback error reaches the pipeline call gate caller");
        bool reused = false;
        gate.run([&] { reused = true; });
        check(reused, "an exception releases the pipeline call gate");
    }

    if (failures) { return 1; }
    std::cout << "Mistral 5 PP2 graph fence checks passed\n";
    return 0;
}
