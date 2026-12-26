#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <mutex>
#include <utility>

namespace ninfer::models::mistral5 {

// Serialize complete calls that share PP2's rank-local workspaces and StageLink slots. The mutex
// is recursive because high-level Executor methods call other public Executor methods while the
// outer call still holds the gate (for example memory() calls rank_memory()). The caller keeps the
// gate through the stream drains; PP2's one-slot links are therefore sufficient.
class PipelineCallGate {
public:
    template <class F>
    decltype(auto) run(F&& f) const {
        std::unique_lock<std::recursive_mutex> lock(mutex_);
        return std::forward<F>(f)();
    }

private:
    mutable std::recursive_mutex mutex_;
};

// Prompt mode is host-side, rank-local state.  A pipeline pass sets it on both ranks, and the
// scope restores the previous value on every exit so a failed prompt cannot leave a later decode
// on the fast-prefill route.
class ScopedPipelinePrompt {
public:
    ScopedPipelinePrompt(bool& slot, bool value) noexcept : slot_(slot), previous_(slot) {
        slot_ = value;
    }

    ScopedPipelinePrompt(const ScopedPipelinePrompt&)            = delete;
    ScopedPipelinePrompt& operator=(const ScopedPipelinePrompt&) = delete;

    ~ScopedPipelinePrompt() { slot_ = previous_; }

private:
    bool& slot_;
    bool previous_;
};

// Launch the three graphs of one PP2 pass. Payload copies are already nodes of those graphs;
// StageLink events are deliberately recorded and waited here, between launches, never in capture.
// Each callback binds the rank that owns its graph and stream before launching it.
template <class Link, class Forward, class Middle, class Head>
void launch_pipeline_graphs(Link& forward_link, Link& backward_link, cudaStream_t from,
                            cudaStream_t to, std::size_t slot, Forward&& forward,
                            Middle&& middle, Head&& head) {
    forward_link.wait_drained(slot, from);
    std::forward<Forward>(forward)();
    forward_link.mark_filled(slot, from);

    forward_link.wait_filled(slot, to);
    std::forward<Middle>(middle)();
    forward_link.mark_drained(slot, to);
    backward_link.mark_filled(slot, to);

    backward_link.wait_filled(slot, from);
    std::forward<Head>(head)();
    backward_link.mark_drained(slot, from);
}

} // namespace ninfer::models::mistral5
