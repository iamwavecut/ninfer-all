#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <utility>

namespace ninfer::models::mistral5 {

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

// Launch the three graphs of one call over two stages. Payload copies are nodes of those graphs;
// StageLink events are deliberately recorded and waited here, between launches, never in capture.
// Each callback binds the rank that owns its graph and stream before launching it.
template <class Link, class Forward, class Middle, class Head>
void launch_pipeline_graphs(Link& forward_link, Link& backward_link, cudaStream_t from,
                            cudaStream_t to, std::size_t slot, Forward&& forward, Middle&& middle,
                            Head&& head) {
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
