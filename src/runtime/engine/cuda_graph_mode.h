#pragma once

#include "ninfer/engine_options.h"

namespace ninfer::runtime {

// Whether a model decodes in CUDA Graphs: unless they are turned off.
[[nodiscard]] inline bool resolve_cuda_graphs(const EngineOptions& options) noexcept {
    return options.cuda_graph_mode != CudaGraphMode::Off;
}

[[nodiscard]] inline CudaGraphMode resolved_cuda_graph_mode(bool graphs) noexcept {
    return graphs ? CudaGraphMode::On : CudaGraphMode::Off;
}

} // namespace ninfer::runtime
