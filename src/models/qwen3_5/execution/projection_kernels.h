#pragma once

#include "models/qwen3_5/execution/parameters.h"

#include <cstdint>

namespace ninfer::models::qwen3_5::execution {

// Up to this many columns the packed formats compile a projection kernel for each width or for each
// few of them; wider prompts share a few kernels.
inline constexpr std::int32_t kProjectionKernelWidths = 64;

// Loads the kernels of prompts of 1 to `last` tokens before a request reaches them: launches the
// input and output projections of the primary device's first layer of each kind and a dense FFN's
// products once at every width, on scratch from `work`, and loads the MoE router's kernels. CUDA
// would otherwise load each at its first launch, and under WDDM the memory for its code can wait
// seconds for the GPU's earlier work. Tensor-parallel shares, layers on other devices, the MTP
// block and a GGUF artifact's single products at up to 8 tokens still load at their first launch.
void launch_projection_kernels(const Parameters& parameters, std::int32_t last,
                               WorkspaceArena& work, cudaStream_t stream);

} // namespace ninfer::models::qwen3_5::execution
