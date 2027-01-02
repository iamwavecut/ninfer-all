#pragma once

#include "core/device.h"
#include "models/qwen4_exp/expert_misses.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::test {

// The CPU's products of a finished call: a narrow call's count is in device memory, a wide one's on
// the host.
inline std::int32_t product_count(const models::qwen4_exp::ExpertMisses::Call& call) {
    std::int32_t count = 0;
    CUDA_CHECK(cudaMemcpy(&count, call.count, sizeof(count), cudaMemcpyDefault));
    return count;
}

} // namespace ninfer::test
