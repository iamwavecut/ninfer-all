#pragma once

// A call's inputs in host memory, one behind the other, as ExpertDelivery hands them to the CPU's
// share.

#include "core/expert_delivery.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <stdexcept>
#include <vector>

namespace ninfer::test {

inline std::vector<std::byte> cpu_expert_inputs(const std::vector<ExpertDelivery::Input>& parts) {
    if (parts.size() > std::size_t(ExpertDelivery::kCpuInputs)) {
        throw std::runtime_error("more CPU inputs than a delivery takes");
    }
    std::vector<std::byte> out;
    for (const auto& part : parts) {
        const std::size_t at = out.size();
        out.resize(at + part.bytes);
        if (cudaMemcpy(out.data() + at, part.data, part.bytes, cudaMemcpyDefault) != cudaSuccess) {
            throw std::runtime_error("cannot read a CPU input");
        }
    }
    return out;
}

} // namespace ninfer::test
