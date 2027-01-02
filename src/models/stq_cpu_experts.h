#pragma once

// The CPU's side of a layer's routed experts in OrbitQuant's STQ: what the families' CPU shares of
// missing experts read beside the tiles and norms of the GPU's rows.

#include "core/qtype.h"
#include "core/weight.h"
#include "ops/moe_experts/stq_expert_cpu.h"

#include <cstdint>
#include <memory>
#include <span>
#include <utility>
#include <vector>

namespace ninfer::models {

struct ExpertBanks;
class StqExperts;

// A layer's experts as CPU threads compute them from the same tiles and norms
// (ops/moe_experts/stq_expert_cpu.h): the bases of the two inputs in host memory, and every
// expert's rows. Without bases the CPU does not compute them.
struct StqCpuExperts {
    struct Rows {
        QType format = QType::STQ2_ROW_BF16;
        float factor = 0; // ops::stq_expert_factor

        // The expert's matrix over k values.
        [[nodiscard]] ops::StqCpuMatrix matrix(const std::uint8_t* tiles,
                                               const std::uint16_t* norms, int k) const {
            return {format, tiles, norms, k, factor};
        }
    };

    std::shared_ptr<const ops::StqCpuBasis> gate_up_basis, down_basis;
    std::vector<Rows> gate_up, down;
};

// Builds them on the current device. Layers of one basis share its tables in host memory.
class StqCpuBases {
public:
    // For experts of these formats over `hidden` and `width` values; without bases where an input has
    // no CPU form.
    [[nodiscard]] StqCpuExperts
    experts(std::span<const QType> gate_up, std::span<const QType> down,
            const RpbhInput& gate_up_basis, const RpbhInput& down_basis, int hidden, int width);
    // Every expert of `bank`, whose inputs take the tables of `device`.
    [[nodiscard]] StqCpuExperts experts(const ExpertBanks& bank, const StqExperts& device,
                                        int hidden, int width);

private:
    [[nodiscard]] std::shared_ptr<const ops::StqCpuBasis> host(const RpbhInput& basis, int k);

    std::vector<std::pair<RpbhInput, std::shared_ptr<const ops::StqCpuBasis>>> held_;
};

} // namespace ninfer::models
