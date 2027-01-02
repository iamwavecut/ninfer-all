#include "models/stq_cpu_experts.h"

#include "models/expert_banks.h"
#include "models/stq_experts.h"
#include "ops/moe_experts/stq_rows.h"

#include <algorithm>

namespace ninfer::models {

StqCpuExperts StqCpuBases::experts(std::span<const QType> gate_up, std::span<const QType> down,
                                   const RpbhInput& gate_up_basis, const RpbhInput& down_basis,
                                   int hidden, int width) {
    if (gate_up.empty() || down.size() != gate_up.size() ||
        !ops::stq_cpu_supported(gate_up.front(), hidden, gate_up_basis) ||
        !ops::stq_cpu_supported(down.front(), width, down_basis)) {
        return {};
    }
    StqCpuExperts out{host(gate_up_basis, hidden), host(down_basis, width), {}, {}};
    for (std::size_t e = 0; e < gate_up.size(); ++e) {
        out.gate_up.push_back(
            {gate_up[e], ops::stq_expert_factor(gate_up[e], hidden, gate_up_basis)});
        out.down.push_back({down[e], ops::stq_expert_factor(down[e], width, down_basis)});
    }
    return out;
}

StqCpuExperts StqCpuBases::experts(const ExpertBanks& bank, const StqExperts& device, int hidden,
                                   int width) {
    return experts(bank.gate_up_formats, bank.down_formats, device.gate_up_basis(),
                   device.down_basis(), hidden, width);
}

std::shared_ptr<const ops::StqCpuBasis> StqCpuBases::host(const RpbhInput& basis, int k) {
    const auto found = std::ranges::find(held_, basis, [](const auto& held) { return held.first; });
    if (found != held_.end()) { return found->second; }
    return held_.emplace_back(basis, std::make_shared<ops::StqCpuBasis>(basis, k)).second;
}

} // namespace ninfer::models
