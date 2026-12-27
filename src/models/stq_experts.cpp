#include "models/stq_experts.h"

#include "models/qwen3_5/load/bindings.h"

#include <algorithm>
#include <stdexcept>

namespace ninfer::models {

std::optional<StqExpertUses>
stq_expert_uses(qwen3_5::loading::Bindings& bindings, const std::string& prefix,
                const std::string& product_input, const std::string& down_input,
                std::uint64_t hidden, std::uint64_t width) {
    if (!bindings.binder.contains(prefix + "gate_up")) { return std::nullopt; }
    auto gate_up = bindings.input_basis(prefix + "gate_up", product_input, hidden);
    auto down    = bindings.input_basis(prefix + "down", down_input, width);
    if (gate_up.has_value() != down.has_value()) {
        throw artifact::ArtifactError(prefix +
                                      ": one of a layer's expert banks has the tables of an STQ "
                                      "input basis, the other has none");
    }
    if (!gate_up) { return std::nullopt; }
    return StqExpertUses{*gate_up, *down};
}

StqExperts::StqExperts(std::span<const QType> gate_up, std::span<const QType> down,
                       const RpbhInput& gate_up_basis, const RpbhInput& down_basis)
    : gate_up_(gate_up), down_(down), gate_up_basis_(gate_up_basis), down_basis_(down_basis) {
    if (gate_up_basis.permutation == nullptr || down_basis.permutation == nullptr) {
        throw std::invalid_argument("STQ experts need the tables of their input basis");
    }
}

std::size_t StqExperts::scratch_bytes(int hidden, int width, int tokens, int pairs) {
    RpbhInput widest; // two rounds need the most
    widest.rounds = 2;
    return std::max(ops::stq_expert_input_bytes(tokens, hidden, widest),
                    ops::stq_expert_input_bytes(pairs, width, widest));
}

void StqExperts::gate_up_rows(const Call& call, const __nv_bfloat16* x, int top_k, float* out,
                              void* scratch, cudaStream_t stream) const {
    const auto e = std::ptrdiff_t(call.experts);
    const ops::StqExpertBank bank{call.tables + 2 * e, call.tables, &gate_up_};
    const auto input = ops::stq_expert_input(x, call.pairs / top_k, call.hidden, gate_up_basis_,
                                             scratch, stream);
    ops::stq_expert_rows(bank, 2 * call.width, call.hidden, gate_up_basis_, call.routing,
                         call.max_active, call.pairs, input, top_k, out, stream);
}

void StqExperts::down_rows(const Call& call, const __nv_bfloat16* middle, float* out,
                           void* scratch, cudaStream_t stream) const {
    const auto e = std::ptrdiff_t(call.experts);
    const ops::StqExpertBank bank{call.tables + 3 * e, call.tables + e, &down_};
    const auto input =
        ops::stq_expert_input(middle, call.pairs, call.width, down_basis_, scratch, stream);
    ops::stq_expert_rows(bank, call.hidden, call.width, down_basis_, call.routing, call.max_active,
                         call.pairs, input, 1, out, stream);
}

} // namespace ninfer::models
