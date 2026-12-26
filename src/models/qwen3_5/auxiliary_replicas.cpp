#include "models/qwen3_5/auxiliary_replicas.h"

#include "core/device_buffer.h"
#include "core/device_wait.h"

#include <cstdint>

namespace ninfer::models::qwen3_5 {
namespace {

Tensor auxiliary_tensor(const BoundWeight& weight) {
    return weight_tensor(weight.view,
                         {static_cast<std::int32_t>(weight_element_count(weight.view.shape))});
}

} // namespace

AuxiliaryReplicas::AuxiliaryReplicas(std::span<const BoundWeight> bound, DeviceContext& device) {
    for (const auto& weight : bound) {
        for (const auto& use : weight.uses) {
            for (const WeightId auxiliary : use.auxiliaries()) {
                const BoundWeight& source = bound[auxiliary.index];
                if (source.rank == weight.rank ||
                    copies_.contains({auxiliary.index, weight.rank})) {
                    continue;
                }
                const Tensor tensor = auxiliary_tensor(source);
                RankBinding bind(device, weight.rank);
                DeviceBuffer copy(tensor.bytes());
                CUDA_CHECK(ninfer::copy_between_devices_and_wait(
                    copy.p, device.rank(weight.rank).device, tensor.data,
                    device.rank(source.rank).device, tensor.bytes()));
                copies_.emplace(std::pair{auxiliary.index, weight.rank}, std::move(copy));
            }
        }
    }
}

Tensor AuxiliaryReplicas::on_rank(std::span<const BoundWeight> bound, WeightId id,
                                  std::size_t rank) const {
    Tensor tensor      = auxiliary_tensor(bound[id.index]);
    const auto replica = copies_.find({id.index, rank});
    if (replica != copies_.end()) { tensor.data = replica->second.p; }
    return tensor;
}

RpbhInput AuxiliaryReplicas::rpbh_input(std::span<const BoundWeight> bound, const RpbhUse& basis,
                                        std::size_t rank) const {
    const auto table = [&](WeightId id) { return on_rank(bound, id, rank).data; };
    RpbhInput out;
    out.permutation = static_cast<const std::int32_t*>(table(basis.permutation));
    out.signs       = static_cast<const std::int8_t*>(table(basis.signs));
    out.rounds      = basis.rounds;
    out.block       = basis.block;
    if (basis.codebook) {
        out.boundaries = static_cast<const float*>(table(*basis.codebook));
        out.codes      = static_cast<const std::int8_t*>(table(*basis.codes));
        out.levels     = basis.levels;
        out.code_scale = basis.code_scale;
        out.eps        = basis.eps;
    }
    return out;
}

} // namespace ninfer::models::qwen3_5
