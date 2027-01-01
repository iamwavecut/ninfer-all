#pragma once

#include "models/qwen4_exp/dflash2.h"
#include "models/qwen4_exp/dmtp_model.h"

namespace ninfer::models::qwen4_exp {

// DMTP shares the block drafters' feature capture and context calls. A proposal starts inside
// the MTP chain, after its first step has produced a token and a mixed hidden column per row.
struct DmtpDrafter {
    const DmtpModel& model;
    std::vector<CyclicKVCacheLayerView> history;
    Weight embedding;
    DFlash2Head head;
    int domain;
    // The selector's codebooks: the model's, or copies on the device (place_codebooks).
    Tensor predecessor = model.predecessor, successor = model.successor;
    dflash2::DeviceCodebooks codebooks{};

    // Device copies of the codebooks where they leave `reserve` bytes free.
    bool place_codebooks(std::size_t reserve) {
        return codebooks.place(predecessor.data, successor.data,
                               std::size_t(predecessor.ne[0]) * predecessor.ne[1] * 2, reserve);
    }

    void materialize(const DFlash2ContextCall& call, WorkspaceArena& work,
                     cudaStream_t stream) const;
    void extend(int* ids, const Tensor& hidden, const int* frontiers, const int* lanes,
                const ops::SamplingConfig* greedy, int steps, WorkspaceArena& work,
                cudaStream_t stream) const;
    static std::size_t workspace_bytes(const DmtpModel& model, int columns, std::size_t head_bytes);
};

} // namespace ninfer::models::qwen4_exp
