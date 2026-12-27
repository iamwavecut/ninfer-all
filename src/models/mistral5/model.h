#pragma once

#include "core/weight.h"
#include "core/stage_plan.h"
#include "models/mistral5/weights.h"
#include "models/expert_banks.h"
#include "models/expert_parallel.h"
#include "models/expert_profile.h"
#include "models/qwen3_5/model.h"
#include "models/qwen3_5/frontend/resources.h"
#include "ninfer/model_enums.h"

#include <algorithm>
#include <deque>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::models::mistral5 {

struct Model {
    artifact::MaterializedArtifact backing;
    qwen3_5::FrontendResources frontend;
    qwen3_5::InstanceInfo identity;
    ExpertResidency placement{};
    std::vector<std::filesystem::path> files;
    Weight embedding{}, readout{}, norm{};
    std::optional<ninfer::Weight> table; // the embedding's, where it is in ggml blocks
    Matrix head{};
    // Flash's geometry (weights.h), Nano's otherwise.
    bool flash = false;
    bool coded = false; // some matrix is encoded (Matrix::encoded)
    bool stq   = false; // routed experts are direct PAIR1 STQ banks
    // Values of the largest encoded matrix but the head, which a wide call decodes whole.
    std::int64_t coded_values = 0;

    // Vision and Drafter name their constructors: with a default one clang cannot use the initializers
    // of a nested class's members before Model ends, and std::optional asks for them.
    struct Vision {
        Vision() {}
        struct Block {
            Matrix q{}, k{}, v{}, out{}, gate{}, up{}, down{};
            Weight attention_norm{}, ffn_norm{};
        };

        Matrix patch{}, merge{}, input{}, output{};
        Weight pre{}, norm{};
        Block blocks[30]{};
        // --vision-residency overlay: the blocks' matrices stay in pinned host memory and pass
        // through two device slots as the tower runs; their norms and the other matrices stay on
        // the device.
        bool streamed = false;
    };

    std::optional<Vision> vision;

    struct Drafter {
        Drafter() {}
        Layer layer;
        Weight norm_e{}, norm_h{}, norm{};
        Matrix linear{};
        // The artifact's draft head (proposal/head, every vocabulary row); without it the drafts
        // take the target's head.
        std::optional<ninfer::Weight> head;
    };

    std::optional<Drafter> mtp;
    std::vector<Layer> layers;
    // Contiguous text-layer ranges, one per pipeline rank.
    StagePlan stages{1};
    // The matrices in ggml blocks (Matrix::blocks), of an artifact converted from a GGUF.
    std::deque<ninfer::Weight> blocks;
    bool gguf_experts = false; // some layer's routed experts take the GGUF kernels (Layer::gguf)
    std::vector<ExpertBanks> banks;
    // A rank-local view's bank i comes from global bank bank_sources[i]. Empty for the global
    // model and for device-expert views, whose banks live in the layers instead.
    std::vector<std::size_t> bank_sources;
    bool tiled = false; // every bank's w2 in column tiles (Layer::tiled)
    int recurrent = 0, attention = 0, routed = 0;

    // Expert parallelism with the routed experts on the devices: rank r holds owners[bank][r] of
    // every MoE layer (ascending IDs), pieces[r][bank] their rows expert after expert; rank 0's
    // are also the layers' own w1 and w2. Rank r's experts take the routes [ends[r], ends[r + 1])
    // of the placement order: each rank's experts in turn.
    struct Piece {
        Weight w1{}, w2{};
    };

    ExpertOwners owners;
    std::vector<std::uint64_t> ends;
    std::vector<std::vector<Piece>> pieces;

    int hidden() const { return flash ? Flash::hidden : Nano::hidden; }

    std::string_view pattern() const { return flash ? Flash::pattern : Nano::pattern; }

    const auto& resources() const { return frontend; }

    const auto& info() const { return identity; }

    const auto& storage_stats() const { return backing.stats(); }

    ExpertResidency expert_residency() const { return placement; }

    // Rank-local immutable weights, expert banks and rebased state indices for the pipeline.
    // The global model keeps the artifact backing; the view borrows its weight pointers and frontend.
    [[nodiscard]] Model stage_view(std::size_t rank) const;
};

// The device ranks of the matrices that need not lie beside the others: a layer's MLP matrices, by
// its place in the pattern with the MTP block's last, and the output matrix. The first device holds
// those without a rank here.
struct MatrixRanks {
    std::vector<int> mlp;
    int head = 0;

    [[nodiscard]] int mlp_rank(std::size_t layer) const {
        return layer < mlp.size() ? mlp[layer] : 0;
    }

    // Whether another device holds any of them.
    [[nodiscard]] bool moved() const {
        return head != 0 || std::ranges::any_of(mlp, [](int rank) { return rank != 0; });
    }
};

// Host or disk experts over several devices of `free_bytes`, the first serving `share` of them. The
// first device keeps every matrix while its weights (`loaded` picks the parameters a load binds to
// it, no routed expert among them) leave room for `state_bytes` of the sequences' state, the
// workspace of prompt calls of 2048 tokens and its part of a block's experts. Past that the others
// take the output matrix, the dense MLPs and the shared experts, in this order, until prompts also
// have room for spans of eight calls and a second block's experts: the more bytes a matrix has for
// each trip of its input, the sooner it goes. Each goes to the device with the most room.
[[nodiscard]] MatrixRanks place_matrices(const artifact::Reader& reader,
                                         const std::function<bool(std::string_view)>& loaded,
                                         std::span<const std::uint64_t> free_bytes,
                                         std::uint64_t state_bytes, double share);

bool is_mistral5(const artifact::Reader& reader);

// The two-rank PP2 partition. One rank is the existing identity plan; two ranks use explicit
// per-stage counts or an even contiguous split. This does not execute any model feature.
[[nodiscard]] StagePlan plan_stages(std::uint32_t layer_count, std::size_t pipeline_ranks,
                                    std::span<const std::uint32_t> stage_layers = {});
std::unique_ptr<Model>
load(const artifact::Reader& reader, const std::filesystem::path& path, ExpertResidency placement,
     const artifact::MaterializeOptions& materialize, const ExpertPinning& pinning, bool mtp,
     bool draft_head, bool vision, bool stream_vision, bool host_embedding, DeviceContext& device,
     const StartupObserver* observer, std::span<const double> expert_split = {},
     const ExpertRouteCounts& expert_counts = {}, const MatrixRanks& ranks = {},
     std::size_t pipeline_ranks = 1, std::span<const std::uint32_t> stage_layers = {});

} // namespace ninfer::models::mistral5
