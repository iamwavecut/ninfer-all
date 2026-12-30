#pragma once

// Tencent Hy4-Flash (HYV4FlashForCausalLM): immutable model loaded from a v3 artifact.
// Matrices stay in their stored GGUF blocks (or BF16 where unquantized); vectors are FP32.
// Routed experts may be device-resident, divided over devices (--tensor-parallel), or streamed
// from pinned host memory / files (ExpertDelivery), which the executor may divide too.

#include "artifact/materializer.h"
#include "core/device.h"
#include "core/startup.h"
#include "models/expert_banks.h"
#include "models/expert_parallel.h"
#include "models/hy4_flash/config.h"
#include "models/hy4_flash/engram.h"
#include "models/qwen3_5/auxiliary_replicas.h"
#include "models/qwen3_5/frontend/resources.h"
#include "models/qwen3_5/model.h"
#include "models/qwen3_5/weights.h"
#include "ninfer/ops/weight_input.h"

#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace ninfer::artifact {
class Reader;
}

namespace ninfer::models::hy4_flash {

using qwen3_5::BoundWeight;
using qwen3_5::FrontendResources;
using qwen3_5::InstanceInfo;
using qwen3_5::WeightId;

struct IhcSiteWeights {
    WeightId fn, base, scale;
};

struct AttentionWeights {
    WeightId q_a, q_a_norm, q_b;
    WeightId kv_a_mqa, kv_a_norm;
    // Each head's keys as [kv_lora][qk_nope] and its values as [v_dim][kv_lora], a matrix each, or
    // in `kv_b`, with STQ rows, the checkpoint's own: a head's [qk_nope][kv_lora] key rows and then
    // its value rows, whose input is the latent in the basis `kv_basis`.
    std::optional<WeightId> k_b, v_b, kv_b;
    std::optional<qwen3_5::RpbhUse> kv_basis;
    WeightId gate, output, sinks;
};

struct IndexerWeights {
    WeightId q_b, k, k_norm, proj;
    WeightId comp_value, comp_gate, comp_ape, comp_norm;
};

struct EngramWeights {
    WeightId kv, kv_b, gate, lookup_norm, pre_gamma, hc_scale;
};

struct MoeWeights {
    WeightId router;
    std::optional<WeightId> router_bias;
    WeightId routed_down, routed_up;
    WeightId shared_gate, shared_up, shared_down;
    std::optional<WeightId> gate_up, down;
    // Set where the gate and up rows lie in two banks; gate_up is then the gate rows' bank.
    std::optional<WeightId> up;
    std::vector<WeightId> gate_up_shares, up_shares, down_shares;
    // The input bases of STQ banks.
    std::optional<qwen3_5::RpbhUse> gate_up_basis, down_basis;
};

struct LayerWeights {
    IhcSiteWeights hc_attn, hc_ffn;
    WeightId input_norm, post_attention_norm, ffn_norm, post_ffw_norm;
    AttentionWeights attention;
    std::optional<IndexerWeights> indexer;
    std::optional<EngramWeights> engram;
    std::optional<WeightId> mlp_gate, mlp_up, mlp_down;
    std::optional<MoeWeights> moe;
};

struct TextWeights {
    WeightId token_embedding, output_head, final_norm;
    std::optional<qwen3_5::RpbhUse> token_basis; // of STQ rows
    WeightId hc_head_fn, hc_head_base, hc_head_scale;
    std::vector<LayerWeights> layers;
};

struct Dfly2LayerWeights {
    WeightId input_norm, post_attention_norm, ffn_norm;
    WeightId q_a, q_a_norm, q_b, kv_a_mqa, kv_a_norm, gate, output, sinks;
    // A head's key rows, then its value rows, STQ or BF16, over latents in the basis of the target
    // layer's cache.
    WeightId kv_b;
    std::optional<qwen3_5::RpbhUse> kv_basis;
    WeightId mlp_gate, mlp_up, mlp_down;
};

// The draft model (LoadOptions::dfly2). Token table and output head are the target's.
struct Dfly2Weights {
    WeightId embedding_norm, hidden_norm, projection, gates; // of the target's state
    std::vector<Dfly2LayerWeights> layers;
    WeightId final_norm;
    WeightId pair_hidden_norm, pair_embedding_norm; // of the logit correction
    WeightId correction_gate, correction_up, correction_down, slot_scale, correction_output;
    WeightId confidence, confidence_bias;
};

struct VisionLayerWeights {
    WeightId attention_norm, attention_norm_bias, qkv, qkv_bias, output, output_bias;
    WeightId mlp_norm, mlp_norm_bias, up, up_bias, down, down_bias;
};

// Where the vision tower's matrices live: on the first device, or in pinned host memory, from where
// an encode brings them into its workspace. Its vectors stay on the device either way.
enum class VisionPlacement : std::uint8_t {
    None,
    Device,
    Pinned,
};

// The vision tower (LoadOptions::vision), BF16 matrices and FP32 vectors.
struct VisionWeights {
    WeightId patch_embedding, patch_bias, position_embedding;
    std::vector<VisionLayerWeights> layers;
    WeightId projector_norm, projector_up, projector_up_bias, projector_out, projector_out_bias;
    WeightId image_newline;
};

struct LoadOptions {
    std::filesystem::path artifact;
    std::optional<std::uint32_t> experts_per_token;
    ExpertResidency experts = ExpertResidency::Device;
    std::optional<std::uint64_t> expert_host_bytes;
    // Of the host experts not pinned, at most this many bytes held in locked host memory instead
    // of read from the artifact's files (--expert-locked-mib); unset, as many as the host's
    // available memory less 4 GiB holds.
    std::optional<std::uint64_t> expert_locked_bytes;
    ExpertPinning expert_pinning; // which experts those bytes hold
    std::vector<double> expert_split;
    std::vector<std::vector<std::uint64_t>> expert_counts;
    bool load_engram = true;
    std::filesystem::path engram_table;
    bool host_embedding = false; // the token table in mapped host memory, read over the bus
    bool dfly2          = false; // the artifact's draft model too, on the first device
    VisionPlacement vision = VisionPlacement::None; // the vision tower too
};

class Model {
public:
    ~Model();
    Model(const Model&)            = delete;
    Model& operator=(const Model&) = delete;

    [[nodiscard]] const TextConfig& config() const noexcept { return config_; }
    [[nodiscard]] const TextWeights& weights() const noexcept { return weights_; }
    // The draft model, with LoadOptions::dfly2.
    [[nodiscard]] const std::optional<Dfly2Config>& dfly2_config() const noexcept {
        return dfly2_config_;
    }
    [[nodiscard]] const std::optional<Dfly2Weights>& dfly2() const noexcept { return dfly2_; }
    // The vision tower, with LoadOptions::vision.
    [[nodiscard]] const std::optional<VisionConfig>& vision_config() const noexcept {
        return vision_config_;
    }
    [[nodiscard]] const std::optional<VisionWeights>& vision() const noexcept { return vision_; }
    [[nodiscard]] VisionPlacement vision_placement() const noexcept { return vision_placement_; }
    [[nodiscard]] ExpertResidency expert_residency() const noexcept { return expert_residency_; }
    [[nodiscard]] bool expert_parallel() const noexcept { return !expert_owners_.empty(); }
    [[nodiscard]] std::span<const std::uint32_t> experts_held(std::size_t block,
                                                              std::size_t rank) const {
        return expert_owners_.at(block).at(rank);
    }
    [[nodiscard]] const ExpertOwners& expert_owners() const noexcept { return expert_owners_; }
    [[nodiscard]] std::span<const ExpertBanks> expert_banks() const noexcept { return expert_banks_; }
    [[nodiscard]] std::uint64_t expert_pinned_bytes() const noexcept;
    [[nodiscard]] std::uint64_t expert_file_bytes() const noexcept;
    [[nodiscard]] const std::vector<std::filesystem::path>& expert_files() const noexcept {
        return expert_files_;
    }
    [[nodiscard]] const std::vector<std::int32_t>& engram_token_map() const noexcept {
        return engram_token_map_;
    }
    [[nodiscard]] const std::optional<EngramTableSource>& engram_table() const noexcept {
        return engram_table_;
    }
    [[nodiscard]] const BoundWeight& weight(WeightId id) const { return bound_.at(id.index); }
    [[nodiscard]] std::span<const BoundWeight> weight_data() const noexcept { return bound_; }
    [[nodiscard]] ops::WeightInput input(WeightId id) const;
    // The tables of an STQ bank's input basis on device `rank`.
    [[nodiscard]] RpbhInput input_basis(const qwen3_5::RpbhUse& basis, std::size_t rank) const {
        return replicas_.rpbh_input(bound_, basis, rank);
    }
    [[nodiscard]] const FrontendResources& resources() const noexcept { return resources_; }
    [[nodiscard]] const InstanceInfo& info() const noexcept { return info_; }
    [[nodiscard]] const artifact::MaterializationStats& storage_stats() const noexcept {
        return backing_.stats();
    }

private:
    friend std::unique_ptr<Model> load_model(const artifact::Reader&, const LoadOptions&,
                                             DeviceContext&, const StartupObserver*);
    Model(TextConfig config, TextWeights weights, std::vector<BoundWeight> bound,
          FrontendResources resources, InstanceInfo info, artifact::MaterializedArtifact backing);

    artifact::MaterializedArtifact backing_;
    TextConfig config_;
    TextWeights weights_;
    std::optional<Dfly2Config> dfly2_config_;
    std::optional<Dfly2Weights> dfly2_;
    std::optional<VisionConfig> vision_config_;
    std::optional<VisionWeights> vision_;
    VisionPlacement vision_placement_ = VisionPlacement::None;
    std::vector<BoundWeight> bound_;
    qwen3_5::AuxiliaryReplicas replicas_; // of the STQ input bases, for the other ranks' experts
    FrontendResources resources_;
    InstanceInfo info_;
    ExpertResidency expert_residency_ = ExpertResidency::Device;
    ExpertOwners expert_owners_;
    std::vector<ExpertBanks> expert_banks_;
    std::vector<std::filesystem::path> expert_files_;
    std::vector<std::int32_t> engram_token_map_;
    std::optional<EngramTableSource> engram_table_;
};

[[nodiscard]] bool is_hy4_flash(const artifact::Reader& reader);
// Whether the artifact carries the draft model.
[[nodiscard]] bool has_dfly2(const artifact::Reader& reader);
// Whether the artifact carries the vision tower.
[[nodiscard]] bool has_vision(const artifact::Reader& reader);

[[nodiscard]] std::unique_ptr<Model> load_model(const artifact::Reader& reader,
                                                const LoadOptions& options, DeviceContext& device,
                                                const StartupObserver* observer = nullptr);

[[nodiscard]] std::vector<double> default_expert_split(const artifact::Reader& reader,
                                                       std::span<const std::uint64_t> free_bytes,
                                                       std::span<const double> speed,
                                                       std::optional<std::uint64_t> reserve = {},
                                                       bool host_embedding = false,
                                                       bool dfly2          = false,
                                                       bool vision         = false);

} // namespace ninfer::models::hy4_flash
