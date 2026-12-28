#pragma once

// Muse Glimmer 1.5: the immutable model a v3 artifact of tools/convert/muse_glimmer.py describes.
// The text matrices keep the release's NVFP4 codes, block scales and FP32 divisor (the MLPs with
// their calibrated activation divisors); the vision tower's attention and fc2 matrices keep their
// MXFP8 codes and exponents, its fc1 NVFP4, the rest BF16; norms, biases and the ablation vectors
// are FP32. An artifact of a GGUF keeps each text matrix in its own ggml blocks and the token table
// in BF16 or GGUF blocks. Scaled Hadamard matrices bind their own FP32 channel factors. Any matrix
// may be an STQ one, whose Use names the RPBH basis of its input (Weight::rpbh).
// The frontend resources are the release's tokenizer and chat template, which the shared
// frontend serves in its Muse Glimmer dialect.

#include "artifact/materializer.h"
#include "core/device.h"
#include "core/device_buffer.h"
#include "core/startup.h"
#include "models/dflash2/drafter.h"
#include "models/muse_glimmer/config.h"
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
#include <unordered_map>
#include <utility>
#include <vector>

namespace ninfer::artifact {
class Reader;
}

namespace ninfer::models::muse_glimmer {

using qwen3_5::BoundWeight;
using qwen3_5::FrontendResources;
using qwen3_5::InstanceInfo;
using qwen3_5::WeightId;

struct LayerWeights {
    // The centered norms' gains 1 + w, FP32: before and after the attention and the MLP.
    WeightId input_norm, post_attention_norm, ffn_norm, post_ffn_norm;
    // One [Q; K; V; gate] parent, and O; one [gate; up] parent, and down. A GGUF's are a matrix
    // each.
    WeightId query, key, value, gate, output;
    WeightId mlp_gate, mlp_up, mlp_down;
};

struct TextWeights {
    WeightId token_embedding, output_head, final_norm;
    std::optional<qwen3_5::RpbhUse> token_basis; // of STQ rows
    std::vector<LayerWeights> layers;
};

// Tensor parallelism (LoadOptions::tensor_split): what one rank computes of every block. Its query
// heads with the KV heads they read (the rows of the [Q; K; V; gate] parent and the input columns
// of O), and its run of the MLP's middle rows (the rows of [gate; up] and the input columns of
// down). With more ranks than KV heads the ranks past them hold no attention. Its rows of the head:
// every row on rank 0 where the ranks do not divide it (divides_head()).
struct TensorShare {
    std::uint32_t kv_head_begin = 0, kv_head_end = 0;
    std::uint64_t mlp_begin = 0, mlp_end = 0;
    std::uint64_t head_begin = 0, head_end = 0;

    [[nodiscard]] bool attends() const noexcept { return kv_head_end > kv_head_begin; }
};

// One rank's block weights and replicas: its pieces of the block matrices, its copies of the
// norms and the ablation's directions, the token table it gathers from (rank 0's when mapped host
// memory holds it), and its rows of the head (TensorShare::head_begin; none: no weight).
struct RankWeights {
    struct Scales {
        WeightId input;
        std::optional<WeightId> output;
    };

    // Index in the bound weights of this rank's matrix -> the matching channel vectors.
    std::unordered_map<std::size_t, Scales> scales;
    WeightId token_embedding, final_norm, output_head;
    std::vector<LayerWeights> layers;
    std::optional<std::vector<WeightId>> attention_ablation, mlp_ablation;
};

struct VisionLayerWeights {
    WeightId norm1_weight, norm1_bias, norm2_weight, norm2_bias;
    WeightId query, key, value, output;                     // MXFP8
    WeightId query_bias, key_bias, value_bias, output_bias; // FP32
    WeightId fc1, fc1_bias, fc2, fc2_bias;                  // NVFP4, FP32, MXFP8, FP32
};

struct VisionWeights {
    WeightId patch_embedding, position_table;
    WeightId ln_pre_weight, ln_pre_bias, ln_post_weight, ln_post_bias;
    WeightId adapter_fc1, adapter_fc2, projection;
    std::vector<VisionLayerWeights> layers;
};

// The ablation's unit directions v, FP32 [hidden], per block: the attention's and the MLP's.
struct AblationWeights {
    std::vector<WeightId> attention, mlp;
};

// What one rank runs of the DFlash2 drafter: the whole of it, or the rank's part of a divided one
// (dflash2::Share), whose config counts the rank's own heads and middle rows.
struct RankDrafter {
    dflash2::Config config;
    dflash2::Operands operands;
};

struct LoadOptions {
    std::filesystem::path artifact;
    // Binds the artifact's vision tower (its `vision` component).
    bool vision = false;
    // Keeps the tower's block matrices (attention, fc1 and fc2) in pinned host memory, which the
    // tower copies to a device window a block at a time (--vision-residency overlay).
    bool vision_overlay = false;
    // Binds the artifact's DFlash2 drafter (its `dflash2` component).
    bool dflash2 = false;
    // Applies the artifact's ablation (its `ablation` component) when it has one; false runs the
    // release's model from an artifact that carries one (the real-artifact tests compare both).
    bool ablation = true;
    // Keeps the token table in pinned host memory mapped into the device, which the gathers
    // read in place over the bus (--embedding-residency host), instead of in device memory.
    bool host_embedding = false;
    // Tensor parallelism over the device context's ranks: each rank's relative share, one positive
    // weight per device (empty: one device). The vision tower stays on rank 0.
    std::vector<double> tensor_split;
    // The ranks divide the head, and with it the drafter, where they can (divides_head()); false
    // keeps both on rank 0 (the real-artifact tests compare the two).
    bool divide_head = true;
};

class Model {
public:
    ~Model();
    Model(const Model&)            = delete;
    Model& operator=(const Model&) = delete;

    [[nodiscard]] const TextConfig& config() const noexcept { return config_; }
    [[nodiscard]] const TextWeights& weights() const noexcept { return weights_; }
    [[nodiscard]] const BoundWeight& weight(WeightId id) const { return bound_.at(id.index); }
    [[nodiscard]] std::span<const BoundWeight> weight_data() const noexcept { return bound_; }
    [[nodiscard]] ops::WeightInput input(WeightId id) const;
    [[nodiscard]] ScaledHadamard scaled_basis(WeightId id, std::size_t rank) const;
    // A rank's token table `table`, whose STQ rows leave the table's basis.
    [[nodiscard]] Weight token_table(WeightId table) const;
    [[nodiscard]] const FrontendResources& resources() const noexcept { return resources_; }
    [[nodiscard]] const InstanceInfo& info() const noexcept { return info_; }
    [[nodiscard]] const artifact::MaterializationStats& storage_stats() const noexcept {
        return backing_.stats();
    }
    // Tensor parallelism: the ranks and each one's share and weights (rank 0's layers are
    // weights().layers). One rank holds every block whole.
    [[nodiscard]] std::size_t ranks() const noexcept { return shares_.size(); }
    [[nodiscard]] const TensorShare& share(std::size_t rank) const { return shares_.at(rank); }
    [[nodiscard]] const RankWeights& rank_weights(std::size_t rank) const {
        return rank_weights_.at(rank);
    }

    // A dense model: every weight is resident on the device.
    [[nodiscard]] static constexpr ExpertResidency expert_residency() noexcept {
        return ExpertResidency::Device;
    }

    // The vision tower (LoadOptions::vision).
    [[nodiscard]] const std::optional<VisionConfig>& vision_config() const noexcept {
        return vision_config_;
    }
    [[nodiscard]] const std::optional<VisionWeights>& vision() const noexcept { return vision_; }
    // The tower's block matrices are in pinned host memory (LoadOptions::vision_overlay).
    [[nodiscard]] bool vision_overlay() const noexcept { return vision_overlay_; }

    // The DFlash2 drafter's config, whole (LoadOptions::dflash2), and what `rank` runs of it: null
    // on a rank past the first unless the ranks divide it.
    [[nodiscard]] const std::optional<dflash2::Config>& dflash2_config() const noexcept {
        return dflash2_config_;
    }
    [[nodiscard]] const RankDrafter* drafter(std::size_t rank) const noexcept {
        return rank < drafters_.size() ? &drafters_[rank] : nullptr;
    }
    // Whether every rank holds rows of the head, and its part of the drafter when there is one.
    [[nodiscard]] bool head_divided() const noexcept {
        return shares_.size() > 1 && shares_[1].head_end > shares_[1].head_begin;
    }

    // The ablation the model applies, when the artifact carries one and LoadOptions::ablation.
    [[nodiscard]] const std::optional<AblationConfig>& ablation_config() const noexcept {
        return ablation_config_;
    }
    [[nodiscard]] const std::optional<AblationWeights>& ablation() const noexcept {
        return ablation_;
    }

private:
    friend std::unique_ptr<Model> load_model(const artifact::Reader&, const LoadOptions&,
                                             DeviceContext&, const StartupObserver*);
    Model(TextConfig config, TextWeights weights, std::vector<BoundWeight> bound,
          FrontendResources resources, InstanceInfo info, artifact::MaterializedArtifact backing);

    artifact::MaterializedArtifact backing_;
    TextConfig config_;
    TextWeights weights_;
    std::vector<BoundWeight> bound_;
    qwen3_5::AuxiliaryReplicas replicas_; // of the STQ input bases
    FrontendResources resources_;
    InstanceInfo info_;
    std::optional<VisionConfig> vision_config_;
    std::optional<VisionWeights> vision_;
    bool vision_overlay_ = false;
    std::optional<dflash2::Config> dflash2_config_;
    std::vector<RankDrafter> drafters_;
    std::vector<DeviceBuffer> drafter_copies_; // the other ranks' copies of its BF16 tensors
    std::optional<AblationConfig> ablation_config_;
    std::optional<AblationWeights> ablation_;
    std::vector<TensorShare> shares_;
    std::vector<RankWeights> rank_weights_;
};

// Whether the artifact's text component is Muse Glimmer's, and which of its other components it
// carries.
[[nodiscard]] bool is_muse_glimmer(const artifact::Reader& reader);
[[nodiscard]] bool has_vision(const artifact::Reader& reader);
[[nodiscard]] bool has_dflash2(const artifact::Reader& reader);
[[nodiscard]] bool has_ablation(const artifact::Reader& reader);
// Whether the text blocks keep a GGUF's blocks.
[[nodiscard]] bool has_gguf_text(const artifact::Reader& reader);
// Whether some matrix of `component` ("text", "dflash2") is STQ.
[[nodiscard]] bool has_stq(const artifact::Reader& reader, std::string_view component);
// Whether the text blocks keep packed INT4 in the tensor cores' order, which --int4-w4a8 multiplies.
[[nodiscard]] bool has_packed_int4_text(const artifact::Reader& reader);

// Whether `ranks` tensor-parallel ranks may divide the head: up to eight of them, whose candidate
// lists one merge takes. The drafter divides with it, which its attention does over two ranks; a
// model that loads one over more keeps both on rank 0, as does one whose stored blocks cut nowhere
// near the shares.
[[nodiscard]] bool divides_head(std::size_t ranks, bool dflash2) noexcept;

// What `--embedding-residency auto` selects: host memory for a GGUF's BF16 table (2.5 GiB; a step
// reads one 13 KiB row of it a token) where this host holds it (qwen3_5::host_embedding_suits), the
// device for the release's packed tables.
[[nodiscard]] bool host_embedding_suits(const artifact::Reader& reader);

[[nodiscard]] std::unique_ptr<Model> load_model(const artifact::Reader& reader,
                                                const LoadOptions& options, DeviceContext& device,
                                                const StartupObserver* observer = nullptr);

} // namespace ninfer::models::muse_glimmer
