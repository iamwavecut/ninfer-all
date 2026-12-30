#include "models/expert_routing.h"
#include "models/hy4_flash/model.h"

#include "artifact/binder.h"
#include "artifact/reader.h"
#include "core/qtype.h"
#include "core/tensor_split.h"
#include "models/qwen3_5/frontend/tokenizer.h"
#include "models/qwen3_5/load/bindings.h"

#include <array>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::models::hy4_flash {
namespace {

using qwen3_5::loading::Bindings;

constexpr std::uint64_t kRowTail = 512;

FrontendResources bind_resources(artifact::Binder& binder, const TextConfig& config, bool vision) {
    const auto component_resource = [&](std::string_view component, std::string_view role) {
        const auto bytes = binder.host_object(binder.resource(component, role));
        return std::string_view(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    };
    const auto resource = [&](std::string_view role) { return component_resource("text", role); };
    FrontendResources out;
    out.tokenizer_json         = resource("tokenizer.json");
    out.tokenizer_config_json  = resource("tokenizer_config.json");
    out.chat_template_jinja    = resource("chat_template.jinja");
    out.generation_config_json = resource("generation_config.json");
    if (vision) {
        out.processor_config_json = component_resource("vision", "processor_config.json");
    }
    out.tokenizer =
        std::make_shared<const qwen3_5::frontend::Tokenizer>(qwen3_5::frontend::TokenizerResources{
            out.tokenizer_json, out.tokenizer_config_json, out.generation_config_json});
    const auto count = out.tokenizer->vocab_size();
    if (!count || count > config.vocab_size || !out.tokenizer->has_exact_token_domain(count)) {
        throw artifact::ArtifactError(
            "Hy4-Flash tokenizer must expose a contiguous public domain within embedding rows");
    }
    out.public_token_count = static_cast<std::uint32_t>(count);
    return out;
}

void tail(Bindings& b, WeightId id) {
    for (const auto& part : b.at(id).reference.binding.parts) {
        if (is_gguf(b.binder.geometry(part.object).format)) {
            b.binder.device_tail(part.object, kRowTail);
        }
    }
}

// The tables of a Use's input basis, as bytes; empty without one.
std::vector<std::byte> basis_tables(const artifact::Reader& reader, const std::string& parameter,
                                    const std::string& input) {
    std::vector<std::byte> out;
    const auto use = reader.directory().uses.find({parameter, input});
    if (use == reader.directory().uses.end()) { return out; }
    for (const auto& [role, binding] : use->second.auxiliaries) {
        for (const auto& part : binding.parts) {
            const auto bytes = reader.read_object(part.object);
            out.insert(out.end(), bytes.begin(), bytes.end());
        }
    }
    return out;
}

Dfly2Weights bind_dfly2(Bindings& b, const artifact::Reader& reader, const TextConfig& target,
                        const Dfly2Config& config) {
    const std::uint64_t h = target.hidden_size, heads = target.num_attention_heads;
    const std::uint64_t q_lora = target.q_lora_rank, kv_lora = target.kv_lora_rank;
    const std::uint64_t values = target.v_head_dim, width = config.intermediate_size;
    const std::uint64_t rank = config.correction_rank, middle = config.correction_intermediate;
    const auto matrix = [&](const std::string& name, std::uint64_t rows, std::uint64_t columns,
                            const std::string& input) {
        return b.parameter("dfly2/" + name, {rows, columns}, {"dfly2/" + input});
    };
    const auto vector = [&](const std::string& name, std::vector<std::uint64_t> shape) {
        return b.direct("dfly2/" + name, std::move(shape), QType::FP32);
    };
    Dfly2Weights out;
    out.embedding_norm = vector("fusion/embedding_norm", {h});
    out.hidden_norm    = vector("fusion/hidden_norm", {h});
    out.projection     = matrix("fusion/projection", h, 2 * h, "fusion/pair");
    out.gates          = vector("fusion/gates", {kDfly2FusedRows, h});
    for (std::size_t i = 0; i < config.target_layers.size(); ++i) {
        const std::string p = "layers/" + std::to_string(i) + "/", a = p + "attention/";
        Dfly2LayerWeights layer;
        layer.input_norm          = vector(p + "input_norm", {h});
        layer.post_attention_norm = vector(p + "post_attention_norm", {h});
        layer.ffn_norm            = vector(p + "ffn_norm", {h});
        layer.q_a                 = matrix(a + "q_a", q_lora, h, p + "attn_input");
        layer.q_a_norm            = vector(a + "q_a_norm", {q_lora});
        layer.q_b       = matrix(a + "q_b", heads * target.qk_head_dim(), q_lora, a + "q_a_out");
        layer.kv_a_mqa  = matrix(a + "kv_a_mqa", target.kv_latent_dim(), h, p + "attn_input");
        layer.kv_a_norm = vector(a + "kv_a_norm", {kv_lora});
        layer.gate      = matrix(a + "gate", heads * values, h, p + "attn_input");
        layer.output    = matrix(a + "output", h, heads * values, a + "gated_out");
        layer.sinks     = vector(a + "sinks", {heads});
        const std::string kv_b = "dfly2/" + a + "kv_b", latent = "dfly2/" + a + "kv_latent";
        const std::string cached =
            "text/layers/" + std::to_string(config.target_layers[i]) + "/attention/";
        if (basis_tables(reader, kv_b, latent) !=
            basis_tables(reader, cached + "kv_b", cached + "kv_latent")) {
            throw artifact::ArtifactError(
                kv_b + " lies in another basis than the latents that its target layer caches");
        }
        layer.kv_b     = b.parameter(kv_b, {heads * (target.qk_nope_head_dim + values), kv_lora});
        layer.kv_basis = b.input_basis(kv_b, latent, kv_lora);
        layer.mlp_gate = matrix(p + "mlp/gate", width, h, p + "mlp_input");
        layer.mlp_up   = matrix(p + "mlp/up", width, h, p + "mlp_input");
        layer.mlp_down = matrix(p + "mlp/down", h, width, p + "mlp_product");
        out.layers.push_back(layer);
    }
    out.final_norm          = vector("final_norm", {h});
    out.pair_hidden_norm    = vector("correction/hidden_norm", {h});
    out.pair_embedding_norm = vector("correction/embedding_norm", {h});
    out.correction_gate     = matrix("correction/gate", middle, 2 * h, "correction/pair");
    out.correction_up       = matrix("correction/up", middle, 2 * h, "correction/pair");
    out.correction_down     = matrix("correction/down", rank, middle, "correction/product");
    out.slot_scale          = vector("correction/slot_scale", {config.drafts});
    out.correction_output   = matrix("correction/output", target.vocab_size, rank, "correction/low");
    out.confidence          = vector("confidence", {h + rank});
    out.confidence_bias     = vector("confidence_bias", {1});
    return out;
}

VisionWeights bind_vision(Bindings& b, const VisionConfig& config, artifact::Residency matrices) {
    const std::uint64_t h = config.hidden_size, width = config.intermediate_size;
    const std::uint64_t big = config.projection_dim, merged = config.merged_features();
    const std::uint64_t positions = std::uint64_t(config.position_grid) * config.position_grid;
    const auto matrix = [&](const std::string& name, std::uint64_t rows, std::uint64_t columns,
                            const std::string& input) {
        return b.parameter("vision/" + name, {rows, columns}, {"vision/" + input}, std::nullopt,
                           matrices);
    };
    const auto vector = [&](const std::string& name, std::vector<std::uint64_t> shape) {
        return b.direct("vision/" + name, std::move(shape), QType::FP32);
    };
    VisionWeights out;
    out.patch_embedding    = matrix("patch_embedding", h, config.patch_features(), "patches");
    out.patch_bias         = vector("patch_bias", {h});
    out.position_embedding = vector("position_embedding", {positions, h});
    for (std::uint32_t i = 0; i < config.num_hidden_layers; ++i) {
        const std::string p = "layers/" + std::to_string(i) + "/";
        VisionLayerWeights layer;
        layer.attention_norm      = vector(p + "attention_norm", {h});
        layer.attention_norm_bias = vector(p + "attention_norm_bias", {h});
        layer.qkv                 = matrix(p + "attention/qkv", 3 * h, h, p + "attention_input");
        layer.qkv_bias            = vector(p + "attention/qkv_bias", {3 * h});
        layer.output              = matrix(p + "attention/output", h, h, p + "attention_output");
        layer.output_bias         = vector(p + "attention/output_bias", {h});
        layer.mlp_norm            = vector(p + "mlp_norm", {h});
        layer.mlp_norm_bias       = vector(p + "mlp_norm_bias", {h});
        layer.up                  = matrix(p + "mlp/up", width, h, p + "mlp_input");
        layer.up_bias             = vector(p + "mlp/up_bias", {width});
        layer.down                = matrix(p + "mlp/down", h, width, p + "mlp_hidden");
        layer.down_bias           = vector(p + "mlp/down_bias", {h});
        out.layers.push_back(layer);
    }
    out.projector_norm     = vector("projector/norm", {h});
    out.projector_up       = matrix("projector/up", merged, merged, "merged");
    out.projector_up_bias  = vector("projector/up_bias", {merged});
    out.projector_out      = matrix("projector/out", big, merged, "projector_hidden");
    out.projector_out_bias = vector("projector/out_bias", {big});
    out.image_newline      = vector("image_newline", {big});
    return out;
}

} // namespace

Model::Model(TextConfig config, TextWeights weights, std::vector<BoundWeight> bound,
             FrontendResources resources, InstanceInfo info, artifact::MaterializedArtifact backing)
    : backing_(std::move(backing)), config_(std::move(config)), weights_(std::move(weights)),
      bound_(std::move(bound)), resources_(std::move(resources)), info_(std::move(info)) {}

Model::~Model() = default;

std::uint64_t Model::expert_pinned_bytes() const noexcept {
    std::uint64_t bytes = 0;
    for (const auto& bank : expert_banks_) {
        for (const auto& expert : bank.delivery.experts) {
            for (const auto& blob : expert) {
                if (blob.pinned) { bytes += blob.bytes; }
            }
        }
    }
    return bytes;
}

std::uint64_t Model::expert_file_bytes() const noexcept {
    std::uint64_t bytes = 0;
    for (const auto& bank : expert_banks_) {
        for (const auto& expert : bank.delivery.experts) {
            for (const auto& blob : expert) {
                if (!blob.pinned) { bytes += blob.bytes; }
            }
        }
    }
    return bytes;
}

ops::WeightInput Model::input(WeightId id) const {
    return qwen3_5::matrix_input(bound_, replicas_, id);
}

std::vector<double> default_expert_split(const artifact::Reader& reader,
                                         std::span<const std::uint64_t> free_bytes,
                                         std::span<const double> speed,
                                         std::optional<std::uint64_t> reserve,
                                         bool host_embedding, bool dfly2, bool vision) {
    return models::default_expert_split(
        reader,
        [host_embedding, dfly2, vision](std::string_view name) {
            return (name.starts_with("text/") &&
                    !(host_embedding && name == "text/token_embedding")) ||
                   (dfly2 && name.starts_with("dfly2/")) ||
                   (vision && name.starts_with("vision/"));
        },
        [](std::string_view name) {
            return name.ends_with("/moe/gate_up") || name.ends_with("/moe/gate") ||
                   name.ends_with("/moe/up") || name.ends_with("/moe/down");
        },
        free_bytes, speed, reserve);
}

bool is_hy4_flash(const artifact::Reader& reader) {
    const auto& components = reader.directory().components;
    const auto text        = components.find("text");
    if (text == components.end()) { return false; }
    const auto& config = text->second.config;
    return config.is_object() && config.contains("architectures") &&
           config.at("architectures").is_array() && config.at("architectures").size() == 1 &&
           config.at("architectures")[0] == "HYV4FlashForCausalLM";
}

bool has_dfly2(const artifact::Reader& reader) {
    return reader.directory().components.contains("dfly2");
}

bool has_vision(const artifact::Reader& reader) {
    return reader.directory().components.contains("vision");
}

std::unique_ptr<Model> load_model(const artifact::Reader& reader, const LoadOptions& options,
                                  DeviceContext& device, const StartupObserver* observer) {
    if (!is_hy4_flash(reader)) {
        throw artifact::ArtifactError("the artifact's text component is not HYV4FlashForCausalLM");
    }
    TextConfig config = parse_text_config(reader.directory().component("text").config);
    override_experts_per_token(config.top_k_experts, config.num_experts,
                               options.experts_per_token);
    std::optional<EngramTableSource> engram_src;
    std::vector<std::int32_t> tok_map;
    if (config.engram.enabled() && options.load_engram) {
        engram_src = engram_table_source(reader, options.artifact, config, options.engram_table);
        tok_map    = engram_token_map(reader, config);
    }

    const bool vision = options.vision != VisionPlacement::None;
    if (vision && !has_vision(reader)) {
        throw artifact::ArtifactError("the artifact carries no vision tower");
    }
    artifact::Binder binder(reader);
    FrontendResources resources = bind_resources(binder, config, vision);
    Bindings b(binder);
    const bool offload = options.experts != ExpertResidency::Device;
    ExpertOwners owners;
    if (!options.expert_split.empty()) {
        if (offload) {
            throw std::invalid_argument("Hy4-Flash: the executor divides host and disk experts");
        }
        if (options.expert_split.size() != device.size() || device.size() < 2) {
            throw std::invalid_argument("expert parallelism needs one share per device rank");
        }
        // STQ experts may differ in width, so a device's share is of each layer's bytes.
        std::vector<std::vector<std::uint64_t>> bytes;
        for (std::uint32_t i = 0; i < config.num_hidden_layers; ++i) {
            if (config.is_dense(i)) { continue; }
            const std::string m = "text/layers/" + std::to_string(i) + "/moe/";
            std::vector<std::string> banks{m + "down"};
            if (split_expert_banks(binder, m)) {
                banks.insert(banks.end(), {m + "gate", m + "up"});
            } else {
                banks.push_back(m + "gate_up");
            }
            bytes.push_back(expert_bytes(reader, banks, config.num_experts));
        }
        owners = place_experts(config.num_experts, config.moe_layer_count(),
                               split_shares(config.num_experts,
                                            unit_positions(config.num_experts, 1),
                                            options.expert_split),
                               options.expert_counts, bytes);
    } else if (!options.expert_counts.empty()) {
        throw std::invalid_argument("Hy4-Flash: expert placement requires --tensor-parallel");
    } else if (device.size() != 1 && !offload) {
        throw std::invalid_argument(
            "Hy4-Flash runs on one device, or divides its experts over several with "
            "--tensor-parallel");
    }

    std::vector<ExpertBankReferences> expert_references;
    const std::uint64_t h       = config.hidden_size;
    const std::uint64_t hc      = config.hc_mult;
    const std::uint64_t q_lora  = config.q_lora_rank;
    const std::uint64_t kv_lora = config.kv_lora_rank;
    const std::uint64_t qk_nope = config.qk_nope_head_dim;
    const std::uint64_t qk_rope = config.qk_rope_head_dim;
    const std::uint64_t qk_dim  = config.qk_head_dim();
    const std::uint64_t v_dim   = config.v_head_dim;

    TextWeights weights;
    weights.token_embedding = b.parameter("text/token_embedding", {config.vocab_size, h}, {}, {},
                                          options.host_embedding ? artifact::Residency::Mapped
                                                                 : artifact::Residency::Device);
    weights.token_basis = b.table_basis("text/token_embedding", h);
    weights.output_head     = b.parameter("text/output_head", {config.vocab_size, h},
                                          {"text/final_hidden"});
    weights.final_norm      = b.direct("text/final_norm", {h}, QType::FP32);
    weights.hc_head_fn      = b.direct("text/hc_head_fn", {hc, hc * h}, QType::FP32);
    weights.hc_head_base    = b.direct("text/hc_head_base", {hc}, QType::FP32);
    weights.hc_head_scale   = b.direct("text/hc_head_scale", {1}, QType::FP32);
    tail(b, weights.output_head);

    for (std::uint32_t i = 0; i < config.num_hidden_layers; ++i) {
        const std::string p  = "text/layers/" + std::to_string(i) + "/";
        const std::string a  = p + "attention/";
        const std::uint64_t nh = config.heads(i);
        LayerWeights layer;
        layer.hc_attn.fn    = b.direct(p + "hc_attn/fn", {2 * hc, hc * h}, QType::FP32);
        layer.hc_attn.base  = b.direct(p + "hc_attn/base", {2 * hc}, QType::FP32);
        layer.hc_attn.scale = b.direct(p + "hc_attn/scale", {2}, QType::FP32);
        layer.hc_ffn.fn     = b.direct(p + "hc_ffn/fn", {2 * hc, hc * h}, QType::FP32);
        layer.hc_ffn.base   = b.direct(p + "hc_ffn/base", {2 * hc}, QType::FP32);
        layer.hc_ffn.scale  = b.direct(p + "hc_ffn/scale", {2}, QType::FP32);

        layer.input_norm          = b.direct(p + "input_norm", {h}, QType::FP32);
        layer.post_attention_norm = b.direct(p + "post_attention_norm", {h}, QType::FP32);
        layer.ffn_norm            = b.direct(p + "ffn_norm", {h}, QType::FP32);
        layer.post_ffw_norm       = b.direct(p + "post_ffw_norm", {h}, QType::FP32);

        layer.attention.q_a       = b.parameter(a + "q_a", {q_lora, h}, {p + "attn_input"});
        layer.attention.q_a_norm  = b.direct(a + "q_a_norm", {q_lora}, QType::FP32);
        layer.attention.q_b       = b.parameter(a + "q_b", {nh * qk_dim, q_lora}, {a + "q_a_out"});
        layer.attention.kv_a_mqa  = b.parameter(a + "kv_a_mqa", {kv_lora + qk_rope, h}, {p + "attn_input"});
        layer.attention.kv_a_norm = b.direct(a + "kv_a_norm", {kv_lora}, QType::FP32);
        if (reader.directory().bindings.contains(a + "kv_b")) {
            layer.attention.kv_b     = b.parameter(a + "kv_b", {nh * (qk_nope + v_dim), kv_lora});
            layer.attention.kv_basis = b.input_basis(a + "kv_b", a + "kv_latent", kv_lora);
            tail(b, *layer.attention.kv_b);
        } else {
            layer.attention.k_b = b.parameter(a + "k_b", {nh * kv_lora, qk_nope});
            layer.attention.v_b = b.parameter(a + "v_b", {nh * v_dim, kv_lora});
            tail(b, *layer.attention.k_b);
            tail(b, *layer.attention.v_b);
        }
        layer.attention.gate      = b.parameter(a + "gate", {nh * v_dim, h}, {p + "attn_input"});
        layer.attention.output    = b.parameter(a + "output", {h, nh * v_dim}, {a + "gated_out"});
        layer.attention.sinks     = b.direct(a + "sinks", {nh}, QType::FP32);
        tail(b, layer.attention.q_a);
        tail(b, layer.attention.q_b);
        tail(b, layer.attention.kv_a_mqa);
        tail(b, layer.attention.gate);
        tail(b, layer.attention.output);

        if (!config.is_swa(i)) {
            const std::string ix    = p + "indexer/";
            const std::uint64_t nih = config.index_heads;
            const std::uint64_t nid = config.index_dim;
            IndexerWeights idx;
            idx.q_b        = b.parameter(ix + "q_b", {nih * nid, q_lora}, {a + "q_a_out"});
            idx.k          = b.parameter(ix + "k", {nid, h}, {p + "attn_input"});
            idx.k_norm     = b.direct(ix + "k_norm", {nid}, QType::FP32);
            idx.proj       = b.direct(ix + "proj", {nih, h}, QType::FP32);
            idx.comp_value = b.direct(ix + "comp_value", {nid, nid}, QType::FP32);
            idx.comp_gate  = b.direct(ix + "comp_gate", {nid, nid}, QType::FP32);
            idx.comp_ape   = b.direct(ix + "comp_ape", {config.index_kpool, nid}, QType::FP32);
            idx.comp_norm  = b.direct(ix + "comp_norm", {nid}, QType::FP32);
            tail(b, idx.q_b);
            tail(b, idx.k);
            layer.indexer = idx;
        }

        if (config.engram.index(i) >= 0) {
            const std::string en       = p + "engram/";
            const std::uint64_t n_cols = config.engram.columns();
            const std::uint64_t hd     = config.engram.head_dim;
            EngramWeights eng;
            eng.kv          = b.parameter(en + "kv", {(hc + 1) * h, n_cols * hd}, {en + "rows"});
            eng.kv_b        = b.direct(en + "kv_b", {hc + 1, h}, QType::FP32);
            eng.gate        = b.direct(en + "gate", {hc, h}, QType::FP32);
            eng.lookup_norm = b.direct(en + "lookup_norm", {n_cols, hd}, QType::FP32);
            eng.pre_gamma   = b.direct(en + "pre_gamma", {h}, QType::FP32);
            eng.hc_scale    = b.direct(en + "hc_scale", {hc, h}, QType::FP32);
            tail(b, eng.kv);
            layer.engram = eng;
        }

        if (config.is_dense(i)) {
            const std::uint64_t w = config.intermediate_size;
            layer.mlp_gate = b.parameter(p + "mlp/gate", {w, h}, {p + "mlp_input"});
            layer.mlp_up   = b.parameter(p + "mlp/up", {w, h}, {p + "mlp_input"});
            layer.mlp_down = b.parameter(p + "mlp/down", {h, w}, {p + "mlp_product"});
            tail(b, *layer.mlp_gate);
            tail(b, *layer.mlp_up);
            tail(b, *layer.mlp_down);
        } else {
            const std::uint64_t e   = config.num_experts;
            const std::uint64_t w   = config.moe_intermediate;
            const std::uint64_t lat = config.expert_latent_size;
            const std::uint64_t s   = config.shared_intermediate();
            const std::string m     = p + "moe/";
            MoeWeights moe;
            moe.router = b.direct(m + "router", {e, h}, QType::FP32);
            if (reader.directory().bindings.contains(m + "router_bias")) {
                moe.router_bias = b.direct(m + "router_bias", {e}, QType::FP32);
            }
            moe.routed_down = b.parameter(m + "routed_down", {lat, h}, {m + "input"});
            moe.routed_up   = b.parameter(m + "routed_up", {h, lat}, {m + "routed_out"});
            moe.shared_gate = b.parameter(m + "shared_gate", {s, h}, {m + "input"});
            moe.shared_up   = b.parameter(m + "shared_up", {s, h}, {m + "input"});
            moe.shared_down = b.parameter(m + "shared_down", {h, s}, {m + "shared_product"});
            tail(b, moe.routed_down);
            tail(b, moe.routed_up);
            tail(b, moe.shared_gate);
            tail(b, moe.shared_up);
            tail(b, moe.shared_down);
            // STQ banks share one form: joined [gate; up] rows, each bank with its input's basis.
            if (!split_expert_banks(binder, m)) {
                moe.gate_up_basis = b.input_basis(m + "gate_up", m + "routed_in", lat);
            }
            moe.down_basis = b.input_basis(m + "down", m + "product", w);
            if (offload) {
                const auto residency = options.experts == ExpertResidency::Host
                                           ? artifact::Residency::PinnedOrFiles
                                           : artifact::Residency::Values;
                expert_references.push_back(expert_bank_references(
                    binder, m, m + "routed_in", m + "product", e, w, lat, residency));
            } else if (!owners.empty()) {
                for (std::size_t r = 0; r < device.size(); ++r) {
                    const auto held    = owners[i - config.dense_layers][r];
                    const auto down    = qwen3_5::loading::expert_rows(held, lat);
                    const auto bank    = [&](std::vector<WeightId>& shares, const char* name,
                                          std::uint64_t rows) {
                        shares.push_back(b.piece(m + name, {e * rows, lat}, {m + "routed_in"}, {},
                                                    r, qwen3_5::loading::expert_rows(held, rows)));
                        tail(b, shares.back());
                    };
                    if (split_expert_banks(binder, m)) {
                        bank(moe.gate_up_shares, "gate", w);
                        bank(moe.up_shares, "up", w);
                    } else {
                        bank(moe.gate_up_shares, "gate_up", 2 * w);
                    }
                    moe.down_shares.push_back(
                        b.piece(m + "down", {e * lat, w}, {m + "product"}, {}, r, down));
                    tail(b, moe.down_shares.back());
                }
            } else {
                if (split_expert_banks(binder, m)) {
                    moe.gate_up = b.parameter(m + "gate", {e * w, lat}, {m + "routed_in"});
                    moe.up      = b.parameter(m + "up", {e * w, lat}, {m + "routed_in"});
                    tail(b, *moe.up);
                } else {
                    moe.gate_up = b.parameter(m + "gate_up", {e * 2 * w, lat}, {m + "routed_in"});
                }
                moe.down    = b.parameter(m + "down", {e * lat, w}, {m + "product"});
                tail(b, *moe.gate_up);
                tail(b, *moe.down);
            }
            layer.moe = std::move(moe);
        }
        weights.layers.push_back(std::move(layer));
    }

    std::optional<Dfly2Config> dfly2_config;
    std::optional<Dfly2Weights> dfly2;
    if (options.dfly2) {
        if (!has_dfly2(reader)) {
            throw artifact::ArtifactError("the artifact carries no draft model (convert with "
                                          "--components text,dfly2 and --source dfly2=PATH)");
        }
        dfly2_config = parse_dfly2_config(reader.directory().component("dfly2").config, config);
        dfly2        = bind_dfly2(b, reader, config, *dfly2_config);
    }
    std::optional<VisionConfig> vision_config;
    std::optional<VisionWeights> vision_weights;
    if (vision) {
        vision_config = parse_vision_config(reader.directory().component("vision").config, config);
        vision_weights = bind_vision(b, *vision_config,
                                     options.vision == VisionPlacement::Pinned
                                         ? artifact::Residency::Pinned
                                         : artifact::Residency::Device);
    }

    InstanceInfo info;
    info.name            = reader.directory().metadata.value("name", std::string("Hy4-Flash"));
    info.metadata_json   = reader.directory().metadata.dump();
    info.provenance_json = reader.directory().provenance.dump();
    info.artifact_id     = reader.artifact_id();
    info.base_artifact_id = reader.base_artifact_id();
    info.expert_counts   = reader.directory().expert_counts;
    auto pending         = std::move(b.weights);
    auto materialization = std::move(binder).finish();
    StoredExpertBanks stored_experts(
        reader, expert_references,
        {.experts = config.num_experts,
         .width   = config.moe_intermediate,
         .input   = config.expert_latent_size});
    if (options.experts == ExpertResidency::Host) {
        order_pinned_experts(materialization, device, reader, "hy4-flash", stored_experts.pieces(),
                             options.expert_pinning);
    }
    auto backing         = artifact::materialize(
        reader, std::move(materialization), device, observer, nullptr,
        {.files_after_bytes    = options.expert_host_bytes,
         .later_pins_bytes     = options.expert_pinning.later_pins_bytes,
         .locked_after_bytes   = options.expert_locked_bytes,
         .device_shortage_hint = qwen3_5::loading::device_experts_hint(options.experts, true)});
    auto bound = qwen3_5::loading::resolve_weights(std::move(pending), backing);


    auto model = std::unique_ptr<Model>(new Model(std::move(config), std::move(weights),
                                                  std::move(bound), std::move(resources),
                                                  std::move(info), std::move(backing)));
    model->replicas_         = qwen3_5::AuxiliaryReplicas(model->bound_, device);
    // Every rank may serve host and disk experts, whose banks are bound to none.
    for (std::size_t r = 1; offload && r < device.size(); ++r) {
        for (const LayerWeights& layer : model->weights_.layers) {
            if (!layer.moe) { continue; }
            for (const auto& basis : {layer.moe->gate_up_basis, layer.moe->down_basis}) {
                if (basis) { model->replicas_.add(model->bound_, *basis, r, device); }
            }
        }
    }
    model->dfly2_config_     = std::move(dfly2_config);
    model->dfly2_            = std::move(dfly2);
    model->vision_config_    = std::move(vision_config);
    model->vision_           = std::move(vision_weights);
    model->vision_placement_ = options.vision;
    model->expert_residency_ = options.experts;
    model->expert_owners_    = std::move(owners);
    model->expert_banks_     = std::move(stored_experts).resolve(reader, model->backing_);
    model->engram_token_map_ = std::move(tok_map);
    model->engram_table_     = std::move(engram_src);
    if (options.experts == ExpertResidency::Disk || model->expert_file_bytes() > 0) {
        for (const auto& file : reader.directory().files) {
            model->expert_files_.push_back(file.path ? options.artifact.parent_path() / *file.path
                                                     : options.artifact);
        }
    }
    return model;
}

} // namespace ninfer::models::hy4_flash
