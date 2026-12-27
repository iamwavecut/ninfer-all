#include "models/mistral5/model.h"
#include "artifact/views.h"
#include "core/tensor_split.h"
#include "core/weight_view.h"
#include "models/expert_parallel.h"
#include "models/qwen3_5/frontend/tokenizer.h"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>

namespace ninfer::models::mistral5 {

bool is_mistral5(const artifact::Reader& reader) {
    const auto& parts = reader.directory().components;
    const auto text   = parts.find("text");
    return text != parts.end() && text->second.config.contains("architectures") &&
           text->second.config.at("architectures") ==
               nlohmann::json::array({"Mistral5ForCausalLM"});
}

namespace {

using StqBankReferences = std::array<artifact::ParameterReference, 6>;

// Whether a layer's stored experts have w2 in column tiles, which only w2, only MXFP4 and only the
// kernels of one geometry read.
template <class G>
bool stored_tiles(const artifact::Reader& reader, const std::string& layer,
                  artifact::ObjectHandle w1, artifact::ObjectHandle w2) {
    if (reader.geometry(w1).layout != QuantLayout::GgufBlocks) {
        throw artifact::ArtifactError(layer + "experts/w1 needs rows of ggml blocks");
    }
    if (reader.geometry(w2).layout == QuantLayout::GgufBlocks) { return false; }
    if (reader.geometry(w1).format != QType::GGUF_MXFP4) {
        throw artifact::ArtifactError(layer + "experts/w2 in column tiles needs an MXFP4 w1");
    }
    if (!G::down_tiles) {
        throw artifact::ArtifactError(layer + "experts/w2 is stored in column tiles "
                                              "(column_tiles_m64_v1), which " +
                                      G::name + " has no kernels for");
    }
    return true;
}

template <class G>
std::unique_ptr<Model>
load_as(const artifact::Reader& reader, const std::filesystem::path& path,
        ExpertResidency placement, const artifact::MaterializeOptions& materialize,
        const ExpertPinning& pinning, bool mtp, bool draft_head, bool vision, bool stream_vision,
        bool host_embedding, DeviceContext& device, const StartupObserver* observer,
        std::span<const double> expert_split, const ExpertRouteCounts& expert_counts,
        const MatrixRanks& ranks_of, std::size_t pipeline_ranks,
        std::span<const std::uint32_t> stage_layers) {
    if (pipeline_ranks > 1 && ranks_of.moved()) {
        throw std::invalid_argument("Mistral 5 PP2 and matrix tensor parallelism are exclusive");
    }
    constexpr int hidden = G::hidden, latent = G::latent, width = G::width, heads = G::heads;
    constexpr const char* pattern = G::pattern;
    constexpr int count = int(sizeof(G::pattern)) - 1;
    // A GDP layer's query, key and value rows and its gated output's width; an attention layer's
    // query rows and its indexer's.
    constexpr int gdp_q = heads * key, gdp_k = 3 * gdp_q, gdp_v = 3 * heads * value,
                  gdp_out = heads * value, attention_width = G::query_heads * 256,
                  index_q = G::index_heads * 128;
    const auto& c     = reader.directory().component("text").config;
    const auto& g     = c.at("gdp");
    const auto& m     = c.at("moe");
    const auto& d     = c.at("dsa");
    const auto& floor = g.at("decay").at("lower_bound");
    if (!is_mistral5(reader) || c.at("hybrid_layer_pattern") != pattern ||
        c.at("n_layers") != count || c.at("dim") != hidden || c.at("vocab_size") != vocab ||
        c.at("hidden_dim") != G::mlp || c.at("n_heads") != G::query_heads ||
        c.at("head_dim") != 256 || c.at("n_kv_heads") != 1 || c.at("nope") != "nope" ||
        c.at("norm_eps") != 1e-5 || c.at("ffn_type") != "squared_relu" ||
        c.at("squared_relu_tanh_clamp_scale") != 16 || g.at("num_householder") != 3 ||
        g.at("n_qk_heads") != heads || g.at("n_v_heads") != heads || g.at("qk_head_dim") != key ||
        g.at("v_head_dim") != value || g.at("conv_kernel_size") != 4 ||
        g.at("output_gate") != "mamba2" || g.at("decay").at("activation") != "softplus" ||
        (G::decay_floor == 0.f ? !floor.is_null() : floor != G::decay_floor) ||
        d.at("topk") != index_top || d.at("head_dim") != 128 || d.at("n_heads") != G::index_heads ||
        d.at("rope_head_dim") != 0 ||
        m.at("expert_latent_dim") != latent || m.at("expert_hidden_dim") != width ||
        m.at("num_experts") != experts || m.at("num_experts_per_tok") != selected ||
        m.at("routed_scale") != 3.16 || m.at("num_shared_experts") != 1 ||
        m.at("router_bias_space") != (G::logit_bias ? "logit" : "score") ||
        m.at("renorm_strategy") != "NORMALIZED_SIGMOID" ||
        !m.at("expert_latent_rms_norm").get<bool>() || !m.at("shortcut_moe_pos1").get<bool>() ||
        c.at("residual").at("wide_residual").at("num_residuals") != 3 ||
        c.at("residual").at("wide_residual").at("retention").at("max_forget") != 0.1) {
        throw artifact::ArtifactError(std::string("Expected the ") + G::name +
                                      " GDP, DSA and shortcut MoE configuration");
    }
    auto model        = std::make_unique<Model>();
    auto& out         = *model;
    out.flash         = std::is_same_v<G, Flash>;
    out.placement     = placement;
    out.stq           = c.contains("stq");
    if (out.stq && (!c.at("stq").is_object() ||
                    c.at("stq").value("experts", "") != "pair1_w16" ||
                    c.at("stq").value("tile_order", "") != "pack")) {
        throw artifact::ArtifactError("Expected Mistral 5 PAIR1 STQ experts in pack tile order");
    }
    const std::size_t stored_layers =
        std::size_t(count) - std::size_t(std::count(pattern, pattern + count, 'E'));
    if (pipeline_ranks > 1 && (pipeline_ranks != device.size() || !expert_split.empty())) {
        throw std::invalid_argument(
            "Mistral 5 PP2 loading requires two devices and no expert parallelism");
    }
    out.stages = plan_stages(static_cast<std::uint32_t>(stored_layers), pipeline_ranks, stage_layers);
    out.identity.name = reader.directory().metadata.value("name", std::string(G::name));
    out.identity.artifact_id      = reader.artifact_id();
    out.identity.base_artifact_id = reader.base_artifact_id();
    artifact::Binder binder(reader);
    const auto resource = [&](std::string_view role) {
        const auto bytes = binder.host_object(binder.resource("text", role));
        return std::string_view(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    };
    auto& front                  = out.frontend;
    front.tokenizer_json         = resource("tokenizer.json");
    front.tokenizer_config_json  = resource("tokenizer_config.json");
    front.chat_template_jinja    = resource("chat_template.jinja");
    front.generation_config_json = resource("generation_config.json");
    front.tokenizer =
        std::make_shared<const qwen3_5::frontend::Tokenizer>(qwen3_5::frontend::TokenizerResources{
            front.tokenizer_json, front.tokenizer_config_json, front.generation_config_json});
    if (front.tokenizer->vocab_size() != vocab || !front.tokenizer->has_exact_token_domain(vocab)) {
        throw artifact::ArtifactError("Mistral 5 requires the full Tekken vocabulary");
    }
    front.public_token_count = vocab;
    std::size_t bind_rank = 0;
    std::vector<std::pair<Weight*, artifact::ObjectHandle>> pending, pinned;
    std::vector<std::pair<Matrix*, artifact::ObjectHandle>> mxfp8;
    std::vector<std::pair<Matrix*, artifact::ParameterReference>> blocks;
    std::string component = "text/";
    // A Matrix takes BF16 words plain, in 12 bits each or as MXFP8 rows, or ggml blocks on the
    // device, a Weight the one format `type`. `on`: the device rank that holds the next matrices.
    int on    = 0;
    auto bind = [&](auto& slot, const std::string& name, artifact::Shape shape,
                    QType type                = QType::BF16,
                    artifact::Residency where = artifact::Residency::Device) {
        constexpr bool matrix = std::is_same_v<std::remove_reference_t<decltype(slot)>, Matrix>;
        auto ref = binder.parameter(component + name, shape, where,
                                    matrix ? std::nullopt : std::optional(type));
        if (ref.binding.parts.size() != 1 || ref.binding.parts[0].begin != 0) {
            throw artifact::ArtifactError(name +
                                          " needs a contiguous weight at the start of its object");
        }
        const auto object = ref.binding.parts.front().object;
        if (where == artifact::Residency::Device && bind_rank != 0) {
            binder.device_rank(object, bind_rank);
        }
        Weight* data      = nullptr;
        if constexpr (matrix) {
            const auto& geometry = reader.geometry(object);
            slot.coded           = geometry.format == QType::BF16_C12_G256;
            slot.values          = std::int64_t(shape[0]) * shape[1];
            if (geometry.format == QType::MXFP8) {
                if (geometry.layout != QuantLayout::RowSplit || shape[1] % 256 ||
                    geometry.padded_columns != shape[1] || where != artifact::Residency::Device) {
                    throw artifact::ArtifactError(name + " needs MXFP8 rows of whole 256 columns");
                }
                mxfp8.emplace_back(&slot, object);
            } else if (geometry.layout == QuantLayout::GgufBlocks &&
                       where == artifact::Residency::Device &&
                       !is_gguf_expert_only(geometry.format)) {
                const auto shaped = gguf_block_shape(geometry.format);
                if (shape[1] % std::uint64_t(shaped.elements)) {
                    throw artifact::ArtifactError(name + " needs rows of whole ggml blocks");
                }
                slot.row_bytes = std::int64_t(shape[1]) / shaped.elements * shaped.bytes;
                blocks.emplace_back(&slot, ref);
            } else if (!slot.coded && geometry.format != QType::BF16) {
                throw artifact::ArtifactError(
                    name + " needs BF16 words, plain, in 12 bits each or as MXFP8 rows, or ggml "
                           "blocks");
            }
            if (on != 0) {
                binder.device_rank(object, std::size_t(on));
                slot.rank = on;
            }
            const bool encoded = slot.coded || geometry.format == QType::MXFP8;
            out.coded |= encoded;
            if (encoded && on == 0 && name != "output/weight") {
                out.coded_values = std::max(out.coded_values, slot.values);
            }
            data = &slot.data;
        } else {
            data = &slot;
        }
        if (where == artifact::Residency::Device) { pending.emplace_back(data, object); }
        if (where == artifact::Residency::Pinned) { pinned.emplace_back(data, object); }
        return ref;
    };
    // A direct STQ plane is bound without taking a pinned pointer: host and disk layers are
    // delivered per expert below, and a file fallback must not require a pinned parent.
    auto bind_stq_plane = [&](Weight& slot, const std::string& name, artifact::Shape shape,
                              QType type, artifact::Residency where) {
        auto ref = binder.parameter(component + name, shape, where, type);
        if (ref.binding.parts.size() != 1) {
            throw artifact::ArtifactError(name + ": STQ plane must be one contiguous object");
        }
        const auto& part     = ref.binding.parts.front();
        const auto& geometry = reader.geometry(part.object);
        if (part.begin != 0 || part.end != geometry.elements ||
            geometry.layout != QuantLayout::Contiguous || geometry.format != type ||
            geometry.shape != shape) {
            throw artifact::ArtifactError(name + ": unexpected STQ plane geometry");
        }
        if (where == artifact::Residency::Device) {
            if (bind_rank != 0) { binder.device_rank(part.object, bind_rank); }
            pending.emplace_back(&slot, part.object);
        }
        return ref;
    };
    auto bind_stq_projection = [&](StqMatrix& matrix, const std::string& base, int k, int n,
                                   artifact::Residency where) {
        if (k <= 0 || n <= 0 || k % 128 || n % 128) {
            throw artifact::ArtifactError(base + ": STQ needs whole 128-element transforms");
        }
        const auto found = reader.directory().bindings.find(component + base + "/trellis");
        if (found == reader.directory().bindings.end() || found->second.parts.size() != 1) {
            throw artifact::ArtifactError(base + ": missing STQ trellis bank");
        }
        const auto& geometry = reader.geometry(found->second.parts.front().object);
        if (geometry.format != QType::UINT16 || geometry.layout != QuantLayout::Contiguous ||
            geometry.shape.size() != 4 || geometry.shape[0] != experts ||
            geometry.shape[1] != std::uint64_t(k / 16) || geometry.shape[2] != std::uint64_t(n / 16) ||
            geometry.shape[3] < 24 || geometry.shape[3] > 64 || geometry.shape[3] % 2) {
            throw artifact::ArtifactError(base + ": unexpected PAIR1 trellis geometry");
        }
        const int rate = int(geometry.shape[3]);
        matrix.k = k, matrix.n = n, matrix.rate = rate;
        matrix.trellis_stride = std::int64_t(k / 16) * (n / 16) * rate;
        matrix.suh_stride = k, matrix.svh_stride = n;
        auto trellis = bind_stq_plane(matrix.trellis, base + "/trellis",
                                      {experts, std::uint64_t(k / 16), std::uint64_t(n / 16),
                                       std::uint64_t(rate)},
                                      QType::UINT16, where);
        auto suh = bind_stq_plane(matrix.suh, base + "/suh", {experts, std::uint64_t(k)},
                                  QType::FP16, where);
        auto svh = bind_stq_plane(matrix.svh, base + "/svh", {experts, std::uint64_t(n)},
                                  QType::FP16, where);
        return std::array<artifact::ParameterReference, 3>{std::move(trellis), std::move(suh),
                                                           std::move(svh)};
    };
    auto bind_stq_layer = [&](Layer& layer, const std::string& p, artifact::Residency where) {
        layer.stq = true;
        auto w1 = bind_stq_projection(layer.stq_w1, p + "experts/w1", latent, width, where);
        auto w2 = bind_stq_projection(layer.stq_w2, p + "experts/w2", width, latent, where);
        auto meta = binder.parameter(component + p + "experts/pair1_meta", {1, 4},
                                     artifact::Residency::Values, QType::INT32);
        const auto values = binder.values(meta.binding, QType::INT32).integers();
        if (values.size() != 4 || values[0] != experts || values[1] != width ||
            values[2] != layer.stq_w1.rate || values[3] != layer.stq_w2.rate) {
            throw artifact::ArtifactError(p + "experts/pair1_meta: STQ geometry or rate mismatch");
        }
        return StqBankReferences{std::move(w1[0]), std::move(w1[1]), std::move(w1[2]),
                                 std::move(w2[0]), std::move(w2[1]), std::move(w2[2])};
    };
    // The format of the token table or of a layer's stored experts, where it is one of ggml's block
    // types whose products need no rotated input and have expert kernels.
    const auto block_format = [&](const std::string& name) -> std::optional<QType> {
        const auto& bindings = reader.directory().bindings;
        const auto found     = bindings.find(component + name);
        if (found == bindings.end() || found->second.parts.size() != 1) { return std::nullopt; }
        const QType format = reader.geometry(found->second.parts[0].object).format;
        if (!is_gguf(format) || is_gguf_expert_only(format) || format == QType::GGUF_PTQ1_0) {
            return std::nullopt;
        }
        return format;
    };
    const auto table_format = block_format("tok_embeddings/weight");
    const auto table        = bind(
        out.embedding, "tok_embeddings/weight", {vocab, hidden}, table_format.value_or(QType::BF16),
        host_embedding ? artifact::Residency::Mapped : artifact::Residency::Device);
    on = ranks_of.head;
    bind(out.head, "output/weight", {vocab, hidden});
    on = 0;
    bind(out.norm, "norm/weight", {hidden});
    bind(out.readout, "wide_residual_readout/read_logit", {3});
    std::vector<ExpertBankReferences> banks;
    std::vector<StqBankReferences> stq_banks;
    std::vector<std::vector<ExpertPieces>> stq_pinning;
    out.layers.reserve(count + 1);
    // Expert parallelism over the devices' own experts: each rank's experts of each MoE layer, the
    // MTP layer's in plain ranges (no profile counts its routes).
    const std::size_t expert_ranks = expert_split.size();
    std::vector<std::tuple<std::size_t, int, bool, artifact::ObjectHandle>> pieces;
    if (expert_ranks) {
        if (placement != ExpertResidency::Device || expert_ranks != device.size() || expert_ranks < 2) {
            throw std::invalid_argument("Mistral 5 divides its device experts over two or more "
                                        "devices, a share each");
        }
        out.ends = split_shares(experts, unit_positions(experts, 1), expert_split);
        if (out.ends[1] == 0) {
            throw std::invalid_argument(
                "Mistral 5: the first device of --tensor-split needs a share of the experts");
        }
        out.owners = place_experts(experts, std::size_t(std::count(pattern, pattern + count, 'E')),
                                   out.ends, expert_counts);
        if (mtp) { out.owners.push_back(place_experts(experts, 1, out.ends, {}).front()); }
    }
    for (int i = 0; i < count + int(mtp); ++i) {
        const bool drafting = i == count;
        if (drafting) {
            const auto& config = reader.directory().component("mtp").config;
            const bool shortcut =
                config.contains("shortcut_moe") && config.at("shortcut_moe").is_boolean() &&
                config.at("shortcut_moe").get<bool>();
            if (config.at("n_layers") != 1 || config.at("depth") != 3 ||
                config.at("norm_strategy") != "megatron" || !config.at("is_moe").get<bool>() ||
                config.at("nope") != "nope" || config.at("dsa").at("topk") != index_top ||
                config.at("dsa").at("n_heads") != G::index_heads || shortcut != G::mtp_shortcut) {
                throw artifact::ArtifactError(std::string("Expected the ") + G::name +
                                              " MTP block");
            }
            component  = "mtp/";
            bind_rank  = 0;
            auto& d    = out.mtp.emplace();
            bind(d.norm_e, "norm_e/weight", {hidden});
            bind(d.norm_h, "norm_h/weight", {hidden});
            bind(d.norm, "norm/weight", {hidden});
            bind(d.linear, "linear/weight", {hidden, hidden * 2});
        }
        if (pattern[i] == 'E') { continue; }
        bind_rank = drafting ? 0 : out.stages.placement(out.layers.size()).stage;
        auto& l               = drafting ? out.mtp->layer : out.layers.emplace_back();
        l.kind                = drafting ? '*' : pattern[i];
        const std::string p   = "layers/" + std::to_string(drafting ? 0 : i) + "/";
        const auto connection = [&](Connection& x, const std::string& name) {
            const auto base = p + name + "_connection/";
            if (!drafting) {
                bind(x.read, base + "reader/read_logit", {3});
                bind(x.write, base + "writer/write_logit", {3});
                bind(x.retention, base + "writer/discount/retention_logit", {3});
            }
            bind(x.norm, p + name + "_norm/weight", {hidden});
        };
        if (l.kind == '-') {
            connection(l.ffn, "ffn");
            on = ranks_of.mlp_rank(std::size_t(i));
            bind(l.up, p + "ffn/ffn/w1/weight", {G::mlp, hidden});
            bind(l.down, p + "ffn/ffn/w2/weight", {hidden, G::mlp});
            on = 0;
            continue;
        }
        connection(l.mixer, "attention");
        const auto a = p + "attention/";
        if (l.kind == 'M') {
            l.state = out.recurrent++;
            bind(l.q, a + "wq/weight", {gdp_q, hidden});
            bind(l.k, a + "wk/weight", {gdp_k, hidden});
            bind(l.v, a + "wv/weight", {gdp_v, hidden});
            bind(l.q_conv, a + "q_conv1d/weight", {gdp_q, 4});
            bind(l.k_conv, a + "k_conv1d/weight", {gdp_k, 4});
            bind(l.v_conv, a + "v_conv1d/weight", {gdp_v, 4});
            bind(l.decay, a + "w_decay/weight", {heads, hidden});
            bind(l.beta, a + "w_beta/weight", {3 * heads, hidden});
            bind(l.gate, a + "wo_gate/weight", {gdp_out, hidden});
            bind(l.a_log, a + "decay/A_log", {heads});
            bind(l.dt, a + "decay/dt_bias", {heads});
            bind(l.o_norm, a + "o_norm/weight", {gdp_out});
            bind(l.out, a + "wo/weight", {hidden, gdp_out});
        } else {
            l.state = out.attention++;
            bind(l.q, a + "wq/weight", {attention_width, hidden});
            bind(l.k, a + "wk/weight", {256, hidden});
            bind(l.v, a + "wv/weight", {256, hidden});
            bind(l.out, a + "wo/weight", {hidden, attention_width});
            const auto j = a + "indexer/";
            bind(l.idx_q, j + "wq_b/weight", {index_q, hidden});
            bind(l.idx_k, j + "wk/weight", {128, hidden});
            bind(l.idx_w, j + "weights_proj/weight", {G::index_heads, hidden});
            bind(l.idx_norm, j + "q_input_norm/weight", {hidden});
            bind(l.idx_bias, j + "q_input_norm/bias", {hidden});
            bind(l.idx_k_norm, j + "k_norm/weight", {128});
            bind(l.idx_k_bias, j + "k_norm/bias", {128});
        }
        if (!drafting && pattern[i + 1] != 'E') { continue; }
        l.bank = out.routed++;
        connection(l.ffn, "ffn");
        if (!drafting) { bind(l.shortcut, p + "shortcut_moe_reader/read_logit", {3}); }
        if (!drafting || G::mtp_shortcut) {
            bind(l.pre_norm, p + "shortcut_moe_pre_norm/weight", {hidden});
        }
        bind(l.router, p + "gate/weight", {experts, hidden});
        bind(l.bias, p + "router_biases", {experts}, QType::FP32);
        bind(l.compress, p + "routed_expert_down_proj/weight", {latent, hidden});
        bind(l.latent_norm, p + "routed_expert_norm/weight", {latent});
        bind(l.expand, p + "routed_expert_up_proj/weight", {hidden, latent});
        on = ranks_of.mlp_rank(std::size_t(i));
        bind(l.up, p + "shared_experts/w1/weight", {width, hidden});
        bind(l.down, p + "shared_experts/w2/weight", {hidden, width});
        on               = 0;
        const auto where = placement == ExpertResidency::Device ? artifact::Residency::Device
                           : placement == ExpertResidency::Host ? artifact::Residency::PinnedOrFiles
                                                                : artifact::Residency::Values;
        if (out.stq) {
            if (!out.owners.empty()) {
                throw std::invalid_argument("Mistral 5 STQ experts do not support expert parallelism");
            }
            auto refs = bind_stq_layer(l, p, where);
            if (l.bank > 0 && out.tiled) {
                throw artifact::ArtifactError("Mistral 5 cannot mix MXFP4 and STQ expert banks");
            }
            l.tiled = false;
            out.tiled = false;
            if (where != artifact::Residency::Device) {
                auto& pinning_layer = stq_pinning.emplace_back();
                for (int e = 0; e < experts; ++e) {
                    ExpertPieces expert;
                    for (const auto& ref : refs) {
                        const auto& part = ref.binding.parts.front();
                        const auto elements = weight_element_count(
                            std::span<const std::uint64_t>(ref.shape).subspan(1));
                        const std::uint64_t bytes = elements * 2; // UINT16 and FP16 planes
                        expert.push_back({part.object, std::uint64_t(e) * bytes, bytes});
                    }
                    pinning_layer.push_back(std::move(expert));
                }
                stq_banks.push_back(std::move(refs));
            }
        } else {
            std::array<artifact::ObjectHandle, 2> stored_as;
            if constexpr (G::down_tiles) { binder.read_column_tiles(component + p + "experts/w2"); }
            if (!out.owners.empty()) {
                // Each rank's rows of the two banks, expert after expert, on its own device.
                for (const auto& [name, rows, columns, second] :
                     {std::tuple{p + "experts/w1", std::uint64_t(width), std::uint64_t(latent), false},
                      std::tuple{p + "experts/w2", std::uint64_t(latent), std::uint64_t(width), true}}) {
                    const auto& bindings = reader.directory().bindings;
                    const auto found     = bindings.find(component + name);
                    if (found == bindings.end() || found->second.parts.size() != 1 ||
                        found->second.parts[0].begin != 0 ||
                        found->second.elements != std::uint64_t(experts) * rows * columns ||
                        !block_format(name)) {
                        throw artifact::ArtifactError(name +
                                                      " needs one object of ggml blocks of every "
                                                      "expert");
                    }
                    stored_as[second] = found->second.parts[0].object;
                    for (std::size_t r = 0; r < expert_ranks; ++r) {
                        artifact::ObjectSelection selection;
                        for (const std::uint32_t e : out.owners[std::size_t(l.bank)][r]) {
                            const std::uint64_t begin = std::uint64_t(e) * rows;
                            if (!selection.rows.empty() && selection.rows.back().second == begin) {
                                selection.rows.back().second += rows;
                            } else {
                                selection.rows.emplace_back(begin, begin + rows);
                            }
                        }
                        if (selection.rows.empty()) { continue; }
                        selection.columns = {{0, columns}};
                        pieces.emplace_back(r, l.bank, second,
                                            binder.select_device(found->second.parts[0].object,
                                                                 std::move(selection), r));
                    }
                }
            } else {
                auto w1 = bind(l.w1, p + "experts/w1", {experts * width, latent},
                               block_format(p + "experts/w1").value_or(QType::GGUF_MXFP4), where);
                auto w2 = bind(l.w2, p + "experts/w2", {experts * latent, width},
                               block_format(p + "experts/w2").value_or(QType::GGUF_MXFP4), where);
                stored_as = {w1.binding.parts[0].object, w2.binding.parts[0].object};
                if (where != artifact::Residency::Device) {
                    banks.push_back({std::move(w1), std::move(w2)});
                }
            }
            l.tiled       = stored_tiles<G>(reader, p, stored_as[0], stored_as[1]);
            l.up_format   = reader.geometry(stored_as[0]).format;
            l.down_format = reader.geometry(stored_as[1]).format;
            out.gguf_experts |= l.gguf();
            if (l.bank > 0 && l.tiled != out.tiled) {
                throw artifact::ArtifactError(p + "experts/w2 needs the layout of the other layers'");
            }
            out.tiled = l.tiled;
        }
    }
    bind_rank = 0;
    if (vision) {
        const auto& config = reader.directory().component("vision").config;
        if (config.at("num_hidden_layers") != 30 || config.at("num_attention_heads") != 16 ||
            config.at("patch_size") != 14 || config.at("spatial_merge_size") != 2 ||
            config.at("hidden_size") != 2048 || config.at("max_image_size") != 1540 ||
            config.at("image_token_id") != 10 || config.at("image_break_token_id") != 12 ||
            config.at("image_end_token_id") != 13 || config.at("rope_theta") != 10000 ||
            !config.at("projector_gelu_tanh_approximate").get<bool>()) {
            throw artifact::ArtifactError("Expected the Mistral 5 Pixtral encoder");
        }
        component = "vision/";
        auto& v    = out.vision.emplace();
        v.streamed = stream_vision;
        // Streamed, a block's matrices go to the device as the tower reaches them.
        const auto blocks = stream_vision ? artifact::Residency::Pinned : artifact::Residency::Device;
        bind(v.patch, "vision_encoder/patch_conv/weight", {2048, 588});
        bind(v.pre, "vision_encoder/ln_pre/weight", {2048});
        bind(v.norm, "pre_mm_projector_norm/weight", {2048});
        bind(v.merge, "patch_merger/merging_layer/weight", {2048, 8192});
        bind(v.input, "vision_language_adapter/w_in/weight", {hidden, 2048});
        bind(v.output, "vision_language_adapter/w_out/weight", {hidden, hidden});
        int i = 0;
        for (auto& b : v.blocks) {
            const auto prefix = "vision_encoder/transformer/layers/" + std::to_string(i++) + "/";
            bind(b.attention_norm, prefix + "attention_norm/weight", {2048});
            bind(b.ffn_norm, prefix + "ffn_norm/weight", {2048});
            bind(b.q, prefix + "attention/wq/weight", {2048, 2048}, QType::BF16, blocks);
            bind(b.k, prefix + "attention/wk/weight", {2048, 2048}, QType::BF16, blocks);
            bind(b.v, prefix + "attention/wv/weight", {2048, 2048}, QType::BF16, blocks);
            bind(b.out, prefix + "attention/wo/weight", {2048, 2048}, QType::BF16, blocks);
            bind(b.gate, prefix + "feed_forward/w1/weight", {6144, 2048}, QType::BF16, blocks);
            bind(b.up, prefix + "feed_forward/w3/weight", {6144, 2048}, QType::BF16, blocks);
            bind(b.down, prefix + "feed_forward/w2/weight", {2048, 6144}, QType::BF16, blocks);
        }
    }
    bind_rank = 0;
    std::optional<artifact::ParameterReference> drafts;
    if (mtp && draft_head) {
        drafts = binder.parameter("proposal/head", {vocab, hidden}, artifact::Residency::Device);
    }
    StoredExpertBanks stored(reader, banks,
                             {.experts    = experts,
                              .width      = width,
                              .input      = latent,
                              .gated      = false,
                              .down_tiles = G::down_tiles});
    auto plan = std::move(binder).finish();
    if (placement == ExpertResidency::Host) {
        if (out.stq) {
            order_pinned_experts(plan, device, reader, "mistral5", stq_pinning, pinning);
        } else {
            order_pinned_experts(plan, device, reader, "mistral5", stored.pieces(), pinning);
        }
    }
    out.backing =
        artifact::materialize(reader, std::move(plan), device, observer, nullptr, materialize);
    for (const auto& [slot, id] : pending) { *slot = out.backing.device_parent(id).data; }
    for (const auto& [matrix, id] : mxfp8) {
        const auto& parent = out.backing.device_parent(id);
        if (parent.geometry.format != QType::MXFP8 || parent.geometry.layout != QuantLayout::RowSplit) {
            throw artifact::ArtifactError("Mistral 5 MXFP8 rows changed their layout at load");
        }
        matrix->scales = parent.data + parent.geometry.scale_offset;
    }
    for (auto& [matrix, reference] : blocks) {
        matrix->blocks =
            &out.blocks.emplace_back(native_weight(artifact::bind_view(reference, out.backing)));
    }
    for (const auto& [slot, id] : pinned) { *slot = out.backing.pinned_parent(id).data; }
    if (!out.owners.empty()) {
        out.pieces.assign(expert_ranks, std::vector<Model::Piece>(std::size_t(out.routed)));
        for (const auto& [rank, bank, second, id] : pieces) {
            auto& piece = out.pieces[rank][std::size_t(bank)];
            (second ? piece.w2 : piece.w1) = out.backing.device_parent(id).data;
        }
        const auto own = [&](Layer& l) {
            if (l.bank < 0) { return; }
            l.w1 = out.pieces[0][std::size_t(l.bank)].w1;
            l.w2 = out.pieces[0][std::size_t(l.bank)].w2;
        };
        for (auto& l : out.layers) { own(l); }
        if (out.mtp) { own(out.mtp->layer); }
    }
    if (host_embedding) {
        out.embedding = out.backing.mapped_parent(table.binding.parts.front().object).data;
    }
    if (table_format) { out.table = native_weight(artifact::bind_view(table, out.backing)); }
    if (drafts) { out.mtp->head = native_weight(artifact::bind_view(*drafts, out.backing)); }
    if (out.stq) {
        std::vector<ExpertBanks> resolved;
        resolved.reserve(stq_banks.size());
        for (std::size_t layer = 0; layer < stq_banks.size(); ++layer) {
            ExpertBanks bank;
            bank.delivery.aliases = {{0, 0}, {1, 0}, {2, 0}, {3, 0}, {4, 0}, {5, 0}};
            for (const auto& expert : stq_pinning.at(layer)) {
                auto& blobs = bank.delivery.experts.emplace_back();
                for (const auto& piece : expert) {
                    blobs.push_back(stored_expert_blob(reader, out.backing, piece));
                }
            }
            resolved.push_back(std::move(bank));
        }
        out.banks = std::move(resolved);
    } else {
        out.banks = std::move(stored).resolve(reader, out.backing);
    }
    if (!banks.empty() || !stq_banks.empty()) {
        for (const auto& file : reader.directory().files) {
            out.files.push_back(file.path ? path.parent_path() / *file.path : path);
        }
    }
    return model;
}

// What the first device needs beside its weights and attention caches for prompt calls of 2048
// tokens: their workspace (Core::scratch_bytes()), and a GiB for the logits, the decoded words of a
// matrix and the CUDA graphs.
template <class G>
constexpr std::uint64_t kLeastWorkspace =
    (std::uint64_t(1) << 30) +
    2048 * (3 * std::uint64_t(G::hidden) + G::latent + selected * (G::width + G::latent)) * 2;

// What a prompt's span of eight such calls borrows from the expert cache (Core::plan_span()): its
// residual rows, and a GiB so that the cache can lend them. Flash over two RTX 4090, experts in
// host memory, a prompt of 57,000 tokens: with 1.7 GiB of cache on the first device 44.5 s, with
// 0.6 GiB 62.8 s, with room for spans of four calls 106 s. Replies ran at 11.0 to 12.7 tok/s.
template <class G>
constexpr std::uint64_t kSpanRoom =
    (std::uint64_t(1) << 30) + 8 * 2048 * 3 * std::uint64_t(G::hidden) * sizeof(float);

} // namespace

StagePlan plan_stages(std::uint32_t layer_count, std::size_t pipeline_ranks,
                      std::span<const std::uint32_t> stage_layers) {
    if (pipeline_ranks == 0 || pipeline_ranks > 2) {
        throw std::invalid_argument("Mistral 5 PP2 supports exactly one or two pipeline ranks");
    }
    if (pipeline_ranks == 1) {
        if (!stage_layers.empty()) {
            throw std::invalid_argument("--stage-layers needs two Mistral 5 pipeline devices");
        }
        return StagePlan(layer_count);
    }
    if (!stage_layers.empty() && stage_layers.size() != pipeline_ranks) {
        throw std::invalid_argument("--stage-layers must list one count per Mistral 5 pipeline device");
    }
    return stage_layers.empty() ? StagePlan::even(layer_count, pipeline_ranks)
                                : StagePlan::from_layer_counts(layer_count, stage_layers);
}

Model Model::stage_view(std::size_t rank) const {
    if (rank >= stages.stages()) { throw std::out_of_range("Mistral 5 stage rank out of range"); }
    const bool delivered = placement != ExpertResidency::Device;
    if ((!delivered && !banks.empty()) ||
        (delivered && banks.size() != static_cast<std::size_t>(routed))) {
        throw std::invalid_argument("Mistral 5 rank-local views need one stored bank per routed layer");
    }
    Model out;
    out.frontend  = frontend;
    out.identity  = identity;
    out.placement = placement;
    out.flash     = flash;
    out.stq       = stq;
    out.stages    = stages;
    out.gguf_experts = gguf_experts;
    out.files     = files;
    out.tiled     = tiled;
    out.layers.reserve(stages.stage_layers(rank));
    if (delivered) {
        out.banks.reserve(banks.size());
        out.bank_sources.reserve(banks.size());
    }
    const auto append_bank = [&](int global_bank) {
        if (!delivered || global_bank < 0) { return; }
        const auto source = static_cast<std::size_t>(global_bank);
        if (source >= banks.size()) {
            throw std::invalid_argument("Mistral 5 stage view bank is outside the global banks");
        }
        out.banks.push_back(banks[source]);
        out.bank_sources.push_back(source);
    };
    if (rank == 0) {
        out.embedding = embedding;
        out.readout   = readout;
        out.norm      = norm;
        out.head      = head;
        out.table     = table;
    }
    const auto account = [&](const Matrix& matrix) {
        if (!matrix.encoded()) { return; }
        out.coded = true;
        if (matrix.rank == 0) { out.coded_values = std::max(out.coded_values, matrix.values); }
    };
    if (rank == 0 && head.encoded()) {
        // As in the global model, the head is sized by Core's separate wide-call band.
        out.coded = true;
    }
    for (std::size_t i = 0; i < layers.size(); ++i) {
        if (stages.placement(static_cast<std::uint32_t>(i)).stage != rank) { continue; }
        Layer layer = layers[i];
        if (layer.state >= 0) {
            layer.state = layer.kind == 'M' ? out.recurrent++ : out.attention++;
        }
        append_bank(layer.bank);
        if (layer.bank >= 0) { layer.bank = out.routed++; }
        for (const Matrix* matrix : {&layer.q, &layer.k, &layer.v, &layer.out, &layer.decay,
                                     &layer.beta, &layer.gate, &layer.idx_q, &layer.idx_k,
                                     &layer.idx_w, &layer.up, &layer.down, &layer.router,
                                     &layer.compress, &layer.expand}) {
            account(*matrix);
        }
        out.layers.push_back(std::move(layer));
    }
    if (rank == 0 && mtp) {
        out.mtp = mtp;
        auto& draft = out.mtp->layer;
        if (draft.state >= 0) { draft.state = out.attention; }
        append_bank(draft.bank);
        if (draft.bank >= 0) { draft.bank = out.routed; }
        ++out.attention;
        ++out.routed;
        account(out.mtp->linear);
        for (const Matrix* matrix : {&draft.q, &draft.k, &draft.v, &draft.out, &draft.decay,
                                     &draft.beta, &draft.gate, &draft.idx_q, &draft.idx_k,
                                     &draft.idx_w, &draft.up, &draft.down, &draft.router,
                                     &draft.compress, &draft.expand}) {
            account(*matrix);
        }
    }
    if (rank == 0 && vision) {
        out.vision = vision;
        account(vision->patch);
        account(vision->merge);
        account(vision->input);
        account(vision->output);
        for (const auto& block : vision->blocks) {
            for (const Matrix* matrix : {&block.q, &block.k, &block.v, &block.out, &block.gate,
                                         &block.up, &block.down}) {
                account(*matrix);
            }
        }
    }
    return out;
}

MatrixRanks place_matrices(const artifact::Reader& reader,
                           const std::function<bool(std::string_view)>& loaded,
                           std::span<const std::uint64_t> free_bytes, std::uint64_t state_bytes,
                           double share) {
    // Another device's own part: the exchange, its transfer banks and a cache worth the name.
    constexpr std::uint64_t kPeerRoom = std::uint64_t(4) << 30;
    // What the count may lack of what the executor asks for.
    constexpr std::uint64_t kSpare = std::uint64_t(256) << 20;
    const bool flash = reader.directory().component("text").config.at("dim") == Flash::hidden;
    const std::string_view pattern = flash ? Flash::pattern : Nano::pattern;
    MatrixRanks out;
    out.mlp.assign(pattern.size() + 1, 0);
    const auto with = [&](const std::string& prefix) {
        return stored_bytes(reader,
                            [&](std::string_view name) { return name.starts_with(prefix); });
    };
    const auto block = [](std::size_t layer) {
        return "text/layers/" + std::to_string(layer) + "/";
    };
    const std::uint64_t workspace = flash ? kLeastWorkspace<Flash> : kLeastWorkspace<Nano>;
    // The first device's part of a bank that a block's experts come through.
    const auto bank =
        std::uint64_t(double(with(block(pattern.find('E') - 1) + "experts/")) * share);
    // One bank and no span are enough to start.
    const std::uint64_t least = stored_bytes(reader, loaded) + state_bytes + workspace + bank;
    if (least + kSpare <= free_bytes[0]) { return out; }
    // Where matrices must go anyway, prompts get their second bank and whole spans.
    const std::uint64_t need = least + bank + (flash ? kSpanRoom<Flash> : kSpanRoom<Nano>);
    std::vector<int*> ranks{&out.head};
    std::vector<std::uint64_t> bytes{with("text/output/weight")};
    const auto may_move = [&](int& rank, const std::string& prefix) {
        ranks.push_back(&rank);
        bytes.push_back(with(prefix));
    };
    for (std::size_t i = pattern.size(); i-- > 0;) {
        if (pattern[i] == '-') { may_move(out.mlp[i], block(i) + "ffn/ffn/"); }
    }
    if (loaded("mtp/layers/0/shared_experts/w1/weight")) {
        may_move(out.mlp.back(), "mtp/layers/0/shared_experts/");
    }
    for (std::size_t i = pattern.size() - 1; i-- > 0;) {
        if (pattern[i + 1] == 'E') { may_move(out.mlp[i], block(i) + "shared_experts/"); }
    }
    const auto placed = relieve_first_rank(bytes, need, free_bytes, kPeerRoom);
    for (std::size_t i = 0; i < placed.size(); ++i) { *ranks[i] = placed[i]; }
    return out;
}

std::unique_ptr<Model> load(const artifact::Reader& reader, const std::filesystem::path& path,
                            ExpertResidency placement,
                            const artifact::MaterializeOptions& materialize,
                            const ExpertPinning& pinning, bool mtp, bool draft_head, bool vision,
                            bool stream_vision, bool host_embedding, DeviceContext& device,
                            const StartupObserver* observer, std::span<const double> expert_split,
                            const ExpertRouteCounts& expert_counts, const MatrixRanks& ranks,
                            std::size_t pipeline_ranks,
                            std::span<const std::uint32_t> stage_layers) {
    const auto& c = reader.directory().component("text").config;
    const auto as = c.at("dim") == Flash::hidden ? &load_as<Flash> : &load_as<Nano>;
    return as(reader, path, placement, materialize, pinning, mtp, draft_head, vision, stream_vision,
              host_embedding, device, observer, expert_split, expert_counts, ranks, pipeline_ranks,
              stage_layers);
}

} // namespace ninfer::models::mistral5
