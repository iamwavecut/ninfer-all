#include "models/mistral5/model.h"
#include "artifact/views.h"
#include "core/tensor_split.h"
#include "core/weight_view.h"
#include "models/expert_parallel.h"
#include "models/qwen3_5/frontend/tokenizer.h"
#include "models/qwen3_5/load/bindings.h"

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

// The kinds of the layers in order: a pattern without its 'E's, which mark a layer's experts.
std::string pattern_layers(std::string_view pattern) {
    std::string out;
    std::ranges::copy_if(pattern, std::back_inserter(out), [](char kind) { return kind != 'E'; });
    return out;
}

// A stage's caches, recurrent states and verification trail exist only with a layer of each kind.
bool every_stage_complete(std::string_view kinds, const StagePlan& plan) {
    for (std::size_t rank = 0; rank < plan.stages(); ++rank) {
        const auto stage = kinds.substr(plan.stage_begin(rank), plan.stage_layers(rank));
        if (stage.find('*') == stage.npos || stage.find('M') == stage.npos) { return false; }
    }
    return true;
}

// Whether a layer's stored experts have w2 in column tiles, which only w2, only MXFP4 and only the
// kernels of one geometry read.
template <class G>
bool stored_tiles(const artifact::Reader& reader, const std::string& layer,
                  artifact::ObjectHandle w1, artifact::ObjectHandle w2) {
    if (reader.geometry(w1).layout == QuantLayout::TrellisTiles) {
        if (reader.geometry(w2).layout != QuantLayout::TrellisTiles) {
            throw artifact::ArtifactError(layer + "experts/w1 and w2 need STQ rows both");
        }
        return false;
    }
    if (reader.geometry(w1).layout != QuantLayout::GgufBlocks) {
        throw artifact::ArtifactError(layer + "experts/w1 needs rows of ggml blocks or STQ rows");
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
        const MatrixRanks& ranks_of, std::span<const std::uint32_t> stage_layers) {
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
    if (!stage_layers.empty() &&
        (stage_layers.size() != device.size() || !expert_split.empty() || ranks_of.moved())) {
        throw std::invalid_argument("Mistral 5's pipeline stages take one layer count a device and "
                                    "no tensor parallelism");
    }
    auto model        = std::make_unique<Model>();
    auto& out         = *model;
    const auto blocks_of = std::uint32_t(count - std::count(pattern, pattern + count, 'E'));
    out.stages = stage_layers.empty() ? StagePlan(blocks_of)
                                      : StagePlan::from_layer_counts(blocks_of, stage_layers);
    if (out.stages.stages() > 1 && !every_stage_complete(pattern_layers(pattern), out.stages)) {
        throw std::invalid_argument(
            "Mistral 5: every pipeline stage needs an attention layer and a recurrent layer "
            "(--stage-layers)");
    }
    out.flash         = std::is_same_v<G, Flash>;
    out.placement     = placement;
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
    std::vector<std::pair<Weight*, artifact::ObjectHandle>> pending, pinned;
    std::vector<std::pair<Matrix*, artifact::ObjectHandle>> mxfp8;
    std::vector<std::pair<Matrix*, artifact::ParameterReference>> blocks;
    // STQ matrices, whose Uses bring the RPBH tables of their input bases.
    qwen3_5::loading::Bindings orbit(binder);
    std::vector<std::pair<Matrix*, qwen3_5::WeightId>> stq;
    std::string component = "text/";
    // The format of a parameter's first stored part.
    const auto stored_format = [&](const std::string& name) -> std::optional<QType> {
        const auto& bindings = reader.directory().bindings;
        const auto found     = bindings.find(component + name);
        if (found == bindings.end() || found->second.parts.empty()) { return std::nullopt; }
        return reader.geometry(found->second.parts.front().object).format;
    };
    const auto is_stored_stq = [&](const std::string& name) {
        const auto format = stored_format(name);
        return format && is_stq(*format);
    };
    // A Matrix takes BF16 words plain, in 12 bits each or as MXFP8 rows, or ggml blocks or STQ rows
    // on the device, a Weight the one format `type`. `on`: the device rank that holds the next
    // matrices away from the rest of their layer. `stage`: the rank of the next layers.
    int on            = 0;
    std::size_t stage = 0;
    auto bind = [&](auto& slot, const std::string& name, artifact::Shape shape,
                    QType type                = QType::BF16,
                    artifact::Residency where = artifact::Residency::Device) {
        constexpr bool matrix = std::is_same_v<std::remove_reference_t<decltype(slot)>, Matrix>;
        if constexpr (matrix) {
            if (is_stored_stq(name)) {
                const auto id = orbit.parameter(component + name, shape,
                                                {component + name + "/input"}, {}, where);
                if (on != 0 || stage != 0) { orbit.place(id, stage + std::size_t(on)); }
                slot.values = std::int64_t(shape[0]) * shape[1];
                slot.rank   = on;
                stq.emplace_back(&slot, id);
                return artifact::ParameterReference{};
            }
        }
        auto ref = binder.parameter(component + name, shape, where,
                                    matrix ? std::nullopt : std::optional(type));
        if (ref.binding.parts.size() != 1 || ref.binding.parts[0].begin != 0) {
            throw artifact::ArtifactError(name +
                                          " needs a contiguous weight at the start of its object");
        }
        const auto object = ref.binding.parts.front().object;
        if (stage != 0 && where == artifact::Residency::Device) {
            binder.device_rank(object, stage);
        }
        Weight* data = nullptr;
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
                    name + " needs BF16 words, plain, in 12 bits each or as MXFP8 rows, ggml "
                           "blocks or STQ rows");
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
    const auto table_where =
        host_embedding ? artifact::Residency::Mapped : artifact::Residency::Device;
    artifact::ParameterReference table;
    std::optional<qwen3_5::WeightId> stq_table;
    std::optional<qwen3_5::RpbhUse> stq_table_basis;
    if (is_stored_stq("tok_embeddings/weight")) {
        const std::string name = component + "tok_embeddings/weight";
        stq_table              = orbit.parameter(name, {vocab, hidden}, {}, {}, table_where);
        stq_table_basis        = orbit.table_basis(name, hidden);
        if (!stq_table_basis) {
            throw artifact::ArtifactError(name + ": STQ rows need the tables of their basis");
        }
    } else {
        table = bind(out.embedding, "tok_embeddings/weight", {vocab, hidden},
                     table_format.value_or(QType::BF16), table_where);
    }
    on = ranks_of.head;
    bind(out.head, "output/weight", {vocab, hidden});
    on = 0;
    bind(out.norm, "norm/weight", {hidden});
    bind(out.readout, "wide_residual_readout/read_logit", {3});
    std::vector<ExpertBankReferences> banks;

    struct StqReferences {
        int bank;
        qwen3_5::RpbhUse up, down;
        std::vector<qwen3_5::WeightId> w1, w2; // by device rank, of experts on the devices
    };

    std::vector<StqReferences> stq_banks;
    out.layers.reserve(count + 1);
    // Expert parallelism over the devices' own experts: each rank's experts of each MoE layer, the
    // MTP layer's in plain ranges (no profile counts its routes).
    const std::size_t ranks = expert_split.size();
    std::vector<std::tuple<std::size_t, int, bool, artifact::ObjectHandle>> pieces;
    if (ranks) {
        if (placement != ExpertResidency::Device || ranks != device.size() || ranks < 2) {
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
            stage              = 0;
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
            component = "mtp/";
            auto& d   = out.mtp.emplace();
            bind(d.norm_e, "norm_e/weight", {hidden});
            bind(d.norm_h, "norm_h/weight", {hidden});
            bind(d.norm, "norm/weight", {hidden});
            bind(d.linear, "linear/weight", {hidden, hidden * 2});
        }
        if (pattern[i] == 'E') { continue; }
        stage   = drafting ? 0 : out.stages.placement(std::uint32_t(out.layers.size())).stage;
        auto& l = drafting ? out.mtp->layer : out.layers.emplace_back();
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
        std::array<artifact::ObjectHandle, 2> stored_as;
        if constexpr (G::down_tiles) { binder.read_column_tiles(component + p + "experts/w2"); }
        if (is_stored_stq(p + "experts/w1")) {
            // Experts of several widths lie in several objects.
            const std::string w1 = component + p + "experts/w1", w2 = component + p + "experts/w2";
            const auto up   = orbit.input_basis(w1, w1 + "/input", latent),
                       down = orbit.input_basis(w2, w2 + "/input", width);
            if (!up || !down) {
                throw artifact::ArtifactError(w1 + ": STQ experts need the tables of their "
                                                   "input bases");
            }
            auto& bank = stq_banks.emplace_back(StqReferences{l.bank, *up, *down, {}, {}});
            if (where != artifact::Residency::Device) {
                banks.push_back({binder.parameter(w1, {experts * width, latent}, where),
                                 binder.parameter(w2, {experts * latent, width}, where)});
            } else if (out.owners.empty()) {
                bank.w1.push_back(orbit.parameter(w1, {experts * width, latent}, {w1 + "/input"}));
                bank.w2.push_back(orbit.parameter(w2, {experts * latent, width}, {w2 + "/input"}));
                if (stage != 0) {
                    orbit.place(bank.w1.back(), stage);
                    orbit.place(bank.w2.back(), stage);
                }
            } else {
                for (std::size_t r = 0; r < ranks; ++r) {
                    const auto& held = out.owners[std::size_t(l.bank)][r];
                    bank.w1.push_back(orbit.piece(w1, {experts * width, latent}, {w1 + "/input"},
                                                  {}, r,
                                                  qwen3_5::loading::expert_rows(held, width)));
                    bank.w2.push_back(orbit.piece(w2, {experts * latent, width}, {w2 + "/input"},
                                                  {}, r,
                                                  qwen3_5::loading::expert_rows(held, latent)));
                }
            }
            const auto& bindings = reader.directory().bindings;
            stored_as            = {bindings.find(w1)->second.parts.front().object,
                                    bindings.find(w2)->second.parts.front().object};
        } else if (!out.owners.empty()) {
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
                for (std::size_t r = 0; r < ranks; ++r) {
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
            auto w1   = bind(l.w1, p + "experts/w1", {experts * width, latent},
                             block_format(p + "experts/w1").value_or(QType::GGUF_MXFP4), where);
            auto w2   = bind(l.w2, p + "experts/w2", {experts * latent, width},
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
    stage = 0;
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
    auto orbit_weights = std::move(orbit.weights);
    auto plan = std::move(binder).finish();
    if (placement == ExpertResidency::Host) {
        order_pinned_experts(plan, device, reader, "mistral5", stored.pieces(), pinning);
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
    if (!orbit_weights.empty()) {
        out.stq_weights  = qwen3_5::loading::resolve_weights(std::move(orbit_weights), out.backing);
        out.stq_tables   = qwen3_5::AuxiliaryReplicas(out.stq_weights, device);
        const auto basis = [&](const qwen3_5::RpbhUse& use, std::size_t rank) {
            return out.stq_tables.rpbh_input(out.stq_weights, use, rank);
        };
        const auto weight = [&](qwen3_5::WeightId id, const qwen3_5::RpbhUse& use) {
            const auto& bound = out.stq_weights[id.index];
            auto native       = native_weight(bound.view);
            native.rpbh       = basis(use, bound.rank);
            return native;
        };
        for (const auto& [matrix, id] : stq) {
            const auto& uses = out.stq_weights[id.index].uses;
            if (uses.size() != 1 || !uses.front().rpbh) {
                throw artifact::ArtifactError(out.stq_weights[id.index].name +
                                              ": STQ rows need the tables of their input's basis");
            }
            matrix->blocks = &out.blocks.emplace_back(weight(id, *uses.front().rpbh));
            matrix->data   = matrix->blocks->qdata;
        }
        if (stq_table) { out.table = weight(*stq_table, *stq_table_basis); }
        if (!stq_banks.empty()) { out.stq.resize(std::size_t(out.routed)); }
        for (const auto& references : stq_banks) {
            auto& bank = out.stq[std::size_t(references.bank)];
            for (std::size_t r = 0; r < device.size(); ++r) {
                // Every rank may serve host and disk experts, whose banks are bound to none.
                out.stq_tables.add(out.stq_weights, references.up, r, device);
                out.stq_tables.add(out.stq_weights, references.down, r, device);
                bank.up_basis.push_back(basis(references.up, r));
                bank.down_basis.push_back(basis(references.down, r));
            }
            for (const auto id : references.w1) {
                bank.w1.push_back(out.stq_weights[id.index].view);
            }
            for (const auto id : references.w2) {
                bank.w2.push_back(out.stq_weights[id.index].view);
            }
        }
    }
    if (!out.owners.empty()) {
        out.pieces.assign(ranks, std::vector<Model::Piece>(std::size_t(out.routed)));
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
    if (host_embedding && !stq_table) {
        out.embedding = out.backing.mapped_parent(table.binding.parts.front().object).data;
    }
    if (table_format) { out.table = native_weight(artifact::bind_view(table, out.backing)); }
    if (drafts) { out.mtp->head = native_weight(artifact::bind_view(*drafts, out.backing)); }
    out.banks = std::move(stored).resolve(reader, out.backing);
    if (!banks.empty()) {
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

// The same on a device of a pipeline for calls of 8192 tokens, with the residual rows of two calls.
template <class G>
constexpr std::uint64_t kStageWorkspace = 4 * kLeastWorkspace<G> - 3 * (std::uint64_t(1) << 30) +
                                          2 * 8192 * 3 * std::uint64_t(G::hidden) * sizeof(float);

// What a prompt's span of eight such calls borrows from the expert cache (Core::plan_span()): its
// residual rows, and a GiB so that the cache can lend them. Flash over two RTX 4090, experts in
// host memory, a prompt of 57,000 tokens: with 1.7 GiB of cache on the first device 44.5 s, with
// 0.6 GiB 62.8 s, with room for spans of four calls 106 s. Replies ran at 11.0 to 12.7 tok/s.
template <class G>
constexpr std::uint64_t kSpanRoom =
    (std::uint64_t(1) << 30) + 8 * 2048 * 3 * std::uint64_t(G::hidden) * sizeof(float);

} // namespace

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

std::vector<std::uint32_t> default_stage_layers(const artifact::Reader& reader,
                                                const std::function<bool(std::string_view)>& loaded,
                                                ExpertResidency placement,
                                                const StageSizing& sizing,
                                                std::span<const std::uint64_t> free_bytes) {
    const bool flash = reader.directory().component("text").config.at("dim") == Flash::hidden;
    const std::string_view pattern = flash ? Flash::pattern : Nano::pattern;
    const bool delivered           = placement != ExpertResidency::Device;
    // Host and disk experts: a unit of the solver is this part of a stage's experts in its cache.
    constexpr std::uint64_t kParts = 1024;
    std::vector<LayerCost> layers;
    std::uint64_t placed = 0, bank = 0;
    for (std::size_t i = 0; i < pattern.size(); ++i) {
        if (pattern[i] == 'E') { continue; }
        const std::string block = "text/layers/" + std::to_string(i) + "/";
        const auto experts      = stored_bytes(
            reader, [&](std::string_view name) { return name.starts_with(block + "experts/w"); });
        LayerCost cost;
        cost.weight_bytes = stored_bytes(
            reader, [&](std::string_view name) { return name.starts_with(block) && loaded(name); });
        placed += cost.weight_bytes;
        bank = std::max(bank, experts);
        if (delivered) {
            cost.kv_bytes_per_page_group = (experts + kParts - 1) / kParts;
        } else {
            cost.weight_bytes += experts;
        }
        cost.state_bytes = pattern[i] == '*'   ? sizing.attention_bytes
                           : pattern[i] == 'M' ? sizing.recurrent_bytes
                                               : 0;
        layers.push_back(cost);
    }
    std::uint64_t first = stored_bytes(reader, loaded) - placed + sizing.first_bytes;
    if (loaded("mtp/layers/0/gate/weight")) {
        const auto experts = stored_bytes(reader, [](std::string_view name) {
            return name.starts_with("mtp/layers/0/experts/w");
        });
        // The first device holds the MTP block's experts, or caches them with its layers'.
        if (delivered) {
            layers.front().kv_bytes_per_page_group += (experts + kParts - 1) / kParts;
        } else {
            first += experts;
        }
    }
    const auto workspaces = flash ? std::array{kStageWorkspace<Flash>, kLeastWorkspace<Flash>}
                                  : std::array{kStageWorkspace<Nano>, kLeastWorkspace<Nano>};
    const auto kinds      = pattern_layers(pattern);
    const StagePlan plan  = [&] {
        // Whole prompt calls first, then the narrowest that the executor falls back to.
        for (const std::uint64_t workspace : workspaces) {
            std::vector<StageBudget> budgets;
            for (std::size_t rank = 0; rank < free_bytes.size(); ++rank) {
                // Delivered experts come through a bank of each device.
                budgets.push_back({.available_bytes = free_bytes[rank],
                                   .fixed_bytes     = workspace + sizing.every_bytes +
                                                      (delivered ? bank : 0) + (rank ? 0 : first)});
            }
            try {
                auto solved = solve_stage_plan(layers, budgets).plan;
                if (every_stage_complete(kinds, solved)) { return solved; }
            } catch (const std::runtime_error&) {}
        }
        // The estimate says that nothing fits: the load reports which device runs out.
        return StagePlan::even(std::uint32_t(layers.size()), free_bytes.size());
    }();
    std::vector<std::uint32_t> counts;
    for (std::size_t rank = 0; rank < plan.stages(); ++rank) {
        counts.push_back(plan.stage_layers(rank));
    }
    return counts;
}

Model Model::stage_view(std::size_t rank) const {
    Model out;
    out.frontend     = frontend;
    out.identity     = identity;
    out.placement    = placement;
    out.files        = files;
    out.flash        = flash;
    out.gguf_experts = gguf_experts;
    out.tiled        = tiled;
    out.stages       = stages;
    const auto count = [&](const Matrix& matrix) {
        if (!matrix.encoded()) { return; }
        out.coded        = true;
        out.coded_values = std::max(out.coded_values, matrix.values);
    };
    const auto take = [&](Layer& layer) {
        for (const Matrix* matrix :
             {&layer.q, &layer.k, &layer.v, &layer.out, &layer.decay, &layer.beta, &layer.gate,
              &layer.idx_q, &layer.idx_k, &layer.idx_w, &layer.up, &layer.down, &layer.router,
              &layer.compress, &layer.expand}) {
            count(*matrix);
        }
        if (layer.state >= 0) {
            layer.state = layer.kind == 'M' ? out.recurrent++ : out.attention++;
        }
        if (layer.bank < 0) { return; }
        const auto source = std::size_t(layer.bank);
        layer.bank        = out.routed++;
        if (!banks.empty()) { out.banks.push_back(banks.at(source)); }
        if (!stq.empty()) {
            const StqBank& bank = stq.at(source);
            StqBank& own        = out.stq.emplace_back();
            if (!bank.up_basis.empty()) {
                own = {.up_basis   = {bank.up_basis.at(rank)},
                       .down_basis = {bank.down_basis.at(rank)},
                       .w1         = bank.w1,
                       .w2         = bank.w2};
            }
        }
        out.bank_sources.push_back(source);
    };
    for (std::uint32_t i = stages.stage_begin(rank); i < stages.stage_end(rank); ++i) {
        Layer layer = layers.at(i);
        take(layer);
        out.layers.push_back(layer);
    }
    if (rank != 0) { return out; }
    out.embedding = embedding;
    out.table     = table;
    out.readout   = readout;
    out.norm      = norm;
    out.head      = head;
    out.coded |= head.encoded();
    if (mtp) {
        out.mtp = mtp;
        count(out.mtp->linear);
        take(out.mtp->layer);
    }
    if (vision) {
        out.vision = vision;
        for (const Matrix* matrix :
             {&vision->patch, &vision->merge, &vision->input, &vision->output}) {
            count(*matrix);
        }
        for (const auto& block : vision->blocks) {
            for (const Matrix* matrix :
                 {&block.q, &block.k, &block.v, &block.out, &block.gate, &block.up, &block.down}) {
                count(*matrix);
            }
        }
    }
    return out;
}

std::unique_ptr<Model> load(const artifact::Reader& reader, const std::filesystem::path& path,
                            ExpertResidency placement,
                            const artifact::MaterializeOptions& materialize,
                            const ExpertPinning& pinning, bool mtp, bool draft_head, bool vision,
                            bool stream_vision, bool host_embedding, DeviceContext& device,
                            const StartupObserver* observer, std::span<const double> expert_split,
                            const ExpertRouteCounts& expert_counts, const MatrixRanks& ranks,
                            std::span<const std::uint32_t> stage_layers) {
    const auto& c = reader.directory().component("text").config;
    const auto as = c.at("dim") == Flash::hidden ? &load_as<Flash> : &load_as<Nano>;
    return as(reader, path, placement, materialize, pinning, mtp, draft_head, vision, stream_vision,
              host_embedding, device, observer, expert_split, expert_counts, ranks, stage_layers);
}

} // namespace ninfer::models::mistral5
