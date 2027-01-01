#include "models/muse_glimmer/model.h"

#include "artifact/binder.h"
#include "artifact/reader.h"
#include "core/qtype.h"
#include "core/tensor_split.h"
#include "core/weight_view.h"
#include "models/qwen3_5/frontend/tokenizer.h"
#include "models/qwen3_5/load.h"
#include "models/qwen3_5/load/bindings.h"
#include "ops/common/device_tier.h"

#include <algorithm>
#include <array>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::models::muse_glimmer {
namespace {

using qwen3_5::loading::Bindings;
using qwen3_5::loading::ParameterPiece;
using qwen3_5::stored_as_gguf;
using Range = std::pair<std::uint64_t, std::uint64_t>;

ParameterPiece rows_of(std::vector<Range> ranges) {
    return {ParameterPiece::Cut::Rows, std::move(ranges)};
}
ParameterPiece columns_of(std::vector<Range> ranges) {
    return {ParameterPiece::Cut::Columns, std::move(ranges)};
}

// Tensor parallelism: a parameter a rank after the first holds whole, as a piece of its own.
WeightId replica(Bindings& b, const std::string& name, const artifact::Shape& shape,
                 std::optional<QType> format, std::size_t rank) {
    return b.piece(name, shape, {}, format, rank,
                   shape.size() == 2 ? rows_of({{0, shape[0]}}) : columns_of({{0, shape[0]}}));
}

// The MLP rows that a rank's run of a GGUF's blocks is a whole number of: 128-row tiles of the gate
// and up products and the matrix kernels' 512-value steps of the down product's input.
constexpr std::uint64_t kGgufRunRows = 512;

// Each rank's KV heads and MLP run, cut where every block's stored blocks allow: the KV heads over
// the first ranks (at most one rank a head), the MLP's middle rows over every rank, both in
// proportion to `split`.
std::vector<TensorShare> plan_shares(Bindings& b, const TextConfig& c,
                                     std::span<const double> split) {
    const std::uint64_t h = c.hidden_size, d = c.head_dim, q = c.query_width(),
                        kv = c.key_width(), width = c.intermediate_size;
    const std::uint64_t kv_heads = c.num_key_value_heads;
    const std::uint64_t group    = c.num_attention_heads / kv_heads;
    std::vector<std::uint64_t> head_ends;
    for (std::uint64_t heads = 1; heads < kv_heads; ++heads) {
        bool ok = true;
        for (std::uint32_t i = 0; ok && i < c.num_hidden_layers; ++i) {
            const std::string a      = "text/layers/" + std::to_string(i) + "/attention/";
            const std::uint64_t rows = heads * group * d;
            ok = b.row_ends(a + "query", {q, h})[rows] && b.row_ends(a + "gate", {q, h})[rows] &&
                 b.row_ends(a + "key", {kv, h})[heads * d] &&
                 b.row_ends(a + "value", {kv, h})[heads * d] &&
                 b.column_ends(a + "output", {h, q}, {a + "gated_output"})[rows];
        }
        if (ok && (!c.scaled_hadamard_block || heads * group * d % c.scaled_hadamard_block == 0)) {
            head_ends.push_back(heads);
        }
    }
    std::vector<bool> allowed(width + 1, true);
    for (std::uint32_t i = 0; i < c.num_hidden_layers; ++i) {
        const std::string p = "text/layers/" + std::to_string(i) + "/";
        const auto gate     = b.row_ends(p + "mlp/gate", {width, h});
        const auto up       = b.row_ends(p + "mlp/up", {width, h});
        const auto down     = b.column_ends(p + "mlp/down", {h, width}, {p + "mlp_product"});
        const bool blocks   = stored_as_gguf(b.binder.reader(), p + "mlp/down");
        for (std::uint64_t at = 0; at <= width; ++at) {
            allowed[at] = allowed[at] && gate[at] && up[at] && down[at] &&
                          (!blocks || at % kGgufRunRows == 0) &&
                          (!c.scaled_hadamard_block || at % c.scaled_hadamard_block == 0);
        }
    }
    std::vector<std::uint64_t> run_ends;
    for (std::uint64_t at = 1; at < width; ++at) {
        if (allowed[at]) { run_ends.push_back(at); }
    }
    const std::size_t ranks    = split.size();
    const std::size_t kv_ranks = std::min(ranks, head_ends.size() + 1);
    const auto heads           = split_shares(kv_heads, head_ends, split.first(kv_ranks));
    const auto runs            = split_shares(width, run_ends, split);
    std::vector<TensorShare> out(ranks);
    for (std::size_t r = 0; r < ranks; ++r) {
        if (r < kv_ranks) {
            out[r].kv_head_begin = std::uint32_t(heads[r]);
            out[r].kv_head_end   = std::uint32_t(heads[r + 1]);
        }
        out[r].mlp_begin = runs[r];
        out[r].mlp_end   = runs[r + 1];
    }
    return out;
}

// Where the ranks divide the head and the drafter: the ends of each one's rows of the head and of
// its run of the drafter's middle rows, in proportion to `split`. The drafter's heads go half and
// half. None where the stored blocks do not cut there.
struct HeadPlan {
    std::vector<std::uint64_t> head, drafter_run;
};

std::string drafter_layer(std::uint32_t i) { return "dflash2/layers/" + std::to_string(i) + "/"; }

std::optional<HeadPlan> plan_head(Bindings& b, const TextConfig& c, const dflash2::Config* fc,
                                  std::span<const double> split) {
    const std::uint64_t h = c.hidden_size, rows = c.padded_vocab_size;
    const auto positions = [](const std::vector<bool>& allowed) {
        std::vector<std::uint64_t> out;
        for (std::uint64_t at = 1; at + 1 < allowed.size(); ++at) {
            if (allowed[at]) { out.push_back(at); }
        }
        return out;
    };
    HeadPlan plan;
    const auto head_ends = positions(b.row_ends("text/output_head", {rows, h}));
    if (head_ends.size() + 1 < split.size()) { return std::nullopt; }
    plan.head = split_shares(rows, head_ends, split);
    if (fc == nullptr) { return plan; }
    const std::uint64_t q = fc->query_width(), kv = fc->key_width(), width = fc->intermediate_size;
    if (split.size() != 2 || fc->num_attention_heads % 2 != 0 || fc->num_key_value_heads % 2 != 0) {
        return std::nullopt;
    }
    std::vector<bool> allowed(width + 1, true);
    for (std::uint32_t i = 0; i < fc->num_hidden_layers; ++i) {
        const std::string p = drafter_layer(i), a = p + "attention/";
        if (!b.row_ends(a + "query", {q, h})[q / 2] || !b.row_ends(a + "key", {kv, h})[kv / 2] ||
            !b.row_ends(a + "value", {kv, h})[kv / 2] ||
            !b.column_ends(a + "output", {h, q}, {a + "output_input"})[q / 2]) {
            return std::nullopt;
        }
        const auto gate   = b.row_ends(p + "mlp/gate", {width, h});
        const auto up     = b.row_ends(p + "mlp/up", {width, h});
        const auto down   = b.column_ends(p + "mlp/down", {h, width}, {p + "mlp_product"});
        const bool blocks = stored_as_gguf(b.binder.reader(), p + "mlp/down");
        for (std::uint64_t at = 0; at <= width; ++at) {
            allowed[at] = allowed[at] && gate[at] && up[at] && down[at] &&
                          (!blocks || at % kGgufRunRows == 0);
        }
    }
    const auto run_ends = positions(allowed);
    if (run_ends.empty()) { return std::nullopt; }
    plan.drafter_run = split_shares(width, run_ends, split);
    return plan;
}

// The drafter's projections on one rank: its own pieces of a divided drafter's query, key, value,
// output, gate, up and down, and the projections every rank runs whole.
struct DrafterProjections {
    struct Layer {
        WeightId query, key, value, output, gate, up, down, attention_projection, mlp_projection;
    };
    WeightId feature_projection, selector_projection;
    std::vector<Layer> layers;
};

DrafterProjections bind_drafter_projections(Bindings& b, const dflash2::Config& fc,
                                            const HeadPlan* plan, std::size_t rank) {
    const std::uint64_t h = fc.hidden_size, q = fc.query_width(), kv = fc.key_width();
    const std::uint64_t width        = fc.intermediate_size;
    const std::uint64_t coefficients = 4 * std::uint64_t(fc.conv_groups());
    const auto whole = [&](const std::string& name, const artifact::Shape& shape,
                           const std::string& input) {
        return rank == 0 ? b.parameter(name, shape, {input})
                         : b.piece(name, shape, {input}, {}, rank, rows_of({{0, shape[0]}}));
    };
    const auto rows = [&](const std::string& name, const artifact::Shape& shape,
                          const std::string& input, Range range) {
        return plan == nullptr ? whole(name, shape, input)
                               : b.piece(name, shape, {input}, {}, rank, rows_of({range}));
    };
    const auto columns = [&](const std::string& name, const artifact::Shape& shape,
                             const std::string& input, Range range) {
        return plan == nullptr ? whole(name, shape, input)
                               : b.piece(name, shape, {input}, {}, rank, columns_of({range}));
    };
    const Range query{rank * q / 2, (rank + 1) * q / 2}, heads{rank * kv / 2, (rank + 1) * kv / 2};
    const Range run = plan == nullptr ? Range{0, width}
                                      : Range{plan->drafter_run[rank], plan->drafter_run[rank + 1]};
    DrafterProjections out;
    out.feature_projection  = whole("dflash2/feature_projection",
                                    {h, std::uint64_t(fc.taps()) * h}, "dflash2/target_features");
    out.selector_projection = whole("dflash2/candidate_selector/hidden_projection",
                                    {fc.selector_rank, h}, "dflash2/final_hidden");
    for (std::uint32_t i = 0; i < fc.num_hidden_layers; ++i) {
        const std::string p = drafter_layer(i), a = p + "attention/";
        DrafterProjections::Layer layer;
        layer.query  = rows(a + "query", {q, h}, p + "attention_input", query);
        layer.key    = rows(a + "key", {kv, h}, p + "attention_input", heads);
        layer.value  = rows(a + "value", {kv, h}, p + "attention_input", heads);
        layer.output = columns(a + "output", {h, q}, a + "output_input", query);
        layer.gate   = rows(p + "mlp/gate", {width, h}, p + "mlp_input", run);
        layer.up     = rows(p + "mlp/up", {width, h}, p + "mlp_input", run);
        layer.down   = columns(p + "mlp/down", {h, width}, p + "mlp_product", run);
        layer.attention_projection = whole(p + "attention_conv/kernel_projection",
                                           {coefficients, h}, p + "attention_norm");
        layer.mlp_projection =
            whole(p + "mlp_conv/kernel_projection", {coefficients, h}, p + "mlp_norm");
        out.layers.push_back(layer);
    }
    return out;
}

// Rank `rank`'s pieces of block `i` (TensorShare) and its copies of the block's norms.
LayerWeights bind_layer_share(Bindings& b, const TextConfig& c, std::uint32_t i,
                              const TensorShare& s, std::size_t rank) {
    const std::uint64_t h = c.hidden_size, d = c.head_dim, q = c.query_width(),
                        kv = c.key_width(), width = c.intermediate_size;
    const std::uint64_t group = c.num_attention_heads / c.num_key_value_heads;
    const std::string p       = "text/layers/" + std::to_string(i) + "/";
    const std::string a       = p + "attention/";
    const auto norm           = [&](const std::string& name) {
        return rank == 0 ? b.direct(name, {h}, QType::FP32)
                                   : replica(b, name, {h}, QType::FP32, rank);
    };
    LayerWeights l;
    l.input_norm          = norm(p + "input_norm");
    l.post_attention_norm = norm(p + "post_attention_norm");
    l.ffn_norm            = norm(p + "ffn_norm");
    l.post_ffn_norm       = norm(p + "post_ffn_norm");
    // A row piece of each part: one selection of the parent they share, or of each GGUF matrix.
    const auto rows_piece = [&](std::span<const Bindings::JointPart> parts,
                                const std::vector<Range>& ranges) {
        if (!stored_as_gguf(b.binder.reader(), parts.front().name)) {
            return b.joint_piece(parts, rank, rows_of(ranges));
        }
        std::vector<WeightId> ids;
        for (std::size_t j = 0; j < parts.size(); ++j) {
            ids.push_back(b.piece(parts[j].name, parts[j].shape, parts[j].inputs, {}, rank,
                                  rows_of({ranges.size() == 1 ? ranges[0] : ranges[j]})));
        }
        return ids;
    };
    if (s.attends()) {
        const Range query{s.kv_head_begin * group * d, s.kv_head_end * group * d};
        const Range heads{s.kv_head_begin * d, s.kv_head_end * d};
        const std::vector<std::string> input{p + "attention_input"};
        const std::array<Bindings::JointPart, 4> parts{{{a + "query", {q, h}, input},
                                                        {a + "key", {kv, h}, input},
                                                        {a + "value", {kv, h}, input},
                                                        {a + "gate", {q, h}, input}}};
        const auto ids = rows_piece(parts, {query, heads, heads, query});
        l.query        = ids[0];
        l.key          = ids[1];
        l.value        = ids[2];
        l.gate         = ids[3];
        l.output       = b.piece(a + "output", {h, q}, {a + "gated_output"}, {}, rank,
                                 columns_of({query}));
    }
    const Range run{s.mlp_begin, s.mlp_end};
    const std::vector<std::string> input{p + "mlp_input"};
    const std::array<Bindings::JointPart, 2> parts{
        {{p + "mlp/gate", {width, h}, input}, {p + "mlp/up", {width, h}, input}}};
    const auto ids = rows_piece(parts, {run});
    l.mlp_gate     = ids[0];
    l.mlp_up       = ids[1];
    l.mlp_down     = b.piece(p + "mlp/down", {h, width}, {p + "mlp_product"}, {}, rank,
                             columns_of({run}));
    return l;
}

// Input factors follow a column split, output factors a row split. The token table
// uses its factors after the inverse transform, including on the drafting ranks.
void bind_scales(Bindings& b, const TextConfig& c, RankWeights& rw, const TensorShare& share,
                 std::size_t rank) {
    const std::uint64_t h = c.hidden_size, q = c.query_width(), kv = c.key_width();
    const std::uint64_t width = c.intermediate_size;
    const auto vector         = [&](const std::string& key, std::uint64_t size, Range range) {
        return rank == 0 && range == Range{0, size}
                   ? b.direct(key, {size}, QType::FP32)
                   : b.piece(key, {size}, {}, QType::FP32, rank, columns_of({range}));
    };
    const auto matrix = [&](WeightId id, const std::string& key, std::uint64_t k, std::uint64_t n,
                            Range cols, Range rows) {
        const auto& reader = b.binder.reader();
        const auto& part   = reader.directory().bindings.at(key).parts.at(0);
        const auto type    = reader.geometry(part.object).format;
        const bool ternary = type == QType::GGUF_TQ1_G;
        if (ternary && (key == "text/token_embedding" || key == "text/output_head")) {
            throw artifact::ArtifactError(key + ": unsupported ternary vocabulary table");
        }
        if (!ternary && type != QType::GGUF_Q4_1 && type != QType::GGUF_Q4_0 &&
            type != QType::GGUF_Q8_0) {
            throw artifact::ArtifactError(key + ": unsupported scaled projection format");
        }
        RankWeights::Scales scales;
        scales.input = vector(key + "/in_scale", k, cols);
        if (ternary) { scales.output = vector(key + "/out_scale", n, rows); }
        rw.scales.emplace(id.index, scales);
    };
    const Range hidden{0, h}, run{share.mlp_begin, share.mlp_end};
    matrix(rw.token_embedding, "text/token_embedding", h, c.padded_vocab_size, hidden,
           {0, c.padded_vocab_size});
    if (share.head_end > share.head_begin) {
        matrix(rw.output_head, "text/output_head", h, c.padded_vocab_size, hidden,
               {share.head_begin, share.head_end});
    }
    for (std::size_t i = 0; i < rw.layers.size(); ++i) {
        const auto& l       = rw.layers[i];
        const std::string p = "text/layers/" + std::to_string(i) + "/";
        if (share.attends()) {
            const std::string a = p + "attention/";
            const Range heads{share.kv_head_begin * c.head_dim, share.kv_head_end * c.head_dim};
            const Range query{heads.first * (q / kv), heads.second * (q / kv)};
            matrix(l.query, a + "query", h, q, hidden, query);
            matrix(l.key, a + "key", h, kv, hidden, heads);
            matrix(l.value, a + "value", h, kv, hidden, heads);
            matrix(l.gate, a + "gate", h, q, hidden, query);
            matrix(l.output, a + "output", q, h, query, hidden);
        }
        matrix(l.mlp_gate, p + "mlp/gate", h, width, hidden, run);
        matrix(l.mlp_up, p + "mlp/up", h, width, hidden, run);
        matrix(l.mlp_down, p + "mlp/down", width, h, run, hidden);
    }
}

FrontendResources bind_resources(artifact::Binder& binder, const TextConfig& config, bool vision) {
    const auto resource = [&](std::string_view role, std::string_view component = "text") {
        const auto bytes = binder.host_object(binder.resource(component, role));
        return std::string_view(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    };
    FrontendResources out;
    out.tokenizer_json         = resource("tokenizer.json");
    out.tokenizer_config_json  = resource("tokenizer_config.json");
    out.chat_template_jinja    = resource("chat_template.jinja");
    out.generation_config_json = resource("generation_config.json");
    if (vision) { out.processor_config_json = resource("processor_config.json", "vision"); }
    out.tokenizer =
        std::make_shared<const qwen3_5::frontend::Tokenizer>(qwen3_5::frontend::TokenizerResources{
            out.tokenizer_json, out.tokenizer_config_json, out.generation_config_json});
    const auto count = out.tokenizer->vocab_size();
    if (!count || count > config.vocab_size || !out.tokenizer->has_exact_token_domain(count)) {
        throw artifact::ArtifactError(
            "tokenizer must expose a contiguous public domain within the head's scored rows");
    }
    out.public_token_count = static_cast<std::uint32_t>(count);
    return out;
}

bool component_is(const artifact::Reader& reader, std::string_view component,
                  std::string_view architecture) {
    const auto& components = reader.directory().components;
    const auto found       = components.find(std::string(component));
    if (found == components.end()) { return false; }
    const auto& config = found->second.config;
    return config.is_object() && config.contains("architectures") &&
           config.at("architectures").is_array() && config.at("architectures").size() == 1 &&
           config.at("architectures")[0].is_string() &&
           config.at("architectures")[0].get_ref<const std::string&>() == architecture;
}

} // namespace

Model::Model(TextConfig config, TextWeights weights, std::vector<BoundWeight> bound,
             FrontendResources resources, InstanceInfo info, artifact::MaterializedArtifact backing)
    : backing_(std::move(backing)), config_(std::move(config)), weights_(std::move(weights)),
      bound_(std::move(bound)), resources_(std::move(resources)), info_(std::move(info)) {}

Model::~Model() = default;

ScaledHadamard Model::scaled_basis(WeightId id, std::size_t rank) const {
    if (!config_.scaled_hadamard_block) { return {}; }
    const auto& scales = rank_weights(rank).scales;
    const auto it      = scales.find(id.index);
    if (it == scales.end()) { return {}; } // The drafter and vision matrices use their own basis.
    const auto& ids    = it->second;
    const auto& shape  = weight(id).view.shape;
    const auto factors = [&](WeightId vector, std::uint64_t count) {
        const Tensor t = weight_tensor(weight(vector).view, {std::int32_t(count)});
        if (t.dtype != DType::FP32) {
            throw std::invalid_argument("expected FP32 channel factors");
        }
        return static_cast<const float*>(t.data);
    };
    return {factors(ids.input, shape.at(1)),
            ids.output ? factors(*ids.output, shape.at(0)) : nullptr,
            int(config_.scaled_hadamard_block)};
}

ops::WeightInput Model::input(WeightId id) const {
    ops::WeightInput input = qwen3_5::matrix_input(bound_, replicas_, id);
    const auto scaled      = scaled_basis(id, weight(id).rank);
    if (scaled.input) { input.basis = scaled; }
    return input;
}

Weight Model::token_table(WeightId table) const {
    return qwen3_5::token_table(bound_, replicas_, table, weights_.token_basis);
}

bool is_muse_glimmer(const artifact::Reader& reader) {
    return component_is(reader, "text", "MuseGlimmerForCausalLM");
}

bool has_vision(const artifact::Reader& reader) {
    return is_muse_glimmer(reader) && component_is(reader, "vision", "MuseGlimmerVisionModel");
}

bool has_dflash2(const artifact::Reader& reader) {
    return is_muse_glimmer(reader) && component_is(reader, "dflash2", "MuseGlimmerDFlash2");
}

bool has_ablation(const artifact::Reader& reader) {
    return is_muse_glimmer(reader) && component_is(reader, "ablation", "MuseGlimmerAblation");
}

bool has_gguf_text(const artifact::Reader& reader) {
    return is_muse_glimmer(reader) && stored_as_gguf(reader, "text/layers/0/mlp/down");
}

bool has_stq(const artifact::Reader& reader, std::string_view component) {
    const auto& bindings = reader.directory().bindings;
    return is_muse_glimmer(reader) &&
           std::any_of(bindings.begin(), bindings.end(), [&](const auto& bound) {
               const auto& [name, binding] = bound;
               return name.starts_with(component) && name[component.size()] == '/' &&
                      !binding.parts.empty() &&
                      is_stq(reader.geometry(binding.parts.front().object).format);
           });
}

bool has_packed_int4_text(const artifact::Reader& reader) {
    const auto& bindings = reader.directory().bindings;
    const auto down      = bindings.find("text/layers/0/mlp/down");
    return is_muse_glimmer(reader) && down != bindings.end() && !down->second.parts.empty() &&
           reader.geometry(down->second.parts.front().object).format ==
               QType::FRACTIONAL_Q4_G256_MMA;
}

bool divides_head(std::size_t ranks, bool dflash2) noexcept {
    return ranks > 1 && ranks <= (dflash2 ? 2 : 8);
}

bool host_embedding_suits(const artifact::Reader& reader) {
    const auto& bindings = reader.directory().bindings;
    const auto table     = bindings.find("text/token_embedding");
    return is_muse_glimmer(reader) && table != bindings.end() && !table->second.parts.empty() &&
           reader.geometry(table->second.parts.front().object).format == QType::BF16 &&
           qwen3_5::host_embedding_suits(reader, models::LoadOptions{});
}

std::unique_ptr<Model> load_model(const artifact::Reader& reader, const LoadOptions& options,
                                  DeviceContext& device, const StartupObserver* observer) {
    if (!is_muse_glimmer(reader)) {
        throw artifact::ArtifactError("the artifact's text component is not MuseGlimmerForCausalLM");
    }
    const std::size_t ranks = std::max<std::size_t>(1, options.tensor_split.size());
    if (device.size() != ranks) {
        throw std::invalid_argument("Muse Glimmer runs on one device, or one rank a device "
                                    "(tensor parallelism)");
    }
    if (ranks > 1 && (has_stq(reader, "text") || (options.dflash2 && has_stq(reader, "dflash2")))) {
        throw artifact::ArtifactError(
            "this artifact's STQ matrices run on one device: the rotation of their inputs mixes "
            "all columns, which tensor parallelism divides");
    }
    if (options.vision && !has_vision(reader)) {
        throw artifact::ArtifactError("the artifact has no Muse Glimmer vision tower (convert "
                                      "with --components text,vision)");
    }
    if (options.dflash2 && !has_dflash2(reader)) {
        throw artifact::ArtifactError("the artifact has no Muse Glimmer DFlash2 drafter (convert "
                                      "with --components text,dflash2 and --source dflash2=...)");
    }
    TextConfig config = parse_text_config(reader.directory().component("text").config);
    artifact::Binder binder(reader);
    FrontendResources resources = bind_resources(binder, config, options.vision);
    Bindings b(binder);
    const std::uint64_t h = config.hidden_size, d = config.head_dim;
    const std::uint64_t q = config.query_width(), kv = config.key_width();
    const std::uint64_t width = config.intermediate_size, rows = config.padded_vocab_size;
    TextWeights weights;
    weights.token_embedding =
        b.parameter("text/token_embedding", {rows, h}, {}, {},
                    options.host_embedding ? artifact::Residency::Mapped : artifact::Residency::Device);
    weights.token_basis = b.table_basis("text/token_embedding", h);
    std::optional<dflash2::Config> dflash2_config;
    if (options.dflash2) {
        dflash2_config =
            parse_dflash2_config(reader.directory().component("dflash2").config, config);
    }
    std::optional<HeadPlan> head_plan;
    if (options.divide_head && divides_head(ranks, options.dflash2)) {
        head_plan = plan_head(b, config, dflash2_config ? &*dflash2_config : nullptr,
                              options.tensor_split);
    }
    weights.final_norm      = b.direct("text/final_norm", {h}, QType::FP32);
    std::vector<TensorShare> shares{TensorShare{.kv_head_begin = 0,
                                                .kv_head_end   = config.num_key_value_heads,
                                                .mlp_begin     = 0,
                                                .mlp_end       = width}};
    // Rank `r`'s rows of the head, where the ranks divide it.
    const auto bind_head = [&](std::size_t r) {
        return b.piece("text/output_head", {rows, h}, {"text/final_hidden"}, {}, r,
                       rows_of({{head_plan->head[r], head_plan->head[r + 1]}}));
    };
    weights.output_head = head_plan
                              ? bind_head(0)
                              : b.parameter("text/output_head", {rows, h}, {"text/final_hidden"});
    std::vector<RankWeights> rank_weights(ranks);
    if (ranks > 1) {
        shares = plan_shares(b, config, options.tensor_split);
        for (std::size_t r = 0; r < ranks; ++r) {
            RankWeights& rw    = rank_weights[r];
            rw.token_embedding = r == 0 || options.host_embedding
                                     ? weights.token_embedding
                                     : replica(b, "text/token_embedding", {rows, h}, {}, r);
            rw.final_norm      = r == 0 ? weights.final_norm
                                        : replica(b, "text/final_norm", {h}, QType::FP32, r);
            for (std::uint32_t i = 0; i < config.num_hidden_layers; ++i) {
                rw.layers.push_back(bind_layer_share(b, config, i, shares[r], r));
            }
            if (head_plan) {
                rw.output_head       = r == 0 ? weights.output_head : bind_head(r);
                shares[r].head_begin = head_plan->head[r];
                shares[r].head_end   = head_plan->head[r + 1];
            }
        }
        weights.layers = rank_weights[0].layers;
    }
    if (!head_plan) { shares[0].head_end = rows; }
    for (std::uint32_t i = 0; ranks == 1 && i < config.num_hidden_layers; ++i) {
        const std::string p = "text/layers/" + std::to_string(i) + "/";
        const std::string a = p + "attention/";
        LayerWeights layer;
        layer.input_norm          = b.direct(p + "input_norm", {h}, QType::FP32);
        layer.post_attention_norm = b.direct(p + "post_attention_norm", {h}, QType::FP32);
        layer.ffn_norm            = b.direct(p + "ffn_norm", {h}, QType::FP32);
        layer.post_ffn_norm       = b.direct(p + "post_ffn_norm", {h}, QType::FP32);
        layer.query    = b.parameter(a + "query", {q, h}, {p + "attention_input"});
        layer.key      = b.parameter(a + "key", {kv, h}, {p + "attention_input"});
        layer.value    = b.parameter(a + "value", {kv, h}, {p + "attention_input"});
        layer.gate     = b.parameter(a + "gate", {q, h}, {p + "attention_input"});
        layer.output   = b.parameter(a + "output", {h, q}, {a + "gated_output"});
        layer.mlp_gate = b.parameter(p + "mlp/gate", {width, h}, {p + "mlp_input"});
        layer.mlp_up   = b.parameter(p + "mlp/up", {width, h}, {p + "mlp_input"});
        layer.mlp_down = b.parameter(p + "mlp/down", {h, width}, {p + "mlp_product"});
        weights.layers.push_back(layer);
    }
    std::optional<VisionConfig> vision_config;
    std::optional<VisionWeights> vision;
    if (options.vision) {
        const VisionConfig& vc = vision_config.emplace(
            parse_vision_config(reader.directory().component("vision").config, config));
        const std::uint64_t vh = vc.hidden_size, inner = vc.intermediate_size;
        const std::uint64_t patch =
            3ull * vc.patch_temporal * vc.patch_size * vc.patch_size;
        const std::uint64_t cells  = std::uint64_t(vc.pos_emb_height) * vc.pos_emb_width;
        const std::uint64_t merged = vc.out_hidden_size, adapter = vc.projector_hidden_size;
        const std::string v = "vision/";
        VisionWeights& vw  = vision.emplace();
        // Overlaid, a block's matrices reach the device as the tower comes to them (vision.h).
        const auto residency = options.vision_overlay ? artifact::Residency::Pinned
                                                      : artifact::Residency::Device;
        const auto block = [&](const std::string& name, artifact::Shape shape,
                               const std::string& input) {
            return b.parameter(name, std::move(shape), {input}, {}, residency);
        };
        const auto fp32    = [&](const std::string& name, std::uint64_t n) {
            return b.direct(name, {n}, QType::FP32);
        };
        vw.patch_embedding = b.parameter(v + "patch_embedding", {vh, patch}, {v + "patches"});
        vw.position_table  = b.direct(v + "position_table", {cells, vh}, QType::BF16);
        vw.ln_pre_weight   = fp32(v + "ln_pre/weight", vh);
        vw.ln_pre_bias     = fp32(v + "ln_pre/bias", vh);
        vw.ln_post_weight  = fp32(v + "ln_post/weight", vh);
        vw.ln_post_bias    = fp32(v + "ln_post/bias", vh);
        for (std::uint32_t i = 0; i < vc.num_hidden_layers; ++i) {
            const std::string p = v + "layers/" + std::to_string(i) + "/";
            const std::string a = p + "attention/";
            VisionLayerWeights l;
            l.norm1_weight = fp32(p + "norm1/weight", vh);
            l.norm1_bias   = fp32(p + "norm1/bias", vh);
            l.norm2_weight = fp32(p + "norm2/weight", vh);
            l.norm2_bias   = fp32(p + "norm2/bias", vh);
            l.query        = block(a + "query", {vh, vh}, p + "attention_input");
            l.key          = block(a + "key", {vh, vh}, p + "attention_input");
            l.value        = block(a + "value", {vh, vh}, p + "attention_input");
            l.output       = block(a + "output", {vh, vh}, a + "output_input");
            l.query_bias   = fp32(a + "query_bias", vh);
            l.key_bias     = fp32(a + "key_bias", vh);
            l.value_bias   = fp32(a + "value_bias", vh);
            l.output_bias  = fp32(a + "output_bias", vh);
            l.fc1          = block(p + "mlp/fc1", {inner, vh}, p + "mlp_input");
            l.fc1_bias     = fp32(p + "mlp/fc1_bias", inner);
            l.fc2          = block(p + "mlp/fc2", {vh, inner}, p + "mlp_product");
            l.fc2_bias     = fp32(p + "mlp/fc2_bias", vh);
            vw.layers.push_back(l);
        }
        vw.adapter_fc1 = b.parameter(v + "adapter/fc1", {adapter, merged}, {v + "merged"});
        vw.adapter_fc2 = b.parameter(v + "adapter/fc2", {adapter, adapter}, {v + "adapter/hidden"});
        vw.projection  = b.parameter(v + "projection", {h, adapter}, {v + "adapter/output"});
    }
    // The DFlash2 drafter: its projections in the release format, its norms,
    // convolution bases and the selector's codebooks BF16.
    struct DFlash2LayerIds {
        WeightId input_norm, post_attention_norm, query_norm, key_norm, attention_base, mlp_base;
    };
    struct DFlash2Ids {
        WeightId context_norm, final_norm, predecessor, successor;
        std::vector<DFlash2LayerIds> layers;
        std::vector<DrafterProjections> projections; // of each rank that runs the drafter
    };
    std::optional<DFlash2Ids> dflash2_ids;
    if (options.dflash2) {
        const dflash2::Config& fc = *dflash2_config;
        const std::uint64_t rank  = fc.selector_rank;
        const auto bf16 = [&](const std::string& name, artifact::Shape shape) {
            return b.direct(name, std::move(shape), QType::BF16);
        };
        DFlash2Ids& ids = dflash2_ids.emplace();
        const std::string n = "dflash2/";
        ids.context_norm = bf16(n + "context_norm", {h});
        ids.final_norm   = bf16(n + "final_norm", {h});
        // The selector reads a few codebook rows a round: they stay in mapped host memory, and the
        // device holds copies where it has room (dflash2::DeviceCodebooks).
        const auto codebook = [&](const std::string& name) {
            return b.direct(n + "candidate_selector/" + name, {fc.vocab_size, rank}, QType::BF16,
                            artifact::Residency::Mapped);
        };
        ids.predecessor = codebook("predecessor_codebook");
        ids.successor   = codebook("successor_codebook");
        for (std::uint32_t i = 0; i < fc.num_hidden_layers; ++i) {
            const std::string p = drafter_layer(i), a = p + "attention/";
            DFlash2LayerIds layer;
            layer.input_norm          = bf16(p + "input_norm", {h});
            layer.post_attention_norm = bf16(p + "post_attention_norm", {h});
            layer.query_norm          = bf16(a + "query_norm", {fc.head_dim});
            layer.key_norm            = bf16(a + "key_norm", {fc.head_dim});
            layer.attention_base      = bf16(p + "attention_conv/base_kernel", {2, 2, h});
            layer.mlp_base            = bf16(p + "mlp_conv/base_kernel", {2, 2, h});
            ids.layers.push_back(layer);
        }
        for (std::size_t r = 0; r < (head_plan ? ranks : 1); ++r) {
            ids.projections.push_back(
                bind_drafter_projections(b, fc, head_plan ? &*head_plan : nullptr, r));
        }
    }
    std::optional<AblationConfig> ablation_config;
    std::optional<AblationWeights> ablation;
    if (options.ablation && has_ablation(reader)) {
        ablation_config =
            parse_ablation_config(reader.directory().component("ablation").config, config);
        AblationWeights& aw = ablation.emplace();
        for (std::uint32_t i = 0; i < config.num_hidden_layers; ++i) {
            const std::string p = "ablation/layers/" + std::to_string(i) + "/";
            aw.attention.push_back(b.direct(p + "attention", {h}, QType::FP32));
            aw.mlp.push_back(b.direct(p + "mlp", {h}, QType::FP32));
        }
        for (std::size_t r = 1; r < ranks; ++r) {
            auto& attention = rank_weights[r].attention_ablation.emplace();
            auto& mlp       = rank_weights[r].mlp_ablation.emplace();
            for (std::uint32_t i = 0; i < config.num_hidden_layers; ++i) {
                const std::string p = "ablation/layers/" + std::to_string(i) + "/";
                attention.push_back(replica(b, p + "attention", {h}, QType::FP32, r));
                mlp.push_back(replica(b, p + "mlp", {h}, QType::FP32, r));
            }
        }
        rank_weights[0].attention_ablation = aw.attention;
        rank_weights[0].mlp_ablation       = aw.mlp;
    }
    rank_weights[0].token_embedding = weights.token_embedding;
    rank_weights[0].final_norm      = weights.final_norm;
    rank_weights[0].output_head     = weights.output_head;
    rank_weights[0].layers          = weights.layers;
    if (config.scaled_hadamard_block) {
        for (std::size_t r = 0; r < ranks; ++r) {
            bind_scales(b, config, rank_weights[r], shares[r], r);
        }
    }
    InstanceInfo info;
    info.name = reader.directory().metadata.value("name", std::string("Muse-Glimmer-1.5"));
    info.metadata_json   = reader.directory().metadata.dump();
    info.provenance_json = reader.directory().provenance.dump();
    info.artifact_id     = reader.artifact_id();
    info.base_artifact_id = reader.base_artifact_id();
    // The stored NVFP4 A4 permissions hold only where the device runs the 120a code; elsewhere the
    // projections run their A16 routes, which decode the stored codes before the product. Muse has
    // no --ada-fp8 knob: it stores no A8 permission.
    std::vector<ops::DeviceTier> tiers;
    std::vector<int> ccs;
    for (std::size_t r = 0; r < ranks; ++r) {
        tiers.push_back(ops::device_tier(device.rank(r).device));
        ccs.push_back(ops::device_compute_capability(device.rank(r).device));
    }
    qwen3_5::loading::apply_rank_policies(b, tiers, ccs, false);
    auto pending         = std::move(b.weights);
    auto materialization = std::move(binder).finish();
    auto backing         = artifact::materialize(reader, std::move(materialization), device,
                                                 observer, nullptr, {});
    auto bound = qwen3_5::loading::resolve_weights(std::move(pending), backing);
    auto model = std::unique_ptr<Model>(new Model(std::move(config), std::move(weights),
                                                  std::move(bound), std::move(resources),
                                                  std::move(info), std::move(backing)));
    model->replicas_        = qwen3_5::AuxiliaryReplicas(model->bound_, device);
    model->vision_config_   = std::move(vision_config);
    model->vision_          = std::move(vision);
    model->vision_overlay_  = model->vision_.has_value() && options.vision_overlay;
    model->ablation_config_ = std::move(ablation_config);
    model->ablation_        = std::move(ablation);
    model->shares_          = std::move(shares);
    model->rank_weights_    = std::move(rank_weights);
    if (dflash2_ids) {
        const auto tensor = [&](WeightId id, std::initializer_list<std::int32_t> extents) {
            const Tensor t = weight_tensor(model->weight(id).view, extents);
            if (t.dtype != DType::BF16) {
                throw artifact::ArtifactError(model->weight(id).name + ": must be BF16");
            }
            return t;
        };
        const auto linear = [&](WeightId id) {
            return ops::prepare_linear_weight(model->input(id));
        };
        const dflash2::Config& fc = *dflash2_config;
        const auto hh = std::int32_t(h), dd = std::int32_t(fc.head_dim);
        const auto selector = std::int32_t(fc.selector_rank), vocab = std::int32_t(fc.vocab_size);
        if (dflash2_ids->projections.size() > 1) { device.synchronize(); } // held() reads rank 0
        for (std::size_t r = 0; r < dflash2_ids->projections.size(); ++r) {
            const DrafterProjections& projections = dflash2_ids->projections[r];
            // A rank past the first reads its own copy of the norms and the convolutions' bases,
            // some of which are stored with more than two axes, which no device piece takes.
            const auto held = [&](WeightId id, std::initializer_list<std::int32_t> extents) {
                Tensor t = tensor(id, extents);
                if (r == 0) { return t; }
                std::vector<std::uint8_t> bytes(t.bytes());
                {
                    const RankBinding bind(device, 0);
                    CUDA_CHECK(cudaMemcpy(bytes.data(), t.data, bytes.size(),
                                          cudaMemcpyDeviceToHost));
                }
                const RankBinding bind(device, r);
                DeviceBuffer& copy = model->drafter_copies_.emplace_back(bytes.size());
                copy.copy_from_host(bytes.data(), bytes.size());
                t.data = copy.p;
                return t;
            };
            dflash2::Operands p;
            p.context_norm         = held(dflash2_ids->context_norm, {hh});
            p.final_norm           = held(dflash2_ids->final_norm, {hh});
            p.feature_projection   = linear(projections.feature_projection);
            p.selector_projection  = linear(projections.selector_projection);
            p.predecessor_codebook = tensor(dflash2_ids->predecessor, {selector, vocab});
            p.successor_codebook   = tensor(dflash2_ids->successor, {selector, vocab});
            for (std::size_t i = 0; i < dflash2_ids->layers.size(); ++i) {
                const DFlash2LayerIds& lw           = dflash2_ids->layers[i];
                const DrafterProjections::Layer& pw = projections.layers[i];
                dflash2::LayerOperands l;
                l.input_norm           = held(lw.input_norm, {hh});
                l.post_attention_norm  = held(lw.post_attention_norm, {hh});
                l.query_norm           = held(lw.query_norm, {dd});
                l.key_norm             = held(lw.key_norm, {dd});
                l.attention_base       = held(lw.attention_base, {hh, 2, 2});
                l.mlp_base             = held(lw.mlp_base, {hh, 2, 2});
                l.query                = linear(pw.query);
                l.key                  = linear(pw.key);
                l.value                = linear(pw.value);
                l.output               = linear(pw.output);
                l.gate                 = linear(pw.gate);
                l.up                   = linear(pw.up);
                l.down                 = linear(pw.down);
                l.attention_projection = linear(pw.attention_projection);
                l.mlp_projection       = linear(pw.mlp_projection);
                p.layers.push_back(std::move(l));
            }
            dflash2::Config own = fc;
            if (head_plan) {
                own.num_attention_heads /= 2;
                own.num_key_value_heads /= 2;
                own.intermediate_size = std::uint32_t(head_plan->drafter_run[r + 1] -
                                                      head_plan->drafter_run[r]);
            }
            model->drafters_.push_back({std::move(own), std::move(p)});
        }
        model->dflash2_config_ = std::move(dflash2_config);
    }
    return model;
}

} // namespace ninfer::models::muse_glimmer
