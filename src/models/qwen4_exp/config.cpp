#include "models/qwen4_exp/config.h"

#include "models/qwen3_5/draft_config.h"
#include "ninfer/model_enums.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <utility>

namespace ninfer::models::qwen4_exp {
namespace {

using artifact::ArtifactError;
using artifact::Json;

std::uint32_t integer(const Json& config, const char* name, bool positive = true) {
    const auto n = artifact::require_u64(config.at(name), name, positive);
    if (n > std::numeric_limits<std::uint32_t>::max()) {
        throw ArtifactError(std::string(name) + ": exceeds u32");
    }
    return static_cast<std::uint32_t>(n);
}

float positive_float(const Json& config, const char* name) {
    const auto& value = config.at(name);
    if (!value.is_number()) { throw ArtifactError(std::string(name) + " must be a real value"); }
    const float result = value.get<float>();
    if (!std::isfinite(result) || result <= 0) {
        throw ArtifactError(std::string(name) + " must be positive finite FP32");
    }
    return result;
}

// The geometry the engine's Ops implement; any other value is refused by name.
void require_value(std::uint32_t actual, std::uint32_t implemented, const char* name) {
    if (actual != implemented) {
        throw ArtifactError(std::string(name) + " is " + std::to_string(actual) +
                            "; this engine implements " + std::to_string(implemented));
    }
}

} // namespace

TextConfig parse_text_config(const Json& value) {
    artifact::require_members(
        value,
        {"architectures", "model_type", "hidden_size", "vocab_size", "num_hidden_layers",
         "max_position_embeddings", "tie_word_embeddings", "rms_norm_eps", "eos_token_id",
         "layer_types", "num_attention_heads", "num_key_value_heads", "head_dim",
         "rope_parameters", "indexer_n_heads", "indexer_head_dim", "indexer_compress_ratio",
         "indexer_budget", "linear_num_key_heads", "linear_key_head_dim",
         "linear_num_value_heads", "linear_value_head_dim", "linear_conv_kernel_dim",
         "num_experts", "num_experts_per_tok", "moe_intermediate_size",
         "shared_expert_intermediate_size", "hc_count", "hc_lowrank", "ple_layers",
         "ple_embed_dim", "ple_conv_kernel_size", "ngram_size", "heads_per_ngram",
         "ngram_vocab_size_base", "make_ngram_vocab_size_divisible_by", "ngram_seed"},
        {"latent_moe", "fp32_direct", "norm_unit_offset", "hc_prefill_inject", "gdn_a_is_log",
         "expert_output_scales"},
        "Qwen4Exp text config");
    const auto& architectures = value.at("architectures");
    if (!architectures.is_array() || architectures.size() != 1 ||
        architectures[0] != "Qwen4ExpForCausalLM" || value.at("model_type") != "qwen4_exp_text") {
        throw ArtifactError("Qwen4Exp text config: architecture/model_type mismatch");
    }
    TextConfig out;
    const auto boolean = [&](const char* name, bool fallback) {
        if (!value.contains(name)) { return fallback; }
        if (!value.at(name).is_boolean()) {
            throw ArtifactError(std::string(name) + " must be boolean");
        }
        return value.at(name).get<bool>();
    };
    out.fp32_direct             = boolean("fp32_direct", false);
    out.norm_unit_offset        = boolean("norm_unit_offset", true);
    out.hc_prefill_inject       = boolean("hc_prefill_inject", false);
    out.gdn_a_is_log            = boolean("gdn_a_is_log", true);
    out.expert_output_scales    = boolean("expert_output_scales", false);
    out.hidden_size             = integer(value, "hidden_size");
    out.vocab_size              = integer(value, "vocab_size");
    out.num_hidden_layers       = integer(value, "num_hidden_layers");
    out.max_position_embeddings = integer(value, "max_position_embeddings");
    out.rms_norm_eps            = positive_float(value, "rms_norm_eps");
    if (!value.at("tie_word_embeddings").is_boolean()) {
        throw ArtifactError("tie_word_embeddings must be boolean");
    }
    out.tie_word_embeddings = value.at("tie_word_embeddings").get<bool>();
    const auto eos          = integer(value, "eos_token_id", false);
    if (eos >= out.vocab_size) { throw ArtifactError("eos_token_id exceeds the vocabulary"); }
    out.eos_token_id = static_cast<std::int32_t>(eos);

    const auto& layers = value.at("layer_types");
    if (!layers.is_array() || layers.size() != out.num_hidden_layers) {
        throw ArtifactError("layer_types must describe every block");
    }
    for (const auto& layer : layers) {
        if (layer == "linear_attention") {
            out.layer_types.push_back(MixerKind::GatedDeltaNet);
        } else if (layer == "full_attention") {
            out.layer_types.push_back(MixerKind::SparseAttention);
        } else {
            throw ArtifactError("unknown layer_type");
        }
    }

    out.num_attention_heads    = integer(value, "num_attention_heads");
    out.num_key_value_heads    = integer(value, "num_key_value_heads");
    out.head_dim               = integer(value, "head_dim");
    out.indexer_n_heads        = integer(value, "indexer_n_heads");
    out.indexer_head_dim       = integer(value, "indexer_head_dim");
    out.indexer_compress_ratio = integer(value, "indexer_compress_ratio");
    out.indexer_budget         = integer(value, "indexer_budget");
    const auto& rope           = value.at("rope_parameters");
    artifact::require_members(rope, {"rope_theta", "partial_rotary_factor", "mrope_section"}, {},
                              "Qwen4Exp RoPE");
    out.rope_theta            = positive_float(rope, "rope_theta");
    out.partial_rotary_factor = positive_float(rope, "partial_rotary_factor");
    const auto& sections      = rope.at("mrope_section");
    if (!sections.is_array() || sections.size() != 3) {
        throw ArtifactError("mrope_section must hold three sections");
    }
    std::uint32_t pairs = 0;
    for (std::size_t i = 0; i < 3; ++i) {
        out.mrope_section[i] =
            static_cast<std::uint32_t>(artifact::require_u64(sections[i], "MRoPE section", false));
        pairs += out.mrope_section[i];
    }
    if (static_cast<double>(pairs) * 2 != out.head_dim * double(out.partial_rotary_factor)) {
        throw ArtifactError("MRoPE sections differ from the rotary width");
    }

    out.linear_num_key_heads   = integer(value, "linear_num_key_heads");
    out.linear_key_head_dim    = integer(value, "linear_key_head_dim");
    out.linear_num_value_heads = integer(value, "linear_num_value_heads");
    out.linear_value_head_dim  = integer(value, "linear_value_head_dim");
    out.linear_conv_kernel_dim = integer(value, "linear_conv_kernel_dim");
    out.num_experts                     = integer(value, "num_experts");
    out.num_experts_per_tok             = integer(value, "num_experts_per_tok");
    out.moe_intermediate_size           = integer(value, "moe_intermediate_size");
    out.shared_expert_intermediate_size = integer(value, "shared_expert_intermediate_size");
    out.hc_count             = integer(value, "hc_count");
    out.hc_lowrank           = integer(value, "hc_lowrank");
    out.ple_embed_dim        = integer(value, "ple_embed_dim");
    out.ple_conv_kernel_size = integer(value, "ple_conv_kernel_size");
    out.ngram                = NgramHashSpec{
        .vocab_size      = out.vocab_size,
        .ngram_size      = integer(value, "ngram_size"),
        .heads_per_ngram = integer(value, "heads_per_ngram"),
        .ple_layer_index = 0,
        .vocab_base      = artifact::require_u64(value.at("ngram_vocab_size_base"),
                                                 "ngram_vocab_size_base", true),
        .divisible_by    = artifact::require_u64(value.at("make_ngram_vocab_size_divisible_by"),
                                                 "make_ngram_vocab_size_divisible_by", true),
        .seed = artifact::require_u64(value.at("ngram_seed"), "ngram_seed", false),
    };
    const auto& ple = value.at("ple_layers");
    if (!ple.is_array()) { throw ArtifactError("ple_layers must be an array of blocks"); }
    for (const auto& block : ple) {
        const auto index = artifact::require_u64(block, "PLE block", false);
        if (index >= out.num_hidden_layers ||
            out.layer_types[index] != MixerKind::GatedDeltaNet ||
            (!out.ple_layers.empty() && index <= out.ple_layers.back())) {
            throw ArtifactError("ple_layers must be increasing Gated DeltaNet blocks");
        }
        out.ple_layers.push_back(static_cast<std::uint32_t>(index));
    }

    // The implemented geometry (Ops registered for these shapes only).
    require_value(out.hidden_size, 2560, "hidden_size");
    require_value(out.num_attention_heads, 24, "num_attention_heads");
    require_value(out.num_key_value_heads, 2, "num_key_value_heads");
    require_value(out.head_dim, 256, "head_dim");
    require_value(out.indexer_n_heads, 4, "indexer_n_heads");
    require_value(out.indexer_head_dim, 128, "indexer_head_dim");
    require_value(out.indexer_compress_ratio, 4, "indexer_compress_ratio");
    require_value(out.indexer_budget, 2048, "indexer_budget");
    require_value(out.linear_num_key_heads, 16, "linear_num_key_heads");
    require_value(out.linear_key_head_dim, 128, "linear_key_head_dim");
    require_value(out.linear_num_value_heads, 48, "linear_num_value_heads");
    require_value(out.linear_value_head_dim, 128, "linear_value_head_dim");
    require_value(out.linear_conv_kernel_dim, 4, "linear_conv_kernel_dim");
    // 512 experts, or fewer in an expert-pruned release (the router keeps one row per expert).
    if (out.num_experts < out.num_experts_per_tok || out.num_experts > 512) {
        throw ArtifactError("num_experts is " + std::to_string(out.num_experts) +
                            "; this engine implements 10 to 512");
    }
    require_value(out.num_experts_per_tok, 10, "num_experts_per_tok");
    require_value(out.moe_intermediate_size, 640, "moe_intermediate_size");
    require_value(out.shared_expert_intermediate_size, 640, "shared_expert_intermediate_size");
    require_value(out.hc_count, 4, "hc_count");
    require_value(out.hc_lowrank, 320, "hc_lowrank");
    require_value(out.ple_embed_dim, 2560, "ple_embed_dim");
    require_value(out.ple_conv_kernel_size, 4, "ple_conv_kernel_size");
    require_value(out.ngram.ngram_size, 3, "ngram_size");
    require_value(out.ngram.heads_per_ngram, 8, "heads_per_ngram");
    require_value(out.ple_embed_dim / out.ngram_heads(), 160, "n-gram head width");
    if (value.contains("latent_moe")) {
        if (out.expert_output_scales) {
            throw ArtifactError("expert_output_scales requires ordinary, not latent experts");
        }
        const auto& latent = value.at("latent_moe");
        artifact::require_members(latent, {"width", "groups", "expert_scales", "column_scale"}, {},
                                  "Qwen4Exp latent MoE");
        LatentMoe moe;
        moe.width  = integer(latent, "width");
        moe.groups = integer(latent, "groups");
        for (const char* name : {"expert_scales", "column_scale"}) {
            if (!latent.at(name).is_boolean()) {
                throw ArtifactError(std::string("latent_moe.") + name + " must be boolean");
            }
        }
        moe.expert_scales = latent.at("expert_scales").get<bool>();
        moe.column_scale  = latent.at("column_scale").get<bool>();
        // ops::moe_latent_gguf: whole 256-value steps of the expert matrix kernel, up to 16 groups.
        if (moe.width == 0 || moe.width % 256 != 0 || moe.width > 8192) {
            throw ArtifactError("latent_moe.width is " + std::to_string(moe.width) +
                                "; this engine implements multiples of 256 up to 8192");
        }
        if (moe.groups == 0 || moe.groups > 16 || moe.groups > out.num_experts) {
            throw ArtifactError("latent_moe.groups is " + std::to_string(moe.groups) +
                                "; this engine implements 1 to 16, at most one per expert");
        }
        out.latent_moe = moe;
    }
    return out;
}

void apply_loop(TextConfig& text, const Json& value, const LoopDepthOptions& options) {
    artifact::require_members(
        value,
        {"architectures", "core_layers", "coda_lora_layers", "lora_rank", "coda_lora_rank",
         "router_rank", "coda_router_rank", "lora_alpha", "mixer_rank", "entry_rank",
         "mixer_layers", "mixer_source", "entry_scale", "gate_slots", "trained_passes",
         "max_passes", "passes", "loop_cd"},
        {}, "loop config");
    const auto& architectures = value.at("architectures");
    if (!architectures.is_array() || architectures.size() != 1 ||
        architectures[0] != "LoopedQwen4ExpAdapter") {
        throw ArtifactError("a Qwen3.8-Flash-Next loop adapter is a LoopedQwen4ExpAdapter");
    }
    if (text.latent_moe) {
        throw ArtifactError("Edge0's latent experts take no loop adapter: its adapters train "
                            "Qwen3.8-Flash-Next's own experts");
    }
    if (options.cd_mode != LoopCdMode::Hidden) {
        throw ArtifactError("a loop adapter takes LoopCD-Hidden (--loop-cd-mode hidden)");
    }
    LoopConfig loop;
    const auto& core = value.at("core_layers");
    if (!core.is_array() || core.size() != 2) {
        throw ArtifactError("loop core_layers must be [begin, end]");
    }
    loop.core_begin = static_cast<std::uint32_t>(artifact::require_u64(core[0], "loop core", false));
    loop.core_end   = static_cast<std::uint32_t>(artifact::require_u64(core[1], "loop core", true));
    loop.coda_end   = loop.core_end + integer(value, "coda_lora_layers", false);
    if (loop.core_begin >= loop.core_end || loop.coda_end > text.num_hidden_layers) {
        throw ArtifactError("loop core and coda layers lie outside the text model");
    }
    // A rank of 0 leaves those updates out (an adapter without a coda router's, for instance).
    loop.lora_rank        = integer(value, "lora_rank");
    loop.coda_lora_rank   = integer(value, "coda_lora_rank", false);
    loop.router_rank      = integer(value, "router_rank", false);
    loop.coda_router_rank = integer(value, "coda_router_rank", false);
    loop.mixer_rank       = integer(value, "mixer_rank");
    loop.entry_rank       = integer(value, "entry_rank");
    for (const auto rank : {loop.lora_rank, loop.coda_lora_rank, loop.router_rank,
                            loop.coda_router_rank, loop.mixer_rank, loop.entry_rank}) {
        if (rank > 128 || rank % 4 != 0) {
            throw ArtifactError("loop adapter ranks are multiples of four up to 128");
        }
    }
    // One low-rank product reads a Gated DeltaNet layer's four input updates, an attention
    // layer's three, or the router's and the shared expert's gate and up (ops::lowrank_project).
    for (const auto& [lora, router] : {std::pair{loop.lora_rank, loop.router_rank},
                                      std::pair{loop.coda_lora_rank, loop.coda_router_rank}}) {
        if (4 * lora > 128 || router + 2 * lora > 128) {
            throw ArtifactError("loop adapter ranks exceed one low-rank product's 128");
        }
    }
    loop.lora_alpha = positive_float(value, "lora_alpha");
    const auto& mixers = value.at("mixer_layers");
    if (!mixers.is_array()) { throw ArtifactError("loop mixer_layers must be an array"); }
    for (const auto& entry : mixers) {
        const auto layer = artifact::require_u64(entry, "loop mixer layer", false);
        if (layer < loop.core_begin || layer >= loop.core_end ||
            (!loop.mixer_layers.empty() && layer <= loop.mixer_layers.back())) {
            throw ArtifactError("loop mixer_layers must be increasing core layers");
        }
        loop.mixer_layers.push_back(static_cast<std::uint32_t>(layer));
    }
    const std::string source = artifact::require_id(value.at("mixer_source"), "mixer_source");
    if (source == "layer_tap") {
        throw ArtifactError("loop mixers that read each layer's own input of the previous pass "
                            "(mixer_source layer_tap) would keep a stack per mixer layer; this "
                            "engine runs core_exit mixers");
    }
    if (source != "core_exit") { throw ArtifactError("unknown loop mixer_source"); }
    const std::string scale = artifact::require_id(value.at("entry_scale"), "entry_scale");
    if (scale != "reference_rms" && scale != "rms_match") {
        throw ArtifactError("loop entry_scale is reference_rms or rms_match");
    }
    loop.entry_rms_match = scale == "rms_match";
    loop.gate_slots      = integer(value, "gate_slots");
    loop.trained_passes  = integer(value, "trained_passes");
    loop.max_passes      = integer(value, "max_passes");
    if (loop.trained_passes < 2 || loop.gate_slots + 1 != loop.max_passes) {
        throw ArtifactError("loop pass counts are inconsistent");
    }
    loop.passes = options.passes != 0 ? options.passes : integer(value, "passes");
    if (loop.passes > loop.max_passes) {
        throw ArtifactError("--loop-passes " + std::to_string(loop.passes) +
                            " exceeds the adapter's " + std::to_string(loop.max_passes));
    }
    const auto& cd = value.at("loop_cd");
    artifact::require_members(cd, {"omega", "reference", "rms_match", "scope"}, {},
                              "LoopCD config");
    if (!cd.at("omega").is_number() || !cd.at("rms_match").is_boolean()) {
        throw ArtifactError("LoopCD omega is a number and rms_match a boolean");
    }
    const std::string reference = artifact::require_id(cd.at("reference"), "LoopCD reference");
    if (reference != "previous" && reference != "first") {
        throw ArtifactError("LoopCD reference is previous or first");
    }
    const std::string scope = artifact::require_id(cd.at("scope"), "LoopCD scope");
    if (scope != "stack" && scope != "stream") {
        throw ArtifactError("LoopCD scope is stack or stream");
    }
    loop.cd_reference_first = options.cd_reference == LoopCdReference::Artifact
                                  ? reference == "first"
                                  : options.cd_reference == LoopCdReference::First;
    loop.cd_rms_match  = cd.at("rms_match").get<bool>();
    loop.cd_per_stream = scope == "stream";
    if (options.cd_omega) {
        if (*options.cd_omega != 0 && loop.passes < 2) {
            throw ArtifactError("--loop-cd-omega contrasts passes: it needs --loop-passes 2 or more");
        }
        loop.cd_omega = *options.cd_omega;
    } else {
        loop.cd_omega = loop.passes >= 3 ? cd.at("omega").get<float>() : 0.0F;
    }
    if (!std::isfinite(loop.cd_omega)) { throw ArtifactError("LoopCD omega must be finite"); }
    // Pass 0 runs every layer in order; the later passes repeat the core after it, before the
    // layers that follow it.
    for (std::uint32_t layer = 0; layer < text.num_hidden_layers; ++layer) {
        if (layer == loop.core_end) {
            for (std::uint32_t pass = 1; pass < loop.passes; ++pass) {
                for (std::uint32_t core = loop.core_begin; core < loop.core_end; ++core) {
                    loop.visits.push_back({core, pass});
                }
            }
        }
        loop.visits.push_back({layer, 0});
    }
    if (loop.core_end == text.num_hidden_layers) {
        for (std::uint32_t pass = 1; pass < loop.passes; ++pass) {
            for (std::uint32_t core = loop.core_begin; core < loop.core_end; ++core) {
                loop.visits.push_back({core, pass});
            }
        }
    }
    text.loop = std::move(loop);
}

TextConfig parse_text_config(const artifact::Directory& directory,
                             const LoopDepthOptions& options) {
    TextConfig text = parse_text_config(directory.component("text").config);
    if (directory.components.contains("loop")) {
        const auto& component = directory.component("loop");
        if (component.target != "text") { throw ArtifactError("loop: target must be text"); }
        apply_loop(text, component.config, options);
    } else if (!options.defaulted()) {
        throw ArtifactError("--loop-passes, --loop-cd-omega and --loop-cd-ref need a loop "
                            "adapter, and this artifact has none");
    }
    return text;
}

MtpConfig parse_mtp_config(const Json& value, const TextConfig& text) {
    artifact::require_members(value, {"architectures", "rope_theta", "num_experts"}, {},
                              "Qwen4Exp MTP config");
    const auto& architectures = value.at("architectures");
    if (!architectures.is_array() || architectures.size() != 1 ||
        architectures[0] != "Qwen4ExpMTP") {
        throw ArtifactError("Qwen4Exp MTP config: architecture mismatch");
    }
    MtpConfig out;
    out.rope_theta  = positive_float(value, "rope_theta");
    out.num_experts = integer(value, "num_experts");
    // The sparse-attention kernels rotate at the text model's theta.
    if (out.rope_theta != text.rope_theta) {
        throw ArtifactError("the MTP block's rope_theta differs from the text model's");
    }
    if (out.num_experts < text.num_experts_per_tok || out.num_experts > 512) {
        throw ArtifactError("the MTP block keeps " + std::to_string(out.num_experts) +
                            " experts; this engine implements 10 to 512");
    }
    return out;
}

DFlash2Config parse_dflash2_config(const Json& value, const TextConfig& text) {
    DFlash2Config out = qwen3_5::parse_draft_config(
        value, {text.hidden_size, text.vocab_size, text.num_hidden_layers}, true);
    const auto& extra = out.dflash2.value();
    // The drafter's Ops: sliding-window attention of 32 query and 8 KV heads of 128 over a window
    // of 2048 or 4096, the conditional selector's 16 candidates of rank 256 over this vocabulary,
    // the dynamic convolution's two taps in groups of 16, and a ring per local layer.
    const bool local = std::all_of(out.layer_types.begin(), out.layer_types.end(), [](auto kind) {
        return kind == qwen3_5::DraftAttentionKind::SlidingAttention;
    });
    if (!local || !out.sliding_window ||
        (*out.sliding_window != 2048 && *out.sliding_window != 4096) ||
        out.attention.head_dim != 128 || out.attention.num_attention_heads != 32 ||
        out.attention.num_key_value_heads != 8 || extra.conv_kernel_size != 2 ||
        extra.conv_group_size != 16 || extra.selector_rank != 256 || extra.selector_top_k != 16 ||
        text.vocab_size != 248320 || out.num_hidden_layers == 0 || out.num_hidden_layers > 8) {
        throw ArtifactError("Qwen4Exp DFlash2 config: the drafter's geometry is outside the one "
                            "this engine implements (1-8 sliding-window layers of 32x8 heads of "
                            "128 over 2048 or 4096 positions, 2-tap convolutions in groups of 16, "
                            "a 16-candidate selector of rank 256)");
    }
    return out;
}

} // namespace ninfer::models::qwen4_exp
