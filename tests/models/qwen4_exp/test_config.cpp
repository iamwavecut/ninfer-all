// parse_text_config on the text config the converter writes for the Qwen3.8-Flash-Next
// checkpoint (tests/fixtures/qwen4_exp/text_config.json, which tests/convert/test_qwen4_exp.py
// holds to tools/convert/qwen4_exp.py), apply_loop on the loop config it writes for
// sliderforthewin/Looped-Qwen3.8-Flash-Next's ckpt_final (tests/fixtures/qwen4_exp/
// loop_config.json), parse_mtp_config on the MTP block's, and their refusals.
#include "models/qwen4_exp/config.h"

#include <fstream>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>

using namespace ninfer::models::qwen4_exp;
using ninfer::artifact::Json;

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) { throw std::runtime_error(message); }
}

Json fixture(const char* name = "text_config.json") {
    std::ifstream file(std::string(NINFER_SOURCE_DIR) + "/tests/fixtures/qwen4_exp/" + name);
    require(file.good(), "fixture missing");
    return Json::parse(file);
}

// The text config with the loop config `loop` run as `options`.
TextConfig looped(const Json& loop, const ninfer::LoopDepthOptions& options = {}) {
    TextConfig text = parse_text_config(fixture());
    apply_loop(text, loop, options);
    return text;
}

void expect_loop_refusal(const std::function<void(Json&, ninfer::LoopDepthOptions&)>& edit,
                         const std::string& label) {
    Json loop = fixture("loop_config.json");
    ninfer::LoopDepthOptions options;
    edit(loop, options);
    bool refused = false;
    try {
        (void)looped(loop, options);
    } catch (const ninfer::artifact::ArtifactError&) { refused = true; }
    require(refused, "not refused: " + label);
}

// The loop adapter: its two passes' visits in run order, the stored layer each visit leaves in
// the stack, the gate rows a pass reads, the run options and the adapters it refuses.
void check_loop() {
    const Json adapter = fixture("loop_config.json");
    const TextConfig text = looped(adapter);
    require(text.loop.has_value(), "the adapter applies");
    const LoopConfig& loop = *text.loop;
    require(loop.core_begin == 16 && loop.core_end == 32 && loop.coda_end == 40, "core and coda");
    require(loop.passes == 2 && loop.cd_omega == 0 && !loop.cd_reference_first &&
                !loop.entry_rms_match && loop.mixer_layers.size() == 16,
            "the adapter's run: two passes, no LoopCD, reference-RMS entry, 16 mixers");
    require(text.visits() == 64 && loop.visits.size() == 64, "48 layers and 16 core visits again");
    for (std::uint32_t v = 0; v < 32; ++v) {
        require(loop.visits[v].layer == v && loop.visits[v].pass == 0, "pass 0 runs layers 0-31");
    }
    for (std::uint32_t v = 32; v < 48; ++v) {
        require(loop.visits[v].layer == v - 16 && loop.visits[v].pass == 1, "pass 1 repeats 16-31");
    }
    for (std::uint32_t v = 48; v < 64; ++v) {
        require(loop.visits[v].layer == v - 16 && loop.visits[v].pass == 0, "then layers 32-47");
    }
    require(text.last_visit(15) == 15 && text.last_visit(16) == 32 && text.last_visit(31) == 47 &&
                text.last_visit(32) == 48 && text.last_visit(47) == 63,
            "a stored layer's output leaves the stack at its last visit");
    require(loop.first_visit_of(31) == 31 && loop.first_visit_of(40) == 56, "first visits");
    require(loop.splits_core(17) && !loop.splits_core(16) && !loop.splits_core(32),
            "a stage may begin at the core's edges only");
    require(loop.pass_slot(1) == 0 && loop.remaining_slot(1) == 0 && loop.scale(16) == 2.0F,
            "pass 1 of 2 reads gate row 0 twice; alpha / rank = 2");

    ninfer::LoopDepthOptions options;
    options.passes = 8;
    const TextConfig deep = looped(adapter, options);
    require(deep.visits() == 48 + 7 * 16 && deep.loop->pass_slot(7) == 6 &&
                deep.loop->remaining_slot(1) == 6 && deep.loop->cd_omega == 0,
            "eight passes: the last gate row past seven, the artifact's LoopCD weight");
    options.passes   = 3;
    options.cd_omega = 0.25F;
    options.cd_reference = ninfer::LoopCdReference::First;
    const TextConfig contrasted = looped(adapter, options);
    require(contrasted.loop->cd_omega == 0.25F && contrasted.loop->cd_reference_first,
            "--loop-cd-omega and --loop-cd-ref");
    options          = {};
    options.passes   = 1;
    const TextConfig base = looped(adapter, options);
    require(base.visits() == 48 && !base.loop->looping(), "one pass runs each layer once");

    expect_loop_refusal([](Json&, ninfer::LoopDepthOptions& o) { o.passes = 9; },
                        "more passes than the adapter's gate rows");
    expect_loop_refusal(
        [](Json&, ninfer::LoopDepthOptions& o) {
            o.passes   = 1;
            o.cd_omega = 0.1F;
        },
        "LoopCD with one pass");
    expect_loop_refusal(
        [](Json&, ninfer::LoopDepthOptions& o) { o.cd_mode = ninfer::LoopCdMode::Logits; },
        "LoopCD-Logits");
    expect_loop_refusal([](Json& l, ninfer::LoopDepthOptions&) { l["mixer_source"] = "layer_tap"; },
                        "layer-tap mixers");
    expect_loop_refusal([](Json& l, ninfer::LoopDepthOptions&) { l["lora_rank"] = 48; },
                        "four GDN updates past one product's 128 rows");
    expect_loop_refusal([](Json& l, ninfer::LoopDepthOptions&) { l["entry_rank"] = 130; },
                        "a rank off four-row steps");
    expect_loop_refusal(
        [](Json& l, ninfer::LoopDepthOptions&) { l["core_layers"] = Json::array({16, 48}); },
        "a coda past the text model");
    expect_loop_refusal(
        [](Json& l, ninfer::LoopDepthOptions&) { l["mixer_layers"] = Json::array({17, 16}); },
        "mixers out of order");
    expect_loop_refusal([](Json& l, ninfer::LoopDepthOptions&) { l["gate_slots"] = 6; },
                        "gate rows other than max_passes - 1");
    expect_loop_refusal(
        [](Json& l, ninfer::LoopDepthOptions&) {
            l["architectures"] = Json::array({"LoopedQwen3_5Adapter"});
        },
        "another adapter architecture");
    expect_loop_refusal([](Json& l, ninfer::LoopDepthOptions&) { l["unknown"] = 1; },
                        "an unknown loop field");
    // Edge0's latent experts take none.
    Json latent          = fixture();
    latent["latent_moe"] = {{"width", 1792}, {"groups", 8}, {"expert_scales", true},
                            {"column_scale", false}};
    TextConfig edge0 = parse_text_config(latent);
    bool refused     = false;
    try {
        apply_loop(edge0, adapter, {});
    } catch (const ninfer::artifact::ArtifactError&) { refused = true; }
    require(refused, "not refused: a loop adapter on latent experts");
}

void expect_refusal(const std::function<void(Json&)>& edit, const std::string& label) {
    Json config = fixture();
    edit(config);
    bool refused = false;
    try {
        (void)parse_text_config(config);
    } catch (const ninfer::artifact::ArtifactError&) { refused = true; }
    require(refused, "not refused: " + label);
}

int run() {
    const TextConfig config = parse_text_config(fixture());
    require(config.num_hidden_layers == 48 && config.layer_types.size() == 48, "48 blocks");
    std::size_t attention = 0;
    for (std::size_t i = 0; i < config.layer_types.size(); ++i) {
        const bool qsa = config.layer_types[i] == MixerKind::SparseAttention;
        require(qsa == (i % 4 == 3), "QSA every fourth block");
        attention += qsa;
    }
    require(attention == 12, "12 QSA blocks");
    require(config.ple_layers == std::vector<std::uint32_t>{1}, "PLE before block 1");
    require(config.eos_token_id == 248044 && !config.tie_word_embeddings, "EOS, untied head");
    require(config.indexer_block_budget() == 512, "512 selected blocks");
    require(config.ngram_heads() == 16, "16 n-gram heads");
    const NgramHashConstants constants = derive_ngram_hash_constants(config.ngram);
    require(constants.rows == 320001536ULL, "n-gram table rows");
    require(!config.fp32_direct && config.norm_unit_offset && !config.hc_prefill_inject &&
                config.gdn_a_is_log && !config.expert_output_scales,
            "existing artifacts retain their weight conventions");
    Json basalt                 = fixture();
    basalt["fp32_direct"]       = true;
    basalt["norm_unit_offset"]  = false;
    basalt["hc_prefill_inject"] = true;
    basalt["gdn_a_is_log"]      = false;
    basalt["expert_output_scales"] = true;
    const auto preserved        = parse_text_config(basalt);
    require(preserved.fp32_direct && !preserved.norm_unit_offset && preserved.hc_prefill_inject &&
                !preserved.gdn_a_is_log && preserved.expert_output_scales,
            "Basalt's stored weight conventions parse");
    for (const char* field : {"fp32_direct", "norm_unit_offset", "hc_prefill_inject",
                              "gdn_a_is_log", "expert_output_scales"}) {
        expect_refusal([&](Json& c) { c[field] = 1; }, std::string(field) + " must be boolean");
    }

    // A 3..5 source slice starts at a QSA block and contains no PLE. Local layer numbers
    // describe this stack; they do not imply the full checkpoint's every-fourth phase.
    Json slice = fixture();
    slice["num_hidden_layers"] = 2;
    slice["layer_types"] = Json::array({"full_attention", "linear_attention"});
    slice["ple_layers"] = Json::array();
    const auto sliced = parse_text_config(slice);
    require(sliced.num_hidden_layers == 2 && sliced.ple_layers.empty() &&
                sliced.layer_types.front() == MixerKind::SparseAttention,
            "non-prefix layer slice without PLE");
    slice["layer_types"] = Json::array({"linear_attention", "linear_attention"});
    slice["ple_layers"] = Json::array({0});
    require(parse_text_config(slice).ple_layers == std::vector<std::uint32_t>{0},
            "slice retains PLE at local block zero");

    expect_refusal([](Json& c) { c["hidden_size"] = 2048; }, "another hidden width");
    // An expert-pruned release keeps 256 of the 512 experts; fewer than the ten a token selects,
    // or more than 512, are refused.
    Json pruned           = fixture();
    pruned["num_experts"] = 256;
    require(parse_text_config(pruned).num_experts == 256, "an expert-pruned release parses");
    expect_refusal([](Json& c) { c["num_experts"] = 9; }, "fewer experts than a token selects");
    expect_refusal([](Json& c) { c["num_experts"] = 1024; }, "more experts than implemented");
    expect_refusal([](Json& c) { c["ple_layers"] = Json::array({3}); }, "PLE on a QSA block");
    expect_refusal([](Json& c) { c.erase("hc_lowrank"); }, "a missing field");
    expect_refusal([](Json& c) { c["architectures"] = Json::array({"Qwen3_5ForCausalLM"}); },
                   "another architecture");
    expect_refusal([](Json& c) { c["eos_token_id"] = 248320; }, "EOS past the vocabulary");
    expect_refusal([](Json& c) { c["rope_parameters"]["mrope_section"] = Json::array({11, 11, 11}); },
                   "MRoPE sections past the rotary width");

    // Edge0's latent MoE (tools/convert/qwen4_exp.py latent_moe_config): absent for Flash-Next's
    // own experts; widths in whole 256-value steps, one to sixteen groups, both flags boolean.
    require(!config.latent_moe, "Flash-Next's experts are not latent");
    Json latent          = fixture();
    latent["latent_moe"] = {{"width", 1792}, {"groups", 8}, {"expert_scales", true},
                            {"column_scale", false}};
    const auto edge0 = parse_text_config(latent);
    expect_refusal(
        [&](Json& c) {
            c["latent_moe"]           = latent["latent_moe"];
            c["expert_output_scales"] = true;
        },
        "ordinary expert scales on a latent MoE");
    require(edge0.latent_moe && edge0.latent_moe->width == 1792 && edge0.latent_moe->groups == 8 &&
                edge0.latent_moe->expert_scales && !edge0.latent_moe->column_scale,
            "Edge0's latent MoE parses");
    const auto refuses_latent = [&](const std::function<void(Json&)>& edit, const std::string& label) {
        expect_refusal(
            [&](Json& c) {
                c["latent_moe"] = latent["latent_moe"];
                edit(c["latent_moe"]);
            },
            label);
    };
    refuses_latent([](Json& l) { l["width"] = 1800; }, "a latent width off 256-value steps");
    refuses_latent([](Json& l) { l["width"] = 0; }, "a zero latent width");
    refuses_latent([](Json& l) { l["groups"] = 0; }, "no groups");
    refuses_latent([](Json& l) { l["groups"] = 17; }, "more groups than implemented");
    refuses_latent([](Json& l) { l["expert_scales"] = 1; }, "a non-boolean flag");
    refuses_latent([](Json& l) { l.erase("column_scale"); }, "a missing latent field");
    refuses_latent([](Json& l) { l["rank"] = 4; }, "an unknown latent field");

    // The MTP block: the full model's 512 experts beside an expert-pruned text model, the text
    // model's theta, and nothing else.
    const Json mtp         = {{"architectures", Json::array({"Qwen4ExpMTP"})},
                              {"rope_theta", 10000000.0},
                              {"num_experts", 512}};
    const TextConfig coder = parse_text_config(pruned);
    require(parse_mtp_config(mtp, coder).num_experts == 512, "the MTP block keeps its experts");
    const auto refuses_mtp = [&](const std::function<void(Json&)>& edit, const std::string& label) {
        Json c = mtp;
        edit(c);
        bool refused = false;
        try {
            (void)parse_mtp_config(c, config);
        } catch (const ninfer::artifact::ArtifactError&) { refused = true; }
        require(refused, "not refused: " + label);
    };
    refuses_mtp([](Json& c) { c["rope_theta"] = 1000000.0; }, "another MTP theta");
    refuses_mtp([](Json& c) { c["num_experts"] = 9; }, "an MTP block with too few experts");
    refuses_mtp([](Json& c) { c["architectures"] = Json::array({"Qwen3_5MTP"}); },
                "another MTP architecture");
    refuses_mtp([](Json& c) { c["hidden"] = 1; }, "an unknown MTP field");
    check_loop();
    return 0;
}

} // namespace

int main() {
    try {
        const int result = run();
        std::cout << "PASS qwen4_exp config\n";
        return result;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
