#include "model_limits.h"
#include "artifact/framing.h"
#include "artifact/package.h"
#include "product/tensor_split_options.h"
#include <algorithm>
#include <charconv>
#include <fstream>

namespace desktop {
namespace {
uint64_t number(const string& s) {
    uint64_t n{};
    auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), n);
    return ec == std::errc{} && end == s.data() + s.size() ? n : 0;
}

uint64_t dimension(const Json& config, const char* field) {
    auto n = config.find(field);
    return n != config.end() && n->is_number_unsigned() && *n <= UINT32_MAX ? n->get<uint32_t>()
                                                                            : 0;
}

bool scaled(const string& value) {
    float factor{};
    auto [end, ec] = std::from_chars(value.data(), value.data() + value.size(), factor);
    return ec == std::errc{} && end == value.data() + value.size() && factor > 1;
}

ModelInfo describe(const ninfer::artifact::Directory& dir) {
    ModelInfo out;
    for (auto& [key, component] : dir.components) {
        out.components.insert(key);
        if (auto size = dimension(component.config, "block_size")) out.blocks[key] = size;
    }
    if (dir.components.size() == 1) {
        auto& [key, component] = *dir.components.begin();
        if (key == "dspine" || key == "dmtp") {
            out.draftKind = key;
            out.width     = dimension(component.config, "hidden_size");
            out.vocab     = dimension(component.config, "vocab_size");
            out.layers    = dimension(component.config, "num_target_layers");
            const auto& c = component.config;
            if (key == "dmtp") {
                // The Qwen4-35B-A3B head uses five fixed taps and an eight-token block.
                out.wrongDraft =
                    c.value("architectures", Json{}) != Json::array({"Qwen4DmtpDraftModel"}) ||
                    c.value("target", Json{}) != "Qwen4-35B-A3B" ||
                    c.value("target_layer_ids", Json{}) != Json::array({0, 10, 20, 30, 39}) ||
                    dimension(c, "max_position_embeddings") != 262144 ||
                    dimension(c, "mask_token_id") != 248280 || dimension(c, "block_size") != 8;
            } else {
                auto block = dimension(c, "block_size");
                out.wrongDraft =
                    c.value("architectures", Json{}) != Json::array({"DSpineDraftModel"}) ||
                    c.value("model_type", Json{}) != "qwen3" || block < 2 || block > 16;
            }
            return out;
        }
    }
    // All models identify the architecture in the text component. Family labels in the
    // catalog group different architectures and are not a launch contract.
    const auto text = dir.components.find("text");
    if (text == dir.components.end()) {
        if (dir.components.size() == 1) {
            const auto& id = dir.components.begin()->first;
            if (id == "loop" || id == "ngram" || id == "engram") out.draftKind = id;
        }
        return out;
    }
    const auto& config = text->second.config;
    const auto entries = config.find("architectures");
    if (entries == config.end() || !entries->is_array() || entries->size() != 1 ||
        !entries->front().is_string())
        return {};
    if (entries->front() == "DexterPolicy") {
        out.actionModel = true;
        return out;
    }
    using M = ModelInfo;
    static const std::map<string, std::pair<M::Family, string>> names{
        {"Qwen3_5ForCausalLM", {M::Qwen, "Qwen3.5"}},
        {"Qwen3_5MoeForCausalLM", {M::QwenMoe, "Qwen3.5 MoE"}},
        {"Qwen4ExpForCausalLM", {M::FlashNext, "Qwen4Exp"}},
        {"Qwen4ForCausalLM", {M::Qwen4, "Qwen4"}},
        {"Gemma4ForCausalLM", {M::Gemma, "Gemma 4"}},
        {"FlintForCausalLM", {M::Flint, "Flint"}},
        {"DeepseekV41ForCausalLM", {M::DeepSeek, "DeepSeek V4.1"}},
        {"Inkling2ForCausalLM", {M::Inkling, "Inkling 2"}},
        {"HYV4FlashForCausalLM", {M::Hy4, "Hy4-Flash"}},
        {"Mistral5ForCausalLM", {M::Mistral, "Mistral 5"}},
        {"MuseGlimmerForCausalLM", {M::Muse, "Muse Glimmer"}}};
    auto it = names.find(entries->front().get<string>());
    if (it == names.end()) return {};
    out.family = it->second.first;
    out.name   = it->second.second;
    out.native = out.family == M::Mistral ? 1048576 : dimension(config, "max_position_embeddings");
    out.width  = dimension(config, "hidden_size");
    out.vocab  = dimension(config, "vocab_size");
    out.layers = dimension(config, "num_hidden_layers");
    out.experts = dimension(config, "num_experts");
    out.latent = out.family == M::FlashNext && config.contains("latent_moe");
    if (out.latent) out.name = "Edge0";
    if (out.family == M::Inkling) {
        // Inkling's drafter targets visits. Qwen3.5 adapters still target stored layers.
        auto loop = config.find("loop");
        if (loop != config.end()) {
            auto passes = dimension(*loop, "num_passes");
            auto start = dimension(*loop, "core_start"), end = dimension(*loop, "core_end");
            if (passes > 1 && start < end && end <= out.layers)
                out.layers += (passes - 1) * (end - start);
        }
    }
    out.dmtp = out.family == M::FlashNext && !out.latent && out.components.contains("mtp") &&
               out.width == 2048 && out.layers == 40 && out.vocab == 248320 &&
               dimension(config, "hc_count") == 4 && out.experts == 256 &&
               dimension(config, "moe_intermediate_size") == 512 &&
               !out.components.contains("loop");
    return out;
}
} // namespace

ModelProbe::Result ModelProbe::inspect(const string& file, const Result& cached) {
    using namespace ninfer::artifact;
    Result result;
    result.file = file;
    if (file.empty()) return result;
    try {
        auto source = path(file);
        std::error_code ec;
        if (!fs::is_regular_file(source, ec)) return result;
        result.bytes = fs::file_size(source, ec);
        if (ec || result.bytes < kHeaderBytes) return result;
        result.modified = fs::last_write_time(source, ec);
        if (ec) return result;
        std::ifstream input(source, std::ios::binary);
        result.header.resize(kHeaderBytes);
        if (!input.read(result.header.data(), kHeaderBytes)) return result;
        auto raw = reinterpret_cast<const std::byte*>(result.header.data());
        if (!std::equal(kEntryMagic.begin(), kEntryMagic.end() - 1, raw) ||
            (raw[7] != std::byte{3} && raw[7] != std::byte{4}))
            return result;
        if (file == cached.file && result.bytes == cached.bytes &&
            result.modified == cached.modified && result.header == cached.header)
            return cached;
        const auto size = read_u64_le(raw + 8);
        // Keep speculative UI inspection bounded. An unfamiliar or oversized directory is
        // left to the installed server, as are hub references and router presets.
        if (!size || size > result.bytes - kHeaderBytes || size > (64ULL << 20)) return result;
        string data(size, '\0');
        if (!input.read(data.data(), size)) return result;
        auto filename = utf8(source.filename());
        auto decode   = [&](DirectoryRole role) {
            return raw[7] == std::byte{4}
                       ? parse_package(data, filename, role)
                       : parse_directory(parse_json(data, "artifact directory"), filename, role);
        };
        Directory dir;
        try {
            dir = decode(DirectoryRole::Artifact);
        } catch (const ArtifactError&) {
            // A standalone loop adapter declares its target in a different file.
            dir = decode(DirectoryRole::Overlay);
        }
        if (result.bytes == checked_add(align_up(kHeaderBytes + size, kPayloadAlignment, "offset"),
                                        dir.files.front().payload_bytes, "file size"))
            result.info = describe(dir);
    } catch (const std::exception&) {
        // Do not block a newer server on a directory our embedded parser does not understand.
        // Cache that outcome until the file changes too.
    }
    return result;
}

ModelProbe::Pair ModelProbe::read(const Selection& files, const Pair& cached) {
    return {inspect(files.base, cached.base), inspect(files.draft, cached.draft)};
}

ModelInfo ModelProbe::Pair::combined() const {
    auto result       = base.info;
    const auto& other = draft.info;
    if (result.known() && !draft.file.empty() && (other.known() || !other.draftKind.empty())) {
        result.draftKind  = other.known() ? "text" : other.draftKind;
        result.wrongDraft = other.wrongDraft;
        const auto differ = [](uint64_t a, uint64_t b) { return a && b && a != b; };
        if (other.draftKind == "dspine") {
            result.wrongDraft = result.wrongDraft || differ(result.width, other.width) ||
                                differ(result.vocab, other.vocab) ||
                                differ(result.layers, other.layers);
            if (other.blocks.contains("dspine"))
                result.blocks["dspine"] = other.blocks.at("dspine");
        }
    }
    return result;
}

const ModelInfo& ModelProbe::current(const Profile& profile) const {
    static const ModelInfo unknown;
    if (profile.model != last.base.file) return unknown;
    auto draft = profile.values.find("draft-model");
    if (draft == profile.values.end() ? !last.draft.file.empty() : draft->second != last.draft.file)
        return unknown;
    return summary;
}

bool ModelProbe::poll(const Profile& profile, uint64_t now) {
    const Selection files(profile);
    if (requested != files) {
        requested = files;
        next      = 0;
    }
    bool changed = false;
    if (pending.valid()) {
        if (pending.wait_for(std::chrono::milliseconds(0)) != std::future_status::ready)
            return false;
        auto pair = pending.get();
        if (pair.matches(files)) {
            auto info = pair.combined();
            changed   = !last.matches(files) || info != summary;
            summary   = std::move(info);
            last      = std::move(pair);
        }
    }
    if (!files.base.empty() && now >= next) {
        next    = now + 3000;
        pending = std::async(std::launch::async, &ModelProbe::read, files, last);
    }
    return changed;
}

void ModelProbe::check(const Profile& profile) {
    if (profile.model.empty()) return;
    auto active = read(Selection(profile), last).combined();
    for (const auto& issue : active.issues(profile))
        if (!issue.warning) throw ModelConflict(issue);
}

string ModelInfo::baseline(const Option& option, const Args& args) const {
    // Only show a concrete default when the inputs that determine it are known.
    // In particular, --max-concurrency auto is resolved by the server.
    const auto& key = option.name;
    if (key == "max-pending-requests" || key == "prefill-stall-budget-ms" ||
        key == "device-state-slots" || key == "max-private-continuations" ||
        key == "max-shared-prefixes" || key == "kv-lease-growth") {
        auto count = number(get(args, "max-concurrency", "1"));
        if (!count || count > 64) return {};
        if (key == "max-pending-requests") return std::to_string(std::max<uint64_t>(16, count));
        if (key == "prefill-stall-budget-ms") return count > 8 ? "round" : "0";
        if (key == "kv-lease-growth")
            return count > 8 && get(args, "prefix-reuse") != "off" ? "on" : "off";
        if (get(args, "prefix-reuse") == "off" || args.contains("graft")) return {};
        if (key == "device-state-slots") return std::to_string(std::min<uint64_t>(8, count));
        if (key == "max-private-continuations") return std::to_string(2 * count);
        return std::to_string(std::max<uint64_t>(7, count));
    }
    if (key == "max-long-anchors-per-continuation" && get(args, "prefix-reuse") != "off")
        return "4";
    if (key == "cache-taps-per-request") {
        auto host = get(args, "host-cache-mib", "auto");
        return host == "auto" || number(host) ? "8" : "2";
    }
    if (key == "cache-tap-ladder" || key == "cache-tap-min-gap") {
        auto chunk = number(get(args, "prefill-chunk", "1024"));
        if (key == "cache-tap-ladder") return std::to_string(std::max<uint64_t>(4096, 2 * chunk));
        return std::to_string(std::max<uint64_t>(1024, chunk));
    }
    if (key == "ngram-ram-mib") {
        auto mode = get(args, "ngram-residency", "disk");
        if (mode == "disk") return "0";
        if (mode == "ram-hot") return "4096";
    }
    if (option.name == "draft-tokens") {
        const auto spec = get(args, "spec");
        if (spec == "dmtp" || spec == "dspine") return "7";
        if (known() && accepts("spec", spec) &&
            ((spec == "dspark" && family != Gemma) || spec == "dfly2" || spec == "eagle3" ||
             (spec == "dflash2" && (family == Inkling || family == Muse))))
            return std::to_string(ceiling(option.name, args));
        return {};
    }
    if (option.name == "kv-dtype") {
        if (family == Mistral) return "fp8";
        if (family == Inkling) return "mxfp8";
    }
    return option.base;
}

// Options accepted by the family cores, intersected with the components in this file.
// Missing options retain the server's automatic selection. An external drafter is a
// separate file, not a component named "dspine" or "dmtp" in the base.
bool ModelInfo::accepts(const string& key, const string& value) const {
    if (!known()) return true;
    if (key == "max-concurrency") return value != "auto" || qwen35();
    if (key == "tensor-split" && !value.empty() && family != DeepSeek) {
        try {
            return ninfer::product::parse_tensor_split(value).front() > 0;
        } catch (const std::invalid_argument&) {
            // Syntax errors belong to the option editor and apply to every family.
            return true;
        }
    }
    if (key == "lookup-draft-tokens" && qwen35()) return value == "0";
    if (key == "vision") return value != "on" || (family != Flint && components.contains("vision"));
    if (key == "vision-residency") return value != "cpu" || qwen35() || family == Gemma;
    if (key == "expert-residency" && (family == Qwen4 || family == Qwen)) return value == "device";
    if (key == "kv-dtype") {
        if (family == DeepSeek) return value == "bf16";
        if (family == Hy4) return value == "bf16" || value == "fp16";
        if (value == "fp16") return !qwen35();
        if (value == "mxfp8")
            return family == Inkling || family == Mistral || family == Flint || family == Muse;
        if (value == "bf16p") return family != Inkling && family != Flint && family != Muse;
    }
    if (key == "spec" && value != "none") {
        if (qwen35() && vocab && vocab != 248320 &&
            (value == "dspine" || value == "dflash" || value == "dflash2"))
            return false;
        if (value == "dspine") return family != Mistral && family != Hy4 && family != Muse;
        if (value == "dmtp") return dmtp;
        if (!components.contains(value)) return false;
        if (value == "mtp") return qwen35() || qwen4() || family == Gemma || family == Mistral;
        if (value == "dflash") return qwen35() || family == Gemma;
        if (value == "dflash2") return qwen35() || qwen4() || family == Inkling || family == Muse;
        if (value == "dspark") return family == Gemma || family == DeepSeek || family == Inkling;
        if (value == "eagle3") return family == Inkling;
        if (value == "dfly2") return family == Hy4;
    }
    if (key == "loop-adapter" || key == "loop-passes")
        return family == Qwen || (family == FlashNext && !latent) || family == DeepSeek;
    if ((key == "loop-halt-threshold" && value != "auto") ||
        (key == "loop-early-exit" && value == "on") || (key == "loop-scope" && value != "all"))
        return family == DeepSeek;
    if (key == "loop-kv" && value != "per-pass") return family == Inkling;
    if (key == "loop-cd-mode" && value != "hidden") return family == Inkling;
    if (key == "lora" || key == "lora-scaled") {
        if (family == Qwen4 || (family == FlashNext && experts && experts != 256)) return false;
        if (family == Muse && components.contains("ablation")) return false;
        return family != Flint && family != Hy4 && family != Gemma;
    }
    if (key == "control-vector" || key == "control-vector-scaled" || key == "graft" ||
        (key == "prefill-stall-budget-ms" && number(value)) ||
        (key == "kv-recall" && number(value)) || (key == "kv-host-mib" && value != "0"))
        return qwen35();
    if (key == "kv-page-budget" && number(value)) return !qwen35();
    if (key == "vision-adaptive-video" && value == "on") return qwen4();
    if (key == "embedding-residency" && value == "host")
        return qwen35() || qwen4() || family == Mistral || family == Muse || family == Hy4;
    if ((key == "rope-yarn" && value == "on") || key == "rope-yarn-factor" ||
        key == "rope-scaling-factor") {
        if (key != "rope-yarn" && !scaled(value)) return true;
        return qwen35() || (key != "rope-scaling-factor" && (qwen4() || family == Gemma));
    }
    return true;
}

uint64_t ModelInfo::ceiling(const string& key, const Args& args) const {
    if (!known()) return 0;
    if (key == "lookup-draft-tokens") {
        if (qwen4()) return 63;
        if (family == Mistral) return 14;
        if (!qwen35() && family != Muse) return 7;
    }
    const auto spec = get(args, "spec");
    if (key == "draft-tokens") {
        if (spec == "dmtp") return 7;
        if (family == Mistral) return 3;
        uint64_t maximum = (family == Gemma || family == Flint || family == Inkling ||
                            family == DeepSeek || family == Hy4 || (qwen4() && spec == "dflash2"))
                               ? 7
                               : 15;
        if (auto block = blocks.find(spec); block != blocks.end()) {
            const auto width = block->second;
            if (family == DeepSeek && spec == "dspark")
                maximum = std::min(maximum, width);
            else if (width > 1 && (spec == "dspine" || spec == "dfly2" ||
                                   (spec == "dspark" && family == Inkling) ||
                                   (spec == "dflash2" && (family == Inkling || family == Muse))))
                maximum = std::min(maximum, width - 1);
        }
        return maximum;
    }
    if (key == "max-context") {
        if (family == Mistral) return 1048576;
        uint64_t cap = 0;
        if ((qwen35() || qwen4() || family == Gemma) && get(args, "rope-yarn") == "on" &&
            !scaled(get(args, "rope-yarn-factor")) && !scaled(get(args, "rope-scaling-factor")))
            cap = 4 * native;
        if (spec == "dmtp" && qwen4() && (!cap || cap > 262144)) cap = 262144;
        return cap;
    }
    return 0;
}

std::vector<ModelIssue> ModelInfo::issues(const Profile& profile) const {
    std::vector<ModelIssue> out;
    if (!known()) {
        if (actionModel && profile.values.contains("memory-plan"))
            out.push_back({"memory-plan", "Для Dexter расчёт памяти недоступен."});
        if (!draftKind.empty() && components.contains(draftKind))
            out.push_back({"model", "Выберите основную модель"});
        return out;
    }
    const auto& args = profile.values;
    if (!draftKind.empty() && (draftKind != get(args, "spec") || wrongDraft))
        out.push_back({"draft-model", "Драфтер не подходит к этой модели."});
    auto vision = profile.vision();
    if (!vision.enabledBy.empty() && !accepts("vision", "on"))
        out.push_back({vision.enabledBy, "В этой модели нет модуля обработки изображений."});
    else if (!vision.enabledBy.empty() && get(args, "spec") == "dmtp")
        out.push_back({vision.enabledBy, "DMTP и Vision несовместимы"});
    else if (!vision.cpuBy.empty() && !accepts("vision-residency", "cpu"))
        out.push_back({vision.cpuBy, "Параметр несовместим с моделью."});
    for (auto& [key, value] : args) {
        if (key == "vision" || key == "vision-residency") continue;
        if (qwen35() && (components.contains("loop") || args.contains("loop-adapter")) &&
            (key == "lora" || key == "lora-scaled" || key == "control-vector" ||
             key == "control-vector-scaled" || key == "graft")) {
            out.push_back({key, "В этой модели Loop несовместим с LoRA, векторами и Graft."});
        } else if (family == Muse && components.contains("ablation") &&
                   (key == "lora" || key == "lora-scaled")) {
            out.push_back(
                {key, "В модель уже встроена правка. Для LoRA выберите исходную модель."});
        } else if (!accepts(key, value) || (key == "embedding-residency" && value == "host" &&
                                            get(args, "spec") == "dmtp")) {
            const char* text = key == "max-concurrency" ? "Укажите число запросов вручную."
                               : key == "spec"   ? "Выберите доступный способ черновой генерации."
                               : key == "kv-dtype" ? "Выберите доступный формат KV."
                                                   : "Параметр несовместим с моделью.";
            out.push_back({key, text});
        } else if (key == "draft-tokens" && get(args, "spec") == "dmtp" && number(value) < 2)
            out.push_back({key, "Минимум для модели", 2});
        else if (auto limit = ceiling(key, args); limit && number(value) > limit)
            out.push_back({key, "Максимум", limit});
    }
    const auto spec = get(args, "spec");
    if (!args.contains("draft-tokens") && accepts("spec", spec) &&
        (spec == "mtp" || spec == "dflash" || (spec == "dspark" && family == Gemma) ||
         (spec == "dflash2" && (qwen35() || qwen4()))))
        out.push_back({"draft-tokens", "Обязательно"});
    // The launcher adds seven drafts to an explicit DSpine pair without a width.
    if (spec == "dspine" && args.contains("draft-model") && !args.contains("draft-tokens")) {
        const auto maximum = ceiling("draft-tokens", args);
        if (maximum < 7) out.push_back({"draft-tokens", "Максимум", maximum});
    }
    // A training window describes the checkpoint, not a memory estimate. The server
    // warns rather than rejecting longer contexts in these cases.
    if (native && number(get(args, "max-context", "8192")) > native &&
        !ceiling("max-context", args) && !scaled(get(args, "rope-yarn-factor")) &&
        !scaled(get(args, "rope-scaling-factor")))
        out.push_back({"max-context", "Обучена на контексте до", native, true});
    auto chunk = number(get(args, "prefill-chunk"));
    if (chunk) {
        if ((family == DeepSeek || family == Muse) && chunk > 4096)
            out.push_back({"prefill-chunk", "Сервер уменьшит блок до", 4096, true});
        else if (family == Muse && chunk < 512)
            out.push_back({"prefill-chunk", "Минимум для модели", 512, true});
        else if ((family == Gemma || family == Flint || family == Inkling || family == Hy4) &&
                 chunk != 2048)
            out.push_back({"prefill-chunk", "Сервер сам выбирает блок до", 2048, true});
    }
    return out;
}
} // namespace desktop
