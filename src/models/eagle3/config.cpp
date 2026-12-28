#include "models/eagle3/config.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>

namespace ninfer::models::eagle3 {
namespace {

using artifact::ArtifactError;
using artifact::Json;

void require(bool condition, const std::string& message) {
    if (!condition) { throw ArtifactError("EAGLE-3 config: " + message); }
}

const Json& field(const Json& config, const char* name) {
    require(config.contains(name), std::string("missing ") + name);
    return config.at(name);
}

std::uint32_t integer(const Json& value, const char* name) {
    const auto n = artifact::require_u64(value, name, true);
    require(n <= std::numeric_limits<std::uint32_t>::max(), std::string(name) + " exceeds u32");
    return static_cast<std::uint32_t>(n);
}

float real(const Json& config, const char* name, bool zero_allowed = false) {
    const Json& stored = field(config, name);
    require(stored.is_number(), std::string(name) + " must be a real value");
    const float value = stored.get<float>();
    require(std::isfinite(value) && (value > 0 || (value == 0 && zero_allowed)),
            std::string(name) + " is out of range");
    return value;
}

std::vector<std::uint32_t> integers(const Json& config, const char* name) {
    const Json& stored = field(config, name);
    require(stored.is_array() && !stored.empty(), std::string(name) + " must be a list");
    std::vector<std::uint32_t> out;
    for (const Json& item : stored) { out.push_back(integer(item, name)); }
    return out;
}

} // namespace

Config parse_config(const Json& value) {
    require(value.is_object(), "expected an object");
    const auto number = [&](const char* name) { return integer(field(value, name), name); };
    Config out;
    out.hidden_size         = number("hidden_size");
    out.intermediate_size   = number("intermediate_size");
    out.num_hidden_layers   = number("num_hidden_layers");
    out.num_attention_heads = number("num_attention_heads");
    out.num_key_value_heads = number("num_key_value_heads");
    out.head_dim            = number("head_dim");
    out.vocab_size          = number("vocab_size");
    out.num_target_layers   = number("num_target_layers");
    out.rms_norm_eps        = real(value, "rms_norm_eps");
    out.rope_theta          = real(value, "rope_theta");
    out.logit_softcap       = real(value, "final_logit_softcapping", true);
    out.target_layer_ids    = integers(value, "target_layer_ids");
    out.layer_windows       = integers(value, "layer_windows");
    require(out.head_dim == 128, "head_dim must be 128");
    require(out.num_attention_heads % out.num_key_value_heads == 0 &&
                out.num_attention_heads / out.num_key_value_heads <= 4,
            "1 to 4 query heads read a KV head");
    require(out.hidden_size % 256 == 0 && out.hidden_size <= 8192,
            "hidden_size must be a multiple of 256 up to 8192");
    require(out.taps() <= 8, "at most eight taps");
    require(out.layer_windows.size() == out.num_hidden_layers, "a window per layer");
    for (const std::uint32_t window : out.layer_windows) {
        require(window <= 1U << 20, "a window of at most 1,048,576 positions");
    }
    for (std::size_t i = 0; i < out.target_layer_ids.size(); ++i) {
        require(out.target_layer_ids[i] < out.num_target_layers &&
                    (i == 0 || out.target_layer_ids[i] > out.target_layer_ids[i - 1]),
                "target_layer_ids must ascend within num_target_layers");
    }
    return out;
}

void check_target(const Config& config, std::uint64_t hidden_size, std::uint64_t vocab_size,
                  std::uint64_t tap_positions, const char* family) {
    const auto differs = [&](const char* what, std::uint64_t own, std::uint64_t target) {
        require(own == target, std::string("the drafter's ") + what + " is " + std::to_string(own) +
                                   ", " + family + "'s " + std::to_string(target));
    };
    differs("hidden width", config.hidden_size, hidden_size);
    differs("number of token rows", config.vocab_size, vocab_size);
    differs("number of tap positions", config.num_target_layers, tap_positions);
}

std::uint32_t layer_capacity(const Config& config, std::uint32_t layer,
                             std::uint32_t max_context) noexcept {
    const std::uint32_t context = (std::max(max_context, 1U) + 127) / 128 * 128;
    return std::min(config.layer_windows[layer], context);
}

} // namespace ninfer::models::eagle3
