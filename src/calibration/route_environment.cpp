#include "calibration/route_environment.h"

#include "calibration/route_catalog.h"

#include <cublasLt.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace ninfer::calibration {
namespace {

#include "route_versions.inc"

// Source groups track compiled implementations. Bump the family revision for measurement
// policy changes outside those sources.
// Rate dependencies describe the alternatives within a family, not the entire model.
enum Input : unsigned { Memory = 1, Scalar = 2, Half = 4, Mixed = 8, Integer = 16, Fp8 = 32, Lt = 64 };
struct Family {
    std::string_view name;
    unsigned inputs;
    std::string_view sources;
    int revision = 1;
};
constexpr Family families[] = {
    {"attn_pv_f16", Half | Mixed | Memory, kAttention, 2},
    {"attn_i8_small", Half | Mixed | Memory, kAttention},
    {"attn_pack_gqa", Half | Mixed | Memory, kAttention},
    {"attn_parallel_tiles", Half | Mixed | Memory, kAttention},
    {"attn_prompt_fast", Half | Mixed | Memory, kAttention},
    {"attn_prompt_split", Half | Mixed | Memory, kAttention},
    {"fp8_vector", Scalar | Mixed | Memory, kFp8},
    {"nvfp4_vector", Scalar | Mixed | Memory, kNvfp4},
    {"bf16_projection", Mixed | Memory | Lt, kBf16},
    {"bf16_product", Scalar | Mixed | Memory | Lt, kBf16},
    {"fp8_a8", Fp8 | Memory, kFp8},
    {"fp8_share", Fp8 | Memory, kWaveFp8},
    {"nvfp4_share", Fp8 | Mixed | Memory, kWaveNvfp4},
    {"dexter_int8_product", Integer | Memory, kDexter},
    {"fractional_q4", Integer | Scalar | Memory, kInteger},
    {"gdn_two_stage", Mixed | Scalar | Memory, kGdn},
    {"gguf_grouped_columns", Integer | Scalar | Memory, kGguf},
    {"gguf_matrix", Integer | Memory, kGguf},
    {"gguf_moe_columns", Integer | Scalar | Memory, kGguf},
    {"gguf_moe_matrix", Integer | Memory, kGguf},
    {"gguf_moe_up", Integer | Memory, kGguf},
    {"gguf_moe_vector", Integer | Scalar | Memory, kGguf},
    {"gguf_projection", Integer | Scalar | Memory, kGguf},
    {"gguf_shared_middle", Integer | Scalar | Memory, kGguf},
    {"gguf_vector", Integer | Scalar | Memory, kGguf},
    {"gguf_vector_fused", Integer | Scalar | Memory, kGguf},
    {"hyper_connection", Scalar | Memory, kHyper},
    {"kv_stream", Scalar | Memory, kStream},
    {"mistral5_fast_prefill", Mixed | Fp8 | Memory, kMistral},
    {"moe_dense_rows", Fp8 | Mixed | Memory, kMoe},
    {"moe_route", Scalar | Mixed | Memory, kMoe},
    {"moe_stq_rows", Scalar | Integer | Memory, kMoe},
    {"moe_tcq_rows", Scalar | Integer | Memory, kMoe},
    {"nvfp4_cublas", Mixed | Memory | Lt, kNvfp4},
    {"nvfp4_cublas_int8", Integer | Memory | Lt, kNvfp4},
    {"nvfp4_general_mid", Mixed | Memory, kNvfp4},
    {"nvfp4_general_prefill", Mixed | Memory, kNvfp4},
    {"nvfp4_general_round", Mixed | Memory, kNvfp4},
    {"nvfp4_int8", Integer | Memory, kNvfp4},
    {"q4_linear_add", Integer | Memory, kInteger},
    {"q4_linear_swiglu", Integer | Memory, kInteger},
    {"q4_q5_attn_input", Integer | Memory, kInteger},
    {"q4_q5_gdn_input", Integer | Memory, kInteger},
    {"q5_linear_add", Integer | Memory, kInteger},
    {"q6_head", Integer | Scalar | Memory, kInteger},
    {"q8_ksplit", Integer | Memory, kInteger},
    {"qwen4_sparse_rows", Mixed | Memory, kQwen4},
    {"qwen4_plain_graphs", Scalar, kQwen4},
    {"sparse_moe", Integer | Memory, kMoe},
    {"t2_i8_route", Integer | Memory, kInteger},
    {"t2_i8_small", Integer | Memory, kInteger},
    {"unified", Integer | Fp8 | Mixed | Memory, kUnified},
    {"w4_cublas", Mixed | Integer | Memory | Lt, kNvfp4},
};
} // namespace

RouteStamp RouteEnvironment::stamp(std::string_view key) const {
    const auto name = key.substr(0, key.find('/'));
    const auto* family = std::ranges::find(families, name, &Family::name);
    if (family == std::end(families)) { return {}; }
    const auto found = revisions.find(key);
    std::string candidates;
    if (found != revisions.end()) {
        candidates = found->second;
    } else if (key.starts_with("gguf_vector/idle/")) {
        candidates = "dense-vector-3";
    } else if (key.starts_with("fp8_vector/idle/") || key.starts_with("nvfp4_vector/idle/")) {
        candidates = "a16-decode-1";
    } else if (key.starts_with("bf16_product/idle/")) {
        candidates = "eight-four-warps-1";
    } else if (name == "attn_pv_f16") {
        candidates = "on";
    } else if (name == "nvfp4_general_prefill") {
        candidates = "packed";
    } else if (name == "bf16_projection") {
        candidates = "lt-builtin-vs-gemm-and-top3-zero-workspace";
    } else if (name == "bf16_product") {
        candidates = "gemv16-gemm-17-64";
    } else if (name == "fp8_share" || name == "nvfp4_share") {
        candidates = "exact-width-cold-and-reuse/l2-" + std::to_string(l2_bytes);
    } else if (name == "fp8_a8") {
        candidates = "default-tiled";
    } else {
        return {};
    }
    const unsigned mask = family->inputs;
    RouteStamp result;
    result.revision = (revisions.contains("") ? revisions.at("") : "") + "/" +
                      std::to_string(family->revision) + "/" + std::string(family->sources) +
                      "/" + candidates;
    // Older entries used the instantaneous enforced limit. Do not mix those
    // readings with configured power settings or pool the two report cohorts.
    result.revision += key.find("/idle/") == std::string_view::npos ? "/sweep3" : "/idle2";
    if (mask & Lt) { result.revision += "/" + std::to_string(lt); }
    result.dependencies = mask & (Memory | Scalar | Half | Mixed | Integer | Fp8);
    auto& values = result.rates;
    values.push_back(power_limit);
    if (mask & Memory) { values.push_back(rates.d2d); }
    if (mask & Scalar) { values.push_back(rates.simt); }
    if (mask & Half) { values.push_back(rates.half); }
    if (mask & Mixed) {
        values.push_back(rates.mixed);
        values.push_back(rates.bf16);
        values.push_back(rates.half > 0 ? rates.mixed / rates.half : 0);
    }
    if (mask & Integer) { values.push_back(rates.int8); }
    if (mask & Fp8) { values.push_back(rates.fp8); }
    return result;
}

std::optional<double> RouteEnvironment::distance(std::string_view key, const RouteStamp& old,
                                                 bool* below) const {
    if (below) { *below = false; }
    auto current = stamp(key);
    // Previous manual and startup measurements used the enforced limit.
    // Reuse them only if a known configured limit and all rate checks agree.
    // Change only the sweep marker. In particular keep the cuBLASLt version.
    if (current.revision != old.revision && power_limit > 0) {
        const auto pos = current.revision.rfind("/sweep3");
        if (pos != std::string::npos) { current.revision[pos + 6] = '2'; }
    }
    if (old.revision.empty() || current.revision != old.revision ||
        current.rates.size() != old.rates.size()) { return std::nullopt; }
    double score = 0;
    for (std::size_t i = 0; i < old.rates.size(); ++i) {
        const double a = old.rates[i], b = current.rates[i];
        if (!std::isfinite(a) || !std::isfinite(b) || a < 0 || b < 0) { return std::nullopt; }
        // Zero means unavailable. Two missing readings agree. A transition to or from
        // a known cap must invalidate the measurement even if short bursts still match.
        if (a == b) { continue; }
        const double tolerance = (i == 0 ? 0.12 : 0.25) * std::max(a, b);
        if (std::abs(a - b) > tolerance) {
            if (below && i > 0 && b > 0 && b < a) { *below = true; }
            return std::nullopt;
        }
        score = std::max(score, std::abs(a - b) / tolerance);
    }
    return score;
}

RouteEnvironment route_environment(ops::DeviceTier tier, DeviceRates rates, double power_limit) {
    RouteEnvironment env;
    env.rates = rates;
    env.power_limit = power_limit;
    int device = 0;
    cudaDeviceProp p{};
    if (cudaGetDevice(&device) != cudaSuccess || cudaGetDeviceProperties(&p, device) != cudaSuccess ||
        cudaDriverGetVersion(&env.driver) != cudaSuccess ||
        cudaRuntimeGetVersion(&env.runtime) != cudaSuccess) {
        (void)cudaGetLastError();
        return env;
    }
    constexpr char digits[] = "0123456789abcdef";
    bool valid = false;
    for (unsigned char c : p.uuid.bytes) {
        valid |= c != 0;
        env.uuid += digits[c >> 4];
        env.uuid += digits[c & 15];
    }
    if (!valid) { env.uuid.clear(); }
    env.l2_bytes = p.l2CacheSize;
    env.lt = static_cast<int>(cublasLtGetVersion());
    for (const auto& entry : calibration_route_catalog(tier)) {
        std::uint64_t hash = 14695981039346656037ULL;
        for (const auto& candidate : entry.candidates) {
            for (unsigned char c : candidate) { hash = (hash ^ c) * 1099511628211ULL; }
            hash *= 1099511628211ULL;
        }
        env.revisions[entry.key] = std::to_string(hash);
    }
    // A compatible binary on a newer GPU may run a different set of instructions.
    const std::string prefix = std::to_string(static_cast<int>(tier)) + "/" +
                               std::to_string(rates.image) + "/" + std::to_string(CUDART_VERSION);
    env.revisions[""] = prefix;
    return env;
}
} // namespace ninfer::calibration
