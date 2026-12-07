// A wide call's routed experts, by default at DeepSeek-V4.1-Flash's shapes (a [gate; up] parent of
// 2 x 2304 rows over 5120 inputs and a down projection of 5120 rows over 2304, six experts a token;
// Qwen3.8-Flash-Next's are --hidden 2560 --width 640 --top-k 10 --experts 512), on the two routes a
// call can take: the integer matrix kernel (quantize_moe_matrix_activation, moe_matrix_product)
// and the vector kernel in the models' column groups, one to eight columns a pass
// (quantize_vector_activation, moe_vector_product). Each projection is timed alone, its
// activation's quantization included, over random routes of each --tokens count to distinct
// experts (the routes' sort is outside the timing).
// The bytes are the active experts' weights, each read once. The products themselves are checked by
// test_gguf_moe_iq1m (IQ1_M) and the models' tests.
//
// NVFP4's matrix route takes NVFP4 activations on a device that runs the 120a code, as the engine
// does by default (gguf::moe_matrix_fp4); --a4 0 keeps its q8_1 activations.
//
// usage: ninfer_benches ninfer_gguf_moe_matrix_bench [--formats IQ1_M,IQ1_S,IQ2_XXS,IQ2_S|all]
//        [--tokens 64,512,2048] [--experts 384] [--hidden 5120] [--width 2304] [--top-k 6]
//        [--a4 1|0]

#include "core/device_buffer.h"
#include "ops/common/device_route.h"
#include <cmath>
#include <cctype>
#include "ninfer_bench_common.h"
#include "ops/linear/gguf/ggml_bridge.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
namespace gguf = ops::gguf;

struct Shape {
    int hidden = 5120, width = 2304, top_k = 6;
};

struct Format {
    const char* name;
    gguf::GgmlType type;
};

// Every block type with a vector expert route; MXFP4 has no matrix kernel.
constexpr Format kFormats[] = {
    {"Q4_0", gguf::GgmlType::Q4_0},       {"Q5_0", gguf::GgmlType::Q5_0},
    {"Q8_0", gguf::GgmlType::Q8_0},       {"Q2_0", gguf::GgmlType::Q2_0},
    {"Q2_K", gguf::GgmlType::Q2_K},       {"Q3_K", gguf::GgmlType::Q3_K},
    {"Q4_K", gguf::GgmlType::Q4_K},       {"Q5_K", gguf::GgmlType::Q5_K},
    {"Q6_K", gguf::GgmlType::Q6_K},       {"IQ1_S", gguf::GgmlType::IQ1_S},
    {"IQ1_M", gguf::GgmlType::IQ1_M},     {"IQ2_XXS", gguf::GgmlType::IQ2_XXS},
    {"IQ2_XS", gguf::GgmlType::IQ2_XS},   {"IQ2_S", gguf::GgmlType::IQ2_S},
    {"IQ3_XXS", gguf::GgmlType::IQ3_XXS}, {"IQ3_S", gguf::GgmlType::IQ3_S},
    {"IQ4_NL", gguf::GgmlType::IQ4_NL},   {"IQ4_XS", gguf::GgmlType::IQ4_XS},
    {"MXFP4", gguf::GgmlType::MXFP4},     {"NVFP4", gguf::GgmlType::NVFP4},
};

std::vector<std::string> split(const std::string& text) {
    std::vector<std::string> out;
    std::stringstream stream(text);
    for (std::string item; std::getline(stream, item, ',');) {
        if (!item.empty()) { out.push_back(item); }
    }
    return out;
}

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
    }
}

std::uint16_t half_bits(float value) {
    const __half h = __float2half(value);
    std::uint16_t bits;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

// Every expert's rows of random codes, each block's multipliers finite (MXFP4's E8M0 byte and
// NVFP4's four UE4M3 bytes near one, IQ1_M's binary16 spread over the top nibbles of its four scale
// words, the others' binary16 in the block's first two bytes), then zeros.
DeviceBuffer random_bank(gguf::GgmlType type, int experts, int rows, int k, std::mt19937& rng) {
    const auto shape            = gguf::block_shape(type);
    const std::size_t row_bytes = std::size_t(k / shape.elements) * shape.bytes;
    std::vector<std::uint8_t> host(std::size_t(rows) * row_bytes);
    DeviceBuffer bank(host.size() * std::size_t(experts) + 4096);
    bank.fill(0);
    std::uniform_real_distribution<float> scale(0.002f, 0.02f);
    for (int e = 0; e < experts; ++e) {
        for (std::size_t i = 0; i + 4 <= host.size(); i += 4) {
            const std::uint32_t word = rng();
            std::memcpy(host.data() + i, &word, 4);
        }
        for (std::size_t at = 0; at < host.size(); at += std::size_t(shape.bytes)) {
            if (type == gguf::GgmlType::MXFP4) {
                host[at] = static_cast<std::uint8_t>(120 + rng() % 8);
                continue;
            }
            if (type == gguf::GgmlType::NVFP4) {
                for (int j = 0; j < 4; ++j) {
                    host[at + std::size_t(j)] = static_cast<std::uint8_t>(0x30 + rng() % 9);
                }
                continue;
            }
            const std::uint16_t d = half_bits(scale(rng));
            if (type != gguf::GgmlType::IQ1_M) {
                std::memcpy(&host[at], &d, 2);
                continue;
            }
            for (int j = 0; j < 4; ++j) {
                std::uint16_t w = 0;
                std::memcpy(&w, &host[at + 48 + 2 * j], 2);
                w = static_cast<std::uint16_t>((w & 0x0FFF) | (((d >> (4 * j)) & 0xF) << 12));
                std::memcpy(&host[at + 48 + 2 * j], &w, 2);
            }
        }
        bank.copy_from_host(host.data(), host.size(), std::size_t(e) * host.size());
    }
    return bank;
}

struct Projection {
    const char* name;
    int rows, k, column_group;
};

void run(const Format& format, const Shape& shape_of, int experts, int tokens, bool a4, bool skew,
         bool automatic, bool profile, std::mt19937& rng) {
    const int top_k      = shape_of.top_k;
    const int pairs      = tokens * top_k;
    const int max_active = std::min(pairs, experts);
    std::vector<std::int32_t> ids(static_cast<std::size_t>(pairs));
    std::vector<int> order(static_cast<std::size_t>(experts));
    std::vector<char> active(std::size_t(experts), 0);
    for (int t = 0; t < tokens; ++t) {
        std::iota(order.begin(), order.end(), 0);
        std::shuffle(order.begin(), order.end(), rng);
        if (skew && t % 2 == 0)
            std::stable_partition(order.begin(), order.end(),
                                  [&](int e) { return e < experts / 4; });
        for (int j = 0; j < top_k; ++j) {
            ids[std::size_t(t) * top_k + std::size_t(j)] = order[std::size_t(j)];
            active[std::size_t(order[std::size_t(j)])]   = 1;
        }
    }
    const int active_experts = int(std::count(active.begin(), active.end(), char(1)));
    DeviceBuffer d_ids(ids.size() * 4), routing_space(gguf::moe_routing_bytes(experts, pairs));
    d_ids.copy_from_host(ids.data(), ids.size() * 4);
    const auto routing = gguf::moe_sort_routes(static_cast<const std::int32_t*>(d_ids.p), pairs,
                                               experts, routing_space.p, nullptr);
    for (const Projection& proj : {Projection{"gate_up", shape_of.width, shape_of.hidden, top_k},
                                   Projection{"down", shape_of.hidden, shape_of.width, 1}}) {
        const bool matrix_route =
            gguf::moe_matrix_supported(format.type, proj.rows, proj.k, true, a4);
        const auto shape             = gguf::block_shape(format.type);
        const std::int64_t row_bytes = std::int64_t(proj.k / shape.elements) * shape.bytes;
        DeviceBuffer bank            = random_bank(format.type, experts, proj.rows, proj.k, rng);
        std::vector<const void*> table(static_cast<std::size_t>(experts));
        for (int e = 0; e < experts; ++e) {
            table[std::size_t(e)] = static_cast<const std::uint8_t*>(bank.p) +
                                    std::size_t(e) * std::size_t(proj.rows) * row_bytes;
        }
        DeviceBuffer d_table(table.size() * sizeof(void*));
        d_table.copy_from_host(table.data(), table.size() * sizeof(void*));
        const gguf::MoeTable moe{
            static_cast<const void* const*>(d_table.p), row_bytes, proj.rows, proj.k, false, a4};
        const gguf::MoeMatrixActivation plan = gguf::moe_matrix_activation(format.type, proj.k, a4);
        const int columns                    = pairs / proj.column_group;
        DeviceBuffer x = bench::make_bf16(std::size_t(columns) * proj.k, 0x1234567u);
        DeviceBuffer matrix_act(gguf::moe_matrix_activation_bytes(proj.k, pairs)),
            vector_act(gguf::vector_activation_bytes(proj.k, columns)),
            out(std::size_t(pairs) * proj.rows * 4);
        const auto* xb     = static_cast<const __nv_bfloat16*>(x.p);
        const double bytes = double(active_experts) * double(proj.rows) * double(row_bytes);
        if (!matrix_route) throw std::runtime_error("matrix unavailable");
        std::string name = format.name;
        std::transform(name.begin(), name.end(), name.begin(),
                       [](unsigned char ch) { return char(std::tolower(ch)); });
        const std::string key = "gguf_moe_tile/" + name;
        if (profile) {
            auto routes = std::make_shared<ops::DeviceRouteProfile>();
            // Mirror the built-in RTX 4090 loader choices for the tested formats.
            if (name == "iq4_xs" || name == "nvfp4")
                routes->routes["gguf_moe_matrix/" + name] = {{1024, "async"}};
            if (name == "q8_0")
                routes->routes["gguf_moe_matrix/" + name] = {{64, "async"}, {1024, ""}};
            ops::install_device_route_profile(routes);
        }
        std::vector<float> ref(std::size_t(pairs) * proj.rows), current(ref.size());
        const char* variants[] = {"default", "16", "32", "64", "128"};
        double us[5]{};
        for (int arm = 0; arm < (automatic ? 2 : 5); ++arm) {
            ops::DeviceRouteForce force(key, automatic && arm == 1 ? "" : variants[arm]);
            auto launch = [&](cudaStream_t stream) {
                gguf::quantize_moe_matrix_activation(plan, xb, routing, pairs, proj.column_group,
                                                     matrix_act.p, stream);
                gguf::moe_matrix_product(format.type, moe, routing, max_active, pairs, true,
                                         matrix_act.p, static_cast<float*>(out.p), stream);
            };
            launch(nullptr);
            check(cudaDeviceSynchronize(), "matrix product");
            out.copy_to_host(current.data(), out.bytes);
            if (arm == 0) ref = current;
            double error = 0, norm = 0;
            for (size_t i = 0; i < ref.size(); ++i) {
                if (!std::isfinite(current[i]) || !std::isfinite(ref[i]))
                    throw std::runtime_error("nonfinite");
                double d = double(current[i]) - ref[i];
                error += d * d;
                norm += double(ref[i]) * ref[i];
            }
            double rel = std::sqrt(error / std::max(norm, 1e-30));
            if (rel > 1e-5) throw std::runtime_error("tile output mismatch");
            auto result = bench::bench_loop(launch, bytes, 3, 20, 60);
            us[arm]     = result.median_us;
            std::printf("CASE %s %s T=%d rows=%d K=%d tile=%s us=%.3f rel=%.9g\n", format.name,
                        proj.name, tokens, proj.rows, proj.k,
                        automatic && arm == 1 ? "auto" : variants[arm], us[arm], rel);
        }
        if (automatic)
            std::printf("AUTO %s %s T=%d speedup=%.3fx\n", format.name, proj.name, tokens,
                        us[0] / us[1]);
        else
            std::printf("RESULT %s %s T=%d J16=%.3fx J32=%.3fx J64=%.3fx J128=%.3fx\n", format.name,
                        proj.name, tokens, us[0] / us[1], us[0] / us[2], us[0] / us[3],
                        us[0] / us[4]);
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::vector<std::string> formats{"IQ3_S", "IQ4_XS", "Q8_0", "NVFP4"};
        std::vector<int> tokens{64, 512, 2048};
        int experts    = 384;
        bool a4        = false;
        bool skew      = false;
        bool automatic = false;
        bool profile   = false;
        Shape shape;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            const auto value      = [&]() -> std::string {
                if (i + 1 >= argc) { throw std::invalid_argument(arg + " needs a value"); }
                return argv[++i];
            };
            if (arg == "--formats") {
                formats = split(value());
                if (formats.size() == 1 && formats[0] == "all") {
                    formats.clear();
                    for (const Format& f : kFormats) { formats.emplace_back(f.name); }
                }
            } else if (arg == "--tokens") {
                tokens.clear();
                for (const auto& t : split(value())) { tokens.push_back(std::stoi(t)); }
            } else if (arg == "--experts") {
                experts = std::stoi(value());
            } else if (arg == "--hidden") {
                shape.hidden = std::stoi(value());
            } else if (arg == "--width") {
                shape.width = std::stoi(value());
            } else if (arg == "--top-k") {
                shape.top_k = std::stoi(value());
            } else if (arg == "--profile") {
                profile = std::stoi(value()) != 0;
            } else if (arg == "--auto") {
                automatic = std::stoi(value()) != 0;
            } else if (arg == "--skew") {
                skew = std::stoi(value()) != 0;
            } else if (arg == "--a4") {
                a4 = std::stoi(value()) != 0;
            } else {
                throw std::invalid_argument("unknown argument " + arg);
            }
        }
        const char* flag = std::getenv("NINFER_SM89_MOE_TUNE");
        if (!automatic && (!flag || std::string(flag) != "1"))
            throw std::invalid_argument("manual tile sweep requires NINFER_SM89_MOE_TUNE=1");
        if (shape.top_k < 1 || experts < shape.top_k || shape.hidden < 1 || shape.width < 1) {
            throw std::invalid_argument("--top-k, --hidden and --width must be positive and "
                                        "--experts at least --top-k");
        }
        std::mt19937 rng(20261104);
        for (const auto& name : formats) {
            const Format* format = nullptr;
            for (const Format& f : kFormats) {
                if (name == f.name) { format = &f; }
            }
            if (format == nullptr) { throw std::invalid_argument("unknown format " + name); }
            for (const int t : tokens) {
                run(*format, shape, experts, t, a4, skew, automatic, profile, rng);
            }
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ninfer_gguf_moe_matrix_bench: %s\n", e.what());
        return 1;
    }
}
