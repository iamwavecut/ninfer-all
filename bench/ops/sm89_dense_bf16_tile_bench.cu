#include "core/arena.h"
#include "core/device_buffer.h"
#include "core/qtype.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "ops/common/device_route.h"
#include "ops/linear/gguf/ggml_bridge.h"



#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
namespace gguf = ninfer::ops::gguf;

struct TypeCase {
    QType qtype;
    gguf::GgmlType type;
    const char* name;
    std::vector<int> half_fields;
};

const TypeCase kCases[] = {
    {QType::GGUF_Q8_0, gguf::GgmlType::Q8_0, "q8_0", {0}},
    {QType::GGUF_Q2_K, gguf::GgmlType::Q2_K, "q2_k", {80, 82}},
    {QType::GGUF_Q3_K, gguf::GgmlType::Q3_K, "q3_k", {108}},
    {QType::GGUF_Q4_K, gguf::GgmlType::Q4_K, "q4_k", {0, 2}},
    {QType::GGUF_Q5_K, gguf::GgmlType::Q5_K, "q5_k", {0, 2}},
    {QType::GGUF_Q6_K, gguf::GgmlType::Q6_K, "q6_k", {208}},
    {QType::GGUF_IQ2_XXS, gguf::GgmlType::IQ2_XXS, "iq2_xxs", {0}},
    {QType::GGUF_IQ2_XS, gguf::GgmlType::IQ2_XS, "iq2_xs", {0}},
    {QType::GGUF_IQ2_S, gguf::GgmlType::IQ2_S, "iq2_s", {0}},
    {QType::GGUF_IQ3_XXS, gguf::GgmlType::IQ3_XXS, "iq3_xxs", {0}},
    {QType::GGUF_IQ3_S, gguf::GgmlType::IQ3_S, "iq3_s", {0}},
    {QType::GGUF_IQ1_S, gguf::GgmlType::IQ1_S, "iq1_s", {0}},
    {QType::GGUF_IQ4_NL, gguf::GgmlType::IQ4_NL, "iq4_nl", {0}},
    {QType::GGUF_IQ4_XS, gguf::GgmlType::IQ4_XS, "iq4_xs", {0}},
    {QType::GGUF_Q4_0, gguf::GgmlType::Q4_0, "q4_0", {0}},
    {QType::GGUF_Q5_0, gguf::GgmlType::Q5_0, "q5_0", {0}},
    {QType::GGUF_Q2_0, gguf::GgmlType::Q2_0, "q2_0", {0}},
    {QType::GGUF_PTQ1_0, gguf::GgmlType::PTQ1_0, "ptq1_0", {26}},
};

// IQ1_M has the routed-expert matrix kernel only, so it is not among the dense cases above.
const TypeCase kIq1m = {QType::GGUF_IQ1_M, gguf::GgmlType::IQ1_M, "iq1_m", {}};
// NVFP4 (four UE4M3 scales, then 32 bytes of E2M1 pairs a 64-value block) runs the async
// comparisons only.
const TypeCase kNvfp4 = {QType::GGUF_NVFP4, gguf::GgmlType::NVFP4, "nvfp4", {}};

void check(cudaError_t status, const char* label) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(label) + ": " + cudaGetErrorString(status));
    }
}

std::uint16_t half_bits(float value) {
    const __half converted = __float2half(value);
    std::uint16_t bits     = 0;
    std::memcpy(&bits, &converted, sizeof(bits));
    return bits;
}

std::vector<std::uint8_t> make_weight(const TypeCase& c, int rows, int k, std::uint32_t seed) {
    const gguf::BlockShape block = gguf::block_shape(c.type);
    const std::size_t count      = std::size_t(rows) * (k / block.elements);
    std::vector<std::uint8_t> bytes(count * block.bytes);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_real_distribution<float> scale(0.002f, 0.02f);
    for (auto& value : bytes) { value = static_cast<std::uint8_t>(byte(rng)); }
    for (std::size_t i = 0; i < count; ++i) {
        std::uint8_t* base = bytes.data() + i * block.bytes;
        for (const int offset : c.half_fields) {
            const std::uint16_t bits = half_bits(scale(rng));
            std::memcpy(base + offset, &bits, sizeof(bits));
        }
        if (c.type == gguf::GgmlType::NVFP4) {
            // Finite UE4M3 scales from 0.125 to 0.234375 (exponent field 4).
            for (int s = 0; s < 4; ++s) {
                base[s] = static_cast<std::uint8_t>(0x20 | (byte(rng) & 0x07));
            }
        }
        if (c.type == gguf::GgmlType::IQ1_M) {
            // The FP16 scale is spread over the top nibbles of the four scale words (bytes 48-55).
            const std::uint16_t bits = half_bits(scale(rng));
            for (int w = 0; w < 4; ++w) {
                std::uint8_t& high = base[48 + 2 * w + 1];
                high = static_cast<std::uint8_t>((high & 0x0f) | (((bits >> (4 * w)) & 0xf) << 4));
            }
        }
    }
    return bytes;
}

void test(const TypeCase& c, int rows, int k, int t, bool automatic) {
    auto block    = gguf::block_shape(c.type);
    const auto rb = std::int64_t(k / block.elements) * block.bytes;
    auto weights  = make_weight(c, rows, k, 20261201);
    DeviceBuffer w(weights.size());
    w.copy_from_host(weights.data(), weights.size());
    std::mt19937 rng(401);
    std::uniform_real_distribution<float> sample(-.25f, .25f);
    std::vector<__nv_bfloat16> input(std::size_t(k) * t);
    for (auto& x : input) x = __float2bfloat16(sample(rng));
    DeviceBuffer x(input.size() * 2);
    x.copy_from_host(input.data(), x.bytes);
    DeviceBuffer act(gguf::matrix_activation_bytes(k, t));
    DeviceBuffer out(std::size_t(rows) * t * 2), partial(std::size_t(rows) * t * 4);

    std::vector<__nv_bfloat16> ref(std::size_t(rows) * t), current(ref.size());
    double rates[5]         = {};
    const char* schedules[] = {"default", "16", "32", "64", "128"};
    for (int arm = 0; arm < (automatic ? 2 : 5); arm++) {
        ninfer::ops::DeviceRouteForce force(std::string("gguf_matrix_tile/") + c.name,
                                            automatic && arm == 1 ? "" : schedules[arm]);
        DeviceBuffer fix(std::max<std::size_t>(gguf::matrix_fixup_bytes(c.type, rows, t), 1));
        auto launch = [&] {
            gguf::quantize_matrix_activation(c.type, static_cast<const __nv_bfloat16*>(x.p), k, t,
                                             nullptr, act.p, nullptr);
            gguf::matrix_product_bf16(c.type, w.p, rb, rows, k, act.p, t,
                                      static_cast<__nv_bfloat16*>(out.p), rows,
                                      static_cast<float*>(partial.p), fix.p, nullptr);
        };
        for (int i = 0; i < 5; i++) launch();
        check(cudaDeviceSynchronize(), "warmup");
        out.copy_to_host(current.data(), out.bytes);
        double e = 0, norm = 0;
        size_t changed = 0;
        if (!arm) ref = current;
        for (size_t i = 0; i < ref.size(); i++) {
            if (!std::isfinite(__bfloat162float(current[i])) ||
                !std::isfinite(__bfloat162float(ref[i])))
                throw std::runtime_error("nonfinite");
            double d = double(__bfloat162float(current[i])) - __bfloat162float(ref[i]);
            e += d * d;
            norm += double(__bfloat162float(ref[i])) * __bfloat162float(ref[i]);
            changed += std::memcmp(&current[i], &ref[i], 2) != 0;
        }
        double rel = std::sqrt(e / std::max(norm, 1e-30));
        if (rel > 0.02) throw std::runtime_error("large route mismatch");
        cudaEvent_t a, b;
        check(cudaEventCreate(&a), "start");
        check(cudaEventCreate(&b), "stop");
        std::vector<float> timings;
        for (int rep = 0; rep < 5; rep++) {
            check(cudaEventRecord(a), "start");
            for (int i = 0; i < 6; i++) launch();
            check(cudaEventRecord(b), "stop");
            check(cudaEventSynchronize(b), "sync");
            float ms;
            check(cudaEventElapsedTime(&ms, a, b), "time");
            timings.push_back(ms / 6);
        }
        std::sort(timings.begin(), timings.end());
        rates[arm] = timings[2] * 1000;
        check(cudaEventDestroy(a), "destroy");
        check(cudaEventDestroy(b), "destroy");
        std::printf("%s rows=%d k=%d T=%d route=%s us=%.3f relL2=%.8g changed=%zu\n", c.name, rows,
                    k, t, arm ? (automatic ? "auto" : schedules[arm]) : "default", rates[arm], rel,
                    changed);
    }
    if (automatic)
        std::printf("AUTO %s %dx%d T=%d speedup=%.3fx\n", c.name, rows, k, t, rates[0] / rates[1]);
    else
        std::printf("RESULT %s %dx%d T=%d J16=%.3fx J32=%.3fx J64=%.3fx J128=%.3fx\n", c.name, rows,
                    k, t, rates[0] / rates[1], rates[0] / rates[2], rates[0] / rates[3],
                    rates[0] / rates[4]);
}
} // namespace

int main(int argc, char** argv) {
    try {
        const char* flag = std::getenv("NINFER_SM89_MMQ_TUNE");
        if (!flag || std::string(flag) != "1")
            throw std::invalid_argument("manual tile sweep requires NINFER_SM89_MMQ_TUNE=1");
        auto profile                        = std::make_shared<ninfer::ops::DeviceRouteProfile>();
        profile->routes["gguf_matrix/q5_k"] = {
            {16, "async"}, {512, ""}, {1024, "async"}, {1536, ""}, {4096, "async"}};
        profile->routes["gguf_matrix/q8_0"] = {{4096, ""}};
        ninfer::ops::install_device_route_profile(profile);
        for (auto c : {kCases[4], kCases[0]}) {
            if (argc > 1 && std::string(argv[1]) != c.name) continue;
            for (int t : {512, 1024, 2048, 4096}) {
                if (c.type == gguf::GgmlType::Q5_K) {
                    for (int rows : {4096, 8192, 12288}) test(c, rows, 2048, t, false);
                } else {
                    test(c, 1024, 2048, t, false);
                    test(c, 2048, 512, t, false);
                    test(c, 2048, 4096, t, false);
                    test(c, 4096, 2048, t, false);
                }
            }
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << std::endl;
        return 1;
    }
}