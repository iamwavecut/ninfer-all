#include "core/device.h"
#include "core/device_buffer.h"
#include "core/work_observer.h"
#include "cuda_availability.h"
#include "ops/common/device_route_scope.h"
#include "ops/common/device_tier.h"
#include "ops/linear/bf16/bf16_shapes.h"
#include "ops/linear/fp8/fp8_dispatch.h"
#include "ops/linear/gguf/ggml_bridge.h"
#include "ops/linear/nvfp4/nvfp4_dispatch.h"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
using namespace ninfer;

struct Force final : WorkObserver {
    int arm = 0;
    unsigned calls = 0;
    WorkShape seen{};

    int select(WorkShape shape, unsigned count) noexcept override {
        seen = shape;
        calls += count;
        return arm;
    }
};

// Rows are alternately +1 and -1, columns alternately +x and -x.
// Every product and partial sum is exact. GGUF quantizes 127 to 127
// with unit scale. The sentinel also checks the output column padding.
void check_product(DeviceContext& device, Force& force, int format, int k, int width, bool fp32) {
    namespace gg = ops::gguf;
    const bool q8 = format == int(gg::GgmlType::Q8_0);
    const bool bf16 = format == WorkShape::bf16;
    const bool fp8 = format == WorkShape::fp8;
    const int n = q8 || bf16 ? 257 : 256;
    const int stride = q8 ? 288 : n;
    const int pitch = q8 ? 34 * (k / 32) : bf16 ? k * 2 : fp8 ? k : k / 2;
    std::vector<std::uint8_t> data(n * pitch);
    for (int r = 0; r < n; ++r) {
        auto* row = data.data() + r * pitch;
        const auto sign = (r % 2) * 0x80;
        if (q8) {
            for (int i = 0; i < pitch; i += 34) {
                row[i] = 0;
                row[i + 1] = 0x3c; // FP16 1
                std::fill_n(row + i + 2, 32, r % 2 ? 0xff : 1);
            }
        } else if (bf16) {
            for (int i = 0; i < pitch; i += 2) {
                row[i] = 0x80;
                row[i + 1] = 0x3f | sign;
            }
        } else {
            // E4M3 1 or two E2M1 ones per byte.
            std::fill_n(row, pitch, fp8 ? (0x38 | sign) : (sign ? 0xaa : 0x22));
        }
    }
    std::vector<std::uint16_t> ones(n, 0x3f80);
    std::vector<std::uint16_t> input(k * width);
    for (int c = 0; c < width; ++c) {
        std::fill_n(input.data() + c * k, k, (q8 ? 0x42fe : 0x3f80) | ((c & 1) << 15));
    }
    DeviceBuffer weights(data.size()), scales(fp8 ? 2 * n : n * k / 16);
    weights.copy_from_host(data.data(), data.size());
    if (fp8) { scales.copy_from_host(ones.data(), scales.bytes); }
    else { scales.fill(0x38); }
    DeviceBuffer x(2 * input.size()), out(stride * width * (fp32 ? 4 : 2));
    DeviceBuffer quantized(gg::vector_activation_bytes(k, width));
    x.copy_from_host(input.data(), x.bytes);
    Tensor a(x.p, DType::BF16, {k, width});
    Tensor b(out.p, fp32 ? DType::FP32 : DType::BF16, {n, width});
    Weight w{};
    w.qdata = weights.p;
    w.scales = scales.p;
    w.weight_scale_divisor = 1.0f;
    w.n = n;
    w.k = k;
    for (int arm : {0, 1}) {
        force.arm = arm;
        force.calls = 0;
        out.fill(0xff);
        if (q8) {
            auto* y = static_cast<__nv_bfloat16*>(out.p);
            gg::quantize_vector_activation(static_cast<const __nv_bfloat16*>(x.p), k, width,
                                           nullptr, quantized.p, device.stream);
            gg::vector_product(gg::GgmlType::Q8_0, weights.p, pitch, n, k, quantized.p, width,
                               {.bf16 = fp32 ? nullptr : y,
                                .f32 = fp32 ? static_cast<float*>(out.p) : nullptr,
                                .column_stride = stride}, device.stream);
        } else if (bf16) {
            ops::detail::select_bf16_general_launch(width)(a, w, b, device.stream);
        } else if (fp8) {
            ops::detail::fp8_general_a16(a, w, b, device.stream);
        } else {
            ops::detail::nvfp4_general_a16(a, w, b, device.stream);
        }
        device.synchronize();
        if (force.calls != 1 || force.seen != WorkShape{format, n, k, width, false, fp32, stride}) {
            throw std::runtime_error("idle product reported the wrong demand");
        }
        std::vector<std::uint16_t> words(out.bytes / 2);
        out.copy_to_host(words.data(), out.bytes);
        for (int c = 0; c < width; ++c) {
            for (int r = 0; r < stride; ++r) {
                const float exact = ((r + c) % 2 ? -1 : 1) * k * (q8 ? 127 : 1);
                const auto bits = r < n ? std::bit_cast<std::uint32_t>(exact) : 0xffffffffu;
                const auto i = (c * stride + r) * (fp32 ? 2 : 1);
                if (words[i + int(fp32)] != bits >> 16 || (fp32 && words[i] != (bits & 0xffff))) {
                    throw std::runtime_error("idle schedule changed a value or output padding");
                }
            }
        }
    }
}
} // namespace

int main() {
    int count = 0;
    const auto status = cudaGetDeviceCount(&count);
    if (ninfer::test::cuda_unavailable(status) || (status == cudaSuccess && !count)) { return 77; }
    try {
        CUDA_CHECK(status);
        DeviceContext device(0);
        ops::DeviceRouteScope routes;
        Force force;
        WorkScope scope(&force);
        ops::bind_kernel_work_observer(&force);
        for (int width : {1, 2, 8}) {
            for (bool fp32 : {false, true}) {
                check_product(device, force, int(ops::gguf::GgmlType::Q8_0), 2048, width, fp32);
                check_product(device, force, WorkShape::bf16, 2048, width, fp32);
                if (ops::current_device_pre_turing()) { continue; }
                check_product(device, force, WorkShape::fp8, 2048, width, fp32);
                for (int k : {2048, 4096, 6656, 19968}) {
                    check_product(device, force, WorkShape::nvfp4, k, width, fp32);
                }
            }
        }
        ops::bind_kernel_work_observer(nullptr);
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    return 0;
}
