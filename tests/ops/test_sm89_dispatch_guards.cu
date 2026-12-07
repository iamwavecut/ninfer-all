// Standalone host dispatch regression probe; no GPU or kernel launch required.
// Compile with nvcc and the same SM89 include paths/defines as ggml_mmq_iq4_xs.cu.
#include "ggml_bridge_mmq.cuh"
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {
using namespace ninfer::ops::gguf::detail;
DeviceFacts facts{890, 128, 99 * 1024};
std::string_view override_route;
int experimental_lookups = 0;
void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
bool equal(const MatrixLaunch& a, const MatrixLaunch& b) {
    return a.J == b.J && a.I == b.I && a.threads == b.threads &&
           a.shared == b.shared && a.row_tiles == b.row_tiles &&
           a.column_tiles == b.column_tiles && a.k_step == b.k_step &&
           a.stream_k == b.stream_k && a.blocks == b.blocks &&
           a.fixup == b.fixup && a.async == b.async;
}
} // namespace

namespace ninfer::ops::gguf::detail {
const DeviceFacts& device_facts() { return facts; }
}
namespace ninfer::ops {
std::string_view device_route_schedule(std::string_view key, std::int32_t) {
    if (key == "gguf_matrix_tile/iq4_xs" || key == "gguf_moe_tile/iq4_xs") {
        ++experimental_lookups;
        return override_route;
    }
    return {};
}
}

int main(int argc, char** argv) {
    try {
        require(argc == 3, "expected dense on/off and MoE on/off");
        const bool dense_on = std::string_view(argv[1]) == "on";
        const bool moe_on = std::string_view(argv[2]) == "on";
        constexpr auto type = GGML_TYPE_IQ4_XS;
        constexpr int copy = ggml_cuda_mmq_async_word(type);
        const auto dense_base = select_matrix_launch<type>(2048, 128, copy, 512, false);
        override_route = "default";
        const auto moe_base = select_moe_launch<type>(512, 2048, 64, false, copy, true, false);
        experimental_lookups = 0;
        override_route = "16";
        auto dense = select_matrix_launch<type>(2048, 128, copy, 512);
        require(experimental_lookups == int(dense_on), "dense opt-in lookup mismatch");
        experimental_lookups = 0;
        auto moe = select_moe_launch<type>(512, 2048, 64, false, copy, true);
        require(experimental_lookups == int(moe_on), "MoE opt-in lookup mismatch");
        if (!dense_on) {
            require(equal(dense, dense_base), "disabled dense override changed dispatch");
            const auto fixup = matrix_fixup_bytes_impl<type>(2048, 128);
            require(fixup == (dense_base.fixup ? std::size_t(dense_base.blocks) *
                dense_base.J * dense_base.I * sizeof(float) : 0), "disabled fixup differs");
        } else {
            require(dense.J == 16, "explicit dense calibration override ignored");
            override_route = {};
            dense = select_matrix_launch<type>(2048, 128, copy, 512);
            require(dense.J == 16, "measured dense geometry not selected");
            require(equal(select_matrix_launch<type>(2048, 128, copy, 1024), dense_base),
                    "unmeasured dense K selected");
        }
        if (!moe_on) {
            require(equal(moe, moe_base), "disabled MoE override changed dispatch");
        } else {
            require(moe.J == 16, "explicit MoE calibration override ignored");
            override_route = {};
            require(select_moe_launch<type>(512, 2048, 64, false, copy, true).J == 32,
                    "measured MoE geometry not selected");
            require(equal(select_moe_launch<type>(512, 2048, 64, false, copy, false), moe_base),
                    "unmeasured MoE routing selected");
        }
        // Capability probing must never consult experimental routes.
        override_route = "16";
        experimental_lookups = 0;
        require(moe_matrix_fits_impl<type, GGML_PREC_Q8>(512, 2048, false),
                "baseline MoE capability unavailable");
        require(experimental_lookups == 0, "capability probe consulted experimental profile");
        // An explicitly configured tile must not bypass the qualified SM count.
        facts.sm_count = 76;
        override_route = "default";
        const auto other_dense = select_matrix_launch<type>(2048, 128, copy, 512, false);
        const auto other_moe = select_moe_launch<type>(512, 2048, 64, false, copy, true);
        experimental_lookups = 0;
        override_route = "16";
        require(equal(select_matrix_launch<type>(2048, 128, copy, 512), other_dense),
                "non-qualified Ada dense override");
        require(equal(select_moe_launch<type>(512, 2048, 64, false, copy, true), other_moe),
                "non-qualified Ada MoE override");
        require(experimental_lookups == 0, "non-qualified Ada consulted experimental profile");
        std::cout << "SM89 dispatch guard checks passed (" << argv[1] << ", " << argv[2] << ")\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
