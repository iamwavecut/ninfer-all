#pragma once

// Device-profile routes of the runtime-shape NVFP4 products (nvfp4_general.cu), per measured
// shape. A geometry without an entry of its own takes the kernels of the measured shape nearest to
// it, so a tensor-parallel share or another model's projection follows the card's measurement too.
//
// `nvfp4_general_round/<rows>x<k>`, 9 to 16 columns of a K known at compile time: `b3` places three
// blocks an SM instead of two. `nvfp4_general_mid/<rows>x<k>`, 17 to 64 columns: `c24` to `c64` stage two 16-row tiles a block
// over that many columns. `nvfp4_general_prefill/<rows>x<k>`, more than 128 columns: `packed` runs
// the wide tile with one activation stage and three blocks an SM. All three keep the compiled route's
// reduction order. `nvfp4_cublas/<rows>x<k>`, more than 128 columns of exactly that shape: `bf16`
// widens the matrix to BF16 slab by slab for cuBLAS (linear_swiglu/q4cublas/w4_cublas_prefill.h),
// whose FP32 sums have an order of their own. `nvfp4_cublas_int8/<rows>x<k>`, the same columns under
// --fast-prefill: `on` or `off` for the matrix's int8 form there (nvfp4_cublas_int8_takes).

#include <array>
#include <cmath>
#include <cstdint>
#include <string_view>

namespace ninfer::ops::detail {

struct Nvfp4GeneralShape {
    std::int32_t rows, k;
    std::string_view round; // empty where K is read at run time
    std::string_view mid, prefill;
    std::string_view cublas, int8; // empty where cuBLAS is not measured
};

#define NINFER_NVFP4_SHAPE(rows, k, round, cublas, int8)                                         \
    {                                                                                            \
        rows, k, round, "nvfp4_general_mid/" #rows "x" #k, "nvfp4_general_prefill/" #rows "x" #k, \
            cublas, int8                                                                         \
    }
#define NINFER_NVFP4_GENERAL_SHAPE(rows, k) NINFER_NVFP4_SHAPE(rows, k, "", "", "")
#define NINFER_NVFP4_ROUND_SHAPE(rows, k) \
    NINFER_NVFP4_SHAPE(rows, k, "nvfp4_general_round/" #rows "x" #k, "", "")
#define NINFER_NVFP4_CUBLAS_SHAPE(rows, k)                            \
    NINFER_NVFP4_SHAPE(rows, k, "nvfp4_general_round/" #rows "x" #k, \
                       "nvfp4_cublas/" #rows "x" #k, "nvfp4_cublas_int8/" #rows "x" #k)
// Muse Glimmer's projections and head, then a rank's half of a 27B's attention input and down
// projections. The head's rows run a round at a time, too few for cuBLAS, and two RTX 3090 read a
// 27B's prompts no faster with their halves there.
inline constexpr std::array<Nvfp4GeneralShape, 7> kNvfp4GeneralShapes = {{
    NINFER_NVFP4_CUBLAS_SHAPE(8704, 6656),
    NINFER_NVFP4_CUBLAS_SHAPE(39936, 6656),
    NINFER_NVFP4_ROUND_SHAPE(202112, 6656),
    NINFER_NVFP4_CUBLAS_SHAPE(6656, 4096),
    NINFER_NVFP4_CUBLAS_SHAPE(6656, 19968),
    NINFER_NVFP4_GENERAL_SHAPE(7168, 5120),
    NINFER_NVFP4_GENERAL_SHAPE(5120, 8704),
}};
#undef NINFER_NVFP4_CUBLAS_SHAPE
#undef NINFER_NVFP4_ROUND_SHAPE
#undef NINFER_NVFP4_GENERAL_SHAPE
#undef NINFER_NVFP4_SHAPE

// The head's rows run a token at a time or a round's worth; no prompt product has its shape.
[[nodiscard]] constexpr bool nvfp4_general_measures_prefill(const Nvfp4GeneralShape& shape) {
    return shape.rows != 202112;
}

// The widest capacity of a mid route, and whether it keeps the compiled reduction order of
// `tokens` columns: four K-warps through 32 columns, two past them.
[[nodiscard]] constexpr bool nvfp4_general_mid_fits(int capacity, int tokens) {
    return capacity >= tokens && (capacity <= 32) == (tokens <= 32);
}

[[nodiscard]] inline const Nvfp4GeneralShape& nvfp4_general_shape(std::int32_t rows,
                                                                  std::int32_t k, bool prefill) {
    const Nvfp4GeneralShape* best = nullptr;
    float distance                = 0.0f;
    for (const auto& shape : kNvfp4GeneralShapes) {
        if (prefill && !nvfp4_general_measures_prefill(shape)) { continue; }
        const float d = std::fabs(std::log2(float(rows) / float(shape.rows))) +
                        2.0f * std::fabs(std::log2(float(k) / float(shape.k)));
        if (best == nullptr || d < distance) {
            best     = &shape;
            distance = d;
        }
    }
    return *best;
}

} // namespace ninfer::ops::detail
