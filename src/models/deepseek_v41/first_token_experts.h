#pragma once

#include <array>
#include <cstdint>

namespace ninfer::models::deepseek_v41 {

// A routed expert that a checkpoint uses to amplify the first token of a text (token 0), which
// later tokens attend to: its block, its index and the first BF16 words of its router row, by which
// the executor recognizes the checkpoint. Quantized files keep the router in BF16 or FP32.
struct FirstTokenExpert {
    std::uint8_t layer;
    std::uint16_t expert;
    std::array<std::uint16_t, 4> router;
};

inline constexpr std::int32_t kFirstToken = 0;

// DeepSeek-V4.1-Flash-1214. Short prompts route other tokens to these experts too, which turns the
// next token's distribution into the one that follows an empty text. The indices were measured by
// https://github.com/sgl-project/sglang/pull/58929, the router rows are the release's.
inline constexpr std::array<FirstTokenExpert, 22> kFirstTokenExperts{{
    {15, 355, {0xbc5f, 0x3b9d, 0x3d04, 0x3ba1}}, {16, 3, {0x3c79, 0xbc8b, 0xbd8f, 0x3d70}},
    {18, 147, {0xbc64, 0xbd12, 0x3d81, 0xbc5a}}, {20, 180, {0xbc49, 0xbd9d, 0xbbd4, 0x3c99}},
    {21, 320, {0x3d5e, 0xbd7b, 0xbca8, 0xba4b}}, {22, 121, {0xbdd5, 0xbd3c, 0xbd09, 0xbd53}},
    {23, 268, {0x3d6f, 0x39ba, 0xbdf2, 0x3c53}}, {24, 339, {0xbd04, 0x3c97, 0xbd3f, 0x3d49}},
    {25, 244, {0xbd0d, 0xbc96, 0xbd95, 0x3a54}}, {26, 170, {0x3a97, 0x3d51, 0xbcdb, 0x3d60}},
    {27, 223, {0x3c7f, 0x3d3f, 0x3d5c, 0x3d4f}}, {28, 7, {0x3d7a, 0xbd22, 0xbc2e, 0x3ba7}},
    {29, 18, {0x3cb7, 0xbd48, 0xbc84, 0x3d82}},  {29, 243, {0xbd34, 0x3c8f, 0x3cc5, 0x3c85}},
    {30, 50, {0xbd24, 0xbc11, 0xbc32, 0x3cf5}},  {31, 370, {0xbd2d, 0xbd8a, 0xbd35, 0xbbcc}},
    {33, 332, {0x3d0a, 0xbcc6, 0xbd7e, 0xbc56}}, {34, 344, {0xbc1d, 0xbd32, 0x3d40, 0xbcc5}},
    {35, 282, {0x3d0e, 0x3d4b, 0x3d31, 0xbc4d}}, {35, 316, {0x3d23, 0x3d0b, 0x3d0e, 0x3d2e}},
    {35, 364, {0x3c8c, 0xbc8e, 0xbd22, 0xbd65}}, {37, 290, {0xbd5c, 0x3cc1, 0xbcc7, 0x3c55}},
}};

} // namespace ninfer::models::deepseek_v41
