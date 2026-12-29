#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace ninfer::test {

// An E4M3 (FN) code's value.
inline double e4m3(std::uint8_t code) {
    const int e = (code >> 3) & 15, m = code & 7;
    const double magnitude =
        e == 0 ? m * std::ldexp(1.0, -9) : (1.0 + m / 8.0) * std::ldexp(1.0, e - 7);
    return code & 0x80 ? -magnitude : magnitude;
}

// The release's MXFP8 rule on the host: a group's exponent byte (amax / 448 in FP32, rounded up
// to a power of two by its bits) and a value's code (x times 2^(127 - e) in FP32, clamped to
// +-448, the nearest E4M3 value, ties to the even code).
inline unsigned mxfp8_exponent(float amax) {
    const float raw = amax * (1.0f / 448.0f);
    if (raw != raw) { return 255; }
    if (raw <= std::ldexp(1.0f, -127)) { return 0; }
    std::uint32_t bits;
    std::memcpy(&bits, &raw, 4);
    return std::min<unsigned>(((bits + 0x007FFFFFu) & 0x7F800000u) >> 23, 254);
}

inline std::uint8_t mxfp8_code(float x, unsigned e) {
    const float v     = std::min(std::max(x * std::ldexp(1.0f, 127 - int(e)), -448.0f), 448.0f);
    const double a    = std::fabs(double(v));
    std::uint8_t best = 0;
    for (std::uint8_t c = 1; c < 0x7F; ++c) { // every finite positive code, 0x7F being NaN
        const double d = std::fabs(e4m3(c) - a), b = std::fabs(e4m3(best) - a);
        if (d < b || (d == b && (c & 1) == 0)) { best = c; }
    }
    return std::signbit(v) ? std::uint8_t(best | 0x80) : best;
}

} // namespace ninfer::test
