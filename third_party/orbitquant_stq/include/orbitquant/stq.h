// CPU codec of STQ weight matrices. C++17, no dependencies beyond the standard library.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

#include "orbitquant/stq_format.h"

namespace orbitquant::stq {

// Runs body(i) for every i in [0, count), in any order and on any threads.
using ParallelFor =
    std::function<void(std::int64_t count, const std::function<void(std::int64_t)>& body)>;

// Bytes of a packed matrix. `bits` is a width as in stq_format.h: 2, 3, 4, or 24, 28 and 40 for
// 1.5, 1.75 and 2.5 bits. Throws std::invalid_argument for any other and unless both dimensions
// are positive multiples of 16; encode and decode check the same.
std::size_t packed_bytes(std::int64_t outputs, std::int64_t inputs, int bits);

// Scale from codebook units to weights of unit variance: a tile of N(0, 1) weights is encoded
// against decode_window() * unit_scale(bits), which minimizes the squared error.
double unit_scale(int bits);

// INT8 codes of a decoded matrix are round(decode_window() * int8_factor(bits)); a code times
// int8_scale(bits) approximates the unit-variance weight.
float int8_factor(int bits);
double int8_scale(int bits);

// decode_window() of every window: [window * values_per_window + index].
const std::vector<float>& codebook(int bits);

// Encodes `weight` ([outputs][inputs], `stride` floats between outputs, unit variance) with a
// tail-biting Viterbi search over every window. An empty `parallel` uses all hardware threads.
void encode(const float* weight, std::int64_t stride, std::int64_t outputs, std::int64_t inputs,
            int bits, TileOrder order, std::uint8_t* packed, const ParallelFor& parallel = {});

// Decodes one tile into 16 rows of integers, `stride` apart: decode_window() * 4096, which is exact.
// The building block of products that never hold the whole matrix.
void decode_tile(const std::uint8_t* tile, int bits, std::int16_t* values, std::int64_t stride);

// Decodes to weights of unit variance (codebook units times unit_scale).
void decode(const std::uint8_t* packed, std::int64_t outputs, std::int64_t inputs, int bits,
            TileOrder order, float* weight, std::int64_t stride, const ParallelFor& parallel = {});

// Rewrites the tiles of a matrix from one order into the other. `source` and `target` must not
// overlap.
void reorder(const std::uint8_t* source, std::int64_t outputs, std::int64_t inputs, int bits,
             TileOrder source_order, std::uint8_t* target);

}  // namespace orbitquant::stq
