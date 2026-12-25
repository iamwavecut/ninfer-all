#pragma once

#include "core/tensor.h"

#include <cstdint>

namespace ninfer {

// The BF16 [K] signs (+1 or -1) of a Hadamard-rotated matrix's input, and the values of one block
// of the transform: 512, 1,024 or 4,096, which divides K. Null data marks an ordinary matrix.
struct HadamardSigns : Tensor {
    std::int32_t block = 1024;
};

} // namespace ninfer
