#pragma once

#include "core/hadamard_signs.h"
#include "core/weight.h"

#include <variant>

namespace ninfer {

// The basis in which a stored matrix takes its input. A matrix has one of them at most.
//
//   none            the input as it is
//   HadamardSigns   hadamard_transform(input, signs): the caller rotates, and no Op reads the signs
//                   from a prepared weight
//   RpbhInput       OrbitQuant's rotations and activation codes: the matrix's own Op applies them
//                   (Weight::rpbh), so the caller passes the input as it is
//
// One RPBH round with the identity permutation is hadamard_transform with the same signs and block,
// bit for bit (tests/ops/test_hadamard_rpbh.cpp). What follows the rotation differs: the caller's
// rotation is rounded to BF16, and RPBH quantizes the FP32 values.
using MatrixBasis = std::variant<std::monostate, HadamardSigns, RpbhInput>;

} // namespace ninfer
