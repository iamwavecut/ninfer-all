#pragma once

#include "core/weight.h"
#include "ninfer/ops/linear_policy.h"
#include "ops/linear/q6/q6_launch.h"

#include <cstdint>

namespace ninfer::ops::detail {

Q6Launch select_q6_a16_launch(std::int32_t n, std::int32_t k, std::int32_t t);
Q6Launch select_q6_launch(std::int32_t n, std::int32_t k, std::int32_t t, LinearPolicy policy);

// The launch that gives each of `tokens` columns the bits of a one-column call, into BF16, for one
// reading of the weight every eight columns or fewer; nullptr where the shape's one-column route
// has no such form of that width.
[[nodiscard]] Q6Launch select_q6_columns_alone(std::int32_t n, std::int32_t k,
                                               std::int32_t tokens);

void q6_dispatch(const Tensor& x, const Weight& w, Tensor& out, LinearPolicy policy,
                 cudaStream_t stream);

} // namespace ninfer::ops::detail
