#pragma once

#include "core/tensor.h"
#include "core/weight.h"
#include <cuda_runtime.h>
#include "ninfer/ops/linear_policy.h"

namespace ninfer::ops::detail {

void validate_fractional_q4(int n, int k, LinearPolicy policy);
void fractional_q4(const Tensor& x, const Weight& w, Tensor& out, LinearPolicy policy,
                   cudaStream_t stream);

} // namespace ninfer::ops::detail
