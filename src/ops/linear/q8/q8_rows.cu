#include "ops/linear/q8/q8_a16_rows.cuh"
#include "ops/linear/q8/q8_launch.h"

namespace ninfer::ops::detail {
namespace {

// Four warps of four rows each, one phase of a row in flight: the fastest of the six schedules
// compared on an RTX 5090 over Qwen4-35B-A3B's projections (warps x rows 8x4, 4x4, 4x8, 4x2, 8x2,
// and 4x4 with two phases in flight).
using Schedule = Q8A16RowsSchedule<4, 4, 1>;
static_assert(Schedule::kMaxTokens == kQ8RowsColumns);

} // namespace

bool q8_rows_supported(const Weight& w) { return w.k % 32 == 0; }

void launch_q8_a16_rows_w4_r4(const Tensor& x, const Weight& w, Tensor& out,
                              cudaStream_t stream) {
    const Q8LinearOperands operands = q8_linear_operands(x, w);
    if (out.dtype == DType::FP32) {
        launch_q8_a16_rows<Schedule>(operands, LinearFp32Output{static_cast<float*>(out.data), w.n},
                                     LinearIdentityEpilogue{}, stream);
        return;
    }
    launch_q8_a16_rows<Schedule>(
        operands, LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), out.ne[0]},
        LinearIdentityEpilogue{}, stream);
}

} // namespace ninfer::ops::detail
