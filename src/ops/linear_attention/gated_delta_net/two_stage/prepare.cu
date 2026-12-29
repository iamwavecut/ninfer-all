#include "ops/linear_attention/gated_delta_net/two_stage/launch.h"
#include "ops/linear_attention/gated_delta_net/launch.h"

#include "core/device_launch.h"
#include "ops/common/math.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/warp.cuh"

namespace ninfer::ops::detail::gated_delta_net::two_stage {
namespace {

struct PrepareShared {
    QkChunk qk;
    ControlChunk control;
    float prefix[kChunkSize];
    float beta[kChunkSize];
    float lower[kChunkSize * kChunkSize];
};

template <bool Normalize, int Threads>
__global__ __launch_bounds__(Threads, 512 / Threads) void prepare_kernel(
    Arguments args, QkChunk* __restrict__ qk_workspace,
    ControlChunk* __restrict__ control_workspace) {
    __shared__ PrepareShared sm;
    const int tid = threadIdx.x, lane = tid & 31;
    const int head = blockIdx.x % args.value_heads, chunk = blockIdx.x / args.value_heads;
    const int start = chunk * kChunkSize, length = min(kChunkSize, args.tokens - start);
    const int group = args.value_heads / args.qk_heads, qh = head / group;
    const int col = (tid & 15) * 8;

    constexpr int rows  = Threads / 16;
    constexpr int steps = kChunkSize / rows;
    static_assert(kChunkSize % rows == 0);
    uint4 qp_buf[steps], kp_buf[steps];
#pragma unroll
    for (int step = 0; step < steps; ++step) {
        const int row = step * rows + (tid >> 4);
        const auto qo = (static_cast<std::int64_t>(start + row) * args.qk_heads + qh) * kStateDim;
        if (row < length) {
            qp_buf[step] = load_vec<uint4>(args.q + qo + col);
            kp_buf[step] = load_vec<uint4>(args.k + qo + col);
        }
    }
#pragma unroll
    for (int step = 0; step < steps; ++step) {
        const int row = step * rows + (tid >> 4);
        float q[8]{}, k[8]{};
        if (row < length) {
            const auto* qb = reinterpret_cast<const __nv_bfloat16*>(&qp_buf[step]);
            const auto* kb = reinterpret_cast<const __nv_bfloat16*>(&kp_buf[step]);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                q[i] = __bfloat162float(qb[i]);
                k[i] = __bfloat162float(kb[i]);
            }
        }
        if constexpr (Normalize) {
            float qs = 0, ks = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                qs = fmaf(q[i], q[i], qs);
                ks = fmaf(k[i], k[i], ks);
            }
            qs             = warp_sum<16>(qs);
            ks             = warp_sum<16>(ks);
            const float qi = rsqrtf(qs + kNormEps), ki = rsqrtf(ks + kNormEps);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                q[i] *= qi;
                k[i] *= ki;
            }
        }
        uint4 q_out, k_out;
        auto* q_out_p = reinterpret_cast<__nv_bfloat162*>(&q_out);
        auto* k_out_p = reinterpret_cast<__nv_bfloat162*>(&k_out);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            q_out_p[i] = __floats2bfloat162_rn(q[2 * i], q[2 * i + 1]);
            k_out_p[i] = __floats2bfloat162_rn(k[2 * i], k[2 * i + 1]);
        }
        store_vec(sm.qk.q + vector_index(row, col), q_out);
        store_vec(sm.qk.k + vector_index(row, col), k_out);
    }

    if (tid < 32) sm.control.padding[tid] = 0;
    if (tid < kChunkSize) {
        const auto off = static_cast<std::int64_t>(start + tid) * args.value_heads + head;
        float g        = tid < length ? args.g[off] : 0.0F;
        sm.beta[tid]   = tid < length ? args.beta[off] : 0.0F;
#pragma unroll
        for (int offset = 1; offset < kChunkSize; offset <<= 1) {
            const float previous = __shfl_up_sync(0xffffU, g, offset, kChunkSize);
            if (tid >= offset) g += previous;
        }
        sm.prefix[tid]         = g;
        sm.control.prefix[tid] = exp2_approx(g * kLog2e);
        const float last       = __shfl_sync(0xffffU, g, kChunkSize - 1, kChunkSize);
        sm.control.suffix[tid] = exp2_approx((last - g) * kLog2e);
    }
    __syncthreads();

    // Warps 0 and 1 are active: warp 0 computes K @ K^T (lower), warp 1 computes Q @ K^T (mqk).
    if (tid < 64) {
        const auto* a = tid < 32 ? sm.qk.k : sm.qk.q;
        float acc[2][4]{};
#pragma unroll
        for (int offset = 0; offset < kStateDim; offset += 16) {
            unsigned af[4];
            ldmatrix_x4(af[0], af[1], af[2], af[3],
                        smem_addr(a + vector_index((lane & 7) + ((lane >> 3) & 1) * 8,
                                                   offset + (lane >> 4) * 8)));
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                unsigned bf[2];
                ldmatrix_x2(bf[0], bf[1],
                            smem_addr(sm.qk.k + vector_index(n * 8 + (lane & 7),
                                                             offset + ((lane >> 3) & 1) * 8)));
                mma_bf16(acc[n][0], acc[n][1], acc[n][2], acc[n][3], af[0], af[1], af[2], af[3],
                         bf[0], bf[1]);
            }
        }
#pragma unroll
        for (int n = 0; n < 2; ++n) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r = lane / 4 + (i / 2) * 8;
                const int c = n * 8 + (lane & 3) * 2 + (i & 1);
                // Do not evaluate upper-triangle exponentials: g can be strongly negative.
                const float value =
                    r >= c ? acc[n][i] * exp2_approx((sm.prefix[r] - sm.prefix[c]) * kLog2e) : 0.0F;
                if (tid < 32)
                    sm.lower[r * kChunkSize + c] = r > c ? sm.beta[r] * value : 0.0F;
                else
                    sm.control.mqk[square_index(r, c)] = value;
            }
        }
    }
    // Only warp 0 reads its lower triangle. Each lane keeps one unscaled column and
    // publishes the scaled result. Include the zero terms to keep the solve branch-free.
    if (tid < 32) {
        __syncwarp();
        if (lane < kChunkSize) {
            const int c      = lane;
            const float beta = sm.beta[c];
            float s[kChunkSize];
#pragma unroll
            for (int r = 0; r < kChunkSize; ++r) {
                float value = (r == c) ? 1.0F : 0.0F;
#pragma unroll
                for (int j = 0; j < r; ++j) {
                    value = fmaf(-sm.lower[r * kChunkSize + j], s[j], value);
                }
                s[r] = value;
                sm.control.solve[square_index(r, c)] = value * beta;
            }
        }
    }
    __syncthreads();

    const int chunks = chunk_count(args.tokens);
    auto* ctrl       = reinterpret_cast<uint4*>(control_workspace +
                                                static_cast<std::int64_t>(head) * chunks + chunk);
    const auto* src  = reinterpret_cast<const uint4*>(&sm.control);
#pragma unroll
    for (int i = tid; i < sizeof(ControlChunk) / 16; i += Threads) ctrl[i] = src[i];
    // Only the first value head in a group publishes Q/K. Other producers never read this
    // workspace; the following kernel supplies the only producer/consumer synchronization.
    if (head % group == 0) {
        auto* dst =
            reinterpret_cast<uint4*>(qk_workspace + static_cast<std::int64_t>(qh) * chunks + chunk);
        const auto* data = reinterpret_cast<const uint4*>(&sm.qk);
#pragma unroll
        for (int i = tid; i < sizeof(QkChunk) / 16; i += Threads) dst[i] = data[i];
    }
}
} // namespace

void launch_prepare(const Arguments& args, QkChunk* qk, ControlChunk* control, bool normalize_qk,
                    cudaStream_t stream) {
    const unsigned blocks = static_cast<unsigned>(static_cast<std::int64_t>(args.value_heads) *
                                                  chunk_count(args.tokens));
    // When the grid is small, give each row its own half-warp. A larger grid
    // benefits from reusing those lanes for two rows and fitting more blocks per SM.
    const auto launch = [&]<int Threads>() {
        if (normalize_qk)
            prepare_kernel<true, Threads><<<blocks, Threads, 0, stream>>>(args, qk, control);
        else
            prepare_kernel<false, Threads><<<blocks, Threads, 0, stream>>>(args, qk, control);
    };
    if (blocks <= 2U * multiprocessor_count())
        launch.template operator()<256>();
    else
        launch.template operator()<128>();
    CUDA_CHECK(cudaGetLastError());
}
} // namespace ninfer::ops::detail::gated_delta_net::two_stage
