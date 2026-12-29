#include "ops/linear_attention/gated_delta_net/two_stage/launch.h"
#include "ops/linear_attention/gated_delta_net/launch.h"

#include "core/device_launch.h"
#include "ops/common/device_tier.h"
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

template <bool Normalize, int Threads, bool Grouped>
__global__ __launch_bounds__(Threads, 512 / Threads) void prepare_kernel(
    Arguments args, QkChunk* __restrict__ qk_workspace,
    ControlChunk* __restrict__ control_workspace) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    if constexpr (Grouped) {
        (void)args;
        (void)qk_workspace;
        (void)control_workspace;
        return;
    }
#endif
    __shared__ PrepareShared sm;
    const int tid   = threadIdx.x;
    const int lane  = tid & 31;
    const int group = args.value_heads / args.qk_heads;
    const int qh =
        Grouped ? (blockIdx.x % args.qk_heads) : ((blockIdx.x % args.value_heads) / group);
    const int chunk =
        Grouped ? (blockIdx.x / args.qk_heads) : (blockIdx.x / args.value_heads);
    const int head0 = Grouped ? (qh * group) : (blockIdx.x % args.value_heads);
    const int start = chunk * kChunkSize, length = min(kChunkSize, args.tokens - start);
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

    const int chunks = chunk_count(args.tokens);
    if constexpr (Grouped) {
        __syncthreads();
        // Publish Q/K once per (qk_head, chunk).
        {
            auto* dst = reinterpret_cast<uint4*>(qk_workspace +
                                                 static_cast<std::int64_t>(qh) * chunks + chunk);
            const auto* data = reinterpret_cast<const uint4*>(&sm.qk);
#pragma unroll
            for (int i = tid; i < sizeof(QkChunk) / 16; i += Threads) {
                dst[i] = data[i];
            }
        }

        // Warps 0 and 1 compute K @ K^T (warp 0) and Q @ K^T (warp 1) once, shared across all
        // value heads in the Q/K group.
        float acc[2][4]{};
        if (tid < 64) {
            const auto* a    = tid < 32 ? sm.qk.k : sm.qk.q;
            const int a_row  = (lane & 7) + ((lane >> 3) & 1) * 8;
            const int a_col0 = (lane >> 4) * 8;
            const int b_row  = (lane & 7) + ((lane >> 4) << 3);
            const int b_col0 = ((lane >> 3) & 1) * 8;
#pragma unroll
            for (int offset = 0; offset < kStateDim; offset += 16) {
                unsigned af[4], bf[4];
                ldmatrix_x4(af[0], af[1], af[2], af[3],
                            smem_addr(a + vector_index(a_row, offset + a_col0)));
                ldmatrix_x4(bf[0], bf[1], bf[2], bf[3],
                            smem_addr(sm.qk.k + vector_index(b_row, offset + b_col0)));
                mma_bf16(acc[0][0], acc[0][1], acc[0][2], acc[0][3], af[0], af[1], af[2], af[3],
                         bf[0], bf[1]);
                mma_bf16(acc[1][0], acc[1][1], acc[1][2], acc[1][3], af[0], af[1], af[2], af[3],
                         bf[2], bf[3]);
            }
        }

        for (int sub = 0; sub < group; ++sub) {
            const int head = head0 + sub;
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

            if (tid < 64) {
#pragma unroll
                for (int n = 0; n < 2; ++n) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int r = lane / 4 + (i / 2) * 8;
                        const int c = n * 8 + (lane & 3) * 2 + (i & 1);
                        // Do not evaluate upper-triangle exponentials: g can be strongly negative.
                        const float value =
                            r >= c ? acc[n][i] * exp2_approx((sm.prefix[r] - sm.prefix[c]) * kLog2e)
                                   : 0.0F;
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
                        s[r]                                 = value;
                        sm.control.solve[square_index(r, c)] = value * beta;
                    }
                }
            }
            __syncthreads();

            auto* ctrl = reinterpret_cast<uint4*>(
                control_workspace + static_cast<std::int64_t>(head) * chunks + chunk);
            const auto* src = reinterpret_cast<const uint4*>(&sm.control);
#pragma unroll
            for (int i = tid; i < sizeof(ControlChunk) / 16; i += Threads) {
                ctrl[i] = src[i];
            }
            if (sub + 1 < group) __syncthreads();
        }
    } else {
        const int head = head0;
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            const int a_row  = (lane & 7) + ((lane >> 3) & 1) * 8;
            const int a_col0 = (lane >> 4) * 8;
            const int b_row  = (lane & 7) + ((lane >> 4) << 3);
            const int b_col0 = ((lane >> 3) & 1) * 8;
#pragma unroll
            for (int offset = 0; offset < kStateDim; offset += 16) {
                unsigned af[4], bf[4];
                ldmatrix_x4(af[0], af[1], af[2], af[3],
                            smem_addr(a + vector_index(a_row, offset + a_col0)));
                ldmatrix_x4(bf[0], bf[1], bf[2], bf[3],
                            smem_addr(sm.qk.k + vector_index(b_row, offset + b_col0)));
                mma_bf16(acc[0][0], acc[0][1], acc[0][2], acc[0][3], af[0], af[1], af[2], af[3],
                         bf[0], bf[1]);
                mma_bf16(acc[1][0], acc[1][1], acc[1][2], acc[1][3], af[0], af[1], af[2], af[3],
                         bf[2], bf[3]);
            }
#else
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
#endif
#pragma unroll
            for (int n = 0; n < 2; ++n) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int r = lane / 4 + (i / 2) * 8;
                    const int c = n * 8 + (lane & 3) * 2 + (i & 1);
                    // Do not evaluate upper-triangle exponentials: g can be strongly negative.
                    const float value =
                        r >= c ? acc[n][i] * exp2_approx((sm.prefix[r] - sm.prefix[c]) * kLog2e)
                               : 0.0F;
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
                    s[r]                                 = value;
                    sm.control.solve[square_index(r, c)] = value * beta;
                }
            }
        }
        __syncthreads();

        auto* ctrl      = reinterpret_cast<uint4*>(control_workspace +
                                                   static_cast<std::int64_t>(head) * chunks + chunk);
        const auto* src = reinterpret_cast<const uint4*>(&sm.control);
#pragma unroll
        for (int i = tid; i < sizeof(ControlChunk) / 16; i += Threads) {
            ctrl[i] = src[i];
        }
        // Only the first value head in a group publishes Q/K. Other producers never read this
        // workspace; the following kernel supplies the only producer/consumer synchronization.
        if (head % group == 0) {
            auto* dst = reinterpret_cast<uint4*>(qk_workspace +
                                                 static_cast<std::int64_t>(qh) * chunks + chunk);
            const auto* data = reinterpret_cast<const uint4*>(&sm.qk);
#pragma unroll
            for (int i = tid; i < sizeof(QkChunk) / 16; i += Threads) {
                dst[i] = data[i];
            }
        }
    }
}
} // namespace

void launch_prepare(const Arguments& args, QkChunk* qk, ControlChunk* control, bool normalize_qk,
                    cudaStream_t stream) {
    const int chunks            = chunk_count(args.tokens);
    const int sm_count          = multiprocessor_count();
    const unsigned qk_blocks    = static_cast<unsigned>(static_cast<std::int64_t>(args.qk_heads) *
                                                        chunks);
    const unsigned value_blocks = static_cast<unsigned>(static_cast<std::int64_t>(args.value_heads) *
                                                        chunks);
    bool sm80_plus = false;
    if constexpr (kBuildAmpere || kBuildBlackwell) {
        const DeviceTier tier = current_device_tier();
        sm80_plus             = (tier == DeviceTier::Ampere || tier == DeviceTier::Blackwell);
    }
    // Deduplicate Q/K normalization and Q@K^T / K@K^T MMAs across value heads sharing a Q/K head
    // on sm_80+ once the reduced grid still fills >= 4 waves of SMs.
    const bool grouped = sm80_plus && args.value_heads > args.qk_heads &&
                         qk_blocks >= 4U * static_cast<unsigned>(sm_count);
    const unsigned blocks = grouped ? qk_blocks : value_blocks;
    // When the grid is small, give each row its own half-warp. A larger grid
    // benefits from reusing those lanes for two rows and fitting more blocks per SM.
    const auto launch = [&]<int Threads, bool Grouped>() {
        if (normalize_qk)
            prepare_kernel<true, Threads, Grouped><<<blocks, Threads, 0, stream>>>(args, qk,
                                                                                   control);
        else
            prepare_kernel<false, Threads, Grouped><<<blocks, Threads, 0, stream>>>(args, qk,
                                                                                    control);
    };
    if (grouped) {
        if constexpr (kBuildAmpere || kBuildBlackwell) {
            launch.template operator()<128, true>();
        }
    } else if (blocks <= 2U * static_cast<unsigned>(sm_count)) {
        launch.template operator()<256, false>();
    } else {
        launch.template operator()<128, false>();
    }
    CUDA_CHECK(cudaGetLastError());
}
} // namespace ninfer::ops::detail::gated_delta_net::two_stage
