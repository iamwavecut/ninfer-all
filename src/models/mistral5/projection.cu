// The BF16 projections of a few tokens: several matrices with one input in one launch, so that a
// decode step streams a layer's weights without a launch's ramp for each matrix.
#include "models/mistral5/device_math.cuh"

#include "core/device_launch.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace ninfer::models::mistral5::kernels {
namespace {

constexpr int kRows = 32, kWarpRows = 4, kChunk = 256; // a block's rows, a warp's, a load's columns

struct Parts {
    Projection at[projection_parts];
    int count = 0;
};

// Block b: 32 rows of one matrix. Warp w holds four of them, each as 32 partial FP32 sums; lane l
// multiplies columns 8 l .. 8 l + 7 of every 256, the next 256 already on their way.
template <int N>
__global__ void __launch_bounds__(256)
    project_kernel(Parts parts, const B* __restrict__ x, int cols, int n) {
    int tile = blockIdx.x, which = 0;
    while (tile >= (parts.at[which].rows + kRows - 1) / kRows) {
        tile -= (parts.at[which++].rows + kRows - 1) / kRows;
    }
    const Projection& part = parts.at[which];
    const int lane = threadIdx.x & 31, first = tile * kRows + (threadIdx.x >> 5) * kWarpRows;
    const int chunks = cols / kChunk;
    const auto* w    = reinterpret_cast<const uint4*>(static_cast<const B*>(part.weights) +
                                                      std::int64_t(first) * cols) +
                    lane;
    const auto* v = reinterpret_cast<const uint4*>(x) + lane;

    struct Chunk {
        uint4 w[kWarpRows], x[N];
    };

    const auto load = [&](Chunk& z, int c) {
        if (c >= chunks) { return; }
#pragma unroll
        for (int r = 0; r < kWarpRows; ++r) {
            if (first + r < part.rows) { z.w[r] = w[r * (cols / 8) + 32 * c]; }
        }
#pragma unroll
        for (int t = 0; t < N; ++t) {
            if (t < n) { z.x[t] = v[t * (cols / 8) + 32 * c]; }
        }
    };
    float sum[kWarpRows][N] = {};
    Chunk even{}, odd{};
    const auto add = [&](const Chunk& z, int c) {
        if (c >= chunks) { return; }
#pragma unroll
        for (int r = 0; r < kWarpRows; ++r) {
            const float2 a = pair_of(z.w[r].x), b = pair_of(z.w[r].y), d = pair_of(z.w[r].z),
                         e = pair_of(z.w[r].w);
#pragma unroll
            for (int t = 0; t < N; ++t) {
                const float2 p = pair_of(z.x[t].x), q = pair_of(z.x[t].y), s = pair_of(z.x[t].z),
                             u = pair_of(z.x[t].w);
                float f        = sum[r][t];
                f = fmaf(a.x, p.x, f), f = fmaf(a.y, p.y, f);
                f = fmaf(b.x, q.x, f), f = fmaf(b.y, q.y, f);
                f = fmaf(d.x, s.x, f), f = fmaf(d.y, s.y, f);
                f = fmaf(e.x, u.x, f), f = fmaf(e.y, u.y, f);
                sum[r][t] = f;
            }
        }
    };
    load(even, 0);
    load(odd, 1);
    for (int c = 0; c < chunks; c += 2) {
        Chunk now = even;
        load(even, c + 2);
        add(now, c);
        now = odd;
        load(odd, c + 3);
        add(now, c + 1);
    }
#pragma unroll
    for (int r = 0; r < kWarpRows; ++r) {
#pragma unroll
        for (int t = 0; t < N; ++t) {
            const float z = warp_sum(sum[r][t]);
            if (lane || t >= n || first + r >= part.rows) { continue; }
            const std::int64_t at = std::int64_t(t) * part.rows + first + r;
            if (part.fp32) {
                static_cast<float*>(part.out)[at] = z;
            } else {
                static_cast<B*>(part.out)[at] = __float2bfloat16_rn(z);
            }
        }
    }
}

} // namespace

void project(const Projection* list, int count, const B* x, int cols, int n, cudaStream_t stream) {
    if (count < 1 || count > projection_parts || n < 1 || n > projection_tokens || cols % kChunk) {
        throw std::logic_error("Mistral 5 projections: invalid shape");
    }
    Parts parts;
    parts.count = count;
    int blocks  = 0;
    for (int i = 0; i < count; ++i) {
        parts.at[i] = list[i];
        blocks += (list[i].rows + kRows - 1) / kRows;
    }
    if (n == 1) {
        project_kernel<1><<<blocks, 256, 0, stream>>>(parts, x, cols, n);
    } else if (n == 2) {
        project_kernel<2><<<blocks, 256, 0, stream>>>(parts, x, cols, n);
    } else if (n <= 4) {
        project_kernel<4><<<blocks, 256, 0, stream>>>(parts, x, cols, n);
    } else {
        project_kernel<8><<<blocks, 256, 0, stream>>>(parts, x, cols, n);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::models::mistral5::kernels
