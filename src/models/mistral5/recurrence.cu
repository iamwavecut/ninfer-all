// The recurrent mixer over a prompt chunk: its causal convolutions in time segments, and its three
// Householder updates a token as one affine map per head and kSpan tokens.
//
// A token turns a head's state S [value][key] into S <- g S, then three times
// S <- S + b (v - S k) k^T / |k|. Over a span of tokens that is S <- S M^T + N with M [key][key]
// and N [key][value] free of S, so every span finds its M and N at once by running the updates on
// the columns of [I | 0] (transition_kernel). pass_kernel then takes the state through the spans in
// order, keeping what each one starts from, and output_kernel reruns every span on its own state to
// read the tokens' outputs. All of it is FP32, as the one-token-at-a-time delta_kernel.
#include "models/mistral5/device_math.cuh"

#include "core/device_launch.h"

#include <algorithm>
#include <cstdint>

namespace ninfer::models::mistral5::kernels {
namespace {

constexpr int kSpan = 64, kSegment = 64, kColumns = key + value, kStrip = 16;

// The raw rows before each segment of [history | x], and the last three of it: what a segment's
// first tokens convolve with, taken before the segments overwrite x.
template <int Dim>
__global__ void boundary_kernel(const B* x, const B* past, B* edges, int n) {
    const int begin = min(int(blockIdx.x) * kSegment, n), row = begin - 3 + int(blockIdx.y);
    const auto* from =
        reinterpret_cast<const unsigned*>(row < 0 ? past + (row + 3) * Dim : x + row * Dim);
    auto* to = reinterpret_cast<unsigned*>(edges + (3 * blockIdx.x + blockIdx.y) * Dim);
    for (int i = threadIdx.x; i < Dim / 2; i += blockDim.x) { to[i] = from[i]; }
}

// Block (c, s): 512 channels of segment s, eight tokens of raw rows read ahead of their outputs.
template <int Dim>
__global__ void segment_kernel(B* x, Weight weights, const B* edges, B* past, int n) {
    constexpr int kAhead = 8;
    const int pair = blockIdx.x * 256 + threadIdx.x, segment = blockIdx.y;
    if (pair >= Dim / 2) { return; }
    const int first = segment * kSegment, last = min(n, first + kSegment);
    const auto* edge = reinterpret_cast<const unsigned*>(edges) + pair;
    float2 w[4], u[3];
    const uint4 bits = static_cast<const uint4*>(weights)[pair]; // channel 2 pair, then 2 pair + 1
    const float2 a = pair_of(bits.x), b = pair_of(bits.y), c = pair_of(bits.z), d = pair_of(bits.w);
    w[0] = {a.x, c.x}, w[1] = {a.y, c.y}, w[2] = {b.x, d.x}, w[3] = {b.y, d.y};
#pragma unroll
    for (int i = 0; i < 3; ++i) { u[i] = pair_of(edge[(3 * segment + i) * (Dim / 2)]); }
    auto* rows = reinterpret_cast<unsigned*>(x) + pair;
    for (int t = first; t < last; t += kAhead) {
        unsigned raw[kAhead];
#pragma unroll
        for (int i = 0; i < kAhead; ++i) {
            raw[i] = t + i < last ? rows[std::int64_t(t + i) * (Dim / 2)] : 0;
        }
#pragma unroll
        for (int i = 0; i < kAhead; ++i) {
            const float2 z = pair_of(raw[i]);
            const float p  = w[0].x * u[0].x + w[1].x * u[1].x + w[2].x * u[2].x + w[3].x * z.x;
            const float q  = w[0].y * u[0].y + w[1].y * u[1].y + w[2].y * u[2].y + w[3].y * z.y;
            if (t + i < last) {
                rows[std::int64_t(t + i) * (Dim / 2)] = pack(p * sigmoid(p), q * sigmoid(q));
            }
            u[0] = u[1], u[1] = u[2], u[2] = z;
        }
    }
    if (last == n) {
        const int end = (n + kSegment - 1) / kSegment;
        auto* out     = reinterpret_cast<unsigned*>(past) + pair;
#pragma unroll
        for (int i = 0; i < 3; ++i) { out[i * (Dim / 2)] = edge[(3 * end + i) * (Dim / 2)]; }
    }
}

// Block (head, span). Without Output, thread c holds column c of [M | N], starting from [I | 0];
// with it, thread v holds row v of the span's state and reads the tokens' outputs. A token's three
// raw keys reach shared memory while the token before runs. One block an SM: without that bound
// ptxas gives Pascal's threads 32 registers for the column and keeps the rest in local memory.
template <class G, bool Output>
__global__ void __launch_bounds__(Output ? value : kColumns, 1)
    transition_kernel(Delta d, Weight a_log, Weight dt, float* states, float* maps, int n) {
    constexpr int heads = G::heads;
    constexpr int kThreads = Output ? value : kColumns, kWords = 3 * (key / 2) / kThreads;
    __shared__ __align__(16) float ks[2][3][key];
    __shared__ __align__(16) float qs[Output ? 2 : 1][Output ? key : 4];
    __shared__ float squares[2][4][2];
    const int h = blockIdx.x, span = blockIdx.y, tid = threadIdx.x;
    const int first = span * kSpan, last = min(n, first + kSpan);
    const int v_row  = Output ? tid : tid - key;
    const float rate = get(a_log, h), bias = get(dt, h);
    float s[key];
    if constexpr (Output) {
        const auto* from = reinterpret_cast<const float4*>(
            states + (std::int64_t(span * heads + h) * value + tid) * key);
#pragma unroll
        for (int i = 0; i < key / 4; ++i) {
            const float4 f = from[i];
            s[4 * i] = f.x, s[4 * i + 1] = f.y, s[4 * i + 2] = f.z, s[4 * i + 3] = f.w;
        }
    } else {
#pragma unroll
        for (int i = 0; i < key; ++i) { s[i] = i == tid ? 1.f : 0.f; }
    }

    struct Token {
        unsigned k[kWords], q;
        B v[3], beta[3], decay;
    };

    const auto fetch_keys = [&](Token& z, int t) {
        if (t >= last) { return; }
        const std::int64_t th = t * heads + h;
        const auto* k         = reinterpret_cast<const unsigned*>(d.k + th * 3 * key);
#pragma unroll
        for (int i = 0; i < kWords; ++i) { z.k[i] = k[i * kThreads + tid]; }
        if constexpr (Output) { z.q = reinterpret_cast<const unsigned*>(d.q + th * key)[tid]; }
    };
    const auto fetch_scalars = [&](Token& z, int t) {
        if (t >= last) { return; }
        const std::int64_t th = t * heads + h;
#pragma unroll
        for (int r = 0; r < 3; ++r) {
            z.beta[r] = d.beta[3 * th + r];
            if (v_row >= 0) { z.v[r] = d.v[(3 * th + r) * value + v_row]; }
        }
        z.decay = d.decay[th];
    };
    // Two values a thread: 64 threads a key, whose two warps leave the two halves of its square.
    const auto stage = [&](const Token& z, int at) {
#pragma unroll
        for (int i = 0; i < kWords; ++i) {
            const int word = i * kThreads + tid, r = word / (key / 2), c = word % (key / 2);
            const float2 f                                = pair_of(z.k[i]);
            *reinterpret_cast<float2*>(&ks[at][r][2 * c]) = f;
            const float sum                               = warp_sum(f.x * f.x + f.y * f.y);
            if (!(tid & 31)) { squares[at][r][c / 32] = sum; }
        }
        if constexpr (Output) {
            const float2 f                               = pair_of(z.q);
            *reinterpret_cast<float2*>(&qs[at][2 * tid]) = f;
            const float sum                              = warp_sum(f.x * f.x + f.y * f.y);
            if (!(tid & 31)) { squares[at][3][tid / 32] = sum; }
        }
    };
    const auto run = [&](Token& z, int t) {
        const int at = t & 1;
        // The caller staged token t. Its scalars stay in this thread's registers.
        const float decay = decay_of<G>(__bfloat162float(z.decay), rate, bias);
#pragma unroll
        for (int i = 0; i < key; ++i) { s[i] *= decay; }
#pragma unroll 1
        for (int r = 0; r < 3; ++r) {
            const float inv = rsqrtf(squares[at][r][0] + squares[at][r][1] + 1e-6f);
            float dot       = 0.f;
#pragma unroll
            for (int i = 0; i < key; i += 4) {
                const float4 f = *reinterpret_cast<const float4*>(&ks[at][r][i]);
                dot            = fmaf(f.x, s[i], dot);
                dot            = fmaf(f.y, s[i + 1], dot);
                dot            = fmaf(f.z, s[i + 2], dot);
                dot            = fmaf(f.w, s[i + 3], dot);
            }
            const B target    = r == 0 ? z.v[0] : r == 1 ? z.v[1] : z.v[2];
            const B gate      = r == 0 ? z.beta[0] : r == 1 ? z.beta[1] : z.beta[2];
            const float err   = (v_row >= 0 ? __bfloat162float(target) : 0.f) - dot * inv;
            const float scale = sigmoid(__bfloat162float(gate)) * err * inv;
#pragma unroll
            for (int i = 0; i < key; i += 4) {
                const float4 f = *reinterpret_cast<const float4*>(&ks[at][r][i]);
                s[i]           = fmaf(scale, f.x, s[i]);
                s[i + 1]       = fmaf(scale, f.y, s[i + 1]);
                s[i + 2]       = fmaf(scale, f.z, s[i + 2]);
                s[i + 3]       = fmaf(scale, f.w, s[i + 3]);
            }
        }
        if constexpr (Output) {
            float dot = 0.f;
#pragma unroll
            for (int i = 0; i < key; i += 4) {
                const float4 f = *reinterpret_cast<const float4*>(&qs[at][i]);
                dot            = fmaf(f.x, s[i], dot);
                dot            = fmaf(f.y, s[i + 1], dot);
                dot            = fmaf(f.z, s[i + 2], dot);
                dot            = fmaf(f.w, s[i + 3], dot);
            }
            const float square = squares[at][3][0] + squares[at][3][1];
            d.out[std::int64_t(t * heads + h) * value + tid] =
                __float2bfloat16_rn(dot * rsqrtf(key * (square + 1e-6f)));
        }
    };
    // Tokens alternate between two register sets and two buffers. A set's keys load from the moment
    // it was last staged, two tokens ahead, and its scalars from its last run.
    Token even{}, odd{};
    fetch_keys(even, first);
    fetch_keys(odd, first + 1);
    fetch_scalars(even, first);
    fetch_scalars(odd, first + 1);
    static_assert(kSpan % 2 == 0);
    stage(even, 0);
    fetch_keys(even, first + 2);
    for (int t = first; t < last; t += 2) {
        if (t + 1 < last) {
            stage(odd, 1);
            fetch_keys(odd, t + 3);
        }
        __syncthreads(); // both tokens' keys are in place
        run(even, t);
        fetch_scalars(even, t + 2);
        if (t + 1 < last) {
            run(odd, t + 1);
            fetch_scalars(odd, t + 3);
        }
        __syncthreads(); // every thread has read both
        if (t + 2 < last) {
            stage(even, 0);
            fetch_keys(even, t + 4);
        }
    }
    if constexpr (!Output) {
        auto* to = reinterpret_cast<float4*>(
            maps + (std::int64_t(span * heads + h) * kColumns + tid) * key);
#pragma unroll
        for (int i = 0; i < key / 4; ++i) {
            to[i] = make_float4(s[4 * i], s[4 * i + 1], s[4 * i + 2], s[4 * i + 3]);
        }
    }
}

// Block (head, strip): kStrip rows of the head's state through the spans in order, S[v] <-
// N[v] + sum_j S[v][j] M[j]. Thread (v, g) keeps eight keys of row v. M's rows pass through shared
// memory 32 at a time, the next ones and the next span's N already on their way.
template <class G>
__global__ void __launch_bounds__(kStrip* key / 8)
    pass_kernel(float* state, float* states, const float* maps, int spans) {
    constexpr int heads = G::heads;
    constexpr int kRows = 32, kThreads = kStrip * key / 8, kPieces = key / kRows;
    constexpr int kLoads = kRows * key / 4 / kThreads;
    __shared__ __align__(16) float ss[kStrip][key];
    __shared__ __align__(16) float ms[kRows][key];
    const int h = blockIdx.x, strip = blockIdx.y * kStrip, tid = threadIdx.x;
    const int v = tid / (key / 8), g = tid % (key / 8);
    auto* own          = reinterpret_cast<float4*>(state + ((h * value + strip + v) * key + 8 * g));
    const auto map_row = [&](int span, int row) {
        return maps + (std::int64_t(span * heads + h) * kColumns + row) * key;
    };
    float4 rows[kLoads], n0, n1;
    const auto fetch_rows = [&](int piece) { // of every span's kPieces
        if (piece >= spans * kPieces) { return; }
        const auto* from =
            reinterpret_cast<const float4*>(map_row(piece / kPieces, piece % kPieces * kRows));
#pragma unroll
        for (int i = 0; i < kLoads; ++i) { rows[i] = from[i * kThreads + tid]; }
    };
    const auto fetch_offset = [&](int span) {
        if (span >= spans) { return; }
        const auto* from = reinterpret_cast<const float4*>(map_row(span, key + strip + v) + 8 * g);
        n0 = from[0], n1 = from[1];
    };
    float4 a = own[0], b = own[1];
    fetch_rows(0);
    fetch_offset(0);
    for (int span = 0; span < spans; ++span) {
        auto* keep = reinterpret_cast<float4*>(
            states + (std::int64_t(span * heads + h) * value + strip + v) * key + 8 * g);
        keep[0] = a, keep[1] = b;
        *reinterpret_cast<float4*>(&ss[v][8 * g])     = a;
        *reinterpret_cast<float4*>(&ss[v][8 * g + 4]) = b;
        a = n0, b = n1;
        fetch_offset(span + 1);
#pragma unroll 1
        for (int piece = 0; piece < kPieces; ++piece) {
#pragma unroll
            for (int i = 0; i < kLoads; ++i) {
                reinterpret_cast<float4*>(ms)[i * kThreads + tid] = rows[i];
            }
            __syncthreads(); // the rows are in place, and with the first of them the state
            fetch_rows(span * kPieces + piece + 1);
#pragma unroll
            for (int j = 0; j < kRows; j += 4) {
                const float4 w   = *reinterpret_cast<const float4*>(&ss[v][piece * kRows + j]);
                const float c[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float4 p = *reinterpret_cast<const float4*>(&ms[j + i][8 * g]);
                    const float4 q = *reinterpret_cast<const float4*>(&ms[j + i][8 * g + 4]);
                    a.x = fmaf(c[i], p.x, a.x), a.y = fmaf(c[i], p.y, a.y);
                    a.z = fmaf(c[i], p.z, a.z), a.w = fmaf(c[i], p.w, a.w);
                    b.x = fmaf(c[i], q.x, b.x), b.y = fmaf(c[i], q.y, b.y);
                    b.z = fmaf(c[i], q.z, b.z), b.w = fmaf(c[i], q.w, b.w);
                }
            }
            __syncthreads();
        }
    }
    own[0] = a, own[1] = b;
}

template <int Dim>
B* convolve(B* x, Weight weights, B* past, B* edges, int n, cudaStream_t stream) {
    const int segments = (n + kSegment - 1) / kSegment;
    boundary_kernel<Dim><<<dim3(segments + 1, 3), 256, 0, stream>>>(x, past, edges, n);
    segment_kernel<Dim>
        <<<dim3((Dim / 2 + 255) / 256, segments), 256, 0, stream>>>(x, weights, edges, past, n);
    return edges + std::int64_t(3 * (segments + 1)) * Dim;
}

} // namespace

template <class G>
std::size_t span_workspace_bytes(int n) {
    const std::size_t spans = (n + kSpan - 1) / kSpan, segments = (n + kSegment - 1) / kSegment;
    return 256 + std::max(std::size_t(history<G>) * (segments + 1) * sizeof(B),
                          spans * G::heads * key * (kColumns + value) * sizeof(float));
}

template <class G>
void delta_spans(const Layer& l, Delta d, B* conv, float* state, void* workspace, int n,
                 cudaStream_t stream) {
    constexpr int q = G::heads * key, k = 3 * q, v = 3 * G::heads * value;
    const auto base = (reinterpret_cast<std::uintptr_t>(workspace) + 255) / 256 * 256;
    B* edges        = reinterpret_cast<B*>(base);
    edges           = convolve<q>(d.q, l.q_conv, conv, edges, n, stream);
    edges           = convolve<k>(d.k, l.k_conv, conv + 3 * q, edges, n, stream);
    (void)convolve<v>(d.v, l.v_conv, conv + 3 * (q + k), edges, n, stream);
    const int spans = (n + kSpan - 1) / kSpan;
    auto* states    = reinterpret_cast<float*>(base);
    auto* maps      = states + std::int64_t(spans) * state_values<G>;
    transition_kernel<G, false>
        <<<dim3(G::heads, spans), kColumns, 0, stream>>>(d, l.a_log, l.dt, states, maps, n);
    pass_kernel<G><<<dim3(G::heads, value / kStrip), kStrip * key / 8, 0, stream>>>(
        state, states, maps, spans);
    transition_kernel<G, true>
        <<<dim3(G::heads, spans), value, 0, stream>>>(d, l.a_log, l.dt, states, maps, n);
    CUDA_CHECK(cudaGetLastError());
}

template std::size_t span_workspace_bytes<Nano>(int);
template std::size_t span_workspace_bytes<Flash>(int);
template void delta_spans<Nano>(const Layer&, Delta, B*, float*, void*, int, cudaStream_t);
template void delta_spans<Flash>(const Layer&, Delta, B*, float*, void*, int, cudaStream_t);

} // namespace ninfer::models::mistral5::kernels
