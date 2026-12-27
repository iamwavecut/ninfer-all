#pragma once

// The columns (tokens) of one narrow hyper-connection product. A launch takes up to eight in
// registers. A wider one, for columns that keep a decode step's bits, takes them in groups of five
// to eight: it loads its weights once and multiplies them by every group in turn, each column in
// the order of a launch of its own.

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace ninfer::ops::detail {

inline constexpr int kGroupColumns = 8;

template <int T, bool Wide>
struct ColumnGroups {
    static constexpr int kGroup = T;
    static constexpr bool kWide = Wide;
    // A group's partial sums are read while the next group writes its own.
    static constexpr int kBuffers = Wide ? 2 : 1;
    int tokens                    = T;

    __device__ __forceinline__ int groups() const { return Wide ? (tokens + T - 1) / T : 1; }
    __device__ __forceinline__ int buffer(int group) const { return Wide ? group & 1 : 0; }
    // Column j of a group; the last group repeats its last column.
    __device__ __forceinline__ std::int64_t at(int group, int j) const {
        return Wide ? min(group * T + j, tokens - 1) : j;
    }
    __device__ __forceinline__ bool holds(int group, int j) const {
        return !Wide || group * T + j < tokens;
    }
    // A group's columns of `low` [Lowrank, tokens] in shared memory, over a CTA of `Threads`, the
    // vectors of four of `Parts` equal parts of a column taking turns (staged_vector).
    template <int Lowrank, int Parts, int Threads>
    __device__ __forceinline__ void stage(const float* low, int group, float* staged) const {
        constexpr int kVectors = Lowrank / 4;
        for (int i = threadIdx.x; i < T * kVectors; i += Threads) {
            std::int64_t from = i;
            if constexpr (Wide || Parts > 1) {
                const int j = i / kVectors, v = i % kVectors;
                from = at(group, j) * kVectors + v % Parts * (kVectors / Parts) + v / Parts;
            }
            reinterpret_cast<float4*>(staged)[i] = reinterpret_cast<const float4*>(low)[from];
        }
    }
};

// Where stage() puts vector v of a part: the lanes of a row, one a part, then read neighbouring
// vectors, which shared memory serves at once.
template <int Parts>
__device__ __forceinline__ int staged_vector(int part, int v) {
    return v * Parts + part;
}

// The N values (8, 16 or 32) of each lane summed over a warp, every value in the same order of
// lanes whatever N is: distances 4, 2, 1, 8, 16. Lane l < N holds the sum of value
// warp_sum_of<N>(l).
template <int N>
__device__ __forceinline__ float warp_sums(float (&v)[N], int lane) {
    constexpr int kDistances[5] = {4, 2, 1, 8, 16};
#pragma unroll
    for (int step = 0; step < 5; ++step) {
        const int distance = kDistances[step];
        const int n        = N >> (step + 1); // values kept
        if (n == 0) {
            v[0] += __shfl_xor_sync(0xffffffffu, v[0], distance);
            continue;
        }
        const bool high = (lane & distance) != 0;
#pragma unroll
        for (int i = 0; i < N / 2; ++i) {
            if (i >= n) { continue; }
            const float mine  = high ? v[i + n] : v[i];
            const float yours = high ? v[i] : v[i + n];
            v[i]              = mine + __shfl_xor_sync(0xffffffffu, yours, distance);
        }
    }
    return v[0];
}

template <int N>
__device__ __forceinline__ int warp_sum_of(int lane) {
    const int low = lane & 7;
    if constexpr (N == 8) { return low; }
    if constexpr (N == 16) { return 2 * low + (lane >> 3 & 1); }
    return 4 * low + 2 * (lane >> 3 & 1) + (lane >> 4 & 1);
}

// partial[r][j] = values[r][j] summed over the warp, every sum in the order of warp_sums.
template <int Rows, int T>
__device__ __forceinline__ void store_warp_sums(const float (&values)[Rows][T],
                                                float (&partial)[Rows][T], int lane) {
    constexpr int kValues = Rows * T <= 8 ? 8 : Rows * T <= 16 ? 16 : 32;
    static_assert(Rows * T <= 32);
    float sums[kValues] = {};
#pragma unroll
    for (int i = 0; i < Rows * T; ++i) { sums[i] = values[i / T][i % T]; }
    const float sum = warp_sums<kValues>(sums, lane);
    const int value = warp_sum_of<kValues>(lane);
    if (lane < kValues && value < Rows * T) { partial[value / T][value % T] = sum; }
}

template <class F> void with_columns(int tokens, F&& f) {
    const auto wide = [&](auto t) { f(ColumnGroups<decltype(t)::value, true>{tokens}); };
    switch (tokens) {
    case 1: return f(ColumnGroups<1, false>{});
    case 2: return f(ColumnGroups<2, false>{});
    case 3: return f(ColumnGroups<3, false>{});
    case 4: return f(ColumnGroups<4, false>{});
    case 5: return f(ColumnGroups<5, false>{});
    case 6: return f(ColumnGroups<6, false>{});
    case 7: return f(ColumnGroups<7, false>{});
    case 8: return f(ColumnGroups<8, false>{});
    default: break;
    }
    if (tokens < 1) { throw std::invalid_argument("hyper_connection: tokens must be positive"); }
    const int groups = (tokens + kGroupColumns - 1) / kGroupColumns;
    switch ((tokens + groups - 1) / groups) {
    case 5: return wide(std::integral_constant<int, 5>{});
    case 6: return wide(std::integral_constant<int, 6>{});
    case 7: return wide(std::integral_constant<int, 7>{});
    default: return wide(std::integral_constant<int, 8>{});
    }
}

} // namespace ninfer::ops::detail
