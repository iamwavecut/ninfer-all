#pragma once

// PTQ1_0's vector products: one to eight q8 activation columns times a matrix of PrismML's ternary
// blocks (ggml-common.h block_ptq1_0). A lane takes whole 128-value blocks: its qs words hold their
// values in value order (word g of qs[0..15], digit t: values 16 t + 4 g ..; word g of qs[16..23]:
// values 80 + 8 t + 4 g ..), so walking a word's five base-3 digits in turn yields the words of the
// activation's four 32-value slices in turn, and no lane ever decodes a digit it does not use.
//
// On sm_80+, each warp stages its group chunks through a 7 KiB/CTA shared-memory buffer via
// coalesced 16-byte cp.async.cg (bypassing L1 so streaming weights never evict activations or alias
// fused gate/up rows across L1 sets; falling back to coalesced 4-byte cp.async.ca for non-16B
// aligned shapes or tails). Because gcd(7, 32) == 1, reading lane * 7 + i from shared memory is
// bank-conflict-free for every group size {8, 16, 32}. Pipelining cp.async across both block chunks
// and row-set iterations hides global latency without holding a next-block register buffer, and
// lazy unpacking of words 4..6 with fused dp4a keeps T=1 at <= 64 regs (8+ CTAs/SM on sm_86).

#include "ggml_bridge_vec_launch.cuh"
#include "../../../core/pdl_arch.cuh"

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::gguf::detail::ptq1 {

inline constexpr int kWarps           = 4;
inline constexpr int kJobsBlocksPerSm = 10;
inline constexpr int kBlockValues     = 128;
inline constexpr int kBlockBytes      = 28;
inline constexpr int kBlockWords      = kBlockBytes / 4;
inline constexpr int kMaxColumns      = 8;

__device__ __forceinline__ void cp_async_cg_16(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const std::uint32_t dst = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(gmem_src)
                 : "memory");
#else
    (void)smem_dst;
    (void)gmem_src;
#endif
}

__device__ __forceinline__ void cp_async_ca_4(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const std::uint32_t dst = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(dst), "l"(gmem_src)
                 : "memory");
#else
    (void)smem_dst;
    (void)gmem_src;
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
#endif
}

// The digits still to come of four bytes, each byte as ((byte * 3^t) mod 256) in a 16-bit lane:
// bytes 0 and 1 in `lo`, bytes 2 and 3 in `hi`. A lane times three stays below 2^16.
struct Walk {
    std::uint32_t lo, hi;
};

__device__ __forceinline__ Walk start(std::uint32_t word) {
    return {__byte_perm(word, 0, 0x4140), __byte_perm(word, 0, 0x4342)};
}

// The next digit {0, 1, 2} of each byte, in the bytes' order. `Last`: the walk ends here.
template <bool Last = false>
__device__ __forceinline__ std::uint32_t next(Walk& w) {
    const std::uint32_t lo = w.lo * 3u, hi = w.hi * 3u;
    if constexpr (!Last) {
        w.lo = lo & 0x00FF00FFu;
        w.hi = hi & 0x00FF00FFu;
    }
    return __byte_perm(lo, hi, 0x7531);
}

// Digits {0, 1, 2} as the signed bytes {-1, 0, 1}: no byte carries, since d + 0x7F <= 0x81.
__device__ __forceinline__ int to_signed(std::uint32_t digits) {
    return int((digits + 0x7F7F7F7Fu) ^ 0x80808080u);
}

__device__ __forceinline__ void load_block(const std::uint8_t* at, std::uint32_t (&w)[kBlockWords]) {
    const auto* words = reinterpret_cast<const unsigned int*>(at);
#pragma unroll
    for (int i = 0; i < kBlockWords; ++i) { w[i] = __ldg(words + i); }
}

__device__ __forceinline__ int component(const int4& v, int i) {
    return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}

// Whether each slice loads its own (d, sum) pair rather than taking it from one load of the block's
// four. Bonsai 2.5 PTQ1_0's short chats with no drafter, a slice's own pairs against a block's: RTX
// 5090 188.5 against 180.3 tok/s, RTX PRO 6000 187.6 against 186.6, RTX 4090 125.6 either way,
// RTX 3090 90.1 against 91.6.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
inline constexpr bool kSliceScales = true;
#else
inline constexpr bool kSliceScales = false;
#endif

template <int T>
__device__ __forceinline__ void load_plane(const VecArgs& p, int planes, int blk_index, int plane,
                                           int4 (&v)[T]) {
#pragma unroll
    for (int j = 0; j < T; ++j) {
        const auto* q = reinterpret_cast<const int4*>(p.qs + std::int64_t(j) * p.k) + blk_index;
        v[j]          = __ldg(q + plane * planes);
    }
}

template <bool Last, int T>
__device__ __forceinline__ void dot_a4(Walk (&a)[4], const int4 (&v)[T], int (&acc)[T]) {
    {
        const int w = int(next<Last>(a[0]));
#pragma unroll
        for (int j = 0; j < T; ++j) { acc[j] = ggml_cuda_dp4a(w, v[j].x, acc[j]); }
    }
    {
        const int w = int(next<Last>(a[1]));
#pragma unroll
        for (int j = 0; j < T; ++j) { acc[j] = ggml_cuda_dp4a(w, v[j].y, acc[j]); }
    }
    {
        const int w = int(next<Last>(a[2]));
#pragma unroll
        for (int j = 0; j < T; ++j) { acc[j] = ggml_cuda_dp4a(w, v[j].z, acc[j]); }
    }
    {
        const int w = int(next<Last>(a[3]));
#pragma unroll
        for (int j = 0; j < T; ++j) { acc[j] = ggml_cuda_dp4a(w, v[j].w, acc[j]); }
    }
}

template <int T>
__device__ __forceinline__ void dot_b4(Walk (&b)[2], const int4 (&v)[T], int (&acc)[T]) {
    {
        const int w = int(next(b[0]));
#pragma unroll
        for (int j = 0; j < T; ++j) { acc[j] = ggml_cuda_dp4a(w, v[j].x, acc[j]); }
    }
    {
        const int w = int(next(b[1]));
#pragma unroll
        for (int j = 0; j < T; ++j) { acc[j] = ggml_cuda_dp4a(w, v[j].y, acc[j]); }
    }
    {
        const int w = int(next(b[0]));
#pragma unroll
        for (int j = 0; j < T; ++j) { acc[j] = ggml_cuda_dp4a(w, v[j].z, acc[j]); }
    }
    {
        const int w = int(next(b[1]));
#pragma unroll
        for (int j = 0; j < T; ++j) { acc[j] = ggml_cuda_dp4a(w, v[j].w, acc[j]); }
    }
}

template <int T>
__device__ __forceinline__ void dot_tail4(Walk (&b)[2], std::uint32_t w6, const int4 (&v)[T],
                                          int (&acc)[T]) {
    {
        const int w = int(next<true>(b[0]));
#pragma unroll
        for (int j = 0; j < T; ++j) { acc[j] = ggml_cuda_dp4a(w, v[j].x, acc[j]); }
    }
    {
        const int w = int(next<true>(b[1]));
#pragma unroll
        for (int j = 0; j < T; ++j) { acc[j] = ggml_cuda_dp4a(w, v[j].y, acc[j]); }
    }
    std::uint32_t h        = __byte_perm(w6, 0, 0x4140);
    const std::uint32_t p0 = h * 3u;
    h                      = p0 & 0x00FF00FFu;
    const std::uint32_t p1 = h * 3u;
    h                      = p1 & 0x00FF00FFu;
    {
        const int w = int(__byte_perm(p0, p1, 0x7531));
#pragma unroll
        for (int j = 0; j < T; ++j) { acc[j] = ggml_cuda_dp4a(w, v[j].z, acc[j]); }
    }
    const std::uint32_t p2 = h * 3u;
    h                      = p2 & 0x00FF00FFu;
    const std::uint32_t p3 = h * 3u;
    {
        const int w = int(__byte_perm(p2, p3, 0x7531));
#pragma unroll
        for (int j = 0; j < T; ++j) { acc[j] = ggml_cuda_dp4a(w, v[j].w, acc[j]); }
    }
}

template <int T, int S>
__device__ __forceinline__ void slice_finish(const VecArgs& p, int planes, int blk_index,
                                             const int4 (&scales)[T], const int (&dot)[2][T],
                                             float (&part)[2][T]) {
#pragma unroll
    for (int j = 0; j < T; ++j) {
        int pair;
        if constexpr (kSliceScales) {
            pair = __ldg(reinterpret_cast<const int*>(p.ds) + std::int64_t(j) * 4 * planes +
                         4 * blk_index + S);
        } else {
            pair = component(scales[j], S);
        }
        const float d = __half2float(__ushort_as_half(static_cast<unsigned short>(pair & 0xFFFF)));
        const int sum = pair >> 16;
        part[0][j]    = fmaf(d, float(dot[0][j] - sum), part[0][j]);
        part[1][j]    = fmaf(d, float(dot[1][j] - sum), part[1][j]);
    }
}

// Compute all 4 slices of one block-pair with lazy unpacking of words 4..6 and split v0/v1 loads so
// a[2][4] dies before b[2][2] starts and only one 16-byte activation plane per column is live.
template <int T>
__device__ __forceinline__ void compute_block_pair(const VecArgs& p, int nb, int blk_index,
                                                   Walk (&a)[2][4],
                                                   const std::uint32_t (&tail)[2][3],
                                                   float (&acc)[2][T]) {
    float part[2][T];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
#pragma unroll
        for (int j = 0; j < T; ++j) { part[r][j] = 0.0f; }
    }
    int4 scales[T];
#pragma unroll
    for (int j = 0; j < T; ++j) {
        scales[j] = kSliceScales
                        ? make_int4(0, 0, 0, 0)
                        : __ldg(reinterpret_cast<const int4*>(p.ds) + std::int64_t(j) * nb +
                                blk_index);
    }

    // Slices 0 and 1: qs[0..15] digits 0..3.
    {
        int dot[2][T] = {};
        int4 v[T];
        load_plane<T>(p, nb, blk_index, 0, v);
        dot_a4<false, T>(a[0], v, dot[0]);
        dot_a4<false, T>(a[1], v, dot[1]);
        load_plane<T>(p, nb, blk_index, 1, v);
        dot_a4<false, T>(a[0], v, dot[0]);
        dot_a4<false, T>(a[1], v, dot[1]);
        slice_finish<T, 0>(p, nb, blk_index, scales, dot, part);
    }
    {
        int dot[2][T] = {};
        int4 v[T];
        load_plane<T>(p, nb, blk_index, 2, v);
        dot_a4<false, T>(a[0], v, dot[0]);
        dot_a4<false, T>(a[1], v, dot[1]);
        load_plane<T>(p, nb, blk_index, 3, v);
        dot_a4<false, T>(a[0], v, dot[0]);
        dot_a4<false, T>(a[1], v, dot[1]);
        slice_finish<T, 1>(p, nb, blk_index, scales, dot, part);
    }

    // Slice 2: qs[0..15] digit 4 (a[2][4] dies), then start b[2][2] from tail[r][0..1].
    Walk b[2][2];
    {
        int dot[2][T] = {};
        int4 v[T];
        load_plane<T>(p, nb, blk_index, 4, v);
        dot_a4<true, T>(a[0], v, dot[0]);
        dot_a4<true, T>(a[1], v, dot[1]);
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            b[r][0] = start(tail[r][0]);
            b[r][1] = start(tail[r][1]);
        }
        load_plane<T>(p, nb, blk_index, 5, v);
        dot_b4<T>(b[0], v, dot[0]);
        dot_b4<T>(b[1], v, dot[1]);
        slice_finish<T, 2>(p, nb, blk_index, scales, dot, part);
    }

    // Slice 3: qs[16..23] digits 2..4 + qh digits 0..3 from tail[r][2].
    {
        int dot[2][T] = {};
        int4 v[T];
        load_plane<T>(p, nb, blk_index, 6, v);
        dot_b4<T>(b[0], v, dot[0]);
        dot_b4<T>(b[1], v, dot[1]);
        load_plane<T>(p, nb, blk_index, 7, v);
        dot_tail4<T>(b[0], tail[0][2], v, dot[0]);
        dot_tail4<T>(b[1], tail[1][2], v, dot[1]);
        slice_finish<T, 3>(p, nb, blk_index, scales, dot, part);
    }

#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const float d =
            __half2float(__ushort_as_half(static_cast<unsigned short>(tail[r][2] >> 16)));
#pragma unroll
        for (int j = 0; j < T; ++j) { acc[r][j] = fmaf(d, part[r][j], acc[r][j]); }
    }
}

// Warps an SM below which a product's row sets take more lanes each.
inline constexpr int kMinWarpsPerSm = 6;
// Blocks a lane takes in turn above which a row set takes more lanes when the GPU is not already
// saturated with warps (RTX 3090: K = 17408 over 5120 rows, 7.8 warps/SM at g=8, takes 41.0 us
// against 35.8 at g=16; RTX 3060 already has 22.9 warps/SM at g=8 and keeps 100% lane efficiency).
inline constexpr int kMaxLaneBlocks       = 12;
inline constexpr int kSaturatedWarpsPerSm = 16;

// Lanes a row set takes: 8, doubled up to 32 (and at most the row's blocks). A product takes the
// same lanes alone and in a launch of several (jobs_launch), so its sums keep their bits.
[[nodiscard]] inline int group_lanes(int k, std::int64_t sets) {
    const int blocks          = k / kBlockValues;
    const std::int64_t sm     = device_facts().sm_count;
    const std::int64_t want   = std::int64_t(kMinWarpsPerSm) * sm;
    const std::int64_t filled = std::int64_t(kSaturatedWarpsPerSm) * sm;
    int group                 = 8;
    while (group < 32 && 2 * group <= blocks &&
           (sets * group / 32 < want ||
            (blocks > kMaxLaneBlocks * group &&
             (sets * group / 32 < filled || blocks % (2 * group) == 0)))) {
        group *= 2;
    }
    return group;
}

[[nodiscard]] __host__ __device__ inline int row_sets(int rows, bool fused) {
    return fused ? rows : (rows + 1) / 2;
}

template <bool Fused>
__device__ __forceinline__ void set_rows(const VecArgs& p, int set, int (&row)[2]) {
    if constexpr (Fused) {
        row[0] = set;
        row[1] = p.rows + set;
    } else {
        row[0] = 2 * set;
        row[1] = min(2 * set + 1, p.rows - 1);
    }
}

template <bool Fused>
__device__ __forceinline__ void prefetch_first_rows(const VecArgs& p, int block, int group) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int per  = 32 / group;
    const int sets = row_sets(p.rows, Fused);
    const int set0 = (block * kWarps + warp) * per;
    for (int set = set0; set < min(set0 + per, sets); ++set) {
        int row[2];
        set_rows<Fused>(p, set, row);
#    pragma unroll
        for (int r = 0; r < 2; ++r) {
            const std::uint8_t* base = p.weight + std::int64_t(row[r]) * p.row_bytes;
            for (std::int64_t o = std::int64_t(lane) * 128; o < p.row_bytes; o += 32 * 128) {
                asm volatile("prefetch.global.L2 [%0];" ::"l"(base + o));
            }
        }
    }
#else
    (void)p;
    (void)block;
    (void)group;
#endif
}

template <int Group>
__device__ __forceinline__ void issue_chunk(std::uint32_t (&smem_warp)[2][32 * kBlockWords],
                                            const std::uint8_t* base0, const std::uint8_t* base1,
                                            int b0, int nb, int group, int g_id, int q,
                                            bool aligned16) {
    const int blocks_left      = min(group, nb - b0);
    const int smem_off         = g_id * group * kBlockWords;
    const std::int64_t bo      = std::int64_t(b0) * kBlockBytes;
    const std::uint8_t* src[2] = {base0 + bo, base1 + bo};
    if (aligned16 && ((blocks_left & 3) == 0)) {
        const int n16 = (blocks_left * kBlockWords) >> 2;
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            std::uint32_t* dst = smem_warp[r] + smem_off;
            if (q < n16) { cp_async_cg_16(dst + 4 * q, src[r] + 16 * q); }
            if (q + group < n16) {
                cp_async_cg_16(dst + 4 * (q + group), src[r] + 16 * (q + group));
            }
        }
    } else {
        const int n4 = blocks_left * kBlockWords;
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            std::uint32_t* dst = smem_warp[r] + smem_off;
#pragma unroll
            for (int i = 0; i < kBlockWords; ++i) {
                const int idx = i * group + q;
                if (idx < n4) { cp_async_ca_4(dst + idx, src[r] + 4 * idx); }
            }
        }
    }
    cp_async_commit();
}

template <int T, bool Fused, int Group = 0>
__device__ __forceinline__ void rows(const VecArgs& p, int block, int blocks, int group_arg) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group = Group > 0 ? Group : group_arg;
    const int per   = Group > 0 ? (32 / Group) : (32 / group);
    const int q     = Group > 0 ? (lane & (Group - 1)) : (lane % group);
    const int g_id  = Group > 0 ? (lane >> (Group == 8 ? 3 : Group == 16 ? 4 : 5)) : (lane / group);
    const int nb    = p.k / kBlockValues;
    const int sets  = row_sets(p.rows, Fused);
    const int first_set0 = (block * kWarps + warp) * per;
    const int stride     = blocks * kWarps * per;
    if (first_set0 >= sets) { return; }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(16) std::uint32_t smem[kWarps][2][32 * kBlockWords];
    const bool aligned16 =
        ((reinterpret_cast<std::uintptr_t>(p.weight) & 15u) == 0u) && ((p.row_bytes & 15) == 0);

    int row[2];
    set_rows<Fused>(p, min(first_set0 + g_id, sets - 1), row);
    const std::uint8_t* base[2] = {p.weight + std::int64_t(row[0]) * p.row_bytes,
                                   p.weight + std::int64_t(row[1]) * p.row_bytes};
    issue_chunk<Group>(smem[warp], base[0], base[1], 0, nb, group, g_id, q, aligned16);

    for (int set0 = first_set0; set0 < sets; set0 += stride) {
        const int mine = set0 + g_id;
        float acc[2][T];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
#pragma unroll
            for (int j = 0; j < T; ++j) { acc[r][j] = 0.0f; }
        }
        const std::uint8_t* next_base[2] = {nullptr, nullptr};
        const bool has_next_set          = (set0 + stride < sets);
        for (int b0 = 0; b0 < nb; b0 += group) {
            cp_async_wait<0>();
            __syncwarp();
            const int b = b0 + q;
            Walk a[2][4];
            std::uint32_t tail[2][3];
            if (b < nb) {
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const std::uint32_t* s = smem[warp][r] + lane * kBlockWords;
#pragma unroll
                    for (int g = 0; g < 4; ++g) { a[r][g] = start(s[g]); }
                    tail[r][0] = s[4];
                    tail[r][1] = s[5];
                    tail[r][2] = s[6];
                }
            }
            __syncwarp();
            if (b0 + group < nb) {
                issue_chunk<Group>(smem[warp], base[0], base[1], b0 + group, nb, group, g_id, q,
                                   aligned16);
            } else if (has_next_set) {
                int nrow[2];
                set_rows<Fused>(p, min(set0 + stride + g_id, sets - 1), nrow);
                next_base[0] = p.weight + std::int64_t(nrow[0]) * p.row_bytes;
                next_base[1] = p.weight + std::int64_t(nrow[1]) * p.row_bytes;
                issue_chunk<Group>(smem[warp], next_base[0], next_base[1], 0, nb, group, g_id, q,
                                   aligned16);
            }
            if (b < nb) { compute_block_pair<T>(p, nb, b, a, tail, acc); }
        }
        base[0] = next_base[0];
        base[1] = next_base[1];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
#pragma unroll
            for (int j = 0; j < T; ++j) {
                if constexpr (Group > 0) {
#pragma unroll
                    for (int o = Group / 2; o > 0; o >>= 1) {
                        acc[r][j] += __shfl_xor_sync(0xFFFFFFFFu, acc[r][j], o);
                    }
                } else {
                    for (int o = group / 2; o > 0; o >>= 1) {
                        acc[r][j] += __shfl_xor_sync(0xFFFFFFFFu, acc[r][j], o);
                    }
                }
            }
        }
        if (mine >= sets) { continue; }
#pragma unroll
        for (int j = 0; j < T; ++j) {
            if ((Group > 0 ? (j & (Group - 1)) : (j % group)) != q) { continue; }
            if constexpr (Fused) {
                vec_store(p.out, mine, j, vec_gate(acc[0][j], p.out.activation) * acc[1][j]);
            } else {
                vec_store(p.out, 2 * mine, j, acc[0][j]);
                if (2 * mine + 1 < p.rows) { vec_store(p.out, 2 * mine + 1, j, acc[1][j]); }
            }
        }
    }
#else
    for (int set0 = first_set0; set0 < sets; set0 += stride) {
        const int mine = set0 + g_id;
        int row[2];
        set_rows<Fused>(p, min(mine, sets - 1), row);
        const std::uint8_t* base[2] = {p.weight + std::int64_t(row[0]) * p.row_bytes,
                                       p.weight + std::int64_t(row[1]) * p.row_bytes};
        float acc[2][T];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
#pragma unroll
            for (int j = 0; j < T; ++j) { acc[r][j] = 0.0f; }
        }
        std::uint32_t cur[2][kBlockWords];
        if (q < nb) {
#pragma unroll
            for (int r = 0; r < 2; ++r) { load_block(base[r] + std::int64_t(q) * kBlockBytes, cur[r]); }
        }
        for (int b = q; b < nb; b += group) {
            std::uint32_t nxt[2][kBlockWords];
            if (b + group < nb) {
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    load_block(base[r] + std::int64_t(b + group) * kBlockBytes, nxt[r]);
                }
            }
            Walk a[2][4];
            std::uint32_t tail[2][3];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
#pragma unroll
                for (int g = 0; g < 4; ++g) { a[r][g] = start(cur[r][g]); }
                tail[r][0] = cur[r][4];
                tail[r][1] = cur[r][5];
                tail[r][2] = cur[r][6];
            }
            compute_block_pair<T>(p, nb, b, a, tail, acc);
            if (b + group < nb) {
#pragma unroll
                for (int r = 0; r < 2; ++r) {
#pragma unroll
                    for (int i = 0; i < kBlockWords; ++i) { cur[r][i] = nxt[r][i]; }
                }
            }
        }
#pragma unroll
        for (int r = 0; r < 2; ++r) {
#pragma unroll
            for (int j = 0; j < T; ++j) {
                for (int o = group / 2; o > 0; o >>= 1) {
                    acc[r][j] += __shfl_xor_sync(0xFFFFFFFFu, acc[r][j], o);
                }
            }
        }
        if (mine >= sets) { continue; }
#pragma unroll
        for (int j = 0; j < T; ++j) {
            if (j % group != q) { continue; }
            if constexpr (Fused) {
                vec_store(p.out, mine, j, vec_gate(acc[0][j], p.out.activation) * acc[1][j]);
            } else {
                vec_store(p.out, 2 * mine, j, acc[0][j]);
                if (2 * mine + 1 < p.rows) { vec_store(p.out, 2 * mine + 1, j, acc[1][j]); }
            }
        }
    }
#endif
}

template <int T, bool Fused, int Group = 0>
__launch_bounds__(kWarps * 32, (T == 1 && Group > 0) ? 6 : 1) __global__ void kernel(VecArgs p,
                                                                                     int group) {
    if (p.prefetch) { prefetch_first_rows<Fused>(p, int(blockIdx.x), Group > 0 ? Group : group); }
    ninfer::pdl::arch_enter();
    rows<T, Fused, Group>(p, blockIdx.x, gridDim.x, group);
}

struct Groups {
    int lanes[kMaxVecJobs];
};

template <int T>
__launch_bounds__(kWarps * 32) __global__ void jobs_kernel(VecJobs p, Groups groups) {
    const int b = blockIdx.x;
    int j       = 0;
#pragma unroll
    for (int i = 1; i < kMaxVecJobs; ++i) {
        if (i < p.count && b >= p.first[i]) { j = i; }
    }
    VecArgs job = p.job[0];
    int first = p.first[0], last = p.first[1], group = groups.lanes[0];
#pragma unroll
    for (int i = 1; i < kMaxVecJobs; ++i) {
        if (i == j) {
            job   = p.job[i];
            first = p.first[i];
            last  = p.first[i + 1];
            group = groups.lanes[i];
        }
    }
    if (job.prefetch) { prefetch_first_rows<false>(job, b - first, group); }
    ninfer::pdl::arch_enter();
    rows<T, false, 0>(job, b - first, last - first, group);
}

template <class Kernel>
int resident_blocks(Kernel kernel) {
    int blocks = 0;
    check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, kWarps * 32, 0),
          "ptq1 vector occupancy");
    return std::max(blocks, 1);
}

[[nodiscard]] inline int launch_blocks(int rows, bool fused, int group) {
    const int per_block = kWarps * (32 / group);
    return (row_sets(rows, fused) + per_block - 1) / per_block;
}

template <int T, bool Fused, int Group>
void launch_group(const VecArgs& args, int group, cudaStream_t stream) {
    static const int resident = resident_blocks(kernel<T, Fused, Group>);
    const int blocks =
        std::min(launch_blocks(args.rows, Fused, group), resident * device_facts().sm_count);
    VecArgs a  = args;
    a.prefetch = ninfer::pdl::arch_dependent(stream);
    ninfer::pdl::launch_arch(blocks, kWarps * 32, 0, stream, kernel<T, Fused, Group>, a, group);
    check(cudaGetLastError(), "ptq1 vector product launch");
}

template <int T, bool Fused>
void launch(const VecArgs& args, cudaStream_t stream) {
    const int group = group_lanes(args.k, row_sets(args.rows, Fused));
    if constexpr (T <= 2) {
        switch (group) {
        case 8: return launch_group<T, Fused, 8>(args, 8, stream);
        case 16: return launch_group<T, Fused, 16>(args, 16, stream);
        default: return launch_group<T, Fused, 32>(args, 32, stream);
        }
    }
    return launch_group<T, Fused, 0>(args, group, stream);
}

template <int T>
void jobs_launch(const VecJobs& args, cudaStream_t stream) {
    static const int resident = resident_blocks(jobs_kernel<T>);
    int group[kMaxVecJobs]    = {};
    for (int i = 0; i < args.count; ++i) {
        group[i] = group_lanes(args.job[i].k, row_sets(args.job[i].rows, false));
    }
    const int budget    = kJobsBlocksPerSm * device_facts().sm_count;
    const int cap       = resident * device_facts().sm_count;
    const bool prefetch = ninfer::pdl::arch_dependent(stream);
    for (int begin = 0; begin < args.count;) {
        int end    = begin + 1;
        int blocks = launch_blocks(args.job[begin].rows, false, group[begin]);
        while (end < args.count) {
            const int more = launch_blocks(args.job[end].rows, false, group[end]);
            if (blocks + more > budget) { break; }
            blocks += more;
            ++end;
        }
        if (end - begin == 1) {
            launch<T, false>(args.job[begin], stream);
            begin = end;
            continue;
        }
        VecJobs part{};
        Groups lanes{};
        part.count            = end - begin;
        int want[kMaxVecJobs] = {}, total = 0;
        for (int i = 0; i < part.count; ++i) {
            part.job[i]          = args.job[begin + i];
            part.job[i].prefetch = prefetch;
            lanes.lanes[i]       = group[begin + i];
            want[i]              = launch_blocks(part.job[i].rows, false, lanes.lanes[i]);
            total += want[i];
        }
        part.first[0] = 0;
        for (int i = 0; i < part.count; ++i) {
            const int share = total <= cap ? want[i]
                                           : std::max(1, int(std::int64_t(want[i]) * cap / total));
            part.first[i + 1] = part.first[i] + share;
        }
        ninfer::pdl::launch_arch(part.first[part.count], kWarps * 32, 0, stream, jobs_kernel<T>,
                                 part, lanes);
        check(cudaGetLastError(), "ptq1 vector products launch");
        begin = end;
    }
}

template <int T>
void launch_columns(const VecJobs& args, bool fused, cudaStream_t stream) {
    if (fused) {
        launch<T, true>(args.job[0], stream);
    } else if (args.count > 1) {
        jobs_launch<T>(args, stream);
    } else {
        launch<T, false>(args.job[0], stream);
    }
}

} // namespace ninfer::ops::gguf::detail::ptq1
