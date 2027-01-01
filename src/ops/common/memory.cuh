#pragma once

#include "ops/common/sm70_emulation.cuh"

#include <cuda_pipeline.h>
#include <cuda_runtime.h>

namespace ninfer::ops {

enum class Cache { ca, cg };

template <class V, class T>
__device__ __forceinline__ V load_vec(const T* ptr) {
    static_assert(sizeof(V) == 1 || sizeof(V) == 2 || sizeof(V) == 4 || sizeof(V) == 8 ||
                  sizeof(V) == 16);
    return *reinterpret_cast<const V*>(ptr);
}

template <class V, class T>
__device__ __forceinline__ V load_ldg(const T* ptr) {
    static_assert(sizeof(V) == 1 || sizeof(V) == 2 || sizeof(V) == 4 || sizeof(V) == 8 ||
                  sizeof(V) == 16);
    return __ldg(reinterpret_cast<const V*>(ptr));
}

template <class T, class V>
__device__ __forceinline__ void store_vec(T* ptr, V value) {
    static_assert(sizeof(V) == 1 || sizeof(V) == 2 || sizeof(V) == 4 || sizeof(V) == 8 ||
                  sizeof(V) == 16);
    *reinterpret_cast<V*>(ptr) = value;
}

// Reads of data that a step reads once (weights): on Ada the line is the first to leave L2, so what
// the step reads again stays there. Other cards read as usual. With Muse Glimmer in NVFP4 an
// RTX 4090 drafts 2.4% to 3.0% faster this way, an RTX 3090 gains nothing, and on an RTX 5090 four
// requests without drafts take 4.2% longer a token. Cards before sm_80 have no such reads.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
#    define NINFER_EVICT_FIRST_READS 1
#endif
#if defined(NINFER_EVICT_FIRST_READS)
__device__ __forceinline__ unsigned long long evict_first_policy() {
    unsigned long long policy;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    return policy;
}
#endif

template <class V, Cache Policy = Cache::ca, class T>
__device__ __forceinline__ V load_once(const T* ptr) {
    static_assert(sizeof(V) == 1 || sizeof(V) == 4 || sizeof(V) == 8 || sizeof(V) == 16);
#if !defined(NINFER_EVICT_FIRST_READS)
    return load_vec<V>(ptr);
#else
    alignas(16) unsigned words[(sizeof(V) + 3) / 4];
    const unsigned long long policy = evict_first_policy();
#    define NINFER_LOAD_ONCE(type, operands, ...)                                                  \
        if constexpr (Policy == Cache::cg) {                                                       \
            asm volatile("ld.global.cg.L2::cache_hint." type " " operands ";"                      \
                         : __VA_ARGS__                                                             \
                         : "l"(ptr), "l"(policy));                                                 \
        } else {                                                                                   \
            asm volatile("ld.global.L2::cache_hint." type " " operands ";"                         \
                         : __VA_ARGS__                                                             \
                         : "l"(ptr), "l"(policy));                                                 \
        }
    if constexpr (sizeof(V) == 1) {
        NINFER_LOAD_ONCE("u8", "%0, [%1], %2", "=r"(words[0]))
        return static_cast<V>(words[0]);
    } else {
        if constexpr (sizeof(V) == 4) {
            NINFER_LOAD_ONCE("u32", "%0, [%1], %2", "=r"(words[0]))
        } else if constexpr (sizeof(V) == 8) {
            NINFER_LOAD_ONCE("v2.u32", "{%0, %1}, [%2], %3", "=r"(words[0]), "=r"(words[1]))
        } else {
            NINFER_LOAD_ONCE("v4.u32", "{%0, %1, %2, %3}, [%4], %5", "=r"(words[0]), "=r"(words[1]),
                             "=r"(words[2]), "=r"(words[3]))
        }
        return *reinterpret_cast<const V*>(words);
    }
#    undef NINFER_LOAD_ONCE
#endif
}

__device__ __forceinline__ unsigned smem_addr(const void* ptr) {
    return static_cast<unsigned>(__cvta_generic_to_shared(ptr));
}

// A global load under the cache policy a cp.async of that policy takes, for code that stages
// through registers where cp.async is absent.
template <class V, Cache Policy>
__device__ __forceinline__ V load_global(const void* gmem_src) {
    if constexpr (Policy == Cache::cg) {
        return __ldcg(static_cast<const V*>(gmem_src));
    } else {
        return __ldca(static_cast<const V*>(gmem_src));
    }
}

// Volta and Turing have no cp.async (sm_80): each copy completes before the call returns
// (pre_sm80.cuh), with the same cache policy and zero fill, and cp_commit/cp_wait are empty.
// Multi-stage rings stay correct there but hide no latency.

template <int Bytes, Cache Policy = Cache::ca>
__device__ __forceinline__ void cp_async(void* smem_dst, const void* gmem_src) {
    static_assert(Bytes == 4 || Bytes == 8 || Bytes == 16, "cp_async supports 4, 8, or 16 bytes");
    static_assert(Policy == Cache::ca || Bytes == 16, "cp.async.cg requires a 16-byte copy");
#if defined(NINFER_PRE_SM80_DEVICE)
    pre_sm80::copy_to_shared<Bytes, Policy == Cache::cg>(smem_dst, gmem_src);
#else
    if constexpr (Policy == Cache::cg) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                     :
                     : "r"(smem_addr(smem_dst)), "l"(gmem_src));
    } else {
        asm volatile("cp.async.ca.shared.global [%0], [%1], %2;\n"
                     :
                     : "r"(smem_addr(smem_dst)), "l"(gmem_src), "n"(Bytes));
    }
#endif
}

// cp_async of data that a step reads once (see load_once).
template <int Bytes, Cache Policy = Cache::ca>
__device__ __forceinline__ void cp_async_once(void* smem_dst, const void* gmem_src) {
#if !defined(NINFER_EVICT_FIRST_READS)
    cp_async<Bytes, Policy>(smem_dst, gmem_src);
#else
    static_assert(Bytes == 4 || Bytes == 8 || Bytes == 16, "cp_async supports 4, 8, or 16 bytes");
    static_assert(Policy == Cache::ca || Bytes == 16, "cp.async.cg requires a 16-byte copy");
    if constexpr (Policy == Cache::cg) {
        asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"
                     :
                     : "r"(smem_addr(smem_dst)), "l"(gmem_src), "l"(evict_first_policy()));
    } else {
        asm volatile("cp.async.ca.shared.global.L2::cache_hint [%0], [%1], %2, %3;\n"
                     :
                     : "r"(smem_addr(smem_dst)), "l"(gmem_src), "n"(Bytes),
                       "l"(evict_first_policy()));
    }
#endif
}

template <int Bytes, Cache Policy = Cache::ca>
__device__ __forceinline__ void cp_async_zfill(void* smem_dst, const void* gmem_src,
                                               int src_bytes) {
    static_assert(Bytes == 4 || Bytes == 8 || Bytes == 16,
                  "cp_async_zfill supports 4, 8, or 16 bytes");
    static_assert(Policy == Cache::ca || Bytes == 16, "cp.async.cg requires a 16-byte copy");
#if defined(NINFER_PRE_SM80_DEVICE)
    pre_sm80::copy_to_shared_zfill<Bytes, Policy == Cache::cg>(smem_dst, gmem_src, src_bytes);
#else
    if constexpr (Policy == Cache::cg) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                     :
                     : "r"(smem_addr(smem_dst)), "l"(gmem_src), "r"(src_bytes));
    } else {
        asm volatile("cp.async.ca.shared.global [%0], [%1], %2, %3;\n"
                     :
                     : "r"(smem_addr(smem_dst)), "l"(gmem_src), "n"(Bytes), "r"(src_bytes));
    }
#endif
}

__device__ __forceinline__ void cp_commit() {
#if !defined(NINFER_PRE_SM80_DEVICE)
    asm volatile("cp.async.commit_group;\n");
#endif
}

template <int Groups>
__device__ __forceinline__ void cp_wait() {
    static_assert(Groups >= 0 && Groups <= 7, "cp_wait group count must fit the PTX immediate");
#if !defined(NINFER_PRE_SM80_DEVICE)
    asm volatile("cp.async.wait_group %0;\n" : : "n"(Groups));
#endif
}

template <int Bytes>
__device__ __forceinline__ void pipe_copy(void* smem_dst, const void* gmem_src) {
    static_assert(Bytes == 4 || Bytes == 8 || Bytes == 16, "pipe_copy supports 4, 8, or 16 bytes");
    __pipeline_memcpy_async(smem_dst, gmem_src, Bytes);
}

__device__ __forceinline__ void pipe_commit() { __pipeline_commit(); }

template <int Groups>
__device__ __forceinline__ void pipe_wait() {
    static_assert(Groups >= 0 && Groups <= 7, "pipe_wait group count must fit the PTX immediate");
    __pipeline_wait_prior(Groups);
}

} // namespace ninfer::ops
