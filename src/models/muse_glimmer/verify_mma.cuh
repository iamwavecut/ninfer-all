// Opt-in experimental verification, linear K/V only. Each warp evaluates a row's 16 heads.
// Four rows of the same sequence stage one tile. Accumulation and softmax are FP32.
// Like prefill, QK and PV round their inputs to half. Do not claim bitwise identity.
__device__ __forceinline__ unsigned pack2(float x, float y) {
    const __half2_raw u = __floats2half2_rn(x, y);
    return unsigned(u.x) | (unsigned(u.y) << 16);
}

__device__ __forceinline__ void mma16(float* z, uint4 q, unsigned b0, unsigned b1) {
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                 : "+f"(z[0]), "+f"(z[1]), "+f"(z[2]), "+f"(z[3])
                 : "r"(q.x), "r"(q.y), "r"(q.z), "r"(q.w), "r"(b0), "r"(b1));
#endif
}

template <bool Transpose>
__device__ __forceinline__ uint4 load_matrix(const __half* ptr) {
    uint4 u{};
#if __CUDA_ARCH__ >= 800
    const unsigned addr = __cvta_generic_to_shared(ptr);
    if constexpr (Transpose) {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3},[%4];"
                     : "=r"(u.x), "=r"(u.y), "=r"(u.z), "=r"(u.w)
                     : "r"(addr));
    } else {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                     : "=r"(u.x), "=r"(u.y), "=r"(u.z), "=r"(u.w)
                     : "r"(addr));
    }
#endif
    return u;
}

template <KvCoding C, bool Tree>
__global__ void verify_mma_kernel(DecodeAttentionArgs a) {
    ninfer::pdl::arch_enter();
    constexpr int R = 4;
    const int g = blockIdx.x * R, kh = blockIdx.y, split = blockIdx.z;
    const int b = g + (threadIdx.x >> 5), lane = threadIdx.x & 31, i = lane >> 2,
              j         = 2 * (lane & 3);
    const int row       = min(a.batch - 1, b);
    const int hn        = kh * 16 + i;
    const int start     = Tree ? a.positions[0] : 0;
    const unsigned mask = Tree ? unsigned(a.paths[row]) : 0;
    const int limit     = a.positions[row] + 1;
    __shared__ __align__(16) __half sk[16][136], sv[16][136];
    uint4 qs[8];
    const float* q = a.q + (std::int64_t(row) * a.query_heads + hn) * 128 + j;
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        const auto pair = [&](int d) { return pack2(q[t * 16 + d], q[t * 16 + d + 1]); };
        qs[t]           = make_uint4(pair(0), pair(1024), pair(8), pair(1032));
    }
    float acc[16][4] = {}, m[2] = {-INFINITY, -INFINITY}, l[2] = {};
    // Different sequences never share cache addresses. Handle each contiguous run separately.
    for (int first = g; first < min(a.batch, g + R);) {
        int end       = first + 1;
        const int seq = a.sequences[first];
        int keys      = a.positions[first] + 1;
        while (end < min(a.batch, g + R) && a.sequences[end] == seq) {
            keys = max(keys, a.positions[end] + 1);
            ++end;
        }
        if constexpr (Tree) keys = start + a.batch;
        const bool mine   = b >= first && b < end;
        const auto offset = std::int64_t(seq) * a.seq_stride + std::int64_t(kh) * a.head_stride;
        // Cycle over 16-key tiles. The tree's physical suffix may occupy more tiles than
        // its logical depth. Put that suffix in split zero, present for every row.
        const int common = Tree ? start / 16 * 16 : keys;
        const int stride = 16 * a.splits;
        int tile         = split * 16;
        if (tile >= common) tile = Tree && split == 0 ? common : keys;
        for (; tile < keys;) {
#pragma unroll
            for (int z = 0; z < 2; z++) {
                const int r = threadIdx.x / 16 + 8 * z, c = threadIdx.x % 16, p = tile + r;
                const auto fetch = [&](const __half* cache, const KvPlaneView& plane) {
                    if (p >= keys) return make_uint4(0, 0, 0, 0);
                    if constexpr (C == KvCoding::F16)
                        return *reinterpret_cast<const uint4*>(cache + offset +
                                                               std::int64_t(p) * 128 + 8 * c);
                    else
                        return ops::kv128::chunk_decode<C>(ops::kv128::chunk_bits<C>(
                            row_codes(plane, seq, kh, p), row_scales(plane, seq, kh, p), c));
                };
                *reinterpret_cast<uint4*>(&sk[r][8 * c]) = fetch(a.k_cache, a.k_plane);
                *reinterpret_cast<uint4*>(&sv[r][8 * c]) = fetch(a.v_cache, a.v_plane);
            }
            __syncthreads();
            if (mine) {
                float score[2][4] = {};
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    uint4 u = load_matrix<false>(
                        &sk[(lane & 7) + ((lane & 16) >> 1)][16 * t + (lane & 8)]);
                    mma16(score[0], qs[t], u.x, u.y);
                    mma16(score[1], qs[t], u.z, u.w);
                }
                unsigned prob[4];
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    float top = m[h];
#pragma unroll
                    for (int k = 0; k < 4; k++) {
                        int p = tile + j + (k & 1) + (k >> 1) * 8;
                        const bool visible =
                            Tree ? (p < start || (p < keys && ((mask >> ((p - start) & 31)) & 1u)))
                                 : p < limit;
                        float& x = score[k >> 1][2 * h + (k & 1)];
                        x        = visible ? x * a.scale : -INFINITY;
                        top      = fmaxf(top, x);
                    }
                    top       = fmaxf(top, __shfl_xor_sync(0xffffffff, top, 1));
                    top       = fmaxf(top, __shfl_xor_sync(0xffffffff, top, 2));
                    float old = top == -INFINITY ? 0.f : __expf(m[h] - top);
                    float sum = 0.f;
#pragma unroll
                    for (int k = 0; k < 2; k++) {
                        const float x = score[k][2 * h], y = score[k][2 * h + 1];
                        float u         = x == -INFINITY ? 0.f : __expf(x - top),
                              v         = y == -INFINITY ? 0.f : __expf(y - top);
                        prob[h + 2 * k] = pack2(u, v);
                        sum += u + v;
                    }
                    l[h] = l[h] * old + sum;
                    m[h] = top;
#pragma unroll
                    for (int k = 0; k < 16; k++) {
                        acc[k][2 * h] *= old;
                        acc[k][2 * h + 1] *= old;
                    }
                }
                uint4 p = make_uint4(prob[0], prob[1], prob[2], prob[3]);
#pragma unroll
                for (int t = 0; t < 8; t++) {
                    uint4 u = load_matrix<true>(&sv[lane & 15][16 * t + ((lane & 16) >> 1)]);
                    mma16(acc[2 * t], p, u.x, u.y);
                    mma16(acc[2 * t + 1], p, u.z, u.w);
                }
            }
            __syncthreads();
            if constexpr (Tree) {
                if (tile >= common)
                    tile += 16;
                else if (tile + stride >= common)
                    tile = split == 0 ? common : keys;
                else
                    tile += stride;
            } else
                tile += stride;
        }
        first = end;
    }
    if (b >= a.batch || split >= decode_active_splits(limit, a.splits)) return;
    const auto rows = std::int64_t(a.batch) * a.query_heads * a.splits;
#pragma unroll
    for (int h = 0; h < 2; h++) {
        const auto idx = (std::int64_t(b) * a.query_heads + hn + 8 * h) * a.splits + split;
#pragma unroll
        for (int k = 0; k < 16; k++)
            *reinterpret_cast<float2*>(a.partial + idx * 128 + k * 8 + j) =
                make_float2(acc[k][2 * h], acc[k][2 * h + 1]);
        float sum = l[h];
        sum += __shfl_xor_sync(0xffffffff, sum, 1);
        sum += __shfl_xor_sync(0xffffffff, sum, 2);
        if (j == 0) {
            a.partial[rows * 128 + 2 * idx]     = m[h];
            a.partial[rows * 128 + 2 * idx + 1] = sum;
        }
    }
}
