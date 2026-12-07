// Standalone calibration benchmark; uses the exact production CUDA implementations.
#include "ops/sparse_attention/sparse_attention.cu"
#include "core/device_buffer.h"
#include <cstdio>
#include <random>
#include <vector>
#include <numeric>
#include <cstring>

using namespace ninfer;
using namespace ninfer::ops;

namespace sparse_bench {
__global__ void codec_check(unsigned* errors) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 0x7c00u * 16u) return;
    unsigned scale_bits = i / 16, start = (i % 16) * 16;
    int4 raw{};
    auto* p = reinterpret_cast<unsigned char*>(&raw);
    for (int j = 0; j < 16; ++j) p[j] = static_cast<unsigned char>(start + j);
    __half_raw sraw;
    sraw.x  = static_cast<unsigned short>(scale_bits);
    float s = __half2float(__half(sraw));
    unsigned a[8], b[8];
    codes_to_half(raw, s, a);
    codes_to_half_packed(raw, s, b);
    unsigned bad = 0;
    for (int j = 0; j < 8; ++j) bad += a[j] != b[j];
    if (bad) atomicAdd(errors, bad);
}

template <class F>
double measure(F&& f) {
    cudaEvent_t a, b;
    CUDA_CHECK(cudaEventCreate(&a));
    CUDA_CHECK(cudaEventCreate(&b));
    std::vector<float> ms;
    for (int r = 0; r < 7; ++r) {
        CUDA_CHECK(cudaEventRecord(a));
        for (int j = 0; j < 4; ++j) f();
        CUDA_CHECK(cudaEventRecord(b));
        CUDA_CHECK(cudaEventSynchronize(b));
        float t = 0;
        CUDA_CHECK(cudaEventElapsedTime(&t, a, b));
        ms.push_back(t / 4);
    }
    std::sort(ms.begin(), ms.end());
    CUDA_CHECK(cudaEventDestroy(a));
    CUDA_CHECK(cudaEventDestroy(b));
    return ms[3];
}

template <int Shift>
void run(int tokens, int position, bool profile) {
    constexpr int heads = 2, qh = 16, dim = 256, top = 512, page = 1 << Shift;
    int pages   = (position + tokens + page - 1) / page;
    size_t rows = size_t(pages) * page * heads;
    std::mt19937 rng(1701 + position + tokens);
    std::vector<int8_t> k(rows * dim), v(k.size());
    for (auto& x : k) x = int(rng() % 255) - 127;
    for (auto& x : v) x = int(rng() % 255) - 127;
    std::vector<__half> ks(rows * 4), vs(ks.size());
    for (auto& x : ks) x = __float2half_rn(float(1 + rng() % 127) / 8192.f);
    for (auto& x : vs) x = __float2half_rn(float(1 + rng() % 127) / 4096.f);
    std::vector<__nv_bfloat16> q(size_t(tokens) * qh * dim);
    for (auto& x : q) x = __float2bfloat16(float(int(rng() % 2047) - 1023) / 1024.f);
    std::vector<int> table(pages), selected(size_t(tokens) * top, -1), counts(tokens);
    std::iota(table.begin(), table.end(), 0);
    std::shuffle(table.begin(), table.end(), rng);
    for (int t = 0; t < tokens; ++t) {
        int n = (position + t + 1) / 4;
        std::vector<int> ids(n);
        std::iota(ids.begin(), ids.end(), 0);
        if (n > top) {
            std::shuffle(ids.begin(), ids.end(), rng);
            ids.resize(top);
            std::sort(ids.begin(), ids.end());
        }
        counts[t] = int(ids.size());
        std::copy(ids.begin(), ids.end(), selected.begin() + size_t(t) * top);
    }
    DeviceBuffer dk(k.size()), dv(v.size()), dks(ks.size() * 2), dvs(vs.size() * 2),
        dq(q.size() * 2), dt(table.size() * 4), ds(selected.size() * 4), dc(counts.size() * 4),
        df(4), o1(q.size() * 2), o2(q.size() * 2), o3(q.size() * 2), o4(q.size() * 2),
        o5(q.size() * 2);
    dk.copy_from_host(k.data(), dk.bytes);
    dv.copy_from_host(v.data(), dv.bytes);
    dks.copy_from_host(ks.data(), dks.bytes);
    dvs.copy_from_host(vs.data(), dvs.bytes);
    dq.copy_from_host(q.data(), dq.bytes);
    dt.copy_from_host(table.data(), dt.bytes);
    ds.copy_from_host(selected.data(), ds.bytes);
    dc.copy_from_host(counts.data(), dc.bytes);
    df.copy_from_host(&position, 4);
    KvPlanes planes{dk.p, dv.p, dks.p, dvs.p, heads};
    auto base = [&] {
        sparse_attention_kernel<8, false, KvCacheStorage::Int8Group64, Shift, false>
            <<<dim3(tokens, heads), 256>>>(
                static_cast<const __nv_bfloat16*>(dq.p), static_cast<const int*>(df.p),
                static_cast<const int*>(ds.p), static_cast<const int*>(dc.p), planes,
                static_cast<const int*>(dt.p), 1.f / 16, static_cast<__nv_bfloat16*>(o1.p), nullptr,
                qh);
        CUDA_CHECK(cudaGetLastError());
    };
    auto candidate = [&] {
        sparse_attention_kernel<8, false, KvCacheStorage::Int8Group64, Shift, true>
            <<<dim3(tokens, heads), 256>>>(
                static_cast<const __nv_bfloat16*>(dq.p), static_cast<const int*>(df.p),
                static_cast<const int*>(ds.p), static_cast<const int*>(dc.p), planes,
                static_cast<const int*>(dt.p), 1.f / 16, static_cast<__nv_bfloat16*>(o2.p), nullptr,
                qh);
        CUDA_CHECK(cudaGetLastError());
    };
    auto reuse = [&] {
        sparse_attention_kernel<8, false, KvCacheStorage::Int8Group64, Shift, true, true>
            <<<dim3(tokens, heads), 256>>>(
                static_cast<const __nv_bfloat16*>(dq.p), static_cast<const int*>(df.p),
                static_cast<const int*>(ds.p), static_cast<const int*>(dc.p), planes,
                static_cast<const int*>(dt.p), 1.f / 16, static_cast<__nv_bfloat16*>(o3.p), nullptr,
                qh);
        CUDA_CHECK(cudaGetLastError());
    };
    auto swizzle = [&] {
        sparse_attention_kernel<8, false, KvCacheStorage::Int8Group64, Shift, true, false, true>
            <<<dim3(tokens, heads), 256>>>(
                static_cast<const __nv_bfloat16*>(dq.p), static_cast<const int*>(df.p),
                static_cast<const int*>(ds.p), static_cast<const int*>(dc.p), planes,
                static_cast<const int*>(dt.p), 1.f / 16, static_cast<__nv_bfloat16*>(o5.p), nullptr,
                qh);
        CUDA_CHECK(cudaGetLastError());
    };
    constexpr int tc_bytes = TcLayout<true>::kBytes;
    CUDA_CHECK(
        cudaFuncSetAttribute(sparse_attention_tc_kernel<8, KvCacheStorage::Int8Group64, Shift>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, tc_bytes));
    auto tc = [&] {
        sparse_attention_tc_kernel<8, KvCacheStorage::Int8Group64, Shift>
            <<<dim3(tokens, heads), kTcThreads, tc_bytes>>>(
                static_cast<const __nv_bfloat16*>(dq.p), static_cast<const int*>(df.p),
                static_cast<const int*>(ds.p), static_cast<const int*>(dc.p), planes,
                static_cast<const int*>(dt.p), 1.f / 16, static_cast<__nv_bfloat16*>(o4.p), qh);
        CUDA_CHECK(cudaGetLastError());
    };
    base();
    candidate();
    reuse();
    swizzle();
    tc();
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<uint16_t> a(q.size()), b(q.size()), r(q.size()), c(q.size()), d(q.size());
    o1.copy_to_host(a.data(), o1.bytes);
    o2.copy_to_host(b.data(), o2.bytes);
    o3.copy_to_host(r.data(), o3.bytes);
    o4.copy_to_host(c.data(), o4.bytes);
    o5.copy_to_host(d.data(), o5.bytes);
    size_t bad = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        bad += a[i] != b[i];
        if ((a[i] & 0x7f80) == 0x7f80 || (b[i] & 0x7f80) == 0x7f80)
            throw std::runtime_error("nonfinite");
    }
    if (bad || a != r || a != d) throw std::runtime_error("sparse output differs");
    double e = 0, norm = 0;
    size_t tc_changed = 0;
    for (size_t i = 0; i < a.size(); i++) {
        __nv_bfloat16_raw ar, cr;
        ar.x     = a[i];
        cr.x     = c[i];
        double x = __bfloat162float(__nv_bfloat16(ar)), y = __bfloat162float(__nv_bfloat16(cr));
        if (!std::isfinite(y)) throw std::runtime_error("TC nonfinite");
        e += (x - y) * (x - y);
        norm += x * x;
        tc_changed += a[i] != c[i];
    }
    double rel = std::sqrt(e / std::max(norm, 1e-30));
    if (profile) {
        base();
        candidate();
        reuse();
        swizzle();
        tc();
        CUDA_CHECK(cudaDeviceSynchronize());
        return;
    }
    double x = measure(base), y = measure(candidate), z = measure(reuse), u = measure(swizzle),
           w = measure(tc), ww = measure(tc), uu = measure(swizzle), zz = measure(reuse),
           yy = measure(candidate), xx = measure(base);
    printf("SPARSE page=%d T=%d pos=%d base=%.3fms packed=%.3fms reuse=%.3fms tc=%.3fms "
           "swizzle=%.3fms packedRatio=%.3fx "
           "reuseRatio=%.3fx tcRatio=%.3fx swizzleRatio=%.3fx identical=%zu tcRelL2=%.8g "
           "tcChanged=%zu\n",
           page, tokens, position, (x + xx) / 2, (y + yy) / 2, (z + zz) / 2, (w + ww) / 2,
           (u + uu) / 2, (x + xx) / (y + yy), (x + xx) / (z + zz), (x + xx) / (w + ww),
           (x + xx) / (u + uu), a.size(), rel, tc_changed);
}
} // namespace sparse_bench

int main(int argc, char** argv) {
    try {
        using namespace sparse_bench;
        if (argc > 1) {
            run<2>(128, 32768, true);
            return 0;
        }
        DeviceBuffer err(4);
        CUDA_CHECK(cudaMemset(err.p, 0, 4));
        codec_check<<<(0x7c00u * 16u + 255) / 256, 256>>>(static_cast<unsigned*>(err.p));
        unsigned bad = 0;
        err.copy_to_host(&bad, 4);
        printf("CODEC errors=%u pairs=%u\n", bad, 0x7c00u * 128u);
        if (bad) return 1;
        for (int t : {128, 1024, 2043, 2048, 4096})
            for (int p : {0, 32768}) {
                run<6>(t, p, false);
                run<2>(t, p, false);
            }
    } catch (const std::exception& e) {
        fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    return 0;
}
