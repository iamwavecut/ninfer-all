#pragma once

#include "kv_mxfp8_oracle.h"
#include "core/device_buffer.h"
#include "ops/kv_cache/row128.h"

#include <cuda_fp16.h>
#include <vector>

namespace ninfer::test {

// The QKV tests independently check the normalization and F16 boundary. Encode
// those exact halves on the host. Include unwritten rows and permuted pages.
template <class Args, class Post>
bool mxfp8_post(Args args, Post post, int sequences, int slots, const std::vector<int>& positions,
                const std::vector<float>& queries, const std::vector<__half>& keys,
                const std::vector<__half>& values, bool paged) {
    constexpr int width = 128, page = 64;
    const int heads = args.kv_heads;
    const int pages = (slots + page - 1) / page;
    const int rows  = sequences * heads * (paged ? pages * page : slots);
    std::vector<std::int32_t> table(sequences * pages);
    for (int i = 0; i < int(table.size()); ++i) { table[i] = int(table.size()) - 1 - i; }
    DeviceBuffer blocks(table.size() * sizeof(std::int32_t)), q(queries.size() * sizeof(float));
    blocks.copy_from_host(table.data(), blocks.bytes);
    args.q_out   = static_cast<float*>(q.p);
    args.k_cache = args.v_cache = nullptr;
    DeviceBuffer codes(rows * width * 2), scales(rows * 4 * 2);
    codes.fill(0x55);
    scales.fill(0x55);
    auto plane = [&](int index) {
        ops::kv128::KvPlaneView p;
        p.coding       = ops::kv128::KvCoding::Mxfp8;
        p.codes        = static_cast<std::uint8_t*>(codes.p) + index * rows * width;
        p.scales       = static_cast<std::uint8_t*>(scales.p) + index * rows * 4;
        p.code_row     = width;
        p.scale_row    = 4;
        p.code_head    = slots * width;
        p.scale_head   = slots * 4;
        p.code_seq     = heads * p.code_head;
        p.scale_seq    = heads * p.scale_head;
        p.code_page    = heads * page * width;
        p.scale_page   = heads * page * 4;
        p.table_stride = pages;
        if (paged) { p.block_table = static_cast<std::int32_t*>(blocks.p); }
        return p;
    };
    post(args, plane(0), plane(1), nullptr);
    std::vector<float> got(queries.size());
    q.copy_to_host(got.data(), q.bytes);
    if (got != queries) { return false; }
    std::vector<std::uint8_t> expected(codes.bytes, 0x55), exp(scales.bytes, 0x55);
    for (int t = 0; t < args.tokens; ++t) {
        const int seq = t % sequences, slot = positions[t];
        for (int h = 0; h < heads; ++h) {
            const int src = (seq * heads + h) * slots + slot;
            const int dst =
                paged ? (table[seq * pages + slot / page] * heads + h) * page + slot % page : src;
            for (int i = 0; i < 2; ++i) {
                const auto* x    = (i == 0 ? keys : values).data() + src * width;
                const int target = i * rows + dst;
                for (int g = 0; g < 4; ++g) {
                    float peak = 0;
                    for (int d = 32 * g; d < 32 * (g + 1); ++d) {
                        peak = std::max(peak, std::fabs(__half2float(x[d])));
                    }
                    const unsigned e    = mxfp8_exponent(peak);
                    exp[4 * target + g] = std::uint8_t(e);
                    for (int d = 32 * g; d < 32 * (g + 1); ++d) {
                        expected[width * target + d] = mxfp8_code(__half2float(x[d]), e);
                    }
                }
            }
        }
    }
    std::vector<std::uint8_t> actual(codes.bytes), actual_exp(scales.bytes);
    codes.copy_to_host(actual.data(), codes.bytes);
    scales.copy_to_host(actual_exp.data(), scales.bytes);
    return expected == actual && exp == actual_exp;
}

} // namespace ninfer::test
