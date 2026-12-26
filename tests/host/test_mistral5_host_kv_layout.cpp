// Host-only checks for the split Mistral 5 K/V and indexer row layouts.

#include "models/mistral5/host_kv_layout.h"

#include <cstdint>
#include <cstdio>

namespace {

int failures = 0;

void expect_eq(std::int64_t actual, std::int64_t expected, const char* label) {
    if (actual != expected) {
        std::fprintf(stderr, "%s: expected %lld, got %lld\n", label,
                     static_cast<long long>(expected), static_cast<long long>(actual));
        ++failures;
    }
}

} // namespace

int main() {
    using namespace ninfer::models::mistral5;

    const auto exact = split_kv_row_layout(KvForm::Exact);
    expect_eq(exact.host.values, 256, "exact value offset");
    expect_eq(exact.host.key_scales, 512, "exact key scale offset");
    expect_eq(exact.host.value_scales, 514, "exact value scale offset");
    expect_eq(exact.host.bytes, 528, "exact host row bytes");
    expect_eq(exact.index.scale, 128, "exact index scale offset");
    expect_eq(exact.index.bytes, 144, "exact device index row bytes");
    expect_eq(exact.original_bytes, 656, "exact original row bytes");

    const auto mixed = split_kv_row_layout(KvForm::K8v4);
    expect_eq(mixed.host.values, 256, "mixed value offset");
    expect_eq(mixed.host.key_scales, 384, "mixed key scale offset");
    expect_eq(mixed.host.value_scales, 386, "mixed value scale offset");
    expect_eq(mixed.host.bytes, 416, "mixed host row bytes");
    expect_eq(mixed.index.bytes, 144, "mixed device index row bytes");
    expect_eq(mixed.original_bytes, 544, "mixed original row bytes");

    const auto bf16 = split_kv_row_layout(KvForm::Bf16);
    expect_eq(bf16.host.values, 512, "BF16 value offset");
    expect_eq(bf16.host.key_scales, -1, "BF16 has no key scales");
    expect_eq(bf16.host.value_scales, -1, "BF16 has no value scales");
    expect_eq(bf16.host.bytes, 1024, "BF16 host row bytes");
    expect_eq(bf16.index.scale, -1, "BF16 index has no exponent");
    expect_eq(bf16.index.bytes, 256, "BF16 device index row bytes");
    expect_eq(bf16.original_bytes, 1280, "BF16 original row bytes");

    expect_eq(host_kv_supported(KvForm::Exact, false), true, "ordinary rows support the split path");
    expect_eq(host_kv_supported(KvForm::Index, false), false, "sealed rows stay in their pages");
    expect_eq(host_kv_supported(KvForm::Exact, true), false,
              "the device page pool keeps combined rows");

    const auto sealed = split_kv_row_layout(KvForm::Index);
    expect_eq(sealed.host.values, -1, "sealed host row has no values");
    expect_eq(sealed.host.bytes, 0, "sealed host row bytes");
    expect_eq(sealed.index.scale, 128, "sealed index scale offset");
    expect_eq(sealed.index.bytes, 144, "sealed device index row bytes");
    expect_eq(sealed.original_bytes, 144, "sealed original row bytes");

    constexpr KvForm forms[] = {KvForm::Bf16,   KvForm::Exact,  KvForm::K8v4,
                                KvForm::Nvfp4,  KvForm::Rk8v4,  KvForm::Rk4v4,
                                KvForm::Rk4v4E8, KvForm::Rk2v4E8, KvForm::Index};
    for (const KvForm form : forms) {
        const auto split = split_kv_row_layout(form);
        expect_eq(split.original_bytes, row_layout(form).bytes, "original row size contract");
        expect_eq(split.host.bytes % 16, 0, "host row alignment");
        expect_eq(split.index.bytes % 16, 0, "index row alignment");
        if (form == KvForm::Index) {
            expect_eq(split.host.bytes, 0, "sealed K/V stays in pages");
        } else {
            const int canonical_tail = form == KvForm::Bf16
                                           ? split.index.bytes
                                           : row_layout(form).bytes - row_layout(form).index_scale;
            expect_eq(canonical_tail <= split.index.bytes - split.index.scale, true,
                      "compact index row holds the canonical scale and padding");
        }
        if (form != KvForm::Index && (split.host.bytes <= 0 || split.index.bytes <= 0)) {
            std::fprintf(stderr, "split row has an empty plane\n");
            ++failures;
        }
    }

    if (failures == 0) { std::printf("OK mistral5 host KV layout: all checks passed\n"); }
    return failures == 0 ? 0 : 1;
}
