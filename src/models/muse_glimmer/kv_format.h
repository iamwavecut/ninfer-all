#pragma once

// Muse Glimmer's KV-cache storage (--kv-dtype). The 13 full-attention blocks, whose caches grow with
// the context, store a quantized format's 128-wide rows (one KV head of one position) in the
// engine's row codings (ops/kv_cache/row128.h), codes and scales in two planes per K and V:
//
//   int8    Int8G64 keys and values
//   rk8v4   Int8G64 keys; Int4G32 values
//   rk4v4   Lloyd4 keys, rotated; Int4G32 values
//
// or, for sk4v4, sk4v2 and sk2v2, sealed pages beside an edge store a sequence
// (models/sealed_sequences.h).
//
// The full blocks carry no rotary positions, so a plane's keys can be rotated (row128.h: each key
// row stored as H k / 8, the queries turned by H / 16); only the Lloyd-Max keys are, as Flint's,
// whose full blocks are NoPE too. The sliding blocks' rings of their window and a round's drafts,
// and the DFlash2 drafter's caches, stay F16 whatever the flag says: a ring's size does not grow
// with the context.

#include "core/sealed_kv.h"
#include "ninfer/kv_cache_storage.h"
#include "ops/kv_cache/row128.h"

namespace ninfer::models::muse_glimmer {

using ops::kv128::kv_code_bytes;
using ops::kv128::kv_scale_bytes;
using ops::kv128::KvCoding;
using ops::kv128::KvPlaneView;

struct KvFormat {
    KvCacheStorage storage = KvCacheStorage::BFloat16;
    KvCoding key = KvCoding::F16, value = KvCoding::F16;
    bool rotated_keys = false;

    // Stores its rows in quantized planes; a sealed cache has none.
    [[nodiscard]] bool quantized() const noexcept { return key != KvCoding::F16; }

    [[nodiscard]] bool sealed() const noexcept { return kv_storage_sealed(storage); }
};

// The format --kv-dtype names; refuses, by name, one Muse Glimmer does not store.
[[nodiscard]] KvFormat kv_format(KvCacheStorage storage);

} // namespace ninfer::models::muse_glimmer
