# Hybrid prefix cache

The hybrid prefix cache (HPC) is the default for Qwen3.5-core generation in the Engine and `ninfer-serve`
(`ContextCacheOptions::mode = ContextCacheMode::Hybrid`). It
reuses prompt prefixes through content-addressed 64-token KV blocks and sparse recurrent-state
snapshots on the Device and in one pinned Host tier. Ian Ranson designed and built the
mode in [Wallawalla47/ninfer-custom](https://github.com/Wallawalla47/ninfer-custom).

| Reference | Use this page to |
|---|---|
| [Hybrid cache admission](https://iamwavecut.github.io/ninfer-all/docs/maintainer/hybrid-admission.html) | Trace cache records, prefix lookup, taps and state capture. |
| [Hybrid cache eviction](https://iamwavecut.github.io/ninfer-all/docs/maintainer/hybrid-eviction.html) | Inspect the Engine interface and the eviction algorithm. |
| [Hybrid cache qualification](https://iamwavecut.github.io/ninfer-all/docs/maintainer/hybrid-validation.html) | Check tuning assumptions, optional features, tests and risks. |

The [server options](https://iamwavecut.github.io/ninfer-all/docs/server-options.html#server-options) specify the current limits.
The original qualification used one RTX 5090 (`sm_120a`), Qwen3.5 dense and MoE models, one to eight requests,
BF16, INT8-G64, FP8-E4M3FN-row256, NVFP4-G16 and K8V4 caches, with no draft, MTP, DFlash or DFlash2.

The mode also runs over pipeline stages and tensor parallelism (`--devices` with more than one
entry), where `ninfer-serve` also selects it by default. Its state
images are sharded over the ranks like the live state, and its copies run on every rank's stream.
The shared prefix grid, message spacing, rolling retention, release of diverged checkpoints
and rebuild cost policy work with either cache. The hybrid cache
always ranks every matching snapshot that fits. Host
restores and snapshot copies take the rank-stream form of the KV and StateImage copy routines, and a
Vision prefill uses the concurrent overlay window when one is configured. The measurements below are the original
author's on an RTX 5090.

Coexistence rules:

- The model selects the store at Engine construction. Resource limits do not change it.
  With a private limit the index counts each live request and each private leaf outside the
  active paths. A leaf owns its chain up to the nearest shared ancestor. Releasing it removes
  only the private checkpoints that no other branch or reader needs. A retained intermediate
  endpoint can still serve a retry. Shared boundaries have their own limit. The index first
  removes superseded checkpoints, then ranks candidates by the selected eviction policy.
  A pending write can delay removal until its pin is released. File import protects the requested
  endpoint during eviction. Without explicit owner limits the index allocates no owner table.
  Explicit saves serialize the retained path and its surviving taps.
  Import pins the existing path. With room for both blocks and states it backs Device-only ancestors and
  attaches missing Host slabs. With either capacity zero it restores missing KV pages to the device.
  With only host states, it can keep older images in host memory and their tails on the device.
  With no host states, all restored images must fit on the device.
  It restores hit counts and branch and periodic markers for new checkpoints. `--host-cache-mib`
  sets the host slab budget. Gemma 4, Flint, DeepSeek-V4.1, Hy4-Flash, Inkling 2,
  Mistral 5 Nano, Muse Glimmer and Qwen3.8-Flash-Next run context caches of their own, and their Engine reports Images mode.
- A direct graft reserves a state image and a prefix slot outside the snapshot budget.
  Its payload digest contributes to the adapter key. On a miss, the request forks the pinned
  prefix and runs only the suffix. A deeper snapshot of that graft can resume the same request.
  Cache clear reinstalls the pinned roots. A token graft follows the ordinary prefill path.
- Hybrid mode reuses the active-execution machinery unchanged: `LogicalKVPageStore`,
  `KVAddressSpaceStore`, execution rows, the active `StateStore` images, prefill/decode/speculative
  paths. It replaces only admission-source selection, retention, capture and pressure. Tree nodes
  hold read references to logical pages. Only the private tail can change.

---

## 0. Summary

What the design changes for users:

- **More reuse.** Every committed full block of every request becomes reusable, including
  cancelled and partially prefilled requests. Snapshots are deduplicated by content, so one
  snapshot serves every session that shares its prefix. The tap budget and any explicit history limit bound optional captures.
- **Lower TTFT.** No planning search. Host restores never hold an admission: they overlap the
  restored request's first prefill pass layer by layer while other lanes keep decoding (§6.5).
  Only exact taps split a prefill chunk, and the template's rewrite frontiers no longer do.
- **Throughput unchanged.** Kernels, page layout, block tables and CUDA Graph keys are unchanged.
  A flexible tap costs one Device copy of the state image (about 0.25 ms) at a chunk boundary.
- **Better memory efficiency.** Shared prefixes are stored once. KV that no snapshot can reach
  ("dead KV") is reclaimed first. The host pool has no fragmentation and no split between KV and
  state.

---

## 2. Prior art used

| Source | Idea adopted |
|---|---|
| vLLM automatic prefix caching | Full blocks keyed by (parent, tokens, extra keys). Reference-counted. Freed blocks go to an LRU queue in reverse order, so tail blocks are evicted first. Evictable blocks count as free capacity. |
| vLLM hybrid/Mamba prefix caching | Recurrent state is cached only at block-aligned positions. A hit is the deepest aligned position that has state. |
| SGLang RadixAttention / MambaRadixCache | Radix tree over token blocks. Recurrent-state entries attach to tree nodes with their own eviction. Leaf-first eviction. |
| SGLang HiCache | Host tier with write-through, batched or kernel-based non-contiguous transfers, and layer-ordered loading. |
| llama.cpp context checkpoints | A few full-state checkpoints per sequence for recurrent/SWA models. |
| LMCache | Layer-wise pipelined KV loading overlapped with compute. |
| GreedyDual-Size-Frequency (Cherkasova, 1998) | Size- and cost-aware eviction with O(1) aging via an inflation value `L`. |

NInfer-specific additions in the design:

1. The **in-pass tap**: the prefill pass runs each GDN layer's convolution and recurrence up to an
   exact tap into the snapshot slot and continues from it, so the tap costs no extra pass (§7.2).
2. One pinned **slab pool** for both KV and state. With separate limits, reserve
   `host_state_slots * image_slabs` slabs for states. Each whole or partial KV block costs
   one of the remaining slabs. Charge a write when it starts and release the charge on abort.
   Before import, check both limits. At restart, select complete paths that fit both limits.
   Shared pages count once. With zero KV slabs a state can still use its device tail.
   The slot writer reads that tail from the device.
3. **Dead-KV** accounting: KV that no snapshot can reach has zero reuse value.

---

## 3. Model facts that size the design

### 3.1 KV bytes

Per token, all full-attention layers, K+V including scales (from paged-kv §4.3):

| profile | per token/head | Qwen3.6/3.8-27B (16 FA × 4 KV heads) | page (64 tok) | 35B-A3B (10 × 2) | page |
|---|---:|---:|---:|---:|---:|
| BF16 | 1024 B | 64.0 KiB | 4.00 MiB | 20.0 KiB | 1.25 MiB |
| INT8-G64 | 528 B | 33.0 KiB | 2.06 MiB | 10.3 KiB | 0.64 MiB |
| FP8-row256 | 516 B | 32.3 KiB | 2.02 MiB | 10.1 KiB | 0.63 MiB |
| K8V4 | 402 B | 25.1 KiB | 1.57 MiB | 7.9 KiB | 0.49 MiB |
| NVFP4-G16 | 288 B | 18.0 KiB | 1.13 MiB | 5.6 KiB | 0.35 MiB |

MTP adds one layer's worth of pages to the bundle (+1/16 for 27B). A DFlash draft with
full-attention layers adds its own BF16 pool.

### 3.2 State image

Fixed per-sequence state (qwen3_5-model "State and numerical boundaries", dflash "Backend storage"):

| component | 27B | 35B-A3B |
|---|---:|---:|
| GDN recurrent, FP32 `[128,128,Hv]` × GDN layers | 144 MiB | 60 MiB |
| conv history, `(2·16·128 + Hv·128)·3` BF16 × GDN layers | 2.81 MiB | 1.41 MiB |
| continuation hidden | 10 KiB | 4 KiB |
| DFlash2 local rings (official config) | 40 MiB | config-derived |
| **total (DFlash2)** | **186.8 MiB** (195,897,344 bytes per host state image) | — |

One 27B snapshot equals about 91 INT8 pages (≈5.8 k tokens of KV), 166 NVFP4 pages, or 47 BF16
pages. **Snapshots dominate storage cost. Their placement is the main policy decision.**

### 3.3 RTX 5090 transfer and compute budget

These are the design's planning values. The implementation ranks and values with the Engine's
context-cost coefficients (§6.2, §11.4). On the measuring machine, whose GPU link runs at PCIe 5.0
x8, restores move 24–27 GB/s.

| operation | value used for design |
|---|---|
| HBM D2D copy of one 186.8 MiB image (read+write) | ≈ 0.25 ms |
| PCIe 5.0 x16 pinned H2D / D2H (practical) | ≈ 50 GB/s each direction |
| H2D snapshot | ≈ 3.9 ms |
| H2D 100 k tokens INT8 KV (3.38 GB) | ≈ 68 ms |
| Prefill, 27B, ~121 k context (reference median) | ≈ 4.2 k tok/s, so 100 k tokens ≈ 24 s |
| Write-through rate at 4.2 k tok/s INT8 prefill | ≈ 140 MB/s (0.3 % of PCIe) |

Consequences:

- A host-resident prefix is about 300× cheaper to restore than to recompute. **The host tier
  carries most of the reuse value.** The device tier is a latency optimisation.
- A state snapshot is cheap to create (a Device copy of the image takes about 0.25 ms) and cheap
  to move (4–8 ms over PCIe). **Snapshots can be dense. The limit is host bytes, not time.**

---

## 4. Architecture

```text
                 Frontend (gateway threads)
   tokens, media digests, boundary hints, per-block chained hashes
                          │ PreparedPrompt
                          ▼
┌──────────────────────── Engine worker (single mutation owner) ─────────────────────────┐
│ Scheduler (unchanged FIFO) ─ HybridResourceManager (the ResourceManager surface)       │
│      │ quote / reserve / progress / reclaim / prefetch / terminal settlement           │
│      ▼                                                                                 │
│ Program                                                                                │
│  ├─ PrefixIndex (model-agnostic, src/runtime/prefix_cache/)                            │
│  │    block tree ─ nodes: 64 tokens + extra key, device page ids, host slab, pins      │
│  │    snapshots attached to nodes (+ optional tail)                                    │
│  │    device LRU (tail-first)           host eviction (superseded, GDSF, dead KV)      │
│  │    TapPlanner                         CacheCostModel (prefill and H2D costs)        │
│  ├─ Qwen3.5 binding (src/models/qwen3_5/program/prefix/)                               │
│  │    HybridPrefixCache: Host slab pool, residency, restore and write-through copies   │
│  │    admission, taps, block commit, finish; StateImage parts; persistence             │
│  ├─ Device typed KV pools (unchanged layout) + active block tables (unchanged)         │
│  ├─ Device state pool: C active slots + D snapshot slots                               │
│  └─ streams: restore (dedicated), write-through (the Program's transfer stream)        │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

Ownership against AGENTS.md boundaries:

- **Core** owns physical primitives: the paged KV cache's record-addressed Host copies, which
  copy runs of consecutive pages and slabs as one strided transfer per plane.
- **Ops** gain nothing: an in-pass tap (§7.2) calls the convolution and recurrence Ops once per
  piece, and a KV page transfer kernel (§11.2) is not implemented. Flexible taps are Device copies
  of the committed StateImage.
- **Program** owns the whole cache: exact identity, physical residency, refs, eviction, taps.
  There is no cross-layer logical/physical split, because the cache's policy decisions are
  local physical facts.
- **Runtime** keeps the scheduler and the common request contracts. `HybridResourceManager`
  connects it to the Engine core (§8.2). The `runtime/prefix_cache/` directory
  holds the model-agnostic index, tap planner and cost model.
- **Frontend** supplies tokens, media digests, boundary hints, block hashes and optional
  session retention hints. Session keys affect retention only (§8.3).

---

## 10. Invariants

1. Each device page group and each host slab has exactly one owner state:
   Free/Active/Cached/Filling, or Free/Node/SnapshotImage/SnapshotTail/Filling.
2. A tree node is immutable: its tokens, extra key and payload never change after insertion.
3. Every node on an active sequence's mapped path has `active_refs > 0` and a device-resident
   copy until the sequence releases it.
4. A snapshot exists only while it is valid (§5.3). Match returns only valid snapshots, and only
   with `F < n` unless the snapshot holds the final hidden state for the full prompt (`F = n`).
5. Exact identity: a match implies exact equality of tokens and extra keys for every block and
   tail token. Hashes never decide equality.
6. A Filling destination is never mapped into a block table, and its readers wait on its event.
   A Filling source is never freed.
7. Taps are bit-identical to an unsplit run ending at the tap, for the same phase.
   Identity-padding for phase alignment is bit-exact.
8. `Disabled` requests leave no nodes or snapshots behind.
9. The worker is the only mutator. Transfers change residency only in `poll_transfers()` or at
   commit.
10. Cost models only rank choices. Capacity and validity checks never depend on predictions.

---
