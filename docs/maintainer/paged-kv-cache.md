# Paged KV storage

A logical token position maps to a page group. The group contains the key, value and scale planes
for every participating layer in one typed pool. The [Program](https://iamwavecut.github.io/ninfer-all/docs/maintainer/engine-architecture.html) manages physical storage.
The [resource manager](https://iamwavecut.github.io/ninfer-all/docs/maintainer/resource-scheduling-and-context-cache.html) selects reusable checkpoints and retention targets.

## Capacity at startup

The Qwen3.5 growing pools use P = 64 tokens per page.
The [hybrid cache](https://iamwavecut.github.io/ninfer-all/docs/maintainer/hybrid-prefix-cache-spec.html) can use extra memory for reusable blocks beyond the active sequences. For maximum context S and concurrency C,
each sequence needs up to L logical pages. The main pool has M physical groups.

```text
L = ceil(S / P)
M_min = max(L, C)
M_max = max(C * L, floor(INT32_MAX / P)) with reuse, C * L otherwise
M = ceil(kv_capacity / P)       for an explicit token capacity
```

An explicit capacity must cover S tokens. Its M must lie in the closed interval above.
For automatic sizing, measure free device bytes F after loading weights. Reserve headroom R.
The model planner supplies `B_min` and incremental bytes `B_step` through `SequenceCapacityCurve`.
Use the same layout builder for the curve and the final allocation.

```text
B(M) = B_min + (M - M_min) * B_step
M = min(M_max, M_min + floor((F - R - B_min) / B_step))
```

Require `F >= R + B_min`. If the bounds coincide, use the single point.
Include all selected pools, state slots, tables, workspace, persistent buffers and graph allowance.
Do not estimate capacity by repeatedly trying allocations.

```text
backend off:
    Main physical pages = M

MTP with draft window K:
    Main physical pages = M
    MTP physical pages  = M + C * ceil((K - 1) / P)

DFlash / DFlash2 with full-attention layers:
    Main physical pages        = M
    Draft Full physical pages = M
```

The extra MTP groups cover a provisional lead. Each logical address space still holds at most L pages.
A window-only draft backend needs no growing draft pool. Pools have distinct layouts and reservations.
A free group in one pool cannot satisfy another pool's reservation.

## Physical layout

All planes of a page share one physical group index g. Each plane has its own byte strides and type.
The first dimension X is D for full-width data, D/64 for INT8-G64 scales and one for FP8 row scales.
Packed NVFP4 uses D/2 code bytes and D/16 scale bytes. H is the number of KV heads.

| Pool | Plane order | Byte offset |
|---|---|---|
| Main and MTP | `[X,P,H,Nphysical]` | `d*nb0 + o*nb1 + h*nb2 + g*nb3` |
| DFlash full attention | `[X,P,Nphysical,H]` | `d*nb0 + o*nb1 + g*nb2 + h*nb3` |

Here d selects a value within the leading dimension, h a head, and o a token within the page.
For D = 256, one token in one head uses the following storage.

| profile | K code + scale | V code + scale | K+V |
|---|---:|---:|---:|
| BF16 | 512 B | 512 B | 1024 B |
| INT8-G64 | 256 B + 8 B | 256 B + 8 B | 528 B |
| FP8-E4M3FN-row256 | 256 B + 2 B | 256 B + 2 B | 516 B |
| NVFP4-G16 | 128 B + 16 B | 128 B + 16 B | 288 B |
| K8V4 | 256 B + 2 B | 128 B + 16 B | 402 B |
| BF16P | 384 B + 8 B | 384 B + 8 B | 784 B |
| SealedK4V4 | 139 B | 139 B | 278 B |
| SealedK4V2 | 139 B | 75 B | 214 B |
| SealedK2V2 | 75 B | 75 B | 150 B |

Count data and scales separately. K8V4 uses different key and value sizes. A
[sealed](https://iamwavecut.github.io/ninfer-all/docs/maintainer/sealed-kv.html) page is coded as a
whole, its scales and block means included, in one plane a role.
[Append](../../include/ninfer/ops/kv_cache_append.h) owns the persistent codec.
[Attention](../../include/ninfer/ops/softmax_attention.h) owns consumer arithmetic.

## Logical identity and replicas

```text
LogicalKVPage
├── object generation
├── content epoch
├── committed columns [0, P]
├── protected columns
├── address-space references
├── active references and writer state
├── optional Device page-group lease
├── optional Host extent membership
└── transaction pins
```

Generation protects against descriptor reuse. Epoch identifies the content version.
A lease on the device pool is different from reserved capacity and from a free page.
A replica must cover the protected prefix at the expected epoch before any reader uses it.

```text
reserve destination
  -> copy page payload
  -> verify epoch and committed coverage
  -> publish replica
  -> release source when no longer required
```

Keep source and destination alive through the transfer. Reclaim a descriptor only after the last membership,
reference, writer, reservation and pending transfer has gone. Charge shared pages once, including at release.

### Host replicas and directly addressable pages

Inactive checkpoints can store packed replicas in a shared pinned `HostKVArena`.
Each extent retains its pool type. Count actual packed bytes and allocator geometry.
Restoring a replica needs device capacity.

`--kv-host-mib` instead maps whole trailing allocation granules of main and MTP planes into pinned host memory.
The virtual address, block table, graph and stored bits stay the same. Kernels access the mapped pages over PCIe.
Keep boundary granules on the GPU. Reserve up to two granules per plane for alignment.
Allocate device groups first. Lend only device-backed granules to vision or expert caches.

`raise_pages` moves host pages of a sequence back to the device: into a free device page, else in
exchange for a page that no running sequence maps, else for one that only a sequence whose prompt still
runs maps, else for the sequence's own oldest device page past page 0 and before the range. The moves of
a call are one batch (`TierMoves`), or several where the tier has fewer free pages than the batch: the
displaced pages are copied to free host pages, then the raised ones take their places, neighbours in one
copy a plane. The places left stay allocated until the copies are issued. Each lease follows its content,
and every bound row that maps a moved page is published again. A prompt step raises what it reads, a
reply all of its pages when it begins, when another request ends or starts and every 64 rounds, MTP's
windowed cache and `--kv-recall` the newest pages before a round.

A prompt pass reads each host page about once for every band of its queries, so it brings them to the
device once a layer instead (`KvPromptWindow`). The window is the end of the pool's device part. While
a pass needs it, the contents of its pages move to the tier (`lower_pages`) and the pool lends the
pages out, still counted as available: a reservation that needs them closes the window. The arena maps
a second address range over itself, where the host granules of every attention layer share the window's
device granules. Before a full-attention layer the pass's host pages are copied there, the layer's
views name the second range, and the pages with new rows are copied back after it. The first decode
round without a running prompt that has such pages returns the window to the pool, and the host pages of
the sequences that decode take it. A pool full of cached blocks gives the window those that the host cache also holds.

This tier requires one GPU, device experts, native Linux and no full-attention DFlash pool.
Windows and WSL2 use WDDM accounting. Longer host-backed prefixes increase traffic on every decode.
Check [context settings](https://iamwavecut.github.io/ninfer-all/docs/memory.html#context-and-memory) before enabling it.

## Sequence lifetime

Each active sequence owns its main address space and any selected backend address space.

```text
KVAddressSpace
├── ordered logical-block -> LogicalKVPage membership
├── committed frontier
├── checkpoint-protected frontier
├── active/inactive state
├── active growth reservation
└── optional execution-row lease
```

- **Entitlement** bounds materialization. The default covers the prompt and effective output budget.
- **Membership** tracks mapped logical pages. Prefill or a draft can map pages ahead of committed data.
- **Committed frontier** limits the canonical prefix available to consumers. Never read a rejected suffix.

With `--kv-lease-growth`, reserve the current frontier, a bounded window of about 4,096 tokens and a per-lane cushion.
Recheck at every decode boundary. Keep room for the next step and forced control span.
If growth fails, finish with a length limit at the covered frontier. Never launch beyond the entitlement.

### Activation and sharing

```text
create or claim destination address spaces
  -> reserve every typed pool
  -> restore required Host-only pages
  -> Move or Fork memberships
  -> create private partial tails when required
  -> lease execution rows
  -> publish complete table mappings
  -> publish Active sequence
```

Move a private continuation when the source can surrender ownership. Fork a shared checkpoint by
referencing its immutable full pages. Give the writer a private copy of a partial tail.
For example, 1,000 tokens occupy 15 complete pages and 40 columns of the next page.
Protect those 40 columns before appending. A mutable page can have only one writer.
Account for the new destination before releasing any reference.

Prefill and decode reserve and materialize each pool independently. MTP can run ahead of main KV.
DFlash full attention can lag behind. Commit the accepted frontier of each pool and trim trailing mappings.
Rejected bytes in a retained page remain unreadable until overwritten.
On deactivation, drop active row leases and unused reservations. Retain only checkpoint coverage or release membership.
Fixed rings and transient verification K/V follow the model schedule outside this growing-page interface.

## Consumer views and graphs

```text
PagedKVLayerView
├── k_pages / v_pages
├── optional k_scale_pages / v_scale_pages
├── block_table          I32 [Nlogical]
├── head_dim
├── num_kv_heads
└── storage
```

```text
PagedKVBatchLayerView
├── shared layer planes
├── block_tables         I32 [Nlogical, C]
├── head_dim / num_kv_heads
├── storage
└── table_rows[B]        separate Op input
```

Map the sequence ordinal through the selected execution row. It is independent of the model's positional encoding.

```text
logical_block = position >> 6
page_offset   = position & 63
physical_page = block_table[logical_block]
```

Kernels consume the paged views directly. Keep table and plane addresses stable across graph replay.
A table row is an execution lease. Do not retain it as the identity of a sequence or checkpoint.

```text
materialize all required pages
  -> update host-side membership
  -> publish one contiguous table slice
  -> launch/replay consumer on the ordered stream
```

Synchronize transfers before consuming a replacement. Never change a live mapping under an in-flight kernel.
See [device pools](../../src/core/paged_kv_cache.h), [logical membership](../../src/models/qwen3_5/program/storage/kv_store.h),
[host extents](../../src/core/host_kv_arena.h) and [transactions](../../src/models/qwen3_5/program/transactions/).
