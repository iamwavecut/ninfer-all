# Mistral 5 PP2 cross-rank KV sharing: safety foundation

## Status

This is a host-side design increment, not an enabled cross-GPU KV mode. The current executor still
constructs one `KvPagePool` and one `Sequence::kv` region per `Core`; PP2's stage plan assigns
disjoint global layers to its ranks. No physical KV or indexer page is aliased between ranks by
this change, and no performance or full-parity claim is made.

`src/models/mistral5/pipeline_kv_share.h` records the contracts a later implementation must use:

- **Per-rank layout and ownership.** A rank layout aligns every plane to 16 bytes and keeps combined
  rows separate from sealed indexer, key, and value planes. A page reference names both its logical
  rank and its physical `owner_rank`, plus a generation that changes on page reuse.
- **Dedup/layout identity.** Only immutable rows receive a logical dedup key. The key contains the
  global layer, sequence, block, context geometry, row format/stride, plane, and a stable
  publisher-supplied `content_id`; rank and local layer do not make distinct logical rows identical.
  Mutable rows and rows without a content identity are never content-deduplicated. Sequence/slot
  numbers alone are not content identities because slots are reused.
- **Admission.** `PipelineKvRankGrant` charges additional pages to the rank that owns the physical
  allocation. A shared page is not charged again to its reader. Every rank must pass before any
  rank maps a page; overflow and malformed rank lists cannot produce a partial plan.
- **Snapshot/restore.** A saved page reference includes its generation, sharing state, and
  immutability. Restore planning is side-effect-free and returns Keep only for an exact stable
  read-only reference or an exclusive rank-owned page. A shared or peer-owned writable page, a
  changed generation, or a missing current page takes Copy from an immutable saved page. A missing
  or mutable shared saved page invalidates the whole plan. A real restore must preflight every rank
  before applying any step.

## Why physical aliasing is still disabled

The existing VMM peer-access path grants read/write access. PP2 appends keys, values, and indexer
rows, seals pages, trims or resets caches, and restores snapshots. A shared writable page therefore
needs copy-on-write, not just a second mapping. In addition, the current Mistral 5 executor has no
content-based prefix publication or logical page table, and its sealed `block_table`, edge rings,
streams, and CUDA graphs are rank-local. Mapping a peer page without all of those protocols could
overwrite another rank's state or leave a stale block table after a trim.

## Remaining blockers for an actual cross-rank increment

1. Define a Mistral 5 logical page table with per-rank references, physical ownership, generations,
   and reference counts; publish only complete immutable pages and copy partial tails.
2. Add copy-on-write for append, sealing, rewind, reset/trim, snapshot restore, and image load, with
   all-rank preflight and rollback on allocation or copy failure.
3. Add peer-access preflight and read-only/access transitions, with per-rank stream ordering and
   graph-safe block-table publication. Do not use the existing read/write peer grant as a shortcut.
4. Integrate the row layout with `Core::each_plane`, `sealed_view`, image save/load, and cache
   identity; keep indexer rows and sealed key/value pages distinct.
5. Test on two real GPUs for numerical parity across prompt, decode, branches, snapshots, trims,
   and graph replay. The standalone host tests here do not establish that parity.

The tests in `tests/models/mistral5/test_pipeline_kv_share.cpp` exercise the host contracts only.
They are intentionally not a claim that physical cross-rank KV sharing is implemented.
