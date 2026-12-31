# Hybrid cache eviction

Inspect the Engine interface and the eviction algorithm.

[Return to Hybrid prefix cache](https://iamwavecut.github.io/ninfer-all/docs/maintainer/hybrid-prefix-cache-spec.html)

## 8. Engine and API

### 8.1 Program API

```cpp
struct HybridAdmissionQuote {               // hybrid_quote(): the selected source, exact at admission
    std::uint64_t publication_order = 0;    // assigned by the resource manager
    runtime::Readiness readiness;           // Ready | TemporarilyBlocked | PermanentlyInfeasible
    runtime::LaneId destination;
    runtime::RequestPlanSummary summary;    // carries the reuse frontier, reported as cached_tokens
    std::shared_ptr<detail::HybridQuoteImpl> impl;
};
[[nodiscard]] HybridAdmissionQuote hybrid_quote(const PreparedPrompt&, const RequestBasePlan&,
                                                runtime::LaneId destination, bool may_wait);
[[nodiscard]] runtime::ContextTransactionReserveStatus
    hybrid_reserve_materialization(HybridAdmissionQuote&&, PreparedPrompt&&,
                                   runtime::CancellationFlagView);   // §6.4; progressed by
                                                                     // progress_context_transaction
[[nodiscard]] std::uint32_t hybrid_reclaim_device_kv(std::uint32_t main_pages,
                                                     std::uint32_t backend_pages);   // §9.5
[[nodiscard]] std::optional<std::uint32_t> hybrid_prefetch(const PreparedPrompt&,
                                                           const RequestBasePlan&);  // §6.6
[[nodiscard]] std::uint32_t hybrid_prefetch_room() const noexcept;
void set_hybrid_cost(const runtime::prefix_cache::CacheCostModel&);                   // §6.2
void set_hybrid_coalesce_wait_limit(double seconds);                                 // §12.2
[[nodiscard]] HybridCachePersistence attach_hybrid_cache_file(...);                  // §5.5
[[nodiscard]] std::optional<HybridCachePersistence> hybrid_shutdown_save() const;
[[nodiscard]] HybridPrefixCacheStats hybrid_stats() const noexcept;
// Unchanged: advance_prefill, decode, append_forced_tokens, commit, abort_pending, finish, abort.
```

Not called in Hybrid mode (retained for Legacy): `inspect_admission`, `seal_identity`,
`begin_pressure_planning`, `shared_capture_split_prefill_work`, `start_resource_transaction`,
`finalize_context_transaction`, `inspect_capture`, `checkpoint_recovery_work`,
`begin_capture_pressure_planning`, `shared_capture_matches`, `skip_capture`,
`reserve_active_capture*`, `retained_device_kv_pages`, `release_continuation`,
`release_shared_prefix`, `resource_revision`. The Hybrid methods throw `std::logic_error` in Legacy
mode and vice versa.

### 8.2 Engine

The Engine selects one of two resource managers at construction from `ContextCacheMode`. Legacy
keeps `ResourceManager` and the planners. Hybrid constructs `HybridResourceManager`, which presents
the same surface to the Engine core, so scheduling, prefill, decode and commit orchestration are
shared by both modes; it tracks lane ownership and forwards admission and terminal settlement,
while retention policy lives in the Program's index.

- Admission is the ordinary context transaction: quote, reserve, then
  `progress_context_transaction` until the started sequence is published (§6.4). Restores never
  hold it (§6.5).
- `ensure_base_plan` builds no candidates, and no `CaptureOffer` is produced: taps are internal to
  prefill.
- Device KV lease settlement evicts from the device LRU (`hybrid_reclaim_device_kv`) instead of
  releasing owners.
- While the FIFO head stays blocked, the Engine asks for a prefetch of its Host-only path (§6.6).
- `HybridPrefixCacheStats` feed `record_prefix_selection` and the request-log fields.

### 8.3 Frontend and protocol mapping

- The frontend supplies `block_hashes` and `tap_hints`. Explicit protocol markers give
  priority-1 taps. Automatic markers give structural hints for ordinary taps.
- A session key affects retention only. The cache always checks the token path, media and
  execution identity. A key cannot prove a match or limit reuse by another session.
  `allow_engine_automatic_shared_prefixes` controls catalog candidates.
- The worker records the last eligible completion for each of up to 256 named sessions.
  It uses submission order even when requests finish out of order. When the table fills,
  it replaces the entry with the lowest order and keeps that order as a lower bound for
  untracked keys. A late result can still supply anonymous content. A cancelled request,
  a disposable read or a request with `update_session_index=false` cannot move a binding.
- As a turn advances, a resumed endpoint that saves at least 1024 tokens over the
  nearest retained ancestor can stay in the normal eviction order. It needs a
  free snapshot slot for the next turn or a complete host copy of the endpoint.
  The new turn takes its accumulated demand once. The endpoint stays
  available for other branches without an extra copy or pin.
  A slot save can require an endpoint less than one block past the previous one.
  That endpoint can be beyond the next prompt's common prefix. In this case the
  previous checkpoint keeps its place and demand in the normal eviction order.
  With `--no-endpoint-anchors` the usual supersession rules apply.
- A session gives one vote to its endpoint or the deepest retained tap from that turn.
  The vote expires after as many cache admissions as there are device snapshot slots,
  with a minimum of eight and a maximum of 256. A new completion moves only its own vote.
  Multiple owners on one snapshot count once. Metadata holds no state or KV pages.
  It stays in memory and does not enter slot files or the disk cache.
- With `--release-diverged-checkpoints`, a newer completion compares the prompt at
  the previous session checkpoint. A different prefix gives that private checkpoint
  the lowest retention priority under pressure. An exact hit cancels the demotion.
  The comparison uses the prepared block index and the last partial block. Generated
  blocks carry the adapter key and all previous media. A hash collision can keep an
  old priority. Admission still checks content. A shorter prompt, an expired binding
  or a checkpoint held by another live owner cannot trigger this change.
- The other generation cores use the same session table. They prefer an idle slot without
  a live owner when reuse lengths match. In the image store a live owner breaks ties after
  branch counts and actual hits. The window uses the lane count for slots and the number
  of images that fit in host memory for stored images, with the same limits.
- External protocol behaviour is identical in both modes:
  - OpenAI `prompt_cache_*` and breakpoints, and Anthropic `cache_control` validation, limits
    (four distinct breakpoints) and error cases are unchanged.
  - In Hybrid mode, breakpoints mean "tap here" (priority 1). Protocol write-policy modes
    (`mode:"explicit"`, Anthropic `cache_control`-only requests) do not suppress automatic taps:
    taps are cheap and content-deduplicated, so markers can only add reuse.
  - `cached_tokens` and `cache_read_input_tokens` report `reuse_tokens`. The streaming
    `message_start` timing is unchanged, because the quote fixes the value at admission.

---

## 9. Eviction

By default, the index uses the cost and demand rules below. With
`--value-aware-demote`, both an incoming claim and an existing checkpoint use the
time saved since the nearest retained checkpoint, after restore cost, without
dividing by the number of bytes. Demand and age still apply. The device gives up
redundant copies before the last copy of a retained checkpoint. This can leave
a short device-only checkpoint in place of a copy that would save a host read.

The image stores use the time saved since the nearest surviving ancestor to break
ties in demand. The read cost counts only bytes above that ancestor. For idle
sequences with the same reuse and session priority, keep the longer usable
frontier. A disposable sequence contributes only its anchor.

With
`--recency-eviction`, the last hit or publication sets the priority of a
retained snapshot. This overrides rebuild cost. A new snapshot is the newest entry. A delayed host copy
keeps the timestamp of its source. Dead blocks and superseded snapshots still
leave first. When a device slot is needed, the oldest redundant copy goes
before any retained snapshot loses its last copy. Pins apply in both modes.
In recency mode the prefix cache file stores snapshots in order of last use,
oldest first. A smaller host tier loads the most recent records that fit.
For a file saved without this order, the reader uses the existing record order.

If the tree has no extra device images, the next request can reclaim an idle lane.
The index selects an unpinned superseded image first, then an image with a host copy,
then the least valuable unbacked image. A retained host state with no host KV keeps
its partial page on the device. If no state survives, the index releases that page.

### 9.1 Device KV (LRU, tail-first)

- One intrusive list of `Cached` device pages whose owner has no refs and no pins: nodes with
  `active_refs == 0 && restore_pins == 0`, and snapshot tails with `restore_pins == 0`.
- On a hit, touched nodes move to the MRU end.
- On release, nodes are appended in reverse block order.
- Allocation pops from the LRU head:
  - **Host-backed** entries (host `Resident`): drop the device copy. Free.
  - **Unbacked** entries, which occur only when the host is disabled, full, or write-through is
    still filling: the node loses its last copy, so apply §9.4.

Two lists are kept, *backed* and *unbacked*, and backed entries are always consumed first.

A snapshot tail joins the list only when its snapshot holds no Device slot, and it joins when the
snapshot gives the slot up (§9.2). The slot image is restorable only together with its tail, and
it costs at most one page per slot. A tail evicted alone left its snapshot in the slot but no
longer complete on the Device, so Host eviction (§9.3) deleted the snapshot instead of keeping its
Device copy. A larger Host tier backs more tails, which this list consumes first, so a rotation
of conversations resuming from slot snapshots reused fewer prompt tokens with 4 GiB than with
2 GiB (the numbers are in §9.3).

Only request admission can reclaim the last pages held by slot images. Its quote counts unpinned
slot tails alongside the two lists and excludes the path and tail it will pin. After both lists
are empty, admission releases an unpinned slot image with its tail, preferring a superseded image,
then one whose image and tail both have Host copies, then the least valuable remaining image.
Copying a new tap tail does not displace a slot image this way.

### 9.2 Device snapshot slots

Slots hold at most `D` images. A sequence about to snapshot past its previous snapshot (the one
it resumed from, or its previous tap in the same prompt) supersedes it first (§9.3), so the slot
comes from its own lineage when it can. A tap or endpoint takes a slot in this order:

1. a free slot;
2. a slot owned by a superseded snapshot, oldest supersession first; the snapshot keeps its Host
   copy or, without one, is deleted;
3. a slot owned by a Device-only snapshot (no Host copy: the Host tier is full, disabled or
   evicted it): the one with the lowest GDSF priority (§9.3), and only when the new snapshot's
   estimated priority (the hits its lineage carries, §9.3, and the blocks since the sequence's
   previous snapshot its own) is at least as high. The snapshot is lost, and `L` rises to its
   priority;
4. the least recently hit Host-backed snapshot's slot, which loses only its Device copy.

Otherwise the tap or endpoint is skipped, and `L` rises to its estimated priority, as if it had
been inserted and evicted at once. A Device-only owner's slot is its last copy, so value decides
there rather than recency: least-recently-hit eviction let a short request's snapshots push out the
snapshot a long conversation resumes from, and taking Host-backed slots first left owners that
Host eviction had made Device-only in their slots for good. Without the rise, nothing would age
owners that are never hit again: decision reads about a stream of new states hit each state's
snapshot two or three times, and once those snapshots filled the Host tier and the slots, every
later state's snapshot was refused (about 50 states into a run on an RTX 3090 with an 8 GiB Host
tier) and every read prefilled its state again. A snapshot that keeps its Host copy when its
slot goes puts its tail on the Device LRU (§9.1).

With separate state and KV limits the tree uses free host state slots for
asynchronous backups. When they fill, it keeps new states on the device.
It reclaims a redundant device copy before a unique one. If all eligible
device copies are unique, a request that can afford the victim can move it
to host memory. Under the default value policy the gain over
a retained host victim must also cover the cost of the write. Use the
device-to-host rate and batch cost. Divide by the same footprint as the
replay value when ranking by value per byte. A superseded host victim
can yield its storage immediately. The device slot waits for the transfer. Pinned images stay in place.
A zero host state count skips these transfers.

### 9.3 Host (superseded snapshots first, then GDSF; dead-KV first)

**Supersession.** In a conversation the next request resumes from the newest snapshot of its
lineage, not from the one the current request resumed from. When a sequence is about to publish a
deeper snapshot on its path, the snapshot it resumed from becomes *superseded*, and so does the
previous tap it captured in the same prompt when the new snapshot is a tap, before the new snapshot
takes a Device slot or Host slabs: only a request diverging before the newer snapshot (a retry, an
edit) can still use them. The endpoint leaves the prompt's last tap retained, since a next turn
whose template re-renders the reply (stripped thinking) resumes from that tap. For the same reason
an endpoint supersedes the snapshot its request resumed from only when that is an endpoint too (a
client that echoes the generated text resumes its next turn from the new endpoint): a tap or
boundary stays retained. A short follow-up turn captures no tap of its own (it is shorter than the
minimum tap separation), so its endpoint used to supersede the tap a re-rendering client's next
turn resumes from, and that turn missed under pressure. A hit on a superseded
snapshot retains it again, until that lineage moves on: the hit is as likely the same conversation
coming back, such as the next turn after a retry that resumed from the same tap. A tap that only the
next tap of its own prompt superseded is different. No request has resumed from it, so a hit on it
comes from a request that diverged from that prompt after the tap (another question about the same
document, an edit). Requests branch there, and each branch would supersede it again as it moves on,
so the hit makes the tap a *branch point*: nothing supersedes it, and GDSF alone values it (§5.5
saves the flag). A `Boundary` snapshot (a tap at a client breakpoint or structural boundary, or at
the divergence of coalesced requests, §12.2) may be shared by conversations, so it is superseded
only while no other conversation has continued from it: while the tree below it is a single chain.
Until then it is just its lineage's snapshot. A request with `CacheRetentionHint::Disposable` (the
decision endpoints' reads) has no lineage, since no request continues it, and supersedes nothing it
resumed from. The first of several reads that share a boundary would otherwise supersede it with its
endpoint, so far the only branch below the boundary, and the boundary would then give up its Device
slot and Host slabs first while the other reads still wait to resume from it.

A live session prevents another request from superseding its snapshot. A newer endpoint
of the same session can supersede it if no other live owner remains. Capacity pressure
can still evict it.

Allocation of `k` slabs:

1. **Dead KV sweep**: pop host-resident nodes with `live_snapshots_below == 0`,
   `active_refs == 0` and no pins, leaves first. These can never produce a hit.
2. Otherwise the oldest superseded snapshot gives up its host copy (`L` is unchanged), then
   repeat step 1. One still complete on the Device keeps that copy, whose slot goes first when a
   new snapshot needs one (§9.2); any other is deleted. Deleting the Device copy here too would let
   a lane's block write-through into a small Host tier at release delete the superseded taps of
   its prompt, and with them every snapshot the next question about the same document could resume
   from. For the same reason a lane's Host writes skip the newest tap that a later tap of its
   prompt superseded: its block write-through, whose blocks are that tap's own, and the image
   writes of its later taps and endpoint. When other conversations hold the Device slots, the taps
   of a new document's first question pass one slot along, each keeping only its Host copy, and the
   write-through used to evict them for their own blocks; the second question then recomputed the
   whole document (115,210 tokens after a four-conversation rotation with an 8 GiB Host tier, in
   the replay of §5.4). Once the Host tier is full, the next tap's image takes the same slabs:
   with the slot tails of §9.1 and without this rule, a 115,210-token document asked about after a
   three-conversation rotation with a 2 GiB Host tier was recomputed by all ten questions.
3. Otherwise evict the retained snapshot with minimum `H`, then repeat step 1 (its exclusive path
   has just become dead). Update `L := H(victim)`. A victim still complete on the Device (image in
   a device slot and tail resident) only gives up its host copy and stays restorable.

A snapshot image write stops at step 3 when the victim is worth more than the new snapshot
(`H(victim) > H(new)`): GDSF never inserts what it would evict next, and the new snapshot stays
Device-only (§9.2). One request can try to write several images. A refused image write raises
`L` to at least `H(new)` only when the victim has aged for half a hit window since publication
or its last restore. An inherited hit keeps its original time. A successful eviction still
raises `L` immediately. A lane's block write-through at
release stops at step 3 the same way at a victim worth more than the lane's most valuable retained
snapshot (`retained_priority` of the snapshots it published), and at every retained victim when
the lane published none: the blocks are worth what the snapshots anchored on them are worth.
Unbounded, a conversation's release evicted retained snapshots of the other conversations, which
are worth more, for blocks no snapshot of its own needed, and the next turn of each of them
prefilled its context again.

```text
H(s)  = L_s + F(s) · C(s) / Z(s)                // L_s: L when s was published or last hit
C(s)  = prefill_seconds(base=F_a, tokens=F_s−F_a) − restore_seconds(image)   // clamp ≥ 0
        where a = nearest retained (not superseded) snapshot above s on its path, whatever its
        tail (or root, F_a = 0)
Z(s)  = image_bytes + tail_bytes + exclusive_path_bytes(s)
        exclusive_path_bytes: host bytes of the nodes on path(s) below which s is the only
        retained snapshot
F(s)  = 1 + hits(s) + live(s)                   // live is zero or one, see §8.3
```

- Each snapshot records its nearest snapshot above it on its path (`ancestor`) and the snapshots
  that record it (`dependents`); a new snapshot between them takes over the dependents below it,
  and a removed one hands its dependents to its ancestor. `C` and `Z` are recomputed for the
  snapshot and for those whose nearest retained ancestor or exclusive path it changes, when it is
  published, hit, superseded, retained again or removed.
- Valuing against the nearest *retained* ancestor makes a conversation's newest endpoint carry the
  whole conversation-specific prefill (its superseded predecessors go first), and a shared
  boundary its own prefix. Valuing only against aligned (`tail_len == 0`) ancestors, as before,
  priced every tailed endpoint as a full re-prefill from the root: stale endpoints of long
  conversations crowded out shared boundaries and fresh endpoints, which were evicted before the
  next turn (the production agent log of 2026-09-26: 68 turns re-prefilled 758K tokens behind a
  stuck resume point, 24 subagent turns prefilled from the root beside a cached 19.8K-token
  shared prefix).
- `C` uses the same calibrated model as §6.2, so eviction and admission agree about value.
- **Rolling retention.** With `--context-cache-policy rolling`, a restore gives
  subsequent checkpoints the highest decayed hit count on the exact path to the
  restored snapshot. The index checks ownership for named snapshots. It counts
  overlapping demand once, with its original timestamp. A later tap can inherit
  demand even when the branch point stays in the index. The default transfers
  demand only when a snapshot gives way to its successor.
- **Hits.** The logical clock advances by one per inserted KV block. A published snapshot
  advances it by `image_slabs` when KV and state share a host budget. With separate
  state slots or no host cache, each snapshot advances it by one. The window is a third of the usable node capacity, at least one unit.
  A restore adds one to the previous weight after exponential decay. Each half window halves
  the weight. The index keeps the fraction and rounds only when it needs a hit count. Probes
  and publications earn no hits. Idle time does not advance this clock.
- When the lane takes an idle image without a host copy, the nearest retained ancestor
  can serve the next request. It keeps the larger of the two decayed weights and the
  later priority base. This applies to anonymous, retained images under value eviction.
  The handoff does not count as another restore.
- When a request supersedes the snapshot it resumed from, the successor can inherit that weight
  once, with its original timestamp. If the successor already exists, it keeps the larger of
  the two decayed weights. A late capture can inherit credit after the first publication.
  The periodic flag in a saved file records a return after half a window. It gives no extra
  eviction credit.

#### Earlier measurements with a discrete hit window

The following measurements used a cutoff at one window. The periodic variant kept half the
hits of a returning document for one more window. These results describe that experiment.

- Aging comes from `L` and from the hit window, so snapshots that are no longer hit fall behind new
  ones without timers. With `F` growing for good, a document hit nine times kept its rank long after
  its questions stopped (issue #222): a four-conversation rotation that followed it on an
  RTX 4090 (KV k8v4, 131,072-token cache, 8 GiB Host tier) reused 15 % of its 1,070,925 prompt
  tokens instead of 83 % on a fresh engine. Replaying that workload and its neighbours through the
  index (rotations of three to six conversations, documents of 57,741 and 115,210 tokens before or
  after them, a document asked about in bursts between conversation turns, conversations sharing a
  system prompt; Host tiers of 0 to 12 GiB), the window of a third, the lineage hits, the endpoint
  rule above, the write-through rule of step 2 and `D = C + 2` cut the modelled prefill time from
  83,443 s to 69,306 s in all 248 cases: 113 faster by more than 2 %, 3 slower. A document asked
  about again after 24 or 32 conversation turns with a 12 GiB Host tier has lost its rank by then
  and is recomputed once (+18 % and +14 %), and with a 1 GiB Host tier the finished conversations'
  lineage hits keep them ahead of new conversations sharing a system prompt (+13 %). The other
  windows tried changed the total by −0.1 % to +0.7 %: the whole capacity and a half slowed 9 and
  7 cases (by up to 38 % and 21 %), a quarter and a sixth 3 each (by up to 12 % and 15 %).
  Capping the hits a lineage passes on at 1, 2 or 4 did not help (+1.1 %, +0.1 %, 0 %).
- A later replay of 266 cases (the workloads above with `D = C + 2`, and a
  document asked about between the turns of a rotation of four to six conversations with 4 to
  12 GiB Host tiers) measured the slot tails of §9.1, step 2's rule for image writes, the
  write-through bound and the periodic half step together: the modelled prefill fell from
  79,045 s to 74,855 s, 42 cases faster by more than 2 %, 8 slower. Leaving one out gives
  78,484 s (slot tails), 77,358 s (image writes), 76,408 s (write-through bound) and 75,548 s (no
  half step). The half step for every branch point, burst or not, gives 75,204 s and 15 slower
  cases (up to +47 %); for periodic branch points only, 75,039 s. The slower cases: a
  57,741-token document before five conversations of 4,400-token turns or six of 8,900 with a
  2 GiB Host tier (+3.5 %, +12.1 %: more conversations resume than there are Device slots, so the
  owners of the slots replace one another); a document asked about after every 24 or 32
  4,400-token turns (+3.2 %, +4.0 %); a document asked about between the turns of four or five
  conversations of 8,900-token turns with 4 or 8 GiB (+3.1 % to +8.7 %); and 24 conversations
  sharing a system prompt with 1 GiB (+6.2 %). In issue #222's order (a 115,210-token document
  asked about ten times, then four conversations of 8,900-token turns) the rotation reused
  80.8 % of its prompt tokens with a 2 GiB Host tier, 5.8 % with 3 GiB and 17.5 % with 4 GiB
  before these rules, and 82.4 %, 82.4 % and 79.9 % with them. Of the cases in which a larger
  Host tier (0 to 12 GiB) was slower by more than 5 %, 6 of 17 remain, by up to 23 %.
- On an RTX 4090 (Qwen3.8-27B IQ3_S, KV k8v4, 131,072-token cache, one request at a time), the
  rotation in issue #222's order reused 889,765 of 1,068,544 prompt tokens with a 2 GiB Host tier
  and 791,976 with 4 GiB without a half step, 649,379 and 444,894 with a half step for every
  branch point, and 880,875 and 863,111 with the rules above. Against the branch-point half step,
  with a document asked about once per round of four conversations and 8 GiB the conversations
  reused 636,405 of 1,091,843 tokens instead of 408,919, and three cases lost: four conversations
  alone with 1 GiB (248,981 of 1,068,538 instead of 364,617), the document asked once per round
  of five conversations with 8 GiB (recomputed five times out of nine instead of twice, 705.3 s
  of prefill instead of 572.8 s), and six conversations of 8,900-token turns after a 57,741-token
  document with 2 GiB (133,511 of 1,602,812 instead of 142,322). Five conversations of
  4,400-token turns after that document reused 65,824 of 659,092 tokens, against 114,178 without
  a half step and 35,149 with the branch-point one.
- Victim selection scans the snapshot table, O(snapshots); valuation walks at most one path per
  affected snapshot. Snapshot count is bounded by `host_cache_bytes / image_bytes` (about 1,300
  for a 230 GiB Host tier with 27B DFlash2 images), so the policy is independent of the tier size:
  a small tier reaches step 2 and 3 often, a large one rarely.
- Pinned objects (`restore_pins`, `active_refs`, in-flight fills) are never evicted. Pinning a
  snapshot also pins its anchor path, so the path nodes keep their copies while it is pinned.

### 9.4 Losing the last copy

A node whose device and host copies are both gone is deleted together with its subtree. Every
snapshot anchored in the subtree is deleted, and `live_snapshots_below` is decremented along the
paths. A node with `active_refs > 0` always has a device copy, so this never affects an active
sequence. The subtree walk runs only in the unbacked cases of §9.1 and §9.2, and is bounded by
the subtree size.

### 9.5 Active guarantee

- Active entitlement is unchanged: the bounded output window, extension at round boundaries, and
  bounded completion when the pool cannot extend (paged-kv §6.2).
- Cached pages never count against it: `available = free + evictable`, so active growth always
  wins.
- Nothing active is ever evicted.

---
