# Resource scheduling and context reuse

The Engine selects the store from the model. The same selection applies to the server,
the CLI and in-process generation. Scoring uses a fresh context. With
`--no-prefix-reuse`, a generation request still reserves working memory. It publishes
no reusable checkpoint.

## Decision ownership

The scheduler controls admission order and the lifetime of each active lane.
The model Program owns the physical pages and state images. The shared
[prefix index](../../src/runtime/prefix_cache/) tracks identity, references and demand.
Each model must supply enough state to restart at a claimed position. A token match
alone cannot establish that the state is available.

- Qwen3.5 and variants use the [hybrid tree](https://iamwavecut.github.io/ninfer-all/docs/maintainer/hybrid-prefix-cache-spec.html).
  This includes pipeline stages, tensor parallelism and loop adapters. A checkpoint
  must cover every rank and visit, including the draft state required at that position.
- The other generation cores use [sequence images](https://iamwavecut.github.io/ninfer-all/docs/context-cache.html#context-cache-of-the-other-families).
  Their physical store depends on attention windows, recurrent state, compression,
  drafting and the number of devices. A shared lookup does not imply shared physical
  storage. The action engine has its own step protocol.

## Admission

Compare the cost of restoring a usable checkpoint and running the remaining prompt
with the cost of a fresh pass. Never start from a partial set of ranks or from a KV
block that lacks the required state. Active readers protect their paths. A writer
can extend an immutable path by taking a private tail. See
[admission and transfers](https://iamwavecut.github.io/ninfer-all/docs/maintainer/hybrid-admission.html).

## Resource transitions

The index can retain an observation after the last copy of a snapshot has gone.
An observation can suggest a later capture. It cannot authorize a restore.
Reclaim a redundant copy before the last usable one when the placement permits it.
Releasing a child releases its references. Other branches retain their shared blocks.
See [eviction and session order](https://iamwavecut.github.io/ninfer-all/docs/maintainer/hybrid-eviction.html).

## Configuration and bounds

The [Engine options](../../include/ninfer/engine_options.h) bound KV capacity, spare
state images and pinned host storage. A zero host budget still permits device reuse.
An explicit private limit also bounds retained histories. It does not allocate copies
of the context. See [server controls](https://iamwavecut.github.io/ninfer-all/docs/server-options.html#prefix-caching)
and [restart requirements](https://iamwavecut.github.io/ninfer-all/docs/context-cache.html#disk-tier).
