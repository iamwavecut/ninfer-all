# Server context cache

Select a cache tier and control prefix reuse.

[Return to HTTP serving](https://iamwavecut.github.io/ninfer-all/docs/serving.html)

## Choose the cache

Qwen3.5 and its variants use the [hybrid cache](https://iamwavecut.github.io/ninfer-all/docs/maintainer/hybrid-prefix-cache-spec.html).
It can reuse matching prompt blocks and recurrent snapshots. Use `--host-cache-mib` to set the host budget.
A value of zero keeps that cache on the GPU.

The host limits (`--host-state-slots`, `--host-kv-mib`) and history limits
(`--max-private-continuations`, `--max-shared-prefixes`) keep the selected cache.
The hybrid cache is the default for pipeline stages and tensor parallelism too. It shares the
immutable part of a direct graft and keeps the last partial page private. Use `--prefix-cache-file`
to save the host tier at shutdown. Use `--slot-save-path DIR` to save a single branch.
Use [release 2026-12-31.6](https://github.com/iamwavecut/ninfer-all/releases/tag/2026-12-31.6)
with the original model and GPU layout to open old checkpoint catalog files. Choose a new
slot filename for the tree. The server refuses to restore or replace an old slot file.
Send the full prompt again to populate the tree.
With several devices, `--kv-capacity auto` can use more VRAM than a single context window.
Set `--kv-capacity` to a token count to limit the pool.
For other model families, see [whole-sequence reuse](#context-cache-of-the-other-families).
Check [cache flags](https://iamwavecut.github.io/ninfer-all/docs/server-options.html#prefix-caching) before combining policies.

### Host memory

The budget is a ceiling. On native Linux every cache pins a reserve at startup and more memory in
the background as its entries fill what it holds, so a light load leaves the rest of the budget to
other processes. The cache evicts only at the budget. It stops growing where more would leave the
host less than 1 GiB of available memory, and works within what it holds until the next start.
`ninfer:context_occupancy{pool="host_pinned_bytes"}` shows the memory a cache holds.

The growing part is host memory that the NVIDIA driver allocates, because the driver can add it
without holding up the GPU's work. The kernel does not count it in a container's memory use.
Drivers 550, 580, 595, 610 and 620 have it, driver 535 does not. Without it the caches pin the whole
budget at startup. On Windows and WSL2 the Qwen3.5 family does so too
([Windows](https://iamwavecut.github.io/ninfer-all/docs/build-windows.html#build)).

On an RTX 4090 with an EPYC 7742 and the default 8 GiB budget, Qwen3.8-27B was ready in 4.8 s
instead of 8.6 to 8.9 s and used 6.5 GiB of host memory instead of 9.1 GiB after six conversations.
Qwen4-35B-A3B with experts in host memory used 35.8 GiB instead of 43.3 GiB while idle, and 38.0 GiB
after a chat with images. Times over the five loads measured, with the cache growing beside
requests, stayed within 1% of the build before. With `--disk-kv-restore`, the first turn of each
conversation after a restart took 15 to 25 ms more, about 405 ms, while the cache grew for it
(2026-12-31).

## Disk tier

`--disk-kv-path DIR` adds a disk tier. The hybrid
cache writes evicted checkpoints and those still resident at shutdown. Each checkpoint
references a chain of full blocks, its own partial block if present, and its state image.
A restore loads missing blocks into the host cache, or directly into device pages
when the host budget is zero. The checkpoint must fit in the selected tier. Missing or corrupt pages cause a cache miss. Media and
direct graft requests use in-memory reuse. Keep the same artifact path, modification
time, adapters, resolved rotation scaling, tensor layout and build when restarting. The hybrid files have a separate namespace.

The tree uses a separate directory within `DIR`. Old disk records omit the per-device layout.
The server leaves them in place and repeats prefill on a miss.

The prefix digest at the last token of each page and the execution profile identify
that page across restarts. Identical prefixes share pages. Each artifact and its
[DSpine](https://iamwavecut.github.io/ninfer-all/docs/maintainer/dspine.html) drafter have
a separate directory. KV format, stride and YaRN settings select the files in it.

`--disk-kv-gib` (default 64) is the total budget
for this model and profile. The tree allocates space for one state per 1,024 tokens
(the minimum gain for an extra endpoint). It uses the padded sizes of the state and
the main and optional backend pages. Each main page has a matching backend slot
when required. The remaining bytes buy more complete page pairs. Each file evicts
its least recently used entry first. This layout uses a separate directory.
The files of other models and profiles
under `DIR` neither count toward it nor are deleted: remove those you no longer need. The files are sparse until written, and a torn page fails its CRC and reads as
a miss. Gemma 4, Flint, Mistral 5 Nano, Muse Glimmer, DeepSeek-V4.1, Hy4-Flash, Inkling 2 and
Qwen3.8-Flash-Next keep a disk tier of their own ([below](#context-cache-of-the-other-families)).

Enable `--disk-kv-restore` to search the disk tier on a miss. An incomplete chain or a
failed read requires prefill. With `--no-disk-kv-write`, the server leaves disk entries
unchanged. The state partition can fill before the KV partition. In that case a
checkpoint can lose its state even if all its KV pages remain. Shutdown also
writes resident checkpoints and can replace earlier disk entries.

The tree tries the longest matching checkpoint first. It subtracts the CPU import
and GPU transfer times from the prefill time saved over the best resident prefix.
It measures the host copy and checksum rates on the staging buffers at startup.
The device profile supplies the transfer rate. A worker reads up to eight pages
at a time and uses the observed rate to check the remaining cost. It tries a shorter
checkpoint if the longer one is incomplete, exceeds the available capacity or costs
too much. The time already spent counts against the remaining benefit.

The request keeps its place at the head of the queue. Active requests can continue
while the worker reads. The worker borrows free pages from the host pool and reads
the missing KV directly into them. Other requests cannot use these pages until
the engine accepts the result. The disk arena holds one state and one partial page.
When the cache cannot import to host memory, the disk arena can stage up to one
state's worth of KV for the device. That path needs a separate temporary state.
If the time runs out, prefill can start while the last read finishes. The engine skips spills
while the worker owns the staging area. Clear and shutdown join the worker.

On Windows, a build configured with `-DNINFER_DIRECTSTORAGE=ON` fetches the DirectStorage 1.3
runtime and offers `--disk-kv-directstorage`: a restore then reads its pages into host memory
through a DirectStorage queue, every page of a staging batch in flight at once, instead of copying
from the mapped files. Each page is still checked against its CRC, and a batch that fails or does
not complete within 10 seconds falls back to the mapped reads. This path has been checked to compile
against Windows headers but has not been run.

## The tokens of earlier replies

The cache holds a reply as the tokens the model sampled. The next prompt brings that reply back as
text, and a model can spell a text in other tokens than the tokenizer does: one such place would end
the match there. In every family the server therefore keeps the sampled tokens of recent replies
and gives them back to the prompt where the returned text is the same:

- A reply counts as returned when the rendered conversation is the same from its start to the
  end of a run of ordinary text (the reasoning, the answer or a call's arguments between two of the
  model's marker tokens). An edit keeps the runs before it.
- The prompt's text never changes. Everything else takes the tokenizer's tokens: edited or trimmed
  text, a tool call whose JSON the client wrote again in another form, a reply another server
  wrote.
- Only the runs that differ from the tokenizer's are kept, in up to 16 MiB of host memory, the least
  recently used going first. A restart or `POST /v1/cache/clear` empties it, so the first turn
  after one can still read a reply again.
- A prompt that fits the context only in the tokenizer's tokens takes those.
- A reply with bytes that are not UTF-8 reaches the client with replacement characters, so its text
  cannot match.
- With `--no-prefix-reuse` a prompt takes the tokenizer's tokens only. So do the prompts of
  `/completion` and `/v1/completions`.

`sampled_tokens` in the [request log](https://iamwavecut.github.io/ninfer-all/docs/request-logs.html#structured-request-log) counts the prompt tokens taken this way.

Eight two-turn chats a model on an RTX 5090 (575 W, Linux, CUDA 13.4), one request at a time:
temperature 1, a fixed seed a chat, replies of up to 4,000 tokens, `preserve_thinking` on, and a
second turn that returns the reply unchanged and asks for a summary. The columns compare release
2026-12-22.4 with these tokens kept; both wrote the same first replies.

| Artifact | Replies read again | Prompt tokens read in the second turns | Longest second prompt, ms |
| --- | ---: | ---: | ---: |
| Mistral 5 Nano MXFP4, host experts | 3 → 0 of 8 | 12,088 → 93 | 1,397 → 64 |
| Inkling 2 Mini UD-IQ1_M | 4 → 0 of 8 | 13,349 → 106 | 508 → 49 |
| Ternary Bonsai 2 27B | 5 → 1 of 8 | 16,830 → 4,232 | 515 → 513 |
| Qwen4-35B-A3B UD-IQ1_S | 8 → 4 of 8 | 32,000 → 16,137 | 288 → 289 |
| Gemma 4 26B-A4B QAT Q4_0 | 8 → 8 of 8 | 11,001 → 11,001 | 91 → 91 |

Bonsai's remaining reply was cut at the token limit after a line break and spaces, which its
template trims. Qwen4's four held bytes that are not UTF-8. Gemma's template leaves the thought
block out of an earlier turn, so the prompt itself differs there; with thinking on all eight were
read again as well (11,792 tokens before and after).

## Context cache of the other families

Gemma 4, Flint, Mistral 5 Nano, Muse Glimmer, DeepSeek-V4.1, Hy4-Flash, Inkling 2 and
Qwen3.8-Flash-Next (with [dense Qwen4](https://iamwavecut.github.io/ninfer-all/docs/qwen4-dense.html)) keep a context cache of their own: images of a sequence's whole state
in pinned host memory, within
`--host-kv-mib` (or `--host-cache-mib`, 8 GiB by default). A sequence's state goes to an image
before another request takes the sequence, and so does the state where the frontend marks a prefix
that requests share, when copying it back costs less than computing it again; each family's guide
says what an image holds ([Gemma 4](https://iamwavecut.github.io/ninfer-all/docs/gemma4.html#prefix-reuse), [Flint](https://iamwavecut.github.io/ninfer-all/docs/flint.html#prefix-reuse),
[Mistral 5 Nano](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#prefix-reuse),
[DeepSeek-V4.1](https://iamwavecut.github.io/ninfer-all/docs/deepseek-v41.html#prefix-reuse), [Inkling 2](https://iamwavecut.github.io/ninfer-all/docs/inkling2.html#prefix-reuse),
[Qwen3.8-Flash-Next](https://iamwavecut.github.io/ninfer-all/docs/flash-memory.html#sequences-kv-and-the-context-cache)). A prompt on any
sequence resumes from the longest image it starts with. If another request stores a longer match
before the first prefill step, the waiting request can advance to it even after it has loaded a
shorter prefix. The final reuse count includes only the longest match. Once the prompt has
computed any tokens, it keeps that state. Qwen4 and Flash-Next can also share the active
sequence's [complete KV pages](#shared-pages).

With `--recency-eviction`, the store uses the time of the last hit or publication
to choose which idle images to release. This order takes precedence over branch
counts, restore counts, session keys and inherited demand. A prefix cache file
preserves the order. The separate disk tier has no usage log. At restart, it
assigns initial ages in directory scan order.

By default, when space runs out, the store keeps prefixes with more recent branches first, then those with
more recent restore activity. For equally popular states, it compares the tokens of prefill
that a restore saves per byte it can reclaim. It breaks ties by recency. Cold states with no
active branches or recent restores leave in order of last use. Several checkpoints along one branch
count once. A restore of a descendant refreshes its branch in each ancestor. Only the restored
state gains a new child. A lookup or a duplicate save gives no hit. A new tail can be skipped if it would
displace a reused prefix. A requested restore or explicit session save can still make room.

With `--context-cache-policy rolling`, a longer image can inherit demand from
the state that the request resumed. The store can replace an image with equal or
lower demand if it has no other active branches. A rewind past the restored
position discards the inherited demand. A session key cannot transfer demand
from a checkpoint held only by another named session.

The store ages this history as it handles new images and restores. One window is the number of
images of that size the host budget holds, with a minimum of eight. Each half window halves the weight of
earlier restores. A branch has weight only in its first window after use. Skipped
admissions also advance the clock. Leaving the server idle does not age the cache.

The store skips images larger than its budget, even with a disk tier. An image of a 6,434-token
prompt takes 3.1 GiB on Gemma 4 31B. Where a chat request's
last message ends, a sequence keeps a snapshot on the device instead of an image, which a repeat of
the prompt resumes from, and so does the next turn when the template renders what followed
differently; it goes to an image when another request takes the sequence. A next turn that keeps
what the template put after that message resumes past it: Gemma 4, Flint, Inkling 2 and Muse Glimmer take
the sequence back to where the new prompt departs from what it read, when their sliding-window rings
still hold that position's window; DeepSeek-V4.1, whose images take about 1 KB a position, keeps an
image where the last message ends and its snapshot where the prompt ends. Beyond that:

- **A document, then another question.** A prompt whose last message holds at least 768 tokens
  also keeps an image inside it, at the last multiple of 256 tokens at least 512 tokens before the
  message ends; with a shorter last message after one that long, at the boundary between them;
  never inside an image or video, and none within 64 tokens of another state the prompt keeps. A
  later prompt with the same document and a different question of up to 512 tokens resumes there,
  in the same message or the next. Inkling 2 on an RTX 3090, a record table and a question in one
  5,130-token user message: a different question reused 4,608 tokens, and its prompt took about
  480 ms instead of 2,565 ms. With experts in host memory or the artifact's files each prompt step
  copies or reads the experts it routes to, so a checkpoint between two step ends would cost every
  such prompt one more pass of them; the checkpoint then moves down to the end of a prompt step,
  counted from where the prompt resumes (every span of up to eight chunks, 16,384 tokens with host
  experts on an RTX 3090 or RTX 4090, every chunk where the device cache holds every expert, and
  the prompt's other kept states), and a prompt with no such end in reach keeps none. A prompt
  chunk's rows round with the chunk, so a prompt whose checkpoint lies off that grid can get
  another reply with its experts off the GPU than on it (a 2,305-token Gemma 4 prompt cut at 1,792
  tokens against 2,048). On
  DeepSeek-V4.1 with host experts, a checkpoint inside the span had made a 4,808-token prompt take
  7.4 s instead of 5.2 s, and a different question then 2.0 s instead of 4.6 s; Gemma 4, Flint and
  Inkling 2 measured the same trade ([prompt
  spans](https://iamwavecut.github.io/ninfer-all/docs/performance-gemma-flint.html#prompt-spans-with-host-and-disk-experts)). Qwen3.8-Flash-Next keeps the state inside its
  span and needs no move. The prompt that keeps a checkpoint pays for it: Inkling 2's first
  question above took 2,597 ms instead of 2,472 ms without one (its last chunk runs in two steps
  and the image is copied), and on DeepSeek-V4.1 a 20,459-token prompt with its checkpoint at
  16,384 took 17.0 s instead of 14.9 s, since the state kept there makes blocks 21 to 39 run the
  two chunks before it ([the prefill tail](https://iamwavecut.github.io/ninfer-all/docs/deepseek-execution.html#the-prefill-tail)); a different question
  then took 4.6 s instead of 13.7 s.
- **An edit before the last message.** A prompt that departs from what a sequence or an image
  read before its last message (an earlier message edited or dropped) resumes before that
  departure. For a future edit the server tries the last multiple of 256 tokens at or
  before the first difference. A later question can change an earlier digit of the same number.
  If that point adds no useful state, it tries the exact match. Two concurrent requests can
  share up to the exact difference. Stable prefill always requires a chunk boundary.
  The point must be at least 1,024 tokens in (128 on Qwen3.8-Flash-Next), outside all media,
  and at least 64 tokens from another state the prompt keeps. The conversation's next
  prompt, which keeps that edit and departs after it, resumes there instead of at the shared
  prefix. Inkling 2 with host experts on an RTX 3060, three requests of a conversation whose
  fourth and then sixth message changed
  ([#547](https://github.com/iamwavecut/ninfer-all/issues/547)): the third, 60,444 tokens, reused
  30,464 instead of 11,162 and took 31.9 s instead of 49.3 s; the second, which keeps the image,
  took 48.7 s against 49.0 s.
- **Disk tier.** With `--disk-kv-path DIR` the lowest priority images go to files, one each,
  in a directory per artifact, KV format and drafter beneath `DIR`, within `--disk-kv-gib`, which
  counts that directory only. Without a path, the disk tier is off. A clean stop also writes
  the images still only in host memory, within the cache budgets. Wait for the process to exit
  after `POST /shutdown`. Its HTTP 202 acknowledges the request before the save. The stop log
  lists new writes, images skipped by the budgets and the total size on disk, including files
  written earlier. Failed writes produce a warning.
  The files of the images that the next one would evict are written ahead, on a thread of their own,
  so an eviction frees their pages without a wait. When several images leave at once and a file is
  not ready, its write goes first and the eviction waits a second for it, or a second per GiB, and
  then drops the image. A drive that the last file showed to be slower than that is not waited for,
  and no older file makes room for one that would come too late. In a full tier the files of images
  that host memory still holds give way first.
  A file contains the whole image. If another branch still holds the same immutable prefix
  pages in RAM, a restore reserves and reads only the remaining bytes. After the last reader
  releases those pages or the process restarts, the restore reads the whole image.
  With `--disk-kv-restore` a prompt also resumes from a file, also one a previous run left; without
  it the tier only writes, and with `--no-disk-kv-write` it only restores and its files stay as they
  are. Inkling 2 with a 400 MiB host budget: the different question read its 320 MiB image back from
  disk, and its prompt took about 690 ms.
- **Prefix cache file.** With `--prefix-cache-file PATH` the server writes every image to `PATH` at
  a clean stop, the highest priority first, and reads them back at startup while the host budget
  holds them; a file another build wrote is not read. Inkling 2 after the probe above: 29 images in
  8.46 GB.
- **Session slots.** `POST /slots/{id}` saves and restores a sequence's session through the same
  images ([Slots](https://iamwavecut.github.io/ninfer-all/docs/server-endpoints.html#slots)).

### Stable prefill

On Qwen4 and Flash-Next, a concurrent request can introduce a cache checkpoint in the
middle of a prompt chunk. A shorter matrix product can round differently. Even with
temperature zero, the next token can then change.

Use `--stable-prefill` to keep the same text prefill steps with and without prefix reuse.
The engine starts at token zero and runs one chunk at a time, including a shorter final
chunk when needed. It rounds cache markers and shared prefixes down to a whole number of
chunks. A repeat must still compute the chunk that contains the last prompt token to obtain
its logits. For a common prefix of 1,698 tokens and `--prefill-chunk 512`, readers can reuse
1,536 tokens and compute the remaining 162 prefix tokens with their own question.

This mode can increase time to first token. In particular, short prompts have no complete
chunk to reuse. The engine does not pack prompts together or resume from a generated
continuation. Media prompts and branched reads bypass prefix reuse in this mode. The cache
stores these text checkpoints separately for each effective chunk size.

For comparisons, keep the same weights, device split, chunk size, KV format and decoding
settings. This option controls prompt boundaries. It does not fix a sampling seed or make
different GPU kernels, model builds or speculative decoders numerically identical.

## Branching conversations

Prefix reuse is on by default. A chat, an agent that reviews it, and a request that edits an
earlier message can continue the same history. They need no branch ID or extra switch. The
rendered tokens, media and execution settings must match through the point of reuse.

### Branching support by architecture

All text generation cores can remember a split after the checkpoint leaves memory.
The table shows what a branch can share. A matching prefix still needs a complete
restart state for every participating device.

| Model core | Common prefix | Private data on each branch |
| --- | --- | --- |
| Qwen3.5 dense and MoE, including Qwen3.6 and Qwen3.8 variants | Complete 64-token blocks in the tree, including pinned direct graft roots | The partial tail, changed blocks and recurrent or draft state for all visits |
| Flash-Next, Qwen4 dense and MoE, Edge0 | Immutable host pages and complete restored KV pages with their pooled keys | Incomplete index blocks, writable draft pages and recurrent state |
| Gemma 4, Flint, DeepSeek-V4.1-Flash, Hy4-Flash, Inkling 2, Neutrino-2, Mistral 5 Nano and Flash, Muse Glimmer | Immutable host pages from the same history when the image layout permits sharing | Changed pages and each model's mutable state, including windows and loop visits where applicable |

A loop requires a state for each visit. It does not by itself disable branching.
The Dexter action engine reuses unchanged input between steps. It has no text sessions.

### Checkpoint selection

- **A second continuation.** Before a new suffix changes a live state, the image cache tries to
  save that state in the existing host budget. If the state is already in the store, the new
  branch takes its immutable pages by reference. Disposable requests leave no private endpoint.
- **An edit.** The server restores the deepest compatible state it can use before the edit and
  reads the remaining tokens. It can split the conversation inside a page. A branch owns its
  changed tail and mutable state. A recurrent layer needs a saved state in addition to KV.
- **Concurrent requests.** When both prompts are known in time, the server can save a checkpoint
  for both during the first read. See [shared pages](#shared-pages).

The branching cache and the sequence image stores remember where requests diverge.
Each cache keeps up to 256 prefix fingerprints and positions in memory. An observation
can survive the loss of all pages and snapshots at that position. A later request that
reads the prefix again can save a checkpoint there. The planner considers the frequency
and age of each split, the work it saves and the cost of the image. An observation
cannot supply KV or recurrent state. Only a verified checkpoint can do that.
Clearing the cache also clears these observations.

The [Qwen3.5 hybrid cache](https://iamwavecut.github.io/ninfer-all/docs/maintainer/hybrid-prefix-cache-spec.html)
indexes blocks of 64 tokens and sparse snapshots. When two continuations differ in the next
block, even if they end inside it, the shared endpoint stays eligible for reuse. The index records how many tokens match inside the next block.
That match can guide a new checkpoint. For an edit in the last 64 tokens the planner prefers
a complete block if it still saves enough work. A retry that matches up to the last token
keeps its exact position. Only a complete saved state permits a restore.

A restore increases the weight of the state that served it. The weight halves every half window
of cache activity. The hybrid index counts one unit per new KV block. It counts a checkpoint
by its size in slabs when KV and states share a host budget. With separate state slots or
no host cache, each checkpoint counts as one unit. When a lane takes back its only copy of
an anonymous checkpoint, the nearest retained anonymous prefix can inherit its demand.
The image store counts image demand relative to the host budget.
Idle time alone does not age an entry. When a different workload uses the cache, older hits
lose weight. Active requests keep their pages. A checkpoint that no longer fits can be skipped.

The other families use [sequence images](#context-cache-of-the-other-families). For a long prompt
the server plans up to eight intermediate states before the first prompt step. It uses chunk
boundaries with resident weights and whole steps with offloaded experts. A call that spans
several chunks may need an extra step. The server skips points inside media or near another
checkpoint and budgets the private states together with the complete image. Each extra state
costs a copy, even if the chat never branches. A full tier can
evict earlier states. A branch that finds none reads the prompt from the start. As with other
cache hits, resuming a shorter prompt can change rounding and the generated text.

Saving a child refreshes
its immediate parent just after the child. Thus a cold leaf can leave first while another request
can still use the parent. A long conversation does not refresh every earlier turn this way.
New cache demand ages the votes and halves the weight of older hits. Idle time does not.

### Shared pages

Two text requests can share a prefix inside an unmarked message. The server must see both
requests before either has read past the point where it can save their common state.

- On Qwen4 and Flash-Next, `--host-cache-sharing` (on by default) lets the server save the state
  where the prompts first differ if they share at least 128 tokens. With
  [stable prefill](#stable-prefill), it rounds that position down to a full chunk first.
- The other families that store sequence images can stop at the first difference when the
  experts stay on the GPU. With host or disk experts they use a prompt step that both requests
  can share. The cut must be at least 1,024 tokens into the prompt. The estimated cost of copying
  the image must be less than the cost of reading the tokens after the last common checkpoint.
  A new cut can change rounding, as it can for an edit.

For sequence images the server compares the prefill time saved since the previous checkpoint
with one save and one restore. It uses the two transfer speeds from startup when available.
It learns prefill time per token from full, uncached text prompts of at least one chunk that
run alone. Until it has samples it assumes 0.2 ms per token and 12 GB/s in each direction.
A point that does not pay for both copies or cannot fit in RAM can be skipped.

For example, suppose the first 10,387 tokens match and both requests start at zero with
2,048-token chunks. If no other checkpoint intervenes, Qwen4 can save the state at token 10,387.
With stable prefill it can save at 10,240. The second request then reads the remaining 147 common
tokens before its own question.

Qwen4 and Flash-Next also share restored pages. While those pages are live, other
sequences that restore the image refer to the same complete 64-token KV pages, their scales and the
target indexer's 16 [pooled
keys](https://iamwavecut.github.io/ninfer-all/docs/flash-memory.html#pooled-index-keys) per page.
This works with resident and streamed KV. A rewind into a shared page copies the page and its pooled
keys before the sequence writes to it. The incomplete index block, the MTP index, any page that MTP
can still update, recurrent state and streamed device replicas stay private.
`RuntimeStats::shared_kv_tokens` counts the duplicate positions avoided. Startup still reserves
enough space for unrelated requests. `--no-host-cache-sharing` disables both kinds of sharing in
these families.

With a shared KV capacity, the engine checks the pages it needs to write before it restores a
stored prefix. It releases idle sequences first if those pages still have other readers.
If there is still too little space, the request keeps its current prefix or computes the prompt
from the start. Other requests keep their pages.

An image starts with the append-only KV of its whole 1,024-token blocks, block after block, and a
later image of the same conversation takes the 8 MiB pages that such blocks fill from the earlier
image and copies only what follows: the new blocks, the part of the last page, and the state that
every token changes (recurrent state, sliding-window rings, the drafter's). A page goes back to the
pool with the last image that holds it. With `--no-host-cache-sharing` every image is a whole copy,
so a conversation whose sequence other requests take between its turns keeps its first tokens' KV
once a turn.

Two images share a page only where one sequence wrote it, or loaded it from the other image:
conversations that only start with the same tokens keep their own copies, and after an edited or
regenerated turn the images share the pages before it. The prefix cache file holds a shared page
once and shares it again when it is read back; the disk tier's and the slots' files hold whole
images. Images written with and without sharing do not load into each other. A resumed prompt
continues from the same bytes either way.

When a sequence restores an earlier branch, it can still hold the beginning of that image.
The engine skips complete pages that belong to both the sequence and the saved image, up to
the earliest position the sequence rewound to. It copies the rest, including the mutable state.
A remapped device page table uses its own resident page references for this check.

Two chats that took turns on one sequence, with a 12 GiB budget on an RTX 3090 (DeepSeek-V4.1
without its Engram table): the images' host memory after five turns of each chat, and the prefix
cache file after 18 requests, the later ones also on a branch of one chat.

| Model | Tokens a chat | Images, off | Images, on | File, off | File, on |
|---|---:|---:|---:|---:|---:|
| Qwen4-35B-A3B UD-IQ1_S, `int8` KV | 17.7K | 5.16 GiB | 2.54 GiB | 12.36 GB | 4.48 GB |
| Flint UD-Q4_K_XL, host experts | 10.8K | 3.87 GiB | 1.62 GiB | 11.23 GB | 3.33 GB |
| Gemma 4 26B-A4B | 17.4K | 8.17 GiB | 6.12 GiB | 12.46 GB | 11.43 GB |
| Inkling 2 Mini UD-IQ4_XS | 11.5K | 9.42 GiB | 6.73 GiB | 12.37 GB | 12.59 GB |
| DeepSeek-V4.1-Flash Coder IQ2_XXS, host experts | 10.8K | 0.25 GiB | 0.24 GiB | 0.49 GB | 0.37 GB |

By the 18th request Gemma 4 and Inkling 2 had dropped images for the budget without sharing and
none with it. They gain less because their sliding-window rings are not shared, and DeepSeek-V4.1
because its images are a few pages long. Answers and cached tokens were the same with and without
sharing in every request, also after a restart through the file. The 18 requests took 19.4 s
without it and 15.7 s with it on Qwen4-35B-A3B, 12.2 and 11.9 s on Gemma 4, 18.1 and 17.8 s on
Inkling 2, 100.0 and 100.1 s on DeepSeek-V4.1 (one run each), and 13.1 and 12.7 to 12.8 s on Flint
(two runs).

Restoring a state block by block takes longer, and saving one that shares its pages far less. Two
Qwen4-35B-A3B UD-IQ1_S chats of 119K and 228K tokens that took turns on one sequence of an RTX 3090
(`int8` KV, a 40 GiB budget, one run each way), in each chat's four later turns:

| | 119K tokens, whole copies | 119K, shared | 228K, whole copies | 228K, shared |
|---|---:|---:|---:|---:|
| Restore | 60-61 ms | 69-70 ms | 113-114 ms | 130-131 ms |
| Save | 62 ms | 2.8-3.6 ms | 115-116 ms | 3.2-3.6 ms |
| Time to first token | 1.36-1.58 s | 0.22 s | 0.42-0.93 s | 0.29-0.30 s |

A chat's first image is a whole copy either way: at 226,560 tokens it took 115 ms as it was and
144 ms in blocks. Without sharing the time to first token includes pinning host pages for the whole
copies.

A prompt resumed from an image read back from the disk tier, the prefix cache file or a slot file
gets the same greedy tokens and log probabilities as one resumed from the image the live server
kept (Inkling 2, four questions after a restart, each way).
