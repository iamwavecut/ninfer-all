# Flash-Next expert storage

Choose a cache size and divide work between the CPU and GPU.

[Return to Qwen3.8-Flash-Next](https://iamwavecut.github.io/ninfer-all/docs/qwen3-8-flash-next.html)

## Slots of the expert stream

Disk experts, and FP8 experts under both placements, stream through one pool of slots per device.
A read takes an empty slot first, then that of the coldest expert: the one with the smallest share
of its layer's routes, divided by one more than the layer's calls since it last had one. The share is
an average over the layer's calls in which a route weighs 1/1024 and a call half at most, so the end
of a prompt counts more than its start. The division lets the steps after a prompt soon count more
than the prompt.

A prompt span runs the layers one after another, and each of them routes to nearly all its experts,
so an order by recent use alone evicts the experts the next layers are about to need. In a span the
layers that already ran therefore give their experts first, beginning with what a layer holds beyond
three quarters of an equal part of the slots, and then the layers still to run, the last one first.

Experts read a decoded token, replayed through this order from recorded routes: 383 tokens of
Flash-Next over three texts, and ten replies of 700 tokens after prompts of up to 8,083 tokens by a
Qwen3.6-35B-A3B with 160 experts a layer. The share alone, with a route weighing 1/256, against the
share and the age. The prompts read the same number of experts within 0.5%.

| Slots, share of the experts | Flash-Next | Qwen3.6-35B-A3B, 160 experts |
|---|---|---|
| 16% | 94.8 to 91.3 | 124.9 to 111.5 |
| 26% | 46.5 to 43.6 | 80.9 to 74.5 |
| 33% | 28.1 to 26.0 | 59.6 to 56.2 |
| 42% | 14.2 to 13.3 | 39.1 to 38.1 |
| 60% | 2.4 to 2.4 | 15.7 to 15.2 |

Experts read on an RTX 3090 (24 GB) with the automatic cache, replayed from the traces of five
requests (four for Q8_0) or one scored text, by order:

| Experts | CLOCK | share alone, 1/256 | least possible |
|---|---:|---:|---:|
| Qwen4-35B-A3B Q8_0 from disk, chunks of 1,024 tokens | 46,388 | 28,593 | 23,108 |
| the same, 2,048 tokens | 37,310 | 24,209 | 18,625 |
| Qwen4-35B-A3B FP8, host | 53,373 | 36,168 | 27,274 |
| Flash-Next UD-IQ3_XXS from disk | 242,690 | 199,169 | 148,684 |
| the same, scoring | 285,767 | 197,942 | 194,028 |

Flash-Next UD-IQ3_XXS from disk on that card (350 W, files in the page cache, `--spec none`, BF16 KV,
one run each, equal tokens), CLOCK and the share alone:

| Prompt + output, tokens | Prompt, tok/s | Decode, tok/s |
|---|---:|---:|
| 14,839 + 256 | 1,575 -> 1,655 | 33.3 -> 34.8 |
| 3,208 + 256 | 851 -> 943 | 35.2 -> 39.8 |
| 24,198 + 256 | 1,781 -> 1,842 | 31.6 -> 33.7 |
| 14,839 + 1,024 | 1,587 -> 1,704 | 33.5 -> 36.0 |

The first step after a long prompt can take longer: 413 ms instead of 189 after 24,198 tokens.

## The expert cache

For Flash-Next, Qwen4-35B-A3B and Edge0 GGUF host or disk experts, `--expert-cache-mib N`
sets a ceiling. Each device gets an equal share. The ceiling includes whole slots, the mapped
pages that back extra slots and the slots borrowed from workspace. Staging buffers count as
workspace. Disk mode needs enough slots for the widest layer call. Use `0` only with all
experts pinned in host memory.

Startup reserves space for warm-up, then sizes the cache again after CUDA Graph capture and
snapshot allocation. Both `auto` and a numeric limit aim to leave 384 MiB free on each device.
The cache can use less than the ceiling. With WDDM the smaller of CUDA free memory and the
remaining local adapter budget limits growth when both are available. The OS can change its
budget. The startup line gives each device's cache size, elastic pages, workspace loans,
available bytes and budget source. A zero reading alone cannot identify paging.

To check a slowdown, compare the same requests with `auto` and a smaller limit. Keep the CPU
share, prompt buffers, context, model and route profile the same. Set
`--expert-prefill-buffers 2` for both runs with staged host experts. This also keeps
partially pinned Qwen4-35B-A3B on the same path with a GPU share of one. Check the
[expert counters](https://iamwavecut.github.io/ninfer-all/docs/request-logs.html) and the adapter budget.
A smaller cache can increase file traffic. To isolate CPU computation, set
`--expert-dma-share 1`. The host still reads any missing weights from the files.

With host experts the device cache's slots follow the expert tier that every MoE family with host or
disk experts shares (`core/expert_tier.h`), one pool of slots per layer. Each decode or verification
call adds one to the count of every (token, expert) pair it routes, and an expert's score is its
count divided by one more than the passes since a call last routed to it. A text layer's miss that
the GPU copies anyway takes a free slot at once, or that of the cached expert with the lowest score
which its call does not route (a prompt chunk of more than 64 tokens, which copies into a slot pool,
only a free one). A miss the CPU computes moves no expert bytes and enters only through a round, and
so does every miss of the MTP block.

Every four decode passes a round swaps the missing experts with the highest scores (and a count of at
least 2) into the slots with the lowest ones while the score grows, best gain first. It makes up to
128 swaps less the misses that entered by themselves since the last round. The MTP block, whose
misses never do, and free slots keep at least 32. Then every count is multiplied by 0.975 (by 0.5 for
Mistral 5 Nano). The passes until the next round start an equal share of the swaps each: their victims
leave the tables at once, and their candidates' copies run on a side stream beside the draft, ahead of
the next verification, whose missing experts would otherwise queue on the bus behind a whole round. The
MTP block's tables change behind the draft that reads them: a kernel takes them from pinned memory,
since the copy engine would first finish the candidates' copies while the next verification waits. The
candidates' table entries move to their slots once the copies have landed. Of a call's misses with
equally many pairs the GPU copies those with the highest counts, whose copies the cache is the
likeliest to use again, and the CPU computes the rest.

Prompt chunks feed the statistics only. A routing profile (`--expert-profile`, then embedded v4
counts, then the built-in profile for the family) fills the slots at startup and, ranking its counts
over every layer, gives each text layer the slots its most routed experts take; the MTP block keeps an
even share. The counts start at zero: seeded with the profile's, Flash-Next kept its experts too long
(189.3 tok/s on an RTX 4090 against 198.4, 116.9 on an RTX 3090 against 127.1). A run without the MTP
block (no drafts, DFlash2, perplexity) takes the text layers' counts of a profile recorded with it.

The score comes from replaying recorded routes through the tier's own code: 383 tokens of
Flash-Next over three texts with a pool of slots per layer, and ten replies of 700 tokens by a
Qwen3.6-35B-A3B with 160 experts a layer and one pool. Misses a token when the GPU copies every one
of them, against a tier without the age, whose misses enter only with 1.5 times the count of an
expert that leaves:

| Slots, share of the experts | Flash-Next | Qwen3.6-35B-A3B, 160 experts |
|---|---|---|
| 16% | 125.1 to 95.2 | 150.2 to 123.3 |
| 26% | 63.0 to 48.9 | 104.3 to 82.2 |
| 33% | 38.5 to 30.9 | 80.2 to 62.1 |
| 42% | 19.0 to 16.6 | 55.8 to 42.3 |
| 60% | 4.4 to 4.3 | 24.2 to 17.2 |

Decoding gained less, since a miss the GPU copies overlaps the experts it holds. tok/s of `ninfer`
with host experts, 512 tokens after a prompt of about 4,100, release 2026-12-24.7 without the age
against this rule, each run (RTX 4090 450 W on PCIe 4.0 x16, RTX 3090 370 W on PCIe 3.0 x16 with
a lab build of the rule; the answers are the same):

| Model, card | CPU share by measured speeds | `--expert-dma-share 0` |
|---|---|---|
| Flash-Next, RTX 4090 | 189.3, 198.6 to 197.8, 196.7 | 170.6, 171.5 to 189.2, 183.9 |
| Flash-Next, RTX 3090 | 120.8 to 126.2, 126.1 | 72.2 to 91.7, 91.2 |
| Qwen3.6-35B-A3B, 6 GiB cache, RTX 4090 | 238.6, 235.6 to 249.9, 249.4 | 216.1, 215.8 to 218.5, 218.8 |
| Mistral 5 Nano, RTX 4090 | 238.5, 238.2 to 237.0, 238.3 | 209.7, 209.9 to 219.2, 216.1 |

256 tokens after a prompt of 64,000 came as fast as before on the RTX 4090 (Flash-Next 158.0 to
158.1-158.6 tok/s, Nano 147.6 to 146.6-146.9). Flash-Next's disk experts decoded at 45.3-45.9 tok/s
before and 49.7-50.0 after on the RTX 3090, and at 70.1-81.5 and 73.1-84.7 on the RTX 4090.

With every miss on the CPU nothing enters between rounds, so the round's size counts: at most 32 swaps
decoded Flash-Next at 149.4 tok/s on the RTX 4090, 64 at 169.5-169.9, 128 at 183.5-188.9 and 256 at
193.8; Qwen3.6-35B-A3B at 207.1-207.9, 216.1-216.5, 220.1-220.4 and 215.0, and 512 at 151.5, more than
the calls between two rounds copy into the slots their victims left.

A prompt changes none of these counts and evicts nothing: the experts that earlier replies routed
serve the next reply better than those its prompt routed. Eight chats in turn (code, prose, a log,
Russian text and two short questions, 19 to 10,215 tokens), answered by Qwen3.6-35B-A3B with its
experts in host memory on an RTX 5070 12 GB (drafts off, the same answers, December 26, 2026), tok/s
of all replies:

| Cache | The prompt changes nothing | Its newest 64 tokens place experts | All of its tokens do |
|---|---:|---:|---:|
| automatic | 148.8 | 143.5 | 138.8 |
| 3 GiB | 123.9 | 121.6 | 117.3 |

A server that has just started gains nothing from its first prompt either. Its first reply, in the
same three cases: 152.1, 151.3 and 153.1 tok/s after 6,491 tokens of prose, 144.4, 136.6 and 132.5
after a log of 10,012 tokens, 148.4, 146.1 and 146.8 after 4,377 tokens of Russian text.

The other families' caches (`core/expert_delivery`) also take a routing profile's counts, scaled to
the sum the decode's counts settle to (four passes of a token's routes over 1 - 0.975).

These caches copy a round's candidates on the side stream after each decode or verification call,
the oldest first, 4 MiB a call (one expert at least), and a round swaps no more than the calls until
the next one copy. The copies share the card's copy engine with
the misses of the next layers, which wait behind them. With eight experts a call, 27 MB of Mistral
5 Nano's, host experts decoded more slowly. One `ninfer-serve` request, 256 tokens after a
4,096-token and a 64,000-token prompt, drafts off: Nano at 99.4 and 100.0 tok/s on an RTX 4090
against 104.8 and 104.3 with 4 MiB, 169.6-169.8 and 168.1 on an RTX 5090 against 173.4 and 169.1,
79.0-79.1 and 77.7-77.9 on an RTX 3090 against 82.1-82.4 and 80.5-80.8; with MTP 128.1 and 121.1-121.2 on the RTX 4090 against 137.4 and 130.3 (one
expert a call), 238.4-238.6 and 252.1-252.4 on the RTX 5090 against 245.4-247.1 and 255.4-256.8.
Gemma 4 26B-A4B with a 4 GiB cache decoded at 201.7-202.1 and 171.5 tok/s on the RTX 5090 against
201.0-207.1 and 174.1-176.8, Qwen3.6-35B-A3B at 174.9-175.4 and 111.7-118.9 against 174.4-177.0 and
120.5-120.7. The first token came as soon, and disk experts decoded within the runs' spread.

With host experts and space under the cache limit, the device buffers that prompt chunks copy a layer's
uncached experts into (`--expert-prefill-buffers`), the stack of a prompt span (40 KiB a span
token: 0.63 GiB for sixteen 1,024-token chunks) and the workspace that only the span's expert calls
reach (1.6 GiB of the 2.3 GiB a 16,384-token call takes) are cache slots between prompts: every layer
gets the same share of them, free until misses and rounds fill them. A prompt pass takes them
back: the warmest of the experts they hold move into the slots of colder ones in the cache's
own memory, the rest leave, and the copies into the buffers wait for the moves. The next decode
or verification pass returns them zeroed and refills them at once with the warmest experts the
cache lacks (those the tier counts at least twice), copied on the side stream as a round's are and
serving once a layer's copies have landed, so the decode after a prompt does not wait for many
rounds to fill them again; buffers' slots left over stay free. On an RTX 4090 with the IQ3_S
release's host experts the 256 tokens after a 31,865-token document decoded 1.052 times as fast as
without the refill (geomean over the nine `--kv-dtype` formats, 0.992-1.118); after short prompts
the ratio stayed within the run-to-run spread (code 0.993, prose 1.011).

The expert stream (disk experts, and FP8 experts under both placements) borrows a span's stack with
the same limit. A span takes it back, and the experts in it leave; the next pass
returns it zeroed, and misses take its slots before any other expert's. With UD-IQ3_XXS from disk
the loan raised decoding by 3-6%: 32.5 to 33.7 and 34.7 to 36.7 tokens/s on an RTX 3090, 51.9 to
53.5 and 57.5 to 60.2 on an RTX PRO 4500 Blackwell (256 tokens after prompts of 14,839 and 3,208,
one run each, equal tokens).

With host experts the GPU holds only the dense weights (3.7 GB for the Q2_0 release), the
per-request state and the expert cache; the host needs the expert banks in page-locked memory
(34 GB for Q2_0). With disk experts the host needs no copy of the banks at all: the expert cache
reads the missing experts from the artifact's files through the OS page cache, eight reads in
flight, into a 256 MB page-locked staging ring, so the page cache keeps whatever the system can
spare and the rest comes from the disk. [`--ngram-io mmap`](https://iamwavecut.github.io/ninfer-all/docs/flash-tables.html#the-n-gram-rows)
controls only table reads. Expert reads keep explicit I/O to overlap cold reads and report errors.
A read of the artifact's files that fails while the Engine
runs (an expert or an n-gram row) fails the requests of that round with `unavailable`; the expert
cache forgets what it held, the Engine counts an `engine_recoveries` and serves the queue on.

## Experts in unused context memory

With GGUF host or disk experts and CUDA virtual memory, the cache can also use context memory that
no conversation has reached: the indexer's pooled keys, the KV that stays on the device, the
streamed layers' pools and staging copy, and the recurrent states and snapshots of sequences that
hold nothing. Startup allocates everything at the full `--max-context` first, so a context that
starts always fits, then gives the memory past what each sequence holds to the cache as more slots
(one granule of CUDA virtual memory, 2 MiB, at a time, the experts the profile ranks next). Before a
pass runs past what its sequence has reached, the cache returns the memory of the next 4,096
positions: the warmest experts in those slots move into the slots of colder ones, the rest
leave. A reset sequence's memory goes back to the cache with its next short pass, which fills the
slots with the warmest experts the cache lacks, or before a prompt that borrows a
[prefill buffer](#a-prefill-buffer-from-unused-context-memory). Disk experts neither move nor come ahead: the
slots the cache returns are emptied, and later calls read what they route to into the slots it gets.
With several sequences, one that has been idle for ten seconds while another decodes moves to the
[context cache](https://iamwavecut.github.io/ninfer-all/docs/context-cache.html#context-cache-of-the-other-families) in host memory, and the next prompt
that continues it copies it back. The startup log reports how much context memory was released.
The part that exceeds the cache limit stays free. Native MoE experts keep context memory allocated.

Qwen4-35B-A3B UD-IQ4_XS on an RTX 3090 (390 W, EPYC 7K62, PCIe 4.0 x16), with another allocation
leaving the card the free memory of the first column: host experts, `int8` KV, MTP of four drafts,
the n-gram table in RAM, 256 tokens after each prompt, the mean of two rounds that differ by at most
2%. Decode tok/s with the context's memory allocated -> held by the cache; the answers are the same:

| Free memory | Context, requests | after 3,216 tokens | after 2,109 | after 28,647 |
|---|---|---:|---:|---:|
| 7,800 MiB | 262,144, one | 149.7 -> 168.5 | 115.7 -> 129.0 | 108.0 -> 117.0 |
| 7,800 MiB | 65,536, four | 127.3 -> 165.3 | 101.6 -> 124.0 | 90.7 -> 107.1 |
| 11,600 MiB | 1,048,576, one | 173.6 -> 217.6 | 132.9 -> 169.7 | 126.7 -> 162.2 |
| 11,600 MiB | 65,536, four | 194.7 -> 225.3 | 147.8 -> 174.4 | 144.8 -> 161.3 |

One request ran at a time, also where the server holds four. Prompts of 2,109 to 28,647 tokens took
between 12% less and 5% more time. With four sequences a prompt of 7 new tokens after a cached
conversation answered its first token after 54-96 ms instead of 43-56 ms; with one, after 40-67 ms
instead of 46-67 ms.

Four conversations of 26,706 to 29,063 tokens one after another (128 tokens each, 65,536 positions,
four sequences), then a chat of 3,216 tokens twice and the first conversation again, the same card
and two rounds, the same answers, decode tok/s:

| Free memory | the four conversations, mean | the chat | the chat again | the first conversation again |
|---|---:|---:|---:|---:|
| 7,800 MiB | 81.3 -> 92.9 | 119.6 -> 138.4 | 105.6 -> 125.7 | 85.6 -> 91.2 |
| 11,600 MiB | 132.9 -> 140.8 | 164.7 -> 186.7 | 162.3 -> 187.8 | 125.3 -> 136.0 |

One of the four decoded 9% slower with 7,800 MiB, where its rounds carried half the drafts. The first
token of the conversation that returned from host memory took 131-141 ms instead of 97-107 ms.

Disk experts gain more, since each expert the cache holds is one less to read. The same artifact with
`--expert-residency disk`, the files in the OS page cache, on an RTX PRO 4500 Blackwell (200 W, EPYC
7B13, PCIe 4.0 x16), `int8` KV, MTP of two drafts, the n-gram table in RAM, 256 tokens after each
prompt, the mean of two rounds, the answers the same:

| Free memory | Context, requests | after 3,216 tokens | after 2,109 | after 29,063 |
|---|---|---:|---:|---:|
| 7,800 MiB | 262,144, one | 36.7 -> 44.9 | 44.0 -> 54.6 | 45.8 -> 50.0 |
| 7,800 MiB | 65,536, four | did not start -> 37.3 | did not start -> 43.0 | did not start -> 41.6 |
| 11,600 MiB | 1,048,576, one | 41.3 -> 82.5 | 50.6 -> 108.5 | 52.0 -> 96.3 |
| 11,600 MiB | 65,536, four | 63.7 -> 90.6 | 79.8 -> 106.1 | 79.2 -> 97.8 |

Prompts took between 5% more and 22% less time.

## Prompt spans on small cards

A layer of a prompt span copies its missing experts once, so a longer span copies less for each
token. At `--max-concurrency 1` with host experts the limit is sixteen chunks. A card with little
free memory at startup takes sixteen only while its [prefill buffers](https://iamwavecut.github.io/ninfer-all/docs/flash-execution.html#execution) stay as many beside
them, and keeps eight otherwise. A buffer holds a whole layer's experts and may take half of the
free memory. Without one every chunk brings its own experts, and prompts run three to five times
slower.

One request on an RTX 5060 Ti 8 GB (PCIe 4.0 x8), Qwen4-35B-A3B with host experts and 65,536 tokens
of context, prompt tokens per second with eight and with sixteen chunks:

| Artifact | 9,252 tokens | 29,820 tokens |
|---|---:|---:|
| NVFP4 | 2,574 -> 3,619 | 3,532 -> 3,943 |
| UD-IQ4_XS | 2,915 -> 3,879 | 4,134 -> 4,176 |

### A prefill buffer from unused context memory

Startup plans for full contexts, and several request slots or a long BF16 context can leave no room
for a prefill buffer beside them. A long prompt then takes the buffer from
[the context memory that no conversation has reached](#experts-in-unused-context-memory). Contexts
come first: as the prompt fills its own context, the buffer gives way, and the rest of the prompt
runs without one. The expert cache gets the memory back at the next decode step. INT8 KV
(`--kv-dtype int8`) takes about half the memory of BF16 KV and leaves more room for the buffer.

The same card with four slots of 32,768 tokens (`--max-concurrency 4`), UD-IQ4_XS and BF16 KV,
without and with this buffer:

| Load | Without | With |
|---|---:|---:|
| one prompt of 9,252 tokens, tokens/s | 850 | 2,828 |
| one prompt of 29,820 tokens, tokens/s | 869 | 4,132 |
| four requests of 5,100 tokens and 200 of output each, all done in | 32.1 s | 20.4 s |
| four requests of 23,400 tokens and 200 of output each, all done in | 126.0 s | 48.7 s |

A card with 6 GB gains less on long prompts. With 2 GiB of this card taken and one slot of 32,768
tokens, the prompt of 9,252 tokens goes from 775 to 2,478 tokens/s, but the one of 29,820 tokens only
from 787 to 988, since its own context soon needs the memory. With INT8 KV the buffer fits at startup,
and that prompt runs at 3,946.

## Long prompts with disk experts

Each layer of a prompt span reads the experts its cache lacks from the files once, so a longer span
reads them for more tokens. At `--max-concurrency 1` with disk experts and a growing context, a
prompt runs in spans of up to 65,536 tokens, or 32,768, where the memory of the planes that hold
such a span's tokens (37 KiB a token of Qwen4-35B-A3B with the features of its drafter) is at most a
third of what is left for the cache. The planes past a span of sixteen chunks belong to the cache: a
prompt that needs them takes them back, and the first short pass after it returns them. Host experts
keep sixteen chunks: spans of 32 and 64 ran prompts of 30,831 and 122,320 tokens at 0.97-1.00 of
their speed on an RTX 4090. Looped models keep them too.

Prompt tok/s of Qwen4-35B-A3B's UD-IQ4_XS on an RTX PRO 4500 Blackwell (200 W, EPYC 7B13, the
n-gram table in RAM, INT8 KV, a context of 262,144), spans of sixteen chunks -> these, the mean of
two or three runs, with the artifact's pages in the OS page cache or evicted all along:

| Card memory | Expert file pages | 30,831 tokens | 122,320 tokens | 2,286 tokens after them |
|---|---|---:|---:|---:|
| 11,600 MiB | cached | 2,215 -> 3,609 | 3,189 -> 4,197 | 856 -> 942 |
| 11,600 MiB | evicted | 1,431 -> 1,873 | 1,423 -> 2,776 | 228 -> 187 |
| 7,800 MiB | cached | 1,903 -> 3,684 | 2,342 -> 3,847 | 705 -> 861 |
| 7,800 MiB | evicted | 948 -> 1,985 | 1,021 -> 2,094 | 219 -> 179 |

Every answer was the same. A short prompt right after a long one reads the experts the span's planes
displaced again, so with evicted pages it took 2 s longer, where the long prompt before it took 42
to 61 s less.

On one GPU with GGUF experts, excluding latent experts, prompt chunks can share a call to a
layer's experts. A span with a call of at least 256 tokens can prefetch the next layer into
slots outside the current call. The extra workspace returns to the expert cache between spans.

On an RTX 4090, Qwen4-35B-A3B UD-IQ4_XS with its IQ4_NL table, disk experts, a 70,000-token
context, one request and no drafts, these were the prompt and decode rates in tok/s for 256
generated tokens. Each pair compares the graph build with separate chunks to the same build
with grouping and prefetch. A second process held the indicated device memory. The 63,180-token
request reused 3,584 prompt tokens. One run per case, same output text.

| Memory held | 4,150 prompt | Decode | 63,180 prompt | Decode |
|---|---:|---:|---:|---:|
| 14,500 MiB | 2,789 → 4,004 | 92.8 → 86.9 | 5,754 → 9,184 | 74.1 → 76.5 |
| 9,600 MiB | 2,840 → 4,679 | 179.6 → 147.7 | 6,128 → 8,577 | 146.5 → 151.4 |
| 0 MiB | 2,960 → 4,348 | 220.7 → 224.1 | 7,234 → 9,076 | 208.9 → 211.1 |

A request that is cancelled during a span ends with it.

## Host experts that do not all fit

The engine pins host experts within available RAM. On Windows and WSL2 each physical GPU maps
the same pages, and all the mappings share one WDDM budget, the smallest a GPU reports. The engine
subtracts what every GPU has mapped already, divides the rest by the number of physical GPUs in the
group, then reserves 4 GiB and the sizes `--host-cache-mib N` and `--kv-host-mib N` ask for.
Where a KV cache that streams from RAM (`--kv-resident`) needs more than 3.5 GiB, the reserve is
its size and 512 MiB instead of 4 GiB. Requests that may share one context count as one.
Repeated ranks on one card count once. This allowance can move more experts to ordinary RAM or
files, which can increase transfer time. The engine checks the allowance again after uploading
device weights. Required blocks such as streamed Vision weights take priority.

`--expert-host-mib N` replaces the automatic allowance with a ceiling of `N` MiB of expert data.
Available RAM and registration failures still limit the block, and on Windows and WSL2 a streamed KV
cache with 512 MiB beside it. If registration fails, the engine releases earlier parts for later
allocations, up to the reserve above. The startup log separates the pinned
expert payload from the total pinned weights, which can also include Vision and mapped embeddings.

The experts the pinned block leaves go, in the same order, to a second block of ordinary host
memory while the available memory past the pinned block, less 4 GiB (or a larger streamed KV cache
and 512 MiB), holds them
(`--expert-locked-mib N` caps it, `0` leaves them all in the files). The engine locks it (`mlock`,
`VirtualLock`) where the host allows, so it is not paged out; WDDM does not charge it. A miss on
such an expert is copied from that memory into the staging buffers instead of read from the files,
and the CPU share computes it in place. The startup line names the locked amount, or memory the host
would not lock.

For Qwen4-35B-A3B GGUF with only some experts pinned, an explicit `--expert-dma-share 1`
uses the same shared slots as disk residency where the automatic cache would hold less than half
of the routed experts: the room is what the device has left beside the other weights, the
requests' context and 2,608 MiB for the step's buffers. The pinned projections still copy from RAM.
This path requires one GPU, concurrency one, automatic cache size and no forced graph,
explicit routing profile or recording, mapped misses, tail skip, route bias or prefill buffer
count. Look for `shared stream slots` at startup. It avoids per-layer staging; its decode steps,
verifications and draft chains replay CUDA graphs as disk experts' do
([execution](https://iamwavecut.github.io/ninfer-all/docs/flash-execution.html#execution)). To keep
per-layer staging for this case, set `--expert-prefill-buffers 2`. A numeric cache limit also keeps
per-layer staging. On an RTX 4090 with 5,824 MiB of the 17,168 MiB of experts pinned and MTP drafts,
256 tokens after a 4,150- and a 63,180-token prompt (prompt / decode tok/s, one run each; another
process held device memory to shrink the cache; the cache column is staging's; at the first two
sizes a lab build forced the shared slots, which the engine does not choose there):

| Expert cache | Shared slots, 4k | Staging, 4k | Shared slots, 64k | Staging, 64k |
|---|---|---|---|---|
| 17,204 MiB, every expert | 3,544 / 326.6 | 5,032 / 371.4 | 7,140 / 244.3 | 10,013 / 254.9 |
| 12,734 MiB | 3,534 / 314.5 | 5,038 / 268.8 | 6,568 / 219.1 | 10,128 / 229.3 |
| 9,137 MiB | 3,517 / 270.9 | 5,020 / 213.7 | 6,485 / 185.9 | 10,150 / 179.1 |
| 6,333 MiB | 3,432 / 201.1 | 4,707 / 158.1 | 6,298 / 140.7 | 9,921 / 120.1 |
| 4,304 MiB | 3,296 / 141.7 | 4,603 / 112.8 | 6,254 / 99.3 | 8,379 / 78.4 |

The shared slots read prompts 25 to 37% more slowly at every size. They decode faster after the
short prompt where the cache holds three quarters of the experts or less, and after the long one
where it holds about half or less. The same 4,150-token prompt sent again, read from the context
cache, decoded 303.8 tok/s from the shared slots against 325.2 from staging with 9,137 MiB, and
146.5 against 140.9 with 4,304 MiB.

With per-layer staging, experts outside the block remain host experts. The cache, its misses, the CPU share and
the prompt buffers work as above, and a miss on such an expert weighs more in the score that keeps
an expert in the [cache](#the-expert-cache): twice a pinned one's when ordinary host memory holds it, four
times when only the files do. The disk stream's shared slots weigh theirs the same way, and so do
the caches of the other families. Replayed on the two models' recorded routes, with the
cost of a miss in copies from pinned memory:

| Cache, pinned share of the experts | A file read costs | Flash-Next, a token | Qwen3.6-35B-A3B, 160 experts, a token |
|---|---|---|---|
| 16%, 30% | 1.5 | 108.6 to 101.1 | 164.7 to 163.9 |
| 16%, 30% | 8 | 341.2 to 248.4 | 694.5 to 611.2 |
| 33%, 50% | 1.25 | 28.1 to 25.1 | 69.7 to 71.2 |
| 33%, 50% | 3 | 48.1 to 37.8 | 118.9 to 103.8 |
| 33%, 50% | 8 | 105.2 to 73.8 | 259.3 to 196.8 |

An expert outside the block is copied from the locked block, or read from the
artifact's files through the OS page cache past it, when a call needs it and no cache slot holds it. The expert profile
(`--expert-profile`, embedded v4 counts or the built-in counts) keeps such reads rare: the block takes first the most
routed experts past those the device cache will hold, since a miss falls on them, then the cached
ones, and the rarest stay in the files. Without a profile the block holds the first experts in the
artifact's order. The results equal a run with every expert pinned and a disk run. Qwen3.8-Flash-Next
UD-IQ3_XXS with its IQ4_NL table on an RTX 3090 (350 W, PCIe 4.0 x16, 24 GB, EPYC 7B12, automatic
cache, DFlash2 with four drafts, equal tokens), prompt then decode speed; the two partial rows are
the medians of three runs, the others one run:

| Experts | 4,139-token prompt, then 256 tokens | 64,046-token prompt, then 256 tokens |
|---|---|---|
| all pinned, 47,963 MiB | 2,134 tok/s, 79.7 tok/s | 2,824 tok/s, 76.3 tok/s |
| 27,000 MiB pinned, the rest in host memory | 1,676 tok/s, 69.7 tok/s | 2,815 tok/s, 73.6 tok/s |
| 27,000 MiB pinned, the rest in the files (`--expert-locked-mib 0`) | 1,647 tok/s, 61.6 tok/s | 2,789 tok/s, 59.0 tok/s |
| `--expert-residency disk` | 642 tok/s, 34.1 tok/s | 1,806 tok/s, 30.4 tok/s |

The host's container did not allow the lock, so the block stayed ordinary memory; the host held the
files in its page cache, and a file read from the drive takes longer.

`--expert-misses mapped` and `--expert-cache-mib 0` are refused, as the GPU cannot read an expert
in a file. Native (non-GGUF) host banks register per layer and are not divided this way.

Native host banks copy every miss to the GPU by default (`--expert-dma-share 1`). Values below one
let the CPU compute a share of the missing experts; this mode is experimental: on one RTX 3090 with
an 8-core EPYC 7302P it decoded 3.1 tok/s at a share of 0 and 5.3 at 0.5 against 31.4 at 1, and its
logits stay within top-1 but are not numerically qualified (maximum relative L2 0.32-0.60 against
resident experts). A GGUF bank, including a GGUF MTP companion beside native text weights, keeps
its GPU route. Linux registers native weight objects separately; Windows uses pageable weights and
bounded pinned staging. Use `--max-concurrency 1` for native host execution. Under WDDM (Windows,
and WSL2, recognised by `/dev/dxg`) a device's copies may queue behind one another whatever their
streams, so the tables, the CPU/GPU partition and the CPU's sum that a decode graph takes after it
waited for the host reach the device through mapped host memory and a copy kernel; a queued copy
there would hold back the expert copies that end the wait. For native experts the host publishes
the list of missing weights before the layer runs and any adaptive admission after its last read.
The compute stream copies both lists in order. Each rank reads mapped registered weights directly
or uses additional pinned staging for at most one call's distinct experts in one layer.
For the same reason the staged misses of GGUF host experts reach the device there by a copy kernel
that reads them in place, not by the copy engine: a decode or verification call's misses and
admissions, while a replayed layer waits for them; prompt chunks keep the copy engine. The service
only lists such a call's copies: after the call's cached experts a kernel waits on the device until
the list is published, then copies it, and the call's second stage follows, so the service submits
no device work there. On a card that reads weights ahead
([weight read-ahead](https://iamwavecut.github.io/ninfer-all/docs/flash-performance.html#weight-read-ahead)) a call of one token copies its misses with that kernel
on every driver, because the lanes are a branch beside the graph's wait: device work the service
submitted there never finished. [Latent experts](https://iamwavecut.github.io/ninfer-all/docs/edge0.html#run)
read nothing ahead there. They follow the same queue rules as the other experts.

On native Linux, a CUDA Graph can also stall if its host worker needs a queue that the graph holds.
On Pascal, Volta and Turing the engine uses mapped copies for these exchanges even with
the default connection count. A Qwen4 decode with host experts
stalled on an RTX 2080 Ti with both connection limits unset. On Ampere and newer GPUs, which
support a separate copy limit, the engine uses this path if either
[CUDA connection limit](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/environment-variables.html#cuda-device-max-connections)
(`CUDA_DEVICE_MAX_CONNECTIONS` or `CUDA_DEVICE_MAX_COPY_CONNECTIONS`) is below eight.
Ranks that share a service use mapped copies if any of them needs that path.
The same rule applies to host and disk experts in other families that wait for copies inside a graph.

## The CPU share

Requests that miss the expert cache give priority to experts with more token assignments.
On a tie the lower expert ID comes first. The GPU gets the front of the list and the CPU can
take eligible experts from the end. The shared expert delivery path reads counts from the
device. Flash-Next and Qwen4-35B-A3B count the assignments in one pass on the host. Their
cache also protects each routed expert that is already resident from eviction during the call.
A list that already has this order needs no sort.

On a Linux EPYC 7713 host (GCC, `-O3`), ranking Qwen4-35B-A3B misses took the following
time per call. The test rotated through 32 lists of eight distinct random experts per token
out of 256. Odd IDs were missing. The previous loop scanned all assignments for each miss.
The lists and eviction masks matched for all 224 inputs.

| Tokens | 1 | 8 | 32 | 64 | 256 | 1,024 | 2,048 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Repeated scans, µs | 0.146 | 0.725 | 5.11 | 11.91 | 48.53 | 183.02 | 362.33 |
| One pass, µs | 0.101 | 0.343 | 1.32 | 2.77 | 6.94 | 11.40 | 17.22 |

These are host operation times. On a 450 W RTX 4090 with CUDA 13.4, Qwen4-35B-A3B
UD-IQ4_XS, IQ4_NL table, disk experts, an 8,192 MiB cache and no drafts, prompts of
2,684 and 2,070 tokens returned the same 128 greedy IDs per prompt as before.
Both runs kept the same expert hit rates (75.1% and 74.3%) and transfer volumes.

The disk service reads on demand. In a trace of those prompts, the previous miss list
for the same layer predicted none of the next misses at 8,192 MiB. At 512 MiB only
25.3% and 23.3% of those predictions hit. Replaying a list would spend most of the
reads on experts the next request for that layer did not need. This trace counts only
single-token requests with at least one miss.

With `--expert-residency disk`, the CPU shares only calls of up to eight tokens, and it computes its
experts from the bytes read from the file. Wider calls run every expert on the GPU, and so do
row-scaled FP8 experts. This also applies to Qwen4-35B-A3B and Edge0. `--expert-dma-share`,
`--expert-cpu-threads` and `--expert-route-bias` act on those narrow calls as with host experts.

With GGUF or STQ host experts, CPU threads compute part of a call's missing experts from their
stored rows while the GPU copies and runs the rest (`--expert-dma-share auto`, the default, or a
fixed share below `1`); the GPU then adds the CPU's products into the same fixed-point sum as its
own. Of GGUF experts the CPU reproduces the vector kernel, which rounds each 32 activations' q8_1
scale to binary16 where the matrix kernel keeps it in FP32 and sums in another order, so it takes
only experts that the GPU would run on the vector kernel in every placement: in a call of up to
eight tokens (a decode step, one request's verification) any missing expert, and in a call of 9 to
64 tokens (a round of several requests' verifications, a short prompt chunk) those with at most
eight pairs, which `ops::moe_experts_gguf` runs on the vector kernel there while the others take the
matrix kernel. STQ rows are integer sums, the same bits in every kernel, and the CPU takes them in
the same calls. Wider calls (prompt chunks) run every expert on the GPU. A call's result therefore
does not depend on where its experts reside. A fixed share gives the CPU the experts with the fewest
pairs. `auto` gives each call the split whose copies and CPU products end
soonest by two straight lines fitted to earlier calls' copy and CPU times (a sample counts at most
four times or a quarter of its line's value); a side left unused for eight calls takes one expert,
so both lines follow the machine. While it stays out, each such probe comes after twice as many
calls as the one before, up to 128, and its time counts for the calls it stands for.

The vector kernel computes a few-pair expert's products more slowly than the matrix kernel, so the
division costs cached and device experts some speed. On an RTX A6000 (two Xeon E5-2699 v4 sockets
with a 10.56-CPU quota, PCIe 3.0 x16, the Q2_0 release, `--max-concurrency 8`, 2026-11-11), against
the matrix kernel for every expert of those calls (the CPU then shared calls of up to eight tokens
only): with host experts and a 12 GiB cache filled from the text layers' routing profile, 48-token
perplexity windows scored 77.3-78.9 instead of 44.6-44.9 tokens/s, eight requests under
`--spec mtp --draft-tokens 3` decoded 98.4-103.6 instead of 59.9-62.1, and a fresh 44- to 46-token
prompt's first token came after 176-242 instead of 277-438 ms; with the automatic cache (34.1 GiB)
the eight requests decoded 174.4-174.6 instead of 168.0-176.9 tokens/s and the first token came
after 116-118 instead of 112-114 ms; device experts scored 267.7-269.6 instead of 288.2-289.8
tokens/s on the 48-token windows and decoded 176.3-181.2 instead of 173.3-177.3 under MTP. On
48-token windows over 40 KB with the 12 GiB cache, `auto` scored 70.5 tokens/s and the fixed shares
`1`, `0.75` and `0.5` 43.4, 51.4 and 65.3. An expert the CPU computed takes no slot and crosses no
bus; the expert cache's rounds decide whether it enters the cache ([the expert
cache](#the-expert-cache)). The CPU threads are pinned one to a physical core and spin while
requests decode, so a call's products start without a wake-up; the thread that drives the GPU is
left unpinned.

The default pool has a thread per physical core, and leaves one usable CPU in eight free where cores
have no second hardware thread. With disk experts it stays [under one L3 cache](https://iamwavecut.github.io/ninfer-all/docs/expert-disk-reads.html#the-cpu-threads-and-the-processors-caches). Qwen4-35B-A3B UD-IQ4_XS with its experts in host memory and a 4 GiB
device cache, one request without drafting, on an RTX 5090 D and a Core Ultra 7 270K Plus (24 cores
without hyper-threading, 8 of them performance cores, a container quota of 23 CPUs, where the default
is 19 threads):

| threads | 4, performance cores | 7, performance cores | 8 | 12 | 16 | 20 | 22 | 24 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| decode, tok/s | 154.6 | 163.8 | 158.1 | 164.8 | 170.3 | 176.5 | 168.1 | 59.7 |

#### CPU threads under a quota

A container's CPU limit (`docker run --cpus`, most rented hosts) counts processor time and not cores.
One GPU's pool takes one thread per physical core up to 24 threads, or the quota's share of the cores
where that is more, and leaves an eighth of the quota and half a CPU to the other threads. Pools of
several GPUs together take the share, because each GPU has threads of its own to run. A pool that
needs the whole quota is throttled: it stops until the next scheduling period.

One greedy request of 256 tokens at a time, experts in host memory, tok/s for a chat, code, an edit
and a table, 2026-12-26. The texts do not depend on the thread count:

| Host, card and model | Drafts | Threads | Chat | Code | Edit | Table |
|---|---|---|---:|---:|---:|---:|
| i7-4930K (6 cores, 12 CPUs), quota 5.76, RTX 3060 12 GB, Qwen4-35B-A3B IQ3_XXS Uncensored | none | 2 | 66.4 | 69.5 | 57.6 | 65.5 |
| | | 3 | 70.8 | 73.1 | 61.2 | 66.3 |
| | | 4 (default) | 74.2 | 76.6 | 65.0 | 69.8 |
| | | 5 | 69.0 | 71.1 | 60.6 | 68.1 |
| | MTP | 2 | 91.5 | 95.0 | 134.8 | 103.2 |
| | | 4 (default) | 100.5 | 102.9 | 145.7 | 118.0 |
| | | 5 | 98.9 | 98.9 | 144.8 | 109.8 |
| Ryzen 9 5900XT (16 cores, 32 CPUs), quota 10.24, RTX 5060 Ti 8 GB, Qwen4-35B-A3B UD-IQ4_XS | none | 5 | 50.6 | 50.8 | 46.4 | 51.6 |
| | | 8 (default) | 52.2 | 52.4 | 49.1 | 53.5 |
| | | 10 | 48.1 | 47.3 | 43.5 | 49.6 |
| | MTP | 5 | 93.3 | 96.7 | 102.4 | 100.6 |
| | | 8 (default) | 95.3 | 111.4 | 117.9 | 103.2 |
| | | 10 | 93.8 | 97.0 | 98.1 | 93.8 |
| i5-9600K (6 cores), quota 2.88, RTX 3060 8 GB, Tess 4.5 | none | 1 | 19.0 | 18.4 | 17.3 | 18.4 |
| | | 2 (default) | 19.8 | 19.2 | 18.2 | 19.1 |
| | | 3 | 16.0 | 15.2 | 14.9 | 14.4 |

The Ryzen host's rows are its first round. A second one, with 5 and 8 threads only, was faster and had
the two level: 54.5 and 55.6 tok/s for the chat without drafts, 109.7 and 109.3 with MTP. On the i5
host the default of two threads still meets the quota's limit in 680 of 879 scheduling periods, and
decodes 4 to 5% faster than one thread.

#### Products on the CPU

The CPU computes the GPU's decode products bit for bit, so outputs, log probabilities and context
images do not depend on the share, on `auto`'s choices or on the thread count. The activations are
quantized as the GPU quantizes them (q8_1: per 32 values `d = amax / 127`, codes `round(v / d)`,
`d` rounded to binary16). A 32-value slice gives the exact integer dot of its codes and the
activation's, and its product is `(factor * d) * dot`, each step rounded, with the slice's exact
factor (the block's binary16 multiplier times its integer scale); IQ2_XS's, IQ2_S's and IQ1_M's are
`d * fma(factor0, dot0, factor1 * dot1)` over their two halves (IQ1_M's codes are eight times its
values, `8c - 7` or `8c - 9`, and its factors `d (2s + 1) / 8` carry the eighth), Q6_K's
`d * (factor0 * dot0 + factor1 * dot1)`, Q2_K's `d * fma(factor0, dot0, factor1 * dot1)` with each
half's minimum times the sum of its activation codes taken off inside by a fused step, Q4_K's and
Q5_K's `(factor * d) * dot` less the block's minimum times the slice's activation sum (q8_1's `s`),
and IQ1_S's `factor * fma(d, dot, (delta - 1) * s)` over its codes 0 to 2. Slice `s` joins lane
`s mod 32` in slice order, and the 32 lanes meet as in a warp's butterfly (16, 8, 4, 2, 1 apart).
SiLU (and Gemma 4's GELU) is `ops/common/silu.h` on both sides, built from correctly rounded
operations only, and the middle is rounded to BF16 before it is quantized for the down product. No
compiler fuses these steps on either side: the GPU kernels spell them with `_rn` intrinsics and the
CPU sources build without floating-point contraction. Q1_0, Q2_0, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0,
Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, NVFP4
and the trellis types TQ2_T, TQK6, TQK7, TQP5, TQP6 and TQP7 have CPU products, as have
TernaryNet's T3_2 and P5_1. The CPU selects AVX2 with FMA and F16C when available. On x86 machines
with AVX and SSE4.1 but without that combination, including Ivy Bridge, it uses 128-bit integer
operations. Each half of a 32-value slice widens signed bytes to 16 bits before the dot product.
This route shares the portable scale arithmetic, explicit fused operations, reduction and
activations. Other CPUs use portable C++ throughout. All routes produce the same bits.

Processors with AVX-512 (AVX512F, VL, BW, DQ and VNNI, with BMI2: AMD Zen 4 and later, Intel Xeon
since Cascade Lake, Core of the 10th and 11th generation) multiply 512 values of a row at a time in
Q4_0, Q4_1, IQ4_NL, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_XS, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S,
IQ3_XXS, IQ3_S and NVFP4. A 512-bit vector holds 16 values of four slices, so that `vpdpbusd` adds a
slice's products within one 128-bit lane and four vectors give sixteen slices' exact dots. Signed
codes are stored with a bias that makes them unsigned, and the bias times the slice's activation sum
is taken off the dot as an integer. The factors, steps and the order of the sums are those above.
Q8_0 keeps AVX2's rows. The other formats run the AVX2 code with one 256-bit `vpdpbusd` for each
integer dot instead of `vpmaddubsw` and `vpmaddwd`: the codes are at most 128 and the activations at
most 127 in magnitude, so the two instructions' 16-bit sums never saturate and both give the same
integers.

Rows of 2,560 values with 512-bit vectors against those with 256-bit ones
(`ninfer_gguf_cpu_rows_bench`, the formats above without NVFP4, best of three rounds, 2026-12-26;
median, lowest and highest over the formats, one thread a core):

| CPU | One thread, 1 token | One thread, 4 and 8 tokens | All threads, 1 token | All threads, 4 and 8 tokens |
|---|---|---|---|---|
| Ryzen 9 9900X, 12 threads | +58% (+24% to +512%) | +112% (+71% to +352%) | +8% (-4% to +75%) | +65% (0% to +185%) |
| Ryzen 9 7900X, 12 threads | +52% (+4% to +356%) | +68% (+24% to +204%) | +14% (-1% to +93%) | +61% (-2% to +165%) |
| Core i7-11700K, 8 threads | +46% (+14% to +383%) | +78% (+29% to +222%) | +12% (-1% to +115%) | +64% (+11% to +160%) |
| Xeon Gold 6252, 10 threads | +36% (+14% to +342%) | +83% (+27% to +239%) | +124% (+38% to +372%) | +147% (+71% to +360%) |
| Xeon w9-3475X, 10 threads | +28% (+11% to +324%) | +66% (+28% to +209%) | +40% (+22% to +330%) | +72% (+27% to +211%) |

Q3_K gains the most because its sixteen scales are now read with vectors, which AVX2's rows do too.
With every thread at work and one token, the 4-bit and 6-bit formats of the Ryzen processors read
their rows as fast as memory delivers them, so they stay level: single formats lost up to 3.8% at
2,560 values and 5.7% at 512. The Xeon Gold 6252 shared its machine with other tenants, which makes
its columns for all threads uncertain.

NVFP4's scale bytes are now decoded with vectors, in AVX2's rows too. On the two Ryzen processors its
rows of 640, 1,792 and 2,560 values ran 3.9 to 5.9 times as fast as in release 2026-12-26.20 with one
token on one thread (2.0 to 4.1 times with four and eight tokens), and with twelve threads +37% to
+98% with one token and +80% to +139% with several. AVX2's rows gained +145% to +198% and +41% to
+109% on one thread, +38% to +102% on twelve.

Whole models on a Ryzen 7 7700 (8 threads) with an RTX 5060 Ti 16 GB at 180 W, against release
2026-12-26.19: Qwen4-35B-A3B with host experts, a 3 GiB expert cache and 16,384 tokens of
context, greedy chat and code answers of 2,400 tokens, two runs each, equal answers from both builds. Decode tok/s, lowest and
highest of chat and code:

| Artifact | Every miss on the CPU | Measured share, no drafts | Default drafts |
|---|---|---|---|
| NVFP4 HC8 | 84.3-89.0 -> 104.1-105.1 | 97.2-98.2 -> 104.0-105.4 | 108.1-112.7 -> 117.3-118.9 |
| GSQ-RCO Q3_K | 60.1-62.7 -> 64.9-65.3 | 64.4-64.7 -> 64.8-65.0 | 117.1-124.2 -> 123.1-129.7 |

UD-IQ4_XS, whose rows memory already limits, stayed level: 106.9-114.7 before, 108.7-117.9 after with
the default drafts.

CPUs with AVX-VNNI and no AVX-512 (Intel Core since the 12th generation) take the 256-bit `vpdpbusd`
for every format but Q8_0. On a Core i5-12600K, 18 formats gained +8.4% (-0.6% to +27.2%) over
AVX2's rows on one thread and +2.6% (-0.1% to +33.6%) on eight (2026-11-27). Q2_K's gained +14.8%
(+6.5% to +17.3%) and +7.8% (-1.1% to +14.6%) on one and eight threads of a Core i7-13700
(2026-12-15).

## Physical expert order in v4

The [repacker](https://iamwavecut.github.io/ninfer-all/docs/weight-conversion.html#write-and-repack-v4)
places the gate, up and down projections of each routed expert together when you select
`--group-experts`. The default layout is linear. Both layouts support parallel reads.

For buffered Flash-Next expert reads, the engine splits each projection into requests of up to 512
KiB, or 256 KiB while a drive serves them ([how disk experts are
read](https://iamwavecut.github.io/ninfer-all/docs/expert-disk-reads.html#how-the-experts-are-read)).
While the page cache holds the experts, the CPU threads that compute also read a decode call's
missing ones, in equal parts of 64 to 512 KiB (up to 1 MiB on Windows), so that every thread has
work. From a drive they arrive by the same threads and parts as a prompt's. Workers can read
adjacent file ranges at the same time. Each request has its own file offset and destination in the
staging buffer.

The experiment below also used parallel workers for the combined reads. Combining adjacent
ranges into requests of up to 2 MiB left fewer independent requests for the workers.
It reduced system calls and increased decode time. The engine keeps the smaller requests.

On a Linux RTX 3090 with CUDA 12.8, Qwen4-35B-A3B UD-IQ4_XS, IQ4_NL table, 1024 MiB pinned,
4096 MiB device cache, DMA share 0.5 and 12 CPU threads, a 28-token prompt with 64 generated
tokens gave the following results. Each pair shows two runs in opposite layout order, with
warm files and prefix reuse off. Different prompts were used in the two runs.

| Storage and read policy | Decode, tokens/s | Process read calls | CPU seconds |
|---|---:|---:|---:|
| Linear, separate requests | 79.43 / 77.98 | 29804 / 30412 | 13.84 / 14.14 |
| Grouped, separate requests | 79.20 / 79.58 | 29804 / 30412 | 14.35 / 13.94 |
| Grouped, adjacent transfers combined up to 2 MiB | 59.35 / 57.72 | 6174 / 6282 | 16.94 / 17.87 |

With a 5419-token prompt the same three cases decoded at 64.67 / 71.47, 64.45 / 73.00 and
50.26 / 51.60 tokens/s. The combined-read series ran before the separate-read series. The
grouped file took 1,008,896 extra bytes. With separate reads, the layouts traded places across runs,
so linear storage remains the default. Measure on the target storage and cache budget.
