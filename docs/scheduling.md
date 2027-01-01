# Request scheduling

Plan concurrent work, queue capacity and output limits.

[Return to HTTP serving](https://iamwavecut.github.io/ninfer-all/docs/serving.html)

## Execution behavior

The server owns one resident Engine with a startup-fixed capacity of `1..64` active generation
requests (`1..8` with a block drafter). At each decode boundary, every decode-ready request is
compacted into one batch and processed by one model traversal and, when graphs are enabled and the
batch has at most eight requests, one exact-batch CUDA Graph replay; a batch of more launches its
kernels directly. MTP normally drafts for up to eight requests at once.
The Flash-Next family with all experts on the GPU can draft one token per request for batches
of 9 to 32. Larger batches decode without drafts. A Qwen3.5-core model still runs the MTP layer
over each sampled token to keep its KV current. Drafting resumes when the batch fits again.
A request joins that batch only after its staged prefill finishes; when it completes or is
cancelled, the next boundary rebuilds the batch without an empty row.

The default is one request at a time (`--max-concurrency 1`), the fastest setting for a single client.
More lanes take prompt steps and a workspace sized for several requests, and bring nothing to a burst
of requests that do not share a prefix. Qwen4-35B-A3B UD-IQ4_XS with MTP on an RTX 5090 D (575 W, CUDA
13.4, the table in RAM), prompt and decode tok/s of one client and the seconds until every request of
a burst (9,189 prompt tokens each) has its answer:

| `--max-concurrency` | Prompt, 7,859 / 23,474 tokens | Decode, three prompts | Burst of 1 | 2 | 4 | 8 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 17,620 / 18,020 | 455, 693, 579 | 0.64 | 0.69 | 1.39 | 2.68 |
| 2 | 16,476 / 16,350 | 451, 639, 490 | 0.76 | 0.76 | 1.49 | 2.80 |
| 4 | 16,703 / 16,405 | 448, 638, 559 | 0.71 | 0.79 | 1.45 | 2.69 |
| 8 | 16,701 / 16,416 | 432, 641, 554 | 0.74 | 0.74 | 1.40 | 2.75 |

Raise it when short answers must not wait behind a long one, or when many clients decode at once.

On Qwen3.5-core models (including Qwen3.6 and Qwen3.8-27B), concurrent prefill is on by default.
Waiting requests can enter free lanes while other prompts prefill. This can change the order of
first tokens and when requests leave the queue. Use `--no-concurrent-prefill` to delay admission
until every staged prompt finishes or has only a last chunk that can share a pass. Qwen4 and
Flash-Next have a separate scheduler that fills free slots regardless of this switch.

Whenever admission is open, every waiting request a free lane can take is admitted at
once. Each prefill unit advances one chunk of the staged lane with the shortest remaining prompt,
so a short or prefix-cached request is not held behind a long prompt for its whole prefill; a lane
passed over eight times runs next, so a long prompt is not starved. Over
[pipeline stages](https://iamwavecut.github.io/ninfer-all/docs/maintainer/pipeline-stages.html#overlapped-prompt-chunks)
a unit may run several chunks at once, one on each device. On a Qwen3.5-core model, when
that chunk is the last of a text prompt, the last chunks of other staged lanes ride along in the
same pass, up to `--prefill-chunk` tokens together (4096 with experts in host memory or files): one
pass over the model instead of one per request; a request under a grammar samples its row with its own first mask. A last chunk
shares a pass unless the prompt has media, an exact cache tap or capture lies in the chunk,
the speculative drafter works over it (a request that drafts runs its drafter over its prompt; a
decision read does not), or the model is split over several devices. `/v1/load` and `/stats` count
these passes as `shared_prefill_passes`. Requests that arrive together share them best:
`submit_group` puts several requests in the queue at once, so the first does not start alone before
the others arrive. A branched read, the decision and rerank endpoints' reads of one request, runs
its state's last chunk and its branches as blocks of these passes, up to 64 blocks a pass.

Gemma 4, Flint, Inkling 2, DeepSeek-V4.1, Hy4-Flash, Mistral 5 Nano and Muse Glimmer share prompt passes too. The prompt step of the
request with the shortest remaining prompt takes the next steps of other text prompts that are
prefilling, shortest remaining first, while they fit `--prefill-chunk` tokens together; a step that
does not end its prompt may take the room that is left, 64 tokens at least. Every layer's products,
norms, routers and experts take the rows of all the prompts in one call, so the weights are read
(and missing host or disk experts are copied) once a pass instead of once a prompt, and the first
tokens of a burst of short prompts come after one pass instead of one pass and its decode rounds
each. Each prompt keeps its own keys, values, windows, recurrent states and Engram history. A row's
arithmetic follows the width of its pass, as in a decode step of several requests, so a prompt in a
shared pass and the same prompt alone may round differently. A drafter's taps of each prompt's
rows go into that request's own state, so drafting does not keep a prompt out of a shared pass. A
prompt runs alone when it has media or branches, for
a prompt span of host or disk experts (a step of several chunks run block by block), on
DeepSeek-V4.1 for a step in which its prefill tail skips rows of blocks 21 to 39 (the early
chunks of a long prompt), and when a prompt it could start from the stored prefix of a prompt in
the pass waits for that prefix.

On a Qwen3.5-core model the waiting one-token requests (decision reads) are ordered by remaining
work, as PrefillOnly (arXiv 2505.07203) schedules prefill-only jobs: they trade the queue positions
they hold, the fewest prompt tokens (branches included) first, less 4,096 tokens per second waited,
so a long read is not starved. Other requests keep their positions, and while the scheduler protects
a blocked head nothing moves. Gemma 4 and Flash-Next admit in arrival order.

`--max-pending-requests` bounds the requests waiting behind the active set. The total generation
request lifetime capacity is `max_concurrency + max_pending_requests`, including requests still in
CPU/media preparation and completed model results whose response has not yet been released. A full
capacity returns HTTP 429 with code `server_overloaded`, and a `Retry-After` header with the seconds
in which the server expects to finish a request: the mean time that recent requests held their
places, over the number of places, from 1 to 60. OpenAI's and Anthropic's client libraries wait that
long before they retry. Token-count requests (Anthropic `count_tokens`, Responses `input_tokens`)
run the same preparation without generating; a separate capacity of the same size bounds how many
run at once, and beyond it they are rejected as overloaded, as generation requests are. The absolute
`--pending-timeout-ms` deadline starts before preparation, covers media acquisition and Engine FIFO
waiting, and returns HTTP 503 with code `request_queue_timeout` if admission does not occur in time.
There is no unbounded overflow queue. Because there is no preemption, a queued request waits out the
generations ahead of it, so the deadline has to be scaled to the longest response the deployment
allows rather than to a connection timeout: at C1 on an RTX 3090 a single 6,500-token response
occupies the engine for about 106 seconds. The 600,000 ms default admits a queued caller behind
roughly ten such responses; lower it only to fail fast on purpose.

With `--no-concurrent-prefill` one request owns the staged prefill at a time (or several whose last
chunks share a pass), and before each prefill chunk the executor runs
`--decode-rounds-per-prefill` decode rounds while other requests generate (by default the chunk
over 64: 8 at chunk 512, 16 at 1024; proportionally fewer, at least one, before a shorter prefill
unit such as a short prompt's), so `--prefill-chunk` sets the worst-case pause every active
stream sees while a new prompt is ingested, and the decode rounds set how much of the GPU the
streams keep meanwhile. With strict alternation (`1`) a stream got one token per chunk. The
following measurements predate the decode rounds and used strict alternation: on an RTX 3090
ingesting a 4,900-token prompt behind four active streams, the largest inter-token gap measured
1,043 ms at chunk 1024, 515 ms at 512, and 312 ms at 256, against an 82 ms median decode interval;
the ingesting request's own prefill rate fell only from 1,135 to 1,130 to 1,110 tok/s. Prefill is
not batched across requests at any chunk size, so a smaller chunk trades almost no ingestion
throughput for a proportionally smaller stall. The shipped concurrent launcher uses 512.

A large chunk pays off where a prefill step reads the weights once for all its tokens, as the cuBLAS
prefill route does (`--prefill-cublas`). `--prefill-stall-budget-ms` keeps that chunk for a prompt
that prefills alone and cuts a step only while other requests generate: to the largest multiple of
128 tokens, at least 512, that the prefill cost model, scaled by the observed to predicted step
times, expects to fit the budget. A deeper prefix costs more attention per token and is cut harder.
`ninfer:paced_prefill_steps_total` counts the steps it cut and
`ninfer:paced_prefill_deferred_tokens_total` the prompt tokens they left to later steps. On an RTX
3090 with Qwen3.8-27B (DFlash2, chunk 2048, cuBLAS prefill), a 15.6K-token prompt arriving next to
a generating stream paused that stream for up to 0.83 s per step without a budget, 0.35-0.36 s at
250 ms and 0.59-0.62 s at 500 ms; the new prompt's first token came 11% and 2% later.

Past `--max-concurrency 8` the budget is `round`: the decode rounds' measured time, with steps
down to 256 tokens. A step of 256 tokens still takes several rounds, so the pause stays above two
rounds; it is the step that bounds it. On an RTX 3090 (`--kv-dtype rk8v4`), clients that each send
a 2,000-token document and read 256 tokens (`serve_load.py --profile document`), November 28, one
run each; the shortest step is set at 128, 256 and 384 tokens to show the trade:

| Model, requests | Prefill steps | Inter-token p50 / p99 | First token p50 | Output |
|---|---|---:|---:|---:|
| Ternary Bonsai 2, 64 | whole chunks (`--prefill-stall-budget-ms 0`) | 17.6 / 438.0 ms | 35.5 s | 219.4 tok/s |
| Ternary Bonsai 2, 64 | `round`, steps down to 384 tokens | 15.5 / 160.8 ms | 37.2 s | 211.3 tok/s |
| Ternary Bonsai 2, 64 | `round`, steps down to 256 tokens (the default) | 15.8 / 122.1 ms | 38.5 s | 206.1 tok/s |
| Ternary Bonsai 2, 64 | `round`, steps down to 128 tokens | 17.7 / 100.9 ms | 42.9 s | 184.1 tok/s |
| Qwen3.8-27B, 32 | whole chunks | 30.5 / 752.5 ms | 32.7 s | 110.3 tok/s |
| Qwen3.8-27B, 32 | `round`, steps down to 384 tokens | 26.5 / 393.3 ms | 33.8 s | 109.5 tok/s |
| Qwen3.8-27B, 32 | `round`, steps down to 256 tokens (the default) | 26.4 / 267.5 ms | 33.9 s | 108.1 tok/s |
| Qwen3.8-27B, 32 | `round`, steps down to 128 tokens | 29.9 / 200.1 ms | 38.9 s | 94.7 tok/s |

Qwen3.8-27B ran its default drafts with `--max-concurrency 32 --max-context 2560` (64 requests'
recurrent state does not fit a 24 GB card beside its weights); one of its 32 documents exceeded
2,560 tokens and was refused, so its rows count 31. Streams that decode beside new prompts pause
a third (Qwen3.8-27B) to a quarter (Bonsai 2) as long at the 99th percentile as with whole chunks,
and the GPU delivers 2.0% and 6.1% fewer tokens: each cut step adds a decode round that reads the
weights for the few requests then generating. Steps down to 128 tokens pause 25% and 17% shorter
for 12.5% and 10.7% fewer tokens than 256. `--prefill-stall-budget-ms 0` gives the throughput back.

On Qwen4Exp models, `ninfer-serve --peer-prefill-span-chunks N` limits a prefill step
and a packed span to N chunks when at least two requests are prefilling and one has
at most N chunks left. A span that finishes its leading prompt can pack at most
one extra chunk behind it. The limit applies at scheduling boundaries. It cannot
interrupt a span that is already running. A lone prompt keeps its full spans.
Use `1` through `8` to enable the limit. The default `0` disables it. Other model
families ignore the option. Different batch shapes can change rounding.

Input memory is bounded by the outstanding-request count and the per-request
`--max-request-mib` limit. Requests that prepare media also share `--media-live-mib`, in arrival
order. One that waits for room there keeps the same cancellation and timeout deadline. Model output is bounded by the
same finite request count and each request's effective output-token limit; output callbacks and
network serialization run outside the GPU executor and do not delay formation of the next batch.

`--max-context` is each sequence's logical ceiling. `--kv-capacity` fixes the shared Main Text KV
pool used by active requests and retained prefixes. `auto` accounts for the complete enabled runtime
and leaves 1 GiB of sizing headroom. The server uses `auto` with prefix reuse or more than
eight requests. With reuse off and at most eight requests the default follows
`--max-context`. An explicit capacity leaves 64 MiB of each device free: CUDA loads a kernel on its first launch, and a
request can reach kernels that startup did not launch, such as the last chunk of a long prompt. The
CUDA Graph driver-state allowance reserved against that budget is computed from the enabled
graph profiles and concurrency unless `--cuda-graph-allowance-mib` supplies an explicit total; a
too-small value risks CUDA out-of-memory at graph capture and a too-large one shrinks the KV pool.
Capacity resolves once at startup. The reservation also holds the Device state slots beyond one per
lane (about 75 MiB each for Qwen3.8-27B with
`--gdn-state-fp16`). Set this count with `--device-state-slots` for either cache or
`--device-snapshot-slots` for the hybrid cache. A default snapshot slot count gives
way to the capacity: when an explicit `--kv-capacity`, or under `auto` one `--max-context` window
beside the headroom, does not fit beside them, startup keeps the most slots that let it fit, down to
one, and logs the change. A start that still does not fit fails with the bytes it needs and names
what to lower: `--kv-capacity` or `--max-context` (`--kv-headroom-mib` under `auto`) and, while
more slots are held than the cache needs, the slot option with the size of one slot.

Admission reserves the full prompt-plus-effective-output page entitlement through request
completion. A request remains queued until a legal resource plan can satisfy that entitlement.
With `--kv-lease-growth` admission instead reserves the prompt plus a bounded Device KV window over
the remaining output (4096 tokens, or `--prefill-chunk` when larger) and extends it at each
decode-round boundary, so a client that asks for far more output than it generates does not hold
the prefix cache out of the pool. When the pool cannot extend the window, idle retained cache
owners are released least recently used first; if that is not enough, a request is parked.

The families with an Engine core of their own reserve one `--max-context` cache per sequence. With
host or disk experts, sequences whose caches do not all fit
[share the room there is](https://iamwavecut.github.io/ninfer-all/docs/memory.html#shared-growing-caches).
`ninfer-serve --kv-page-budget N` puts the caches in one pool. There, admission grants a request
its prompt, effective output and one speculative round's drafts before it starts, idle sequences
give their pages back least recently used first, and a request that still does not fit waits in
arrival order ([Shared KV page pool](https://iamwavecut.github.io/ninfer-all/docs/memory.html#shared-kv-page-pool)).

### Interleaving a long prompt

`ninfer-serve --interleave-prompts` (off by default) lets a prompt step pause between its layers
so that the other requests run there, instead of waiting out the whole step. Mistral 5,
DeepSeek-V4.1, Flint, Gemma 4, Inkling 2 and Hy4-Flash pause, on one device with host or disk
experts (`--expert-residency host` or `disk`) and two or more requests (`--max-concurrency`). All but
Hy4-Flash, whose KV caches are fixed, do so beside an elastic expert cache on a device whose driver
maps virtual memory (VMM). Every family accepts `--spec none` and the context
lookup it has (`--lookup-ngram`); Mistral 5 and Gemma 4 also accept their own drafts (`--spec mtp`),
and DeepSeek-V4.1 its DSpark drafter (`--spec dspark`).

Startup refuses the option for the other families, for `--expert-residency device`, a fixed
`--expert-cache-mib`, `--kv-page-budget`, sealed KV (`--kv-dtype sk4v4`, `sk4v2` or `sk2v2`),
`--max-concurrency 1`, pipeline stages and `--tensor-parallel`. It also refuses dense Gemma 4 (31B),
masked-block Gemma 4 drafters, shared context on Flint, Gemma 4 and Inkling 2, the DSpine drafter on
Flint and DeepSeek-V4.1, Inkling 2's drafters (DSpark, DSpine, DFlash2, EAGLE-3) and LoopCD, and
DFly2 on Hy4-Flash. Gemma 4, Flint, Inkling 2 and Hy4-Flash run prompt steps in single chunks while
the option is on (Mistral 5 and DeepSeek-V4.1 keep their prompt spans), and Inkling 2 pauses between
its main visits. Prompts carrying images or video do not pause on any family.

A step of 512 tokens or more pauses while another request is generating. Alone, only Mistral 5 and
DeepSeek-V4.1 pause, when a step is wider than the tokens their memory keeps reserved. Between two
layers the
scheduler admits a waiting request when the memory left beside the paused step can hold its prompt
KV, advances the shortest eligible active plain-text prompt (at most 8,192 tokens left) by up to
the executor's between-step limit (at most 2,048 tokens), and runs the decode rounds the layers so
far have earned; a prompt step that pauses therefore runs alone instead of in a shared prompt
pass. Mistral 5 and DeepSeek-V4.1 keep a paused step's rows in memory borrowed from the expert cache,
and the work between its layers uses the workspace kept reserved for decoding; Gemma 4, Flint, Inkling 2 and
Hy4-Flash keep their paused prompt rows in dedicated buffers and restage their tokens and
positions, rebuilding masks where needed, after each pause. A prompt step that cannot borrow its
memory runs through without pausing and pays the decode rounds it skipped later, one per loop
iteration. If a pause-time decode round is refused for lack of headroom, the step still pauses but
owes that round and pays it later. Prompts carrying images or video run on the normal prefill
schedule and do not owe decode rounds. With the option off nothing changes.

On an RTX 3090 at 350 W (Linux, CUDA 13.4, GCC 16.2.1), Mistral 5 Nano 95B-A7B Preview
UD-Q8_K_XL with host experts, `--max-concurrency 2 --max-context 524288`, the default MTP drafts,
temperature 0: one
78,525-token prompt with three short chats arriving at 5%, 45% and 85% of its alone first-token time
(1.0, 8.9 and 16.8 s in these runs), three rounds, a fresh server for each run:

| | Short: first token, median (worst) | Long: finished, median (range) |
|---|---:|---:|
| Off | 12.4 s (19.1) | 21.1 s (21.05 to 21.13) |
| On | 1.14 s (1.22) | 23.8 s (23.8 to 23.9) |
| Long prompt alone | - | 20.5 s (20.4 to 20.5) |

With the option on, the long reply matched the run without company in all three rounds, and the
short replies matched the stock ones. The long prompt finished 2.7 s later for the three short
chats (23.8 against 21.1 s). A long prompt that arrived while another request was already decoding
also got the alone reply.

On the same RTX 3090, Gemma 4 26B-A4B QAT-Q4_0 (`--max-context 32768 --max-concurrency 2
--expert-residency host`, fresh server per arm), a 19,446-token prompt arrived while a chat capped
at 300 tokens was already decoding. With `--spec none`, the longest gap between the chat's streamed
tokens fell from 326 ms without interleaving to 38 ms with it; the chat took 3.90 vs 4.04 s and the
long prompt's first token came at 4.06 vs 4.08 s. With `--spec mtp --draft-tokens 2 --kv-dtype int8`,
the longest gap fell from 237 ms to 26 ms (chat 1.67 vs 1.86 s, long first token 3.50 vs 3.52 s),
and the long reply matched the alone run. Gemma 4's 2,048-token steps already let a short chat in
between steps when the option is off; the flag's pause path smooths an active decoder's stream when
a long prompt arrives.

On the same card, Flint 39.8B-A2.5B UD-Q4_K_XL (`--max-context 32768 --max-concurrency 2
--expert-residency host`), a 14.5k-token prompt arrived while a 300-token chat was already decoding.
With `--spec none`, the chat's longest token gap fell from 1.96 s without interleaving to 0.15 s
with it (chat 3.86 vs 3.99 s, long first token 3.34 vs 3.47 s). With default context-lookup
drafting, the gap fell from 1.93 s to 0.15 s (chat 3.81 vs 3.97 s, long first token 3.31 vs 3.47 s);
the long reply matched the alone run in both. Flint's short-chat-only arms are not a parity check:
concurrent prompt rows change its rounding, so the harness uses `--busy-only` there too.

On the same card, Inkling 2 Mini UD-Q8_K_XL (`--max-context 32768 --max-concurrency 2
--expert-residency host --spec none`), a 16,115-token prompt arrived while a 300-token chat was
already decoding. The chat's longest token gap fell from 0.604 s without interleaving to 0.096 s
with it (chat 8.11 vs 8.08 s, long first token 7.74 vs 7.74 s). With `--lookup-ngram 8`, the gap
fell from 0.607 s to 0.096 s (chat 7.18 vs 7.36 s, long first token 7.69 vs 7.66 s); the long reply
matched the alone run in both. The flag pauses between Inkling 2's 48 main visits; its short-chat
arms also need `--busy-only` because concurrent prompts change its replies.

On the same card, Hy4.1-flash OrbitQuant 2-bit (`--ngram-table <Engram> --max-context 32768
--max-concurrency 2 --expert-residency host --spec none`), a 14,499-token prompt arrived while a
300-token chat was already decoding. The chat's longest token gap fell from 9.42 s without
interleaving to 0.73 s with it (chat 17.55 vs 22.69 s, long first token 15.3 vs 20.5 s); the long
reply matched the alone run. With `--lookup-ngram 8`, the gap fell from 9.42 s to 0.75 s (chat 17.56
vs 22.91 s, long 15.2 vs 20.5 s); the long wording differed by one word between the alone and busy
arms even with interleaving off, so that arm's parity is model concurrency nondeterminism, not a
pause failure. On a second RTX 3090 the gap fell from 8.94 to 0.17 s (`--spec none`, 12 thousand
prompt tokens, chat 17.3 vs 19.8 s, long first token 14.0 vs 16.6 s); there too the long reply
beside the chat was worded differently from the alone one, the same with the option off and on.

On that card, at 350 W, DeepSeek-V4.1-Flash-1214 GSQ-RCO IQ1_M (`--ngram-table <Engram>
--max-context 32768 --max-concurrency 2 --expert-residency disk`, 125 GB of RAM for 117 GiB of
weights), one run an arm: a 12,203-token prompt, which this family reads in one step, arrived while
a 900-token chat was already decoding. The long reply matched the alone run in every arm.

| | Longest gap in the chat | Chat finished | Long prompt: first token |
|---|---:|---:|---:|
| `--spec dspark`, off | 11.83 s | 37.4 s | 23.4 s |
| `--spec dspark`, on | 0.81 s | 40.0 s | 27.4 s |
| `--spec none`, off | 11.58 s | 44.9 s | 18.7 s |
| `--spec none`, on | 0.58 s | 46.8 s | 21.0 s |

Three short chats that arrived during the read got their first token after 1.6 to 1.9 s with the
option on and after 7.4 to 12.4 s with it off (`--spec none`), and the long prompt finished in 19.4
instead of 14.7 s.

The scheduler runs the decode rounds it owes before a prompt step. With the option on, it runs them
between the step's layers instead. A chat short enough to end within those rounds therefore
finishes later with the option on: with DSpark, a 300-token chat took 16.7 instead of 7.8 s, and its
longest gap was 0.65 instead of 0.30 s.

### No waiting requests

`--max-pending-requests 0` makes the capacity for generation requests, and the separate one for token
counts, `--max-concurrency`. While that many requests hold capacity, the next one gets
`server_overloaded` at once (HTTP 429, or 529 on Anthropic endpoints), so a router in front of
several servers can send it to another one.

- An accepted request can still wait in the Engine, up to `--pending-timeout-ms`: behind another
  request's prefill, or until the KV pool has room for it beside the running ones.
- A request holds its capacity during CPU and media preparation and until its response is sent. A
  client that opens its next connection as soon as it reads `[DONE]` can, rarely, be refused.
- Some requests take capacity for up to `--max-concurrency` Engine requests at a time: decisions with
  media or with `reasoning_margin`, and a rerank or decision that does not run as one branched read,
  as on a Qwen3.5-core model split into pipeline stages. Beside other traffic they can be refused
  after part of their work has run. Send them to a server that has a waiting queue.

### Parking

A parked request's sequence ends after its current decode round, its state goes to the prefix
cache as a finished turn's does, and the request queues again at the head of the queue with its
generated tokens as part of its prompt. Its client's stream stays open and pauses; when the pool
has room again the cache resumes the request from the deepest state it holds (the Device blocks
that are left, or the Host pool `--host-cache-mib` sizes) and the stream continues where it stopped.
A parked request does not expire in the queue (`--pending-timeout-ms`). The request whose window
cannot grow parks itself, except the oldest active request (by arrival), which is never parked:
the youngest decoding request parks for it, and it sits out the rounds until the pages come back.
The pool holds at least one `--max-context` window (a page per lane where that is more), so the
oldest request alone always reaches its end. Only when nothing can be parked (the oldest request is
the only one decoding, or the others prefill) does the request complete at the frontier its window
covers and report `finish_reason=length` before reaching `max_tokens`. A branched read
(`Engine::submit_branches`) is never parked. Parks show in `/metrics`
(`ninfer:kv_lease_parked_requests_total`, `ninfer:parked_requests`) and in the request log
(`kv_parks`).

On an RTX 3090 with Ternary Bonsai 2 (`--max-concurrency 64 --max-context 8192 --kv-capacity
173760 --kv-dtype rk8v4 --spec none`), 64 clients that each ask for 7,000 tokens at once need
448,000 tokens of KV, 2.6 times the pool. Without parking 38 of the 64 answers ended at 4,053 to
5,396 tokens, 351,021 tokens in all, in 521 s. With parking 25 requests parked once each, every
answer reached 7,000 tokens, 448,000 in all, in 691 s: 648 against 673 tok/s (-3.7%); the
inter-token p99 was 120.8 against 121.4 ms, and the last request's first token came at 462 s
against 235 s.

### Default output limit

A request that omits its output limit (`n_predict`, `max_completion_tokens` and `max_tokens` on Chat
Completions, `max_output_tokens` on Responses, `max_tokens` on Messages) receives the largest budget
that still lets every configured lane be admitted at the same time. Once its prompt is prepared, the
Engine finds the largest output whose admission entitlement -- Main KV pages for the prompt and
output, plus the MTP draft-window or DFlash backend KV pages when speculation is on -- fits one
lane's share (`1/--max-concurrency`) of each KV pool, and clamps it to the remaining context
(`--max-context` minus the prompt). With the prefix cache on, a Qwen3.5-core lane also keeps pages
of its share free for the cache's snapshot copies: one per snapshot a request may capture (the
hybrid cache's `--cache-taps-per-request`, 8 with a Host tier; the catalog's 7 prompt candidates)
plus one. A snapshot whose frontier falls inside a 64-token page copies that page, and a repeat of
the prompt that resumes there keeps the copy pinned while it takes its own. Neither page is part of
a request's entitlement, so an entitlement that fills the pool leaves a repeated prompt no such
snapshot to resume from. With one lane, or a pool of at least `--max-concurrency` times
`--max-context` plus those pages, the budget is the whole remaining context, so long reasoning runs
are not cut at an arbitrary count; with one lane and `--kv-capacity` equal to `--max-context` it is
the remaining context less those pages (576 tokens with a Host tier). With several lanes over a
smaller pool, each limitless request stays inside its share and they all run concurrently. A prompt
that leaves no output beside the spare pages is sized without them, and one that alone overruns one
lane's share can never run beside full-share lanes, so it keeps the whole remaining context.

A run that exhausts the budget finishes with `finish_reason:"length"`, Responses `incomplete` with
reason `max_output_tokens`, or Anthropic `stop_reason:"max_tokens"`, or
`stop_reason:"model_context_window_exceeded"` when the budget was the remaining context. An explicit
request limit always wins, and `--default-max-tokens N` replaces the derived default with a fixed
cap (still bounded by the remaining context). An explicit limit whose entitlement fills the pool
runs, but publishes no snapshot inside a page and resumes from none. Chat Completions
`max_tokens: -1`, llama.cpp's "no limit" that its WebUI sends by default, always receives the
derived budget, even with `--default-max-tokens`. The JSONL request record reports the budget actually submitted as
`requested_output_tokens`.

Each reusable checkpoint contains KV and complete continuation state. At admission, capture, and
finish boundaries, resource pressure may keep it on Device, move its StateImage and/or KV replicas
to pinned Host memory, or evict it. The planner compares incoming-request work with the later
recovery cost imposed on retained checkpoints. Active requests retain their state and completion
reservations, and placement choices preserve model semantics. The full policy and invariants are
defined in [Resource scheduling and context cache](https://iamwavecut.github.io/ninfer-all/docs/maintainer/resource-scheduling-and-context-cache.html).

Compatible prefixes are reused for both text and multimodal histories unless the server starts with
`--no-prefix-reuse`. A multimodal hit additionally requires matching token types, three-axis MRoPE
positions, encoded-media digest, grid, and consumer spans. Media wholly inside a matched prefix
skips Vision execution, while new suffix media is encoded normally. The completion log reports the
reused token count as `cache=`.

The completion log reports one of six reuse paths: `root`, `private_endpoint`,
`private_turn_closure`, `private_response_replay`, `private_long_anchor`, or
`shared_stable_prefix`. Reuse validation covers KV, recurrent state, hidden state, selected-backend
state, and the exact prompt frontier. With stable `preserve_thinking=true`, the auxiliary checkpoint
rolls to the message frontier immediately before the current response's deterministic generation
prologue. A normalized response, compact-summary instruction, or replacement user suffix therefore
replays the small generation prologue and only the changed suffix while retaining the complete
stable conversation prefix. Stable `false` places the turn-closure checkpoint before the first
assistant opener in the open turn, so closing that turn can recompute its opener and omit its
reasoning without discarding the preceding conversation.

`preserve_thinking` selects the capture frontier for newly created checkpoints. Existing exact
checkpoints remain reusable across a mode change. If the desired boundary is behind the selected
reuse frontier and has no snapshot, the Engine keeps the valid hit and defers the new checkpoint. A
later request that diverges before every retained checkpoint starts from root. The JSONL completion
record exposes the restored checkpoint as `prefix_reuse_path`. Reasoning-effort changes participate
in rendered-token identity and exact-prefix selection.

An appended mid-conversation system message is an ordinary prompt suffix, so an unchanged prior
history remains eligible for `private_endpoint`. If the client modifies, removes, or moves a
historical system message, the token prefix genuinely differs and a miss/reset is correct.

Speculative backends preserve protocol output shapes, stop behavior, and usage accounting. If a stop
truncates a multi-token MTP, DFlash or DFlash2 round, the Engine commits the exact accepted target prefix so
a following compatible turn can reuse it. Output-limit and context-capacity finishes map to
`length`/ `max_tokens`; ordinary model or string stops map to `stop`/ `end_turn`.

Function tools are rendered into the model prompt and generated calls are parsed into protocol
responses. NInfer does not execute tools. With `--structured-output` it constrains the arguments of
tools marked `strict`. Final JSON responses can also use [structured output](https://iamwavecut.github.io/ninfer-all/docs/structured-output.html#structured-output).

Prompt-token usage includes chat-template and expanded media tokens. Generated-token usage comes
from accepted output token IDs, including a stop token whose decoded text may be withheld.
