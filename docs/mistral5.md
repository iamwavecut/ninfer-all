# Mistral 5 Nano Preview

[NemoChonk Nano 95B-A7B Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
is Mistral and NVIDIA's 95.2B model with 6.7B active parameters. NInfer runs this Nano geometry
on one CUDA GPU, or with its routed experts divided over several
([expert parallelism](#expert-parallelism)). The [v4 artifact](https://huggingface.co/WaveCut/NemoChonk-Nano-95B-A7B-Preview-MXFP4-NInfer-all)
contains the language model, Tekken v15 tokenizer, chat template, Pixtral image encoder and
one multi-token prediction (MTP) block. The [Mistral 5 Ecosystem Open-Weight License](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md)
applies. [Flash 422B-A24B Preview](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview)
has the same blocks at larger dimensions (hidden 5632, 92 layers, 512 experts of width 7168, ten a
token). The converter and the engine take its geometry from the source and the artifact, and the
kernel test checks every Mistral 5 kernel at Flash's shapes against its oracle. An artifact of an
abliterated Flash is a [work in progress](#flash-422b-a24b).

## Run

```bash
hf download WaveCut/NemoChonk-Nano-95B-A7B-Preview-MXFP4-NInfer-all NemoChonk-Nano-95B-A7B-Preview-MXFP4-ninferall-v4.ninfer --local-dir models
model=models/NemoChonk-Nano-95B-A7B-Preview-MXFP4-ninferall-v4.ninfer
ninfer "$model" --expert-residency host --max-context 512 --reasoning-effort low \
  --max-new 80 --temperature 0 --prompt 'What is the capital of France? Reply with only the city name.'
```

The [launch recipe](https://iamwavecut.github.io/ninfer-all/docs/recipes.html#mistral-5-nano)
starts the API server. Choose the expert placement for your machine.

- `--expert-residency host` keeps 44.6 GiB of routed text experts in pinned RAM. Use
  `--expert-host-mib N` to cap pinned experts. The experts routed most often are pinned first; the
  rarest stay in locked host memory (`--expert-locked-mib`) or are read from the file.
- `--expert-residency disk` reads selected experts from the file into bounded buffers, [through the
  system's page cache](https://iamwavecut.github.io/ninfer-all/docs/expert-disk-reads.html#how-the-experts-are-read).
  Use a fast local SSD, or a machine with about 60 GiB of free RAM for the file.
- `--expert-residency device` keeps all text weights on the GPU. They take about 51.7 GiB
  before the context, workspace, image encoder and drafter.

With host or disk placement, the device holds about 5.6 GiB of fixed text weights, banks for
one or two layers' experts, and a cache sized from free memory. The 1.5 GiB token embedding then
stays in mapped RAM, where the GPU reads the rows it needs; `--embedding-residency device` puts it
on the GPU. The GPU copies and runs part of the
experts a decode step misses in the cache while CPU threads compute the others from the host
copy, bit for bit as the GPU would. Each sequence's attention and indexer rows then take device
memory only as far as its position reaches, in 2 MiB pages, beside an expert cache that returns
experts to make room for them and takes the room back when a sequence ends; the start log reports
the rows' upper bound. Where the sequences' rows cannot all reach `--max-context` even with the
narrowest prompt chunk, but one whole context fits, the sequences share the room there is, as
Flash-Next's share their sparse-attention KV: a warning names the positions they share, a request
holds the rows of its prompt and output while it runs and waits in the queue while they do not
fit, and idle sequences give theirs back, their state going to the context cache first. No running
request is stopped for another. `--expert-cache-mib N` sets a fixed cache budget on **each GPU**
and reserves every sequence's whole context. Even at zero, each GPU needs a layer bank for misses
and the delivery metadata. The startup error lists these separately. Resident Vision weights
count toward the weights on the first GPU. Omit the option for automatic sizing.
With CUDA graphs enabled, slots 0 and 1 each replay single-token decode, verification up to
four tokens and individual MTP steps. When both decode together or each verifies one draft,
the executor can replay either slot order. Each request keeps its own rollback state.
Other batch shapes and batches with active LoRA scales use individual kernel launches.
Limiting capture to the first two slots bounds startup memory as concurrency grows.

The device also keeps 320 MiB free for the CUDA graphs that the run captures (256 MiB with
`--no-cuda-graph`, for the kernels CUDA loads at their first launch), as the other families with an
executor of their own do, and with growing rows another 256 MiB for their next pages; a start that
cannot keep it, one block's experts and every whole context reports the memory it lacks. A context
that needs more than the cache holds takes the second block's transfer bank, until enough memory is
free again. The cache starts with the experts that a recorded [routing
profile](https://iamwavecut.github.io/ninfer-all/docs/flash-experts.html) names most often, then
follows the request's own routes; Nano's halves every expert's count each four decode passes.
`--expert-dma-share auto` (the default) splits them by measured CPU and bus speeds, `1` copies every
miss, and `--expert-cpu-threads N` sets the threads. `--expert-route-bias B` (lossy, one GPU) adds
`B` to the sigmoid score of each expert the GPU holds when a decode or verification call picks a
layer's ten experts ([route
bias](https://iamwavecut.github.io/ninfer-all/docs/options.html#route-bias-toward-held-experts)).
On one GPU a long prompt runs layer by layer. Up to 65,536
tokens pass one layer in chunks of 8192 before the next, so each layer's 1.6 GiB of experts cross
the bus once per span, on a copy stream of their own while the previous layer's chunks compute.
After decode borrows the two layer banks for cache slots, a call that routes all 512 experts without
CPU operands can reclaim both banks. It does this when a previous pass identified the next layer, so
its transfer can start during the first layer.

A transfer test on a 350 W RTX 3090 (PCIe 4 ×16, Linux, CUDA 13.4) used four synthetic
layers with Nano's two 1,671,168-byte arrays per expert. Each layer routed all 512 experts
twice. Between spans, four decode passes routed five experts per layer. With pinned RAM
and no persistent cache, prefetch covered three layers instead of two. Across five
resumed spans, the median wait for layer two fell from 65.16 to 51.79 ms. The first wait
rose from 65.44 to 66.09 ms. The median span took 275.00 instead of 287.50 ms and copied
6,845 instead of 6,828 MB. The cold span took 275.71 instead of 275.35 ms. This test
checks transferred data and excludes model arithmetic.

On a full Nano model (RTX 3090, 350 W, PCIe 4 ×16, Linux, CUDA 13.1), each
request read the same 8,239 tokens without prompt reuse and decoded 32 tokens
with greedy sampling and no drafts. The test used two banks, no persistent
cache and `--expert-dma-share 1`. The two settings differ only in whether
a full layer takes the second bank back early. This happened once per
repeated request and raised the number of prefetched layers from 26 to 27.

After one initial request per placement, four pairs alternated the order of
the two settings. Each cell gives separate medians before → after. Transfers
count bytes sent to the GPU. Model time includes the prompt and decode.

| Experts | First token (s) | Decode (s) | Model time (s) | Transfer (GB) |
| --- | ---: | ---: | ---: | ---: |
| Host | 2.571 → 2.411 | 0.852 → 0.825 | 3.464 → 3.236 | 57.05 → 57.14 |
| Disk | 4.071 → 4.108 | 1.387 → 1.426 | 5.475 → 5.567 | 56.84 → 56.90 |

With host experts all four first tokens arrived sooner. Model time fell in
three pairs and rose by 2.0% in one. Decode alone took up to 13.2% longer.
With disk experts the first token arrived sooner in two pairs and later in
two. Model time fell in three pairs but rose by 4.4% in one. The median of
the paired changes was −0.7%, while the separate medians above increased.
Decode alone took up to 8.2% longer. The first request took 3.34 seconds on
host and 19.00 on disk. The repeated disk reads could use the OS page cache.
These timings do not cover the automatic GPU cache or a CPU share of misses.

All 18 runs returned identical token IDs. Those 32 tokens contained no
user text. A separate check on the same document used low effort, a
four-token thinking budget and a 96-token limit. Across three runs per
placement, including each setting after decode, all 96 IDs matched. All
67 content tokens had identical log probabilities and top alternatives,
including the FP32 bits of each alternative's log probability.

The start log names the span. Free memory bounds it, because the span's residual
streams take 36 KB a token. Beside the automatic cache, the span's streams and the workspace of a
chunk wider than 2048 tokens come from the expert cache while the prompt runs, and go back to it
for decoding. As the context fills, the cache has less to lend, and a span it cannot lend to runs as two
halves. On an RTX 5090 a 64,000-token prompt got its first token after 5.8 s instead of 6.8 s
in chunks of 2048, and an RTX 3090 after 17.5 instead of 19.6 s.

On a 16 GB RTX A4000 with CUDA 12.8, the CLI ran a 512-token context with host experts
for text, text with three MTP drafts, and images with up to 128 cells. The GPU weights
took 9.31, 9.46 and 12.4 GiB respectively. The server also ran an image request with
disk experts and a 2048-token context on this card.

`ninfer-serve --kv-page-budget N` keeps the attention layers' rows of every sequence in one pool of
N MiB instead of one `--max-context` cache each ([Shared KV page pool](https://iamwavecut.github.io/ninfer-all/docs/memory.html#shared-kv-page-pool)).
With host or disk experts the pool takes the place of the growing rows and of the shared room
above: its budget is fixed at startup, and requests wait for its pages as they wait for that room.

### Using the transfer banks as a cache

On an RTX 5090 (575 W, PCIe 5 ×16, Linux, CUDA 13.4.92), a separate test
kept a 12,288 MiB expert cache and compared the current policy with lending
disabled in a test build. The model read the same 2,392 tokens in chunks
of 2,048 and generated 64 tokens without drafts. It used greedy sampling,
8,192 context tokens and `--expert-dma-share 1`. All eight runs returned
the same output IDs. Each row gives the two runs in execution order within
a placement. The first and fourth runs used lending.

| Experts | Lending | Prompt ms | Decode tok/s | Transfers MiB |
|---|---|---:|---:|---:|
| Host | On | 655 / 642 | 118.2 / 118.2 | 52,785 / 52,795 |
| Host | Off | 642 / 643 | 98.1 / 98.1 | 58,880 / 58,902 |
| Disk | On | 6,500 / 1,400 | 28.6 / 56.8 | 51,532 / 51,873 |
| Disk | Off | 3,300 / 1,400 | 41.7 / 44.0 | 57,783 / 57,914 |

With host experts, lending cut transfer volume by 10.4% and raised decode
throughput by 20.5%. The mean prompt rate fell from 3,725 to 3,690 tok/s.
With disk experts the first run was also the slowest. The page cache was
not controlled, so the disk timings do not establish a speed gain.

### Short prompts with experts in RAM

A prompt chunk of more than 64 tokens copies whole layers of missing experts. Where the CPU computes
experts from RAM and the GPU caches hold less than half of them, a shorter one, like a verification
or a round of up to 64 requests' tokens, brings only the experts it routes to, and CPU threads
compute a share of those. A prompt step of 65 to 128 tokens runs as two such calls.
`--expert-dma-share 1` turns the CPU's share off, and with it these calls past 16 tokens.

First token in ms, one request, medians of four texts, alone / after 3,000 cached tokens; "whole
layers" is release 2026-12-26.21, December 27, 2026. RTX 3090: 370 W, PCIe 4.0 x16, 12 CPUs of a
Threadripper PRO 3955WX, 29% of the experts in the cache, the Uncensored r2 file. RTX PRO 4500
Blackwell: 200 W, PCIe 5.0 x16, a Ryzen 9 9950X3D, 45% in the cache, the Preview file, means of two
runs:

| New tokens | RTX 3090: whole layers | shared | RTX PRO 4500: whole layers | shared |
|---:|---:|---:|---:|---:|
| 16 | 81 / 64 | 79 / 57 | 54 / 39 | 49 / 38 |
| 24 | 337 / 198 | 89 / 78 | 119 / 83 | 62 / 47 |
| 32 | 443 / 256 | 122 / 103 | 158 / 104 | 80 / 64 |
| 48 | 521 / 280 | 150 / 123 | 193 / 119 | 101 / 76 |
| 64 | 546 / 460 | 182 / 154 | 207 / 175 | 107 / 112 |
| 96 | 715 / 504 | 302 / 219 | 266 / 189 | 198 / 155 |
| 128 | 716 / 529 | 340 / 271 | 278 / 210 | 241 / 226 |

Clients that sent one short prompt each and took 200 tokens got, all together and with their prompts'
time, 221.7 instead of 200.2 tok/s on the RTX 3090 (four clients), 288.0 instead of 255.4 (eight),
324.9 instead of 293.7 (sixteen) and 317.0 instead of 296.0 (thirty-two), and on the RTX PRO 4500
256.7, 347.4, 419.7 and 413.1 instead of 249.2, 335.9, 407.8 and 406.5. The two routes round
differently, so greedy texts can part.

## Prompts and generation

The chat template accepts text and images. Reasoning effort can be `low`, `high` (default)
or `max`; `minimal` maps to `low`, and `medium` and `xhigh` map to `high`. The model can emit a
reasoning block even at low effort. `--no-thinking` selects low effort. The sampler uses
temperature 1, top-p 1 and min-p 0.005 with NInfer's 64-candidate limit. Video is unavailable. Use
the [OpenUncensored GGUF](https://huggingface.co/WaveCut/NemoChonk-Nano-95B-A7B-OpenUncensored-LoRA-NInfer-all) with an unedited Mistral 5 Nano base for [per-request control](https://iamwavecut.github.io/ninfer-all/docs/adapters.html#openuncensored-direction-adapters).

`--lora` loads llama.cpp LoRA adapters that remove up to four
directions from each decoder layer's mixer output and dense or shared-expert FFN output, which a
request scales with `lora` ([LoRA adapters on Mistral 5](https://iamwavecut.github.io/ninfer-all/docs/adapters.html#lora-adapters-on-mistral-5)).

By default, the prompt keeps the reasoning of earlier assistant messages that the client sends
back, as Mistral's [reasoning guide](https://docs.mistral.ai/capabilities/reasoning) asks, and the
next turn reuses the cached prefix. Use `--no-preserve-thinking` or set `preserve_thinking` to
false on a request to remove it at the next user message: prompts get shorter, and each new user
message reads the conversation again from the first removed block. The model still sees its
reasoning while it waits for tool results in the current turn. The engine applies this rule to
every Mistral 5 file, whatever its embedded template does.

Typed decisions and reranking read the first answer token after an empty `[THINK][/THINK]` block.
Ordinary chat at low effort still lets the model open a thought.

Tool calls follow mistral-common's v15 encoding. The tools come before the first user turn, an
assistant's calls follow its text as `[TOOL_CALLS]NAME[ARGS]{...}` without call ids, and each
result is a `[TOOL_RESULTS]` block in the order of the calls. The model writes its calls after its
answer's text; text after the calls predicts a tool result and is dropped. A call whose arguments
are not one JSON object, or that the output limit cuts off, stays in the content. Where the model ends
a call itself after a whole object or list and leaves out only the closing brackets around it,
leaves out the opening quote of a declared parameter's name (`{"path": "a.txt", line": 1}`), or
emits raw control characters inside a string value, the server repairs them. Any other broken call
stays in the content alone: the calls behind it are still returned, also when a quote it left open
runs into them. With
`--structured-output`, strict tools, a forced function and a response format beside tools constrain
the calls with a grammar; a response format leaves no room for a reasoning block. Without it, Chat
Completions runs strict tools non-strict and refuses a response format
([structured output](https://iamwavecut.github.io/ninfer-all/docs/structured-output.html#structured-output)).

A structured response defaults to final content only. Without a reasoning setting or budget
on the request, the server selects low effort even with `--default-reasoning-effort high`.
An explicit request can set high effort in the prompt, but the grammar still requires final
content from the first token. The default JSON Schema settings are
`[MODEL_SETTINGS]{"json_schema": SCHEMA, "reasoning_effort": "low"}[/MODEL_SETTINGS]`, as
mistral-common and Mistral's vLLM fork write it; a JSON object format puts
`{"anyOf": [{"type": "object"}, {"type": "array"}]}` there. Serving's format instruction is added
to the system prompt as for the other families; `--no-structured-output-instruction` leaves the
prompt as vLLM writes it. The published files carry this template since 2026-12-18. A copy
downloaded earlier has one without tool calls and response formats: download the file again or
pass `--chat-template tools/chat_templates/mistral5.jinja`.

```bash
ninfer "$model" --expert-residency host --vision \
  --vision-max-merged 128 --messages examples/cli/messages/image_natural.json
ninfer "$model" --expert-residency host --spec mtp --draft-tokens 2 \
  --prompt 'Write a Python function to sum a list.'
```

The 30-layer image encoder holds 3.05 GiB of BF16 weights. With `--vision-residency resident` they
stay on the GPU. With `overlay` (the default when the routed experts are in RAM or on disk) its
blocks stay in pinned host memory and pass through two 104 MiB device slots, one block copied while
the one before it computes; only the patch embedding, the merger and the projector (about 0.1 GiB)
stay on the GPU, and the encoder's answers are the same. Each layer's attention, 16 heads of 128,
runs in the dense flash kernel without a score matrix: on an RTX 3090 a 1,280x960 image (6,440
patches) took 0.50 s, against 1.10 s with cuBLAS products around a separate softmax. `cpu` is
refused. It uses 14-pixel patches, two-dimensional rotary positions and a learned 2 × 2 merger.
One cell takes one token. Each row has an extra separator, with an image end token on the last
row. The default upper bound is 3025 cells per image. The processor also applies the context
limit. Causal scoring accepts text.

Without `--spec`, up to eight slots (`--max-concurrency`) with the experts on the GPU, or in RAM on
Volta and newer cards, and one slot with them on disk on those with at least 30 GiB of memory draft
two tokens a round with the MTP block. With RAM or disk experts a round ends at the first draft at
or below 0.5 (`--draft-min-p 0.5`), on Turing at or below 0.8, and the block computes no draft after
it; `--spec none` turns drafting off. Beside the drafts a round verifies a context lookup of 8
tokens (`--lookup-ngram 8`), which proposes where the reply repeats its context. On an RTX PRO 6000 Blackwell Server, 512 greedy tokens
of code, prose, arithmetic and a file edit, three runs each, decoded 234.1, 234.8, 277.0 and 251.0
tok/s with it and 234.4, 222.1, 271.6 and 253.3 without it with device experts, and 206.5, 209.1,
240.2 and 217.7 against 206.6, 197.6, 235.4 and 221.2 with RAM experts, and 209.3, 212.2, 243.6 and
220.0 against 209.4, 199.4, 238.2 and 221.0 with disk experts. Several slots with disk experts, disk experts on cards with less memory and RAM experts
on Pascal run without drafts: a verification needs more experts than a step, and a smaller GPU cache
misses more of them. After 4,096 tokens, with the file in the page cache and 256 new tokens, two
drafts decoded 125.2 instead of 110.2 tok/s on an RTX 5090 and 55.6 instead of 49.4 on a Tesla V100
32 GB, both with about 60% of the experts in their caches, but 42.1 instead of 44.3 on an RTX 3090,
whose 24 GB held 43%. The block pairs a token embedding with the preceding hidden state, has its own
sparse attention cache, and shares the target embedding. It drafts through a Q4_0 copy of the output
matrix that the artifact stores beside it (0.42 GiB); `--full-draft-head` takes the BF16 matrix
instead, as an artifact without the copy does. `--spec mtp --draft-tokens N` takes one to three
drafts; [two were fastest](#measurements). With `--adaptive-mtp` each round drafts one to
`--draft-tokens`, the width with the most committed tokens a second by the drafts' measured survival
and the measured round times ([Adaptive
MTP](https://iamwavecut.github.io/ninfer-all/docs/server-drafting.html#adaptive-mtp)), and verifies
every draft the floor keeps. It is not faster than the default: on an RTX A6000 with host experts,
512 greedy tokens of code, prose, arithmetic and a file edit decoded 86.0, 78.2, 103.8 and 101.4
tok/s with `--adaptive-mtp --draft-tokens 2`, and 82.6, 76.8, 110.1 and 104.2 with three, against
86.9, 78.3, 104.0 and 103.6 with the default. The engine verifies them with the target's BF16
matrix. A verification keeps the recurrent state after each token, so a round that rejects drafts
continues from the last accepted one without another pass. The startup log gives the size of the
verification trail. All slots share it: the engine reserves fourteen intermediate states (379 MiB)
in total. A lookup's copy proposes seven tokens; while a single request's copies are accepted whole,
the next one takes fourteen. On an RTX 3090 with RAM experts, three file edits decoded 294.1 and
293.6 tok/s with it, against 265.7 and 264.6 with seven throughout; chats, Rust programs and JSON
lists stayed within 1%. `--lookup-ngram N` sets the lookup's length beside `--spec mtp` too. The
engine ignores `--ngram-draft-tokens` for this drafter.

### Drafts with several slots

Requests that decode together share a round: the MTP block drafts for all of them in one call, and
one pass of at most sixteen rows (eight with the experts in host memory or files) verifies the
drafts. Before each round the Engine
[plans](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#drafts-with-several-slots)
how many drafts each request gets, and runs a plain step where drafts do not pay.

A server of eight slots, `--spec none` / default, decode tok/s of all clients. Each client sends
prompt after prompt and takes up to 300 greedy tokens an answer; the edits ask for a file of 45 lines
back with one change. Four RTX 3090 (400 W) with `--tensor-parallel`, the MXFP4 file with its experts
on the GPUs, a context of 4,096 tokens, one run without drafts and the mean of two with them,
December 25, 2026:

| Text | 1 client | 2 | 3 | 4 | 8 |
|---|---:|---:|---:|---:|---:|
| Chat | 111 / 158 | 201 / 256 | 280 / 328 | 333 / 373 | 454 / 464 |
| Code | 112 / 183 | 204 / 283 | 280 / 352 | 341 / 405 | 472 / 494 |
| Edits | 105 / 327 | 192 / 404 | 265 / 485 | 326 / 513 | 462 / 547 |

Every prompt had the same answer in all rows. At temperature 1, before the matrices were laid out by
the tokens of a call and with rounds of eight rows, one client decoded 148-275 tok/s
against 103-111, two 236-340 against 188-200, three 269-314 against 260-275 and four 326-376 against
318-334; chat of three and four clients lost up to 2.3% (one run).

The same three texts with the experts in RAM, RTX 3090 (370 W, 11 to 13 GiB of cache on one card, 35
GiB on two) with a Threadripper PRO 3955WX, a context of 8,192 tokens, `--spec none` / default, one
run each, December 27, 2026. Up to four clients ran on a server of four slots, more on one of eight:

| GPUs | Text | 2 clients | 3 | 4 | 5 | 6 | 8 |
|---|---|---:|---:|---:|---:|---:|---:|
| One | Chat | 155 / 170 | 189 / 194 | 214 / 220 | 247 / 243 | 257 / 258 | 305 / 302 |
| | JSON lists | 148 / 199 | 197 / 244 | 240 / 282 | 266 / 283 | 264 / 282 | 315 / 312 |
| | Edits | 132 / 236 | 163 / 229 | 190 / 239 | 211 / 229 | 218 / 228 | 239 / 236 |
| Two | Chat | 166 / 183 | 173 / 194 | 199 / 224 | 231 / 248 | 243 / 260 | 294 / 292 |
| | JSON lists | 128 / 187 | 174 / 234 | 216 / 265 | 240 / 272 | 245 / 269 | 298 / 295 |
| | Edits | 123 / 265 | 161 / 274 | 194 / 272 | 221 / 261 | 234 / 258 | 266 / 264 |

## Measurements

Release [2026-12-28.8](https://github.com/iamwavecut/ninfer-all/releases/tag/2026-12-28.8), December
28, 2026, under the [published method](https://iamwavecut.github.io/ninfer-all/docs/performance/methodology.html#published-speeds):
one greedy request at a time with the release's defaults, two MTP drafts beside a context lookup.
Input and output lengths head the decode columns:

| Card | Experts | GPU memory | First token, 1K | 8K | 64K | Prompt, 8K, tok/s | 64K | Decode, 1K/1K, tok/s | 1K/8K | 8K/1K | 64K/1K |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RTX PRO 6000 | GPU | 60,468 MiB | 0.12 s | 0.58 s | 4.45 s | 14,000 | 14,400 | 322 | 301 | 290 | 274 |
| RTX PRO 6000 | disk | 59,210 MiB | 0.14 s | 0.55 s | 4.50 s | 14,800 | 14,200 | 291 | 272 | 284 | 243 |
| RTX 5090 | RAM | 31,534 MiB | 0.47 s | 0.76 s | 5.85 s | 10,700 | 10,900 | 243 | 250 | 235 | 222 |
| RTX 5090 | disk | 31,532 MiB | 0.77 s | 1.24 s | 5.88 s | 6,500 | 10,900 | 187 | 180 | 170 | 169 |
| RTX 4090 | RAM | 23,554 MiB | 1.00 s | 1.51 s | 7.74 s | 5,400 | 8,300 | 135 | 140 | 140 | 131 |
| RTX 4090 | disk | 23,556 MiB | 1.01 s | 1.56 s | 7.70 s | 5,200 | 8,300 | 91 | 88 | 88 | 87 |
| RTX 3090 | RAM | 23,602 MiB | 1.05 s | 2.14 s | 16.2 s | 3,800 | 3,900 | 158 | 117 | 120 | 110 |
| RTX 3090 | disk | 23,602 MiB | 1.62 s | 2.52 s | 16.2 s | 3,200 | 3,900 | 57 | 59 | 57 | 59 |

Each card had its default power limit, unlocked clocks and its full link. Its host ran nothing
else than the download of the next file:

- RTX PRO 6000 Blackwell Workstation Edition: 600 W, PCIe 5.0 x16, EPYC 9174F, 258 GB of RAM.
- RTX 5090: 600 W, PCIe 5.0 x16, Ryzen 9 7950X, 124 GB of RAM.
- RTX 4090: 450 W, PCIe 4.0 x16, Ryzen 9 7950X, 124 GB of RAM.
- RTX 3090: 350 W, PCIe 4.0 x16, EPYC 7352, 129 GB of RAM.

With disk experts only cards of at least 30 GiB draft by default, so the disk rows of the RTX 4090
and RTX 3090 ran without drafts. The 1K/1K answers end by themselves after 793 to 828 tokens, except
the 1,024 of the RTX 3090 with experts in RAM; the 1K/8K answers have 8,192 tokens and the others
1,024. The RTX 3090's 1K/1K answer from RAM copies more of the module than the others, and its
context lookup had 400 of 469 drafts accepted against 21 of 98 on the RTX 4090, so that rate stands
above the rest of its row. With experts in RAM and on disk the greedy answers of a card are equal up
to the end of the reasoning budget and can part after it; on the RTX PRO 6000 the 8K and 64K answers
of the two placements differ from their first sentence. The hosts take part in the RAM and disk rows:
another RTX 4090 machine with the same link and power limit and a Core i9-12900K was slower, for a
reason that was not isolated. It gave the first token after 1.4 s at 1K from RAM and 3.7 s from
disk, and decoded at 98 to 104 and at 56 to 62 tok/s. The command of the rows with experts in RAM:

```bash
ninfer-serve NemoChonk-Nano-95B-A7B-Preview-MXFP4-ninferall-v4.ninfer \
  --expert-residency host --max-context 65536 --max-concurrency 1
```

### Other cards and earlier releases

Each row is one greedy `ninfer` request with a document of the given length and 128 new tokens, on
the MXFP4 file with 12-bit dense matrices. The context is 65,536 tokens, and 1,048,576 for the
million-token document. The CLI summary gives both rates. Every card ran at
its default power limit.

| Card | Experts | Input tokens | First token | Prompt tok/s | Decode tok/s | Two MTP drafts, tok/s |
|---|---|---:|---:|---:|---:|---:|
| RTX PRO 6000 Blackwell Workstation, 600 W | GPU | 1,000,000 | 91.7 s | 10,900 | 146.6 | 191.6 |
| | RAM, 44.6 GiB GPU cache | 4,096 | 0.42 s | 9,860 | 184.8 | 245.8 |
| | | 64,000 | 5.7 s | 11,200 | 174.8 | 272.7 |
| A100 PCIe 40 GB, 250 W | RAM | 4,096 | 0.84 s | 4,850 | 103.1 | 126.5 |
| | | 64,000 | 11.5 s | 5,560 | 99.8 | 142.4 |
| | Disk | 4,096 | 1.1 s | 3,770 | 86.8 | — |
| | | 64,000 | 11.6 s | 5,540 | 89.0 | — |
| RTX 3060 12 GB, 170 W | RAM | 3,676 | 3.3 s | 1,130 | 36.5 | 43.0 |
| | | 56,955 | 28.8 s | 1,980 | 35.3 | 40.6 |
| Tesla V100 SXM2 32 GB, 300 W | RAM | 4,096 | 2.4 s | 1,690 | 64.8 | 78.7 |
| | | 64,000 | 24.5 s | 2,610 | 63.7 | 80.4 |
| | Disk | 4,096 | 2.4 s | 1,740 | 52.6 | — |
| | | 64,000 | 24.5 s | 2,610 | 51.5 | — |
| Quadro RTX 6000, 260 W | RAM | 4,096 | 3.2 s | 1,290 | 53.1 | 63.2 |
| | | 64,000 | 26.6 s | 2,410 | 53.3 | 63.7 |
| | Disk | 4,096 | 3.2 s | 1,300 | 35.2 | — |
| | | 64,000 | 26.8 s | 2,390 | 35.4 | — |
| Tesla P40, 250 W | RAM | 4,096 | 8.9 s | 462 | 22.0 | 21.4 |
| | | 64,000 | 157.0 s | 408 | 21.7 | — |
| | Disk | 4,096 | 8.9 s | 462 | 21.1 | — |
| | | 64,000 | 157.1 s | 407 | 20.6 | — |

The RTX PRO 6000 and A100 rows are from release 2026-12-19.3, the V100 and Quadro RTX 6000 rows from
release 2026-12-19.6 and the P40 rows from release 2026-12-18.8. The RTX 3060 rows are
`ninfer-serve` requests of December 26, 2026 with `--max-context 70000`, a PCIe 3.0 x16 bus and two
Xeon E5-2673 v4. The cache format changes the prompt rate on the V100 and the Quadro RTX 6000, whose
FP16 tensor cores score E4M3 index keys and attend over E4M3 rows: with `--kv-dtype bf16` a
64,000-token prompt reads at 1,920 tok/s on the V100 against 2,610 with E4M3, and at 1,630 tok/s on
the Quadro RTX 6000 against 2,410; at 4,096 tokens and in decode the two formats differ by less than
4%. The time to the first token and the prompt rate are from the request without drafts. With RAM
experts they depend on the bus, with disk experts on the drive and the system's page cache; a file
that has to come from the drive reads at the drive's speed. Disk rows vary between runs. The
4,096-token disk rows are medians of three runs: 1.1 s to the first token and 85.7 to 89.3 tok/s on
the A100, 2.4 s and 51.7 to 52.7 tok/s on the V100, and 3.1 to 3.2 s and 34.6 to 36.7 tok/s on the
Quadro RTX 6000. Two drafts decode slower than none on the Tesla P40 (21.4 against 22.0 tok/s, 59.4%
accepted; 21.2 with `--draft-min-p 0.8`). Cards before Ampere have no BF16 tensor cores. The V100
and the Quadro RTX 6000 multiply a prompt's dense matrices and routed experts on their FP16 tensor
cores with FP32 sums; the P40 multiplies them in FP32. The million-token context takes 5.18 GiB of
GPU memory, 6.48 GiB with MTP (10.1 and 11.4 GiB with `--kv-dtype bf16`).

On the RTX 3060 with the default two drafts, the expert cache has 492 MiB beside the draft block and a
70,000-token context. It lends a [prompt span](#model-execution) its memory: the first token of the
two prompts comes after 3.5 and 31.8 s instead of the 5.7 and 75.8 s that single chunks of 2,048
tokens took in release 2026-12-26.7. The answers and the decode rate stay the same. A wide
span holds other requests longer at a time: beside a running answer, a document of 48,000 tokens
stopped it for up to 9.4 s instead of 3.1 s, and for 26 s in all instead of 63 s.
The other requests run between the layers of such a step (`--no-interleave-prompts` turns that
off), so a short chat does not wait out the span ([execution
behavior](https://iamwavecut.github.io/ninfer-all/docs/scheduling.html#interleaving-a-long-prompt)).

Drafts a round on the PRO 6000 with the experts on the GPU, 256 new tokens; every answer is the same:

| Draft head | Prompt tokens | No drafts | One | Two | Three |
|---|---:|---:|---:|---:|---:|
| Q4_0 | 2,082 | 163.6 | 218.9 | 236.7 | 222.0 |
| BF16, `--full-draft-head` | 2,082 | 163.6 | 201.5 | 206.7 | 191.3 |
| Q4_0 | 32,768 | — | 209.6 | 239.9 | 232.8 |
| BF16, `--full-draft-head` | 32,768 | — | 195.3 | 211.2 | 197.7 |

`ninfer-serve` with `--max-concurrency 8` and different greedy requests of 200 tokens each, all
started together. The rate is the sum over the requests; every answer equals the one its request
gets alone:

| Card | Experts | 1 request | 2 | 4 | 8 |
|---|---|---:|---:|---:|---:|
| RTX PRO 6000 | GPU | 167.9 | 275.1 | 403.7 | 564.6 |
| | RAM, 16 GiB GPU cache | 124.9 | 229.9 | 329.0 | 430.0 |
| RTX 3090 | RAM, automatic GPU cache | 63.2 | 103.7 | 140.1 | 166.4 |

### Expert activation precision

A Linux CUDA 13.4 experiment on an RTX 5090 at 575 W used two signed
bytes per activation and two integer dot products per group of four.
For each block of 32 BF16 inputs it divided the largest absolute value
by 32,639, rounded each scaled input to the nearest integer and split
that integer into a signed high byte and a signed remainder. The MXFP4
codes and scales stayed intact. The down projection quantized the BF16
output of the capped squared ReLU the same way.

The table gives median times in microseconds for both projections together.
Each request row selects ten experts. Three rows either reuse the same
ten experts or select 30 distinct experts. The test used the first 30 Nano
experts from one layer and synthetic weights at Flash dimensions, with
synthetic inputs in both cases. Twelve rotating triples of 16 calls reused
the same weights. Compilation and model downloads ran concurrently.

| Shape | Rows | Experts | BF16 | Separate quantization | Quantization inside each tile |
|---|---:|---:|---:|---:|---:|
| Nano | 1 | 10 | 23.30 | 23.04 | 30.85 |
| Nano | 3 | 10 | 48.51 | 45.82 | 76.67 |
| Nano | 3 | 30 | 51.39 | 47.74 | 66.94 |
| Flash | 1 | 10 | 86.78 | 83.58 | 117.38 |
| Flash | 3 | 10 | 161.92 | 143.49 | 262.75 |
| Flash | 3 | 30 | 240.74 | 232.16 | 330.34 |

Separate quantization shortened all 72 paired times, by 0.55–11.54%.
Quantizing inside each tile increased all 72 by 29.85–62.93%. The two
variants agreed exactly. Against a double-precision reference for each
representation, the largest relative L2 error over 64 sampled rows per
projection and pair was 3.8 × 10⁻⁷. Against BF16, the down outputs
differed by 0.066–0.144% in relative L2. The engine retains BF16.
These operation times exclude routing, transfers and the rest of the model.

### CPU work distribution for one token

With 12 or 16 CPU threads and a single token, the CPU normally divides the
rows of all selected experts together. Flash has an AVX-512 exception below.
A task may finish one expert and start the next. Every row stays on one thread.
Each projection has a barrier before the next phase. Other thread counts
and calls with several tokens divide each expert
separately, with about three tasks per thread across all experts.

The table gives the median percentage reduction in CPU product time against
the separate division. The two numbers in a cell give the first and second
series. The first ran alongside the GPU kernel test. The second ran after that
test. Each series used 16 alternating pairs per cell, four calls per sample,
on an AMD EPYC 7B13 with pinned threads, Linux and the AVX2 backend. The test
used synthetic MXFP4 weights and BF16 inputs at the model shapes. The same
weights served repeated calls. Each call processed the CPU share of ten routed
experts, including both projections, the activation and BF16 stores.

| Model | Threads | 1 expert | 3 experts | 7 experts | 10 experts |
|---|---:|---:|---:|---:|---:|
| Nano | 12 | 12.9 / 19.9 | 4.3 / 6.5 | 5.4 / 5.0 | 16.5 / 9.4 |
| Nano | 16 | 10.4 / 12.9 | 5.7 / 7.0 | 20.8 / 21.5 | 20.7 / 15.5 |
| Flash | 12 | 7.3 / 8.0 | 2.6 / 2.9 | 5.2 / 5.9 | 16.4 / 9.0 |
| Flash | 16 | 5.6 / 7.3 | 1.7 / 3.3 | 22.5 / 22.6 | 13.8 / 13.0 |

The combined division took less time in 248 and 243 of 256 pairs respectively.
The largest individual increases were 86.8% on Flash and 54.0% on Nano.
All output bytes matched the separate division, including untouched GPU pairs.
The Nano and Flash kernel tests also compared the CPU products bit for bit
with the RTX 4090 at 12 and 16 threads. These timings exclude transfers,
routing and the rest of the model. Other CPUs can have different costs.

On a second host (EPYC 9654, AVX-512 VNNI), the combined division reduced
median product time by 3.3–20.4% on the eight Nano cases. A single Nano
sample took 195.5% longer. The larger Flash experts showed a crossover.
The table gives the median percentage change in time for each CPU share
of the ten experts, with the same 16 alternating pairs. Negative is faster.

| Threads | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 12 | −8.7 | −4.6 | −2.7 | −12.8 | −6.6 | +2.3 | +3.9 | +22.9 | +20.6 | +13.5 |
| 16 | −6.3 | −1.8 | −2.4 | −8.8 | −4.7 | −14.0 | +9.4 | +8.8 | −0.3 | +4.4 |

Flash keeps the per-expert division on this backend starting at six experts
for 12 threads and seven for 16. At nine experts and 16 threads the combined
division won eight pairs and lost eight. The largest Flash increase in a
single pair was 56.3% at eight experts and 12 threads. The selected paths
matched the separate division byte for byte at every count from one
through ten for both models and both thread counts. These measurements
do not establish a speed change for a full generation.

### Expert columns

An expert's second matrix `w2` multiplies the squared ReLU of the first one's outputs, and most of
those are zero: 86% over 10,536 recorded decode calls of Nano with its experts in RAM. The
converter stores Nano's `w2` in [column tiles](https://iamwavecut.github.io/ninfer-all/docs/maintainer/storage-layouts.html#61-column_tiles_m64_v1),
where the codes of a column lie together, and the products of a call of up to 15 tokens, a decode
step or a verification, read the scales and the columns with other inputs only. Every sum still
takes its terms in the same order, and a zero term leaves it as it is, so the results are those of
the rows bit for bit. The file, the experts and the GPU cache keep their sizes. A wider call, a
prompt chunk or a round of many requests, reads every column, as it does from rows. The CPU's
products skip the zero columns in every call.

On an RTX 3090 and an RTX 3060 (PCIe 4.0 x8 each) with the experts in RAM, MTP drafts and the
OpenUncensored adapter, means of two runs; the products on the recorded inputs of real calls:

| | rows | column tiles | |
|---|---:|---:|---:|
| `w2` of a 3-token decode call, RTX 3090 / 3060 | 52.8 / 85.8 µs | 31.3 / 45.2 µs | −41 / −47% |
| `w2` of a 4,096-token prompt chunk, RTX 3090 / 3060 | 3,759 / 8,659 µs | 3,417 / 7,831 µs | −9 / −10% |
| greedy essay, 400 tokens | 105.6 tok/s | 110.2 tok/s | +4.4% |
| code, 1,200 tokens, seeds 1 / 2 | 119.0 / 119.9 tok/s | 122.7 / 123.8 tok/s | +3.1 / +3.2% |
| prose, 1,200 tokens, seeds 1 / 2 | 94.2 / 95.8 tok/s | 97.8 / 99.5 tok/s | +3.9 / +3.9% |
| reading 6.7K / 120K / 193K tokens | 3,667 / 3,737 / 3,514 tok/s | 3,715 / 3,770 / 3,546 tok/s | +1.3 / +0.9 / +0.9% |

On an RTX 5090 (600 W, PCIe 5.0 x16) the
[Uncensored edition](https://huggingface.co/WaveCut/NemoChonk-Nano-95B-A7B-Uncensored-MXFP4-NInfer-all) with its
experts in RAM decoded five greedy prompts of 40 to 3,856 tokens at 174.4 tok/s from column tiles and
169.8 from rows without drafts (+1.7 to +3.8%), and at 270.1 and 255.7 with the automatic drafts (+5.2 to
+6.3%), the same texts each time (harmonic means of two runs, December 24, 2026).

Every card reads the layout, with the experts on the GPU, in RAM or on disk. Both products of a
call's experts from synthetic weights, 14% of `w2`'s inputs other than zero, rows → column tiles:
medians of 24 calls over 384 experts (320 on the RTX 5060 Ti, 192 on the GTX 1080 Ti) at stock power
limits.

| Tokens | 3 | 16 | 128 | 2,048 | 8,192 |
|---|---:|---:|---:|---:|---:|
| RTX 5060 Ti | 240 → 172 µs | 2.71 → 2.44 ms | 6.52 → 5.90 ms | 10.2 → 9.78 ms | 30.8 → 30.4 ms |
| RTX 4090 | 104 → 81 µs | 1.22 → 0.80 ms | 3.31 → 2.16 ms | 4.08 → 2.75 ms | 9.31 → 8.96 ms |
| RTX 3090 | 148 → 116 µs | 1.61 → 1.50 ms | 4.13 → 3.84 ms | 6.33 → 5.87 ms | 21.2 → 20.8 ms |
| Quadro RTX 6000 | 223 → 159 µs | 2.68 → 2.33 ms | 7.52 → 6.53 ms | 12.2 → 11.0 ms | 34.5 → 32.0 ms |
| Tesla V100 | 223 → 175 µs | 2.23 → 1.45 ms | 5.85 → 3.78 ms | 12.4 → 10.3 ms | 33.7 → 30.9 ms |
| GTX 1080 Ti | 406 → 301 µs | 8.15 → 4.02 ms | 15.2 → 7.27 ms | 34.8 → 34.6 ms | 124 → 131 ms |

`--fast-prefill`'s products give the bits they give from rows. Calls of 16 to 8,192 tokens took 5 to
14% less time on the RTX 4090, from 18% less to 3% more on the RTX 3090 and from 3% less to 3% more
on the RTX 5060 Ti. The layout costs time in two cases. A chunk of 8,192 tokens took 6% longer on
the GTX 1080 Ti. Where few inputs are zero, half of them other than zero, calls of 1 to 15 tokens
took up to 14% longer on the Quadro RTX 6000, 11% on the GTX 1080 Ti, 9% on the RTX 3090 and 7% on
the Tesla V100.

Both products of a decode call's ten experts a token on the CPU, a Ryzen 7 9800X3D reading 512
synthetic experts from RAM, rows → column tiles, medians of 1,500 calls (300 on one thread):

| Tokens | 1 | 2 | 3 | 1, one thread |
|---|---:|---:|---:|---:|
| AVX-512 | 580 → 480 µs | 1,057 → 874 µs | 1,514 → 1,261 µs | 1,730 → 1,412 µs |
| AVX2 | 630 → 510 µs | 1,136 → 929 µs | 1,633 → 1,345 µs | 3,278 → 2,380 µs |

A processor with AVX-512 takes its products, also where it has AVX-VNNI (Zen 5, Xeon since Sapphire
Rapids).

Releases before 2026-12-24.3 refuse an artifact in this layout. The [repacker](#convert) turns it back
into rows, which every release reads. Flash's experts stay in rows.

### AVX2 host experts

For a single input to a CPU expert, the AVX2 kernel decodes MXFP4 codes with byte shuffles and
F16C. A block's scale is a power of two: where all its products are normal halves (scale bytes 114
to 140) the shuffled values already hold it, and a block of any other scale multiplies in FP32. Two to
four inputs of a matrix in rows share a scaled lookup table; column tiles are read once for each
input. All paths use the same FP32 sums, activation and BF16 rounding as the GPU. The AVX2 backend
already requires F16C.

One thread, 64 rows of an up product with its activation (768 columns, synthetic weights, 2.4% of the
blocks outside that range), median of 41 series against the kernel that multiplies every block's
scale: 9.80 → 8.72 µs on a Xeon E5-2673 v4 and 4.38 → 3.49 µs on a Threadripper PRO 3945WX, with the
same bits. A whole model gains less, as the GPU computes most experts: the author of [issue
1433](https://github.com/iamwavecut/ninfer-all/issues/1433), who proposed it, measured 89.7 → 90.4
tok/s over 30 prompts with a similar kernel on a Xeon E5-2680 v4 beside an RTX 2080 Ti.

Byte shuffles against a table of FP32 values, both multiplying the scale in FP32: reduction in median
time for one matrix on one CPU core. Each of twelve alternating pairs uses sixteen matrices. Inputs are synthetic. The EPYC run uses the first 32 up and down
matrices from the Nano artifact. The remaining weights are synthetic, including all Flash
weights.

| CPU | Nano up | Nano down | Flash up | Flash down |
|---|---:|---:|---:|---:|
| EPYC 7V13 | 10.8% | 9.7% | 10.1% | 10.6% |
| Ryzen 9 5900 | 11.3% | 12.1% | 11.6% | 11.9% |

The shuffles took less time in 95 of 96 pairs. One Flash up pair on the EPYC took 1.16%
longer.

For the CLI comparison, Nano used host experts on the EPYC and an RTX 4090 at 450 W
(Linux, CUDA 13.4.92, context 8,192, FP8 KV, 12.1 GiB expert cache, 15 CPU workers).
Each cell compares two runs per build in ABBA order on a greedy arithmetic request
with 192 generated tokens and default drafting. Times exclude loading. A DMA share of zero
assigns eligible misses to the CPU. All four runs per setting returned identical
token IDs and text.

| DMA share | Input tokens | First token, s | Prefill tok/s | Decode tok/s | Total request, s |
|---|---:|---:|---:|---:|---:|
| auto | 223 | 0.856 → 0.842 | 261 → 265 | 130.7 → 136.0 | 2.318 → 2.247 |
| 0 | 223 | 0.837 → 0.841 | 267 → 266 | 108.9 → 115.0 | 2.590 → 2.502 |

With `--expert-dma-share auto`, the CPU handled 4.7% to 5.0% of expert routes.
Decode throughput changed by +8.33% and −0.02% in the two pairs. The automatic split
depends on measured CPU and transfer speeds.

With `--expert-dma-share 0`, the CPU handled 11.8% of expert routes.
Decode throughput changed by +5.62% and +5.42% in the two pairs.
Time to first token increased by 0.50% on average. Two pairs on one prompt cannot
predict a gain across prompts and hosts.

## Expert parallelism

`--tensor-parallel` divides the 512 routed experts of every layer, the MTP block's included, over
the GPUs that `--devices` names. The experts stay on the GPUs (`--expert-residency device`) or in
RAM or the files (`host`, `disk`):

```bash
ninfer "$model" --devices 0,1 --tensor-parallel --expert-residency host \
  --prompt 'Write a Python function to sum a list.'
```

With host or disk experts, each GPU serves one range of experts with transfer banks, a device cache
and a copy stream of its own, and copies its misses from pinned RAM or the file. With device
experts, each GPU holds its share of every layer's experts: a run of consecutive experts
(`--expert-placement contiguous`, the default), or with `hot` each layer's most routed experts on
the first GPU, ranked by the `--expert-profile` counts or the artifact's embedded counts. The first
GPU holds the other weights, the context and the head. It routes each call and sends the tokens'
768-wide latent rows with their routes to the other GPUs, which return a BF16 product row for each
of their pairs. The first GPU combines a token's ten rows in the order one GPU uses, so the answers
are those of one GPU, bit for bit. The start log names each GPU's experts.

With host or disk experts the other GPUs also take weights that the first one has no room for: the
output matrix, then the dense MLPs, then the shared experts, as many as it must give away. A call's
rows go to the GPU that holds the matrices and its products come back. On GPUs of one model the
answers stay the same; another architecture may round their last bits differently. With
`--fast-prefill` these matrices keep their exact products. Flash needs this on two 24 GB cards
([Flash 422B-A24B](#flash-422b-a24b)). The start log names what each GPU holds.

`--tensor-split` sets
the shares. The [automatic split](https://iamwavecut.github.io/ninfer-all/docs/memory.html#memory-plan)
uses cache room and the measured bandwidth of the copies the split needs. The first GPU must
hold at least one expert. Each GPU's delivery also leaves a share of a decode or verification
call's misses to CPU threads, as on one GPU (`--expert-dma-share`, default `auto`): each GPU has a
pool of its own on cores of its own. The pools share the threads of `--expert-cpu-threads`, or one
thread per physical core (under a CPU quota, the [quota's share of the
cores](https://iamwavecut.github.io/ninfer-all/docs/flash-experts.html#cpu-threads-under-a-quota)),
as evenly as they go; a GPU left without a thread copies all its misses.

Device, host and disk experts take a prompt in chunks of 8,192 rows. Rows round with their chunk,
so a narrower `--prefill-chunk` can change the answer to a prompt longer than its chunk. With the
same chunk, a 64,000-token prompt got the same greedy answer from device and host experts (RTX PRO
6000, chunks of 2048) and from host and disk experts (RTX 5090 and RTX 3090, chunks of 8192).



| Experts | Input tokens | GPUs | First token | Prompt tok/s | Decode tok/s | Two MTP drafts, tok/s |
|---|---:|---:|---:|---:|---:|---:|
| RAM | 4,096 | 1 | 5.6 s | 735 | 35.5 | 33.0 |
| | | 2 | 3.4 s | 1,190 | 49.0 | 47.3 |
| | 64,000 | 1 | 113.5 s | 564 | 32.7 | — |
| | | 2 | 80.7 s | 793 | 42.0 | — |
| Disk | 4,096 | 1 | 5.6 s | 727 | 26.0 | — |
| | | 2 | 3.4 s | 1,200 | 47.1 | — |
| | 64,000 | 1 | 132.9 s | 482 | 25.4 | — |
| | | 2 | 82.3 s | 777 | 42.6 | — |

The two cards cache 31.0 GiB of experts against 9.95 GiB on one, and each copies its misses over
its own bus. The disk rows read the file from the page cache. Two drafts decode slower than none
on these cards, with one GPU and with two.

Two RTX A6000 cards at 300 W on PCIe gen3 x16 against one of them, greedy requests with 128 new
tokens, one run each, 2026-12-18:

| Experts | Input tokens | GPUs | First token | Prompt tok/s | Decode tok/s | Two MTP drafts, tok/s |
|---|---:|---:|---:|---:|---:|---:|
| RAM | 4,096 | 1 | 1.3 s | 3,100 | 90.1 | — |
| | | 2 | 1.2 s | 3,450 | 92.7 | — |
| GPU | | 2 | 1.1 s | 3,710 | 151.8 | 151.4 |
| RAM | 64,000 | 1 | 18.4 s | 3,510 | 84.5 | — |
| | | 2 | 17.5 s | 3,690 | 89.2 | — |
| GPU | | 2 | 15.1 s | 4,270 | 145.6 | 145.5 |

With device experts, two MTP drafts did not raise the decode speed. With Vision at a 32,768-token
context, the first A6000 used 39,390 MiB and the second 24,730 MiB; with the Vision tower in pinned
RAM (`--vision-residency overlay`), the first used 36,484 MiB, and each image request took 94 to
116 ms longer. `hot` placement decoded slower than `contiguous` on these cards, with the same
answers (128 new tokens, one run each):

| `--tensor-split` | `contiguous`, tok/s | `hot`, tok/s |
|---|---:|---:|
| default (even) | 152.7 | 139.9 |
| `1,4` | 155.6 | 150.5 |

## Pipeline stages

`--devices` with two GPUs and without `--tensor-parallel` gives each GPU whole layers: their
weights, routed experts, attention caches and recurrent states. The first GPU also holds the token
table, the output matrix, the MTP block and the vision tower.

```bash
ninfer-serve "$model" --devices 0,1 --expert-residency device --max-context 98304
```

The start log names the layers of each GPU. `--stage-layers 20,24` sets them. Without it the engine
divides the layers by what each GPU must hold:

- **Device experts.** The cut leaves the fuller GPU the most free memory.
- **RAM or disk experts.** The cut gives each GPU's device cache the same share of its layers'
  experts.

The GPUs exchange the three residual streams through pinned host memory. The answers are those of
one GPU with the same chunks. A long prompt runs in steps of up to eight 8,192-token chunks: while
the second GPU computes one chunk, the first computes the next. A reply uses the GPUs in turn, so it
decodes about as fast as one GPU that would hold the whole model.

Mistral 5 Nano on two RTX 5090 (PCIe 5.0 x16, one request, MTP 2 with a context lookup of 8, context
98,304), against `--tensor-parallel` of release 2026-12-28.4. One card with experts in RAM read the
longest prompt in 5.23 s and wrote the chat reply at 211 to 222 tok/s. With the experts in one
place, stages and tensor parallelism wrote the same replies.

| | Device experts, tensor parallel | Device experts, stages | RAM experts, tensor parallel | RAM experts, stages |
|---|---:|---:|---:|---:|
| First token, 3,676 tokens | 0.33 s | 0.42 s | 0.33 s | 0.38 s |
| First token, 14,269 tokens | 1.13 s | 1.14 s | 1.16 s | 1.35 s |
| First token, 26,693 tokens | 2.10 s | 1.78 s | 2.15 s | 2.45 s |
| First token, 53,390 tokens | 4.23 s | 3.18 s | 4.44 s | 4.90 s |
| Chat, tok/s | 264.7 | 263.5 | 237.8 | 235.4 |
| C#, tok/s | 329.1 | 324.8 | 291.6 | 288.1 |
| Edit of a file, tok/s | 777.6 | 731.1 | 555.2 | 628.7 |
| JSON, tok/s | 390.1 | 381.0 | 316.6 | 332.2 |
| Four requests at once, tok/s | 712.5 | 602.5 | | |

Choose stages for long prompts with the experts on the GPUs, and `--tensor-parallel` for several
requests at once.

Every option of one GPU applies: the KV formats, sealed pages, `--kv-page-budget` (a pool of that
size on each GPU), prefix reuse, images, LoRA adapters, drafts and up to 64 requests. Three limits
remain:

- A pipeline has exactly two stages.
- With RAM or disk experts, prompts take no layer-by-layer spans, so `--tensor-parallel` reads them
  faster. The GPUs divide the CPU threads that compute experts, though they decode in turn.
- A sealed cache takes a prompt one chunk at a time, so its GPUs run in turn.

## Prefix reuse

Continuing a reply requires the same token IDs. Equal token counts can hide different Tekken
splits. Where the returned text is unchanged, the server gives the prompt
[the tokens the model sampled](https://iamwavecut.github.io/ninfer-all/docs/context-cache.html#the-tokens-of-earlier-replies).
A client or template can also change the bytes of a tool call when it serializes JSON.
If the replay diverges inside a reply, the recurrent state at its end cannot serve that prefix.
For a reusable reply with at least 1,024 generated tokens already fed to the model when
the first tool call starts, the Engine tries to keep one more checkpoint. It saves the
committed state at that boundary, including any tokens already committed in the same
speculative round. It does this only if the image fits the host cache budget and the
estimated cost of copying it out and back is below the cost of processing the saved reply
tokens again. This consumes host cache space and can evict older images.

A continuation can use that checkpoint only if its prefix matches through the saved
position. An earlier change, a short reply, eviction or a disabled host cache can leave
the previous turn closure as the best match. Use the
[continuation trace](https://iamwavecut.github.io/ninfer-all/docs/request-logs.html#structured-request-log)
to locate the first difference.

A text checkpoint includes the recurrent matrices, convolution history and the occupied
rows of each attention and indexer cache. With MTP it also includes the previous hidden
state and the draft cache. With `--host-cache-sharing` (the default) a checkpoint starts with the
cache rows of its whole blocks of 1024 positions, block after block, and ends with the recurrent
state, so a conversation's later checkpoints take the host pages of the blocks an earlier one
saved and copy only the rest. A prompt with images is reused where the same images (by content and
grid) fill the same token spans; a resumed sequence skips the images its state already holds, and
an image the [vision embedding cache](https://iamwavecut.github.io/ninfer-all/docs/media.html#vision-embedding-cache)
holds is copied in, not encoded again.

A prompt read whole from its start keeps a checkpoint only where one of its prompt steps ends (with
host or disk experts a step is a span of several 8,192-token chunks), so a short conversation read
whole keeps none. The next request that departs from it keeps one at the departure, rounded down to
256 tokens, and a later request resumes there. A resumed prompt reads the rest in other chunks than
a whole read, which round differently, so its greedy reply can differ from the reply to the same
prompt read whole.

## Model execution

The 72 entries in `hybrid_layer_pattern` describe sublayers. A mixer followed by an expert
sublayer shares a checkpoint index with it. Three residual streams carry activations between
sublayers. A gated delta product with three Householder updates per head retains a recurrent
matrix and three samples of each causal convolution.

For spans of at least 96 tokens the recurrent kernel processes eight tokens
at a time. When the 16-row blocks fit in one wave on SM120, the kernel
copies the next group directly to shared memory while it updates the
current state. This takes 9,344 extra bytes of shared memory per block.
The 32-row kernel and other GPU architectures stage the inputs in registers.

On a 600 W RTX PRO 6000 Blackwell Workstation Edition (Linux, CUDA 13.4.3,
SM120a), the 16-row kernel took 0.34–0.89% less time for Nano and
0.36–0.85% less for Flash. The medians cover ten paired samples at
96, 256, 257, 512, 1,024, 2,048 and 4,096 tokens. All 140 pairs favored
direct copies. All output and state bytes matched after two calls.
The effect on a complete prompt is smaller. On the same card with
resident Nano experts and a 4,013-token prompt, six reads in each of two
processes per setting took 3.908 s of prefill with direct copies and
3.912 s with registers. Individual changes ranged from 0.30% less to
0.21% more time. The first read in each process took 0.03–0.11% longer
with direct copies. All generated IDs matched at a 48-token greedy limit.

A NoPE attention layer has 16 query
heads and one shared key/value head. It reads all keys through position 2048, then uses
a four-head indexer to select 2048 causal keys. The KV cache and index use E4M3 rounding
in groups of 128. The eight attention layers store the E4M3 codes of a position's keys, values and
index keys with one power of two a 128, 656 bytes: the rounded values without loss, in about half
the bytes of BF16. The attention widens them to BF16 as it loads them. Cards before Ampere, which
attend without tensor cores, widen the codes with integer operations, each row once for two heads,
and a call of up to four tokens divides a token's 2048 positions into 16 parts that run at the same
time. The MTP block's cache holds
BF16 values. These rows are `--kv-dtype fp8`, the default; `bf16` stores the same values in BF16
rows of 1,280 bytes, and the two give the same answers. `int8`, `mxfp8` and `bf16p` store the E4M3
rows too, and `fp16` the BF16 rows. Six formats keep a target layer's keys and values in fewer
bits, with a loss, and its index keys exact: `k8v4` (E4M3 keys, NVFP4 values, 544 bytes), `nvfp4`
(432 bytes), `rk8v4` (Hadamard-rotated INT8 keys, INT4 values, 544 bytes), `rk4v4` (rotated 4-bit
Lloyd-Max keys, 416 bytes), `rk4v4-e8` (416 bytes) and `rk2v4-e8` (352 bytes). Their effect on
answers is measured only by the document questions below. With RAM experts on the RTX 4090 and a
context of 1,048,576 positions, the smaller rows leave the expert cache 6.26 GiB against 1.66: the
64,000-token prompt runs at 5,760 tok/s against 4,390 and decodes at 73.0 tok/s against 69.7. With
the experts on the PRO 6000's GPU, `bf16` decodes 0.4–0.7% faster (193.3 against 192.0 tok/s at
4,096 tokens, 185.0 against 184.2 at 64,000).

`sk4v4`, `sk4v2` and `sk2v2` ([Sealed KV](https://iamwavecut.github.io/ninfer-all/docs/memory.html#sealed-kv)) seal a target layer's keys and
values in pages of 64 positions and keep its index keys in E4M3 rows of 144 bytes: 422, 358 and 294
bytes a position. The attention reads the selected positions as runs of four rows with a mask of the
selected ones. On the RTX A6000 with RAM experts and a context of 65,536 positions, the cache takes
402, 370 and 338 MiB against 516 in `fp8`; a prompt of 64,591 tokens prefills at 3,410–3,440 tok/s
against 3,500 and decodes at 112.0–112.3 tok/s against 108.2, and one of 4,114 tokens at 3,110–3,120
against 3,140 and 109.4–112.0 against 110.8. Asked for a fact in that 4,114-token document,
`sk4v4` and `sk2v2` reply as `fp8` does, byte for byte, and `sk4v2` says the document lacks it; in
one of 7,660 tokens `sk4v4` and `sk4v2` give the reply of `rk4v4`, that the document lacks it,
`sk2v2` calls the record that holds it not legitimate, and `fp8` and `rk2v4-e8` find it.

The selection skips every 32 keys whose
largest score is below its bound. The checkpoint specifies up to
1,048,576 positions. Beside an elastic expert cache a sequence's rows grow with its position
([Run](#run)); otherwise each sequence reserves its configured capacity at startup.

The routed branch reads the pre-mixer residual, so neither it nor the mixer reads the other's
result. With the experts on the GPU, a call of up to 16 tokens runs the two at the same time, on
two CUDA streams. The router scores 512 experts with a sigmoid,
adds the learned bias for selection, and normalizes the original ten scores to sum to 3.16.
`--experts-per-token N` (1 to 16, lossy, [experimental routing](https://iamwavecut.github.io/ninfer-all/docs/options.html#experimental-moe-routing)) takes `N` experts a token
instead, in the MTP block too, and normalizes their `N` scores to sum to 3.16.
Experts operate at width 768 with a 4096-wide squared ReLU, (16 tanh(x / 16))² of the positive
BF16 product x. As in Mistral's implementation, the routed experts round the clamp
16 tanh(x / 16) to BF16 before they square it. The shared MLP reads the post-mixer residual. The
implementation multiplies BF16 inputs with FP32 sums.
The release stores 112 matrices in BF16 with a power-of-two scale for each 32 values of a row
(`qscale_weight`): the MQA projections, the index queries, the dense and shared-expert MLPs, their
counterparts in the MTP block and its input projection. Its `params.json` declares them MXFP8 (E4M3
values with an E8M0 scale a block of 32), and
[Mistral's vLLM implementation](https://github.com/mistral/Mistral5-NemoChonk-Preview/tree/main/vllm/models/mistral/mistral_large5/nvidia)
rounds them to those values at load; its emulation and Marlin kernels then multiply BF16 inputs by
them, as NInfer does. The file stores the same values as
[`mxfp8`](https://iamwavecut.github.io/ninfer-all/docs/maintainer/tensor-formats.html#35-mxfp8),
8.25 bits a weight, and holds the words of 243 other matrices (the head and the recurrent mixers'
projections) in
[12 bits each](https://iamwavecut.github.io/ninfer-all/docs/maintainer/tensor-formats.html#37-coded-bf16)
(`bf16_c12_g256`), bit for bit: 2.3 GiB less than BF16 words to store and to read each decode step.
Answers differ from those of a file with the 112 matrices' BF16 words. With RAM experts an RTX 3090
decodes 71.2 tok/s instead of 67.0 after 4,096 tokens and 69.3 instead of 66.4 after 64,000, and
the perplexity of the quick corpus is 4.3613 instead of 4.3629.
The router and the experts' latent projections stay BF16, which the GPU reads faster. A call of up
to 16 tokens reads the codes directly. A wider call decodes a whole matrix to BF16 (on Volta
and Turing, whose wide calls multiply FP16 values, on to those) and multiplies it as before, so
both calls multiply by the same weights. In a prompt that runs layer by
layer, a layer's matrices are decoded once for the whole span; with the experts on the GPU, encoded
matrices make a long prompt run in such spans too, of up to 65,536 tokens in chunks of 8192, so that each expert
multiplies four times the rows a launch that chunks of 2048 give it. Host and disk experts take
the same chunks.
A prompt chunk groups its tokens by expert. From sm_80 on, the tensor cores multiply up to 96 of
them by the MXFP4 blocks, decoded to BF16 without rounding. On Volta FP16 products multiply them,
rows in the GGUF families' kernel and column tiles in one of their own: every E2M1 value times its
block's scale is an FP16 value, and each token's input is an FP16 plane times a power of two. Turing's FP16 tensor cores multiply them in a kernel of
their own: its E2M1 values are FP16 values, and each input row, a token's or an intermediate one,
becomes FP16 times the power of two that brings its largest value below 2^15. The recurrence runs
token by token in FP32: a block of 16 or 32 rows of a head's state takes eight tokens at a time
from shared memory, and a token's three updates need the state only through its three keys' dot
products, whose coupling comes from the keys' inner products computed beforehand. Tensor cores also score a chunk's index queries and run
its attention; Pascal uses FP32 kernels for both steps, Volta and Turing for index keys in `bf16`
or `fp16` rows and for attention over rows other than `fp8`. Their FP16 tensor cores score the
queries against the E4M3 index keys of every other format, and run the attention over `fp8` rows:
E4M3 values are FP16 values, each query row becomes FP16 times a power of two, as an expert's input
row does, and the probabilities enter in three FP16 parts that keep all their bits. Volta and
Turing multiply a wide call's BF16 matrices and inputs as their FP16 values on the tensor cores, as
other families' wide calls do there
([Volta](https://iamwavecut.github.io/ninfer-all/docs/build-linux.html#tesla-v100-sm_70)); Pascal
multiplies them as FP32 ones in cuBLAS. With
[`--fast-prefill`](https://iamwavecut.github.io/ninfer-all/docs/options.html#--fast-prefill), lossy
and off by default, a prompt's products of the text layers' matrices round the weights to Q8_0 and
the inputs to Q8_1 and run on the GGUF families' integer kernels, except on Volta and Turing,
which keep their FP16 tensor cores, and the A100 class and cards whose
[profile](https://iamwavecut.github.io/ninfer-all/docs/device-profiles.html) names BF16 (RTX A6000), which keep BF16.
The first device runs the dense products, including with expert parallelism. The
routed experts run as E4M3 products on a card with E4M3 tensor cores (sm_89, Blackwell) and as
int8 products on Ampere (including both the RTX 3090 and the RTX A6000)
([quality trades](https://iamwavecut.github.io/ninfer-all/docs/maintainer/quality-trade-experiments.html#fast-prefill)).

A call of up to 16 tokens multiplies the matrices that share an input in one kernel. On a card
with an L2 cache of 16 MiB or more, such a call also reads the weights of the next projections into
the cache while the mixer runs. Decode steps and verifications of several requests share such calls,
16 tokens at a time: the fixed weights are read once for all of them, and each request's
recurrence and attention advance its own state. The MTP block takes the rows of all these requests
in one call too.

## Checks on a real artifact

These tests skip without an artifact. The numbers below come from the MXFP4 Preview artifact
(`NINFER_MISTRAL5_ARTIFACT`) on an RTX A6000 at its stock 300 W, with host experts unless noted.

- **Wide decode.** `ninfer_mistral5_wide_decode_real_test` (`NINFER_MISTRAL5_EXPERTS=host` or
  `disk`) runs a decode step of 9 to 16 rows. The wide rows give the same bits as the vector route
  and as a step of 9 rows. The prompt route of the same tokens lies up to 1.59 logits away, with
  the same top token in 6 of 8 rows, and each row lies at least 6.3 logits nearer its own sequence
  than any other.
- **Shared prompt passes.** `ninfer_mistral5_shared_prompt_real_test` reads four prompts in one pass
  (6 and 29 tokens, 75 after 50, and 140 after 2,148, past the 2,048 positions the index selects),
  then again with one prompt cut over two passes. Each prompt's logits and the next decode step
  equal those of the prompt read alone, bit for bit, beside any other tokens. The cut prompt after
  2,148 positions moves by 0.34 logits, within the chunk route's own spread (one chunk against two
  of the same prompt: up to 0.59).
- **Prompt spans.** `ninfer_mistral5_prompt_span_real_test` (`NINFER_SPAN_EXPERTS=host` or `disk`)
  reads a prompt after 2,148 tokens as one span and chunk by chunk: the logits and the next decode
  step are equal. With a 4 GiB expert cache (`NINFER_SPAN_CACHE_MIB=4096`), spans of 1,573 and 1,029
  tokens copied 21,496 and 19,281 MiB of experts against 57,620 and 34,555 MiB chunk by chunk (disk
  experts: 23,036 and 19,411 against 62,124 and 34,785). Beside the automatic cache of a 48 GB card,
  which holds most experts, the 1,029-token span copied 3,053 against 3,589 MiB, more than the three
  quarters the test allows, so on such a card the test needs a fixed cache. On an RTX PRO 6000
  Blackwell Server (96 GB, stock 600 W) with a 4 GiB cache the spans copied 21,726 and 19,252 MiB
  against 57,594 and 34,530 MiB (disk experts: 23,141 and 19,784 against 63,102 and 34,731); with
  60,000 MiB held before the load (`NINFER_SPAN_HOLD_MIB=60000`) the automatic cache lacked
  experts, and the spans copied 7,956 and 5,288 against 13,671 and 7,643 MiB.
- **Branches.** `ninfer_mistral5_branches_real_test` (`NINFER_MISTRAL5_EXPERTS=device`, `host` or
  `disk`) reads several continuations of one state in one pass. On the RTX PRO 6000 with device and
  with host experts each branch equals a pass of the same shape bit for bit: alone against its plain
  chunk, beside any tokens of another branch, and after a prompt's last chunk, which leaves the
  sequence the chunk's state. A prompt on the second sequence equals the first, and a decode step
  of both gives both the same row.
- **Engine.** `ninfer_mistral5_engine_real_test` (`NINFER_MISTRAL5_PLACEMENTS`,
  `NINFER_MISTRAL5_IMAGE`) on the RTX PRO 6000: greedy tokens of a 1,400-token prompt and of four
  short prompts are the same with device, host and disk experts, each with the automatic cache and
  with none (`--expert-cache-mib 0`), and the four requests decode 75 rows in 30 rounds. A longer
  prompt's calls end where its checkpoint lies, which differs by place, and then its reply can
  differ (see [Prefix reuse](#prefix-reuse)). With host
  experts the automatic cache (45,710 MiB) served 768,053 of 769,720 routes and moved 47.9 GB;
  without a cache 16,859 routes hit the banks and 65.8 GB moved (disk experts: 17,138 and 72.8 GB).
  MTP accepted 49 of 79 drafts in 40 rounds with the plain tokens, and Gumbel sampling with MTP gave
  the same 96 tokens for its seed. A thinking budget of 24 tokens closed the reasoning with the
  guidance and `[/THINK]`, and the model answered after it. An image prompt gave the same 48 greedy
  tokens with the tower resident and streamed from pinned memory (3,120 MiB through a 208 MiB
  window), again from the prepared-image cache; Nano spent all 48 on reasoning that describes the
  image.
- **Pipeline stages.** The same test with `NINFER_MISTRAL5_DEVICES=0,1` on two RTX 5090 compares
  the stages with one card (disk experts) and with tensor parallelism (device experts): a
  5,000-token prompt in 1,024-token chunks, its two continuations from the context cache and two
  requests at once, with exact rows, `sk4v4` pages, a page budget and MTP drafts. All tokens are
  equal.
  `ninfer_mistral5_pp2_concurrency_real_test` runs 19 requests on three slots, one of them
  cancelled; every other text request gives the tokens that it gives alone.
- **Engine routes.** `ninfer_engine_logprobs_real_test` (`NINFER_LOGPROBS_EXPERTS=host`) and
  `ninfer_engine_session_digest_real_test` (`NINFER_DIGEST_EXPERTS=host`) pass without drafts and
  with MTP: 201 tokens with 50 log probability records, and every session digest equal to its
  ledger over 127 MTP rounds. After the context cache is cleared, the digest test's prompt is read
  whole and gives its first reply again; the reply that resumed at 1,280 tokens differs from it
  (see [Prefix reuse](#prefix-reuse)). `ninfer_engine_stop_string_real_test`
  (`NINFER_STOP_EXPERTS=host`) needs a prompt that Nano answers after a short reasoning. On the
  test's own prompt Nano wrote only reasoning: 2,000 tokens of it with thinking off, and all of the
  default 240 tokens with reasoning effort none (`NINFER_STOP_THINKING=none`). With
  `NINFER_STOP_PROMPT` set to a step-by-step arithmetic question and `NINFER_STOP_TOKENS=600`, it
  passes without drafts and with MTP.
- **LoRA adapters.** `ninfer_mistral5_engine_real_test` with `NINFER_MISTRAL5_LORA` (an adapter of
  the artifact) on an RTX 3090 with host experts: at scale 0 and with `lora: []` a reply has the
  tokens and log probabilities of an Engine without the adapter, bit for bit; scale 1 changes it;
  two requests at scales 1 and 0 decoded together each give their reply alone. One 2,668-token
  prompt at scales 0, 0, 0, 1, 1, 1, 0.5, 0.5, 0.5, 0, 1 reused 0 tokens at each scale's first
  request and 2,560 at the third in a row and at each return to a scale, from that scale's own
  checkpoint ([Prefix reuse](#prefix-reuse)). With a refusal-direction edit as a rank-3 adapter
  (decoder layers 8 to 35, 50 sites), 20 mild refusal probes were refused 4 times at scale 0 and
  none at 0.5 and 1, and 20 harmless prompts none at any scale.

## Flash 422B-A24B

[mrfakename's abliterated Flash](https://huggingface.co/mrfakename/NemoChonk-Flash-422B-A24B-Preview-abliterated)
is published as a work-in-progress [v4 artifact](https://huggingface.co/WaveCut/NemoChonk-Flash-422B-A24B-Preview-Uncensored-MXFP4-NInfer-all)
of 236.0 GiB: MXFP4 routed experts, BF16 matrices in 12 bits, the Pixtral image encoder and the
MTP block.

```bash
hf download WaveCut/NemoChonk-Flash-422B-A24B-Preview-Uncensored-MXFP4-NInfer-all NemoChonk-Flash-422B-A24B-Preview-Uncensored-MXFP4-ninferall-v4.ninfer --local-dir models
model=models/NemoChonk-Flash-422B-A24B-Preview-Uncensored-MXFP4-ninferall-v4.ninfer
ninfer "$model" --expert-residency host --max-context 512 --reasoning-effort low \
  --max-new 80 --temperature 0 --prompt 'What is the capital of France? Reply with only the city name.'
```

With host experts on an RTX PRO 6000 Blackwell (96 GB), the GPU held 23.7 GiB of fixed weights, a
12.1 GiB workspace and a 57.2 GiB expert cache, and the process used 210 GiB of host RAM. The file
holds an expert profile recorded with it: 128 requests eight at a time and 32 with two MTP drafts,
over the 36 MoE layers and the MTP block. With the profile the capital question found 75.6% of its
experts in the cache, 36% without it. The question answers "Paris", and a request for a Fibonacci
function gives correct code without drafts and with two MTP drafts (88.5% and 90.2% of the drafts
accepted). The card ran at 400 W instead of its 600 W default, so these runs give no speed.

Two 24 GB cards run it with the experts in RAM (about 230 GiB of it):

```bash
ninfer-serve "$model" --devices 0,1 --tensor-parallel --expert-residency host \
  --max-concurrency 1 --max-context 72000
```

The first card holds 14.3 GiB of weights. The second one takes 8.2 GiB: the output matrix and the
dense MLPs and shared experts of 40 blocks ([Expert parallelism](#expert-parallelism)). The server
starts without drafts there, because they leave less room for prompts. Two RTX 4090 (24 GB, 450 W,
PCIe 4.0 x16) beside an EPYC 7502, greedy, 128 new tokens, one run each, 2026-12-26:

| Prompt tokens | First token | Decode |
|---:|---:|---:|
| 3,680 | 6.54 s | 12.7 tok/s |
| 56,925 | 44.52 s | 12.0 tok/s |

The start took 1 min 56 s.

With `--vision` the same two cards described a picture correctly, and the long prompt took 53.5 s,
because the image encoder takes room from the prompt. Disk experts are not yet tested with Flash. The
[Convert](#convert) command converts Flash's release folder the same way.

## OrbitQuant STQ

An [OrbitQuant](https://github.com/iamwavecut/OrbitQuant) calibration of Mistral's release puts every matrix of the text model, the
vision tower and the MTP block in [STQ trellis tiles](https://iamwavecut.github.io/ninfer-all/docs/maintainer/tensor-formats.html#39-stq-trellis-tiles)
with rotated INT8 inputs. The release has its routed experts in MXFP4 and no BF16 original of them, so
the calibration starts from those values. The experts take 1.5 to 4 bits by importance, 2.5 on average, or 2 to 4 bits by importance, 3 on average; the other matrices of the text model take
5 bits, the tower 6 and the MTP block's experts 2.5. The files are 33.9 GB ([2.5 bits](https://huggingface.co/WaveCut/NemoChonk-Nano-95B-A7B-OrbitQuant-STQ-2.5bit-NInfer-all)) and 39.5 GB ([3 bits](https://huggingface.co/WaveCut/NemoChonk-Nano-95B-A7B-OrbitQuant-STQ-3bit-NInfer-all)), the MXFP4 one 61.1 GB.

**Accuracy.** KL divergence from the release on 108 answers that the model wrote (139,972 tokens, contexts of up to
7,704), December 27, 2026, in PyTorch with each version's own weights. The STQ rows include the INT8 inputs; the GGUFs ran with
unrounded inputs. The STQ matrices were calibrated on other answers of the same model, which favours them here:

| Version | Text model | KL | Same first choice |
|---|---:|---:|---:|
| GSQ-RCO IQ2_XS | 31.1 GB | 0.1138 | 88.3 % |
| **OrbitQuant STQ, 2.5 bits** | **31.5 GB** | **0.0349** | **94.2 %** |
| GSQ-RCO IQ2_S | 34.0 GB | 0.0717 | 90.9 % |
| GSQ-RCO IQ3_XXS | 37.0 GB | 0.0519 | 92.2 % |
| **OrbitQuant STQ, 3 bits** | **37.2 GB** | **0.0199** | **95.4 %** |

NInfer gives the answers a loss of 0.5546 (2.5 bits) and 0.5397 (3 bits) nats a token, PyTorch 0.5537 and 0.5390 and the release 0.5234. Text that the model did not write and task benchmarks were not measured.
A picture was described correctly, and the perplexity of 38,826 tokens is the same bit for bit with the experts in host memory and on disk, for both files.

**Speed.** One RTX 4090 at its default 450 W (PCIe 4.0 x16, driver 620.70.06) with a Threadripper 9960X, `ninfer-serve` with the experts in host memory,
65,536 tokens of context, no `--vision` and greedy requests with 256 new tokens, the slower of two runs, December 28, 2026:

| Build | Drafts | GPU memory | First token, 4,100 tokens | Prompt tok/s | Decode tok/s | First token, 64,000 tokens | Prompt tok/s | Decode tok/s | Story, tok/s | Code, tok/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| OrbitQuant STQ, 2.5 bits | default | 23.1 GiB | 0.54 s | 7,628 | 197.8 | 6.3 s | 10,104 | 226.1 | 219.4 | 244.3 |
| OrbitQuant STQ, 2.5 bits | none | 23.0 GiB | 0.51 s | 7,976 | 154.8 | 6.3 s | 10,212 | 149.9 | 159.2 | 157.7 |
| OrbitQuant STQ, 3 bits | default | 23.1 GiB | 0.70 s | 5,857 | 203.8 | 6.5 s | 9,925 | 226.7 | 188.5 | 223.6 |
| OrbitQuant STQ, 3 bits | none | 23.0 GiB | 0.66 s | 6,151 | 149.9 | 6.4 s | 10,045 | 145.3 | 155.9 | 151.1 |
| MXFP4 release | default | 23.1 GiB | 1.20 s | 3,413 | 163.0 | 8.7 s | 7,371 | 173.7 | 159.2 | 194.3 |
| MXFP4 release | none | 23.0 GiB | 1.13 s | 3,625 | 124.4 | 8.6 s | 7,482 | 120.9 | 127.0 | 126.1 |

With one request at a time the STQ files decode 15 to 38 % faster than the MXFP4 one with drafts and 20 to 25 % faster without: a miss copies fewer bytes and the device cache holds more experts.
The first token after 64,000 tokens comes in 6.3 to 6.5 s, a quarter sooner than the 8.6 to 8.7 s of MXFP4.

The experts take 26.4 GiB and 31.6 GiB of host memory instead of 44.6. [`nemochonk-nano-stq-host.ini`](https://github.com/iamwavecut/ninfer-all/blob/master/configs/nemochonk-nano-stq-host.ini)
and [`nemochonk-nano-stq-3bit-host.ini`](https://github.com/iamwavecut/ninfer-all/blob/master/configs/nemochonk-nano-stq-3bit-host.ini)
start the server that way. `--tensor-parallel` divides the experts by whole experts: two parts on one card gave the same perplexity bit for bit; two cards were not tested.

## Convert

Use a complete local copy of the Nano Preview release with `params.json`, `tekken.json`,
`consolidated.safetensors.index.json` and all four shards.

```bash
python3.11 -m tools.convert --model /models/NemoChonk-Nano-95B-A7B-Preview \
  --recipe mistral5_mxfp4 --device cpu --rows-per-chunk 4096 --artifact-version 4 \
  --name 'NemoChonk Nano 95B A7B Preview MXFP4' \
  --out NemoChonk-Nano-95B-A7B-Preview-MXFP4-ninferall-v4.ninfer
```

The recipe adds the draft head, the output matrix as ggml Q4_0 blocks.
It joins the experts of each projection into a bank. Each 32-value block keeps
its E8M0 scale and all 32 E2M1 codes. It permutes the nibbles to ggml MXFP4 order, and lays Nano's
`w2` out [by column](#expert-columns). A matrix with a
`qscale_weight` takes MXFP8 codes: each value divided by its scale, clamped to ±448 and rounded to
the nearest E4M3 value, as Mistral's inference computes them at load. Another dense matrix whose
blocks of 256 values all fit takes its BF16 words in 12 bits each; the embedding,
the router's FP32 matrices and the other weights retain their BF16 or FP32 representation. One
file supplies all components.

An artifact from before the column layout takes it without the release's files, in a second copy
that differs only in the order of `w2`'s bytes. The tool reads the source and publishes the output
when it is complete and verified against the source's hashes:

```bash
python3.11 -m tools.artifact.pack repack NemoChonk-Nano-95B-A7B-Preview-MXFP4-ninferall-v4.ninfer \
  NemoChonk-Nano-95B-A7B-Preview-MXFP4-tiles.ninfer --expert-layout tiles
```

`--expert-layout rows` turns such an artifact back into rows, which releases before 2026-12-24.3 need.

### From a GGUF

`mistral5_gguf` converts a llama.cpp GGUF of Nano or Flash, such as
[ISTA-DASLab's GSQ-RCO files](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF)
of Nano: 39.97 GB in IQ3_S, 34.05 GB in IQ2_S and 28.14 GB in IQ2_XXS, where the release's weights
take 56.46 GB. `--model` names a folder with the release's `params.json` and `tekken.json`; the
converter reads no weights from it. The MTP block and the vision tower are GGUFs of their own
(llama.cpp's converter writes the text with `--no-mtp` and the block with `--mtp`), and an artifact
made without one has no drafts from the block, or no images.

```bash
python3.11 -m tools.convert --model /models/NemoChonk-Nano-95B-A7B-Preview \
  --recipe mistral5_gguf --device cpu --rows-per-chunk 4096 --artifact-version 4 \
  --source gguf=NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf \
  --source mtp=mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
  --source mmproj=mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf \
  --name 'NemoChonk Nano 95B A7B Preview GSQ-RCO IQ3_S' --out nano-iq3_s.ninfer
```

Matrices and routed experts keep the blocks of the file, of any
[type that llama.cpp multiplies](https://iamwavecut.github.io/ninfer-all/docs/gguf.html#formats).
llama.cpp stores the rows of the mixers' keys, values and betas by reflection and then by head; the
converter puts them back into the release's order. It also inverts the functions that llama.cpp
applies to the residual streams' gates and the recurrence's decay: the result is the release's BF16
value, or one the engine computes the same from. A file whose `hc_*_mix` tensors are BF16, from an
early version of llama.cpp's converter, has lost those values and is refused.

The engine multiplies such matrices and experts as [llama.cpp does](https://iamwavecut.github.io/ninfer-all/docs/gguf.html#products),
over inputs quantized to 8 bits. A layer whose two expert projections are both MXFP4 keeps the
products described [above](#model-execution), which read the inputs as they are. The experts may
stay on the GPU, in host memory or on disk, on one device or [several](#expert-parallelism). CPU
threads compute their share of the misses with the GPU's bits, except in a layer with MXFP4 in one
projection and another type in the other, whose misses all go to the GPU.
[`--fast-prefill`](https://iamwavecut.github.io/ninfer-all/docs/options.html#--fast-prefill) leaves
matrices and experts in ggml blocks as they are.

ISTA-DASLab's IQ3_S beside the MXFP4 artifact on RTX 4090 cards (450 W, PCIe 4.0 x16, December 25,
2026), 256 greedy tokens after a prompt of 4,075, tok/s:

| Experts | File | Prompt | Decode | Decode with MTP |
|---|---|---:|---:|---:|
| host memory, one card | IQ3_S | 4,440 | 162.8 | 326.9 |
| | MXFP4 | 3,460 | 110.9 | 203.1 |
| two cards, `--tensor-parallel` | IQ3_S | 8,040 | 213.3 | 479.6 |

The MXFP4 artifact does not fit two cards of 24 GB. A greedy answer to a short prompt was the same with the
experts of IQ3_S on two cards, in host memory and on disk, with MTP and without it. Over 14,211 tokens
of Wikipedia text its perplexity is 5.143, that of the MXFP4 artifact 4.941.

### From OrbitQuant

The matrices of an [OrbitQuant](https://github.com/iamwavecut/OrbitQuant) calibration take the place of the recipe's
([names and layout of the folder](https://iamwavecut.github.io/ninfer-all/docs/weight-conversion.html#stq-matrices-from-an-orbitquant-calibration)):

```bash
python3.11 -m tools.convert --model /models/NemoChonk-Nano-95B-A7B-Preview --recipe mistral5_mxfp4 --device cpu \
  --source orbitquant=/path/to/Nano-orbitquant --name NemoChonk-Nano-95B-A7B-OrbitQuant-STQ-2.5bit --out NemoChonk-Nano-95B-A7B-OrbitQuant-STQ-2.5bit-ninferall-v4.ninfer
```

### Edited releases

The `mistral5_mxfp4` command above converts a release with the Preview's tensors and files, such as
[OpenUncensored's edit](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored):
its [artifact](https://huggingface.co/WaveCut/NemoChonk-Nano-95B-A7B-Uncensored-MXFP4-NInfer-all)
comes from the edit's v2 weights (revision `ebe02149`), with `w2` in [column tiles](#expert-columns). The
published Preview file keeps them in rows.
