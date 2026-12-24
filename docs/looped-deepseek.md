# Looped DeepSeek

Run repeated core blocks on DeepSeek-V4.1.

[Return to Looped Qwen3.8 and loop adapters](https://iamwavecut.github.io/ninfer-all/docs/looped-qwen.html)

## Looped DeepSeek-V4.1

A loop adapter runs blocks 24-35 of DeepSeek-V4.1-Flash's 40 again a token. NInfer runs one as the
`loop` component of a [DeepSeek-V4.1](https://iamwavecut.github.io/ninfer-all/docs/deepseek-v41.html)
artifact. Each published adapter is trained on one release of the model and comes as kforge's sushi
export (`sushi-dsv41-loop-v1`, MIT):

| Adapter | Trained on | Revision | Parameters | Its release runs |
|---|---|---|---:|---|
| Jason Titus's [Looped-DeepSeek-V4.1-Flash](https://huggingface.co/sliderforthewin/Looped-DeepSeek-V4.1-Flash) ([article](https://blog.tiltastech.com/projects/looped-deepseek-v41-recurrent-depth/)) | 1017 | `e506f361` | 31,481,856 | checkpoint `v41-000060` with two passes; with three and LoopCD 0.3 for long coding problems |
| 0xMagnus's [Looped-DeepSeek-V4.1-Flash-1214](https://huggingface.co/0xMagnus/Looped-DeepSeek-V4.1-Flash-1214) | 1214 | `6f869ec5` | 35,378,205 | three passes, LoopCD 0.3 and its [halting head](#the-halting-head) at 0.5 |
| Jason Titus's [Looped-DeepSeek-V4.1-Flash-1214](https://huggingface.co/sliderforthewin/Looped-DeepSeek-V4.1-Flash-1214) ([article](https://blog.tiltastech.com/projects/looped-deepseek-v41-1214-recurrent-depth/)) | 1214 | `ff3424b7` | 35,378,181 | two passes and LoopCD 0.3; three passes with its halting head at 0.5 as an option |

The first repository holds `v41-000060` at its root and, under `checkpoints/`, the ones it replaces:
`r5a-000300`, `r5a-000250`, `r5a-000225` and `r4bp-000200`. Its author advises against the `r5a`
ones, whose reasoning sometimes never ends on low-bit weights.

Both 1214 releases loop only while the model thinks and run one
pass after `</think>`; NInfer runs every token through the same passes unless
[`--loop-scope thinking`](#loops-inside-the-reasoning-only) is set. The transcription
follows the releases' vLLM plugins (`vllm_loop/dsv41_loop` and `vllm_loop_next/dsv41_loop`:
`plugin.py`, `math_ops.py` and `phase_gate.py`) and Sushi's looped decoder
([beamivalice/sushi#280](https://github.com/beamivalice/sushi/pull/280)).

### The DeepSeek-V4.1 adapter's mathematics

DeepSeek-V4.1 carries four hyper-connection streams of 5,120, and each sublayer collapses them
with the pre mix of the sublayer before it ([DeepSeek-V4.1](https://iamwavecut.github.io/ninfer-all/docs/deepseek-v41.html#what-runs)). With `T`
passes over the core blocks 24-35:

1. The prelude, blocks 0-23 with the Engram at blocks 1 and 14 and the compressed caches that
   block 20 writes last, gives the anchor streams `a` and the FFN pre mix of block 23. Pass 0 runs
   the core unchanged and leaves `m_0`.
2. Pass `p = 1 .. T-1` starts from
   `a + tanh(g_s) (n(m_{p-1}) rms(a) / rms(n(m_{p-1})) - a) + g_m B (A [n(m_{p-1}); n(a)])` per
   stream: `n(x) = x / rms(x)` and `rms` over the stream's 5,120 values (epsilon 1e-6), `A` (10,240
   by 128) and `B` (128 by 5,120) one projection every stream shares, `g_s` and `g_m` a row of
   5,120 per stream; entry `p` of the two trained ones (`min(p, 2)`). 0xMagnus's adapter adds to
   `g_s` and `g_m` one value per stream for the passes left after `p`: its rows are (entry 1, none
   left), (1, one left) and (2, none left), so entry 1 runs with other gates at `T = 2` than at
   `T = 3`. The pass's first block collapses the streams with the anchor's pre mix. Inside each core
   block low-rank updates (rank 16 in the 1017 adapters, 24 in the 1214 adapters, the factor 2) add
   to the attention's query latent and key/value projections before their norms, the query
   projection before its rotation, each of the eight groups of the grouped output projection (the
   1017 adapters only), the output projection, and the shared expert's gate, up and down
   projections. The routed experts and the router take no update. Each pass's window attention reads
   its own pass's latents, and blocks 24, 28 and 32 select the compressed positions from their own
   pass's queries. The pass leaves `m_p`.
3. LoopCD-Hidden before the coda: `h = m + omega (m - m_ref)`, RMS-matched to `m` per stream,
   `m_ref` the pass before the last (`prev`) or the first (`first`). The coda's first block
   collapses the streams with the last pass's pre mix.
4. The coda, blocks 36-39; with `T > 1` they add the same updates (their own), in `v41-000060` blocks
   36 and 37 only.

#### The halting head

The 1214 adapters have a head that stops a token's looping: after a core pass that is not the last,
`c = sum_s v_s m[s]` collapses the pass's four streams, and `sigmoid(w . n(c) + b)` is the
probability that another pass would not help the token. A token whose probability reaches the
threshold (`--loop-halt-threshold`, 0.5 in both) keeps the state it has: the coda reads that pass's
streams and pre mix, with LoopCD against the pass before it, whatever the later passes compute. A
token halted after the first pass takes neither LoopCD nor the coda's updates, so its coda is the
base model's. 0xMagnus's head runs from the first pass on, with `v` the softmax of its four stream
weights; Jason Titus's from the second, with the weights as they are. Every pass runs for every
token by default, as the releases' CUDA graphs run them, so the threshold changes the answers and
not the speed. A threshold of 0 turns the head off. With `--loop-passes` at the head's first pass or
below, the head has no token to halt.

`--loop-early-exit on` lets a decode or verification step skip the passes left once each of its
tokens has halted, as the releases' eager mode does. The skipped passes' window attention keeps the
last run pass's latents of those tokens, so a later token that takes a skipped pass reads other
latents than without the option and the answers change. A step leaves only when all its tokens have
halted, so an answer also depends on the drafts and on the requests that decode in the same steps.
The option is off by default ([speed and cost](#the-1214-adapters)). Prompts run every pass, so
perplexity is the same with it. A drafter that reads a core block's last pass refuses it; DSpark's
blocks 37-39 do not.

#### Loops inside the reasoning only

`--loop-scope thinking` runs the adapter's passes on the reasoning and one pass on the rest of what
the model generates, as both 1214 releases do. The last marker a sequence has read decides:
`<think>` starts the passes, and `</think>`, `<｜User｜>` or the end of a turn stops them, that token
included. The final answer and its tool calls then decode at about the base model's speed
([measurements](#the-1214-adapters)). A token of one pass runs as in the base model: no LoopCD, no
low-rank updates in the core or the coda, no halting head. Its window latents of the first pass also
fill the later passes' rings, so a reasoning that opens again finds every position there.

Prompts run every pass, as in the releases. So does the guidance that a reached thinking budget
writes, up to and including its `</think>`. A request with thinking off generates every token in one
pass, after a prompt of every pass. The answers of earlier turns take one pass while the context
cache serves them as they were generated, and every pass where a prompt computes them again, so the
next turn's logits can depend on what the cache holds; the releases share this.

A step whose every token takes one pass runs 40 block visits. A step that holds both kinds, from
several requests or from drafts across `</think>`, runs every pass and keeps the first one's state
for the tokens outside the reasoning, so a request's tokens do not depend on the requests beside it
or on its drafts. The option's CUDA graphs take device memory that the expert cache gives up: 88 MiB
with one request and three lookup drafts, 488 MiB with eight requests. A draft that would open a
reasoning after tokens of one pass waits for the next round. The context cache keeps the states of
the two scopes apart. Perplexity and scoring run every pass on every token and ignore the option. It
works with the 1017 adapters too, whose release loops on every token. The other looped families
refuse it: their core layers keep recurrent states and keys and values in every pass, their
adapters' releases loop on every token, and nothing defines what a skipped pass would keep.

#### Precision and memory

`T = 1` is the base model. A token runs 40 + 12 (T - 1) visits, 52 at `T = 2`, each core visit with
window latents of its own: 12 window rings more a sequence for each pass past the first (a ring
holds 256 positions), and the compressed caches stay as many as without the adapter. Every visit of
a block reads that block's experts through the same tables: host and disk experts, the expert cache,
its profile, the CPU share and expert parallelism serve the passes as they serve the base model, and
the cache counts each visit's routes toward its stored block. The adapter's matrices stay FP32, as
does the halting head, whose BF16 values are kept exactly. The updates add their FP32 sums into the
projections' FP32 outputs where the model keeps them (the query latent and key/value, the grouped
output, the output, the shared expert), and into the BF16 queries with one rounding; each reads its
projection's own input before a guard of the GGUF products scales it, and the grouped output's
updates read it as the products do, rounded to FP8 as the release's model rounds it (the vLLM plugin
feeds them the unrounded output). The release computes the entry, LoopCD and the halting head in
FP32 and rounds the streams to BF16, where NInfer keeps its FP32 streams. An export's `lora_round`
names the BF16 rounding its trainer gave each updated projection, once after the sum (`trainer`) or
the projection and the update apart (`sushi`); the releases' vLLM plugins read neither, and NInfer
takes both the same way.

### The published DeepSeek-V4.1 overlays

[WaveCut/Looped-DeepSeek-V4.1-Flash-Adapter-NInfer-all](https://huggingface.co/WaveCut/Looped-DeepSeek-V4.1-Flash-Adapter-NInfer-all)
holds `v41-000060` as an overlay, `Looped-DeepSeek-V4.1-Flash-v41-000060-adapter-ninferall-v4.ninfer`
(126,009,344 bytes, 0.12 GiB), every tensor FP32 as published, for release `2026-12-17.1` or newer.
Its defaults are the release's for speed, agents and chat, two passes without LoopCD. For long coding
problems the release runs `--loop-passes 3 --loop-cd-omega 0.3`.

`--loop-adapter` attaches it to the published 1017 IQ1_M and Coder IQ2_XXS artifacts
([DeepSeek-V4.1](https://iamwavecut.github.io/ninfer-all/docs/deepseek-v41.html#running)); the overlay changes no routed expert, so the Coder's
pruned experts take it as well. The [measurements](#deepseek-v41-measurements) ran the IQ1_M
artifact.

[WaveCut/Looped-DeepSeek-V4.1-Flash-1214-Adapter-NInfer-all](https://huggingface.co/WaveCut/Looped-DeepSeek-V4.1-Flash-1214-Adapter-NInfer-all)
holds the two 1214 adapters, every tensor in FP32 (0.13 GiB each), for release `2026-12-22.4` or
newer:

| File | Adapter | Defaults |
|---|---|---|
| `Looped-DeepSeek-V4.1-Flash-1214-0xMagnus-adapter-ninfer-v3.ninfer` | 0xMagnus's | three passes, LoopCD 0.3, halting at 0.5 |
| `Looped-DeepSeek-V4.1-Flash-1214-adapter-ninfer-v3.ninfer` | Jason Titus's | two passes, LoopCD 0.3; its halting head works from three passes on |

They attach to the 1214 GSQ-RCO IQ2_XXS artifact, which the [measurements](#the-1214-adapters) ran,
and to the [1214 GSQ-RCO IQ1_M](https://iamwavecut.github.io/ninfer-all/docs/deepseek-v41.html#gsq-rco-iq1_m), on which
0xMagnus's wrote one short program with DSpark drafts; Jason Titus's was not tried there.

### Converting the DeepSeek-V4.1 adapter

The recipe `loop_adapter` reads the export's directory: `loop.json`, `entry.safetensors`, `core/`,
`coda/` and, where the export has them, `halt_head.safetensors` and `halt_head.json`, each file
checked against the digests `loop.json` records. `--model` names a
directory with DeepSeek-V4.1's `config.json`. The export records no run settings: the release's
README names them per checkpoint, and `--loop-passes`, `--loop-cd-omega` and `--loop-cd-ref` set the
overlay's defaults (two passes, no LoopCD, `prev` when not given):

```bash
hf download sliderforthewin/Looped-DeepSeek-V4.1-Flash --revision e506f361a331f1d5071f98f515e58f03b0cd2ee5 \
  --include 'loop.json' --include 'entry.safetensors' --include 'core/*' --include 'coda/*' \
  --include 'checkpoints/r5a-000300/*' --include 'checkpoints/r5a-000250/*' \
  --local-dir loop-dsv41
hf download deepseek-ai/DeepSeek-V4.1-Flash-1017 config.json --local-dir DeepSeek-V4.1-Flash-1017
python3 -m tools.convert --model DeepSeek-V4.1-Flash-1017 --recipe loop_adapter --components loop \
  --source loop=loop-dsv41 --device cpu --name Looped-DeepSeek-V4.1-Flash-v41-000060-adapter-ninferall-v4 \
  --out models/Looped-DeepSeek-V4.1-Flash-v41-000060-adapter-ninferall-v4.ninfer
```

A checkpoint under `checkpoints/` converts from its own directory; the measurements below ran
`r5a-000300` with the defaults and `r5a-000250` with `--loop-cd-omega 0.3`.

The 1214 adapters convert the same way, with the passes and LoopCD their releases run. The halting
head's threshold and first pass come from `halt_head.json`, or are 0.5 and the first pass as the
releases' loader takes them without the file:

```bash
hf download 0xMagnus/Looped-DeepSeek-V4.1-Flash-1214 --revision 6f869ec5cbde21527b6e0b90abc17cdbf73b33f1 \
  --include 'loop.json' --include 'entry.safetensors' --include 'halt_head.*' \
  --include 'core/*' --include 'coda/*' --local-dir loop-1214-magnus
hf download sliderforthewin/Looped-DeepSeek-V4.1-Flash-1214 --revision ff3424b7825e0ddbb5646e75cbdd5dd76516df62 \
  --include 'loop.json' --include 'entry.safetensors' --include 'halt_head.*' \
  --include 'core/*' --include 'coda/*' --local-dir loop-1214-titus
hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 config.json --local-dir DeepSeek-V4.1-Flash-1214
python3 -m tools.convert --model DeepSeek-V4.1-Flash-1214 --recipe loop_adapter --components loop \
  --source loop=loop-1214-magnus --loop-passes 3 --loop-cd-omega 0.3 --device cpu \
  --name Looped-DeepSeek-V4.1-Flash-1214-0xMagnus-adapter-ninfer-v3 \
  --out models/Looped-DeepSeek-V4.1-Flash-1214-0xMagnus-adapter-ninfer-v3.ninfer
python3 -m tools.convert --model DeepSeek-V4.1-Flash-1214 --recipe loop_adapter --components loop \
  --source loop=loop-1214-titus --loop-cd-omega 0.3 --device cpu \
  --name Looped-DeepSeek-V4.1-Flash-1214-adapter-ninfer-v3 \
  --out models/Looped-DeepSeek-V4.1-Flash-1214-adapter-ninfer-v3.ninfer
```

The converter refuses an export the engine cannot run: a control export (its adapters at one
pass), updates of the routed experts, a core that writes compressed caches or does not start at an
index source, a halting head of another form than the two above, and another stream or group
geometry.

### Running DeepSeek-V4.1 with the adapter

The options are those of
[running](https://iamwavecut.github.io/ninfer-all/docs/looped-qwen.html#running). An overlay's
LoopCD weight, 0 for `v41-000060`, applies from two passes on (`--loop-cd-omega auto`); a request with
thinking off runs without LoopCD, as Sushi's does:

```bash
M=WaveCut/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ1_M-NInfer-all
A=WaveCut/Looped-DeepSeek-V4.1-Flash-Adapter-NInfer-all:Looped-DeepSeek-V4.1-Flash-v41-000060-adapter-ninferall-v4.ninfer
hf download WaveCut/DeepSeek-V4.1-Flash-Engram-IQ4_NL-NInfer-all \
  DeepSeek-V4.1-Flash-Engram-IQ4_NL-ninfer-v3.ninfer --local-dir models
ninfer $M --ngram-table models/DeepSeek-V4.1-Flash-Engram-IQ4_NL-ninfer-v3.ninfer --expert-residency host \
  --loop-adapter $A \
  --prompt "Find the sum of all integer bases b > 9 for which 17_b is a divisor of 97_b."
```

A 1214 adapter attaches to a 1214 artifact the same way:

```bash
hf download WaveCut/DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL-NInfer-all \
  DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL-ninfer-v3.ninfer --local-dir models
ninfer-serve WaveCut/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-NInfer-all:DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-ninferall-v4.ninfer \
  --ngram-table models/DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL-ninfer-v3.ninfer --expert-residency host \
  --loop-adapter WaveCut/Looped-DeepSeek-V4.1-Flash-1214-Adapter-NInfer-all:Looped-DeepSeek-V4.1-Flash-1214-0xMagnus-adapter-ninfer-v3.ninfer
```

`--loop-passes 3` runs Jason Titus's with its halting head, and `--loop-halt-threshold 0` runs
either adapter's passes without the head.

Everything else the base model does runs with the loop: prompt chunks and spans, the prefill tail
(the decoder blocks' visits reach 12 (T - 1) windows further back: 3,938 rows at `T = 2` against
2,414), decode and verification of 1 to 64 requests, shared prompt passes, CUDA Graphs, the context
cache with its host and disk tiers, perplexity and causal scoring, images, the DSpark drafter (it
taps blocks 37-39 in the coda, after the passes), DSpine and context lookup, host and disk experts
with the CPU share and an `--expert-profile` recorded with or without the adapter, and expert
parallelism over several devices (the adapter on the first, with the
attention). DeepSeek-V4.1 has no pipeline stages.

### DeepSeek-V4.1 measurements

One RTX 4090 (450 W) on a host whose container may use 80 GiB of memory, December 2, 2026: the IQ1_M
artifact with the Engram table, BF16 KV, host experts with 56,092 MiB of them pinned and the other
53,156 MiB read from the artifact's files (`--expert-host-mib 57344`). Every prompt step and decode
call reads the experts it misses from disk, so the rates below are those of this host, not of the
card; the base model's rates with every expert pinned are in [DeepSeek-V4.1](https://iamwavecut.github.io/ninfer-all/docs/deepseek-results.html#measurements).
They ran `r5a-000300` and `r5a-000250`, whose tensors have the shapes of the published overlay's, with
updates in blocks 38 and 39 too; its own perplexity is [below](#the-published-1017-overlay).

**The real-artifact test** (`ninfer_deepseek_v41_loop_real_test`, `r5a-000300` and an overlay of zero
entry gates and up matrices) passed its 17 checks: one pass of the adapter and two and three passes of
the zero overlay give the base model's logits bit for bit; graphs and eager execution, a restored
snapshot and a verification's rows give the decode steps' logits bit for bit; the exact prefill
tail runs 3,938 of a 5,200-token prompt's rows and gives the full prompt's logits; a sequence with
LoopCD off gives the logits of the adapter without LoopCD; and through the Engine a prompt with
thinking off runs without LoopCD, alone and after a LoopCD state in the context cache, which it
does not resume from.

**Against an FP64 reference.** [`tools/reference/deepseek_v41_loop.py`](../tools/reference/deepseek_v41_loop.py)
transcribes the release's looped forward in FP64 over the GGUF's exactly decoded blocks and
`r5a-000300`'s FP32 tensors read from the release's export, with the release's FP8 and FP4
attention roundings and without the Engram table on both sides. Its 81 targets are the first 360
bytes of WikiText `00.txt` after the BOS; NInfer's per-token NLLs come from the Engine's causal
scoring (`Engine::score_tokens`). The IQ1 products, which take their activations as q8_1 blocks,
put NInfer's per-token NLL 0.126 nats from the reference on average at `T = 1` (mean 2.975718
against 2.966969, +0.29%), more than the loop's mean effect, so the comparison is of each change
token by token:

| Change | Reference, mean NLL change | NInfer | Per-token correlation |
|---|---:|---:|---:|
| `T = 2` against `T = 1` | -0.033914 | -0.024674 | 0.908 |
| `T = 3` against `T = 1` | -0.027482 | -0.028019 | 0.916 |
| LoopCD 0.3, `prev`, at `T = 2` | -0.002281 | +0.012441 | 0.276 |
| LoopCD 2, `prev`, at `T = 2` | +0.018258 | +0.015065 | 0.853 |
| LoopCD 2, `first`, at `T = 3` | +0.017702 | -0.022280 | 0.919 |
| LoopCD 2, `prev`, at `T = 3` | +0.020371 | -0.018257 | 0.353 |

The passes follow the reference token by token. LoopCD 0.3 moves a token's NLL by 0.05 nats (the
reference's standard deviation), below the IQ1 noise, so the check runs LoopCD at 2 as well. At
`T = 2` its mean change matches; at `T = 3` both references move NInfer's mean NLL 0.038-0.040 nats
below the reference's while the tokens follow it (correlation 0.919 against the first pass; 0.353
against the previous one, whose change is 2.6 times smaller in the reference). Whether the
extrapolation, which multiplies the last pass's deviation by three, accounts for that offset was
not established. The published overlay runs LoopCD and a third pass only when the options ask for them.

**Perplexity**, one 2,048-token window of WikiText `00.txt` (`--disjoint`, 2,047 scored tokens):

| Run | Mean NLL | Perplexity | Against the base |
|---|---:|---:|---:|
| Base model | 0.861846 | 2.3675 | |
| `r5a-000300`, `T = 1` | 0.861846 (identical) | 2.3675 | 0 |
| `r5a-000300`, `T = 2` | 0.824215 | 2.2801 | -4.37% |
| `r5a-000300`, `T = 2`, LoopCD 0.3 | 0.822785 | 2.2768 | -4.53% |
| `r5a-000300`, `T = 3` | 0.825329 | 2.2826 | -4.24% |
| `r5a-000250`, its defaults (`T = 2`, LoopCD 0.3) | 0.818460 | 2.2670 | -5.03% |

A third pass, which the adapter was not trained for (`T = 3` reuses the second entry), keeps most of
the second pass's gain. `r5a-000300` at `T = 2` with disk experts gives the host experts' NLL bit
for bit. Scoring took 142-157 s a run, bound by the expert reads.

**Decode**, 256 greedy tokens after a 33-token code prompt with thinking off (`ninfer`):

| Run | Decode tok/s | DSpark acceptance |
|---|---:|---|
| Base model | 5.3 | |
| Base model, DSpark | 5.6 | 76.4%, 3.94 tokens a round |
| `r5a-000300`, `T = 2` | 4.7 | |
| `r5a-000300`, `T = 2`, DSpark | 4.7 | 74.8%, 3.79 tokens a round |

DSpark's answers equal the answers without drafts byte for byte, for the base model and for the
loop. With the adapter at `T = 2` the device holds a 1,636 MiB workspace instead of 1,316 MiB, the
latent caches grow from 14 to 17 MiB at most, and the expert cache takes 6,236 MiB (876 slots)
instead of 6,694 MiB (940).

Not run with the adapter: answer quality (AIME and the like), the Coder IQ2_XXS artifact, a card
other than the RTX 4090, every expert pinned, expert parallelism over several devices, images,
DSpine, context lookup, and more than two sequences at once.

#### The published 1017 overlay

`v41-000060` on the IQ1_M artifact with the Engram table, BF16 KV and disk experts,
one RTX A5000 (230 W), December 24, 2026, release `2026-12-24.4`; the window of 2,048 WikiText tokens
above:

| Run | Mean NLL | Perplexity | Against the base |
|---|---:|---:|---:|
| Base model | 0.865269 | 2.3756 | |
| `T = 1` | 0.865269 (identical) | 2.3756 | 0 |
| `T = 2`, the default | 0.868991 | 2.3845 | +0.43% |
| `T = 3`, LoopCD 0.3 | 0.844579 | 2.3270 | -2.39% |
| `r5a-000300`, `T = 2` | 0.823209 | 2.2778 | -4.86% |

On this window the replaced `r5a-000300` scores better than `v41-000060`, whose two passes score a little
worse than the base model. Its author's advice for `v41-000060` rests on reasoning that ends, which a
window of perplexity does not show. The repository keeps the overlays of `r5a-000300` and `r5a-000250`.

A greedy answer of 256 tokens with DSpark drafts equals the answer without them byte for byte, and one
at `T = 1` the base model's. On 53 problems of LiveCodeBench v6, with the full-precision weights in
vLLM and up to 64K tokens an answer, the release reports 47 solved by the base model, 46 at two passes
and 48 at three with LoopCD 0.3; the mean answer with its reasoning takes 18,121, 14,350 and 14,014
tokens.

**Speed** on the Coder IQ2_XXS artifact with host experts, one RTX 5090 (600 W, PCIe 5.0 x16, 259 GB of
RAM, Linux, driver 620.70.06), December 24, 2026, release `2026-12-24.5`: one greedy request, 256 tokens
an answer, the default DSpark drafts and `--spec none`. The two long prompts are of 4,085 and 63,982
tokens; each row is one server.

| Passes | Drafts | Code, tok/s | Prose | 4K | 64K | First token, 4K | First token, 64K |
|---|---|---:|---:|---:|---:|---:|---:|
| No overlay, first and last run | default | 104.5, 103.4 | 81.4, 81.1 | 92.0, 92.2 | 93.1, 92.9 | 1.44 s | 15.0, 15.1 s |
| 1 | default | 98.2 | 78.0 | 91.1 | 92.5 | 1.44 s | 15.0 s |
| | none | 69.5 | 73.1 | 70.7 | 73.4 | 1.43 s | 15.0 s |
| 2 | default | 87.4 | 71.2 | 74.4 | 89.8 | 1.97 s | 17.1 s |
| | none | 56.9 | 58.5 | 54.2 | 57.3 | 1.96 s | 17.3 s |
| 3 | default | 81.6 | 63.6 | 67.0 | 67.7 | 2.42 s | 20.3 s |
| | none | 48.1 | 48.9 | 46.6 | 47.7 | 2.41 s | 20.4 s |

With drafts two passes keep 87% of the base model's speed and three 76% (geometric means over the four
prompts). One pass gives the base model's texts at 97% of its speed, and every answer is the same with
and without drafts.

Not run with this checkpoint: the comparison with the FP64 reference, the real-artifact test, and
answer quality on the quantized artifacts.

#### The 1214 adapters

One RTX 4090 (450 W, PCIe 4.0 x16, a 48 GB board), December 22, 2026: the 1214 artifact
([GSQ-RCO IQ2_XXS](https://iamwavecut.github.io/ninfer-all/docs/deepseek-v41.html#deepseek-v41-flash-1214))
with its Engram table and host experts.

**The real-artifact test** passed its 21 checks with both adapters: the checks of the 1017 adapter,
and that every token halted at the head's first pass gives a run of that many passes, that no token
halted gives three passes without the head, and that decode steps, a verification's rows, two
sequences and eager execution halt the same tokens. With `--loop-scope thinking` a row of one pass and
the rows beside it give the same bits alone, in one step, in a verification across `</think>` and
without CUDA graphs, with the early exit too, and a request of the Engine gives the same tokens alone
and beside another. `r5a-000300` passes its 16 checks on the 1214
artifact.

**Against the FP64 reference**, on the 81 targets above, with BF16 KV and without the Engram table on
both sides. The quantized products put the per-token NLL 0.216 nats from the reference on average at
`T = 1` (mean 3.016114 against 3.084147), so the comparison is again of each change token by token:

| Change against `T = 1` | Reference, mean NLL change | NInfer | Per-token correlation |
|---|---:|---:|---:|
| 0xMagnus, `T = 2`, LoopCD 0.3 | -0.005150 | +0.000268 | 0.651 |
| 0xMagnus, `T = 3`, LoopCD 0.3 | +0.017890 | +0.016388 | 0.683 |
| 0xMagnus, `T = 3`, LoopCD 0.3, halting at 0.5 | +0.018451 | +0.015221 | 0.677 |
| Jason Titus, `T = 2`, LoopCD 0.3 | +0.022272 | +0.046137 | 0.676 |
| Jason Titus, `T = 3`, LoopCD 0.3 | +0.024571 | +0.045788 | 0.756 |
| Jason Titus, `T = 3`, LoopCD 0.3, halting at 0.5 | +0.025399 | +0.032792 | 0.681 |

The correlations are lower than the 1017 adapter's (0.908-0.919), whose artifact's noise is 0.126
nats. The heads agree on where to halt: NInfer and the reference keep the same
number of passes for 79 of the 81 tokens with 0xMagnus's head and for 76 with Jason Titus's. The
effect of 0xMagnus's head on these tokens' NLL is below the noise, since the reference halts two of
the 81.

**Perplexity**, 20 disjoint 2,048-token windows of WikiText (40,940 scored tokens):

| Run | Mean NLL | Perplexity | Against the base |
|---|---:|---:|---:|
| Base model | 1.277426 | 3.5874 | |
| 0xMagnus, `T = 1` | 1.277426 (identical) | 3.5874 | 0 |
| 0xMagnus, `T = 2` | 1.290734 | 3.6355 | +1.34% |
| 0xMagnus, `T = 2`, LoopCD 0.3 | 1.291472 | 3.6381 | +1.41% |
| 0xMagnus, `T = 3`, LoopCD 0.3 | 1.290458 | 3.6345 | +1.31% |
| 0xMagnus, its defaults (`T = 3`, LoopCD 0.3, halting at 0.5) | 1.288608 | 3.6277 | +1.12% |
| Jason Titus, `T = 2` | 1.298639 | 3.6643 | +2.14% |
| Jason Titus, its defaults (`T = 2`, LoopCD 0.3) | 1.302523 | 3.6786 | +2.54% |
| Jason Titus, `T = 3`, LoopCD 0.3 | 1.306425 | 3.6929 | +2.94% |
| Jason Titus, `T = 3`, LoopCD 0.3, halting at 0.5 | 1.304383 | 3.6854 | +2.73% |
| `r5a-000300` (trained on 1017), `T = 2` | 1.232640 | 3.4303 | -4.38% |

Both 1214 adapters raise the perplexity of plain text, which their releases run with one pass: they
loop only inside `<think>`. Halting takes back 0.18-0.21% of it. On this text 0xMagnus's head halts
42.9% of the tokens after the first pass and 10.4% after the second, more of them as a window goes
on (23% of its first 81 positions after the first pass, 47% of its second half); Jason Titus's halts
73.9% after the second, against 74.6% on its author's validation set.

**Speed**, `ninfer-serve --expert-residency host --expert-cache-mib 6912 --max-context 70000 --spec
none`, every expert pinned, thinking on, one request at a time, 256 greedy tokens, one run a row:

| Run | Input tokens | Time to first token | Prompt | Decode | GPU memory |
|---|---:|---:|---:|---:|---:|
| Base model | 4,096 | 5.6 s | 727 tok/s | 28.7 tok/s | 23,978 MiB |
| Base model | 64,000 | 31.3 s | 2,050 tok/s | 27.8 tok/s | 23,978 MiB |
| 0xMagnus, its defaults (`T = 3`) | 4,096 | 8.9 s | 460 tok/s | 23.0 tok/s | 25,338 MiB |
| 0xMagnus, its defaults (`T = 3`) | 64,000 | 37.5 s | 1,709 tok/s | 20.3 tok/s | 25,338 MiB |
| Jason Titus, its defaults (`T = 2`) | 4,096 | 7.2 s | 568 tok/s | 27.4 tok/s | 26,686 MiB |
| Jason Titus, its defaults (`T = 2`) | 64,000 | 33.3 s | 1,923 tok/s | 24.4 tok/s | 26,686 MiB |
| Jason Titus, `T = 3`, halting at 0.5 | 4,096 | 7.7 s | 531 tok/s | 24.1 tok/s | 25,338 MiB |
| Jason Titus, `T = 3`, halting at 0.5 | 64,000 | 38.0 s | 1,688 tok/s | 22.5 tok/s | 25,338 MiB |

With the adapters the device holds larger workspaces beside the same expert cache, so these runs take
1.3-2.6 GiB more than the base model's and do not fit a 24 GB card: there the engine gives the expert
cache less, and the rates are lower. At `T = 3` with 4,096 tokens of context and prompt spans of
4,097 tokens the workspace takes 2,426 MiB instead of 1,465 MiB, and the latent caches 22 MiB instead
of 15 MiB. The halting head costs no measurable time: answers of 468-493 tokens after a 54-token
prompt decode at 25.9 tok/s with 0xMagnus's head and at 25.8 tok/s without it.

**`--loop-early-exit on`**, the same runs with three passes and halting at 0.5:

| Run | Input tokens | Decode, option off | Decode, option on |
|---|---:|---:|---:|
| 0xMagnus | 4,096 | 23.0 tok/s | 28.8 tok/s |
| 0xMagnus | 64,000 | 20.3 tok/s | 23.4 tok/s |
| Jason Titus | 4,096 | 24.1 tok/s | 26.2 tok/s |
| Jason Titus | 64,000 | 22.5 tok/s | 24.0 tok/s |

Its cost was measured on given tokens fed one decode step at a time: four WikiText windows, each a
512-token prompt and 1,024 steps. 85% of the steps left early with 0xMagnus's adapter and 76% with
Jason Titus's. The mean NLL over the 4,096 tokens moved from 0.693435 to 0.693526 (perplexity
+0.01%, standard error 0.13%) and from 0.710826 to 0.709020 (-0.18%, standard error 0.17%), a token's
own NLL by 0.028 and 0.032 nats on average. Greedy answers differ from those without the option. The
prompt rate does not gain. Not measured with the option: answer quality, batches of several requests
and drafters.

**`--loop-scope thinking`** on one L40S (350 W, PCIe 4.0 x16), December 22, 2026, with the options of
the speed table above and each adapter's defaults. With thinking off the whole answer lies outside the
reasoning; with thinking on the 256 tokens are a reasoning and the start of the answer. Decode, one
run a row:

| Run | Input tokens | Thinking off, `all` | Thinking off, `thinking` | Thinking on, `all` | Thinking on, `thinking` |
|---|---:|---:|---:|---:|---:|
| Base model | 4,096 | 28.6 tok/s | | 28.7 tok/s | |
| Base model | 64,000 | 26.8 tok/s | | 27.7 tok/s | |
| 0xMagnus (`T = 3`) | 4,096 | 20.5 tok/s | 27.2 tok/s | 21.5 tok/s | 23.5 tok/s |
| 0xMagnus (`T = 3`) | 64,000 | 19.1 tok/s | 29.0 tok/s | 20.5 tok/s | 21.6 tok/s |
| Jason Titus (`T = 2`) | 4,096 | 23.1 tok/s | 28.0 tok/s | 24.5 tok/s | 25.7 tok/s |
| Jason Titus (`T = 2`) | 64,000 | 22.2 tok/s | 26.9 tok/s | 22.1 tok/s | 23.5 tok/s |

The prompt rates do not change (557-1,878 tok/s with 0xMagnus's adapter, 673-2,132 with Jason
Titus's, 819-2,384 without one). The rows answer different texts, so a row's expert cache misses
differ too.

With the DSpark drafter (`--spec dspark --expert-cache-mib 4096`) two short questions with thinking
on, 362-759 tokens of reasoning and answer, decode at 37.1 and 31.7 tok/s without an adapter, at 27.6
and 27.8 tok/s with 0xMagnus's in every token and at 28.1 and 31.0 tok/s with `--loop-scope thinking`.

Quality on given tokens fed one decode step at a time, four WikiText windows, each a 512-token prompt
that takes every pass and 1,024 steps, against the base model (mean NLL 0.683986 over the 4,096
tokens): perplexity changes by +0.32% with 0xMagnus's adapter in every step (standard error 0.17%)
and by -0.04% with every step in one pass (0.04%), by +1.86% (0.42%) and 0.00% (0.04%) with Jason
Titus's.

Not run with the 1214 adapters: answer quality (AIME and the like), speed and perplexity on an IQ1_M
artifact, expert parallelism over several devices and images.
