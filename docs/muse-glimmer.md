# Muse Glimmer 1.5

[Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) is Meta's dense
30-billion-parameter model that reads text, images and video (`MuseGlimmerForConditionalGeneration`,
released on 2026-12-18 under Apache-2.0). NInfer runs it on one CUDA GPU from Meta's
[NVFP4 checkpoint](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4), its weights as
stored, the text model of a [llama.cpp GGUF](#gguf-blocks) in its own blocks, or the
[packed INT4 text checkpoint](#packed-int4). The family has its executor (`src/models/muse_glimmer`) and Engine core
(`src/runtime/engine/muse_glimmer_core`), with the Qwen3.5 frontend for tokenization, chat
templates, output parsing and the serving protocols.

Three artifacts carry the text model, the vision tower and the release's
[DFlash2 drafter](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant):

| Artifact | File | Bytes | Components |
|---|---|---:|---|
| [Muse Glimmer 1.5 30B NVFP4](https://huggingface.co/WaveCut/Muse-Glimmer-1.5-30B-NVFP4-NInfer-all) | `Muse-Glimmer-1.5-30B-NVFP4-ninferall-v4.ninfer` | 19,305,465,860 (17.98 GiB) | `text`, `vision`, `dflash2` |
| [Muse Glimmer 1.5 30B Uncensored NVFP4](https://huggingface.co/WaveCut/Muse-Glimmer-1.5-30B-Uncensored-NVFP4-NInfer-all) | `Muse-Glimmer-1.5-30B-Uncensored-NVFP4-ninferall-v4.ninfer` | 19,308,251,140 (17.98 GiB) | `text`, `vision`, `dflash2`, `ablation` |
| [Muse Glimmer 1.5 30B GSQ-RCO IQ3_XXS](https://huggingface.co/WaveCut/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS-NInfer-all) | `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS-ninferall-v4.ninfer` | 16,247,476,992 (15.13 GiB) | `text`, `vision`, `dflash2` |

The Uncensored artifact adds OpenUncensored's
[runtime ablation](https://huggingface.co/OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored) as its
`ablation` component; its weights are the same bytes as the NVFP4 artifact's. The GSQ-RCO IQ3_XXS
artifact takes its text model from ISTA-DASLab's
[3-bit GGUF](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF)
([below](#gsq-rco-iq3_xxs)), the tower and the drafter from Meta's release.

## Run

```bash
hf download WaveCut/Muse-Glimmer-1.5-30B-NVFP4-NInfer-all Muse-Glimmer-1.5-30B-NVFP4-ninferall-v4.ninfer --local-dir models
model=models/Muse-Glimmer-1.5-30B-NVFP4-ninferall-v4.ninfer
ninfer "$model" --max-context 8192 --reasoning-effort low --max-new 200 \
  --prompt 'What is the capital of France? Reply with only the city name.'
ninfer-serve "$model" --port 8080
```

On a 24 GB RTX 4090 the NVFP4 artifact's weights take 17.8 GiB of the device with the vision tower and the
drafter (1.7 GiB of them the drafter's; its two selector codebooks, 197 MiB, stay in mapped host
memory). With one sequence, an F16 cache of 65,536 tokens leaves 3.05 GiB free, one of 131,072
tokens (`configs/muse-glimmer.ini`) 1.98 GiB, and `--kv-dtype sk4v4` at 131,072 tokens 3.70 GiB
(`--memory-plan`).

## What runs

- **The model.** 52 blocks of hidden width 6656 with grouped-query attention, 32 query heads over 2
  key/value heads of width 128, in groups of four: three blocks attend over a sliding window of
  2,048 positions (the query's own and the 2,047 before it) with NeoX RoPE (theta 500,000), the
  fourth over the whole context without positional encoding. Each block normalizes its queries and
  keys per head without a gain (the queries then times 3.87) and gates its attention output by the
  sigmoid of a projection of its input. Centered RMS norms (gain 1 + w) come before and after the
  attention and the SwiGLU MLP (width 19,968), the residual in FP32. The token rows are RMS-normed
  without a gain before the first block; the untied head's logits are capped,
  20 tanh(0.196 W x / 20), over 202,048 tokens.
- **NVFP4.** In the NVFP4 artifacts, every text matrix keeps its E2M1 codes, E4M3 scales and FP32
  multiplier as stored. A card with FP4 tensor cores (the `120a` build on an RTX 50-series or RTX
  PRO 6000 Blackwell card) gives the MLPs NVFP4 activations scaled by their calibrated input scales
  (W4A4) and the attention and the head BF16 activations (W4A16); every other card runs every
  matrix W4A16. A token's row of the table is decoded from its codes as it is read; `--embedding-residency host`
  keeps the table's 722 MiB in pinned host memory mapped into the GPU, which reads the rows over
  the bus, and the default keeps it on the device ([measurements](#measurements)). The token table
  and the head gain 64 zero rows to a whole number of 128-row tiles. `--nvfp4-w4a16` keeps every
  activation BF16 on any card; `--nvfp4-w4a8-int` runs the blocks' and the vision tower's NVFP4
  matrices on the int8 tensor cores with int8 activations (W4A8), the head W4A16
  ([measurements](#measurements)); `--fast-prefill` does so in prompt passes on Ada cards
  ([fast prefill](#fast-prefill)).
- **GGUF blocks.** In the GSQ-RCO artifact every text matrix keeps the ggml block format its GGUF
  gives it, a format of its own for each of a block's eight matrices. Most products quantize their
  activation to ggml's int8 `q8_1` numbers; the IQ1_M matrices, 13 of the 417, dequantize for more than 64 columns ([GGUF block formats](https://iamwavecut.github.io/ninfer-all/docs/gguf.html#products)):
  a block's query, key, value and gate share one quantized input, as do its MLP's gate and up. The
  token table keeps its BF16 words. `--nvfp4-w4a16`, `--nvfp4-w4a8-int`, `--fast-prefill` and
  `--draft-gemv-order` do not apply to these matrices.
- **Attention.** Prompt chunks run llama.cpp's tensor-core flash attention, each tile of query rows
  over the key blocks its rows see, and a kernel of its own applies the gate; decode runs a kernel of
  its own with the gate in its merge. On an RTX 3090 or RTX 5090, long INT8 verifications can
  [share a key split across two query rows](#paired-int8-verification).
- **KV cache.** The sliding blocks keep a ring of their window, a round's drafts and 64 positions
  more per sequence in F16. The full-attention blocks keep every position in F16 or in a `--kv-dtype` format
  ([below](#kv-cache)).
- **Requests.** One to 64 concurrent sequences (`--max-concurrency`), prompt chunks of 2,048
  tokens (1,024 or 512 on a card without room for them; `--prefill-chunk` up to 4,096), prefix reuse
  across turns and requests, shared prompt passes of several sequences, branched reads for
  [typed decisions](https://iamwavecut.github.io/ninfer-all/docs/decisions.html#typed-decisions),
  structured output, streaming and causal scoring (`ninfer-perplexity`).
- **Drafting.** The artifact's DFlash2 drafter (`--spec dflash2`, 1 to 15 drafts a round) and a
  context lookup (`--lookup-ngram N`), alone or beside each other ([below](#drafting)).
- **Images and video.** The release's 50-block vision tower on the GPU, its blocks resident or
  streamed from pinned host memory ([below](#images-and-video)).
- **Rotation scaling** is refused: the full-attention blocks have no rotary positions, and the
  sliding ones never rotate a distance past their window. Pipeline stages are unavailable.
- **Multiple GPUs.** Use `--devices 0,1 --tensor-parallel` to divide attention, KV and the MLP.
  The first card also holds the head, drafter and vision tower. Use `--tensor-split` to set the
  MLP shares. Summing partial results changes the order of floating-point additions, so greedy
  text can differ from one GPU. See [tensor parallelism](https://iamwavecut.github.io/ninfer-all/docs/maintainer/tensor-parallelism.html#tensor-parallelism-of-muse-glimmer).

## Prompts and generation

The chat template is the release's own, stored in the artifact. A message is
`<|start|>ROLE to=RECIPIENT<|message|>BODY` closed by `<|eom|>` (the turn goes on) or `<|eot|>`
(it ends). The assistant addresses each message: `self` holds its reasoning, `user` and
`commentary` its visible text, any other recipient is a tool call. The generation prompt ends at
`<|start|>assistant`, so the model writes the recipient itself; NInfer returns the `self` messages
as reasoning and the others as content.

Reasoning effort can be `low`, `medium`, `high` or `xhigh` (the default); the system prompt asks
for a reasoning strength of 8, 32, 256 or 512. `minimal` takes `low`, `max` takes `xhigh`.
`--no-thinking` (or effort `none`) closes an empty reasoning message in the generation prompt,
`<|start|>assistant to=self<|message|><|eom|><|start|>assistant`, and asks for the least
reasoning. A [thinking budget](https://iamwavecut.github.io/ninfer-all/docs/options.html#--thinking-budget) counts the tokens of the
`self` messages; a reached budget appends the guidance, `<|eom|>` and `<|start|>assistant`, and
masks `=self` in the next recipient. The sampler takes the release's temperature 1, top-p 0.95
and top-k 64.

Tool calls follow the release's ATEM markup. The tools are declared in the system prompt; each call
is a message of its own, addressed to the tool:

```text
<|start|>assistant to=get_weather<|message|><atem:function_calls>
<atem:invoke name="get_weather">
<atem:parameter name="city">Oslo</atem:parameter>
</atem:invoke>
</atem:function_calls><|eom|>
```

NInfer reads each parameter's text by the type the tool declares for it, as it reads Qwen's calls.
Each result is a `<|start|>tool NAME<|message|><tool_output name="NAME">`
message. With `--structured-output`, strict tools, a forced function and a response format beside
tools constrain the calls with a grammar: a strict call's parameters follow the tool's schema as
XGrammar's `muse_atem_xml` style writes them, and a response format applies to the text after
` to=user<|message|>` ([structured output](https://iamwavecut.github.io/ninfer-all/docs/structured-output.html#structured-output)). A
forced function needs thinking off: its prompt ends inside the call.

## Drafting

The artifacts carry Meta's
[DFlash2 assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant) as
their `dflash2` component: five sliding-window layers over the anchor token and 15 mask positions,
a grouped convolution around each branch, a context ring projected from the target's hidden states
after its layers 1, 13, 25, 37 and 49, the target's head and a candidate selector. The selector
takes the head's logits as the release's drafter computes them, without the target's
output_multiplier and soft cap. A round drafts a block of up to 15 tokens in one pass, and the
target verifies them in one call. The selector takes the best 16 tokens directly from the
202,112-row FP32 plane. Only public token IDs are eligible. This removes a temporary
copy of 202,048 floats per draft (11.56 MiB per round of 15). Other stages can set
the workspace peak. In two runs per build on a 350 W RTX 3090, the reported drafter
ring, features and workspace still took 235 MiB. With fixed rounds of 15, the story
ran at 79.59 and 79.68 tok/s with the copy and 79.50 and 79.78 without it. The
4,097-token document ran at 65.98 and 66.07 versus 65.91 and 66.14. Both comparisons
matched all 256 IDs. These runs show no consistent speed gain.

Without `--spec`, one request at a time (`--max-concurrency 1`) uses 7 DFlash2 drafts on a single
Turing or newer GPU, and 4 on older GPUs, across devices and with [GGUF blocks](#gsq-rco-iq3_xxs).
The target checks every proposal without a confidence cutoff. A context lookup of 8 tokens
(`--lookup-ngram 8`) proposes where the reply repeats its context. It runs alone if the artifact
has no drafter. At
`--max-concurrency 2` the Engine uses 4 drafts without the lookup. Above 2 it chooses no drafter.
The drafter's block size minus one limits the number of drafts in all cases.

Use `--spec dflash2 --draft-tokens N` for 1 to 15 drafts, or `--spec none` to turn drafting off.
To restore the previous single-request setting, use `--spec dflash2 --draft-tokens 4 --lookup-ngram 8`.
Seven proposals and the current token fit the eight-row verification kernel. Wider rounds can
save more steps on predictable code but cost more on prose.

The table compares 4 and 7 drafts with the same lookup and no cutoff. Each cell gives decode
tok/s for 4 → 7 drafts on Linux with the NVFP4 artifact, F16 KV and an 8,192-token context.
Each request started a fresh process. The C++ queue and story used `--no-thinking`, the recurrence
and summary used high reasoning effort. All generated 512 greedy tokens except the last column
(384 tokens at temperature 0.7, seed 7).

| GPU | C++ queue | Recurrence | 4,097-token summary | Story | Sampled story |
|---|---:|---:|---:|---:|---:|
| RTX 3090, 390 W | 164.9 → 200.5 | 143.4 → 171.3 | 116.4 → 120.9 | 64.6 → 62.9 | 69.2 → 67.2 |
| RTX 4090, 450 W | 197.8 → 256.6 | 172.6 → 227.4 | 142.6 → 154.0 | 83.7 → 84.2 | 75.3 → 74.9 |
| RTX 5090, 600 W | 301.2 → 402.8 | 342.7 → 422.2 | 263.8 → 279.4 | 149.6 → 147.5 | 140.6 → 129.5 |

These are single observations with the 2026-12-19.10 binaries (CUDA 12.9 on the first two
cards, 13.4 on the third). The 5090 queue baseline is a repeat after a first run at 105.7 tok/s.
On the 4090 the summary completed four times with 7 drafts at 153.7–154.7 tok/s. A repeat with
4 drafts failed with a CUDA memory access error. Separate runs with a 0.7 cutoff at 7, 8 and
12 drafts also failed on that document. The cause is unresolved. Output text can vary with width.

The [workload measurements](https://github.com/iamwavecut/ninfer-all/blob/master/docs/performance/muse-glimmer/workloads.csv) include the other widths, cutoffs and INT8 KV runs.
The 4090 ran at 450 W with a board default of 480 W. The 8-draft failure produced non-finite
logits after 345 tokens. The 7- and 12-draft failures were CUDA alignment and memory access errors.
Prompt attention now excludes stale keys and values outside the current prefix or sliding
window, even if those slots contain NaNs. This prevents a failed prompt from contaminating
a later one through unused slots. The initial failure in
[#1169](https://github.com/iamwavecut/ninfer-all/issues/1169) remains unexplained.

The CSV includes repeated observations. The `int8` task uses the C++ queue with INT8 KV.
Across the five F16 tasks, the geometric
mean gain from 4 to 7 drafts was 7.4% on the 3090, 13.1% on the 4090 and 9.6% on the 5090.
The largest loss was 7.9% on the 5090 sampled story. With 15 drafts and no cutoff the 3090
reached 265.1 tok/s on code but fell to 48.9 tok/s on the sampled story (down 29.3% from 4).
With INT8 KV, 4 → 7 drafts on the queue gave 163.3 → 203.5, 196.1 → 253.4 and 298.2 → 375.6 tok/s,
respectively. See [document summaries](#document-summaries) for the shorter 128-token output
and [parallel requests](#parallel-requests) for a server with 64 slots.

Concurrent requests share their prompt passes with the drafter. N clients at once, each asking four questions in turn with
512 greedy tokens an answer, decoded at 93.0 tok/s in all with 4 drafts a round against 76.0
without drafts at N 2, 117.7 against 122.2 at 4 and 217.7 against 224.1 at 8 on an RTX 3090, and
at 150.4 against 101.7, 192.9 against 201.1 and 377.9 against 391.7 on an RTX 4090.

After a 4,097-token document, 512 greedy tokens decode at 131.6 tok/s with 4 drafts and lookup against
46.3 without drafts on an RTX 3090 (383 drafts accepted in 97 rounds), at 219.4 against 57.8 on an
RTX 4090 and at 379.6 against 98.3 on an RTX 5090. Before the selector took the unscaled logits,
the default with the 0.7 floor decoded at 108.7, 163.2 and 286.5 tok/s, and 4 DFlash2 drafts
without the lookup at 83.6, 136.9 and 245.7 against 94.9, 152.6 and 272.3 now. On this document, longer drafts gain
little on the RTX 3090, whose verification of more rows costs more: 8 a round decode at
94.2 tok/s (373 accepted in 105 rounds), 15 at 85.3 (381 in 97); on the RTX 4090 at 180.2 and
177.0 tok/s. A reasoning prompt drafts deeper: 15 drafts a round on the RTX 4090 accept 426 tokens
in 54 rounds and decode at 330.3 tok/s, against 243.5 before.

A longer draft can pay off when the assistant predicts most of a code block. For example, try
`--spec dflash2 --draft-tokens 15 --draft-min-p 0` for one greedy request. On an RTX 3090 the
assistant supplied 466 of 512 tokens in 40 rounds for a C++ queue with `--no-thinking`, up from
406 in 100 rounds with 4 drafts and lookup. On a document summary it supplied 370 in 108 rounds with
15 drafts, but checking those wider rounds cost more time than it saved.

Decode rates in tok/s, one run per cell, on a 350 W RTX 3090 with the NVFP4 artifact, Linux,
CUDA 13.1, F16 KV and `--temperature 0`. The two explicit widths use the command above with
the indicated draft count. The 4 + lookup column adds context lookup. The first three requests use
`--reasoning-effort high` and an 8,192-token context. The rest use `--no-thinking` and 32,768.
A dash marks an unmeasured combination.

| Request | Input / output tokens | No drafts | 4 + lookup | 4 drafts | 15 drafts |
|---|---:|---:|---:|---:|---:|
| C++ blocking queue, thinking | 204 / 512 | 48.1 | 105.4 | 103.3 | 124.4 |
| Arithmetic recurrence, thinking | 222 / 512 | 47.9 | 133.7 | 127.1 | 188.0 |
| Summary, thinking | 4,097 / 512 | 46.9 | 108.6 | 99.4 | 92.8 |
| C++ blocking queue | 210 / 512 | 45.8 | 153.3 | 142.2 | 274.9 |
| C++ FizzBuzz | 189 / 485 | 46.0 | — | — | 203.6 |
| C++ merge sort | 191 / 512 | 46.0 | — | — | 148.7 |
| Summary | 17,019 / 128 | 44.1 | — | — | 51.4 |

As with other batched paths, greedy outputs can differ between widths. With 15 drafts the
output bytes matched the no-draft run for the first two requests, FizzBuzz and the longer
summary. The shorter summary, queue without thinking and merge sort differed.

With `--gumbel-sampling` a sampled request's drafts are the drafter's own draws under the target's
keyed noise, among the candidates the request's top-k, top-p and min-p keep
([coupled draws](https://iamwavecut.github.io/ninfer-all/docs/drafting.html#speculative-decoding)).
On an RTX 5090, 512 tokens after the 4,097-token document with 4 drafts a round (seed 7) decode at
228.7 tok/s at temperature 0.7 (320 drafts accepted in 158 rounds) against 222.3 (315 in 163)
with greedy drafts, and at 241.9 (329 in 150) against 238.7 (327 in 152) at temperature 1.0.

A drafted round verifies its rows with other kernels than a one-token step, and their sums run in
another order, so a greedy reply with drafts can part from one without where two tokens' logits
round to the same value. On the RTX 3090 the Uncensored artifact's summary of that document reads
"across" without drafts and "for" with them, at a logprob gap of 0 between the two; the 5090's
first answer token, "N" or "The", has a gap of 0 too. For NVFP4 targets,
[`--draft-gemv-order`](#single-token-projection-order) preserves the one-token
projection sums at a cost in verification speed.

## Images and video

This section applies to NVFP4 artifacts with the vision component.

The 50-block vision tower runs on the GPU from its stored formats: the attention and fc2
matrices MXFP8 (decoded to BF16 rows in the workspace), fc1 NVFP4, the rest BF16. It takes 14-pixel
patches of two frames at a time (an image's frame twice), with a 2D rotation and a bilinear table of
positions, window attention in 32 × 32 windows and full attention in some blocks (both in the
engine's flash attention Op, head width 96), then merges 2 × 2 patches into one prompt position. An image is resized to at most 4,096 positions (a quarter at low
detail, `detail: "low"`); `--vision-max-merged N` lowers the bound. A video samples 2 frames a
second, at most 600, and averages 2 × 2 patches of each pair of frames, so a pair takes at most 256
positions, fewer when the clip would fill more than three quarters of the context. The tower runs
on the GPU. With `--vision-residency overlay` its blocks' matrices stay in pinned host memory and
pass through a window of two device slots, each block uploading while the one before computes, with
the same rows bit for bit; `auto` (the default) keeps the tower resident unless it leaves the
requests too little device memory, and then loads it so. `cpu` is refused. Causal scoring accepts
text.

The first projection reads a group of patches. The last projection writes the resulting rows into
the same device buffer. The rows stay there across prompt chunks until another group replaces them.
Only the first GPU encodes the group. Other ranks receive the rows. The tower uses the text
workspace while the prompt residual is live, before the text layers run. The reported encode
peak overlaps the workspace and must not be added to it.

On a 450 W RTX 4090 (Linux, CUDA 13.4.92), the peak device memory sampled every 100 ms
with `nvidia-smi` fell by 438 MiB at a prompt chunk of 2,048 and 216 MiB at 512.
The CLI now counts the shared space and the media buffer in its workspace figure.
As a result, that figure rises while the device uses less memory.

| Input and tower | Chunk | Separate buffers, MiB | Shared buffers, MiB | Workspace before and after, MiB |
|---|---:|---:|---:|---:|
| Image, resident | 2,048 | 18,385 | 17,947 | 467.3 → 549.1 |
| Image and video, overlay | 2,048 | 16,969 | 16,531 | 467.3 → 549.1 |
| Image, resident | 512 | 18,111 | 17,895 | 193.5 → 497.4 |

The NVFP4 CLI used `--vision --max-context 4096 --max-new 32 --spec none --temperature 0`
with `image_natural.json` or `mixed_image_video.json` from `examples/cli/messages`.
The engine selected 512 for a requested 256. The 661-token prompt crossed that boundary.
Each pair produced the same 32 token IDs. These samples include the whole device and can miss
short peaks.

```bash
ninfer "$model" --vision --messages examples/cli/messages/image_natural.json
```

On an RTX 3090 a 1,280 × 960 image (1,530 prompt positions) takes 0.68 s through the tower, and
0.002 s when the server meets it again in its
[vision embedding cache](https://iamwavecut.github.io/ninfer-all/docs/media.html#vision-embedding-cache).

## KV cache

The 39 sliding-window layers keep a ring of their window (2,048 positions), a round's drafts and at
least 64 positions more per sequence in F16, whatever `--kv-dtype` says: the ring does not grow
with the context, and a sequence can go back over those 64 positions (a banned word, or a next turn
that departs from the tokens the last one read; see
[structured output](https://iamwavecut.github.io/ninfer-all/docs/structured-output.html#banned-words)). The 13
full-attention layers keep every position, 13 KiB a token in F16 (`bf16`, the default, or `fp16`),
or a `--kv-dtype` format of the engine's row codings, per token:

| `--kv-dtype` | Keys | Values | KiB a token |
|---|---|---|---:|
| `int8` | int8, an FP16 scale per 64 | as the keys | 6.7 |
| `fp8` | E4M3, an FP16 scale a row | as the keys | 6.6 |
| `mxfp8` | E4M3, a power-of-two scale per 32 | as the keys | 6.7 |
| `rk8v4` | int8, an FP16 scale per 64 | int4, an FP16 scale per 32 | 5.2 |
| `k8v4` | E4M3, an FP16 scale a row | NVFP4: E2M1, an E4M3 scale per 16 | 5.1 |
| `nvfp4` | NVFP4 | NVFP4 | 3.7 |
| `rk4v4` | Lloyd-Max 4-bit after a Hadamard rotation | int4 | 3.6 |
| `rk4v4-e8` | the nearest E8-lattice point's 4-bit codes after a rotation | int4 | 3.6 |
| `rk2v4-e8` | an E8 root code, 2 bits a value, after a rotation | int4 | 2.7 |

The full-attention layers have no rotary positions, so their keys can be rotated, as Flint's.
`sk4v4`, `sk4v2` and `sk2v2` keep
[sealed pages](https://iamwavecut.github.io/ninfer-all/docs/memory.html#sealed-kv) beside an F16 edge. `bf16p` is refused: it packs BF16
values, and the cache holds F16 ones, which it would not keep. With `ninfer-serve --kv-page-budget N`
the full-attention layers' caches of every sequence share one pool of N MiB instead of one
`--max-context` cache each ([Shared KV page pool](https://iamwavecut.github.io/ninfer-all/docs/memory.html#shared-kv-page-pool)).

The formats keep the prompt rate, and sealed pages decode faster. After a 64,000-token document
without drafts on an RTX 3090:

| `--kv-dtype` | Prompt tok/s | Decode tok/s | Same 128 greedy tokens as F16 |
|---|---:|---:|---|
| `bf16` (F16) | 859 | 50.7 | — |
| `int8` | 858 | 50.1 | yes |
| `rk8v4` | 858 | 50.2 | yes |
| `rk4v4` | 858 | 50.2 | no |
| `sk4v4` | 850 | 54.6 | no |

Over 80 greedy tokens of a 2,600-token prompt and four short ones (`ninfer_muse_engine_real_test`),
`int8` keeps 72 of F16's tokens on the RTX 3090 and 80 on an RTX 5090, `rk8v4` 55 on both,
`rk4v4` 52 on both, `sk4v4` 80 and 72. On 2,309 scored tokens of WikiText the mean NLL is 1.753163
with F16, 1.749543 with `int8` and 1.762782 with `rk4v4` (RTX 5090).

On an RTX 5090 the newer formats prefill and decode within 2% of F16's rate, and on an RTX 3090
they prefill at F16's rate and decode a 64,000-token document up to 3.5% slower (`nvfp4`).
`rk2v4-e8` raises the mean NLL by about 3%; the others by at most 0.33% over 63,260 tokens:

| `--kv-dtype` | KV at 65,536 | Mean NLL, 8,954 tokens | Mean NLL, 63,260 tokens | RTX 5090, 4,097 tokens: prefill, decode | RTX 5090, 64,000 tokens: first token, prefill, decode | RTX 3090, 64,000 tokens: first token, decode |
|---|---:|---:|---:|---:|---:|---:|
| `bf16` (F16) | 920 MiB | 1.909758 | 1.807533 | 9.47k, 116.2 tok/s | 8.4 s, 7.65k, 107.6 tok/s | 49.5 s, 49.2 tok/s |
| `fp8` | 509 MiB | 1.914295 (+0.24%) | 1.806124 (−0.08%) | 9.40k, 115.8 tok/s | 8.4 s, 7.60k, 107.0 tok/s | 49.7 s, 48.1 tok/s |
| `mxfp8` | 515 MiB | 1.913343 (+0.19%) | 1.806443 (−0.06%) | 9.32k, 115.3 tok/s | 8.4 s, 7.64k, 106.5 tok/s | 49.5 s, 49.0 tok/s |
| `k8v4` | 414 MiB | 1.908470 (−0.07%) | 1.806780 (−0.04%) | 9.34k, 115.4 tok/s | 8.4 s, 7.59k, 106.8 tok/s | 49.7 s, 47.7 tok/s |
| `nvfp4` | 319 MiB | 1.911010 (+0.07%) | 1.810121 (+0.14%) | 9.38k, 115.6 tok/s | 8.3 s, 7.67k, 106.9 tok/s | 49.5 s, 47.5 tok/s |
| `rk4v4-e8` | 313 MiB | 1.923467 (+0.72%) | 1.813578 (+0.33%) | 9.29k, 115.2 tok/s | 8.5 s, 7.52k, 106.5 tok/s | 49.8 s, 48.9 tok/s |
| `rk2v4-e8` | 261 MiB | 1.971860 (+3.25%) | 1.865221 (+3.19%) | 9.29k, 114.7 tok/s | 8.5 s, 7.53k, 105.7 tok/s | 49.7 s, 48.8 tok/s |

An RTX 5090 at 575 W and an RTX 3090 at 350 W, a CUDA 13.4.3 build for `75;80;86;89;120a`,
December 19, 2026, one greedy `ninfer` request per format with 128 new tokens and `--spec none`.
The NLL columns score the first 40,000 bytes and all 277,332 bytes of the WikiText file `00.txt`
in 4,096-token windows at a 2,048-token stride (RTX 5090). Over the engine test's 80 greedy tokens,
`mxfp8` keeps 44 of F16's tokens on the RTX 5090, `fp8` and `k8v4` 38, `nvfp4` 31, `rk2v4-e8` 27
and `rk4v4-e8` 20.

## Numerical checks

`tools/reference/muse_glimmer.py` runs the text model in FP64 from the stored NVFP4 words, with the
MLP inputs rounded to NVFP4 as the W4A4 routes round them (`--a4`) or not, and the ablation where
given. On the first 2,310 tokens of the perplexity corpus's `wikitext/00.txt` (2,309 scored) the
engine's mean NLL (`ninfer-perplexity`) stays within 0.13% of it:

| Matrices | Card | FP64 reference | Engine | Difference |
|---|---|---:|---:|---:|
| W4A16 | RTX 5090 (`--nvfp4-w4a16`) | 1.740011 | 1.741242 | +0.0012 |
| W4A4 MLPs | RTX 5090 | 1.750818 | 1.753163 | +0.0023 |
| W4A4 MLPs, Uncensored | RTX 5090 | 1.758232 | 1.759850 | +0.0016 |

On the perplexity corpus's 250,744-token quick set (4,096-token windows, stride 2,048) an RTX 3090
scores 4.49367 (W4A16) and 4.49488 with `--nvfp4-w4a8-int` (+0.027%).

The vision tower runs against `tools/reference/muse_glimmer_vision.py`, an FP64 tower from the same
stored words. Some rows of a real image turn by tens of degrees under any BF16 rounding of the
tower's inputs, the release's BF16 tower's included; the reference's two probes, FP64 runs with
every product's inputs rounded to BF16 or jittered by as much, mark them. On a 54 × 36 patch grid (486 rows), the 227 well-conditioned rows
keep a cosine of 0.999222 or more and a relative RMS error of 0.0092; the 259 others' worst cosine
is 0.547412 against the probes' 0.513488, and all rows' relative RMS error 0.0998 against the
probes' 0.1021. A video's first two frames (44 × 24 patches, 66 rows after the 2 × 2 pool) keep
0.999846 and 0.0095 on 33 rows, 0.990646 (probe 0.982383) on the other 33, and 0.0378 (probe
0.0408) over all.

The Ops' own tests (`ninfer_muse_kernels_test`, `ninfer_muse_vision_kernels_test`, the decode
schedules with a static K in `ninfer_linear_nvfp4_a16_test` at 1 to 129 tokens and in CUDA Graph
replays) pass against FP32 or FP64 oracles; `compute-sanitizer` racecheck and synccheck report no
hazards in the family's kernels, the tower's and the flash attention Op's. The Engine test
(`ninfer_muse_engine_real_test`) passes on an RTX 3090 and an RTX 5090: the KV formats above, prefix
reuse (167 of 175 prompt tokens reused, the same tokens), DFlash2 (87 of 137 drafts accepted in 35
rounds) and automatic drafting with the same tokens as plain decoding, the lookup alone (41 of 49
accepted), Gumbel sampling
with the same tokens for a seed, a thinking budget, plain, strict and forced tool calls, an image
twice (the same tokens from the prepared-image cache), a video and the Uncensored artifact.

## Measurements

For one request, compare [document summaries](#document-summaries) or [code, arithmetic and stories](#drafting).
For a longer reply, see [arithmetic on one RTX 3090](#arithmetic-on-one-rtx-3090).
For a shared server, compare [parallel requests](#parallel-requests). The [matrix formats](#matrix-formats)
table measures other settings and includes runs without drafting.

### Document summaries

**Decode tokens per second.** One GPU per row, at its factory power limit. Bold marks the
highest decode rate in each row. A dagger (†) marks output bytes that differ from 7 drafts
without a cutoff on that GPU and input. The first number is the maximum draft count.
The optional 0.7 is `--draft-min-p 0.7`. It includes the first proposal at or below the threshold
in the verification step. The other columns have no cutoff.

| GPU | Input tokens | 7 | 7 / 0.7 | 15 | 15 / 0.7 |
| --- | ---: | ---: | ---: | ---: | ---: |
| RTX PRO 6000 Workstation, 600 W | 4,097 | **283.7** | 254.8 | 283.1† | 268.8 |
| RTX PRO 6000 Workstation, 600 W | 64,000 | 227.9 | 246.2 | 199.3† | **282.5** |
| RTX 5090, 575 W | 4,097 | **287.0** | 262.5 | 254.7† | 252.5 |
| RTX 5090, 575 W | 64,000 | 227.0 | 230.6† | 226.9† | **234.4** |
| RTX 4090, 450 W | 4,097 | **160.0** | 154.1 | 146.1 | 153.6 |
| RTX 4090, 450 W | 64,000 | 141.9 | **148.0** | 126.4 | 137.5 |
| A100 PCIe 40 GB, 250 W | 4,097 | **126.9** | 121.4 | 106.0 | 120.0 |
| A100 PCIe 40 GB, 250 W | 64,000 | 121.9 | **131.7** | 102.3 | 119.8 |
| RTX 3090, 350 W | 4,097 | **106.5** | 105.8 | 87.9 | 104.2 |
| RTX 3090, 350 W | 64,000 | 103.7 | **114.2** | 73.6† | 104.5 |
| V100 SXM2 32 GB, 300 W | 4,097 | **52.6** | 50.7 | 44.8 | 49.2 |
| V100 SXM2 32 GB, 300 W | 64,000 | 47.8 | 48.7 | 43.6 | **52.8** |
| Quadro RTX 6000, 260 W | 4,097 | **21.3** | 20.1 | 18.2 | 20.1 |
| Quadro RTX 6000, 260 W | 64,000 | 14.9 | 17.9 | 18.7 | **19.2** |
| Tesla P40, 250 W | 4,097 | 22.0 | **25.1** | 10.5 | 20.4 |
| Tesla P40, 250 W | 64,000 | 19.6 | **23.8** | 11.5 | 20.2 |

- At 4,097 input tokens, 7 without a cutoff led on seven cards. The P40 gained 14.1% with the cutoff.
  Relative to 7, the geometric mean changes were −3.1% for 7 / 0.7, −18.6% for 15 and −6.1% for
  15 / 0.7. Both 15-draft settings lost on every card. The largest loss was 52.3% on the P40.
- At 64,000 tokens, 7 / 0.7 gained 1.6–21.4% on all eight cards (geometric mean +9.2%).
  On the 3090 the target accepted 76 proposals in both cases but checked 85 instead of 132.
  With 15 drafts, only the Quadro gained without a cutoff (mean −13.6%, range −41.3% to +25.5%).
  With the cutoff, six cards gained (mean +7.6%, range −3.1% to +28.9%). The 4090 and A100 lost.
- The P40 reached 90 °C. During the 64,000-token tests the driver reported software thermal
  throttling in 3 of 44 samples. No sample showed hardware thermal throttling.

**Other boards.** These results use different power limits or memory sizes. They do not enter
the eight-card comparisons.

| GPU | Input tokens | 7 | 7 / 0.7 | 15 | 15 / 0.7 |
| --- | ---: | ---: | ---: | ---: | ---: |
| A100 PCIe 80 GB, 300 W | 4,097 | **136.8** | 129.5 | 112.6 | 127.2 |
| A100 PCIe 80 GB, 300 W | 64,000 | 131.7 | **141.5** | 110.2 | 129.7 |
| RTX 3090, 370 W | 4,097 | **106.3** | 105.5 | 87.2 | 104.0 |
| RTX 3090, 370 W | 64,000 | 96.0 | **109.0** | 68.5† | 98.4 |

**Prompt rate and model time.** The range covers the four settings. Times in seconds include
prefill and 128 output tokens, exclude weight loading and use the CLI's rounding. A faster
decode can have little effect on total time. The 3090 at 350 W took 63.1 s with either
7-draft setting on the longer document.

| GPU | Input tokens | Prompt tok/s | 7 | 7 / 0.7 | 15 | 15 / 0.7 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX PRO 6000 Workstation, 600 W | 4,097 | 10700–10800 | 0.829 | 0.88 | 0.83 | 0.854 |
| RTX PRO 6000 Workstation, 600 W | 64,000 | 8750–8880 | 7.8 | 7.8 | 7.8 | 7.8 |
| RTX 5090, 575 W | 4,097 | 9540–9570 | 0.871 | 0.913 | 0.927 | 0.932 |
| RTX 5090, 575 W | 64,000 | 7970–8010 | 8.6 | 8.6 | 8.6 | 8.6 |
| RTX 4090, 450 W | 4,097 | 2240–2270 | 2.6 | 2.6 | 2.7 | 2.7 |
| RTX 4090, 450 W | 64,000 | 2020–2040 | 32.5 | 32.4 | 32.4 | 32.5 |
| A100 PCIe 40 GB, 250 W | 4,097 | 1610–1660 | 3.5 | 3.6 | 3.7 | 3.5 |
| A100 PCIe 40 GB, 250 W | 64,000 | 1520–1540 | 43.0 | 43.1 | 42.8 | 43.2 |
| RTX 3090, 350 W | 4,097 | 1110 | 4.9 | 4.9 | 5.1 | 4.9 |
| RTX 3090, 350 W | 64,000 | 1030–1040 | 63.1 | 63.1 | 63.4 | 63.2 |
| V100 SXM2 32 GB, 300 W | 4,097 | 1060 | 6.3 | 6.4 | 6.7 | 6.4 |
| V100 SXM2 32 GB, 300 W | 64,000 | 995.7–1000 | 66.8 | 66.9 | 66.7 | 66.6 |
| Quadro RTX 6000, 260 W | 4,097 | 292.3–305 | 19.4 | 20.3 | 20.6 | 20.2 |
| Quadro RTX 6000, 260 W | 64,000 | 274.9–276.9 | 241.4 | 239.7 | 237.9 | 238.7 |
| Tesla P40, 250 W | 4,097 | 119–121.4 | 39.5 | 39.5 | 46.2 | 40.5 |
| Tesla P40, 250 W | 64,000 | 101.1–101.4 | 639.4 | 637.2 | 642.3 | 637.5 |
| A100 PCIe 80 GB, 300 W | 4,097 | 1800 | 3.2 | 3.3 | 3.4 | 3.3 |
| A100 PCIe 80 GB, 300 W | 64,000 | 1660–1670 | 39.5 | 39.4 | 39.4 | 39.5 |
| RTX 3090, 370 W | 4,097 | 1090–1100 | 4.9 | 5.0 | 5.2 | 5.0 |
| RTX 3090, 370 W | 64,000 | 928.6–970 | 70.2 | 68.9 | 67.8 | 68.4 |

The [document data](https://github.com/iamwavecut/ninfer-all/blob/master/docs/performance/muse-glimmer/documents.csv) give each prompt rate, decode rate, model time, draft
counts, planned device memory, driver, CUDA compiler version and output digest. Each cell is
one observation. Small differences can change between runs. The tests measure speed and
output identity, not answer quality.

**Conditions.** The document and server tests used the base 30B NVFP4 artifact, Linux
[2026-12-19.10](https://github.com/iamwavecut/ninfer-all/releases/tag/2026-12-19.10),
CUDA 13.4 on Blackwell and 12.9 elsewhere, with FP16 KV and no `--fast-prefill`.
The CLI summarized a prefix of the NInfer documentation in one paragraph with default reasoning.
The counts include the chat template. Each setting used a fresh process with zero reused tokens.
For each card and length all four settings used the same host and prompt.

```sh
ninfer "$MODEL" --messages "$DOCUMENT" --max-context 65536 --temperature 0 --max-new 128 \
  --spec dflash2 --draft-tokens 7 --lookup-ngram 8
```

Set `--draft-tokens 15` for the wider window. Add `--draft-min-p 0.7` for either cutoff column.
These explicit settings also test 7 on the V100, Quadro and P40, where the default is 4.
On the 4,097-token input, [2026-12-19.11](https://github.com/iamwavecut/ninfer-all/releases/tag/2026-12-19.11)
without drafting flags selected 7 on the 4090 (162.0 tok/s) and 4 on the Quadro (20.6 tok/s).
Both used 8-token lookup and matched the output bytes of the respective explicit 7 runs.

### Paired INT8 verification

With `--kv-dtype int8`, verification of a single sequence on one GPU
shares full-attention keys and values between adjacent queries after at least 16,384
prefix tokens. The device profile names the widths (`muse_paired_rows/int8`): 8 and 16 rows on the
RTX 3090, RTX 4090 and RTX 5090.
Each pair reads and expands its common splits once. Each row keeps its own
FP32 dot products and softmax in the original order. A second grid handles different
split boundaries and the causal tails. The sliding window, shorter prompts and batches
with several sequences keep the single-row path.

Linux, CUDA 13.4, RTX 3090 at 350 W and RTX 5090 at 575 W, Muse Glimmer 1.5 30B NVFP4, CUDA Graphs.
Each cell gives the median time in ms for one target verification, single rows → paired
rows. The executor verified identical token IDs at fixed positions, with ten alternating
pairs of six calls after warmup. All BF16 logits matched bit for bit within each width.
These times exclude drafting and token selection.

| GPU | Prefix tokens | 8 rows | 16 rows |
|---|---:|---:|---:|
| RTX 3090 | 16,384 | 29.775 → 29.021 | — |
| RTX 3090 | 32,767 | 34.600 → 33.070 | — |
| RTX 3090 | 64,000 | 43.943 → 40.443 | — |
| RTX 5090 | 16,384 | 13.025 → 13.000 | 15.225 → 14.864 |
| RTX 5090 | 32,767 | 14.557 → 14.485 | 17.943 → 17.208 |
| RTX 5090 | 64,000 | 17.276 → 16.159 | 23.475 → 21.233 |

At 512 prefix tokens, forcing the extra grid at eight rows increased attention time by 24.4%
on the RTX 3090 and 29.1% on the RTX 5090. On the RTX 5090 it also cost 5.3% on independent
sequences at 4,096 tokens.

The CLI summarized a 64,000-token document in fresh processes on each GPU with
`--max-context 65536 --kv-dtype int8 --temperature 0 --reasoning-effort low --max-new 256`.
The seven-draft run used the defaults. The wider run used
`--spec dflash2 --draft-tokens 15 --draft-min-p 0`. The table compares the original and selected routes. Each pair produced identical
token IDs and text. Each cell shows one run. The RTX 5090 ran the paired version first
at 15 drafts. Prefill differences are single observations. Pairing applies only to
verification. The 15-draft run on the RTX 3090 is a control with single-row reads.

| GPU | Drafts | Prefill tok/s | Decode tok/s | Model time, s | Rounds | Accepted drafts | Fallback steps |
|---|---:|---:|---:|---:|---:|---:|---:|
| RTX 3090 | 7 | 971.1 → 962.4 | 55.8 → 59.2 | 70.5 → 70.8 | 91 | 158 | 6 |
| RTX 3090 | 15 | 961.0 → 960.3 | 38.3 → 38.3 | 73.2 → 73.3 | 25 | 40 | 190 |
| RTX 5090 | 7 | 7,680 → 7,640 | 150.2 → 156.7 | 10.0 → 10.0 | 83 | 166 | 6 |
| RTX 5090 | 15 | 7,590 → 7,620 | 114.3 → 123.9 | 10.7 → 10.5 | 83 | 167 | 5 |

On the RTX 3090 with seven drafts, generation was 6.1% faster. Reading the prompt
took about 0.6 s longer. Total model time increased by 0.3 s.

On the RTX 3090, an experiment also paired 16 rows. At 16,384, 32,767 and 64,000 tokens
the median times fell from 43.024 to 41.342, 52.601 to 48.915 and 70.811 to 63.149 ms.
The logits matched at fixed positions. In two CLI comparisons with opposite run orders,
the timing policy chose 25 draft rounds and 190 plain steps before the change, then
88 rounds and 8 plain steps with it. The generated IDs first differed at token 198.
The runs decoded at 38.3 and 38.4 versus 41.0 and 41.0 tok/s on different continuations.
A separate test forced the same sequence of draft rounds and plain steps as the
original run. With paired reads, all 256 IDs and the text then matched the original.
With the default timing policy the RTX 3090 keeps the original path for 16 rows.

### Fixed draft rounds

Use `--spec dflash2 --draft-tokens 15 --draft-min-p 0 --no-draft-probes` to compare
implementations at the same draft limit. The engine skips timed plain steps and
ignores grammar mask latency when it chooses whether to draft. The option requires
one slot and conflicts with `--adaptive-mtp`. Context limits, output budgets, the
probability floor and reasoning controls still apply. The model can produce different
tokens with a different verification width. This option does not guarantee identical
output across widths, GPUs or sampling settings.

With this option on a single RTX 3090, INT8 verification can read pairs of query rows
through 16 rows. The default still pairs up to eight rows.

One RTX 3090 at its 350 W default, Linux, CUDA 13.4, NVFP4 weights, INT8 KV,
65,536 positions, low effort, greedy, 256 output tokens, no confidence cutoff.
The two timed runs bracketed the fixed runs. Each cell gives **seconds to first
token / decode tok/s**. The control disables probes but pairs only up to eight
rows. This comparison preceded the removal of the temporary logits copy.

| Prompt | Timed, 15 | Control, 15 | Fixed, 15 | Fixed, 7 |
| ---: | --- | --- | --- | --- |
| 4,097 | 3.82 / 67.4, 3.89 / 66.4 | 3.85 / 67.7 | 3.86 / 67.2, 3.89 / 67.0 | 3.88 / 88.0 |
| 64,000 | 65.94 / 35.4, 68.31 / 35.5 | 66.86 / 35.6 | 67.25 / 39.2, 67.88 / 38.8 | 67.62 / 57.8 |

All six short runs matched. On the long prompt the same timed executable chose
88 rounds and 8 plain steps, then 25 rounds and 190 plain steps. The first
difference was token 198. Both fixed widths matched the control and the second
timed run. With 15 drafts the fixed runs and the control each took 90 rounds
and one plain step. Total time at 64,000 with 15 fixed drafts was 73.76 and
74.45 s against 74.02 s for the control. The GPU reached 89 °C and reported
thermal throttling. Treat the rates as specific to these runs. The engine
keeps seven drafts by default on this card.

### Proposal trees

Use `--spec dflash2 --draft-tokens 15 --draft-tree 15` to spend the same verification
budget on several possible continuations. The second number counts proposals across
all branches, from 1 to 31. The first limits their depth. The target also processes
one anchor. The engine considers the selector's top 16 candidates at each step.
It adds the most probable remaining prefix first, using conditional probabilities
within that set. A token can only follow its own parent.

The target uses each node's depth for rotary positions and the sliding window.
Each node attends to the original context and its own ancestors, including itself.
The target selects the next token at each visited node. Only the selected path
enters the KV cache and DFlash2 state. The final target token starts the next step.

Use one GPU, one slot and unsealed F16 KV. The tree disables timed probes. Omit
probability floors and adaptive drafting. Sampling, token penalties,
grammar, banned words and logprobs use ordinary chain verification. The target
still selects every token. A different verification width can change its floating
point reductions and therefore the generated text.

For repeated passages, add `--lookup-ngram 8 --lookup-draft-tokens 127`. A match at
the start of a round takes priority over DFlash2. With a lookup limit above 15,
the engine also checks whether a passage continues the drafter's greedy chain.
If so, the target verifies the chain and the copied suffix together, up to the
lookup limit. Otherwise it verifies the tree. Tokens on separate branches never
form a lookup key.

On one RTX 5090 (575 W, Linux, CUDA 13.4.92), the **7-node tree** matched
plain greedy decoding on all five requests below. Start with
`--spec dflash2 --draft-tokens 7 --draft-tree 7` for this workload. At depth 15
the 15-node tree matched the **15-draft chain** on all five, but both differed
from plain decoding on three. The first differences were at output tokens 8
(story), 62 (QA) and 48 (document), counting from one. The defaults are unchanged.

The NVFP4 artifact generated 256 tokens per request. Each entry is decode
tokens/s after the first token. The first four requests use the
[Loopy prompts](https://github.com/itsthecsguy/loopy/tree/3aa4200226577c631d4b8bba872f059c1732b044/bench),
a 4,096-token context and no final answer reserve. The document uses an
8,192-token context and low reasoning effort. All runs used F16 KV, no lookup
and no timed probes. The 15-draft chain and 15-node tree ran twice in opposite
orders. The other cells are single runs. Totals divide 1,275 tokens by the sum
of decode times.

| Prompt (tokens) | Plain | Chain 7 | Tree 7 | Chain 15 | Tree 15 | Tree 31, depth 15 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Story (178) | 97.1 | 231.8 | 261.8 | 262.0 / 262.3 | 306.2 / 306.2 | 283.0 |
| QA (166) | 97.0 | 237.8 | 248.2 | 237.1 / 237.9 | 288.0 / 289.5 | 270.9 |
| Code edit (669) | 95.9 | 564.4 | 573.6 | 1089.2 / 1088.2 | 1062.2 / 1060.2 | 896.2 |
| Long context (2,870) | 93.4 | 329.1 | 338.0 | 362.8 / 362.6 | 392.6 / 391.8 | 322.7 |
| Document (4,097) | 93.2 | 203.1 | 219.3 | 187.5 / 187.8 | 216.6 / 216.2 | 185.1 |
| Total | 95.3 | 273.9 | 292.2 | 293.4 / 293.8 | 336.8 / 336.9 | 296.9 |

The 7-node tree cut total request time from 5.566 to 5.281 seconds. At 15,
the two totals fell from 5.254 / 5.257 to 4.695 / 4.704 seconds. The code edit
still needed 16 rounds and accepted 239 drafts. The extra work cost 2.5–2.6%
of decode throughput there. The 31-node tree lost to 15 on every prompt.
It cut story rounds from 57 to 53 but each round cost more. The 31-node outputs
matched the 15-draft chain. A 15-node tree limited to depth 7 reached 292.2,
279.7 and 217.3 tokens/s on story, QA and document. All three differed from
the 7-draft chain at the same positions as the deeper tree.

At depth 15 the selector adds 15 KiB of device storage and 15.94 KiB of pinned
host storage. The verification width also sizes the cache and workspace. On
the story, KV payload was 140.3 MiB for the chain and the 15-node tree and
140.9 MiB for 31 nodes. The planned device total rounded to 17.2 GiB for each.

#### Trees with context lookup

On one RTX 4090 (450 W, Linux, CUDA 13.1), the following runs used the same
five inputs and token limits. Each cell gives decode tokens/s for one run.
**Copy** adds `--lookup-ngram 8 --lookup-draft-tokens 127` to the chain.
**Both** adds the same lookup to the tree. A dagger marks an answer that
differs from plain greedy decoding on this card.

| Prompt | Plain | Chain 7 | Tree 7 | Copy 7 | Both 7 | Chain 15 | Tree 15 | Copy 15 | Both 15 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Story | 56.2 | 148.2 | 159.7 | 145.3 | 156.7 | 149.9 | 167.8 | 148.2 | 165.7 |
| QA | 56.3 | 146.1† | 153.9† | 132.7 | 145.7 | 134.4† | 163.8† | 126.8 | 149.1 |
| Code edit | 55.9 | 356.7 | 367.3 | 1169.6 | 1166.4 | 674.6 | 667.8 | 1292.7 | 1297.3 |
| Long context | 55.0 | 211.1 | 213.9 | 868.8 | 870.9 | 225.6 | 234.2 | 847.3 | 846.7 |
| Document | 55.0 | 130.4 | 141.1 | 124.5 | 132.6 | 117.8 | 142.6 | 114.7 | 139.8 |
| Total | 55.7 | 173.6 | 183.5 | 204.5 | 219.4 | 175.4 | 201.3 | 197.6 | 228.8 |

With lookup, adding the tree increased aggregate throughput by 7.3% at depth 7
and 15.8% at depth 15. The five request times including prefill summed to
9.749 → 9.327 seconds and 9.968 → 9.087 seconds, respectively. Code at depth 7
lost 0.27% and long context at depth 15 lost 0.07%. Most of the speed on these
two requests came from copying. With 15 nodes, the target accepted 238 and 240
copy tokens respectively. Adding lookup to that tree slowed the other three
requests by 1.3–9.0%. The sum of times to first token was 3.5146 seconds
without lookup and 3.5158 with it.

Every tree matched its same-depth chain with the same lookup setting. Without
lookup, QA diverged from plain decoding at token 148 with 7 drafts and 191
with 15. With lookup all 1,280 IDs matched plain at each width on these inputs.
This result does not guarantee agreement on other inputs.

On the story, adding the 127-token lookup to the 15-node tree increased the KV
payload from 140.3 to 144.6 MiB and the planned device total from 17.1 to
17.4 GiB. With lookup, the tree and chain both rounded to 17.4 GiB.

On one RTX 3090 (350 W, Linux, CUDA 13.1), the same five inputs and settings
gave the following decode rates. Each run generated 256 tokens.

| Prompt | Plain | Chain 7 | Tree 7 | Copy 7 | Both 7 | Chain 15 | Tree 15 | Copy 15 | Both 15 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Story | 46.2 | 107.7† | 120.0† | 103.5† | 112.7† | 81.7† | 100.3† | 90.9† | 100.6† |
| QA | 46.1 | 99.8 | 109.9 | 94.7 | 105.2 | 81.4 | 96.0 | 78.5 | 92.5 |
| Code edit | 46.4 | 266.7 | 264.6 | 551.6 | 554.6 | 411.3 | 408.5 | 589.1 | 589.6 |
| Long context | 44.9 | 150.3 | 152.7 | 438.0 | 438.8 | 138.7 | 147.1 | 415.0 | 417.8 |
| Document | 44.1 | 92.6 | 99.1 | 83.1 | 90.9 | 69.9 | 86.2 | 68.1 | 81.1 |
| Total | 45.5 | 123.5 | 132.1 | 137.5 | 149.4 | 103.2 | 121.3 | 117.6 | 134.5 |

With lookup, adding the tree increased aggregate throughput by 8.7% at depth 7
and 14.4% at depth 15. The sum of request times including prefill fell from
17.044 to 16.302 seconds and from 18.623 to 17.261 seconds. All ten rates
increased, by 0.08–19.0%. The smallest differences are single observations.
Without lookup, adding the tree slowed the code edit by 0.81% and 0.66%.
Adding lookup to Tree 7 slowed the story, QA and document by 4.3–8.3%.
At depth 15 it slowed QA and document by 3.7% and 5.9%.

All 20 tree outputs matched the same-depth chains with the same lookup
setting. Only the story differed from plain. Its first different token was
150 at depth 15 without lookup and 104 in the other configurations. The driver
reported some software thermal slowdown samples with at most 268 MiB in use.
It reported none with the model resident. Part of the run overlapped a
download and CPU compilation.

A separate experiment without lookup drafted 15 levels and chose between 7
and 15 nodes before verification. It used the sum of path probabilities
including the root as a token estimate. The tree kept 15 nodes if the ratio
of the estimates reached the assumed ratio of round times.

| Assumed time ratio | RTX 3090 tok/s | RTX 4090 tok/s |
| --- | ---: | ---: |
| Fixed 7 | 132.1 | 183.5 |
| Fixed 15 | 121.3 | 201.3 |
| 1.10 | 125.1 | 198.8 |
| 1.30 | 134.6 | 200.2 |
| 1.50 | 136.2 | 195.7 |

The 1.30 setting matched all five fixed 7 outputs on the 3090 but slowed
the document from 99.1 to 92.0 tokens/s. At 1.50 the story changed.
At 1.10 the story, QA and document changed. On the 4090 all three settings
changed QA and lost to fixed 15 in aggregate. The adaptive rule remains
experimental and has no CLI option.

#### Integer activations with lookup on the RTX 3090

The same five prompts on the 350 W RTX 3090 give the following results with
`--nvfp4-w4a8-int`. Each pair gives W4A16 → W4A8 INT, one observation per
setting. The last two columns include both lookup and the tree. The first
five rows and the total give decode tokens/s. The last two rows sum times
over the five requests and exclude loading.

| Prompt | Plain | Both 7 | Both 15 |
| --- | ---: | ---: | ---: |
| Story | 46.2 → 51.0 | 112.7 → 98.6 | 100.6 → 72.3 |
| QA | 46.1 → 51.0 | 105.2 → 98.9 | 92.5 → 68.8 |
| Code edit | 46.4 → 50.5 | 554.6 → 784.4 | 589.6 → 824.1 |
| Long context | 44.9 → 49.3 | 438.8 → 568.2 | 417.8 → 492.3 |
| Document | 44.1 → 49.2 | 90.9 → 82.4 | 81.1 → 60.5 |
| Total | 45.5 → 50.2 | 149.4 → 141.1 | 134.5 → 103.8 |
| Time to first token (s) | 7.684 → 6.276 | 7.768 → 6.342 | 7.781 → 6.347 |
| Model time (s) | 35.679 → 31.679 | 16.302 → 15.376 | 17.261 → 18.628 |

W4A8 INT accelerated plain decode on all five inputs. With the tree it
accelerated code and long context but slowed the other three by 6.0–28.1%.
The shorter prefill still reduced total model time at depth 7. Changing
precision changed the story, QA and document outputs in all three columns.
At W4A8 INT both tree settings also differed from plain W4A8 INT on those
same tasks. Code and long context matched across all six configurations.

#### Comparison with Loopy on 120 prompts

The [Loopy evaluation builder](https://github.com/itsthecsguy/loopy/blob/3aa4200226577c631d4b8bba872f059c1732b044/bench/build_glimmer_eval_prompts.py)
takes 80 first turns from MT-Bench, 20 CanItEdit tasks and 20 CNN/DailyMail
articles in source order. The NInfer-all run on one RTX 5090 (575 W, Linux,
CUDA 13.4) used the same text and formatting, including the initial
`<|begin_of_text|>` token. All 120 prompt lengths matched the
[Wave 4.5 log](https://github.com/itsthecsguy/loopy/blob/4c97a189c31a3ee24be5e6b6de74e954a97644db/bench/results/glimmer_loopy_5090_v45_eval.json).
The log omits input token IDs, so the exact input sequences remain unverified. The NInfer-all
harness used one resident Engine per column, one request at a time, no context
reuse, 4,096 context, zero answer reserve, greedy sampling and a limit of 1,024
new tokens. It used the NVFP4 target and assistant with F16 KV. The Blackwell
target uses FP4 activations for MLP projections from nine rows up and
BF16 below that threshold. The attention projections and head use BF16.
Loopy used Q4_K weights with INT8 activations on both models.
Both 15 matched the Loopy output IDs on 2 of 120 requests. The rates
compare complete configurations and do not measure answer quality.

The four rate columns divide the number of generated tokens after the
first by the sum of decode times in seconds. The last two columns count
generated sequences that matched the plain NInfer-all token IDs. **Tree 7**
uses seven drafts and seven nodes. **Both 15** uses 15 drafts,
15 nodes and the 127-token context lookup above. The published Loopy Wave 4.5 rate
includes the first token of each request (411.9 tokens/s). The table applies
the same exclusion to both engines.

| Set | Plain | Tree 7 | Both 15 | Loopy 4.5 | Tree 7 = plain | Both 15 = plain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MT-Bench | 96.15 | 267.65 | 301.65 | 357.62 | 10/80 | 0/80 |
| CanItEdit | 95.42 | 335.01 | 414.04 | 507.35 | 3/20 | 0/20 |
| CNN/DailyMail | 94.79 | 434.81 | 678.82 | 666.06 | 11/20 | 4/20 |
| All | 95.79 | 297.86 | 352.32 | 411.49 | 24/120 | 4/120 |

Both 15 decoded 114,410 tokens after the first in 324.74 seconds versus
114,283 in 277.73 seconds for Loopy. Including the first tokens gives
114,530 and 114,403 respectively. Both 15 trailed Loopy by 14.4% overall.
NInfer-all was faster on 8 requests (2, 0 and 6 respectively). The largest
loss was 37.2% on `edit_016`. The largest gain was 647.3% on `sum_017`, where
NInfer-all accepted 1,000 copied tokens in an output of 1,024. Loopy accepted
85 in an output of 810. On summaries, 14 requests were slower. NInfer-all
generated more tokens there (19,780 versus 19,309) and took slightly longer
to decode them (29.11 versus 28.96 seconds).

Dividing output tokens after the first and total decode time by the reported
verification count gives 5.37 tokens and 15.24 ms per verification in NInfer-all,
against 5.60 and 13.61 ms in Loopy. This includes other work in the decode loop.
On MT-Bench and code, Loopy got more tokens per verification and spent less
time per verification. On summaries, NInfer-all accepted 10,716 copied tokens
against 7,084. The published run also used a different tree policy. These logs
cannot isolate the cost of the weight format, tree policy or individual kernels.

The limit mattered. Both 15 produced at least one token addressed to the
user in 37 of 120 requests, Tree 7 in 33 and Loopy in 41. Only 29, 21 and 30
respectively reached the end of the user turn. In 82, 86 and 79 requests
respectively, all 1,024 tokens went to the first reasoning message including
its header. The counts use the Muse recipient and end markers in the
generated token IDs.

In `sum_013`, `sum_015`, `sum_017` and `sum_018`, both NInfer-all modes
repeated a prefix of the request in the reasoning channel through the
limit, ignoring whitespace. This includes the two exact output matches
between Both 15 and Loopy. On those two, Both 15 reached 2,250 and 2,782
tokens/s against 3,335 and 4,127 for Loopy. On `sum_017`, the largest
speed gain, Loopy finished an answer and NInfer-all did not.

Both tree configurations decoded faster than plain on every request.
Compared with Tree 7, Both 15 gained 18.3% in aggregate and won 109 of
120 comparisons. Per-request changes ranged from −34.9% to +455.8%.
The width and lookup both changed. For outputs that differed from plain,
the median first differing token was 416 for Tree 7 and 80.5 for Both 15.
Only the four repeated prefixes above matched plain in Both 15. The Loopy
log marks all 120 outputs as matching its own plain route. It does not
include the plain ID sequences for an independent check.

The later [Loopy Wave 5.6 log](https://github.com/itsthecsguy/loopy/blob/a08324df2dafb5c5fad9bf020375484bc1e57c27/bench/results/glimmer_loopy_5090_eval_w56.json)
has the same prompt lengths and all 114,403 output IDs as Wave 4.5. Excluding
first tokens, it reached **433.30 tokens/s** in 263.75 seconds (377.86 on
MT-Bench, 529.53 on CanItEdit and 693.09 on CNN/DailyMail). Its published
433.8 includes first tokens. Five prompts slowed down from Wave 4.5, by up
to 7.5% on `sum_013`. The number of verifications fell from 20,400 to
20,072. Reported target time per verification fell from 12.24 to 11.78 ms
and draft time from 1.35 to 1.33 ms. The number of accepted lookup tokens
fell from 17,758 to 17,595.

Against Wave 5.6, the same Both 15 run trailed by 18.7% overall and won
six comparisons, all summaries. Changes ranged from −40.2% on `sum_015`
to +610.2% on `sum_017`, with the answer completion difference above.
The seven-node run with single-token projection order below trailed by
57.1% overall and was slower on all 120 prompts.

#### Matching the verification arithmetic

A diagnostic run took input indices 0, 20, 40, 60, 80 and 100 from the same
list, with no lookup and zero answer reserve. The seven-node tree matched
the seven-token chain on all six, at 277.1 versus 257.3 tokens/s. Neither
matched plain on any of the six. Changing the plain linear projections to
the same eight-row tile improved agreement to one of six.

Forcing the 16-row projection tile for widths up to 16 and keeping MLP
activations in BF16 over that range gave identical IDs for the 15-node tree
and **that modified plain run** on all six. It did not recover the original
plain answers. Only one of the six modified plain answers matched the
original. The modified tree changed all six answers against the original
15-node tree. The trade was 322.1 → 289.9 tokens/s for the tree and
96.0 → 89.4 for plain. This experiment changes both precision and summation
order and does not establish a general equivalence. It is not a runtime option.

To leave room for a visible answer, keep the default
`--thinking-answer-reserve`. On every twentieth input starting at the first,
this reserved up to a third of the 1,024-token limit. With Both 15 the six
requests then produced visible text in six cases instead of two. Three
finished the user turn instead of two. They generated 5,378 tokens instead
of 5,680 and took 15.86 instead of 17.71 seconds including prefill.
The writing request slowed from 224.6 to 222.4 tokens/s. This check changes
the generation policy and is separate from the comparison with Loopy.

#### Single-token projection order

Use `--draft-gemv-order` to make target verification use the same NVFP4
projection sums as one-token decode. For greedy generation, add the following
options to `ninfer` or `ninfer-serve`.

```bash
--spec dflash2 --draft-tokens 7 --draft-tree 7 --draft-gemv-order
```

This requires one GPU, one slot, unsealed F16 KV and an NVFP4 target with
W4A16 decode. It does not support INT4 targets, integer W4A8 decode or
adaptive MTP. Only the target's verification projections change. Prompt
processing and the drafter retain their configured routes. The verifier
keeps BF16 activations even where Blackwell would quantize them to FP4.
On Turing and newer GPUs, each warp reuses weights across token rows while
keeping the single-token kernel's four FP32 sums per lane and its reduction
order. Longer copies run in groups of 16 with a separate tail. On Pascal and
Volta, the verifier uses the same small-column projection as one-token decode
in groups of up to eight. The option costs throughput against
normal batched verification. It does not promise identical text across
devices, sampling policies or prompt configurations.

On the full [120 prompts](#comparison-with-loopy-on-120-prompts),
the seven-node tree in single-token order reproduced **all 115,147
generated token IDs** from plain decoding. This used the same request
settings as the comparison above, with no lookup and zero answer reserve.
A second 575 W RTX 5090 ran the ordered verifier on CUDA 13.4. The plain
column uses the original run. Repeating every twentieth plain request
on the second host reproduced all 5,432 IDs at 96.04 versus 96.00 tokens/s.

| Set | Plain tok/s | Ordered tree 7 tok/s | Identical sequences | User text | Finished user turn |
|---|---:|---:|---:|---:|---:|
| MT-Bench | 96.15 | 166.38 | 80/80 | 27 | 19 |
| CanItEdit | 95.42 | 211.46 | 20/20 | 4 | 1 |
| CNN/DailyMail | 94.79 | 274.88 | 20/20 | 2 | 2 |
| All | 95.79 | 185.90 | 120/120 | 33 | 22 |

The ordered tree decoded 115,027 tokens after the first in 618.77 seconds.
It beat plain on all 120 requests (+15.8% to +275.9%). Total request time
including prefill fell from 1,208.05 to 626.22 seconds. The 1,024-token
limit cut off 98 responses. The rates include reasoning and repeated text.

The ordered tree was slower on every input than standard Tree 7, Both 15
and Loopy. Its aggregate deficits were 37.6%, 47.2% and 54.8%. It averaged
4.10 tokens and 22.03 ms per verification against 4.09 and 13.72 ms for
standard Tree 7. The two trees accepted similar numbers of tokens per round.
The ordered projection cost more time. The Loopy log reports 5.60 tokens
and 13.61 ms per verification with different weights, activations, tree
and lookup. Only two generated sequences matched across engines.

On the six diagnostic requests above, the following runs used the same
settings on one 575 W RTX 5090 with CUDA 13.4. The tree budget equaled the
draft count. Only the last row enabled lookup (8-token match, up to 127
drafts). The range compares each request's decode rate with plain. The
time column sums request times including prefill. Standard tree 15
finished one user turn with nonempty text. Each other setting finished two.

| Target verification | Decode tok/s | Total seconds | Same IDs as plain | Per-request rate vs plain |
|---|---:|---:|---:|---:|
| Plain | 96.12 | 56.78 | 6/6 | — |
| Standard, tree 7 | 278.14 | 20.21 | 0/6 | +106% to +378% |
| Standard, tree 15 | 322.07 | 19.21 | 0/6 | +136% to +627% |
| Single-token order, tree 7 | 166.26 | 32.98 | 6/6 | +25% to +191% |
| Single-token order, tree 15 | 118.84 | 46.01 | 6/6 | −16% to +171% |
| Single-token order, tree 15 and lookup | 111.68 | 48.94 | 6/6 | −17% to +157% |

The three single-token-order runs each reproduced all 5,432 generated IDs.
With this order, fifteen nodes lost to seven on all six requests. With 15 nodes, lookup
accepted 1,026 tokens in 23 rounds but reduced the aggregate rate.
These six requests do not estimate the rate on all 120.

A separate check held the history fixed after a 127-token prefix. At
widths 2, 4, 7, 8 and 16 the standard verifier differed from single-token
decode on 52.9%, 25.9%, 30.6%, 34.8% and 95.2% of BF16 logits respectively.
The largest absolute difference was 1.546875 at 16. The top token agreed
at every position. With the GEMV order all logits agreed. Forcing the
eight-row MMA tile on **both** plain and tree calls through width eight
also aligned all six generated sequences with each other, but none with
the original plain run. The one-of-six result above changed only plain.

#### Ordered verification on Ampere and Ada

The same six prompts, greedy policy, zero answer reserve, 4,096-token
context and 1,024-token generation limit give the following decode rates.
Both cards use the Linux CUDA 13.1.1 SM86 build, one F16 slot and the
NVFP4 model with DFlash2. The tree budget equals the draft count. There
is no lookup. Each rate counts all generated tokens after the first in
each request and divides by the sum of decode times.

| GPU | Plain | Standard tree 7 | Ordered tree 7 | Ordered tree 15 |
|---|---:|---:|---:|---:|
| RTX 3090, 350 W | 46.64 | 131.60 | 56.23 | 39.25 |
| RTX 4090, 450 W | 56.03 | 176.92 | 116.04 | 83.91 |

Both ordered trees reproduced all 5,688 IDs on the 3090 and all 5,882 on
the 4090. Standard tree 7 matched none of the six sequences on either GPU.
Each setting finished two user answers. On the 3090 ordered tree 7 lost
to plain on two prompts, by up to 9%. Ordered tree 15 lost on four, by up
to 42%. The larger tree was slower than ordered tree 7 on all six requests
on both cards.

On Turing and newer GPUs, for a partial group of 16 the ordered verifier launches only the blocks
needed for the remaining rows. A block reads a weight once for up to
eight rows. Full groups of eight and sixteen keep their own kernels.
In an isolated test across the five projection shapes, widths 2–5, 7,
9, 12, 13 and 15 were 1.016–5.606× as fast as the previous masked
16-row kernel on the 3090, 1.003–4.672× on the 4090 and 1.045–4.949×
on a 600 W RTX PRO 6000 Blackwell Workstation Edition (CUDA 13.4.3,
SM120a). These are ratios of median CUDA event times over eight samples
of three calls with warm buffers.

The following comparison uses the same prompts with a 256-token limit
for trees 4 and 11. Tree 7 is the 1,024-token control. The copy case
uses two document prompts of 4,086 and 63,989 tokens, a 66,560-token
context, a 256-token limit and tree 15 with 8-token lookup and up to
127 drafts. All rows use `--draft-gemv-order`.

| GPU | Tree | Previous tok/s | Current tok/s | Per-request change |
|---|---|---:|---:|---:|
| RTX 3090 | 4 | 25.34 | 50.51 | +97.56% to +99.90% |
| RTX 3090 | 11 | 33.51 | 43.66 | +28.46% to +31.72% |
| RTX 3090 | 7 | 56.23 | 56.21 | −0.77% to +0.73% |
| RTX 3090 | 15 with lookup | 102.42 | 105.79 | +2.85% to +3.64% |
| RTX 4090 | 4 | 54.73 | 100.21 | +81.82% to +84.44% |
| RTX 4090 | 11 | 71.61 | 91.56 | +26.34% to +28.76% |
| RTX 4090 | 7 | 116.04 | 116.74 | +0.08% to +1.10% |
| RTX 4090 | 15 with lookup | 225.85 | 232.58 | +2.96% to +3.01% |

These are single observations per prompt and configuration. The 4090
reported intermittent thermal slowdown. The comparisons at four and
eleven drafts ran in opposite orders. All generated IDs matched the
previous verifier and plain decode up to the same limit. The 256-token
runs stayed in reasoning. Both cards accepted 243 and 239 copies on
the two document prompts. These rates measure generation, including repeated
text. They do not measure finished summaries.

#### Ordered verification on Pascal and Volta

The earlier verifier used a different projection kernel from one-token
decode on both architectures. With synthetic packed weights and BF16 inputs,
21,493,637 of 24,879,872 FP32 words differed on a Tesla P40 and 23,704,281
on a V100. Using the device's one-token product eliminated the differences
on both cards. The maximum relative L2 error against sampled FP64 dots was
2.78 × 10⁻⁷ on the P40 and 8.12 × 10⁻⁷ on the V100.

These are isolated projection rates relative to the earlier ordered
verifier. The Linux tests used CUDA 12.9 at the default power limits.
Each case used the median of eight or nine CUDA event samples, three
products per sample. The five matrices were QKVG, attention output,
gate/up, down and the padded vocabulary head. Width 128 used QKVG only.

| GPU | Widths | Faster cases | Median rate change | Range |
|---|---|---:|---:|---:|
| Tesla P40, 250 W | 2, 5, 8 | 12/15 | +7.6% | −22.0% to +32.5% |
| Tesla P40, 250 W | 9, 12, 15, 16, 17, 33, 128 | 21/31 | +2.7% | −7.2% to +26.2% |
| Tesla V100 SXM2, 300 W | 2, 5, 8, 9, 16, 17, 33, 128 | 20/36 | +3.9% | −50.9% to +39.9% |

The largest loss on both cards was the two-column down projection. On
Pascal, using up to 16 columns also preserved the sums but lost up to
42.6% against the earlier verifier. Eight columns beat 16 on all 31
wider cases in the second test. These measurements do not establish
generation speed or complete response agreement on either card.

#### Shorter proposal vocabulary

The standard DFlash2 head considers the full vocabulary. Adding recent
tokens alone cannot extend its coverage. A separate RTX 5090 experiment
on the same six requests cut the drafter's head to 32,768 rows. It kept the
11,646 distinct IDs generated by plain decoding on the other 114 requests,
then filled the rest with the lowest unused IDs. The second version also
gathered up to 512 unlisted IDs in reverse order of use from the current
anchor and committed history. The target kept every row. Each tree had
as many nodes as drafts. These runs used the normal verification order.
The test did not use a corpus independent of this benchmark.

| Drafts | Full head tok/s | Short head tok/s | Short plus recent tok/s | Per-request change with recent vs full |
|---|---:|---:|---:|---:|
| 7 | 277.37 | 252.16 | 273.37 | −5.6% to +2.2% |
| 15 | 322.38 | 281.22 | 316.68 | −8.07% to +2.28% |

Each shortened head matched all six sequences of the full head with the
same draft count. The short head alone reduced the seven-node rate on
every request (3.8% to 21.0%). It needed 1,658 rounds versus 1,460.
Recent IDs reduced that count to 1,524. With 15 nodes the static subset
reduced rates by 3.0% to 40.3%. Adding recent IDs cut the round count
from 1,523 to 1,353 versus 1,294 with the full head. The extra NVFP4 weights cost
117 MiB for the base and another 1.83 MiB for recent rows. These single
passes include some concurrent host compilation. They do not establish
a speed advantage. The engine retains the full head.

### Cumulative confidence

With one slot and `--spec dflash2`, `--draft-min-joint-p 0.2` multiplies the selector's
conditional probabilities along each proposed prefix, starting at one each round.
These are probabilities among the 16 candidates at temperature one. The product
estimates the confidence in the prefix. It does not predict the target's acceptance
probability exactly. Verification includes the first token that brings the product to
0.2 or less. The target still checks each proposed token. Use a value in [0, 1].
Zero disables the cutoff. Omit `--draft-min-p` and `--adaptive-mtp` with this option.

One run per cell, Linux, CUDA 13.4, RTX 3090 at 350 W, NVFP4 weights,
`--spec dflash2 --draft-tokens 15 --no-draft-probes`, greedy, no lookup, 256 tokens.
The first four inputs use the [formatted prompts below](#longer-copies), F16 KV,
4,096 positions and no answer reserve. The document uses INT8 KV, 65,536 positions
and low effort. The two columns compare an individual floor of 0.5 with a cumulative
floor of 0.2. Both the rule and the threshold differ.

| Prompt | Individual tok/s | Cumulative tok/s | First different output ID |
| --- | ---: | ---: | --- |
| QA | 87.62 | 95.45 | All match |
| Code | 380.37 | 396.68 | All match |
| Postmortem | 149.29 | 154.78 | All match |
| Story | 100.87 | 103.54 | 157 |
| Document | 83.74 | 83.10 | All match |
| All five, 1,275 tokens after the first tokens divided by total decode time | 117.39 | 121.50 | |

Total model time fell from 18.88 to 18.51 s. The story diverged from the uncropped
15-draft run at token 104 with either floor. The document took 7.00 s instead of
6.98 s. A separate check of the final CLI on the story and document reproduced
each policy's IDs, draft counts and round counts. On the story it measured
104.21 and 107.40 tok/s and on the document 84.88 and 83.63, respectively.
Neither floor is on by default.

### Longer copies

With one decoding request, `--lookup-draft-tokens` takes 1 to 127 (default 7).
Sealed KV supports up to 63 because longer calls seal pages before verification ends.
`--draft-tokens` still limits DFlash2 to 15. A match in the context takes priority.
At lookup widths above 15, when the lookup misses and the drafter proposes a full
window, the engine also checks the end of that proposal against the committed
context. A match of at least 12 tokens or the requested n-gram length, whichever
is longer, can extend the proposal. The target checks the combined sequence
within the lookup width and commits only the accepted prefix and its own next token.
A miss or an early rejection can make a wider round slower.

The table uses [Loopy's four formatted prompts](https://github.com/itsthecsguy/loopy/blob/3aa4200226577c631d4b8bba872f059c1732b044/bench/prompts_glimmer.json),
with one `<|begin_of_text|>` before each. Each row gives decode tok/s. The column
headings give **DFlash2 drafts / lookup limit**. Each process generated 256 greedy
tokens, including reasoning, with F16 KV on one RTX 5090 (575 W, Linux, CUDA 13.4).
For each artifact the plain column uses `--spec none`. The aggregate divides the
1,020 tokens after the four first tokens by total decode time. These are single runs.


| Weights | Prompt | Input | Plain | 7 / 7 | 15 / 15 | 15 / 63 | 7 / 127 | 15 / 127 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| NVFP4 | Short QA | 166 | 97.5 | 231.6 | 249.1 | 221.0 | 215.2 | 221.0 |
| NVFP4 | Code | 669 | 96.5 | 596.7 | 1307.1 | 2934.2 | 3253.6 | 3838.0 |
| NVFP4 | Postmortem | 2870 | 93.9 | 553.8 | 816.7 | 1637.6 | 1986.3 | 1900.5 |
| NVFP4 | Story | 178 | 97.4 | 219.1 | 237.6 | 230.0 | 206.0 | 230.0 |
| NVFP4 | **All four** | — | 96.3 | 323.5 | 391.7 | 407.2 | 388.0 | 414.1 |
| INT4 | Short QA | 166 | 85.4 | 126.9 | 72.2 | 83.8 | 133.7 | 83.8 |
| INT4 | Code | 669 | 85.2 | 387.7 | 442.1 | 895.5 | 1130.4 | 1215.0 |
| INT4 | Postmortem | 2870 | 83.1 | 355.8 | 338.3 | 596.9 | 879.3 | 726.1 |
| INT4 | Story | 178 | 85.1 | 121.2 | 70.0 | 73.0 | 120.3 | 72.9 |
| INT4 | **All four** | — | 84.7 | 185.9 | 119.9 | 140.7 | 224.5 | 143.6 |

For the 669-token prompt, 15 / 127 accepted 238 copied tokens in two passes.
The output repeats the prompt in the reasoning channel. This measures copying speed.
It does not measure a completed refactor. The 2,870-token postmortem also generated
a long copy. On these two tasks every column matched the plain output and the
[published token IDs](https://github.com/itsthecsguy/loopy/blob/3aa4200226577c631d4b8bba872f059c1732b044/bench/results/glimmer_loopy_5090_v2.json).
The other two tasks are slower with 15 / 127 than 15 / 15 on NVFP4. Verification
width can change floating-point rounding. With 15 / 127, greedy output first
differed from plain decoding at token 39 (QA) and 8 (story) for NVFP4, and 54
and 9 for INT4. The earlier 15 / 15 setting also differed on those two tasks.
For token-for-token reproduction of the plain path use `--spec none`.

The CLI normally reserves part of the output for the final answer. With that
reserve and a limit of 256, the same prompts tested at 15 / 15 and 15 / 63 gave
353.2 and 348.9 tok/s overall on NVFP4, and 127.5 and 137.3 on INT4.
The command below disables the reserve for comparison with the published test.
Set `TEMPLATE` to a file containing the beginning token and the literal
`prompt` field, without a trailing newline.

```sh
ninfer "$MODEL" --max-context 4096 --prompt . --chat-template "$TEMPLATE" \
  --print-token-ids --temperature 0 --max-new 256 --thinking-answer-reserve 0 \
  --spec dflash2 --draft-tokens 15 --draft-min-p 0 --lookup-ngram 8 --lookup-draft-tokens 127
```

### Separate draft widths on an RTX 5090

For edits that copy most of the input, try a wider context lookup while keeping the model
drafter at seven tokens. An eight-token match then offers up to 15 tokens from the earlier
text. Where no match exists, DFlash2 offers up to seven.

```sh
ninfer-serve "$MODEL" --max-context 65742 --max-concurrency 1 --kv-dtype int8 \
  --spec dflash2 --draft-tokens 7 --lookup-ngram 8 --lookup-draft-tokens 15
```

[2026-12-20.1](https://github.com/iamwavecut/ninfer-all/releases/tag/2026-12-20.1), Linux,
CUDA 13.4, one 575 W RTX 5090, NVFP4 weights. Each configuration ran in its own process,
from left to right, with one request per cell, `cache_prompt: false`, zero reported cache
hits and no draft probability cutoff. Each column gives the maximum DFlash2 and lookup
proposals. Cells give **generated tokens / decode tok/s** from the server timings.
The token count includes reasoning. A single sample cannot resolve small differences.

| Request | Input tokens | 7 / 7 (default) | 7 / 15 | 15 / 15 | 15 / off |
|---|---:|---:|---:|---:|---:|
| Conversation | 164 | 1,107 / 215.5 | 1,076 / 216.2 | 1,200 / 249.9 | 1,200 / 253.3 |
| Generate 200 JSON records | 223 | 7,457 / 542.0 | 6,209 / 532.4 | 7,256 / 937.6 | 7,256 / 955.5 |
| Prose | 148 | 1,120 / 161.6 | 1,120 / 161.3 | 1,178 / 152.4 | 1,178 / 152.2 |
| Arithmetic | 362 | 1,181 / 459.9 | 1,181 / 459.5 | 1,160 / 543.3 | 1,160 / 545.1 |
| Edit one of 52 JSON records | 936 | 808 / 633.0 | 808 / 1,056.7 | 797 / 1,155.8 | 797 / 1,004.1 |
| Summary | 4,097 | 330 / 208.3 | 330 / 208.2 | 304 / 198.5 | 304 / 198.9 |

The first three requests send the [Basalt benchmark token IDs](https://github.com/jesdga95/basalt/tree/a4cfc94f79/data/bench/museglimmer)
directly to `/completion`. Conversation and prose use temperature 0.6 with a 1,200-token
cap. JSON generation uses temperature zero and an 8,192-token cap. The other requests use
`/v1/chat/completions`, low reasoning effort and temperature zero. Their output caps are
3,500 for [arithmetic](#arithmetic-on-one-rtx-3090), 2,300 for the edit and 512 for the
[summary](#document-summaries). All use seed 1, top-p 0.95 and top-k 20.

The edit changes one zone in a compact JSON array. Widening only the lookup reduced decode
rounds from 106 to 60 and request time from 1.40 to 0.89 s. The returned array matched the
expected edit at all four settings. All four generated the same requested 200 records
and returned the correct arithmetic result. Reasoning lengths varied even when the visible
JSON was identical. The sampled replies and the greedy summaries also varied. Wider model
drafts improved JSON generation but reduced prose throughput. The main workspace rose
from 964 to 980 MiB with either width at 15.

For the 200-record task, all four replies ended with the same 6,060 JSON token IDs and
a stop token. The default generated 1,396 preceding tokens, against 148 with the wider
lookup and 1,195 with 15 model drafts. The wider lookup alone brought decode time from
13.76 to 11.66 seconds despite a lower token rate. With 15 model drafts, turning off lookup
reduced the round count from 504 to 482 and decode time from 7.74 to 7.59 seconds.

To reproduce the edit, send this text as a single user message.

```python
import json

rows = [
    dict(sku=f"T-{i:03d}", quantity=(37 * i + 9) % 73, zone="alpha" if i % 2 else "bravo")
    for i in range(52)
]
text = (
    "Replace the zone of T-025 with delta. Return the entire JSON array, in order, "
    "as compact JSON. No commentary or Markdown.\n" + json.dumps(rows, separators=(",", ":"))
)
```

### Target workspace

The attention output expires before the MLP. The gate/up plane and
the down projection's output each coexist with the BF16 product, at
different times. The head runs after the final block releases its
temporary buffers. An assistant that reads only earlier layers needs
no extra FP32 copy of the final norm.

On one 575 W RTX 5090 with CUDA 13.4, accounting for these lifetimes
saved **153.3 MiB** of GPU workspace in both tests. The NVFP4 model
used one slot, F16 KV, a context of 8,192 and prompt chunks of 2,048.
Six greedy requests per setting had 163–2,475 prompt tokens and 32
generated tokens each. The longest request crossed a chunk boundary.

| Setting | Workspace before → after | Decode tok/s before → after | Same IDs |
|---|---:|---:|---:|
| Plain | 661.3 → 508.0 MiB | 97.10 → 97.10 | 192/192 |
| Ordered tree 7 | 910.5 → 757.2 MiB | 279.80 → 278.95 | 192/192 |

The plain comparison ran the earlier build first, the ordered comparison
the smaller allocation first. Individual rates changed by −0.08% to
+0.06% for plain. Ordered decode was slower on all six short requests
(−0.86% to −0.04%). These single runs do not establish a speed gain.
The startup reserve for CUDA graphs and kernel loading is separate.
The tests did not measure maximum context.

### Parallel requests

**Total output tokens per second**, including prompt processing. Each column gives the number
of simultaneous HTTP clients on the same 64-slot server. Bold marks the highest observed rate.

| GPU / clients | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX PRO 6000 Workstation, 600 W | 107.49 | 211.27 | 388.26 | 714.26 | 1251.44 | 1856.43 | **2395.73** |
| RTX 5090, 575 W | 109.34 | 208.17 | 395.93 | 713.78 | 1235.5 | 1761.96 | **2259.54** |
| RTX 4090, 450 W | 61.39 | 108.82 | 202.29 | 345.52 | 528.54 | 597.01 | **631.07** |
| A100 PCIe 40 GB, 250 W | 51.91 | 84.15 | 160.71 | 274.18 | 380.18 | 443.72 | **463.98** |
| RTX 3090, 350 W | 48.9 | 79.05 | 132.79 | 221.97 | 298.66 | 308.51 | **324.82** |
| V100 SXM2 32 GB, 300 W | 18.39 | 37.04 | 67.44 | 123.18 | 178.93 | 229.37 | **231.46** |
| Quadro RTX 6000, 260 W | 26.95 | 47.98 | 17.33 | 30.31 | 57.41 | **74.01** | 21.85 |
| Tesla P40, 250 W | 12.15 | 19.69 | 29.16 | **36.05** | 29.43 | 29.73 | 29.76 |

**Time to first token, p95 in seconds.** Each entry uses the nearest rank among the server's
rounded request times for that group. At low client counts it is the slowest request.

| GPU / clients | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX PRO 6000 Workstation, 600 W | 0.039 | 0.058 | 0.116 | 0.184 | 0.344 | 0.685 | 1.3 |
| RTX 5090, 575 W | 0.044 | 0.089 | 0.129 | 0.208 | 0.395 | 0.763 | 1.5 |
| RTX 4090, 450 W | 0.133 | 0.257 | 0.499 | 0.942 | 1.8 | 3.4 | 6.3 |
| A100 PCIe 40 GB, 250 W | 0.173 | 0.355 | 0.628 | 1.2 | 2.2 | 4.2 | 8.5 |
| RTX 3090, 350 W | 0.276 | 0.536 | 0.98 | 1.6 | 3.1 | 6.0 | 12.0 |
| V100 SXM2 32 GB, 300 W | 0.457 | 0.52 | 1.1 | 1.8 | 3.3 | 6.0 | 12.1 |
| Quadro RTX 6000, 260 W | 1.1 | 2.0 | 3.7 | 6.5 | 12.2 | 24.7 | 53.5 |
| Tesla P40, 250 W | 2.4 | 4.9 | 8.2 | 13.9 | 27.0 | 52.5 | 106.8 |

The 3090 gained 8.8% from 16 to 64 clients while p95 rose from 3.1 to 12 s. The V100 gained
0.9% from 32 to 64 while p95 doubled. The Quadro lost throughput at 4 and 64 clients.
Its drop from 74.01 to 21.85 tok/s at 64 remains unexplained. The P40 peaked at 8 clients.
A separate P40 with application clocks set to 544 MHz instead of 1,303 MHz gave 6.27, 9.17,
11.57 and 13.68 tok/s at 1, 2, 4 and 8 clients. The table excludes that board.

```sh
ninfer-serve "$MODEL" --max-context 1024 --max-concurrency 64 --no-prefix-reuse
```

The server automatically disables drafting above two slots, even for the one-client column.
With prefix reuse the 3090 lacked memory for 64 slots at both 1,024 and 512 tokens per slot.
All cards used the same settings. Some server tests used another unit of the same GPU model
at the same power limit as the document tests.

One group per column sent non-streaming requests to `/v1/chat/completions` on localhost.
Each asked for a C++20 bounded queue with a different case number and capacity. Each had
196 input tokens and used temperature 0. All 1,016 requests reached the 200-token cap,
including reasoning and control tokens. The groups produced 203,200 output tokens in total.
Each group's rate divides its output count by the interval from first
send to last response. Clients did not replace finished requests. All groups reached the
requested number of simultaneous decode slots. These rates apply to short requests only.

The [server data](https://github.com/iamwavecut/ninfer-all/blob/master/docs/performance/muse-glimmer/requests.csv) include elapsed seconds, aggregate rate, rate per client,
median, p95 and maximum first-token latency in seconds, and peak active and decode-ready counts.
The sum of individual decode rates excludes prefill and uses different time intervals.
Of 504 requests repeated in larger groups, 350 returned identical message objects.

#### Concurrent raw completions on a 575 W RTX 5090

Each client sent one distinct raw prompt from the start of the
[120-prompt evaluation](#comparison-with-loopy-on-120-prompts). All groups
used the MT-Bench first turns, including the initial begin-of-text token.
The [Linux CUDA 13.4 release](https://github.com/iamwavecut/ninfer-all/releases/tag/2026-12-21.1)
ran the NVFP4 v4 model with F16 KV and driver 620.70.06. The server used
32 slots of 4,096 tokens for up to 32 clients and 64 slots of 2,048 for 64 clients.

```sh
ninfer-serve "$MODEL" --max-concurrency 64 --max-context 2048 \
  --no-prefix-reuse --spec none --thinking-answer-reserve 0
```

The clients connected on localhost, then sent the requests together to
`/completion` with streaming, token IDs, per-token timings, temperature 0,
`top_k=1` and `cache_prompt=false`. Each group warmed up with 16 tokens.
Each of the three measured runs generated 256 tokens per client.
Throughput counts all generated tokens from first send to last response.
The prompt column gives the median of the three mean times from engine
admission to first token. It excludes time before admission.

| Clients | Total input tokens | Median tok/s | Range, tok/s | Prompt ms | Same IDs as single | Stable across runs |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 163 | 96.25 | 96.24–96.25 | 31 | 3/3 | 1/1 |
| 2 | 350 | 189.07 | 189.06–189.13 | 46 | 3/6 | 2/2 |
| 3 | 546 | 277.98 | 274.10–278.01 | 69 | 5/9 | 2/3 |
| 4 | 727 | 360.91 | 359.72–361.01 | 62 | 6/12 | 2/4 |
| 8 | 1,405 | 671.15 | 671.10–671.62 | 129 | 13/24 | 7/8 |
| 16 | 3,055 | 1,223.48 | 1,217.99–1,226.64 | 211 | 0/48 | 10/16 |
| 32 | 6,205 | 1,850.33 | 1,814.12–1,855.19 | 414 | 3/96 | 28/32 |
| 64 | 13,767 | 2,387.17 | 2,354.42–2,399.25 | 858 | 18/192 | 36/64 |

The [individual runs](https://github.com/iamwavecut/ninfer-all/blob/master/docs/performance/muse-glimmer/streaming.csv)
compare each full sequence of 256 IDs with the corresponding prefix from the
single-request plain NVFP4 evaluation. That reference used a longer output
budget on another 575 W RTX 5090. The last column counts prompts with the
same output in all three runs at that client count. Batch width can change
the arithmetic. For example, the default MLP switches from BF16 to FP4
activations at nine rows.

All 390 default requests reached the cap during reasoning. None emitted user-facing
text. The 99,840 output tokens measure generation capacity. They do not
measure completed answers. A host-side model copy and byte comparison
overlapped the first three groups and ended as the fourth started.

**Scheduling.** With `--decode-rounds-per-prefill 1`, one decode round
separates prompt chunks while both kinds of work are ready. The default
scales the interval with the length of the next prompt step. These groups
ran after the default groups on the same board. The order can affect
the measurements.

| Clients | Median tok/s | Range, tok/s | Prompt ms | Same IDs as corresponding default run |
|---:|---:|---:|---:|---:|
| 32 | 1,873.21 | 1,866.01–1,877.27 | 400 | 85/96 |
| 64 | 2,459.82 | 2,453.53–2,471.08 | 749 | 92/192 |

At 64 clients the shorter interval reduced the wait for the slowest request to start generating.
The median maximum time from admission fell from 1.916 to 1.598 seconds.
These runs change which requests decode together. The default also varied
across runs, so the ID differences cannot all be attributed to the setting.

**Activation precision.** The same NVFP4 weights ran with two explicit
activation settings, each with 64 slots of 2,048 and one timed group
after warmup at each width. Both settings change the model arithmetic.
The comparison uses the first default run for each width. That run used
32 slots for one client, so the one-client rows also differ in capacity.

| Option | Clients | tok/s | Mean prompt ms | Same IDs as default |
|---|---:|---:|---:|---:|
| `--nvfp4-w4a8-int` | 1 | 91.76 | 73 | 0/1 |
| `--nvfp4-w4a8-int` | 64 | 1,009.50 | 2,087 | 4/64 |
| `--nvfp4-w4a16` | 1 | 94.09 | 88 | 0/1 |
| `--nvfp4-w4a16` | 64 | 1,085.56 | 2,218 | 5/64 |

At 64 clients, both settings took more than twice as long as the default
to generate the same number of tokens. The ID counts measure agreement
only. They give no ranking of answer quality.

#### Batched NVFP4 projections

On the RTX 3090, 4090 and 5090, each thread block reuses the same activations
for two groups of 16 output rows at 17 to 64 tokens. This applies to the
FP32 outputs of QKVG, attention output and the vocabulary head. The RTX 3090
and 4090 use it for gate/up and down too. With 33 to 48 tokens these two
cards process 48 columns per block instead of 64. On the RTX 5090 the
block width rounds up to the next multiple of eight. Each output keeps the same order
of addition. The number of warps that split the input stays at four through
32 tokens and two from 33 to 64.

Each cell shows aggregate decode tokens/s before and after the move to
two row tiles. The RTX 5090 column uses 32 and 64 columns per block. The Linux CUDA 13.4.92 builds targeted each card at its default
power limit. The NVFP4 v4 executor used CUDA Graphs, F16 KV, 64 slots of
1,024 tokens and a distinct 128-token prefix per slot. Each step supplied
the same input IDs to both builds. Rates are medians of three groups of
16 steps after four warmup steps. They exclude prefill, sampling and HTTP.
The complete final BF16 logits matched bit for bit at every width on each card.

| Active slots | RTX 3090, 350 W | RTX 4090, 450 W | RTX 5090, 575 W |
|---:|---:|---:|---:|
| 17 | 304 → 415 | 334 → 448 | 1,398 → 1,462 |
| 24 | 394 → 546 | 459 → 607 | 1,890 → 1,971 |
| 31 | 438 → 634 | 544 → 743 | 2,331 → 2,453 |
| 32 | 436 → 644 | 553 → 760 | 2,399 → 2,532 |
| 33 | 266 → 512 | 260 → 544 | 1,936 → 2,242 |
| 40 | 314 → 598 | 312 → 651 | 2,324 → 2,688 |
| 48 | 367 → 682 | 370 → 763 | 2,739 → 3,180 |
| 56 | 422 → 640 | 430 → 685 | 3,124 → 3,594 |
| 63 | 463 → 706 | 480 → 766 | 3,454 → 3,979 |
| 64 | 469 → 715 | 487 → 776 | 3,492 → 4,024 |

A separate RTX 5090 run used the [concurrent raw completions](#concurrent-raw-completions-on-a-575-w-rtx-5090)
workload with 64 slots for both groups. With the two-tile prototype, one
group of 32 clients went from 1,876 to 1,935 tok/s and one of 64 from 2,402
to 2,637 tok/s. Complete token sequences matched for 26 of 32 and 61 of 64
clients. The server can change batch membership between steps. This test
does not isolate the cause of the nine differences. All 96 visible answers
matched in a separate short arithmetic chat test.

#### Intermediate batch sizes on the RTX 5090

A separate run used the same protocol and the same 575 W card for both
builds. It compared two sizes (32 and 64 columns per block) with six
(24, 32, 40, 48, 56 and 64). Rates include all active slots. The complete
final BF16 logits matched bit for bit between builds at each width.
At 25, 32, 57 and 64 active slots both builds used the same tile size.

| Active slots | Two sizes, tok/s | Six sizes, tok/s | Change |
|---:|---:|---:|---:|
| 17 | 1,462.39 | 1,506.19 | +3.00% |
| 24 | 1,971.90 | 2,054.35 | +4.18% |
| 25 | 2,046.18 | 2,041.66 | -0.22% |
| 32 | 2,533.69 | 2,526.04 | -0.30% |
| 33 | 2,242.21 | 2,493.33 | +11.20% |
| 40 | 2,690.01 | 2,959.25 | +10.01% |
| 41 | 2,748.59 | 2,932.27 | +6.68% |
| 48 | 3,182.11 | 3,359.90 | +5.59% |
| 49 | 3,236.24 | 3,339.19 | +3.18% |
| 56 | 3,595.56 | 3,692.73 | +2.70% |
| 57 | 3,674.57 | 3,645.32 | -0.80% |
| 64 | 4,026.20 | 3,994.94 | -0.78% |

Holding token histories fixed across widths gives a different comparison.
When the batch grew from 32 to 33, the split over K changed from four warps
to two. In both builds the final logits changed on all 32 common rows.
The top token changed on nine of them. At each other adjacent pair of
widths in the table, every common row matched. The comparison does not
isolate the contribution of any one projection.

With the same HTTP workload as above, two runs per build gave 1,921 and
1,956 → 1,915 and 1,949 tok/s at 32 clients, and 2,649 and 2,652 → 2,635
and 2,635 at 64. Both sizes use their original tiles at full occupancy.
There was no HTTP gain in these groups. Repeating the original build
matched 28/32 and 57/64 complete token sequences. Repeating the six-size
build matched 28/32 and 55/64. A match at fixed width does not guarantee
identical responses under concurrent arrivals.

### Arithmetic on one RTX 3090

The [P2 prompt](https://github.com/alesha-pro/Strata/blob/3ab42c3f42caae9b621348fddaffc254471c1150/engine/src/glimmer15/tests/test_serve_e2e.py#L21-L32)
asks for a closed form, a sum and a remainder. Each NInfer run read 362 tokens with no
prefix reuse. All eight stopped naturally with the correct final integer, 258454.
The test did not grade the derivations.

Linux [2026-12-19.11](https://github.com/iamwavecut/ninfer-all/releases/tag/2026-12-19.11),
CUDA 12.9, one 350 W RTX 3090, base NVFP4 weights and FP16 KV. Each case used a fresh process,
a 12,288-token context, greedy decoding and at most 3,500 new tokens. Reasoning effort was
`low` except for the last row. Lookup uses eight tokens. All explicit widths omit lookup
unless marked. The W4A8 INT row uses `--nvfp4-w4a8-int`, which changes the arithmetic.

| Setting | Output tokens | Decode tok/s | Draft rounds | Tokens/round | ms/round | Model time (s) |
|---|---:|---:|---:|---:|---:|---:|
| No drafts | 1189 | 46.2 | — | — | — | 26.1 |
| 7 + lookup (automatic) | 1452 | 168.3 | 246 | 5.90 | 35.05 | 9.0 |
| 7 | 1452 | 166.4 | 237 | 6.12 | 36.79 | 9.1 |
| 15 | 1444 | 189.4 | 164 | 8.80 | 46.46 | 8.0 |
| 15 + lookup | 1444 | 186.5 | 166 | 8.69 | 46.61 | 8.1 |
| 15 / 0.7 | 1444 | 188.5 | 181 | 7.97 | 42.29 | 8.0 |
| 15, W4A8 INT | 1120 | 158.5 | 122 | 9.17 | 57.87 | 7.4 |
| 15, xhigh effort | 2979 | 150.2 | 415 | 7.18 | 47.78 | 20.2 |

The two per-round columns divide the output count after the first token and the decode
time by the number of draft rounds. They include the cost of five fallback steps per request.
The model time includes prefill. The fastest decode and shortest request differ because
output lengths vary. For the 15-draft row, use the P2 text in a single user message.

```sh
ninfer "$MODEL" --messages "$P2" --max-context 12288 --temperature 0 --max-new 3500 \
  --reasoning-effort low --spec dflash2 --draft-tokens 15 --draft-min-p 0
```

A separate Nsight Systems trace of that row produced 1,444 tokens in 164 draft rounds
at 185.5 tok/s. The verification graph spent 5.750 of 6.436 s of kernel time in
`nvfp4_a16_sliced_k_mma_kernel`. The draft graph spent 0.769 of 0.995 s there.
Together that kernel accounted for 87.7% of the summed kernel durations in those two graphs.
This share excludes CPU work, prefill and other graphs.

### Matrix formats


Each row below is one greedy `ninfer` request with a document of the given length and 128 new tokens
(`--max-context 65536 --temperature 0`), on the base artifact with the build that added the family
(2026-12-19), except the RTX 4090 and RTX 3090 rows: a later build of the same day with
`--fast-prefill`. Every card ran at its default power limit. The first token and the prompt rate are
from the request without drafts. The last column uses 4 drafts with context lookup
([Drafting](#drafting)), measured with a later build of the same day; the Tesla V100 and Quadro RTX
6000 values are from the earlier default, which verified the drafts through the first at or below
0.7 (`--draft-min-p 0.7`) and gave the selector the head's logits times output_multiplier, and so
are the comparisons below that name 4 drafts with lookup.

| Card | Matrices | Input tokens | First token | Prompt tok/s | Decode tok/s | 4 + lookup, tok/s |
|---|---|---:|---:|---:|---:|---:|
| RTX 5090, 600 W | W4A4 MLPs (default) | 4,097 | 0.42 s | 9,800 | 117.1 | 267.9 |
| | | 64,000 | 8.0 s | 7,970 | 109.0 | 234.5 |
| | `--nvfp4-w4a16` | 4,097 | 1.1 s | 3,590 | 116.4 | — |
| | `--nvfp4-w4a8-int` | 4,097 | 1.0 s | 3,910 | 111.4 | — |
| | | 64,000 | 17.7 s | 3,620 | 103.9 | — |
| RTX 4090, 450 W | W4A16 (default) | 4,097 | 1.7 s | 2,370 | 68.2 | 152.6 |
| | | 64,000 | 28.9 s | 2,210 | 65.0 | 143.2 |
| | `--fast-prefill` | 4,097 | 1.3 s | 3,050 | 68.1 | 152.6 |
| | | 64,000 | 22.7 s | 2,820 | 65.0 | 158.1 |
| RTX 3090, 350 W | W4A16 (default) | 4,097 | 2.9 s | 1,400 | 54.6 | 96.5 |
| | | 64,000 | 49.6 s | 1,290 | 49.2 | 99.6 |
| | `--nvfp4-w4a8-int` | 4,097 | 3.1 s | 1,340 | 59.9 | — |
| | | 64,000 | 52.7 s | 1,210 | 53.6 | — |
| Tesla V100-SXM2 32 GB, 300 W | W4A16 (default) | 4,097 | 3.8 s | 1,080 | 20.7 | 39.3 |
| | | 64,000 | 62.9 s | 1,020 | 20.3 | 36.6 |
| Quadro RTX 6000, 250 W | W4A16 (default) | 4,097 | 15.7 s | 260 | 28.0 | 32.2 |
| | | 64,000 | 254.1 s | 252 | 25.8 | 27.8 |

On the RTX 3090 `--nvfp4-w4a8-int` adds 9 to 10% to the decode rate and 4 to 6% to the time to
the first token, for +0.027% perplexity ([above](#numerical-checks)); on the RTX 5090 it is slower
than the default in both.

The Tesla V100 (CUDA 12.9) and Quadro RTX 6000 (CUDA 13.4) rows are from a later build of the same
code in which Volta and Turing widen NVFP4 weights with FP16 arithmetic, bit for bit as before.
Without it the V100 decoded the 4,097-token document at 7.9 tok/s (14.8 with 4 drafts and lookup)
and the Quadro reached its first token in 45.4 s, with the same text. For the Tesla P40, see the [document](#document-summaries) and [server](#parallel-requests) tables.

`--embedding-residency host` leaves the token table's 722 MiB to the KV cache and the drafter: the
GPU holds 13.9 GiB of weights instead of 14.6 GiB and has 0.7 GiB more free after startup. The text
is the same, and every rate stays within 0.6% of the device table's. On an RTX 5090 (575 W) the
4,097-token document prefills at 9,380 against 9,390 tok/s and decodes at 116.0 tok/s with either
table, the 64,000-token one at 7,530 against 7,570 and 107.1 against 107.2 tok/s, and 4 drafts
with lookup decode at 205.6 against 204.8 tok/s. On an RTX 3090 (350 W): 1,400 against 1,390 and
54.5 against 54.2 tok/s, 1,280 against 1,290 and 49.0 tok/s with either table, and 84.1 against
83.8 tok/s.

One-token steps and drafted verifications of up to 16 rows at Muse Glimmer's K (4,096, 6,656 and
19,968) run schedules built for that K: a GEMV for one token, a two-token SIMT kernel for two, the
sliced-K MMA with K known for 3 to 8, and its 16-token tile with K known for 9 to 16. Against the
sliced-K MMA with K read at run time, which they replaced, the RTX 3090 decodes at 55.9 against
31.5 tok/s without drafts and 83.3 against 62.7 with 4 drafts and lookup; the RTX 5090 at 117.1
against 112.8 and 208.6 against 203.0, the prompt rate unchanged on both (4,097 tokens). With 8 and
15 DFlash2 drafts a round (`--spec dflash2 --draft-tokens 8` or `15`, 512 greedy tokens after the
4,097-token document), the 16-token tile with K known decodes at 94.6 against 93.7 and 86.3 against
86.2 tok/s on an RTX 3090, 181.5 against 179.9 and 178.5 against 176.5 on an RTX 4090, and 303.7
against 302.2 and 274.7 against 274.4 on an RTX 5090, the text unchanged; eight K-warps a CTA or
one CTA an SM were slower on all three cards, by up to 60% in a microbenchmark.

Both sliced-K routes with K known stage two 16-row tiles a CTA, at two CTAs an SM, and load each
k-step's activation fragments once for both tiles; every row's sums keep their order, so the
output is unchanged. With 4, 8 and 15 drafts a round (same document and tokens), they decode at
106.3, 109.8 and 104.1 against 95.4, 96.2 and 86.8 tok/s on an RTX 3090, 157.4, 180.3 and 186.4
against 152.7, 181.4 and 178.1 on an RTX 4090, and 275.7, 309.1 and 290.2 against 271.2, 303.6 and
274.6 on an RTX 5090, the text unchanged. Three stages a CTA with one row tile were slower than two
row tiles in eight of the nine runs, by up to 19%. Four row tiles decoded at about half the rate on
the RTX 3090 and 23 to 35% slower on the RTX 4090; on the RTX 5090 they were 6% slower to 9%
faster, the fastest at 15 drafts. Other K-warp counts were 4% slower to 4% faster and changed the
sums' order.

### Packed BF16 verification on RTX 30 and 40

For 3 to 16 rows, the two-tile NVFP4 kernels in the `sm_86` and `sm_89` builds widen each
E2M1 pair and its E4M3 scale in BF16 registers. Their product is exact in BF16. The kernels
keep the FP32 reduction order and read the original weight layout. The single-token path,
two-token path and wider prompt products use their existing conversions.

Rates below compare the scalar expansion in `98f99ac00f` with the packed expansion, in tok/s.
Both builds used the same Linux host for each pair, the published NVFP4 artifact with DFlash2,
and CUDA 13.1 on the RTX 3090 (350 W) or 13.0 on the RTX 4090 (450 W). Each run started a fresh
CLI process with `--temperature 0 --reasoning-effort low --print-token-ids`. One run per arm in the tables below,
alternating which ran first. All generated IDs and output bytes matched within each of the
18 pairs on each card (6,964 tokens on the 3090 and 6,709 on the 4090, per arm).
The comparison is within each card and configuration. It does not measure changes in quality
between KV formats.

The [arithmetic problem](#arithmetic-on-one-rtx-3090) has a 3,500-token output limit and the
[document summaries](#document-summaries) have limits of 512 and 128 tokens. The default uses
7 drafts with lookup. The 15-draft runs use `--spec dflash2 --draft-tokens 15 --draft-min-p 0`.
KV is F16.

| Input | Drafts | 3090 prompt | 3090 decode | 4090 prompt | 4090 decode |
|---|---:|---:|---:|---:|---:|
| Arithmetic, 362 | 7 | 989.4 → 983.4 | 164.0 → 197.2 (+20.2%) | 1,900 → 1,840 | 255.3 → 271.3 (+6.3%) |
| Arithmetic, 362 | 15 | 988.4 → 985.0 | 183.8 → 219.0 (+19.2%) | 1,950 → 1,950 | 356.7 → 384.8 (+7.9%) |
| Summary, 4,097 | 7 | 1,030 → 1,020 | 76.7 → 91.6 (+19.4%) | 2,470 → 2,470 | 123.2 → 130.8 (+6.2%) |
| Summary, 4,097 | 15 | 1,010 → 1,010 | 59.7 → 71.2 (+19.3%) | 2,460 → 2,460 | 115.1 → 123.7 (+7.5%) |
| Summary, 64,000 | 7 | 852.6 → 814.6 | 46.4 → 45.9 (-1.1%) | 2,320 → 2,310 | 88.9 → 93.1 (+4.7%) |
| Summary, 64,000 | 15 | 763.1 → 787.7 | 27.5 → 31.0 (+12.7%) | 2,300 → 2,300 | 72.1 → 75.5 (+4.7%) |

The RTX 3090 reported thermal throttling during the 64,000-token workload. For this input,
a second pass reversed the order of the two builds for each draft count. The output IDs and
bytes matched the first pass. Both passes are shown because the order affects the comparison.

| Input | Drafts | 3090 prompt, second pass | 3090 decode, second pass |
|---|---:|---:|---:|
| Summary, 64,000 | 7 | 708.5 → 765.3 | 33.9 → 39.6 (+16.8%) |
| Summary, 64,000 | 15 | 703.8 → 738.6 | 26.0 → 28.8 (+10.8%) |

The other KV formats use the same arithmetic prompt with default drafting and a 256-token limit.

| `--kv-dtype` | 3090 prompt | 3090 decode | 4090 prompt | 4090 decode |
|---|---:|---:|---:|---:|
| `int8` | 955.4 → 956.1 | 149.6 → 188.7 (+26.1%) | 1,910 → 1,930 | 230.6 → 244.6 (+6.1%) |
| `fp8` | 958.8 → 955.0 | 155.6 → 183.3 (+17.8%) | 1,850 → 1,910 | 242.5 → 255.9 (+5.5%) |
| `mxfp8` | 961.5 → 960.7 | 143.4 → 173.0 (+20.6%) | 1,880 → 1,870 | 257.5 → 271.8 (+5.6%) |
| `rk8v4` | 963.2 → 959.1 | 148.2 → 178.0 (+20.1%) | 1,880 → 1,930 | 246.8 → 261.9 (+6.1%) |
| `k8v4` | 961.8 → 962.8 | 164.7 → 194.1 (+17.9%) | 1,900 → 1,940 | 241.7 → 255.7 (+5.8%) |
| `nvfp4` | 960.8 → 962.9 | 160.9 → 190.3 (+18.3%) | 1,930 → 1,870 | 237.7 → 250.4 (+5.3%) |
| `rk4v4` | 966.0 → 962.8 | 152.3 → 180.4 (+18.5%) | 1,920 → 1,880 | 238.8 → 252.5 (+5.7%) |
| `rk4v4-e8` | 962.2 → 954.1 | 161.0 → 190.7 (+18.4%) | 1,850 → 1,910 | 254.4 → 268.1 (+5.4%) |
| `rk2v4-e8` | 966.8 → 957.0 | 151.2 → 181.1 (+19.8%) | 1,850 → 1,940 | 217.6 → 229.9 (+5.7%) |
| `sk4v4` | 961.5 → 949.8 | 155.6 → 185.5 (+19.2%) | 1,830 → 1,840 | 259.2 → 273.3 (+5.4%) |
| `sk4v2` | 962.5 → 957.9 | 170.0 → 200.0 (+17.6%) | 1,910 → 1,900 | 273.0 → 287.4 (+5.3%) |
| `sk2v2` | 957.8 → 958.8 | 156.2 → 185.4 (+18.7%) | 1,880 → 1,830 | 247.7 → 261.7 (+5.7%) |

The prefill measurements include both gains and slowdowns. These samples do not resolve
small differences. The kernel change targets decode and verification.

### NVFP4 prompt projections

The A16 route on an RTX 3090 (82 SMs) or RTX 4090 (128 SMs) expands pairs of weights in
BF16. For the four FP32 projections below, it stages one activation tile at a time at 512,
1,024, 2,048 and 4,096 tokens. This reduces shared memory per block and keeps the FP32 sum
order. Other widths keep their previous schedules. Decode and the optional integer route use
separate kernels.

Reduction in median projection time against the two-stage schedule, in percent. Linux,
CUDA 13.4.92, stock 350 W and 450 W respectively. Each cell compares eight alternating pairs
of three calls after warmup, with the same synthetic packed weights and BF16 inputs.
All FP32 outputs matched bit for bit. These measurements cover individual projections.
Gate/up runs at most 512 tokens per call in the model.

| GPU | Tokens | QKVG | Attention output | Gate/up | Down |
|---|---:|---:|---:|---:|---:|
| RTX 3090 | 512 | 5.3% | 4.9% | 7.6% | 5.9% |
| RTX 3090 | 1,024 | 6.7% | 7.0% | — | 7.4% |
| RTX 3090 | 2,048 | 7.6% | 6.9% | — | 7.3% |
| RTX 3090 | 4,096 | 8.6% | 7.8% | — | 6.6% |
| RTX 4090 | 512 | 3.7% | 1.0% | 6.1% | 4.7% |
| RTX 4090 | 1,024 | 6.2% | 5.2% | — | 6.2% |
| RTX 4090 | 2,048 | 7.4% | 6.5% | — | 6.5% |
| RTX 4090 | 4,096 | 8.2% | 7.9% | — | 7.0% |

For the controls at 128 and 513 tokens, which retain the original schedule, median time
changes ranged from −1.9% to +1.6% on the RTX 3090 and −0.3% to +0.4% on the RTX 4090.
The RTX 3090 reported a thermal slowdown in one of 19 samples during part of the paired run.

The CLI comparison below uses the previous two-stage schedule and the one-stage schedule
on Linux with CUDA 13.4.92 at the same power limits. Each cell gives the mean of two
runs per schedule in ABBA order. Each run starts a fresh process, reads the full document
and generates 128 tokens with greedy sampling, low reasoning effort, INT8 KV and up to
seven DFlash2 drafts. The context limits were 8,192 and 65,536 tokens. Time to first token includes prompt preparation and
excludes model loading. All four runs per workload and card returned identical token IDs
and text.

| GPU | Input tokens | First token, s | Prefill tok/s | Decode tok/s | Total request, s |
|---|---:|---:|---:|---:|---:|
| RTX 3090 | 4,097 | 3.841 → 3.713 | 1,067 → 1,104 | 84.8 → 84.4 | 5.339 → 5.218 |
| RTX 3090 | 64,000 | 66.208 → 63.314 | 967 → 1,011 | 67.5 → 67.3 | 68.090 → 65.202 |
| RTX 4090 | 4,097 | 1.734 → 1.699 | 2,368 → 2,417 | 114.9 → 114.8 | 2.839 → 2.805 |
| RTX 4090 | 64,000 | 28.860 → 27.919 | 2,220 → 2,294 | 99.4 → 99.4 | 30.137 → 29.197 |

All eight pairs reached the first token sooner. Mean decode throughput changed by −0.45%
and −0.27% on the RTX 3090 and by −0.09% and +0.03% on the RTX 4090, in input length order.
These short generations do not establish a decode speedup.

The fast prefill comparison below predates the one-stage schedule.

### Fast prefill

`--fast-prefill` on an Ada card (`sm_89`) runs a prompt pass's NVFP4 block matrices on the int8
tensor cores, as `--nvfp4-w4a8-int` runs every pass, and leaves decode, verification and the head
on their routes: an RTX 4090 reached the first token of the 64,000-token document in 22.7 s
instead of 28.9 s (table above), with 44 MiB more workspace. A pass of 64 rows or fewer, such as
the span that closes the reasoning or a short turn, keeps the default routes: the int8 kernel pads
its token tile to 128 columns, and on the RTX 4090 a pass of 16 rows took 55.8 ms on it against
22.9 ms, of 64 rows 64.6 ms against 61.0 ms, and of 80 rows 58.5 ms against 83.1 ms (one
perplexity window a pass). Over 63,260 tokens of WikiText the
mean NLL went from 1.795575 to 1.795883 (+0.017%). Other cards keep their routes: on an RTX 3090
the int8 prompt passes took 52.7 s against the default's 49.6 s (three runs each, within 1%), and
Blackwell's W4A4 MLPs are faster than both ([quality trades](https://iamwavecut.github.io/ninfer-all/docs/maintainer/quality-trade-experiments.html#fast-prefill)).

### GSQ-RCO IQ3_XXS

ISTA-DASLab's build stores the text model in 3.00 bits a weight on average: twelve ggml formats
from IQ1_S to Q4_K chosen matrix by matrix, Q8_0 for every key and value matrix and an IQ4_XS head. The artifact keeps
those blocks and the BF16 token table, and adds Meta's vision tower and DFlash2 drafter.

**Memory.** The text model takes 9.24 GiB of the GPU and the drafter 1.7 GiB. The 2.5 GiB token
table stays in mapped host memory, from which a step reads one 13 KiB row a token: `--embedding-residency auto`
selects this for a BF16 table on Linux where the host has the memory. Under Windows and WSL2 the automatic
choice keeps the table on the GPU, and `--embedding-residency host` moves it. The configuration below sets
`host` itself. No Windows run was made with this artifact. On an RTX 4090 the table
on the GPU gave the same tokens and the same speed at 4,096 tokens (193.4 and 193.2 tok/s with
drafts). `configs/muse-glimmer-iq3_xxs.ini` serves 131,072 tokens with images and drafts.
On an RTX 4080 SUPER with 16 GB it took 15.0 GiB, with the
vision tower's blocks streamed from 1.5 GiB of pinned host memory, answered a question about an image, and read a
109,997-token document in 59.7 s (1,840 tok/s).

**Speed.** Each row is one greedy `ninfer` request with a document of the given length and 128 new
tokens. The context is 65,536 tokens with an F16 cache, and 1,048,576 for the million-token document
with the cache format the row names. Everything but the token table is on the GPU. Every card ran
at its default power limit. The first token and the prompt rate are from the request without drafts.
The builds are CUDA 13.4 ones of 22 December 2026.

| Card | Cache | Input tokens | First token | Prompt tok/s | Decode tok/s | Four drafts, tok/s |
|---|---|---:|---:|---:|---:|---:|
| RTX PRO 6000 Server, 600 W | F16 | 4,097 | 0.95 s | 4,320 | 119.2 | 243.4 |
|  | F16 | 64,000 | 14.9 s | 4,300 | 109.3 | 214.7 |
|  | F16 | 1,000,065 | 9 min 40 s | 1,730 | 49.0 | 50.2 |
| RTX 5090, 600 W | F16 | 4,097 | 0.95 s | 4,320 | 134.3 | 273.6 |
|  | F16 | 64,000 | 16.0 s | 4,010 | 123.2 | 241.9 |
|  | F16 | 1,000,065 | 11 min 59 s | 1,390 | 54.1 | 42.9 |
| RTX 4090, 450 W | F16 | 4,097 | 1.3 s | 3,230 | 91.2 | 193.1 |
|  | F16 | 64,000 | 20.8 s | 3,070 | 85.7 | 172.3 |
|  | `int8` | 1,000,065 | 14 min 30 s | 1,150 | 42.0 | 31.1 |
| A100 PCIe 80 GB, 300 W | F16 | 4,097 | 3.4 s | 1,200 | 78.5 | 121.5 |
|  | F16 | 64,000 | 55.0 s | 1,160 | 69.9 | 102.9 |
|  | F16 | 1,000,065 | 29 min 6 s | 572.9 | 27.6 | — |
| RTX 4080 SUPER 16 GB, 320 W | F16 | 4,097 | 1.9 s | 2,200 | 68.8 | 139.8 |
|  | F16 | 64,000 | 32.0 s | 2,000 | 63.8 | 123.3 |
| RTX 3090, 350 W | F16 | 4,097 | 2.7 s | 1,530 | 71.4 | 112.1 |
|  | F16 | 64,000 | 46.1 s | 1,390 | 63.8 | 95.1 |
|  | `int8` | 1,000,065 | 32 min 23 s | 514.8 | 22.6 | 14.7 |

A million-token prompt reads slower than a short one because the 13 full-attention blocks score
every earlier position. At that length a verification of several rows costs far more than a single
step: drafts gained 2% on the PRO 6000, and lost 21% on the RTX 5090, 26% on the
RTX 4090 and 35% on the RTX 3090. `--spec none` turns them off. The million
tokens take 13.1 GiB of cache in F16 and 6.8 GiB in `int8`. With the weights and workspace that was 27.0
and 21.7 GiB of the GPU without drafts, 28.8 and 21.1 GiB with them: on 24 GB the Engine halves the prompt
chunk to 1,024 tokens to make room for the drafter.

**Beside NVFP4.** The same build, documents and cards with the
[NVFP4 artifact](https://huggingface.co/WaveCut/Muse-Glimmer-1.5-30B-NVFP4-NInfer-all), at its default of 7 drafts:

| Card | Input tokens | First token, IQ3_XXS | NVFP4 | Decode, IQ3_XXS | NVFP4 | With drafts, IQ3_XXS | NVFP4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RTX PRO 6000 Server, 600 W | 4,097 | 0.95 s | 0.38 s | 119.2 | 104.9 | 243.4 | 239.5 |
| RTX PRO 6000 Server, 600 W | 64,000 | 14.9 s | 6.9 s | 109.3 | 97.1 | 214.7 | 252.2 |
| RTX 5090, 600 W | 4,097 | 0.95 s | 0.42 s | 134.3 | 117.2 | 273.6 | 280.7 |
| RTX 5090, 600 W | 64,000 | 16.0 s | 8.1 s | 123.2 | 108.8 | 241.9 | 265.7 |
| RTX 4090, 450 W | 4,097 | 1.3 s | 1.7 s | 91.2 | 68.1 | 193.1 | 173.4 |
| RTX 4090, 450 W | 64,000 | 20.8 s | 28.6 s | 85.7 | 64.9 | 172.3 | 185.3 |
| A100 PCIe 80 GB, 300 W | 4,097 | 3.4 s | 2.4 s | 78.5 | 59.1 | 121.5 | 130.1 |
| A100 PCIe 80 GB, 300 W | 64,000 | 55.0 s | 39.7 s | 69.9 | 54.3 | 102.9 | 126.7 |
| RTX 3090, 350 W | 4,097 | 2.7 s | 3.6 s | 71.4 | 57.3 | 112.1 | 127.5 |
| RTX 3090, 350 W | 64,000 | 46.1 s | 1 min 2 s | 63.8 | 51.8 | 95.1 | 118.8 |

The IQ3_XXS blocks decode 13–34% faster without drafts. With them they are 11% faster to 20% slower. They
read a prompt 34–37% faster on the RTX 4090 and RTX 3090, at about 70% of the NVFP4 rate on the A100 and at about half or
less on the Blackwell cards, whose tensor cores multiply NVFP4 directly. On the WikiText passage below the NVFP4 artifact's mean NLL is 1.7407, against 1.9545.

**Draft width.** 256 greedy tokens with the lookup of 8 beside the drafter, tok/s:

| Card | Request | 2 | 3 | 4 | 5 | 7 |
|---|---|---:|---:|---:|---:|---:|
| RTX 5090, 600 W | 4,097-token document | 254.7 | 308.7 | 281.1 | 278.9 | 267.6 |
| RTX 5090, 600 W | story | 203.1 | 216.8 | 214.1 | 208.9 | 190.1 |
| RTX 5090, 600 W | C++ queue | 226.3 | 250.4 | 258.7 | 248.0 | 241.0 |
| RTX 4090, 450 W | 4,097-token document | — | 207.8 | 216.1 | 203.0 | 215.5 |
| RTX 4090, 450 W | story | — | 147.5 | 148.4 | 143.1 | 140.9 |
| RTX 4090, 450 W | C++ queue | — | 174.4 | 190.1 | 182.3 | 191.5 |
| RTX 4080 SUPER 16 GB, 320 W | 4,097-token document | — | — | 160.9 | — | 161.4 |
| RTX 4080 SUPER 16 GB, 320 W | story | — | — | 109.2 | — | 102.7 |
| RTX 4080 SUPER 16 GB, 320 W | C++ queue | — | — | 137.1 | — | 131.6 |
| RTX 3090, 350 W | 4,097-token document | 123.6 | 135.1 | 126.1 | 118.5 | 120.3 |
| RTX 3090, 350 W | story | 95.8 | 98.9 | 91.3 | 82.4 | 76.7 |
| RTX 3090, 350 W | C++ queue | 107.0 | 109.7 | 109.2 | 99.6 | 93.4 |

A GGUF verification costs more for each added row than an NVFP4 one, so the default is 4 drafts here
and 7 for the NVFP4 artifact. Three were fastest in every request on the RTX 3090 and in two of three on the
RTX 5090, and slower than four in every request on the RTX 4090; over the nine cells the two widths differ by 1%.
`--spec dflash2 --draft-tokens 3 --lookup-ngram 8` selects three.

**Numerical checks.** All 627 text tensors of the artifact were compared with the GGUF, rows in the
release's order: every byte is equal. An FP64 run of the stored weights
(`tools/reference/muse_glimmer.py --gguf`) gave a mean NLL of 1.9542 over the 2,309 scored
tokens of a WikiText passage, the engine 1.9545. The largest sum of 32 activations in those tokens
was 135, far below the FP16 limit of 65,504 that the products' block sums have. The engine test covers
drafts, context reuse, images, video and parallel sequences on this artifact.
`--tensor-parallel` with two ranks on one RTX 4090 gave one rank's text in a short answer; it has no measured speed on several cards.

ISTA-DASLab [reports](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF) for this GGUF in llama.cpp, at reasoning
effort `xhigh`, AIME25 98.96, GPQA-Diamond 90.40 and LiveCodeBench v6 91.62, against 100.00, 90.74 and 91.05
for the BF16 model. These benchmarks were not repeated in NInfer.

## Convert

Download Meta's NVFP4 release and its DFlash2 assistant; for the Uncensored artifact also
OpenUncensored's `abliteration_edit.safetensors`.

```bash
python3.11 -m tools.convert --model Muse-Glimmer-1.5-30B-NVFP4 --recipe muse_glimmer_nvfp4 \
  --device cpu --source dflash2=Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --components text,vision,dflash2 --name 'Muse Glimmer 1.5 30B NVFP4' \
  --out Muse-Glimmer-1.5-30B-NVFP4-ninferall-v4.ninfer
python3.11 -m tools.convert --model Muse-Glimmer-1.5-30B-NVFP4 --recipe muse_glimmer_nvfp4 \
  --device cpu --source dflash2=Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --source ablation=abliteration_edit.safetensors \
  --components text,vision,dflash2,ablation --name 'Muse Glimmer 1.5 30B Uncensored NVFP4' \
  --out Muse-Glimmer-1.5-30B-Uncensored-NVFP4-ninferall-v4.ninfer
```

The recipe keeps every NVFP4 matrix's E2M1 codes and E4M3 block scales as stored, with one FP32
divisor per matrix and, for the MLPs, the divisor of their calibrated input scale. The vision
tower's MXFP8 matrices keep their codes and E8M0 scales. The token table and the head gain 64 zero
rows, to 202,112. The centered norms' gains become FP32 (1 + w). The drafter's NVFP4 matrices keep
their words; its convolution and selector stay BF16.

### Packed INT4

Use Meta's [INT4 checkpoint](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4)
and its [INT4 assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant).
The recipe supports text and DFlash2. The INT4 release uses a different set of formats for its
vision encoder. For images or video, use the NVFP4 recipe above.

```bash
python3.11 -m tools.convert --model Muse-Glimmer-1.5-30B-INT4 --recipe muse_glimmer_int4 \
  --source dflash2=Muse-Glimmer-1.5-30B-INT4-assistant --device cpu \
  --components text,dflash2 --out Muse-Glimmer-1.5-30B-INT4-ninferall-v4.ninfer
```

For the target alone, omit `--source` and use `--components text`. Do not mix the two releases.
Both INT4 models keep the trained [fractional Q4](https://iamwavecut.github.io/ninfer-all/docs/maintainer/tensor-formats.html#38-fractional-q4)
weights. Each group of 256 weights takes 132 bytes, its code bytes ordered for the tensor cores
except in the token table. The engine reads the packed groups directly,
including the embedding and output head. It expands the codes to BF16 in registers and accumulates
in FP32. It uses BF16 tensor cores for multiple rows on Ampere and newer GPUs, and a warp per dot
product for one row or on earlier GPUs. NVFP4 activation options do not change these matrices.
Different checkpoints can produce different tokens.

#### INT4 qualification

On December 20, 2026 the two INT4 components produced a 16,146,653,440-byte v4 artifact.
On Linux with CUDA 13.4 and an RTX 4090, the nine matrix cases in
`ninfer_muse_kernels_test` had a maximum relative RMS error of 5.48 × 10⁻⁶ against FP64
dots of the independently reconstructed BF16 values. The test covered K of 4,096, 6,656
and 19,968. The raw embedding rows matched bit for bit. A short question about the length
of a leap year returned `366` with and without DFlash2.

One greedy CLI request per row used a 4,097-token document, 128 generated tokens, low reasoning
effort, INT8 KV, an 8,192-token context and no probability cutoff. The first row used an
experimental single-warp reduction for all matrix widths. The next two used that reduction above
16 rows and shared code loads across four lanes for verification. All three produced the same
128 IDs. The NVFP4 checkpoint produced different IDs. Its rates are for context only.

| Checkpoint and route | Drafts | First token (s) | Decode (tok/s) | Model time (s) |
|---|---:|---:|---:|---:|
| INT4 single warp | 7 | 3.71 | 38.5 | 7.01 |
| INT4 | 7 | 3.63 | 77.8 | 5.27 |
| INT4 | 15 | 3.72 | 57.3 | 5.93 |
| NVFP4 | 7 | 1.98 | 111.7 | 3.12 |
| NVFP4 | 15 | 2.04 | 109.0 | 3.20 |

These timings are provisional. The device reported a thermal slowdown during the session.
Its power limit was 450 W at startup and 440 W at teardown. A version that also split the
prompt reduction took 6.75 s to first token and 8.38 s overall with seven drafts.
The engine keeps the single-warp prompt reduction. DFlash2 occupies 1,669 MiB of INT4 weights
or 1,784 MiB of NVFP4 weights. The device weight arena already includes those allocations.

A separate NVFP4 experiment striped the target attention input weights and scales in 16 × 64
tiles at conversion. All FP32 outputs matched the ordinary layout at 13 widths from 1 to 129.
The two layouts produced identical text and token IDs in each pair of 4,097-token CLI runs.
In control, striped, striped, control order, mean model time rose from 3.204 to 3.280 s with
seven drafts and from 3.403 to 3.457 s with 15 drafts. Mean decode time fell from 1.140 to
1.134 s and from 1.229 to 1.208 s respectively. The extra prompt time outweighed those savings
in this sample. The published layout remains the only NVFP4 recipe.

### GGUF blocks

`muse_glimmer_gguf` takes the text model's matrices from a llama.cpp `muse-glimmer` GGUF, block for
block, and the other components from Meta's NVFP4 releases. `--model` names Meta's NVFP4 directory:
its config, tokenizer and chat template, and the shard of its vision tower
(`model-00005-of-00005.safetensors`); its text shards are not read.

```bash
hf download ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf --local-dir .
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4 --exclude 'model-0000[1-4]-of-*' --local-dir Muse-Glimmer-1.5-30B-NVFP4
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant --local-dir Muse-Glimmer-1.5-30B-NVFP4-assistant
python3.11 -m tools.convert --model Muse-Glimmer-1.5-30B-NVFP4 --recipe muse_glimmer_gguf --device cpu \
  --source gguf=Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf \
  --source dflash2=Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --components text,vision,dflash2 --name Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS \
  --out Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS-ninferall-v4.ninfer
```

llama.cpp's exporter interleaves the halves of each head's query and key rows for its rotation; the
recipe moves those whole rows back to the release's order, which changes no block. The four centered
norms of a layer are FP32 gains 1 + w in the GGUF already. The head and the BF16 token table gain 64
zero rows. The recipe checks the GGUF's metadata against the release's config and refuses a GGUF
with learned query or key norms, a token table in a block format, or tensors it would leave out.

## Uncensored

To switch the edit on or off per request, download the [OpenUncensored GGUF](https://huggingface.co/WaveCut/Muse-Glimmer-1.5-30B-OpenUncensored-LoRA-NInfer-all)
and [load it with `--lora`](https://iamwavecut.github.io/ninfer-all/docs/adapters.html#lora-adapters-on-muse-glimmer)
on the base NVFP4 or INT4 model or a compatible fine-tune. The Uncensored artifact below always applies its edit.

[OpenUncensored's edit](https://huggingface.co/OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored) is a
directional ablation (abliteration): for each layer's attention and MLP a unit vector v and a
strength s. Its release applies them at run time to the BF16 model. The Uncensored artifact stores
them as its `ablation` component beside Meta's NVFP4 weights, and the engine computes
o − s v (v · o) of each sublayer's output o before its post norm, in FP32.

After the 4,097-token document the Uncensored artifact
decodes at 55.6 tok/s without drafts and 81.8 with 4 drafts and lookup on the RTX 3090 (55.8 and
83.3 for the base). Its mean NLL is within 0.0016 of the FP64 reference with the same edit
([above](#numerical-checks)).
