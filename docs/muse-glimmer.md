# Muse Glimmer 1.5

[Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) is Meta's dense
30-billion-parameter model that reads text, images and video (`MuseGlimmerForConditionalGeneration`,
released on 2026-12-18 under Apache-2.0). NInfer runs it on one CUDA GPU from Meta's
[NVFP4 checkpoint](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4), its weights as
stored, as a family of its own: its executor (`src/models/muse_glimmer`) and Engine core
(`src/runtime/engine/muse_glimmer_core`), with the Qwen3.5 frontend for tokenization, chat
templates, output parsing and the serving protocols.

Two artifacts carry the text model, the vision tower and the release's
[DFlash2 drafter](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant):

| Artifact | File | Bytes | Components |
|---|---|---:|---|
| [Muse Glimmer 1.5 30B NVFP4](https://huggingface.co/WaveCut/Muse-Glimmer-1.5-30B-NVFP4-NInfer-all) | `Muse-Glimmer-1.5-30B-NVFP4-ninferall-v4.ninfer` | 19,305,465,860 (17.98 GiB) | `text`, `vision`, `dflash2` |
| [Muse Glimmer 1.5 30B Uncensored NVFP4](https://huggingface.co/WaveCut/Muse-Glimmer-1.5-30B-Uncensored-NVFP4-NInfer-all) | `Muse-Glimmer-1.5-30B-Uncensored-NVFP4-ninferall-v4.ninfer` | 19,308,251,140 (17.98 GiB) | `text`, `vision`, `dflash2`, `ablation` |

The Uncensored artifact adds OpenUncensored's
[runtime ablation](https://huggingface.co/OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored) as its
`ablation` component; its weights are the same bytes as the other's.

## Run

```bash
hf download WaveCut/Muse-Glimmer-1.5-30B-NVFP4-NInfer-all Muse-Glimmer-1.5-30B-NVFP4-ninferall-v4.ninfer --local-dir models
model=models/Muse-Glimmer-1.5-30B-NVFP4-ninferall-v4.ninfer
ninfer "$model" --max-context 8192 --reasoning-effort low --max-new 200 \
  --prompt 'What is the capital of France? Reply with only the city name.'
ninfer-serve "$model" --port 8080
```

<<RUN MEMORY>>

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
- **The weights stay Meta's NVFP4.** Every text matrix keeps its E2M1 codes, E4M3 scales and FP32
  multiplier as stored: the MLPs take NVFP4 activations scaled by their calibrated input scales
  (W4A4) where the card's route quantizes activations, the attention and the head BF16 activations
  (W4A16); a token's row of the table is decoded from its codes as it is read. The token table and
  the head gain 64 zero rows to a whole number of 128-row tiles. `--nvfp4-w4a16` keeps every
  activation BF16.
- **Attention.** Prompt chunks run llama.cpp's tensor-core flash attention, each tile of query rows
  over the key blocks its rows see, and a kernel of its own applies the gate; decode runs a kernel of
  its own, a block per sequence, KV head and key split, with the gate in its merge.
- **KV cache.** The sliding blocks keep a ring of their window and a round's drafts per sequence in
  F16. The full-attention blocks keep every position in F16 or in a `--kv-dtype` format
  ([below](#kv-cache)).
- **Requests.** One to 64 concurrent sequences (`--max-concurrency`), prompt chunks of 2,048
  tokens (1,024 or 512 on a card without room for them; `--prefill-chunk` up to 4,096), prefix reuse
  across turns and requests, shared prompt passes of several sequences, branched reads for
  [typed decisions](https://iamwavecut.github.io/ninfer-all/docs/decisions.html#typed-decisions),
  structured output, streaming and causal scoring (`ninfer-perplexity`).
- **Drafting.** The artifact's DFlash2 drafter (`--spec dflash2`, 1 to 15 drafts a round) and a
  context lookup (`--lookup-ngram N`), alone or beside each other ([below](#drafting)).
- **Images and video.** The release's 50-block vision tower on the GPU ([below](#images-and-video)).
- **Rotation scaling** is refused: the full-attention blocks have no rotary positions, and the
  sliding ones never rotate a distance past their window. Pipeline stages and tensor parallelism are
  unavailable; the model runs on one GPU.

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
after its layers 1, 13, 25, 37 and 49, the target's head and a candidate selector. A round drafts
a block of up to 15 tokens in one pass, and the target verifies them in one call.

Without `--spec`, one request at a time (`--max-concurrency 1`) drafts with DFlash2: 4 tokens a
round, verified through the first draft at or below 0.7 (`--draft-min-p 0.7`), beside a context
lookup of 8 tokens (`--lookup-ngram 8`) that proposes where the reply repeats its context. An
artifact without the drafter drafts by the lookup alone. `--spec dflash2 --draft-tokens N` takes 1
to 15 drafts; `--spec none` turns drafting off. Several requests decode without drafts.
<<DRAFTING MEASUREMENTS>>

## Images and video

The 50-block vision tower runs on the GPU from its stored formats: the attention and fc2
matrices MXFP8 (decoded to BF16 rows in the workspace), fc1 NVFP4, the rest BF16. It takes 14-pixel
patches of two frames at a time (an image's frame twice), with a 2D rotation and a bilinear table of
positions, window attention in 32 × 32 windows and full attention in some blocks, then merges 2 × 2
patches into one prompt position. An image is resized to at most 4,096 positions (a quarter at low
detail, `detail: "low"`); `--vision-max-merged N` lowers the bound. A video samples 2 frames a
second, at most 600, and averages 2 × 2 patches of each pair of frames, so a pair takes at most 256
positions, fewer when the clip would fill more than three quarters of the context. The tower stays
on the GPU: `--vision-residency overlay` and `cpu` are refused. Causal scoring accepts text.

```bash
ninfer "$model" --vision --messages examples/cli/messages/image_natural.json
```

<<VISION MEASUREMENTS>>

## KV cache

The 39 sliding-window layers keep a ring of their window (2,048 positions) and a round's drafts per
sequence in F16, whatever `--kv-dtype` says: the ring does not grow with the context. The 13
full-attention layers keep every position, 13 KiB a token in F16 (`bf16`, the default, or `fp16`),
or a `--kv-dtype` format of the engine's row codings: `int8` (int8 keys and values in groups of
64), `rk8v4` (int8 keys over int4 values in groups of 32) or `rk4v4` (Lloyd-Max 4-bit keys after a
Hadamard rotation, over the same values). The full-attention layers have no rotary positions, so
their keys can be rotated, as Flint's. `sk4v4`, `sk4v2` and `sk2v2` keep
[sealed pages](https://iamwavecut.github.io/ninfer-all/docs/memory.html#sealed-kv) beside an F16 edge. `fp8`, `nvfp4`, `k8v4`, `rk4v4-e8`,
`rk2v4-e8`, `bf16p` and `mxfp8` are refused.
<<KV MEASUREMENTS>>

## Numerical checks

<<CHECKS>>

## Measurements

<<MEASUREMENTS>>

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

## Uncensored

[OpenUncensored's edit](https://huggingface.co/OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored) is a
directional ablation (abliteration): for each layer's attention and MLP a unit vector v and a
strength s. Its release applies them at run time to the BF16 model. The Uncensored artifact stores
them as its `ablation` component beside Meta's NVFP4 weights, and the engine computes
o − s v (v · o) of each sublayer's output o before its post norm, in FP32.
<<ABLATION MEASUREMENTS>>
