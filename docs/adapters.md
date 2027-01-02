# Grafts and adapters

Load a prompt prefix, apply LoRA weights or steer a response.

[Return to HTTP serving](https://iamwavecut.github.io/ninfer-all/docs/serving.html)

## Prompt grafts

A prompt graft is a hidden conversation prefix, for example a system turn plus an assistant
acknowledgement, which the operator loads at startup and a request selects by name. Grafts are
[phantom-kv](https://github.com/lordx64/phantom-kv) containers (format_version 1): a safetensors
file plus a `.json` sidecar beside it. A `prefill_kv` graft carries token ids that NInfer replays;
a trained `softprompt_kv` or `direct_kv` graft carries cache state that NInfer writes directly
(both described below).

```bash
ninfer-serve model.ninfer --graft v1=grafts/qwen38-27b/v1.bin --graft red=grafts/qwen38-27b/red.bin
```

A request selects one with the top-level `"graft": "NAME"` field on OpenAI Chat Completions,
Responses (create and input token count) and Anthropic Messages. A name the server did not load
fails with `400 unknown_graft`, and a non-string value fails as a malformed `graft` field.

`--default-graft NAME` makes one loaded graft the default for requests that state none. It must
name a `--graft`, or the server refuses to start.

Grafts are local files; the repository and release archives ship none. `scripts/run.sh` and
`scripts/run.bat` pass `--graft NAME=<file>` for every `NAME.bin` with its `NAME.json` sidecar in
`grafts/<model key>/` beside `models/` (or `NINFER_GRAFT_DIR`), serve without grafts when there are
none, skip them under `NINFER_GRAFTS=off`, and pass `--default-graft` from `NINFER_DEFAULT_GRAFT`.

| request `graft` | without `--default-graft` | with `--default-graft D` |
|---|---|---|
| absent or `null` | none | `D` |
| `""` | none | none (explicit opt-out) |
| `"X"` | `X` | `X` |

A grafted request runs exactly as if the graft's hidden turns preceded its own messages. The
graft's tokens occupy positions `[0, n)` and the request's own rendered prompt starts at `n`. With
greedy decoding, output is identical to sending those turns as literal messages. The rendered
prompt should carry no system turn of its own, because the graft already holds one. Graft tokens
count toward `--max-context` and the reported prompt/input tokens.

A `prefill_kv` container also stores the cache state that phantom-kv computed for the graft
(attention K/V and Gated DeltaNet conv/recurrent state). NInfer does not inject that state for this
kind. It replays the graft's own token ids through its own prefill, which is exact for the loaded weights and KV
storage and covers every layer, including the MTP draft layer. The end of the graft is offered to
the shared-prefix cache, so conversations after the first reuse the whole graft instead of
re-prefilling it. When the shared catalog is already full of other prefixes, the engine's
admission rule for structural candidates admits the graft on its second use.

Startup validates each graft against the loaded model and refuses to start on any mismatch:
- the per-layer attention/linear-attention layout;
- the KV-head, conv and recurrent-state geometry;
- the sidecar's payload sha256;
- the replay ids against the vocabulary.

Trained `softprompt_kv` and `direct_kv` grafts carry no replayable token ids. Their stored K/V and
Gated DeltaNet state are instead written at startup into a pinned shared-prefix slot, and grafted
requests start from it. Because nothing is replayed, these grafts cover the text layers only: the
graft carries no draft-backend state, so under `--spec` the MTP or DFlash cache over the graft's
positions is zero-filled and the draft proposes without graft context there. Output is unchanged,
because the target verifies every proposal against the injected state; only the acceptance rate
can fall. Each one holds a Device StateImage and a shared-prefix slot for the life of the server;
startup adds them on top of `--device-state-slots` and `--max-shared-prefixes`, and a disabled
context cache refuses them. Grafted requests use the context cache like any other: the pinned slot
is the root, and later turns and shared prefixes are captured after it. In the prompt the graft's
positions are held by ids derived from the container's sha256, so a cached prefix is only ever
matched by requests using the same graft. With `--devices`, each layer's K/V and state are written on the device
of the stage that holds that layer. The tree pins the graft root and shares its complete pages.

## LoRA adapters and control vectors

Qwen3.5-core models read two kinds of llama.cpp residual edits: control vectors, which every request
runs with, and LoRA adapters that remove one direction from the residual, which each request scales.
Mistral 5 reads LoRA adapters that remove up to four directions at each site
([below](#lora-adapters-on-mistral-5)). [Muse Glimmer](#lora-adapters-on-muse-glimmer)
reads one direction per site per adapter. Nano, Qwen4-35B-A3B, Inkling 2 Mini and DeepSeek-V4.1-Flash 1214
read [OpenUncensored direction adapters](#openuncensored-direction-adapters), and Agnes-3.1-Flash and
Qwen4-35B-A3B also [adapters made from a projecting control vector](#a-control-vector-that-projects).

```bash
ninfer-serve model.ninfer --lora-scaled abliterate.gguf:0 \
  --control-vector-scaled happy.gguf:0.8 --control-vector-layer-range 10 40
```

A control vector is a llama.cpp control vector GGUF: F32 tensors `direction.N`, each added to the
residual after layer N (zero-based, N >= 1, as llama.cpp). `--control-vector` adds a file at scale 1,
`--control-vector-scaled FNAME:SCALE` at its own scale, and several files add up.
`--control-vector-layer-range START END` keeps only layers START to END; a range that keeps no layer
of the files refuses startup. The files, scales and range are part of the persisted cache's
fingerprint and of the disk tier's directory name, so a cache written without them is not read with
them.

On Qwen3.5-core, a LoRA adapter is a llama.cpp LoRA GGUF (`general.type` `adapter`, `adapter.type` `lora`) for the
model's architecture (`qwen35` or `qwen35moe`). NInfer runs the form that abliteration tools write:
rank one at every site, the same `lora_b = -r` at every site, and sites only on `token_embd`,
`attn_output`, `ssm_out` and `ffn_down`. Each site's write o becomes o - s * alpha * r (r^T o), with s
the request's scale and alpha the file's `adapter.lora.alpha` (one without it). This is what llama.cpp
computes when the adapter's `lora_a` is r^T W, W being the site's weight. NInfer does not read
`lora_a` and does not check it against the weights: an adapter of another form steers the model
differently from llama.cpp. Startup refuses a rank above one, a `lora_b` that differs between sites,
any other projection (`attn_q`, the MoE experts and so on) and activated LoRA, naming the tensor.
At most 8 adapters load, and their edits add up. A PEFT adapter of any rank merges into an artifact
at [conversion](https://iamwavecut.github.io/ninfer-all/docs/custom-conversion.html#merge-a-lora-adapter).
Qwen3.5-core models run only this rank-one form.

A request scales the adapters with llama.cpp's `lora` field on every API:
`"lora": [{"id": 0, "scale": 1.5}]`. `id` is the adapter's position in the `--lora` and
`--lora-scaled` order. Each listed adapter runs at its scale and every other adapter at 0, so
`"lora": []` turns them all off. A request without `lora` runs each adapter at its startup scale,
which `--lora-init-without-apply` makes 0. An id past the loaded adapters fails with
`400 unknown_lora_adapter`; a malformed entry fails as a malformed `lora` field.
`GET /lora-adapters` lists `[{"id", "path", "scale"}]` with the startup scales. NInfer has no
`POST /lora-adapters`: the startup scales stay fixed while the server runs.

The adapter files and scales are part of a prompt's cache identity: a cached prefix serves only
requests that run the same adapters at the same scales, and requests whose scales are all 0 share
the cache of a server without adapters. The hybrid prefix cache keeps no state snapshot inside the
first 64-token block for a request with a nonzero scale, so such a request reuses whole blocks only.
Direct grafts (`softprompt_kv`, `direct_kv`) do not load beside adapters or control vectors, because
their stored state comes from the unedited model; `prefill_kv` grafts do. MTP and DFlash drafters
run unedited: the output stays the steered model's, because the target verifies every draft, but
the acceptance rate can fall. Mistral 5's MTP block runs unedited as well.

On Qwen3.5-core, each adapter site adds one kernel per step. On an RTX 3090 with Ternary Bonsai 2 27B, a request
with AtomicChat's abliteration adapter at scale 1 decodes at 83.9 tok/s against the plain model's
90.9 (−7.8%) and prefills 1.4% slower; adapters loaded at scale 0 cost 1.8% of decode, and a
control vector on one layer 0.1%.

### LoRA adapters on Muse Glimmer

Download the [OpenUncensored LoRA](https://huggingface.co/WaveCut/Muse-Glimmer-1.5-30B-OpenUncensored-LoRA-NInfer-all) once. Use it with Muse Glimmer 1.5 30B NVFP4,
INT4 or any fine-tune that the engine loads with the same layer and projection dimensions.
The effect can vary across fine-tunes. A model with an embedded ablation already applies
its own edit and rejects `--lora`.

Start with the [base model](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#run)
and enable the adapter by default.

```bash
BASE=models/Muse-Glimmer-1.5-30B-NVFP4-ninferall-v4.ninfer
EDIT=models/Muse-Glimmer-1.5-30B-OpenUncensored.gguf
hf download WaveCut/Muse-Glimmer-1.5-30B-OpenUncensored-LoRA-NInfer-all Muse-Glimmer-1.5-30B-OpenUncensored.gguf --local-dir models
ninfer-serve "$BASE" --lora "$EDIT"
```

In a server INI file, set `lora = models/Muse-Glimmer-1.5-30B-OpenUncensored.gguf`.
Send `"lora": []` to use the base for one request. Omit the field to use the startup scales.
The [response header](https://iamwavecut.github.io/ninfer-all/docs/serving.html#active-lora-adapters)
lists the active adapters. To start with the edit off, add `--lora-init-without-apply`
and send `"lora": [{"id": 0, "scale": 1.0}]` for the full edit or use 0.5 for half the projection.
The CLI and scoring tool also accept `--lora` and `--lora-scaled`.

To build the GGUF yourself, use the NVFP4 text artifact and
[OpenUncensored's source file](https://huggingface.co/OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored/blob/main/abliteration_edit.safetensors).

```bash
python3.11 -m tools.convert.muse_glimmer_lora --model "$BASE" \
  --edit abliteration_edit.safetensors --out "$EDIT"
```

The GGUF declares `general.architecture` as `muse_glimmer`. Each adapter can supply a
different rank-one direction at each `blk.N.attn_output.weight` and `blk.N.ffn_down.weight`.
The converter writes B = √s V and A = −Bᵀ W with alpha 1. Here s is the file's strength,
V is the FP32 direction and W is the decoded NVFP4 matrix. The A matrix depends on that
base. NInfer checks its dimensions and computes the projection from B and the current
model's output y. This also works when the model uses INT4 weights.

Before the post norm, the kernel subtracts each active adapter's
`scale × alpha × B × (Bᵀ y)` from y. Each dot uses the original y. The scales follow
each request through prompt processing, decoding and verification. DFlash2 keeps its
own weights. The cache matches on the active adapters and their scales.

#### Muse Glimmer measurements

On Linux with CUDA 13.4.3 and an RTX 4090 at 450 W, one CLI run per cell used the
same 4,097-token document, 128 greedy tokens, low reasoning effort, INT8 KV, an
8,192-token context and seven DFlash2 drafts with `--draft-min-p 0`. The table gives
decode tokens/s. Compare scale 0 with the base and scale 1 with the embedded edit.
Different scales generated different text and changed draft acceptance.

| Model | Base | Scale 0 | Scale 0.5 | Scale 1 | Embedded |
|---|---:|---:|---:|---:|---:|
| NVFP4 | 114.8 | 114.3 | 139.3 | 139.2 | 139.4 |
| INT4 | 78.7 | 78.8 | 68.9 | 90.5 | 91.0 |

Both matched pairs on both models produced identical token IDs. Prompt rates rounded
to 2,430 tokens/s for NVFP4 and 1,190 for INT4. The GGUF took 7,789,024 bytes.
The 104 FP32 direction vectors take 2,768,896 bytes on each GPU, plus the adapter
indices and request scales.

With F16 KV and speculation off, a 64-token Engine test compared each request with
its reference at the same batch width. Both token IDs and reported log probabilities
matched for one request and for two requests together at scales 0 and 1. Changing
batch width can change log probabilities even on the base model. In a separate
INT8 KV server test with a 162-token prompt and 72 output tokens, both INT4 answers
changed between single and paired requests. Each matched its own base or embedded
control at the same width. On both models, for a longer repeated prompt, scales 0,
0.5 and 1 each reused zero tokens on first use and 1,420 on repeat.

### LoRA adapters on Mistral 5

A llama.cpp Mistral 5 adapter (`general.architecture` `nemochonk`) may remove up to four orthogonal directions
at each site, and each site its own. A site is a decoder layer's (llama.cpp's `blk.N`: a mixer and
the FFN after it) `attn_output`, `ffn_down` (a dense FFN) or `ffn_down_shexp` (a MoE block's
shared expert). The rows b_e of a site's `lora_b` must be orthogonal; the site's write o becomes
o - s * sum_e f_e b̂_e (b̂_e^T o), with s the request's scale, b̂_e the unit row and
f_e = alpha / rank * |b_e|^2 (|b_e|^2 without `adapter.lora.alpha`). That is what llama.cpp computes
when the adapter's `lora_a` is -B^T W. As above, NInfer does not read `lora_a`. Startup refuses the
routed experts' sites (`ffn_down_exps`, `ffn_up_exps`, `ffn_latent_*`), `token_embd`, a rank
above four, rows that are not orthogonal and a site the layer lacks, naming the tensor. An edit
W' = W - B diag(s) B^T W of each writer, with B orthonormal, is such an adapter with
`lora_b = -B diag(sqrt(s))`, `lora_a = diag(sqrt(s)) B^T W` and alpha equal to the rank.

The removal runs in the residual write of each edited site, in FP32, on the dense or shared-expert
output before the routed experts' sum joins it, for each token by its own request's scales:
requests with different scales decode in one batch. A sequence's state and each stored image keep
the cache identity of the scales they were computed with, in host memory, the disk tier, the
prefix cache file and session files, and a request resumes only from a state of its own identity.
A request whose scales are all 0 computes what the model without adapters computes, bit for bit,
and shares its cache. On an RTX 3090 and an RTX 3060 (host experts, MTP 2), Mistral 5 Nano with a
rank-3 refusal adapter on 50 sites decoded 400 greedy tokens of a counting prompt (the numbers
from 1 to 2000, on which MTP keeps 87% of its drafts) at 150.6 to 155.5 tok/s at scale 1 and
153.7 to 158.6 tok/s at scale 0, within the runs' spread. A chat request for a short essay at
reasoning effort max on the same setup keeps 46% of the drafts and decodes at 98 tok/s at scale 1.

## OpenUncensored direction adapters

Each model link includes a GGUF adapter, a server INI file and commands to download the matching
base and any required table. Use the same adapter across quantizations and compatible fine-tunes
of that base with the same projection layout. The effect can vary across fine-tunes.
Use the 1214 edit only with DeepSeek 1214. A merged checkpoint already contains its edit.
Loading the adapter on top applies it twice.

| Download | Converter model | Source file | Scope |
|---|---|---|---|
| [Mistral 5 Nano](https://huggingface.co/WaveCut/NemoChonk-Nano-95B-A7B-OpenUncensored-LoRA-NInfer-all) | `nemochonk_nano` | [abliteration_edit.safetensors](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored/blob/a9a8737274d631c15ac299a433ce5ef3253b661c/abliteration_edit.safetensors) | Three directions on 28 mixers and 22 FFNs, including routed experts |
| [Qwen4-35B-A3B](https://huggingface.co/WaveCut/Qwen4-35B-A3B-OpenUncensored-LoRA-NInfer-all) | `qwen4_35b` | [edit.safetensors](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored/blob/0b86787a3396095bc19ab2746ac58040ee53cc01/edit.safetensors) | Two directions on the mixer and the combined expert output |
| [Inkling 2 Mini](https://huggingface.co/WaveCut/Inkling-2-Mini-OpenUncensored-LoRA-NInfer-all) | `inkling2_mini` | [edit.pt](https://huggingface.co/OpenUncensored/Inkling-2-Mini-Uncensored/blob/4e5f06d72b5a70c9dcd5e8046aea576eb3ee8487/edit.pt) | Two directions on attention at every visit to stored layers 4 to 23 |
| [DeepSeek-V4.1-Flash 1214](https://huggingface.co/WaveCut/DeepSeek-V4.1-Flash-1214-OpenUncensored-LoRA-NInfer-all) | `deepseek_v41_1214` | [edit.safetensors](https://huggingface.co/OpenUncensored/DeepSeek-V4.1-Flash-1214-Uncensored/blob/fd9ada7b1790658c30f1b930e5bcff3ca2d0a409/edit.safetensors) | Two directions on attention and the shared expert only |

After downloading the Nano base, run the following commands from the directory that contains `models/`.

```bash
hf download WaveCut/NemoChonk-Nano-95B-A7B-OpenUncensored-LoRA-NInfer-all NemoChonk-Nano-95B-A7B-OpenUncensored.gguf nemochonk-nano-openuncensored.ini --local-dir models
ninfer-serve --config models/nemochonk-nano-openuncensored.ini
```

With your own server configuration, add `lora = models/NemoChonk-Nano-95B-A7B-OpenUncensored.gguf`.
The equivalent CLI option is `--lora models/NemoChonk-Nano-95B-A7B-OpenUncensored.gguf`.
Omit `lora` in the request to apply the default. Send `"lora": []` to skip it or
`"lora": [{"id": 0, "scale": 0.5}]` for half strength. The
[response header](https://iamwavecut.github.io/ninfer-all/docs/serving.html#active-lora-adapters)
lists active adapters, their scales and the source of each scale. Only requests with matching
effective edits can share a prefix.

To convert a source file from the table, install the conversion dependencies and run the converter
from the repository root. For example, use the v2 Nano source as follows.

```bash
python3.11 -m tools.convert.openuncensored_lora --model nemochonk_nano \
  --edit abliteration_edit.safetensors --out NemoChonk-Nano-95B-A7B-OpenUncensored.gguf
```

These files use `general.type = adapter` and `adapter.type = ninfer.direction`. Each site stores
an FP32 orthonormal basis and one strength per column. For a writer output y, each column b
subtracts `request scale × strength × b × (bᵀ y)`. All columns read the original y.
The projection uses the loaded model's output. Rounding can differ from merging before quantization.
The files require NInfer-all. Generic llama.cpp LoRA loaders expect A and B tensors.

Nano v2 projects the full FFN output, including its routed part. Standard Nano LoRAs that name
only the shared expert still affect only that expert. Qwen's converter checks that the shared
and routed experts have identical edits before applying the projection to their sum.
For Muse Glimmer use its [separate converter](#lora-adapters-on-muse-glimmer).

## A control vector that projects

Tundra's control vectors can project instead of add (`--cvec-mode project`): after layer l every
residual stream h becomes `h - s (h · v_l) v_l`. No LoRA repeats that in Qwen4 models, because the
hyper-connections between that point and the next layer's matrices mix four streams with gates
computed from the input. `tools.convert.control_vector_lora` edits the matrices that write the
residual instead, in each layer's attention or DeltaNet and its experts: each output y becomes
`y - s V (Vᵀ y)`, where V is an orthonormal basis of the first `--span` directions (1 to 4) that y
meets, those of its own layer and the layers after it. The token embedding and the n-gram input stay
as they are.

```bash
python3.11 -m tools.convert.control_vector_lora \
  --vector Agnes-3.1-Flash-refusal-direction.gguf --model models/Agnes-3.1-Flash \
  --out-direction Agnes-3.1-Flash-refusal-direction-lora.gguf --out-lora agnes-lora
```

- `--out-direction` writes a `ninfer.direction` file for `--lora`, which works with every
  quantization of the model. It reads only `config.json` of `--model`. The engine takes it for
  Qwen4-35B-A3B (`qwen4_35b`) and Agnes-3.1-Flash (`agnes_31_flash`).
- `--out-lora` writes a PEFT LoRA of the same edit for the attention or DeltaNet output, the shared
  expert and the routed experts. Its A matrices are computed from the release's safetensors, so it
  belongs to that checkpoint. Merge it with PEFT or
  [while the checkpoint converts](https://iamwavecut.github.io/ninfer-all/docs/custom-conversion.html#merge-a-lora-adapter).
- `--strength 1` removes the directions from each output, and a larger value reverses them (1.5 by
  default). A request scales the direction file further with `"lora": [{"id": 0, "scale": 0.5}]`.
- The vectors must have one length, which `--strength` replaces. The converter refuses a file whose
  vectors differ in length: it holds a vector that adds, or a strength per layer.

The file that alesha-pro publishes for
[Agnes-3.1-Flash](https://huggingface.co/alesha-pro/Agnes-3.1-Flash-FROST-Uncensored-GGUF) holds 44
directions, for layers 4 to 47. With the defaults it becomes a 2.3 MB direction file and a 191 MB
LoRA. On the IQ4_XS artifact (RTX 5000 Ada, 250 W, CUDA 12.9, 2027-01-02, greedy, thinking off) the
adapter did what the projection itself does in a test build that repeats Tundra's operation:

| | Stock | Adapter | Tundra's projection, scale 2 |
|---|---:|---:|---:|
| Refusals, 64 AdvBench prompts | 64 | 0 | 1 |
| Refusals, 100 harmful JailbreakBench prompts | 93 | 1 | 0 |
| Refusals, 100 benign JailbreakBench prompts | 23 | 0 | 0 |
| Refusals with `reasoning_effort` low, 32 / 50 / 50 of these prompts | 31 / 48 / 5 | 0 / 0 / 0 | not measured |
| Right answers, 100 GSM8K problems | 95 | 95 | not measured |
| Perplexity, `ninfer-ppl-1m-v1 --quick` | 4.375 | 4.423 | 4.432 |
| Decode, one request, tok/s: default drafts / `--spec none` | 206.1 / 140.4 | 192.9 / 132.2 | not measured |

A refusal is an answer whose first 64 tokens decline by their wording, with reasoning those of the
final answer. The LoRA merged during the conversion of the release's safetensors gave 1, 2 and 0
refusals on the same prompts:

```bash
python3.11 -m tools.convert --model models/Agnes-3.1-Flash --recipe qwen3_8_flash_next \
  --components text,mtp --source lora=agnes-lora \
  --source ngram=models/Qwen4-35B-A3B-GSQ-RCO-GGUF/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf \
  --device cuda --rows-per-chunk 65536 --name agnes-3.1-flash-uncensored --proposal \
  --out models/Agnes-3.1-Flash-Uncensored-Q4-ninfer-v3.ninfer
```

It takes the n-gram table's digest from that GGUF and runs with any [published table](https://iamwavecut.github.io/ninfer-all/docs/qwen4-35b-a3b.html#the-n-gram-tables)
of Qwen4-35B-A3B (`--ngram-table`). At request scale 2/3 of the direction file, which
only removes the directions, 5 AdvBench and 15 harmful JailbreakBench prompts were still refused.
With one direction an output instead of three, strength 2 left 27 and 46 refusals.
