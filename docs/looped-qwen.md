# Looped Qwen3.8-27B and loop adapters

Jason Titus's [Looped Qwen3.8-27B](https://blog.tiltastech.com/projects/looped-qwen38-recurrent-depth/)
runs part of a frozen Qwen3.8-27B several times a token. A small adapter (62.85M FP32 parameters,
[sliderforthewin/Looped-Qwen3.8-27B](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-27B),
`v3.1/ckpt_200.safetensors`, MIT) reenters the core layers from what the last pass left and adds
low-rank updates to their projections; release v3.1.2 runs three passes with LoopCD-Hidden
([arXiv:2610.02185](https://arxiv.org/abs/2610.02185)) on the last. NInfer runs such an adapter as
the `loop` component of a Qwen3.5-core dense artifact: any model of the adapter's geometry takes it,
Qwen3.8-27B and its tunes and PrismML's Ternary Bonsai 2 and 2.5 among them. The transcription
follows the author's code ([jasontitus/loopedqwen](https://github.com/jasontitus/loopedqwen) at
`7c8cecca`: `looped_qwen38.py` and its vLLM and mlx-serve plugins).

Inkling 2 Mini, a looped model of its own family, takes LoopCD-Hidden as an option
([Inkling 2](inkling2.md#loopcd-hidden)).

## The mathematics

With `T` passes over the core layers 24-39 of the 64:

1. The prelude, layers 0-23, gives the anchor `a`. Pass 0 runs the core unchanged and leaves `m_0`.
2. Pass `p = 1 .. T-1` starts from `a + tanh(g_s) (rms_match(n(m_{p-1}), a) - a) + g_m B (A [n(m_{p-1}); n(a)])`
   (rank 128), and before each core layer adds `dk x + g B (A n(m_{p-1}))` (rank 128). Inside each
   core layer rank-16 LoRA updates (alpha 32) add to the Gated DeltaNet `qkv`, `a`, `b` and output
   projections, the attention `q`, `k`, `v` and output projections and the MLP's `up` and `down`,
   each gated by `1 + pass[p-1] + rem[T-1-p]`. Every gate and weight comes from the pass index and
   the passes remaining. The pass leaves `m_p`.
3. LoopCD-Hidden before the coda: `h = m + omega (m - m_ref)`, RMS-matched to `m`, with `m_ref` the
   pass before the last (`prev`) or the first (`first`).
4. The coda, layers 40-63; with `T > 1` layers 40-51 add ungated rank-16 LoRA updates.

`T = 1` is the base model. Each pass is a sequence of visits with keys, values and Gated DeltaNet
states of their own: 64 + 16 (T - 1) visits, 96 at `T = 3`, so a token keeps 24 attention layers'
keys and values instead of 16 and a sequence 36 Gated DeltaNet states instead of 12. The visits
alias the stored layers' weights; the context cache, checkpoints, CUDA Graphs, pipeline stages and
tensor parallelism all work per visit. The adapter's matrices stay FP32; the low-rank products
accumulate in FP32 and add into the BF16 planes they update with one rounding.

## Published artifacts

| Artifact | File | Base weights | Drafting |
|---|---:|---|---|
| [Looped Qwen3.8-27B](https://huggingface.co/WaveCut/Looped-Qwen3.8-27B-NInfer-v3) | 19.27 GiB | the official groupwise-int recipe (Q4/Q5) | Qwen3.8-27B's MTP head, z-lab's DFlash2, proposal head |
| [Looped Qwen3.8-27B GSQ-RCO IQ3_S](https://huggingface.co/WaveCut/Looped-Qwen3.8-27B-GSQ-RCO-IQ3_S-NInfer-v3) | 14.22 GiB | ISTA-DASLab's GGUF blocks | ISTA-DASLab's Q6_K MTP head, z-lab's DFlash2, proposal head |
| [Looped Ternary Bonsai 2.5 27B PTQ1_0](https://huggingface.co/WaveCut/Looped-Ternary-Bonsai-2.5-27B-PTQ1_0-NInfer-v3) | 6.40 GiB | PrismML's PTQ1_0 blocks | PrismML's MTP head, proposal head |
| [Looped Ternary Bonsai 2.5 27B PQ2_0](https://huggingface.co/WaveCut/Looped-Ternary-Bonsai-2.5-27B-PQ2_0-NInfer-v3) | 7.61 GiB | PrismML's PQ2_0 as `t2_g128_fp16` | PrismML's MTP head, proposal head |
| [Looped Ternary Bonsai 2 27B](https://huggingface.co/WaveCut/Looped-Ternary-Bonsai-2-27B-NInfer-v3) | 9.10 GiB | PrismML's PQ2_0 as `t2_g128_fp16` | ProCreations' MTP head and DFlash2, proposal head |

Every artifact carries the Vision tower and the v3.1 adapter (`passes: 3`, LoopCD omega 0.15 against
the previous pass). Each keeps its base model's own MTP head: the release's calibrated head
(`model-mtp.safetensors`, which reads the last layer's residual before the final norm) accepts
fewer drafts in NInfer than every one of them, at `T = 3` and with thinking on or off
([drafting](#drafting)); `--source mtp` converts it in their place.

## Converting

`--components ...,loop --source loop=ckpt_200.safetensors` adds the adapter; the converter reads its
metadata from `ckpt_200.json` beside it and stores every tensor as published. `--source
mtp=model-mtp.safetensors --mtp-hidden pre_norm` replaces the MTP head with the release's calibrated
one, which reads the residual before the final norm; the published artifacts keep their base
model's head instead. The other options are the base model's
([weight conversion](weight-conversion.md)).

```bash
hf download sliderforthewin/Looped-Qwen3.8-27B v3.1/ckpt_200.safetensors v3.1/ckpt_200.json \
  --local-dir loop
# The official recipe from the BF16 checkpoint, with its MTP head, Vision tower and z-lab's DFlash2 adapter.
python3 -m tools.convert --model /path/to/Qwen3.8-27B --recipe qwen3_8_27b \
  --source loop=loop/v3.1/ckpt_200.safetensors \
  --source dflash2=/path/to/Qwen3.8-27B-DFlash2 \
  --components text,vision,mtp,dflash2,loop \
  --resource chat_template.jinja=tools/chat_templates/qwen3_8.jinja \
  --proposal --name Looped-Qwen3.8-27B-ninfer-v3 --out models/Looped-Qwen3.8-27B-ninfer-v3.ninfer
# Ternary Bonsai 2.5 with PrismML's MTP head from its -mtp GGUF.
python3 -m tools.convert --model /path/to/Qwen3.8-27B --recipe bonsai2_27b_ternary \
  --source ternary=/path/to/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf \
  --source vision=/path/to/Ternary-Bonsai-2.5-27B-mmproj-BF16.gguf \
  --source loop=loop/v3.1/ckpt_200.safetensors --components text,vision,mtp,loop \
  --resource chat_template.jinja=tools/chat_templates/qwen3_8.jinja \
  --proposal --name Looped-Ternary-Bonsai-2.5-27B-PTQ1_0-ninfer-v3 \
  --out models/Looped-Ternary-Bonsai-2.5-27B-PTQ1_0-ninfer-v3.ninfer
```

The GSQ-RCO artifact takes `--recipe qwen3_8_27b_gguf --source
gguf=Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf --source vision=mmproj-Qwen3.8-27B-BF16.gguf` and keeps the
GGUF's MTP head; Bonsai 2 takes its PQ2_0 GGUF with ProCreations' MTP head and DFlash2 adapter as in
[weight conversion](weight-conversion.md#ternary-bonsai-2-and-25-27b).
On a Hadamard-rotated model (Bonsai) the adapter keeps its published matrices: its updates read
the unrotated inputs, which the engine normalizes or copies beside a rotated projection's input.

## Running

The engine runs the artifact's passes and LoopCD unless options say otherwise:

| Option | Effect | Default |
|---|---|---|
| `--loop-passes N` | passes over the core, 1 to the adapter's 8; 1 runs the base model | the artifact's, 3 |
| `--loop-cd-omega X\|auto` | LoopCD-Hidden weight on the last pass; 0 turns it off | `auto`: the artifact's 0.15 with three or more passes, 0 below |
| `--loop-cd-ref prev\|first` | LoopCD's reference: the pass before the last or the first | the artifact's, `prev` |

`ninfer`, `ninfer-serve` and `ninfer-perplexity` take them, and they enter the context cache's
identity, so a cache made with other values does not load. A request with thinking off runs without
LoopCD, as the author's evaluations do: every decode lane carries its own weight. The pass count is
fixed at startup because the keys, values and states are laid out per visit.

Everything else the base model does runs with the loop: prompt chunks, decode and verification of 1
to 64 requests, CUDA Graphs, every `--kv-dtype`, the context cache and its host and disk tiers,
perplexity and causal scoring, images, and every drafter. Refused with a loop adapter: `--lora`,
control vectors and grafts; `--tensor-attention positions`; a pipeline cut inside the core.

At `T = 3` the official artifact plans 17.4 GiB on a 24 GB card with an 8,192-token context against
17.0 GiB at `T = 1`; a token's keys and values take 1.5 times the bytes.

### Several GPUs

Pipeline stages (`--devices`) cut the stored layers; every pass of the core runs on one device, so
a cut lies at layer 24 or before it, or at layer 40 or after it (`--stage-layers 30,34` is refused).
The automatic plan counts the core's passes and the adapter's bytes. Tensor parallelism
(`--tensor-parallel`) divides the adapter with the projections it updates: the expansions of the
`qkv`, query, key, value and MLP `up` updates take the rank's rows; the reductions of the output and
MLP `down` updates take the rank's columns, and their updates join the rank's FP32 partial before
the exchange. The Gated DeltaNet `a` and `b` updates, the entry, the mixers and LoopCD run whole on
every replica. A rank without key/value heads binds no attention updates.

## Drafting

Acceptance in tokens a round, greedy, thinking off, 384 tokens, the looped Qwen3.8-27B artifact:

| Drafter | Prose | Story | Code |
|---|---:|---:|---:|
| Qwen3.8-27B's MTP head, 3 drafts | 2.45 | 2.21 | 3.17 |
| the release's calibrated MTP head, 3 drafts | 2.40 | 1.89 | 3.02 |
| calibrated MTP head, 5 drafts | 2.62 | 1.96 | 3.39 |
| DFlash2 (z-lab), 5 drafts | 2.86 | 2.12 | 3.95 |
| DFlash2, 7 drafts | 2.86 | 2.27 | 4.56 |
| DFlash2, 15 drafts | 3.10 | 2.18 | 5.11 |
| DSpine (Tencent), 7 drafts | 2.58 | 2.06 | 5.46 |
| DSpine, 15 drafts | 2.58 | 1.91 | 5.55 |
| calibrated MTP head, 3 drafts, `--lookup-ngram 3` | 2.40 | 1.87 | 2.84 |
| `T = 1`: calibrated MTP 3, DFlash2 7, DSpine 7 | 2.77, 3.23, 2.62 | 1.94, 2.33, 2.02 | 2.92, 4.16, 4.61 |

The prompts: "Explain in three sentences why the sky is blue.", a 300-word story about a lighthouse
keeper, and an ISO 8601 parser in Python with an explanation. Context lookup added nothing beside
MTP. The drafters target the visits that leave the stored layers they were trained on: DFlash2's
taps read each layer's last visit, and DSpine's target is the model's 64 stored layers.

Each base model's own MTP head accepts more drafts at `T = 3` than the release's calibrated head,
with thinking off (the three prompts above) and on (1,024 greedy tokens: the first problem of AIME
2025 I, and a Python function merging intervals with a proof of it), so every artifact keeps its own:

| MTP head, 3 drafts at `T = 3` | Prose | Story | Code | Thinking, AIME | Thinking, code |
|---|---:|---:|---:|---:|---:|
| official, Qwen3.8-27B's head | 2.45 | 2.21 | 3.17 | 3.43 | 2.47 |
| official, calibrated head | 2.40 | 1.89 | 3.02 | 3.04 | 2.14 |
| GSQ-RCO IQ3_S, ISTA-DASLab's Q6_K head | 2.85 | 2.00 | 3.17 | 3.24 | 2.34 |
| GSQ-RCO IQ3_S, calibrated head | 2.69 | 1.81 | 3.09 | 3.04 | 2.03 |

On Bonsai the heads trained on Bonsai lead by more:

| Artifact, 3 MTP drafts at `T = 3` | Prose | Code |
|---|---:|---:|
| Bonsai 2.5 PTQ1_0, PrismML's head | 2.49 | 2.99 |
| Bonsai 2.5 PTQ1_0, calibrated head | 2.09 | 2.41 |
| Bonsai 2.5 PQ2_0, PrismML's head | 2.42 | 3.27 |
| Bonsai 2, ProCreations' head | 2.85 | 3.02 |
| Bonsai 2, calibrated head | 2.16 | 2.39 |
| Bonsai 2, ProCreations' DFlash2, 7 drafts | 3.36 | 4.20 |

## Measurements

### Speed

| Looped Qwen3.8-27B, code prompt, 384 tokens | Decode, tok/s | Tokens a round |
|---|---:|---:|
| `T = 1` | 54.2 | |
| `T = 3` | 34.1 | |
| `T = 3`, Qwen3.8-27B's MTP head, 3 drafts | 93.7 | 3.17 |
| `T = 3`, the calibrated MTP head, 3 drafts | 89.3 | 3.02 |
| `T = 3`, DFlash2, 7 drafts | 129.1 | 4.56 |
| `T = 1`, DFlash2, 7 drafts | 185.8 | 4.16 |

One run each on an RTX 4090 (450 W, PCIe 4.0 x16), greedy, thinking off, a CUDA 13.4.3 build for
`75;80;86;89;120a`, November 30, 2026. `T = 3` decodes at 0.63 times `T = 1`; the visit count alone
bounds it at 0.67 (64 of 96 visits), and the entry, mixers and low-rank updates take the rest.
Looped Bonsai 2 decodes at 59.1 tok/s at `T = 3` and 158.1 to 196.8 with ProCreations' DFlash2.

### Against an FP64 reference

[`tools/reference/qwen3_5_loop.py`](../tools/reference/qwen3_5_loop.py) transcribes the base model
and the adapter in FP64 over a GGUF's decoded blocks. Over the first 446 targets of WikiText `00.txt`
with ISTA-DASLab's IQ3_S GGUF and the GSQ-RCO artifact (BF16 KV, one window):

| Run | FP64 reference, mean NLL | NInfer | Difference |
|---|---:|---:|---:|
| `T = 1` | 1.913866 | 1.915109 | +0.065% |
| `T = 2` | 1.926489 | 1.925869 | -0.032% |
| `T = 3` | 1.929020 | 1.929570 | +0.029% |
| `T = 3`, LoopCD 0.15, `prev` | 1.929884 | 1.928823 | -0.055% |
| `T = 3`, LoopCD 0.15, `first` | 1.930991 | 1.929799 | -0.062% |
| `T = 4`, LoopCD 0.15, `prev` | 1.929154 | 1.929656 | +0.026% |

The loop keeps NInfer within the base model's distance from the reference. On this text more passes
raise the NLL in both, and LoopCD moves it by less than that distance: the reference rises
0.04-0.10% with it, NInfer falls 0.04% or rises 0.01%.

### AIME 2025

All 30 problems, one sample each, thinking on with Qwen3.8's sampling (temperature 1.0, top-p 0.95,
top-k 20), at most 24,576 output tokens, scored by EvalScope 1.10.0's rule judge through the
repository's [evaluation coordinator](../eval/README.md), November 30, 2026:

| Artifact and arm | Score | Output tokens, mean (median) | At the cap | Wall time |
|---|---:|---:|---:|---:|
| Looped Qwen3.8-27B, `T = 3` with LoopCD (the default) | 24/30 (80.0%) | 8,719 (5,650) | 3 | 759 s |
| Looped Qwen3.8-27B, `T = 1` (the base model) | 19/30 (63.3%) | 13,496 (10,162) | 11 | 578 s |
| Looped Bonsai 2.5 PTQ1_0, `T = 3` with LoopCD | 20/30 (66.7%) | 13,282 (9,371) | 9 | 1,512 s |
| Looped Bonsai 2.5 PTQ1_0, `T = 1` | 20/30 (66.7%) | 14,151 (14,485) | 10 | 943 s |

The official artifact ran on an RTX PRO 6000 Blackwell Workstation Edition (600 W) with eight
requests at once and DFlash2's seven drafts, Bonsai on an RTX 4090 (450 W) with four requests and
three MTP drafts. On the official weights the loop solves five more problems with 35% fewer output
tokens; the adapter's release reports 73.3% for the base model and 90.0% for `T = 3` with LoopCD at
the same cap, one run of its own harness. On Bonsai
2.5 it solves the same 20 with 6% fewer tokens. With one sample a problem, each problem is 3.3
points.

### Several GPUs

Two RTX 3090s without peer access, the looped Qwen3.8-27B artifact with the calibrated MTP head:
two pipeline stages give one device's answers byte for byte (thinking off and on, with MTP drafts)
and its perplexity (1.894217 over 446 tokens of the reference text, cuts at 24 or 40 alike); tensor
parallelism scores 1.895213 (+0.053%, the base model's tensor-parallel distance at `T = 1` is
+0.048%), accepts the same 2.40 MTP tokens a round and decodes at 38.0 tok/s against one card's
29.4. Looped Bonsai 2.5
PTQ1_0 gives the same answer on one card, over two stages and under tensor parallelism.

### Context cache and serving

A 2,779-token prompt sent twice to `ninfer-serve` reads 2,770 tokens from the context cache the
second time with the same answer. Four concurrent requests with thinking off give the sequential
answer, and requests with thinking on run beside them with LoopCD.
