# Neutrino-2

[Neutrino-2](https://huggingface.co/FermionResearch/Neutrino-2) is Fermion Research's quantization of
[Inkling 2 Mini](https://iamwavecut.github.io/ninfer-all/docs/inkling2.html): 26.4 billion parameters in 4.80 GB, its matrices in
1 to 5 bits a weight. NInfer-all runs the release's codes and scales as stored, through Inkling 2's
executor, with Fermion Research's own draft head or Inkling 2 Mini's DSpark drafter, and Inkling 2 Mini's
vision tower, beside them. A card with 8 GB of memory holds the whole model.

Powered by Neutrino, Fermion Research.

What the [Inkling 2 guide](https://iamwavecut.github.io/ninfer-all/docs/inkling2.html) says about requests, reasoning, tool calls, KV formats, prefix
reuse, LoopCD and images applies here too, except for the [differences below](#differences-from-inkling-2).

## Run

```bash
hf download WaveCut/Neutrino-2-NInfer-all Neutrino-2-ninferall-v4.ninfer --local-dir models
ninfer-serve models/Neutrino-2-ninferall-v4.ninfer --model-id neutrino-2 --max-context 32768
```

[`configs/neutrino-2.ini`](../configs/neutrino-2.ini) starts the same with images. What a card holds, by runs on an
RTX 5080 with part of its memory taken by another process, December 28, 2026:

| Free memory | Settings | What runs |
|---|---|---|
| 9.0 GiB | `--max-context 70000 --vision` | everything on the GPU: the model, the vision tower and the draft head, 8,658 MiB in all |
| 7.6 GiB (an 8 GB card) | `--max-context 32768 --vision` | the same, 7,570 MiB |
| 7.3 GiB | `--max-context 32768 --vision` | the whole model on the GPU, 7,054 MiB; the engine keeps the tower in RAM and leaves the head out |
| 5.3 GiB (a 6 GB card) | `--max-context 32768 --expert-residency host` | the model with the head, 4,882 MiB; the experts in 3.8 GiB of pinned RAM, the most used cached on the GPU |
| 5.3 GiB | `--max-context 16384 --expert-residency disk` | the same with the experts read from the artifact, 4,890 MiB |

The model takes sampling defaults from its artifact: temperature 0.6 and top-p 0.95, the release's
server settings. The chat template states a thinking effort: `reasoning_effort` `none`, `minimal`, `low`,
`medium`, `high`, `xhigh` or `max` (0, 0.1, 0.2, 0.45, 0.8, 0.95 and 0.95; `medium` without one).

## What the weights are

Fermion Research rotates the input of each matrix before it quantizes the matrix, so that a few large
channels no longer set the scale of the rest. A stored row therefore multiplies a rotated input: signs,
then a Walsh-Hadamard transform of each block of the input, then an orthogonal mix of the blocks.

| Part | Format | Rotation of the input |
|---|---|---|
| Attention projections | 4-bit or 5-bit normal-float rows, `nf4_g128_fp16` and `nf5_g64_fp16`: an index into a table of centroids, an FP16 scale per 128 or 64 weights; some with a low-rank FP32 product beside them | 9 blocks of 256 (Q, K, V, gate, relative feature), 3 of 1,024 (output) |
| Routed experts | trellis rows of 1, 1.25, 1.5, 1.75 or 2 bits a weight, `tcq*_row_fp16`, an FP16 scale a row; each expert has its own width | 9 blocks of 256 (gate and up), 9 of 128 (down) |
| Token table and head | NF4, NF3, trellis and BF16 rows, each token in one of them | 9 blocks of 256, none for the BF16 rows |
| Everything else | FP32, which holds the release's BF16 values and its 8-bit codes times FP16 scales exactly | none |

A trellis row packs four weights into one step of 4 to 8 bits. The 16 bits that end with a step, taken
through a fixed mix, name one of 1,024 table entries and four signs. A tile of 144 steps closes on
itself, so each step can be decoded alone. [Tensor formats](https://iamwavecut.github.io/ninfer-all/docs/maintainer/tensor-formats.html) and
[storage layouts](https://iamwavecut.github.io/ninfer-all/docs/maintainer/storage-layouts.html) define the bytes.

## How it runs

- **Inputs.** One kernel turns the call's rows into the matrix's basis in FP32. The experts then read
  them as 15-bit integers, two INT8 planes with one FP32 scale a row.
- **Experts.** The kernels decode a row's codes while they multiply it. The codes are integers and so
  are the inputs, so a product is an exact integer sum times three scales, the same in every route and
  for every number of rows in a call. One or two tokens run a warp for four rows of an expert, decoded
  for each token. Three or more multiply on tensor cores, which decode a row once for up to eight tokens
  of the expert, or for 64 in a call of 256 tokens (128 on Turing) or more. The
  [device profile](https://iamwavecut.github.io/ninfer-all/docs/device-profiles.html#what-is-calibrated) of a card can move those borders.
- **Attention.** A call of up to 64 rows, a decode step of every request, reads the normal-float codes:
  the lanes of a warp each hold their own copy of the centroids and add in one order whatever the
  number of rows, and one launch takes up to eight rows. A wider call writes the matrix out in the plain basis as BF16 and multiplies it on
  tensor cores; a prompt chunk of 2,048 tokens reads every written matrix 2,048 times.
- **Head.** Its four parts multiply the same rotated row and scatter their logits to the tokens they
  hold.

### Numerical check

Fermion Research publishes its runtime under Apache-2.0. Both engines scored the same 3,000 tokens of
WikiText:

| Engine | Card | Mean NLL of 2,999 tokens | Mean difference of a token's log probability |
|---|---|---:|---:|
| RTX PRO 6000 | GPU | 8,576 MiB | 0.12 s | 0.79 s | 6.72 s | 10,400 | 9,500 | 308 | 569† | 313 | 211 |
| RTX PRO 6000 | disk | 8,998 MiB | 0.13 s | 0.82 s | 6.82 s | 10,000 | 9,300 | 287 | 533† | 268 | 192 |
| fermion-research | RTX 5070 | 1.85991 | |
| NInfer-all, MXFP8 KV (default) | RTX 5070 | 1.86054 | 0.038 |
| NInfer-all, `--kv-dtype bf16` | RTX 5070 | 1.85943 | 0.035 |
| NInfer-all, MXFP8 KV | RTX 2060 Super | 1.85984 | |
| NInfer-all, `--kv-dtype bf16` | RTX 2060 Super | 1.85913 | |
| NInfer-all, MXFP8 KV | RTX 3060 | 1.85971 | |
| NInfer-all, `--kv-dtype bf16` | RTX 3060 | 1.85922 | |
| NInfer-all, MXFP8 KV | GTX 1080 Ti | 1.86015 | |
| NInfer-all, `--kv-dtype bf16` | GTX 1080 Ti | 1.85919 | |

The log probabilities of the two engines correlate at 0.9996 to 0.9997 on the RTX 5070. Eight greedy answers of 1,098
tokens are the same with the experts on the GPU, in host memory and on disk, and with DSpark.

Fermion Research reports an average of 86.97% on nine benchmarks against 88.01% for Inkling 2 Mini's
official release. No such benchmark ran on NInfer-all.

## Measurements

Release [2026-12-28.8](https://github.com/iamwavecut/ninfer-all/releases/tag/2026-12-28.8), December
28, 2026, under the [published method](https://iamwavecut.github.io/ninfer-all/docs/performance/methodology.html#published-speeds):
one greedy request at a time with the release's defaults, the draft head among them.
The disk rows read the experts from the file in the page cache into a GPU cache of 4 GiB. Input and
output lengths head the decode columns:

| Card | Experts | GPU memory | First token, 1K | 8K | 64K | Prompt, 8K, tok/s | 64K | Decode, 1K/1K, tok/s | 1K/8K | 8K/1K | 64K/1K |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RTX 5090 | GPU | 8,524 MiB | 0.14 s | 0.91 s | 8.13 s | 9,100 | 7,800 | 363 | 324 | 259 | 210 |
| RTX 4090 | GPU | 8,408 MiB | 0.20 s | 1.35 s | 11.4 s | 6,100 | 5,600 | 284 | 254 | 236 | 177 |
| RTX 4090 | disk | 8,826 MiB | 0.22 s | 1.36 s | 11.4 s | 6,100 | 5,600 | 270 | 241 | 220 | 165 |
| RTX 3090 | GPU | 8,276 MiB | 0.39 s | 2.79 s | 25.2 s | 3,000 | 2,500 | 194 | 164 | 150 | 111 |

† This answer fell into a repetition, four fifths of it. Drafts are accepted more often in repeated text, so
the rate is above that of other text.

Each card had its default power limit, unlocked clocks and its full link. Its host ran nothing
else than the download of the next file:

- RTX PRO 6000 Blackwell Workstation Edition: 600 W, PCIe 5.0 x16, EPYC 9174F, 258 GB of RAM.
- RTX 5090: 600 W, PCIe 5.0 x16, Ryzen 9 7950X, 124 GB of RAM.
- RTX 4090: 450 W, PCIe 4.0 x16, Ryzen 9 7950X, 124 GB of RAM.
- RTX 3090: 350 W, PCIe 4.0 x16, EPYC 7352, 129 GB of RAM.

```bash
ninfer-serve Neutrino-2-ninferall-v4.ninfer --max-context 65536 --max-concurrency 1
```

This command runs the rows with experts on the GPU; `--expert-residency disk` gives the disk rows,
which draft as well. The RTX 5090 and RTX 3090 have no disk row yet. The 1K/8K answers end by themselves after 5,882 to
6,233 tokens, except the 8,192 of the RTX PRO 6000; the others have 1,024.

### Other cards

RTX 5070 12 GB at its stock 250 W, PCIe 4.0 x16, Core i7-13700F, December 26, 2026: `ninfer-serve` with one
request, `--spec none` and MXFP8 keys and values, 128 greedy tokens after each prompt. The second row is
the smallest Inkling 2 Mini artifact on the same card. Its prompts have 3,716 and 57,469 tokens, since the
two chat templates differ.

| Artifact | GPU memory, 60,000-token context | First token, 3,735 tokens | First token, 57,488 tokens | Decode after 3,735 tokens | Decode after 57,488 tokens |
|---|---:|---:|---:|---:|---:|
| Neutrino-2 | 7,758 MiB | 1.19 s | 20.82 s | 155.4 tok/s | 125.5 tok/s |
| Inkling 2 Mini UD-IQ1_M | 10,652 MiB | 1.00 s | 17.77 s | 160.5 tok/s | 125.8 tok/s |

Release 2026-12-28.1 on December 28, 2026, at stock power limits and PCIe 3.0, with images, a context of
65,536 tokens and 128 greedy tokens after each prompt. The default is Fermion Research's draft head:

| Card | Drafts | GPU memory | First token, 4,138 tokens | First token, 64,275 tokens | Decode after 4,138 tokens | Decode after 64,275 tokens |
|---|---|---:|---:|---:|---:|---:|
| RTX 2080 Ti (22 GB board), x8 | `--spec none` | 8,170 MiB | 3.18 s | 54.16 s | 80 tok/s | 66 tok/s |
| RTX 2080 Ti (22 GB board), x8 | default | 8,542 MiB | 3.33 s | 55.06 s | 101 tok/s | 78 tok/s |
| RTX 3060 12 GB, x16 | `--spec none` | 8,125 MiB | 3.73 s | 66.73 s | 63 tok/s | 52 tok/s |
| RTX 3060 12 GB, x16 | default | 8,477 MiB | 3.85 s | 66.99 s | 84 tok/s | 68 tok/s |

With the head both cards wrote the same answers as without drafts, with the same log probabilities. So did
an RTX 3070 with 8 GB (220 W, PCIe 4.0 x8), where the model, the tower and the head take 7,429 MiB with
32,768 tokens of context; a prompt of 20,284 tokens takes 12.4 s without the head and 12.8 s with it.

Older cards on December 26, 2026 with [`configs/neutrino-2.ini`](../configs/neutrino-2.ini), images and
DSpark drafts:

| Card | GPU memory | First token, 3,735 tokens | First token, 21,607 tokens | Decode after 3,735 tokens | Decode after 21,607 tokens |
|---|---:|---:|---:|---:|---:|
| RTX 2060 Super 8 GB, PCIe 3.0 x16 | 7,468 MiB | 5.20 s | 30.70 s | 71.6 tok/s | 63.2 tok/s |
| GTX 1080 Ti 11 GB, PCIe 3.0 x16 | 8,311 MiB | 33.12 s | 215.02 s | 38.2 tok/s | 31.3 tok/s |

The GTX 1080 Ti has no tensor cores: its prompts run through the kernels that a decode step uses, at
about 100 tokens a second. It suits short prompts.

With part of the experts off the GPU, on an RTX 5080 (360 W, PCIe 5.0 x16, Ryzen 7 7700X, December 28,
2026) with 5.3 GiB of free memory, that of a 6 GB card, a context of 32,768 tokens and 200 greedy tokens
of code after a prompt of 3,880:

| Experts | Decode, `--spec none` | Decode, default |
|---|---:|---:|
| `--expert-residency host` | 125.5 tok/s | 184.7 tok/s |
| `--expert-residency disk` | 95.9 tok/s | 130.8 tok/s |

## Drafting

Without `--spec` an artifact with Fermion Research's own
[draft head](https://huggingface.co/FermionResearch/Neutrino-2-Draft) drafts with it: up to seven tokens a round, one a
pass, until a draft whose probability is 0.6 or less, beside a
[context lookup](https://iamwavecut.github.io/ninfer-all/docs/ngram.html) for text that repeats what the context holds. The engine measures the
rounds and shortens them, or takes plain steps, where drafts do not pay. The model verifies every draft,
so the text stays as it is without drafts. `--spec dspark` takes Inkling 2 Mini's drafter instead, which is
the default of an artifact without the head.

Greedy answers of 600 tokens on an RTX 5080 (360 W, December 28, 2026), four chats, four programming tasks,
two Russian and two mathematical questions, tok/s; each text is the same in every row:

| Drafting | GPU memory, 32,768 tokens with images | Chat | Code | Russian | Mathematics |
|---|---:|---:|---:|---:|---:|
| `--spec none` | 7,793 MiB | 172.5 | 172.8 | 172.1 | 172.3 |
| default (`eagle3`) | 8,081 MiB | 201.7 | 292.4 | 206.9 | 279.7 |
| DSpark, 3 drafts | 8,405 MiB | 178.2 | 298.6 | 161.6 | 280.5 |

The head gains 17% on chat, 20% on Russian, 62% on mathematics and 69% on code. DSpark is 2% faster than it on
code and slower than plain steps on Russian. An edit that repeats a file of the prompt decodes at 514
tok/s with the head and 540 with DSpark, against 169 without drafts: the lookup finds most of it.

The head adds 4 to 6 ms to the first token of a prompt of 4,000 tokens, which takes 792 ms without it.

Answers of 300 tokens on slower cards, at stock power limits:

| Card | Drafting | Chat | Code | Russian | Mathematics |
|---|---|---:|---:|---:|---:|
| RTX 2080 Ti | `--spec none` | 82.0 | 83.4 | 81.6 | 81.4 |
| RTX 2080 Ti | default (`eagle3`) | 94.8 | 126.3 | 93.7 | 123.1 |
| RTX 2080 Ti | `--spec dspark` | 74.4 | 125.3 | 70.0 | 109.4 |
| RTX 3070 8 GB | `--spec none` | 86.6 | 88.2 | 86.6 | 86.6 |
| RTX 3070 8 GB | default (`eagle3`) | 102.8 | 140.6 | 102.0 | 136.2 |
| RTX 3070 8 GB | `--spec dspark` | 80.0 | 139.2 | 75.6 | 123.9 |
| RTX 3060 12 GB | `--spec none` | 65.8 | 66.9 | 65.6 | 65.7 |
| RTX 3060 12 GB | default (`eagle3`) | 71.5 | 103.3 | 74.8 | 99.2 |
| RTX 3060 12 GB | `--spec dspark` | 59.5 | 99.0 | 57.3 | 90.9 |

**Several requests.** A server of eight slots with 8,192 tokens each on the same card, answers of 300 tokens,
tok/s over all requests:

| Running requests | Chat, `--spec none` | Chat, default | Code, `--spec none` | Code, default |
|---|---:|---:|---:|---:|
| 1 | 174.1 | 210.8 | 174.2 | 300.4 |
| 2 | 238.3 | 274.8 | 265.2 | 399.3 |
| 4 | 314.2 | 343.3 | 392.1 | 386.7 |
| 8 | 409.3 | 432.7 | 573.5 | 567.5 |

## Differences from Inkling 2

- Every call takes BF16 rows. The INT8 activation paths and the read-ahead of weights and experts have
  no form for rotated rows.
- The routed experts can stay in [host memory or in the artifact](https://iamwavecut.github.io/ninfer-all/docs/inkling2.html#expert-residency). The GPU then
  copies every expert it misses: the CPU has no kernel for trellis rows, so `--expert-dma-share` changes
  nothing.
- Several GPUs can divide the experts (`--tensor-parallel`), with the head on the first one. No run on
  several GPUs has been made with this model.
- [Fermion Research's draft head](#drafting), an [EAGLE-3 drafter](https://iamwavecut.github.io/ninfer-all/docs/maintainer/eagle3.html), runs beside
  Inkling 2's drafters.

## Convert

The converter reads the release's `neutrino-2-server.weights`, checks the SHA-256 of each of its entries
and writes the codes and scales unchanged. The draft head is a file of its own, which names the server
file it was trained for by its SHA-256; the converter refuses another pair. The tower and DSpark come from
Inkling 2 Mini's GGUFs, with the release's `config.json` that describes them.

```bash
hf download FermionResearch/Neutrino-2 neutrino-2-server.weights config.json tokenizer.json \
  chat_template.jinja --local-dir models/neutrino2/hf
hf download thinkingmachines/Inkling-2-Mini config.json --local-dir models/neutrino2/inkling
hf download unsloth/Inkling-2-Mini-GGUF dspark-Inkling-2-Mini-Q8_0.gguf --local-dir models/neutrino2
hf download ggml-org/Inkling-2-Mini-GGUF mmproj-Inkling-2-Mini-Q8_0.gguf --local-dir models/neutrino2
hf download FermionResearch/Neutrino-2-Draft neutrino-2-draft-server.weights --local-dir models/neutrino2/draft

python -m tools.convert --model models/neutrino2/hf --recipe neutrino2 --name Neutrino-2 \
  --components text,vision,dspark,eagle3 --source inkling=models/neutrino2/inkling \
  --source vision=models/neutrino2/mmproj-Inkling-2-Mini-Q8_0.gguf \
  --source dspark=models/neutrino2/dspark-Inkling-2-Mini-Q8_0.gguf \
  --source eagle3=models/neutrino2/draft/neutrino-2-draft-server.weights \
  --out models/Neutrino-2-ninferall-v4.ninfer --artifact-version 4 --device cpu
```

The artifact has 5,921,088,000 bytes and 1,664 objects. The conversion took 151 seconds on an EPYC 7551P.
`--components text` gives 4,942,478,592 bytes.

`--components text` writes the text model alone and needs no `--source`. `--source weights=FILE` names a
weights file outside the `--model` folder. The DFlash2 drafter converts with `dflash2` among the
components and `--source dflash2=DIR`, as for [Inkling 2](https://iamwavecut.github.io/ninfer-all/docs/inkling2.html#converting). It
takes the first 200,058 rows of the drafter's codebooks and adds 635 MB. The published artifact leaves it out:
with four drafts and a floor of 0.5 it decoded mathematics at 185.0 tok/s, 12% faster than DSpark, and was 5%
slower on code and 14% slower on chat and Russian.

## License

The weights are under the
[Fermion Community License 1.1](https://huggingface.co/FermionResearch/Neutrino-2/blob/main/LICENSE.md). It allows
converted copies that carry the license, state their changes and show "Powered by Neutrino, Fermion
Research" where users see it. Private use, research and teaching are free. A company with less than US$1
million of revenue and of funding registers its commercial use with Fermion Research, a larger one needs a
commercial license, and nobody may use the model or its outputs to train another language model. Read the
license before you use the model in a product. Inkling 2
Mini, its drafter and its vision tower are under Apache-2.0.
