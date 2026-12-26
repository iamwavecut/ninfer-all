# Tencent Hy4-Flash

NInfer runs Tencent's Hy4-Flash (`HYV4FlashForCausalLM`, 125B total / 13B active parameters, 42
layers) as an explicit model family (`src/models/hy4_flash`, `src/runtime/engine/hy4_flash_core`)
converted directly from community GGUF releases with their ggml block formats kept as stored.
Hy4.1-flash, Tencent's release of December 22, 2026, is the same text model with other weights and
uses the same family ([Hy4.1-flash](#hy41-flash)).

Hy4-Flash uses the [context cache](https://iamwavecut.github.io/ninfer-all/docs/context-cache.html#context-cache-of-the-other-families). Before
its first prefill step a request can reuse a longer prefix that another request just stored.

## Architecture

- **4-stream identity Hyper-Connections (iHC):** 4 parallel residual streams (`hidden_size = 3072`,
  `hc_mult = 4`) around both attention and FFN with sandwich RMSNorm (`post_attention_norm`,
  `post_ffw_norm`) and a learned 4-stream collapse before the final norm and output head.
- **Hybrid Gated MLA with learnable attention sinks:** `q_lora_rank = 1024`, `kv_lora_rank = 512`,
  `qk_nope_head_dim = 192`, `qk_rope_head_dim = 64`, `v_head_dim = 256`, sigmoid output gate, and
  per-head learnable attention sinks (`attn_sinks`).
  - 30 sliding-window layers (`n_head = 64`, `sliding_window = 512`, `rope_theta = 1e4`)
  - 12 sparse MLA layers (`n_head = 32`, `rope_theta = 1e7`) using a compressed k-pool indexer
    (`index_heads = 16`, `index_dim = 128`, `index_kpool = 4`, `index_topk = 2048`). Completed
    4-token pooled keys are cached once in F16 (`[max_ctx / 4][128]`), avoiding full-history
    recomputation on each decode step.
  - A prompt's attention runs in groups of 64 tokens whose scores and sums are matrix products over
    the keys and values that any token of the group reads. The indexer scores a group's tokens
    against all pooled keys in one product.
- **Latent MoE:** Layer 0 is a dense SwiGLU FFN (`intermediate_size = 13824`). Layers 1..41 are
  latent MoE blocks (`512` routed experts, `top_k = 16`, sigmoid routing with learned bias and
  renormalization × `3.998`) projecting `[3072 -> 1536]`, running `[1536, 1536]` experts with
  clamped SwiGLU (`limit = 10.0`), projecting `[1536 -> 3072]`, and adding 1 unclamped shared
  expert (`[3072, 1536]`).
- **Engram:** 4 blocks at 0-based layers `[1, 11, 21, 31]` (`ngram_size = 3`, `heads_per_ngram = 8`,
  `head_dim = 96`), stored embedded or as a separate table artifact (`--ngram-table`) in the GGUF's
  own rows (`Q4_0`, `IQ4_NL`, `Q8_0` and other blocks that fill a row, FP8 or BF16), read via `NgramTableReader` (`--ngram-residency disk|ram|ram-hot`).
  The rows stay in the file by default, so prefer a `Q8_0` Engram shard where one is available; the
  4-bit ones are for machines short of disk space
  ([which table to use](https://iamwavecut.github.io/ninfer-all/docs/flash-tables.html#which-table-to-use)).

## Conversion

Recommended community GGUF quantizations:

- **24 GB GPU + 64–96 GB RAM (`kaitchup/Hy4-flash-dondon-GGUF`, `Q2_K_M`):** 56.26 GB model weights
  (BF16 `output.weight`, `Q8_0` dense/attention/shared/latent, `IQ2_S` expert gate/up, `IQ3_S`
  expert down) + 35.64 GB `Q4_0` Engram shard.
- **128 GB+ RAM (`Xylolabs/Hy4-flash-GGUF`, `Q4M-E4`):** higher-precision `Q4` experts + `Q4_0`
  Engram shard.

Other GGUFs of the model convert in any block type ([formats](https://iamwavecut.github.io/ninfer-all/docs/gguf.html#formats)), those whose
experts store gate and up rows in different types included, and expert-pruned ones: the artifact
takes the GGUF's experts per block (384 of 512 in AngelSlim's `Q4_K_M_MTP_Q8_0_Prune25`).

The converter reads the config, tokenizer and chat template from Tencent's Hugging Face checkpoint.
Pass the GGUF weights as named sources. For the dondon Q2_K_M release with the Q4_0 Engram table,
build a single artifact with this command.

```bash
hf=/path/to/tencent/Hy4-flash
gguf=/path/to/Hy4-flash-dondon-GGUF
weights="$gguf/Hy4-flash-dondon-Q2_K_M-00001-of-00002.gguf"
table="$gguf/Hy4-flash-dondon-engram-Q4_0.gguf"

python3.11 -m tools.convert --model "$hf" --recipe hy4_flash_gguf \
  --source gguf="$weights" --source engram="$table" \
  --components text,engram --device cpu --rows-per-chunk 16384 \
  --out models/hy4-flash-q2km.ninfer
```

To share an Engram artifact between compatible models, build the components separately.
The text conversion reads the table to record its digest.

```bash
python3.11 -m tools.convert --model "$hf" --recipe hy4_flash_gguf \
  --source gguf="$weights" --source engram="$table" \
  --components text --device cpu --out models/hy4-flash-q2km-text.ninfer

python3.11 -m tools.convert --model "$hf" --recipe hy4_flash_gguf \
  --source gguf="$weights" --source engram="$table" \
  --components engram --device cpu --out models/hy4-flash-engram-q4_0.ninfer
```

### Hy4.1-flash

[Hy4.1-flash](https://huggingface.co/tencent/Hy4.1-flash) has Hy4-Flash's text config, tokenizer, chat
template and sampling defaults. Pass its checkpoint folder as `--model` and one of its GGUFs with the
same recipe. The Engram table belongs to the weights, so take the one of the same GGUF. The recipe
accepts the tensors of these files:

| GGUF | Weights | Engram table |
|---|---|---|
| [Xylolabs](https://huggingface.co/Xylolabs/Hy4.1-flash-GGUF) `IQ2_M`, `IQ3_XXS`, `IQ4_XS`, `Q3_K_M`, `Q4_K_M`, `Q5_K_M`, `Q6_K`, `Q8_0` | 56.3 to 165.9 GB | `IQ4_NL`, 35.6 GB |
| [AngelSlim](https://huggingface.co/AngelSlim/Hy4.1-flash-GGUF) `IQ2_CH`, `IQ2_AH`, `Q3_K`, `Q4_K_M` | 62.7 to 105.0 GB | FP8, 63.4 GB |
| AngelSlim `SPARK-4Bit` (NVFP4 experts) | 162.5 GB with the table | `Q8_0` |

This was checked on the files' tensor directories. No Hy4.1-flash artifact has been run yet, so the
measurements below are Hy4-Flash's.

### STQ experts

The routed experts can come from an [OrbitQuant](https://github.com/iamwavecut/OrbitQuant) calibration
of the checkpoint in place of the GGUF's: rows of
[STQ tiles](https://iamwavecut.github.io/ninfer-all/docs/maintainer/tensor-formats.html#39-stq-trellis-tiles) at 1.5, 1.75, 2, 2.5, 3 or
4 bits, whose inputs are rotated (RPBH) and quantized to INT8. The experts of a layer may differ in
width. All other matrices stay the GGUF's. The 20,992 experts take 37.3 GB at 2 bits, 55.9 GB at 3 and
74.5 GB at 4; `IQ2_S` gate and up rows with `IQ3_S` down rows take 53.0 GB.

Name the folder with the calibration's `experts-layer-NN.safetensors` files as the source `experts`.
Install `orbitquant` in the converter's environment: it draws the rotation from the seed that the
files name. The conversion compares its rounds, Hadamard block, permutation and signs with the
calibration's, whose digests the files hold, and stops if they differ.

```bash
python3.11 -m tools.convert --model "$hf" --recipe hy4_flash_gguf \
  --source gguf="$weights" --source engram="$table" \
  --source experts=/path/to/Hy4.1-flash-experts \
  --components text,engram --device cpu --out models/hy4.1-flash-stq2.ninfer
```

The files must hold every expert layer, with INT8 activations of one scale a row (`absmax_int8`). A
layer of one width has the tensors `gate_up_codes` and `down_codes`. A layer of several has
`experts_nR`, the numbers of its experts of `R` bits per 16 weights (24, 28, 32, 40, 48 or 64), with
their tiles in that order in `gate_up_codes_nR` and `down_codes_nR`. The norms are every expert's, in
order. The artifact stores each width of a layer as an object of its own, and an expert keeps its
number.

The artifact runs with every placement below: experts on the GPU, in host memory or in the artifact's
files, a CPU share of the decode misses, and `--tensor-parallel`. The cache of host and disk experts
gives each width slots for the same share of its experts. `--tensor-parallel` divides the bytes of
each layer's experts, so a device's count may differ between layers. On random three-layer models at
2, 3 and 4 bits all placements returned the same logits bit for bit.
`src/ops/moe_experts/stq_expert_cpu.h` computes the products of `stq_rows.h`; a change to either keeps
their bits equal. CPUs with AVX-512 run the AVX2 code.

STQ rows decode more slowly than IQ blocks on the CPU and take fewer bytes over the bus. One expert's
4,608 rows on a Ryzen 5 5600G (AVX2, random weights, microseconds). Each value is the lower of two
runs. The host ran other services, and the runs differed by up to 28 %:

| Tokens | Threads | STQ 2 bits | STQ 3 bits | STQ 4 bits | IQ2_S |
|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 1,663 | 1,625 | 1,585 | 558 |
| 1 | 6 | 288 | 286 | 284 | 104 |
| 1 | 12 | 244 | 263 | 259 | 97 |
| 4 | 1 | 1,995 | 2,021 | 1,965 | 977 |
| 4 | 6 | 398 | 412 | 370 | 205 |
| 4 | 12 | 305 | 335 | 320 | 171 |

A layer's expert products on an RTX 4060 Ti (165 W), sixteen experts a token, with the rotation of
their inputs, in microseconds:

| Tokens | STQ 2 bits | IQ2_S and IQ3_S |
|---:|---:|---:|
| 1 | 151 | 156 |
| 2 | 333 | 303 |
| 4 | 661 | 597 |
| 8 | 1,259 | 1,111 |
| 64 | 5,712 | 4,419 |
| 128 | 6,913 | 5,450 |
| 512 | 8,375 | 8,294 |
| 2,048 | 13,347 | 18,022 |

A decode step of a random three-layer model with two MoE layers of 128 experts, none of them cached,
on the same RTX 4060 Ti (PCIe 3.0 x4) and Ryzen 5 5600G, in milliseconds (the median of five runs of
400 steps, two series):

| `--expert-dma-share` | STQ 2 bits | IQ2_S and IQ3_S |
|---:|---:|---:|
| `1` | 21.2, 21.3 | 29.3, 29.6 |
| `0.7` | 14.9, 14.9 | 20.4, 20.7 |
| `0.4` | 8.6, 8.6 | 11.5, 11.7 |
| `0` | 7.7, 7.7 | 4.4, 4.6 |
| `auto` | 8.4, 8.9 | 5.0, 5.3 |

So STQ experts are the faster ones where the bus carries most misses, and the slower ones where the
CPU does. No calibrated Hy4.1-flash has been run yet: these numbers say nothing about its quality or
whole-model speed.

## Serving and Placements

To change the number of routed experts per token, see
[experimental MoE routing](https://iamwavecut.github.io/ninfer-all/docs/options.html#experimental-moe-routing).

```bash
# One 24 GB GPU, routed experts in host memory and the separate Engram table on disk.
./build/apps/ninfer-serve models/hy4-flash-q2km-text.ninfer \
  --ngram-table models/hy4-flash-engram-q4_0.ninfer \
  --expert-residency host --max-context 32768

# Two GPUs that hold the model together, routed experts divided, Engram in the model artifact.
./build/apps/ninfer-serve models/hy4-flash-q2km.ninfer \
  --tensor-parallel --devices 0,1 --max-context 32768
```

A prompt runs in chunks of 2,048 tokens, or of 1,024 or 512 where the device memory is short. With every
expert on the devices, the first keeps at least 320 MiB for CUDA graphs and kernels, or 256 MiB with
`--no-cuda-graph`.

The full Q2_K_M model with the Q4_0 table produced the same total negative log-likelihood,
379.2275899511633, on one RTX 3090 with host experts and on four that divide the experts, across 135
targets in the first 560 bytes of the repository's
[WikiText sample](../eval/corpora/perplexity-1m/data/wikitext/00.txt). The scoring context was
256 tokens and the stride was 128. With host or disk experts, a prompt can use both experts already on
the GPU and experts copied for this call. The engine includes both sets in each token’s weighted
sum. Repeating a nine-token prompt on the full model produced identical BF16 logits with a cold
or warm expert cache at 0 and 512 MiB.

`ninfer-serve --kv-page-budget N` keeps the sparse layers' latent KV and pooled index keys of every
sequence in one pool of N MiB instead of one `--max-context` cache each ([Shared KV page pool](https://iamwavecut.github.io/ninfer-all/docs/memory.html#shared-kv-page-pool)).

## Measurements

The Q2_K_M model with its Q4_0 table on RTX 3090 cards at 400 W (PCIe 4.0, CUDA 12.9) with 503 GB of
RAM, December 25, 2026: `--max-context 70000 --spec none`, one greedy request through `ninfer`, 256
tokens after a prompt of 4,066 or 64,068 tokens. One card keeps the routed experts in host memory
(`--expert-residency host`), four divide them (`--tensor-parallel`).

| Cards | Prefill, 4K | Decode, 4K | Prefill, 64K | Decode, 64K |
|---:|---:|---:|---:|---:|
| 1 | 899 tok/s | 27.3 tok/s | 1,020 tok/s | 23.8 tok/s |
| 4 | 1,500 tok/s | 47.6 tok/s | 1,530 tok/s | 45.1 tok/s |

AngelSlim's `Q4_K_M_MTP_Q8_0_Prune25` (384 of 512 experts a block, 139,749,200,640 bytes with its FP8
Engram table) on an RTX 4090 (450 W, driver 620.73, CUDA 13.4) with 385 GB of RAM, December 23, 2026:
`--expert-residency host --max-context 66000`, one greedy request through `ninfer`, 256 tokens after a
prompt of Wikipedia text, one run a cell, no drafts; the first token is the prompt over its rate.
Prompt attention and the ranking of the experts have become faster since this run.

| Prompt | First token | Prefill | Decode |
|---:|---:|---:|---:|
| 4,074 | 5.7 s | 717 tok/s | 22.8 tok/s |
| 63,807 | 90 s | 707 tok/s | 19.0 tok/s |

## Drafts by context lookup

Without `--spec`, servers of up to eight slots with the experts on the GPUs or in host memory draft with
`--lookup-ngram 8`: where the reply repeats its context, the tokens that followed there are proposed, and
one pass verifies them. `--spec none` turns it off. Requests that decode together share a round of at
most eight rows, which the Engine
[divides](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#drafts-with-several-slots) by
what each request's copies are worth. A pass over several rows rounds apart from single steps, so a
greedy answer may differ from the one without drafts, as it does between numbers of clients.

Decode tok/s of all clients, without drafts / default. Each client sends prompt after prompt and takes
up to 300 greedy tokens an answer; the edits ask for a file of 45 lines back with one change. A context
of 4,096 tokens, the Q2_K_M model, RTX 3090 (400 W), one run, December 25, 2026:

| Experts | Text | 1 client | 2 | 4 | 8 |
|---|---|---:|---:|---:|---:|
| Four GPUs | Chat | 46.0 / 46.0 | 83.5 / 83.9 | | 230 / 231 |
| Four GPUs | Code | 46.0 / 47.9 | 83.9 / 85.0 | | 231 / 233 |
| Four GPUs | Edits | 45.1 / 98.7 | 82.0 / 152 | | 221 / 224 |
| Host memory, one GPU | Chat | 23.6 / 24.6 | 38.5 / 37.3 | 49.2 / 47.9 | |
| Host memory, one GPU | Edits | 22.9 / 40.7 | 37.6 / 51.1 | 53.4 / 57.1 | |

## Frontend Dialect

Hy4-Flash shares the Qwen3.5 frontend in its Hy4 dialect:

- **Reasoning:** `<think:opensource>` / `</think:opensource>`, with `reasoning_effort=no_think`
  (or `enable_thinking: false` / `reasoning_effort=off`) disabling reasoning through the official
  chat template.
- **Tool calls:** `<tool_calls:opensource><tool_call:opensource>NAME<arg_key:opensource>K</arg_key:opensource><arg_value:opensource>V</arg_value:opensource></tool_call:opensource></tool_calls:opensource>`.
  A forced `tool_choice` ends the generation prompt with the function's name, and
  `<arg_key:opensource>` where the function requires a parameter; a reply that makes another
  function of the name returns as text.
- **Structured output:** a response format constrains the text after `</think:opensource>`; beside
  tools the response may be a block of the calls above instead. Strict tools are refused with HTTP
  400.
- **Default sampling:** `temperature = 0.9`, `top_p = 1.0`, `top_k = 0` (uncapped).

## Limitations

- F16 MLA KV and F16 pooled indexer caches only (`--kv-dtype bf16` or `fp16`).
- Context-lookup speculative decoding (`--lookup-ngram`, up to `--lookup-draft-tokens` drafts a
  round, at most 7; by default 3 of a copy and 7 of a [table's rows](https://iamwavecut.github.io/ninfer-all/docs/ngram.html#rows-of-a-table)) is the only drafting. Several
  requests [share a round](#drafts-by-context-lookup) of at most eight rows. The
  releases' DFly2 drafters (`dfly_layers`), the multi-token-prediction block of some GGUFs and the
  vision encoder are not read, so images are refused.
- No pipeline stages (`--devices` without `--tensor-parallel`).
