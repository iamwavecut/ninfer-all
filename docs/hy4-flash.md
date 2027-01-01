# Tencent Hy4-Flash

NInfer runs Tencent's Hy4-Flash (`HYV4FlashForCausalLM`, 42 layers, 220B parameters with the 64B of its
Engram table, about 12B active per token) as an explicit model family (`src/models/hy4_flash`, on the
Engine core it shares, `src/runtime/engine/sequence_core`) converted directly from community GGUF releases
with their ggml block formats kept as stored. Hy4.1-flash, Tencent's release of December 22, 2026, is the same text model with
other weights and uses the same family ([Hy4.1-flash](#hy41-flash)).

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
  own rows (`Q4_0`, `IQ4_NL`, `Q8_0` and other blocks that fill a row, FP8 or BF16) or in OrbitQuant's
  [rows of unequal length](#a-whole-model-from-orbitquant), read via `NgramTableReader` (`--ngram-residency disk|ram|ram-hot`).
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

This was checked on the files' tensor directories. Xylolabs' `IQ2_M` has also been converted and run,
with its own experts and with [STQ experts](#hy41-flash-with-stq-experts).

### STQ experts

The routed experts can come from an [OrbitQuant](https://github.com/iamwavecut/OrbitQuant) calibration
of the checkpoint in place of the GGUF's: rows of
[STQ tiles](https://iamwavecut.github.io/ninfer-all/docs/maintainer/tensor-formats.html#39-stq-trellis-tiles) of any width
from 1 to 8 bits, whose inputs are rotated (RPBH) and quantized to INT8. The experts of a layer may differ in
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
`experts_nR`, the numbers of its experts of `R` bits per 16 weights (an even number from 16 to 128), with
their tiles in that order in `gate_up_codes_nR` and `down_codes_nR`. The norms are every expert's, in
order. The artifact stores each width of a layer as an object of its own, and an expert keeps its
number.

In a call of up to eight tokens the activation of a pair's middle, its rotation and its quantization take one launch
(`src/ops/moe_experts/stq_products.h`). The STQ experts of Gemma 4, Flint, DeepSeek-V4.1-Flash, Inkling 2 and Mistral 5 Nano run
the same way.

The artifact runs with every placement below: experts on the GPU, in host memory or in the artifact's
files, a [CPU share](#serving-and-placements) of their misses, and `--tensor-parallel`. The cache of host and disk experts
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

A layer's expert products, sixteen experts a token, with the rotation of their inputs, in microseconds
by the number of tokens (random weights, stock power limits, December 26, 2026). The experts of 1.5 to
3 bits have the widths of the [calibration below](#hy41-flash-with-stq-experts) in its proportions:

| Card | Experts | 1 | 4 | 8 | 32 | 128 | 512 | 2,048 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| GeForce GTX 1080 Ti, 260 W | IQ2_S, IQ3_S | 582 | 1,218 | 2,308 | 8,054 | 13,966 | 19,018 | 36,482 |
|  | STQ, 1.5 to 3 bits | 550 | 2,008 | 3,734 | 10,928 | 34,974 | 56,482 | 95,848 |
|  | STQ, 2 bits | 522 | 1,922 | 3,577 | 10,566 | 25,559 | 40,580 | 71,400 |
| Tesla V100-SXM2-32GB, 300 W | IQ2_S, IQ3_S | 104 | 398 | 800 | 9,806 | 17,096 | 20,966 | 21,260 |
|  | STQ, 1.5 to 3 bits | 178 | 606 | 1,129 | 3,451 | 8,223 | 13,208 | 25,487 |
|  | STQ, 2 bits | 178 | 587 | 1,074 | 3,324 | 8,234 | 13,264 | 25,596 |
| GeForce RTX 2080 Ti, 260 W | IQ2_S, IQ3_S | 123 | 437 | 868 | 3,559 | 6,318 | 8,730 | 17,743 |
|  | STQ, 1.5 to 3 bits | 162 | 602 | 1,120 | 3,398 | 5,584 | 6,804 | 10,849 |
|  | STQ, 2 bits | 156 | 568 | 1,075 | 3,283 | 5,766 | 7,024 | 10,862 |
| GeForce RTX 3090, 350 W | IQ2_S, IQ3_S | 78 | 265 | 486 | 1,842 | 3,266 | 5,158 | 11,646 |
|  | STQ, 1.5 to 3 bits | 122 | 418 | 760 | 2,244 | 3,693 | 4,396 | 7,434 |
|  | STQ, 2 bits | 112 | 384 | 716 | 2,212 | 3,612 | 4,318 | 7,388 |
| GeForce RTX 4060 Ti, 165 W | IQ2_S, IQ3_S | 139 | 596 | 1,106 | 3,068 | 5,451 | 8,420 | 18,324 |
|  | STQ, 1.5 to 3 bits | 158 | 660 | 1,214 | 3,614 | 7,589 | 9,092 | 13,902 |
|  | STQ, 2 bits | 136 | 634 | 1,218 | 3,784 | 6,978 | 8,408 | 13,320 |
| GeForce RTX 4090, 450 W | IQ2_S, IQ3_S | 33 | 183 | 333 | 935 | 1,632 | 2,431 | 5,661 |
|  | STQ, 1.5 to 3 bits | 51 | 192 | 344 | 1,022 | 2,284 | 2,737 | 4,085 |
|  | STQ, 2 bits | 46 | 178 | 332 | 1,026 | 2,170 | 2,613 | 3,959 |
| GeForce RTX 5090, 575 W | IQ2_S, IQ3_S | 37 | 118 | 206 | 676 | 1,209 | 1,724 | 3,228 |
|  | STQ, 1.5 to 3 bits | 38 | 142 | 288 | 922 | 1,627 | 1,926 | 3,026 |
|  | STQ, 2 bits | 34 | 131 | 276 | 873 | 1,597 | 1,902 | 3,014 |
| RTX PRO 6000 Blackwell, 600 W | IQ2_S, IQ3_S | 32 | 102 | 208 | 650 | 1,154 | 1,655 | 3,106 |
|  | STQ, 1.5 to 3 bits | 36 | 120 | 266 | 840 | 1,567 | 1,861 | 2,880 |
|  | STQ, 2 bits | 32 | 115 | 257 | 798 | 1,534 | 1,830 | 2,860 |

At 128 tokens and fewer STQ rows mostly take longer than IQ blocks: 1.7 times as long for one token on a
Tesla V100, 1.4 times at 128 tokens on an RTX 4090. At 512 tokens they are faster on the V100, the RTX 2080
Ti and the RTX 3090, and at 2,048 tokens on every card from the RTX 2080 Ti on, while the V100 takes 20 %
longer there. On a GTX 1080 Ti they take 5 % less time for one token and up to 3 times as long beyond, most
at 512 tokens. Experts of 2 bits alone take from 14 % less to 5 % more time than those of several widths,
and up to 28 % less on the GTX 1080 Ti.

1.5, 1.75, 2, 2.5, 3, 4 and 5 bits have decoders of their own. The other widths share one, which takes longer.
The gate and up products of a layer on an RTX 4080 SUPER, sixteen experts a token on the faster route, in
microseconds by the number of tokens:

| Bits | Decoder | 1 | 8 | 64 | 512 |
|---:|---|---:|---:|---:|---:|
| 2 | own | 42 | 205 | 323 | 739 |
| 5 | own | 48 | 296 | 513 | 1,092 |
| 1 | shared | 56 | 228 | 274 | 1,028 |
| 2.25 | shared | 56 | 262 | 454 | 1,050 |
| 3.625 | shared | 56 | 285 | 487 | 1,066 |
| 8 | shared | 114 | 403 | 517 | 1,089 |

One expert's 4,608 rows on one thread of a Ryzen 9 5950X take 1.4 to 1.7 ms at the first seven widths and 1.6
to 1.9 ms at the others.

STQ experts gain where the bus carries most misses and lose where the CPU computes them. On an RTX 4060 Ti
(PCIe 3.0 x4) with a six-core Ryzen 5 5600G, a decode step of a random three-layer model at 2 bits took
21.2 ms against 29.3 with every miss copied, 7.7 against 4.4 with every miss on the CPU, and 8.4 to 8.9
against 5.0 to 5.3 with the default share.

### A whole model from OrbitQuant

A calibration of the whole text model needs no GGUF. The recipe `hy4_flash_orbitquant` takes one folder:

| Files | Contents |
|---|---|
| `experts-layer-NN.safetensors` | the routed experts, as [above](#stq-experts) |
| `trunk-*.safetensors`, `embed.safetensors` | the other matrices, the output head and the token table: STQ tiles `NAME.codes_nR` of `R` bits per 16 weights (an even number from 16 to 128) and the rows' BF16 norms `NAME.norms` |
| `engram-layer-N.safetensors` | the Engram table in [rows of unequal length](https://iamwavecut.github.io/ninfer-all/docs/maintainer/tensor-formats.html#311-engram-rows-of-unequal-length) |
| `rest.safetensors` | the other text tensors as the checkpoint has them |

```bash
python3.11 -m tools.convert --model "$hf" --recipe hy4_flash_orbitquant \
  --source orbitquant=/path/to/Hy4.1-flash-orbitquant \
  --source dfly2=/path/to/Hy4.1-flash-orbitquant/draft-cal5.safetensors \
  --components text,dfly2,engram --device cpu --out models/hy4.1-flash-stq.ninfer
```

`$hf` needs the checkpoint's `config.json`, tokenizer files, chat template and `generation_config.json`,
no weights. `--components text` and `--components engram` write the model and its table as two
artifacts. Tiles, norms, table rows and BF16 tensors are copied as they are. The `dfly2` component is the
[draft model](#drafts-by-the-dfly2-draft-model); leave it and its source out for a model without one.

The multipliers of the n-gram hash are drawn from the seed in `config.json`, as the checkpoint's own
code draws them, and the token map is the checkpoint's `lookup_table`. As there, a token past the map
counts as the padding token, and the padding token owns no n-gram. The GGUFs map those tokens
to themselves.

The image encoder comes from the release's mmproj ([images](#images)).

The attention keeps its latent keys and values in the rotated basis of `kv_b_proj`, so queries and sums
are multiplied by its decoded rows without another rotation. The latents are not quantized, while a
PyTorch model of the same files rounds them to INT8.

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

# Two GPUs that divide the routed experts of host memory, where the experts do not fit them together.
./build/apps/ninfer-serve models/hy4-flash-q2km.ninfer \
  --tensor-parallel --devices 0,1 --expert-residency host --max-context 32768
```

A prompt runs in chunks of 2,048 tokens, or of 1,024 or 512 where the device memory is short. With every
expert on the devices, the first keeps at least 320 MiB for CUDA graphs and kernels, or 256 MiB with
`--no-cuda-graph`.

Decode calls and the checks of drafts replay a CUDA graph for up to eight rows, wherever the experts are. The
first call of a width runs without the graph and loads its kernels, the second captures it; startup makes
both for the widths that `--max-concurrency` and the drafts can reach. Decode tok/s with the experts in host
memory, without graphs and with them (200 tokens an answer, 300 with DFly2, the same texts):

| Card, artifact | Drafts | Chat | Code | Edit |
|---|---|---:|---:|---:|
| RTX A4500, STQ (1.5 to 3 bits) | none | 26.1 → 27.7 | 25.8 → 27.4 | 24.6 → 26.0 |
| RTX A4500, STQ (1.5 to 3 bits) | context lookup | 26.1 → 28.0 | 25.8 → 27.7 | 42.0 → 44.4 |
| RTX A4500, STQ (2.4 bits) | DFly2 | 38.7 → 40.0 | 47.4 → 49.0 | 62.2 → 64.1 |
| RTX 5060 Ti, GGUF IQ2_XXS | context lookup | 27.8 → 29.1 | 28.0 → 29.2 | 44.1 → 45.7 |
| Two RTX 5060 Ti, `--tensor-parallel` | context lookup | 28.4 → 32.6 | 29.3 → 33.6 | 59.0 → 75.4 |

On the two cards 2, 4 and 8 clients together went from 42.2, 69.4 and 88.9 tok/s to 50.1, 85.5 and 112.7. On one
card they gained at most 6%: the misses of a wide call take most of its time.

With experts in host memory or files, a longer prompt runs up to eight chunks block by block (a span), as on
[Gemma 4](https://iamwavecut.github.io/ninfer-all/docs/gemma4.html#expert-residency), so each block's
missing experts cross the bus once a span instead of once a chunk. Every chunk computes what it would alone.
The span's residual streams and Engram rows, 822 MiB for 16,384 tokens with a Q4_0 table, come from the
automatic expert cache while the span runs and go back to it for decoding; beside a fixed
`--expert-cache-mib` they stay on the device, in at most half the memory left. The startup log names the
span. It is one prompt step: other requests decode before and after it, not between its chunks.

With experts in host memory, a prompt step of 9 to 64 tokens, such as the next message of a chat, runs as a
decode call of that many requests does: CPU threads compute a share of the routed experts that the device
cache lacks, and the rest cross the bus. Decode calls of 9 to 64 requests have that share with experts in
files too. This holds where the cache of the first device has fewer slots than the experts it serves, and
`--expert-dma-share 1` turns the share off. Hy4.1-flash with experts in host memory, December 27, 2026,
against the engine before this share, which copied every missing expert of such calls:

| First token of a prompt of | STQ, RTX A4500: every miss copied | With the CPU's share | GGUF, RTX 5060 Ti: every miss copied | With the CPU's share | GGUF, two RTX 5060 Ti: every miss copied | With the CPU's share |
|---|---:|---:|---:|---:|---:|---:|
| 16 tokens | 356 ms | 230 ms | 615 ms | 277 ms | 239 ms | 166 ms |
| 32 tokens | 496 ms | 297 ms | 845 ms | 412 ms | 307 ms | 217 ms |
| 64 tokens | 700 ms | 430 ms | 1,155 ms | 580 ms | 489 ms | 362 ms |
| 96 tokens, no share | 753 ms | 751 ms | 1,348 ms | 1,357 ms | 527 ms | 527 ms |

| Clients, 200 tokens each | STQ, RTX A4500: every miss copied | With the CPU's share | GGUF, RTX 5060 Ti: every miss copied | With the CPU's share |
|---|---:|---:|---:|---:|
| 12 | 22.0 tok/s | 34.7 tok/s | 15.6 tok/s | 39.3 tok/s |
| 16 | 23.6 tok/s | 37.7 tok/s | 16.1 tok/s | 41.1 tok/s |

STQ: experts of 1.5 to 3 bits, RTX A4500 (20 GB, 200 W, PCIe 4.0 x16) with a Threadripper PRO 9965WX. GGUF:
ISTA-DASLab's GSQ-RCO `IQ2_XXS`, RTX 5060 Ti 16 GB (180 W, PCIe 4.0 x8) with a Threadripper PRO 3955WX, one card
and two with `--tensor-parallel`. All ran without the Engram table. The first tokens are medians of four texts,
one request at a time. The clients ran one round with `--max-concurrency 16` and contexts of
32,768 tokens (STQ, which left the cache 153 experts) or 4,096 (GGUF); the speed is all their tokens over the
whole time. STQ experts give the same bits with and without
the share. GGUF experts take the vector kernels in these calls and the matrix kernels otherwise ([GGUF
products](https://iamwavecut.github.io/ninfer-all/docs/gguf.html#products)), which round differently.

With `--interleave-prompts`, Hy4-Flash on one device with host or disk experts
(`--expert-residency host` or `disk`, without `--expert-cache-mib`) pauses its prompt steps between
blocks so other requests can run there. Its KV caches are fixed, and it needs no VMM. It needs
`--max-concurrency` at least 2 and supports `--spec none` or context lookup (`--lookup-ngram N`);
the DFly2 drafter, `--kv-page-budget`, device experts, fixed expert caches and multi-device runs
are refused at startup. Prompt spans stay off while the option is on, and image prompts do not
pause. Use `--spec none` (or `--spec none --lookup-ngram N`) explicitly: with host experts and at
most eight slots, automatic `--spec` on an artifact carrying DFly2 selects the DFly2 drafter, which
is refused ([execution behavior](https://iamwavecut.github.io/ninfer-all/docs/scheduling.html#interleaving-a-long-prompt)).

With `--tensor-parallel`, experts in host memory or files are divided too: each device serves a run of
consecutive experts of every block from its own cache, over its own bus and with its own CPU threads
([expert parallelism](https://iamwavecut.github.io/ninfer-all/docs/maintainer/tensor-parallelism.html#expert-parallelism-of-the-other-moe-families)). Without
`--tensor-split` the shares follow each device's free memory and bus. On eight random
three-layer models, with matrices of 1.5 to 7.875 bits and layers of mixed widths, the logits equal one device's
bit for bit.

A chunk's length changes how its products round. In a prompt of more than 1,024 tokens the engine may keep a
checkpoint. A chunk ends there with the experts on the devices, while host and disk experts move the
checkpoint back to the end of a whole span, and a prompt with no span before it keeps none. So a greedy
answer after such a prompt may differ between these placements, and between chunk sizes. Over equal chunks
two cards and one gave the same bits.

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

[Prompt spans](#serving-and-placements) with the same artifact on an RTX 4090 (24 GB, 450 W, PCIe 4.0
x16, driver 595.112.13, CUDA 13.4) with an EPYC 7502 and 251 GB of RAM, December 26, 2026:
`ninfer-serve --max-context 70000 --max-concurrency 1`, one greedy request of 128 tokens a cell, one
run. Release 2026-12-26.8 ran the prompts chunk by chunk and gave the same answers.

| Experts | Prompt | First token before | With spans | Prefill before | With spans |
|---|---:|---:|---:|---:|---:|
| `host` | 3,682 | 3.3 s | 1.9 s | 1,130 tok/s | 1,980 tok/s |
| `host` | 14,275 | 10.0 s | 5.4 s | 1,430 tok/s | 2,630 tok/s |
| `host` | 56,931 | 36.2 s | 21.7 s | 1,570 tok/s | 2,620 tok/s |
| `host`, `--expert-cache-mib 4096` | 56,931 | 40.7 s | 20.3 s | 1,400 tok/s | 2,810 tok/s |
| `disk`, the file in the page cache | 56,961 | 79.3 s | 21.9 s | 719 tok/s | 2,600 tok/s |

Decode keeps its rate: the two builds in turn gave 22.3 to 23.8 and 22.3 to 24.0 tok/s after 3,700
tokens with `host`. The log probabilities of 14,418 tokens in windows of 12,288 have the same sum
with and without spans, 45253.24294351161. A span holds up the other requests for longer than a
chunk: with two clients, the longest pause of a stream grew from 1.6 to 6.3 s while the other
request read 48,000 tokens. All pauses above 200 ms together fell from 31.6 to 16.6 s, and that
request's first token came after 45 s instead of 66 s.

AngelSlim's `Q4_K_M_MTP_Q8_0_Prune25` (384 of 512 experts a block, 139,749,200,640 bytes with its FP8
Engram table) on an RTX 4090 (450 W, driver 620.73, CUDA 13.4) with 385 GB of RAM, December 23, 2026:
`--expert-residency host --max-context 66000`, one greedy request through `ninfer`, 256 tokens after a
prompt of Wikipedia text, one run a cell, no drafts; the first token is the prompt over its rate.
Prompt attention and the ranking of the experts have become faster since this run.

| Prompt | First token | Prefill | Decode |
|---:|---:|---:|---:|
| 4,074 | 5.7 s | 717 tok/s | 22.8 tok/s |
| 63,807 | 90 s | 707 tok/s | 19.0 tok/s |

### Hy4.1-flash from one and two RTX 4090 cards

[NInfer 2026-12-28.8](https://github.com/iamwavecut/ninfer-all/releases/tag/2026-12-28.8), December 28, 2026, by the
[method of the published speeds](https://iamwavecut.github.io/ninfer-all/docs/performance/methodology.html#published-speeds): greedy requests one at a time
with the release's defaults, one run. These measurements predate the image weights in both files
and DFly2.1 in the 2-bit file. In this test the [2.4-bit artifact](#hy41-flash-from-orbitquant-alone) drafts with its
[DFly2 model](#drafts-by-the-dfly2-draft-model) unless its experts are on disk, the [2-bit one](#hy41-flash-with-stq-experts) by
[context lookup](#drafts-by-context-lookup), which gains where the answer repeats the prompt, as the code of 1K/1K does:

| Card | Artifact | Experts | GPU memory | First token, 1K | 8K | 64K | Prompt, 8K, tok/s | 64K | Decode, 1K/1K, tok/s | 1K/8K | 8K/1K | 64K/1K |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RTX 4090 | 2.4 bits | RAM | 23,794 MiB | 1.15 s | 2.64 s | 21.3 s | 3,100 | 3,000 | 69 | 72 | 70 | 68 |
| RTX 4090 | 2.4 bits | disk | 23,632 MiB | 1.47 s | 2.70 s | 21.5 s | 3,000 | 3,000 | 35 | 36 | 34 | 35 |
| RTX 4090 | 2 bits | RAM | 23,784 MiB | 0.99 s | 2.60 s | 21.1 s | 3,200 | 3,000 | 64 | 44 | 43 | 43 |
| RTX 4090 | 2 bits | disk | 23,638 MiB | 1.28 s | 2.64 s | 21.3 s | 3,100 | 3,000 | 30 | 34 | 34 | 34 |
| Two RTX 4090 | 2.4 bits | RAM | 23,812 + 23,664 MiB | 0.41 s | 2.72 s | 22.3 s | 3,000 | 2,900 | 106 | 100 | 108 | 94 |
| Two RTX 4090 | 2 bits | GPU | 23,552 + 23,462 MiB | 0.31 s | 2.59 s | 21.2 s | 3,200 | 3,000 | 108 | 55 | 54 | 52 |

Host: RTX 4090 cards (450 W, PCIe 4.0 x16, driver 610.57.04), Threadripper 3970X, 189 GB of RAM. The server took 48 GiB of host memory with the
2.4-bit experts in RAM and 41 GiB with the 2-bit ones. For the disk rows the file was in the page cache; from a drive they
[decode more slowly](#drafts-by-the-dfly2-draft-model). Command: `ninfer-serve MODEL --ngram-table TABLE --max-context 65536
--max-concurrency 1` with `--expert-residency host` or `disk`, on two cards also `--tensor-parallel --devices 0,1`.

### Hy4.1-flash with STQ experts

The published [Hy4.1-flash OrbitQuant
STQ](https://huggingface.co/WaveCut/Hy4.1-flash-OrbitQuant-STQ-2bit-NInfer-all) artifact
([recipe](https://iamwavecut.github.io/ninfer-all/docs/recipes.html#hy41-flash)) gives every expert 1.5,
1.75, 2, 2.5 or 3 bits within the size of 2 bits for all, 37.3 GB. The other matrices and the table are
those of Xylolabs' `IQ2_M`, whose own experts are `IQ2_S` and `IQ3_S` blocks. Measured on RTX 4090 cards
(450 W, PCIe 4.0 x16, driver 610.57.04, CUDA 13.4) with two EPYC 7742 and 1,007 GB of RAM, December 26,
2026.

The loss over 95 answers that the original model wrote (130,077 tokens, at most 2,048 a row), in nats a
token, and how often the most likely token is the original's:

| Experts | Run by | Model without the table | Loss | Same first choice |
|---|---|---:|---:|---:|
| Original | PyTorch | | 0.3702 | |
| STQ, 1.5 to 3 bits | PyTorch | | 0.4502 | 92.09 % |
| STQ, 1.5 to 3 bits | NInfer | 45.4 GB | 0.4507 | 91.99 % |
| `IQ2_S`, `IQ3_S` | NInfer | 56.3 GB | 0.4508 | 91.76 % |

The two artifacts do not differ measurably here: the loss by -0.0001 (95 % interval over the answers -0.005
to 0.005), the first choice by 0.23 points (-0.01 to 0.45). The calibration read other answers of the same
model, so these texts favour it.

Six short requests, a tool call and the answer to its result among them, had the same greedy answers in all
three placements, and on two cards also without drafts.

With the experts divided over two cards, in host memory and on disk, the model returned the same log
probabilities for 18,672 prompt tokens, bit for bit. So it did for the 288 tokens of three greedy answers to
short prompts, also with none, half or all of the experts that the cache lacked computed by the CPU. After
a longer prompt the placements [may answer differently](#serving-and-placements).

### Hy4.1-flash from OrbitQuant alone

A [conversion without a GGUF](#a-whole-model-from-orbitquant),
[published](https://huggingface.co/WaveCut/Hy4.1-flash-OrbitQuant-STQ-2.4bit-NInfer-all) with its draft model:
experts of 1.5 to 3 bits, 2.38 on average (44.2 GB), the other matrices and the token table in 5 bits
(4.2 GB), and an Engram table in rows of unequal length. Its model takes 49.1 GB, 49.7 with the draft
model, and its table 25.0 GB, against 45.4 and 35.6 GB of the older artifact with a GGUF's other matrices.
Measured on RTX 4090 cards (450 W, PCIe 4.0 x16, driver 595.99.02, CUDA 13.4) with two EPYC 7532 and 503 GB
of RAM, December 26, 2026.

The loss over 95 answers that the original model wrote (130,077 tokens), in nats a token, and how often the
most likely token is the original's:

| Model | Run by | Loss | Same first choice |
|---|---|---:|---:|
| Original | PyTorch | 0.3707 | |
| This conversion | PyTorch | 0.4143 | 93.69 % |
| This conversion, experts in host memory, on one card and on two | NInfer | 0.4148 | 93.51 % |

NInfer and PyTorch choose the same first token at 97.60 % of the positions, and their losses differ by 0.043 a
token in the mean of the absolute values. One card and two gave the same 154,954 log probabilities, bit for
bit. PyTorch rounds the attention's latents to INT8, NInfer does not.

Two 24 GB cards do not hold every expert of this conversion beside its state: a start with
`--tensor-parallel` alone fails at 4,096 tokens of context already. With `--expert-residency host` their caches held
17,992 of the 20,992 experts at 66,000 tokens and 16,543 at 262,144. The process took 43 GiB of
host memory in `ninfer` and 51 GiB in `ninfer-serve`; the table stays on disk.

## Drafts by the DFly2 draft model

Hy4.1-flash comes with a draft model, DFly2.1 (`dfly_layers` in the checkpoint): five layers that propose
the next seven tokens in one pass. The `dfly2` component of an artifact holds it, and `--spec dfly2`
drafts with it. The recipes `hy4_flash_gguf` and `hy4_flash_orbitquant` read it with
`--source dfly2=FILE`, from the checkpoint's own BF16 tensors or from OrbitQuant's 5-bit STQ file, for a
target of the same width, vocabulary and attention geometry.

- A pass reads the newest token, which the target has not computed yet, and the target's last hidden
  state at the token before it. The block's rows are that token and six mask tokens. The embedding and the
  output head are the target's.
- Layer `i` of the draft model attends to what one sparse layer of the target (25, 29, 33, 37 and 41) keeps
  in its latent cache: at the positions which that layer's index chose for its last token, and at the
  block's rows up to its own. The draft model has no cache of its own, so a prompt, a restored prefix and
  a rejected draft cost it nothing.
- A correction of low rank adds to each row's logits what follows from the token before it, so the
  seven drafts are drawn one after another from one pass.
- A confidence head scores each draft. `--draft-confidence C` ends a round before the first draft that
  scores below `C`; `0` verifies all. `--draft-tokens N` takes the first `N` of the seven.

A context lookup may run beside it (`--lookup-ngram`): where it finds a copy, the copy is verified, else
the draft model's block. Requests that decode together share one pass of the draft model and one
verification of at most eight rows, which the Engine divides by the drafts' confidence. The experts may
be on the GPUs, in host memory or in files, on one card or divided over several; the draft model runs on
the first card. With `--gumbel-sampling` a sampled request draws its drafts with the keys its own tokens
use, so more of them are accepted.

Drafts accepted a round, all seven verified: a draft counts where it is the target's first choice and
every draft before it is the text. Both sides ran the OrbitQuant conversion with its 5-bit draft model
over the same positions of answers that the original model wrote.

| Text | Blocks | NInfer | PyTorch |
|---|---:|---:|---:|
| 95 answers of up to 2,048 tokens | 18,229 | 2.46 | 2.47 |
| 15 talks of 8,192 tokens, before token 2,048 | 960 | 2.56 | 2.53 |
| The same, from 2,048 to 4,096 | 961 | 3.29 | 3.23 |
| The same, from 4,096 on | 1,919 | 3.71 | 3.73 |

Decode tok/s without drafts / with a context lookup alone (`--spec none --lookup-ngram 8`) / by default, and
the drafts accepted a round by default: `ninfer-serve` with the OrbitQuant conversion,
`--expert-residency host --max-context 66000 --max-concurrency 1`, on two cards also `--tensor-parallel
--devices 0,1`. RTX 4090 cards (450 W, PCIe 4.0 x16, driver 620.73.04, CUDA 13.4), Threadripper PRO 7965WX,
385 GB of RAM, greedy answers of 400 tokens (770 for the edit), the second of two runs, December 27, 2026:

| Text | Prompt | One card | Two cards | Accepted |
|---|---:|---:|---:|---:|
| Chat answer | 73 | 44.9 / 44.9 / 60.8 | 43.8 / 43.8 / 66.4 | 0.9 |
| Code | 83 | 41.9 / 41.2 / 76.5 | 43.9 / 43.9 / 104.7 | 2.5 |
| File of 95 lines back with an edit | 718 | 40.0 / 69.7 / 97.2 | 43.3 / 91.8 / 168.9 | 6.2 |
| Reasoning | 111 | 45.6 / 48.5 / 79.5 | 46.3 / 50.8 / 103.1 | 1.8 |
| Summary | 4,092 | 43.3 / 43.4 / 72.4 | 43.0 / 42.6 / 92.0 | 2.5 |
| Summary | 63,992 | 40.5 / 40.9 / 69.8 | 41.5 / 41.2 / 83.4 | 2.0 |

The first token came 1.6 s after a prompt of 4,092 tokens and 24.3 s after one of 63,992, on two cards 1.4 and
23.3 s, with drafts and without. The server took 51.2 GiB of host memory, 41.2 GiB of it pinned for the
experts, and the expert cache filled the cards to 23.1 GiB.

Beside the draft model the default lookup proposes the
[rows of tables](https://iamwavecut.github.io/ninfer-all/docs/ngram.html#rows-of-a-table) alone. `--lookup-ngram 8`
adds copies, which take the place of better drafts: the edit accepted 644 of 766 drafts against 663 of 738
and decoded at 96.0 against 97.2 tok/s on one card and 156.9 against 168.9 on two, the reasoning at 77.4
against 79.5 and 99.0 against 103.1.

With `--expert-residency disk` on one card and the file in the page cache, the first four texts decoded at
44.3, 47.0, 53.8 and 55.9 tok/s with `--spec dfly2` against 37.4, 33.1, 30.2 and 37.4 without drafts; the
server took 10 GiB of host memory beside the page cache. With the file's pages dropped twice a second, so that nearly every missing expert came from an NVMe drive, answers of 150 tokens decoded
slower with drafts in one run: chat 10.8 against 13.8 tok/s, reasoning 13.9 against 14.2 and the edit 8.8
against 10.3. So the server does not draft with disk experts unless `--spec dfly2` asks for it, which pays
where the page cache holds the file.

Several clients, tok/s of all of them, each sending the chat, code, edit and reasoning prompts in turn for up
to 200 tokens an answer: one card, `--max-context 16384 --max-concurrency` at the number of clients, one run:

| Clients | No drafts | Context lookup alone | Default |
|---:|---:|---:|---:|
| 2 | 50.2 | 53.8 | 61.4 |
| 4 | 57.3 | 58.8 | 59.6 |
| 8 | 71.3 | 69.8 | 67.3 |

A round has eight rows, so eight requests that decode at once leave none for drafts, while the draft model
takes 0.5 GiB of the expert cache. For a server that is always that busy, turn it off with `--spec none`.

A pass over several tokens rounds apart from a pass over one, so a greedy answer may leave the one without
drafts. Over 1,536 positions of four answers the log probabilities of the text differed by 0.031 in the mean of
the absolute values, by 0.44 at the 99th percentile and by 0.88 at most, the most likely token at 1.7 % of
the positions, and the loss was 0.346 against 0.347. Of the answers above, the edit was the same text with
drafts and without; the others parted after 150 to 608 characters. A round whose last drafts are rejected left
the same bits as a round kept whole.

## Drafts by context lookup

Without `--spec` and without a draft model in the artifact, servers of up to eight slots with the experts
on the GPUs or in host memory draft with `--lookup-ngram 8`: where the reply repeats its context, the tokens that followed there are proposed, and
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

- **Reasoning:** `<think:opensource>` / `</think:opensource>`. `reasoning_effort` `none` or `off`, or
  `enable_thinking: false`, turns it off; the engine passes the official chat template its own value
  for that, `no_think`, which requests do not accept.
- **Tool calls:** `<tool_calls:opensource><tool_call:opensource>NAME<arg_key:opensource>K</arg_key:opensource><arg_value:opensource>V</arg_value:opensource></tool_call:opensource></tool_calls:opensource>`.
  A forced `tool_choice` ends the generation prompt with the function's name, and
  `<arg_key:opensource>` where the function requires a parameter; a reply that makes another
  function of the name returns as text.
- **Structured output:** a response format constrains the text after `</think:opensource>`; beside
  tools the response may be a block of the calls above instead. Strict tools are refused with HTTP
  400.
- **Default sampling:** `temperature = 0.9`, `top_p = 1.0`, `top_k = 0` (uncapped).

## Images

Both [Hy4.1-flash downloads](https://iamwavecut.github.io/ninfer-all/docs/models.html#hy41-flash)
include the image encoder, projector and DFly2.1. Use the Engram table from the same repository.
The image component adds 289 MiB. On a 24 GB RTX 4090, one request at a time with the experts
in RAM, the following options run both the image encoder and the draft model:

```bash
ninfer-serve --config configs/hy4.1-flash-host.ini --vision --vision-residency overlay \
  --max-context 4096 --max-concurrency 1 --vision-max-merged 1024 --spec dfly2
```

For the 2.4-bit experts, select `configs/hy4.1-flash-2.4bit-host.ini`. The two files share
the same image weights. Each draft layer reads its target layer's cached latents. In the 2-bit
file the five draft KV projections use Tencent's BF16 rows for unrotated latents. In the
2.4-bit file they use STQ rows for the rotated latents.

OrbitQuant fitted 4-bit STQ matrices on 26 calibration images.
On 11 separate images the mean per-image relative squared error at the projector output was
0.003075, compared with 0.023829 for the same size without calibration. The fitted matrices
take 223.8 MB. At 3 and 5 bits the errors were 0.008927 and 0.001604 at 168.0 and 279.6 MB.
These errors measure the image representation. Answer quality depends on the text weights too.

The release's vision tower converts from the llama.cpp mmproj GGUF (projector `hy_v4_flash`) into the
model's artifact, with `vision` among the `--components` beside `text`; `--vision` then turns it on:

```bash
python3.11 -m tools.convert --model "$hf" --recipe hy4_flash_gguf --components text,engram,vision \
  --source gguf=/path/to/Hy4.1-flash-00001-of-00002.gguf \
  --source vision=/path/to/mmproj-Hy4.1-Flash.gguf --out models/hy4.1-flash.ninfer

./build/apps/ninfer-serve models/hy4.1-flash.ninfer --vision
```

The checkpoint's `config.json` must include `vision_config`. The converter stores the matrices
in BF16 and the norms, biases and position grid in FP32. With `hy4_flash_gguf`, add
`--source orbitquant=FOLDER` to replace selected matrices with
[calibrated STQ tiles](https://iamwavecut.github.io/ninfer-all/docs/weight-conversion.html).
Use the artifact names, for example `vision/layers/0/attention/qkv` for the combined projection.
STQ products use rotated INT8 inputs. The tower can mix bit widths across blocks. Both resident
and streamed execution use the stored products.

- **Size:** an image's sides are rounded to multiples of 32 pixels between 4,096 and 4,194,304 pixels
  (Lanczos), with one side at most 200 times the other. It takes `(height / 32) * (width / 32 + 1)`
  prompt positions, at most 4,914; `--vision-max-merged` lowers that bound.
- **Tower:** 27 pre-LayerNorm blocks (width 1152, 16 heads) over 16 x 16 patches with a learned
  128 x 128 position grid, resampled bilinearly to the image's own grid; a projector merges 2 x 2
  patches into one position, and a learned row ends each row of them.
- **Placement:** with the experts in host memory or files the tower's matrices (853 MiB in BF16) stay in pinned
  host memory, and an encode passes the blocks' through two slots on the first device while the block
  before computes (`--vision-residency overlay`, the default there); with the experts on the GPU they
  are resident (`resident`). Both give the same rows bit for bit. The encode's scratch is the prompt
  chunks' own workspace. A 1,536-patch image took 38 ms streamed and 27 ms resident on an RTX 3090,
  128 and 41 ms on an RTX 5060 Ti behind four PCIe lanes. `cpu` is refused. With `--tensor-parallel`
  the tower runs on the first device alone.
- **Rotary positions:** the release's interleaved M-RoPE. Of the 32 frequency pairs of a query, key,
  indexer query or pooled key, 12 turn by a token's time position, 10 by its height and 10 by its
  width. A text token's three are equal; an image's positions share one time and take their row and
  column (the newline included) from there, and the text behind the image goes on after the larger of
  its rows and columns. The draft model follows the same positions. A prompt without images has the
  positions it has without the tower.
- **Text model:** image positions own no n-gram of the Engram table; the n-grams of the tokens behind
  them hold the image token's id.
- **Video** is refused.

`tools/reference/hy4_flash_vision.py` is the FP64 reference of the tower.

## Limitations

- F16 MLA KV and F16 pooled indexer caches only (`--kv-dtype bf16` or `fp16`).
- Context-lookup speculative decoding (`--lookup-ngram`, up to `--lookup-draft-tokens` drafts a
  round, at most 7; by default 3 of a copy, 7 while a single request's copies are accepted whole, and 7 of a
  [table's rows](https://iamwavecut.github.io/ninfer-all/docs/ngram.html#rows-of-a-table)) and the
  [DFly2 draft model](#drafts-by-the-dfly2-draft-model) are the only drafting. Several requests
  [share a round](#drafts-by-context-lookup) of at most eight rows. The multi-token-prediction block of
  some GGUFs is not read.
- No pipeline stages (`--devices` without `--tensor-parallel`).
