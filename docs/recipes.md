# Launch recipes

Choose a profile for [your GPU and memory budget](https://iamwavecut.github.io/ninfer-all/docs/choose.html).
Use [the catalog](https://iamwavecut.github.io/ninfer-all/docs/models.html) to download the matching model and any required table.
Start `ninfer-serve --config` in the directory that contains `models/`.
When using the Bash downloader in a checkout, set `export NINFER_MODEL_DIR="$PWD/models"` first.

Each [configuration](https://iamwavecut.github.io/ninfer-all/docs/configuration.html#launch-configuration-files) in [configs/](../configs/) lists its model and target hardware.
Command-line arguments override the file. The examples below change the context, port or artifact path.
See [shared flags](https://iamwavecut.github.io/ninfer-all/docs/options.html) and [server flags](https://iamwavecut.github.io/ninfer-all/docs/server-options.html) for all settings.

```bash
ninfer-serve --config configs/bonsai2.5-27b-mtp.ini --max-context 131072 --port 9000
ninfer-serve /data/Ternary-Bonsai-2.5-27B-PQ2_0-ninfer-v3.ninfer --config configs/bonsai2.5-27b-mtp.ini
```

## Where to keep MoE experts

On a smaller GPU, move the routed experts to system RAM or disk. Leave room on the GPU for the
other weights, the context, temporary buffers and the expert cache. A shorter context frees GPU
memory. Choose one [placement](https://iamwavecut.github.io/ninfer-all/docs/options.html#common-options) for each launch.

| Option | Where the routed experts stay | When to use it |
|---|---|---|
| `--expert-residency device` | GPU | All weights and the working memory fit on the card. |
| `--expert-residency host` | Pinned system RAM | The card is small and the host has RAM to spare. |
| `--expert-residency disk` | Model file | RAM is limited. Reading uncached experts can slow generation. |

These options apply to [Qwen4-35B-A3B](#qwen4-35b-a3b), [Flash-Next](https://iamwavecut.github.io/ninfer-all/docs/qwen3-8-flash-next.html#run),
[Edge0](https://iamwavecut.github.io/ninfer-all/docs/edge0.html#run), [Gemma 4 26B-A4B](https://iamwavecut.github.io/ninfer-all/docs/gemma4.html#expert-residency), [Flint](https://iamwavecut.github.io/ninfer-all/docs/flint.html#expert-residency),
[Mistral 5 Nano](#mistral-5-nano), [Inkling 2 Mini](https://iamwavecut.github.io/ninfer-all/docs/inkling2.html#expert-residency), [Hy4-Flash](https://iamwavecut.github.io/ninfer-all/docs/hy4-flash.html#serving-and-placements)
and [native Qwen MoE](https://iamwavecut.github.io/ninfer-all/docs/maintainer/qwen3_5-model.html#routed-expert-residency).
For [DeepSeek-V4.1-Flash](#deepseek-v41-flash), use the host or disk recipe on one card.
Dense models such as Ternary Bonsai 2.5 and Gemma 4 31B have no routed experts.

## Container or build

The image keeps the files in `/opt/ninfer/configs`. Its working directory is `/models`; `-w /`
makes a file's `models/` paths reach the mounted `/models`:

```bash
docker run --rm --gpus all -p 8080:8080 --ulimit memlock=-1 -w / \
  -v "$PWD/models:/models" -v ninfer-cache:/cache \
  ghcr.io/iamwavecut/ninfer-all:cuda13.4 serve --config /opt/ninfer/configs/bonsai2.5-27b-mtp.ini
```

A build listens on 127.0.0.1:8080 unless `--host` and `--port` (or `host` and `port` in a file) say
otherwise; the container listens on 0.0.0.0:8080 unless they do.

## Flags in these recipes

Each entry of a file is a flag without its dashes (`kv-dtype = rk8v4` is `--kv-dtype rk8v4`, a switch
is `true`):

| Flag | What it sets |
|---|---|
| `--model-id` | the public model name in the API |
| `--max-context`, `--kv-capacity` | each sequence's context ceiling, and the shared KV capacity (`auto` takes what is free after the weights; omitted means `auto` with the default hybrid prefix cache and `--max-context` with the checkpoint catalog) |
| `--kv-dtype` | KV-cache storage: ten formats from `bf16` to `rk2v4-e8`, the lossless `bf16p` among them, and the trellis-coded `sk4v4`, `sk4v2` and `sk2v2`; `rk8v4` is the all-round choice, `rk4v4` the longest windows ([context and memory](https://iamwavecut.github.io/ninfer-all/docs/memory.html#context-and-memory)) |
| `--gdn-state-fp16` | keep the Gated DeltaNet recurrent state in FP16 |
| `--rope-yarn` | past the native window, YaRN instead of plain RoPE |
| `--spec`, `--draft-tokens`, `--draft-model` | Drafting method, number of proposals per round and companion artifact for DMTP or DSpine. See [the options for each drafter](https://iamwavecut.github.io/ninfer-all/docs/options.html#common-options) for supported widths. |
| `--adaptive-mtp` | pick each round's width from the drafts' measured survival: MTP, and on Qwen3.5-core models DFlash, DFlash2 and DSpine (`--draft-tokens` or half) |
| `--vision`, `--vision-residency`, `--vision-max-merged` | image and video input, where the tower lives (by default on the GPU, in host memory with host or disk experts or where the context needs its device memory), and the merged-token budget of one item |
| `--max-concurrency` | Up to 64 active requests with `--spec none` or `--spec mtp`, up to 8 with a block drafter. See [server options](https://iamwavecut.github.io/ninfer-all/docs/server-options.html#server-options) for `auto` and limits on drafting. |
| `--devices` | Two to eight CUDA devices for [pipeline stages](https://iamwavecut.github.io/ninfer-all/docs/maintainer/pipeline-stages.html) on Linux or Windows, or for [tensor parallelism](https://iamwavecut.github.io/ninfer-all/docs/maintainer/tensor-parallelism.html#tensor-parallelism) with `--tensor-parallel`. Check the model guide for support. |
| `--expert-residency`, `--expert-cache-mib` | [Where to keep MoE experts](#where-to-keep-moe-experts) and how much GPU memory to use for their cache |
| `--ngram-table`, `--ngram-residency` | Table file and row storage. Match the table to [Flash-Next](https://iamwavecut.github.io/ninfer-all/docs/flash-tables.html#which-table-to-use), [Qwen4-35B-A3B](https://iamwavecut.github.io/ninfer-all/docs/qwen4-35b-a3b.html#the-n-gram-tables), [Edge0](https://iamwavecut.github.io/ninfer-all/docs/edge0.html), [DeepSeek-V4.1-Flash](https://iamwavecut.github.io/ninfer-all/docs/deepseek-v41.html#the-engram-table) or [Hy4-Flash](https://iamwavecut.github.io/ninfer-all/docs/hy4-flash.html#serving-and-placements). |
| `--disk-kv-path`, `--disk-kv-gib`, `--disk-kv-restore`, `--no-disk-kv-write` | the disk tier of the context cache |

## Ternary Bonsai 2 27B

The fastest single stream, MTP, the largest context a 24 GB card holds, and a disk tier.

```bash
# Fastest single stream: DFlash2 with five drafts over the full 262,144-token window of rk8v4.
ninfer-serve --config configs/bonsai2-27b-dflash2.ini

# MTP drafting through the proposal head: --spec mtp --draft-tokens 3.
ninfer-serve --config configs/bonsai2-27b-mtp.ini

# The largest context a 24 GB card holds: 958,464 tokens of rk4v4 with --rope-yarn.
ninfer-serve --config configs/bonsai2-27b-max-context.ini

# Adaptive MTP over 198,400 tokens and a 64 GiB disk tier that keeps evicted conversations
# (--disk-kv-path /var/cache/ninfer; give another path on the command line).
ninfer-serve --config configs/bonsai2-27b-disk-tier.ini
```

- **Draft count.** Five drafts are the all-round choice. Seven are faster on short answers; after
  long documents three to seven win ([draft length](https://iamwavecut.github.io/ninfer-all/docs/performance/reference-2026-09.html#draft-length)).
- **Images.** `--vision --vision-residency overlay --vision-max-merged 12288` adds them. The encode
  borrows the drafter's memory, so the whole window still fits a 24 GB card.
- **Past 958,464 tokens.** The RTX 5090 and the PRO 6000 hold the 1,048,576-token maximum with
  `rk4v4`, DFlash2 or MTP included; the RTX 5090 holds 974,848 with `rk8v4`. Filled to 1,048,576
  tokens, the model misses the code at 90% (about 943K); up to about 880K it found every code on
  every card.

## Ternary Bonsai 2.5 27B

PQ2_0 with MTP, and the largest context a 24 GB card holds with PTQ1_0.

```bash
# PQ2_0 with three MTP drafts and a 262,144-token rk8v4 window.
ninfer-serve --config configs/bonsai2.5-27b-mtp.ini

# PTQ1_0 the same way; `run.sh bonsai2.5-27b-ptq1_0` starts this.
ninfer-serve models/Ternary-Bonsai-2.5-27B-PTQ1_0-ninfer-v3.ninfer --config configs/bonsai2.5-27b-mtp.ini

# Long context on 24 GB. PTQ1_0 uses rk4v4 and YaRN for 1,019,904 tokens.
ninfer-serve --config configs/bonsai2.5-27b-max-context.ini
```

On a [16 GB Tesla V100](https://iamwavecut.github.io/ninfer-all/docs/performance/bonsai-2-5-2026-11.html#older-cards), use 32,768 tokens
with `rk8v4`. For one chat, start with PTQ1_0 without drafting.

```bash
ninfer-serve models/Ternary-Bonsai-2.5-27B-PTQ1_0-ninfer-v3.ninfer \
  --max-context 32768 --kv-capacity 32768 --kv-dtype rk8v4 --gdn-state-fp16 --spec none

# If you have PQ2_0, keep MTP and shorten the context.
ninfer-serve --config configs/bonsai2.5-27b-mtp.ini --max-context 32768 --kv-capacity 32768
```

- **Which artifact.** In the [November comparison](https://iamwavecut.github.io/ninfer-all/docs/performance/bonsai-2-5-2026-11.html),
  PTQ1_0 decoded a single request faster without drafts and held longer contexts. PQ2_0 led on
  prefill and with MTP on the four main cards. For PTQ1_0 with INT8 KV on RTX 4090 and 5090,
  [three MTP drafts](https://iamwavecut.github.io/ninfer-all/docs/performance/gpu-comparison-2026-12.html#bonsai-ptq1_0-draft-settings) raised median decode speed at both lengths.
- **Past 1,019,904 tokens.** 1,019,904 is the RTX 4090's window; the RTX 3090 holds 1,032,192, and
  the RTX 5090 and the PRO 6000 the 1,048,576-token maximum with `rk4v4` and either artifact, MTP
  included.

## Loyal 6GB

[Loyal 6GB](https://huggingface.co/WaveCut/Loyal-6GB-NInfer-all) is Loyal AI's ternary Qwen3.8-27B for assistants and tool
calls, with the base model's MTP head and vision tower and a DFlash2 drafter in one file.

```bash
# 12 GB (RTX 3060): 131,072 tokens of rk4v4 with seven DFlash2 drafts.
ninfer-serve --config configs/loyal-6gb.ini

# 262,144 tokens on the same card with three MTP drafts.
ninfer-serve --config configs/loyal-6gb.ini --spec mtp --draft-tokens 3 \
  --max-context 262144 --kv-capacity 262144
```

One greedy request of 256 new tokens on an RTX 3060 at 170 W (`rk8v4`, `--max-context 70000`):

| Drafts | Decode after 4,082 tokens | After 63,822 | Prompt of 4,082 tokens | Of 63,822 |
|---|---:|---:|---:|---:|
| `--spec none` | 50.4 tok/s | 40.5 | 817 tok/s | 663 |
| `--spec mtp --draft-tokens 3` | 127.2 | 102.3 | 790 | 642 |
| `--spec dflash2 --draft-tokens 7` | 143.7 | 118.1 | 794 | 660 |

- **Presence penalty.** The configuration sets 1.5, Loyal AI's value for conversations with tool calls. Without
  `--presence-penalty` the server samples requests with tools without one.
- **Memory.** The 131,072 tokens leave 1.09 GiB of the 12 GB card free, the 262,144 tokens 184 MiB. With `rk8v4` the
  131,072 tokens and DFlash2 do not fit.
- **Quality.** On the quick set of `ninfer-perplexity` it scores 6.144 against Ternary Bonsai 2's 5.631 (lower is better):
  Bonsai 2 predicts plain text and code better at nearly the same size.

## Qwen3.8-27B

The official `groupwise-int` artifact and the GSQ-RCO IQ3_S release.

```bash
# The official artifact on a 24 GB card: DFlash2 with five drafts over 192,512 tokens of rk4v4.
ninfer-serve --config configs/qwen3.8-27b-dflash2.ini

# GSQ-RCO IQ3_S on a 24 GB card: the native 262,144 tokens in rk8v4, DFlash2 with five drafts.
ninfer-serve --config configs/qwen3.8-27b-iq3s.ini
```

- **The official artifact with `rk8v4`.** The same speculation fits 131,072 tokens on an RTX 4090.
  An RTX 5090 takes the full 262,144 with either KV format.
- **More context with a drafter.** `--full-draft-head --ngram-draft-tokens 0` drafts through the full
  output head without copy drafting and gives back about 0.8 GiB with DFlash2: 167,936 tokens of
  `rk8v4` on an RTX 4090 ([largest context](https://iamwavecut.github.io/ninfer-all/docs/performance.html#largest-context)).
- **IQ3_S.** Its file leaves the drafter to the engine: DFlash2 with five drafts on Ampere and newer
  cards, MTP on older ones. On an RTX A5000 it took 20.3 GiB and answered a prompt of 255,067 tokens.
  With `--spec mtp --draft-tokens 3` it holds 413,696 tokens of `rk8v4` on an RTX 4090, and
  `--vision` adds images.
  With [INT8 KV and one request](https://iamwavecut.github.io/ninfer-all/docs/performance/gpu-comparison-2026-12.html#qwen38-iq3_s-draft-settings), DFlash2 led at 512 tokens
  with five drafts on the RTX 4090 and seven on the RTX 5090. At 32,768 tokens the highest
  medians came from MTP 3 on the RTX 4090 and DFlash2 5 on the RTX 5090.

## Qwen3.8-27B fine-tunes

Huihui abliterated, HauhauCS Aggressive and MXFP8-CRACK. All three have the official Qwen3.8-27B
identity, so the Qwen3.8-27B recipes above serve them too. CRACK is smaller (16.96 GiB instead of
19.03) and has no DFlash2 adapter. Their cards' configurations:

```bash
# Huihui abliterated on one RTX 3090: 198,400 tokens of rk8v4 with MTP and Vision
# (--vision --vision-residency overlay --vision-max-merged 12288).
ninfer-serve --config configs/qwen3.8-27b-abliterated.ini

# HauhauCS Aggressive: DFlash2 with seven drafts over 131,072 tokens of rk4v4.
ninfer-serve --config configs/qwen3.8-27b-hauhaucs.ini

# MXFP8-CRACK: MTP over 196,608 tokens of rk8v4.
ninfer-serve --config configs/qwen3.8-27b-crack.ini
```

On an RTX A5000 (24 GB, December 24, 2026) the HauhauCS file took 21.3 GiB and answered a prompt of
125,067 tokens; CRACK with a larger window, 221,184 tokens, took 23.1 GiB and answered one of 215,067.

## Looped Qwen3.8-27B

The [loop adapter](https://iamwavecut.github.io/ninfer-all/docs/looped-qwen.html#the-published-adapter) on the official artifact with DFlash2, and on
Bonsai 2.5 PTQ1_0 serving four requests.

```bash
# Three passes with LoopCD and DFlash2's seven drafts over 65,536 tokens of rk8v4: 22 GiB of a 24 GB
# card, 167.2 tok/s on an RTX 4090.
ninfer-serve --config configs/looped-qwen3.8-27b-dflash2.ini

# Looped Bonsai 2.5 PTQ1_0 with MTP: four requests over 32,768 tokens each on a 24 GB card,
# 305 tok/s together on an RTX 4090.
ninfer-serve --config configs/looped-bonsai2.5-27b-mtp.ini
```

- **The base model.** Without `--loop-adapter`, or with `--loop-passes 1`, the same artifact runs
  without the loop: 222.8 tok/s with DFlash2 on the RTX 4090 ([looped Qwen3.8-27B](https://iamwavecut.github.io/ninfer-all/docs/looped-qwen.html#speed)).
- **Memory.** Three passes keep 1.5 times the keys and values a token of one, so the same KV memory
  holds two thirds of the base model's tokens.

## Qwen3.8-Flash-Next

Every expert on the GPUs, in pinned host memory, or on disk.

```bash
hf download WaveCut/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-NInfer-all \
  Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-ninfer-v3.ninfer --local-dir models
hf download WaveCut/Edge0-ngram-table-FP8-NInfer-all \
  Edge0-ngram-table-FP8-ninfer-v3.ninfer --local-dir models

# Every expert on one GPU of 48 GB or more, 32,768 tokens; the table's rows read from its file.
ninfer-serve --config configs/qwen3.8-flash-next-device.ini

# Every expert on two 24 GB GPUs that divide each layer, up to four DFlash2 drafts a round.
ninfer-serve --config configs/qwen3.8-flash-next-two-gpus.ini

# One 24 GB GPU: the experts in pinned host memory, the most used of them cached on the GPU.
ninfer-serve --config configs/qwen3.8-flash-next-host.ini

# One 24 GB GPU and little RAM: the experts stay in the file and stream into a GPU cache.
ninfer-serve --config configs/qwen3.8-flash-next-disk.ini

# The container, experts in host memory.
docker run --rm --gpus all -p 8080:8080 --ulimit memlock=-1 -w / \
  -v "$PWD/models:/models" -v ninfer-cache:/cache \
  ghcr.io/iamwavecut/ninfer-all:cuda13.4 serve --config /opt/ninfer/configs/qwen3.8-flash-next-host.ini
```

- **Other releases.** IQ3_S, the Coder IQ1_M build and Gyro Coder take the same files with their own artifact on
  the command line (`ninfer-serve models/<file>.ninfer --config ...`) and the same table. The
  [performance page](https://iamwavecut.github.io/ninfer-all/docs/performance-flash.html#qwen38-flash-next) shows the placements measured for each.
- **Gyro Coder.** The 16 GB of experts of [this coding build](https://huggingface.co/WaveCut/Qwen3.8-Flash-Next-Gyro-Coder-TQ2_0-NInfer-all) also
  fit a 24 GB card without drafts: `--expert-residency device --spec none`
  ([speeds](https://iamwavecut.github.io/ninfer-all/docs/qwen3-8-flash-next.html#gyro-ggufs)).
- **Memory.** Host experts pin 34 GB of RAM for Q2_0, 50 GB for IQ3_S, 25 GB for the Coder build and
  16 GB for Gyro Coder. Disk experts need under 1 GB of RAM; the page cache does the rest. The GPU expert cache
  takes what is free after startup, or `--expert-cache-mib`.
- **The n-gram table.** These commands read Edge0's FP8 table (48.38 GiB), the recommended one
  ([which table to use](https://iamwavecut.github.io/ninfer-all/docs/flash-tables.html#which-table-to-use)). Only when disk space
  is short, download the releases'
  [IQ4_NL table](https://huggingface.co/WaveCut/Qwen3.8-Flash-Next-ngram-table-NInfer-all)
  (26.92 GiB) and pass it with `--ngram-table`. The models name that one, so the engine reports the
  difference when it loads FP8. The rows are read
  from the file, 16 per token, unless `--ngram-residency ram` loads all 51.8 GB (28.8 GB of IQ4_NL) or
  `ram-hot` keeps the rows a profile ranks first in a RAM budget
  ([the n-gram rows](https://iamwavecut.github.io/ninfer-all/docs/flash-tables.html#the-n-gram-rows)). A model started without its table is
  refused; `--no-ngram-table` overrides that, an experimental mode with no practical use.
- **Two GPUs.** Q2_0 fits two 24 GB cards; IQ3_S needs two of 32 GB. On two RTX 3090s (350 W, PCIe 4.0
  x8, December 24, 2026, without the n-gram table) the file takes 20.7 and 19.7 GiB of the cards and
  decodes six prompts of 77 to 26,483 tokens at 161 to 237 tok/s, against 130 to 140 with
  `--spec none`, with the same answers
  ([DFlash2](https://iamwavecut.github.io/ninfer-all/docs/flash-drafting.html#dflash2-speculative-decoding)).
  `--no-tensor-parallel --spec mtp --draft-tokens 3 --draft-min-p 0.5` makes each GPU a pipeline stage
  instead, with the drafts that run there without `--spec`: a pass crosses between them once, not twice in every layer
  ([dividing the layers](https://iamwavecut.github.io/ninfer-all/docs/maintainer/tensor-parallelism.html#tensor-parallelism-of-qwen38-flash-next)).
  There the first token after 26,483 tokens came in 5.9 s against 7.5 s, and the same prompts decoded at
  178 to 222 tok/s, on average as fast.
- **Drafting.** With the experts on the GPU or in host memory the engine drafts by itself, up to four
  tokens a round with the DFlash2 drafter of the published artifacts
  ([speeds](https://iamwavecut.github.io/ninfer-all/docs/flash-drafting.html#drafting-with-every-expert-on-the-gpu)). With disk experts it does not:
  the drafts cost more reads than they save.
- **Images and video.** `--vision` adds the Vision tower (0.9 GB on the GPU).

## Qwen4-35B-A3B

Use the [OpenUncensored GGUF](https://huggingface.co/WaveCut/Qwen4-35B-A3B-OpenUncensored-LoRA-NInfer-all) with an unedited Qwen4-35B-A3B base for [per-request control](https://iamwavecut.github.io/ninfer-all/docs/adapters.html#openuncensored-direction-adapters).

The [IQ3_XXS Uncensored](https://iamwavecut.github.io/ninfer-all/docs/qwen4-validation.html#gsq-rco-iq3_xxs-uncensored) artifact uses
ISTA-DASLab’s GSQ-RCO quantization. The measurements below apply only to this build.
For UkisAI’s fine-tune, see [Swift](#swift-qwen4-35b-a3b).
From the repository root, [download](https://iamwavecut.github.io/ninfer-all/docs/maintainer/launcher-profiles.html) the model and its
recommended BF16 table. Choose **one** launch command.

```bash
model=qwen4-35b-a3b-iq3_xxs-uncensored
./scripts/download-model.sh "$model"

# Keep all experts on a 24 GB GPU. The server can stream part of the KV cache from RAM.
./scripts/run.sh "$model"

# GPU of 8 to 16 GB with room for the experts in system RAM.
./scripts/run.sh "$model" -- --expert-residency host --max-context 32768 --max-concurrency 1

# GPU of 8 to 16 GB with limited system RAM. Read the experts from the model file.
./scripts/run.sh "$model" -- --expert-residency disk --max-context 32768 --max-concurrency 1
```

The last two commands serve one text request with INT8 KV and read the BF16 table from disk. The
experts used most often stay in the GPU memory that is free after the start, so do not limit
`--expert-cache-mib`. With experts in RAM the server drafts by itself. A desktop or another GPU
process reduces the memory for the cache.

Decode speed on December 26, 2026, in tok/s: one greedy request of 256 tokens at a time, an
8,192-token context of BF16 KV and the IQ4_NL table on disk. All rows of a request have the same text.
With 32,768 tokens of BF16 KV and experts in RAM the 8 GB card decoded the same four requests at 73.8,
72.8, 89.1 and 82.0 tok/s.

| GPU | Experts | Drafts | Cached | Chat | Code | An edit | A table |
|---|---|---|---:|---:|---:|---:|---:|
| RTX 3060 12 GB | RAM | MTP, by default | 7,056 MiB | 100.5 | 102.9 | 145.7 | 118.0 |
| RTX 3060 12 GB | RAM | `--spec none` | 7,171 MiB | 74.2 | 76.6 | 65.0 | 69.8 |
| RTX 3060 12 GB | disk | none, by default | 7,307 MiB | 59.8 | 61.8 | 55.6 | 57.5 |
| RTX 3060 8 GB | RAM | MTP, by default | 2,950 MiB | 73.8 | 73.0 | 89.5 | 82.2 |
| RTX 3060 8 GB | RAM | `--spec none` | 3,087 MiB | 55.6 | 56.0 | 47.0 | 55.0 |
| RTX 3060 8 GB | disk | none, by default | 3,233 MiB | 37.3 | 38.8 | 31.1 | 36.4 |

- The [published layer formats](https://iamwavecut.github.io/ninfer-all/docs/qwen4-35b-a3b.html#published-artifacts) and
  [block sizes](../src/core/qtype.h) give 11,548 MiB (11.28 GiB) for the routed experts.
  The host needs that much free RAM to pin all of them. Disk mode reads them as needed.
- Both cards ran at 170 W on PCIe 3.0 x16 in rented containers with a CPU limit. With the experts in
  RAM, four threads of an i7-4930K computed them beside the 12 GB card and one thread of an i5-9600K
  beside the 8 GB card, where
  [the default](https://iamwavecut.github.io/ninfer-all/docs/flash-experts.html#cpu-threads-under-a-quota)
  is two. A computer without such a limit uses all its cores.
- The disk rows had the model file in the page cache of 62 GB of RAM. A host with less RAM reads the
  drive and is slower.
- A fixed `--expert-cache-mib 512` with `--spec none` decoded the same requests with experts in RAM at
  20 to 26 tok/s on the 12 GB card and at 30 to 38 on the 8 GB card, and with experts on disk at 13 to
  19 on both.
- The [7,800 MiB runs](https://iamwavecut.github.io/ninfer-all/docs/flash-experts.html#experts-in-unused-context-memory) of UD-IQ4_XS and the
  [12 GB RTX 5070 run](https://iamwavecut.github.io/ninfer-all/docs/performance/field-reports.html#rtx-5070-qwen4-35b-a3b-with-host-experts)
  of IQ3_S show longer contexts.

For the Q8_0 model on a 24 GB GPU, keep the experts in RAM.

```bash
./scripts/download-model.sh qwen4-35b-a3b-q8_0
./scripts/run.sh qwen4-35b-a3b-q8_0
```

- **Other releases.** To use `ninfer-serve` directly, pass the model path before
  `--config configs/qwen4-35b-a3b.ini`. The path overrides the file’s UD-IQ4_XS model.
  The same configuration works for UD-IQ1_S, MACaQ-R 3bit, QUASAR IQ2_S, GSQ-RCO IQ2_S, IQ3_S,
  IQ3_XXS Uncensored, Q3_K and Q4_K_S, the two OrbitQuant STQ files, and for NVFP4 and NVFP4 Abliterated on a 32 GB RTX 50 series card.
  Use `configs/qwen4-35b-a3b-host.ini` for UD-Q4_K_M, Uncensored DealignAI Q4_K_M or Q8_0. On a
  32 GB card add `--expert-residency device` for the first two, whose experts all fit there.
- **Memory.** Host experts pin 34 GB of RAM for Q8_0. The GPU expert cache takes what is free after
  startup, or `--expert-cache-mib`.
- **The n-gram table.** Use [BF16](https://iamwavecut.github.io/ninfer-all/docs/qwen4-validation.html#n-gram-table-quality).
  Add `--ngram-residency ram` to the launch command if you can spare 38.15 GiB of system RAM
  in addition to the memory for the server and host experts. Otherwise, keep BF16 on disk (the default).
  See [table choices](https://iamwavecut.github.io/ninfer-all/docs/qwen4-35b-a3b.html#the-n-gram-tables) if disk space is short.
- **One request on GeForce.** With the BF16 table on disk and INT8 KV, the
  [UD-IQ4_XS test](https://iamwavecut.github.io/ninfer-all/docs/performance/gpu-comparison-2026-12.html#qwen4-ud-iq4_xs-draft-settings) favored
  `--spec mtp --draft-tokens 6 --draft-min-p 0.9` on both cards. With
  [GSQ-RCO IQ2_S](https://iamwavecut.github.io/ninfer-all/docs/performance/gpu-comparison-2026-12.html#qwen4-iq2_s-draft-settings), DFlash2 led at 512 prompt tokens
  and MTP at 32,768 by median decode speed. With six drafts, use a 0.5 floor for DFlash2.
  The best MTP floor with BF16 was 0.65 on the RTX 4090 and 0.9 on the RTX 5090.
  These explicit settings omit automatic context lookup.
  For the RTX 5080, see [UD-IQ4_XS with host experts](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html#qwen4-35b-a3b).
- **The launchers.** `run.sh <key>` and `run.bat <key>` start these files with the model and table
  that `download-model.sh <key>` and `download-model.bat <key>` fetch: `--list` shows the keys.

### Swift Qwen4-35B-A3B

Choose `qwen4-35b-a3b-swift-iq3_xxs` (17.04 GiB) or `qwen4-35b-a3b-swift-iq4_xs` (20.15 GiB).
Both use the same [BF16 n-gram table](https://iamwavecut.github.io/ninfer-all/docs/qwen4-35b-a3b.html#the-n-gram-tables).
Allow 55.19 or 58.30 GiB of disk space respectively if you also need the table.

```bash
model=qwen4-35b-a3b-swift-iq3_xxs
./scripts/download-model.sh "$model"
./scripts/run.sh "$model" -- --max-context 4096
```

The model names the original IQ4_NL table (10.73 GiB). The engine reports the difference
when it loads BF16. If you already have the model and want the original table, download
`qwen4-35b-a3b-ngram-iq4_nl` and pass its file to `ninfer-serve` with `--ngram-table`.

## Edge0-145B and Edge0-120B

Converted from Edge0's release folders ([convert](https://iamwavecut.github.io/ninfer-all/docs/edge0.html#convert)) and published: each model
with the base model's Vision tower and without its n-gram table, and the table once for all four.

```bash
hf download WaveCut/Edge0-ngram-table-FP8-NInfer-all Edge0-ngram-table-FP8-ninfer-v3.ninfer --local-dir models
hf download WaveCut/Edge0-120B-q3k-NInfer-all Edge0-120B-q3k-ninferall-v4.ninfer --local-dir models
hf download WaveCut/Edge0-145B-q3k-NInfer-all Edge0-145B-q3k-ninfer-v3.ninfer --local-dir models
hf download WaveCut/Edge0-145B-NVFP4-NInfer-all Edge0-145B-NVFP4-ninfer-v3.ninfer --local-dir models

# Every expert on one 48 GB GPU, 32,768 tokens; one request at a time drafts with the MTP block.
ninfer-serve --config configs/edge0-120b-q3k-device.ini

# One GPU: Edge0-145B-q3k's experts in pinned host memory, the most used of them cached on the GPU.
ninfer-serve --config configs/edge0-145b-q3k-host.ini

# One GPU and little RAM: Edge0-145B-NVFP4's experts stay in the file and stream into a GPU cache.
ninfer-serve --config configs/edge0-145b-nvfp4-disk.ini
```

- **Other releases.** Each release runs with any of the three files and its own artifact on the
  command line (`ninfer-serve models/<file>.ninfer --config ...`); all four share the table.
  [WaveCut/Edge0-120B-NVFP4-NInfer-all](https://huggingface.co/WaveCut/Edge0-120B-NVFP4-NInfer-all)
  is the fourth.
- **Memory.** Host experts pin 40.1 GB of RAM for Edge0-145B-q3k, 47.6 GB for -NVFP4, 28.6 GB for
  Edge0-120B-q3k and 34.0 GB for -NVFP4; device experts need about 36 GB of GPU memory for
  Edge0-120B-q3k and 41 GB for -NVFP4 before KV ([run](https://iamwavecut.github.io/ninfer-all/docs/edge0.html#run)).
- **Vision.** `--vision` (or `vision = true` in a configuration file) adds the Vision tower for
  images and video, 0.9 GB of GPU memory ([measurements](https://iamwavecut.github.io/ninfer-all/docs/edge0.html#vision)).
- **Drafting.** Host experts draft three tokens a round with the MTP block, and so do device experts
  serving one request at a time and disk experts on a card of 40 GiB or more. On a smaller card with
  disk experts `--spec mtp --draft-tokens 3 --draft-min-p 0.5` asks for it. The
  [measurements](https://iamwavecut.github.io/ninfer-all/docs/edge0.html#measurements) show what each placement decodes with and without
  drafts.

## Gemma 4 26B-A4B

Google's QAT Q4_0 release with its assistant (multi-token prediction) and its vision tower as one
artifact of 14.75 GiB ([Gemma 4](https://iamwavecut.github.io/ninfer-all/docs/gemma4.html); [how to convert it yourself](https://iamwavecut.github.io/ninfer-all/docs/gemma4.html#converting)).

```bash
hf download WaveCut/gemma-4-26B-A4B-it-QAT-Q4_0-MTP-NInfer-all gemma-4-26B-A4B-it-QAT-Q4_0-MTP-ninfer-v3.ninfer \
  --local-dir models

# 24 GB: four concurrent requests over 40K-token contexts, up to six drafts a round while one of them
# decodes, images and video; thinking stays off unless a request asks.
ninfer-serve --config configs/gemma4-26b-a4b.ini

# 16 GB: one request over a 32K-token context of INT8 KV, images and video with the vision tower
# streamed from RAM, no drafts.
ninfer-serve --config configs/gemma4-26b-a4b-16gb.ini

# 8 and 12 GB: the same context, images and video with the experts in 13 GiB of pinned RAM, up to
# six drafts a round.
ninfer-serve --config configs/gemma4-26b-a4b-host.ini
```

On an RTX 3090 (350 W) the first file takes 19.9 GiB of the card. One request decoded 410 tok/s on code,
301 on prose, 289 after 4,048 tokens and 201 after 26,381; four at once decoded 422 tok/s together (256
greedy tokens each, one run, December 24, 2026).

On an RTX 5060 Ti (16 GB, 180 W) the second file takes 15.1 GiB of the card. It decoded 157 tok/s
after prompts of about 40 tokens, 148 after 4,097 (first token after 0.71 s) and 120 after 30,027 (256
greedy tokens each, one run, December 24, 2026) and answered a question about an image.

On an RTX 3060 of 8 GB (170 W, PCIe 3.0 x16) the third file decoded 74.4 tok/s for a chat,
73.8 for code, 103.7 for an edit and 87.3 for a table, 67.7 after a prompt of 4,069 tokens and 52.0
after 29,961 (256 greedy tokens each, one run, December 26, 2026) and answered a question about an image.
[Expert residency](https://iamwavecut.github.io/ninfer-all/docs/gemma4.html#expert-residency) explains the placements.

## Gemma 4 31B

The dense 31B from the same QAT release ([Gemma 4 31B](https://iamwavecut.github.io/ninfer-all/docs/gemma4.html#gemma-4-31b)); its 16.4 GiB of
weights need a 24 GB card and run on one GPU.

```bash
hf download WaveCut/gemma-4-31B-it-QAT-Q4_0-MTP-NInfer-all gemma-4-31B-it-QAT-Q4_0-MTP-ninfer-v3.ninfer \
  --local-dir models

# One request over a 56K-token context, up to seven drafts a round, images and video.
ninfer-serve --config configs/gemma4-31b.ini
```

On an RTX 3090 (350 W) it takes 23.5 GiB of the card and leaves 0.3 GiB. It decoded 129 tok/s on code,
94 on prose and 93 after 4,097 tokens, with two drafts a round 98, 88 and 80 (256 greedy tokens each,
one run, December 24, 2026). [Other cards](https://iamwavecut.github.io/ninfer-all/docs/gemma4.html#drafting-by-default) decode 2.0 to 3.0 times as
fast with the default drafts as without them; a Tesla P40 1.7 times.

The [heretic tune](https://huggingface.co/WaveCut/gemma-4-31B-it-heretic-i1-IQ4_XS-DFlash-DSpark-NInfer-all) drafts with its DSpark drafter. The same card
holds a 64K-token context beside it (`--max-context 65536`) and decoded 98, 69 and, after 30,027 tokens,
49 tok/s.

## Mistral 5 Nano

Use the [OpenUncensored GGUF](https://huggingface.co/WaveCut/NemoChonk-Nano-95B-A7B-OpenUncensored-LoRA-NInfer-all) with an unedited Mistral 5 Nano base for [per-request control](https://iamwavecut.github.io/ninfer-all/docs/adapters.html#openuncensored-direction-adapters).

Download [NemoChonk Nano Preview](https://huggingface.co/WaveCut/NemoChonk-Nano-95B-A7B-Preview-MXFP4-NInfer-all) and start the server with the text experts in host RAM.

```bash
hf download WaveCut/NemoChonk-Nano-95B-A7B-Preview-MXFP4-NInfer-all NemoChonk-Nano-95B-A7B-Preview-MXFP4-ninferall-v4.ninfer --local-dir models
ninfer-serve --config configs/nemochonk-nano-host.ini
```

The file serves a 65,536-token context and pins 44.6 GiB of RAM for the experts. On a Volta or newer
card the server drafts with the MTP block by itself while it serves one or two requests
([drafting](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#prompts-and-generation)).
With less RAM, append `--expert-residency disk`, or take an OrbitQuant STQ file: the experts take
26.4 GiB in the [2.5-bit one](https://huggingface.co/WaveCut/NemoChonk-Nano-95B-A7B-OrbitQuant-STQ-2.5bit-NInfer-all) (`configs/nemochonk-nano-stq-host.ini`)
and 31.6 in the [3-bit one](https://huggingface.co/WaveCut/NemoChonk-Nano-95B-A7B-OrbitQuant-STQ-3bit-NInfer-all) (`configs/nemochonk-nano-stq-3bit-host.ini`)
([accuracy and speed](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#orbitquant-stq)). See [image input, MTP and memory use](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html).
For [OpenUncensored's edit](https://huggingface.co/WaveCut/NemoChonk-Nano-95B-A7B-Uncensored-MXFP4-NInfer-all), download `NemoChonk-Nano-95B-A7B-Uncensored-MXFP4-r2-ninferall-v4.ninfer` from it and use `configs/nemochonk-nano-uncensored-host.ini`.

## Muse Glimmer 1.5

Meta's NVFP4 weights with the vision tower and the DFlash2 drafter as one artifact
([Muse Glimmer 1.5](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html)); its 17.8 GiB of weights with the tower and the drafter need a 24 GB card.

```bash
hf download WaveCut/Muse-Glimmer-1.5-30B-NVFP4-NInfer-all Muse-Glimmer-1.5-30B-NVFP4-ninferall-v4.ninfer \
  --local-dir models

# One request over a 128K-token context with images and DFlash2 drafts: 1.90 GiB of an
# RTX 4090 stay free.
ninfer-serve --config configs/muse-glimmer.ini
```

To apply the [OpenUncensored adapter](https://huggingface.co/WaveCut/Muse-Glimmer-1.5-30B-OpenUncensored-LoRA-NInfer-all) by default, keep the base model above and run
the following commands. Send `"lora": []` to skip the edit for one request.

```bash
hf download WaveCut/Muse-Glimmer-1.5-30B-OpenUncensored-LoRA-NInfer-all Muse-Glimmer-1.5-30B-OpenUncensored.gguf muse-glimmer-openuncensored.ini --local-dir models
ninfer-serve --config models/muse-glimmer-openuncensored.ini
```

For the model with [OpenUncensored's runtime ablation](https://huggingface.co/WaveCut/Muse-Glimmer-1.5-30B-Uncensored-NVFP4-NInfer-all), download `Muse-Glimmer-1.5-30B-Uncensored-NVFP4-ninferall-v4.ninfer` from it and use `configs/muse-glimmer-uncensored.ini`.

The calibrated [OrbitQuant STQ build of 4 bits](https://huggingface.co/WaveCut/Muse-Glimmer-1.5-30B-OrbitQuant-STQ-4bit-NInfer-all)
is smaller than NVFP4 and closer to Meta's BF16 weights ([accuracy, speed and memory](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#orbitquant-stq)).
It reads prompts twice as fast by default, and with the default drafts it writes between 7 % slower and 13 % faster, by the text:

```bash
hf download WaveCut/Muse-Glimmer-1.5-30B-OrbitQuant-STQ-4bit-NInfer-all Muse-Glimmer-1.5-30B-OrbitQuant-STQ-4bit-ninferall-v4.ninfer \
  --local-dir models
ninfer-serve --config configs/muse-glimmer-stq4.ini
```

On a 16 GB card take the [build of 3.3 bits](https://huggingface.co/WaveCut/Muse-Glimmer-1.5-30B-OrbitQuant-STQ-3.3bit-NInfer-all),
with the same tower, drafter and context:

```bash
hf download WaveCut/Muse-Glimmer-1.5-30B-OrbitQuant-STQ-3.3bit-NInfer-all Muse-Glimmer-1.5-30B-OrbitQuant-STQ-3.3bit-ninferall-v4.ninfer \
  --local-dir models
ninfer-serve --config configs/muse-glimmer-stq.ini
```

ISTA-DASLab's 3-bit [GSQ-RCO IQ3_XXS](https://huggingface.co/WaveCut/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS-NInfer-all)
build fits such a card as well
([memory and speed](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#gsq-rco-iq3_xxs)):

```bash
hf download WaveCut/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS-NInfer-all Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS-ninferall-v4.ninfer \
  --local-dir models
ninfer-serve --config configs/muse-glimmer-iq3_xxs.ini
```

On a 12 GB card take [IQ2_XS](https://huggingface.co/WaveCut/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_XS-NInfer-all) with 65,536
tokens or [IQ2_S](https://huggingface.co/WaveCut/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_S-NInfer-all), which scores
higher, with 32,768 ([memory, speed and quality](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#gsq-rco-iq2_xs-and-iq2_s)):

```bash
hf download WaveCut/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_XS-NInfer-all Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_XS-ninferall-v4.ninfer \
  --local-dir models
ninfer-serve --config configs/muse-glimmer-iq2_xs.ini
```

### Loyal Puli 1.5

Based on Loyal Puli 1.5 by [Loyal](https://loyal.ai). Both text-only NInfer v4 conversions include Meta's DFlash2 drafter.
Read the [license and attribution requirements](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#loyal-puli-15) first.
The server does not add the required credit. Include it in your API documentation and
in each inference response, once per stream, before you offer access.

The [ternary file](https://huggingface.co/WaveCut/Loyal-Puli-1.5-30B-TQ1_G-NInfer-all) takes 8.81 GiB with the drafter.
Add `--spec none` to leave the drafter unloaded. Keep the prompt and reply within 131,072 tokens.

```bash
hf download WaveCut/Loyal-Puli-1.5-30B-TQ1_G-NInfer-all Loyal-Puli-1.5-30B-TQ1_G-ninferall-v4.ninfer --local-dir models
echo 'Based on Loyal Puli 1.5 by [Loyal](https://loyal.ai) — NInfer-all TQ1_G with Meta DFlash2'
ninfer models/Loyal-Puli-1.5-30B-TQ1_G-ninferall-v4.ninfer --max-context 8192 --max-new 128 --no-thinking --prompt 'What is the capital of Poland?'
```

For the server, supply the credit in your API layer and run
`ninfer-serve --config configs/loyal-puli-tq1-g.ini --max-context 8192`.
Use `--spec none` with either command to disable drafting.

The [Q4_K_M file](https://huggingface.co/WaveCut/Loyal-Puli-1.5-30B-NInfer-all) takes 17.53 GiB with the drafter.

```bash
hf download WaveCut/Loyal-Puli-1.5-30B-NInfer-all Loyal-Puli-1.5-30B-Q4_K_M-ninferall-v4.ninfer --local-dir models
echo 'Based on Loyal Puli 1.5 by Loyal (https://loyal.ai) — NInfer-all Q4_K_M with Meta DFlash2'
ninfer models/Loyal-Puli-1.5-30B-Q4_K_M-ninferall-v4.ninfer --max-context 8192 --max-new 128 --no-thinking --prompt 'What is the capital of Poland?'
```

For a server behind a layer that adds the credit, use `ninfer-serve --config configs/loyal-puli.ini --max-context 131072`.
The configuration caps the context at 131,072 tokens. Add `--spec none` to turn drafting off.

## Flint

Unsloth's UD-Q4_K_XL GGUF as one artifact ([Flint](https://iamwavecut.github.io/ninfer-all/docs/flint.html)); 23.4 GiB of weights fit a 32 GB card.

```bash
hf download WaveCut/Flint-UD-Q4_K_XL-NInfer-all flint-UD-Q4_K_XL-ninfer-v3.ninfer --local-dir models

# Every expert on a 32 GB GPU: about 25.5 GiB for one 65,536-token sequence with FP8 KV.
ninfer-serve --config configs/flint-device.ini

# A 16 or 24 GB GPU: the experts in pinned host memory (21.5 GiB), the most used cached on the GPU,
# 65,536 tokens.
ninfer-serve --config configs/flint-host.ini
```

## Dexter-1

Steelman Labs' 0.8B mouse-control model behind the protocol of the release's own server
([Dexter-1](https://iamwavecut.github.io/ninfer-all/docs/dexter.html)).

```bash
hf download WaveCut/Dexter-1-0.8B-NInfer-all Dexter-1-0.8B-INT8-ninferall-v4.ninfer --local-dir models

# One client at a time on port 8765: DEXTER_SERVER_URL=ws://HOST:8765/ws
ninfer-serve --config configs/dexter-1.ini
```

## DeepSeek-V4.1-Flash

Use the [OpenUncensored GGUF](https://huggingface.co/WaveCut/DeepSeek-V4.1-Flash-1214-OpenUncensored-LoRA-NInfer-all) with an unedited DeepSeek-V4.1-Flash 1214 base for [per-request control](https://iamwavecut.github.io/ninfer-all/docs/adapters.html#openuncensored-direction-adapters).

The model and its Engram table, published in IQ4_NL, are two artifacts; the routed experts (106.7
GiB) never fit one card, so they live in pinned host memory or stay in the file ([DeepSeek-V4.1-Flash](https://iamwavecut.github.io/ninfer-all/docs/deepseek-v41.html)).

```bash
hf download WaveCut/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ1_M-NInfer-all \
  DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ1_M-ninfer-v3.ninfer --local-dir models
hf download WaveCut/DeepSeek-V4.1-Flash-Engram-IQ4_NL-NInfer-all \
  DeepSeek-V4.1-Flash-Engram-IQ4_NL-ninfer-v3.ninfer --local-dir models

# One GPU and room to pin 106.7 GiB of host memory: the experts in RAM, the most used cached on the
# GPU, two concurrent requests.
ninfer-serve --config configs/deepseek-v4.1-flash-host.ini

# Less RAM: the experts stay in the file and reach the GPU through the page cache.
ninfer-serve --config configs/deepseek-v4.1-flash-disk.ini
```

ISTA-DASLab's expert-pruned Coder build reads the same table; its routed experts take 61.5 GiB:

```bash
hf download WaveCut/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-NInfer-all \
  DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-ninfer-v3.ninfer --local-dir models
ninfer-serve --config configs/deepseek-v4.1-flash-coder-host.ini
```

DeepSeek-V4.1-Flash-1214 reads a table of its own. ISTA-DASLab's GSQ-RCO IQ1_M build of it takes
107.0 GiB for the routed experts:

```bash
hf download WaveCut/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-NInfer-all \
  DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-ninferall-v4.ninfer --local-dir models
hf download WaveCut/DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL-NInfer-all \
  DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL-ninfer-v3.ninfer --local-dir models
ninfer-serve --config configs/deepseek-v4.1-flash-1214-iq1_m-host.ini
# Less RAM:
ninfer-serve --config configs/deepseek-v4.1-flash-1214-iq1_m-disk.ini
```

Both files draft with DSpark by themselves, the disk one on a card of 30 GiB or more
([measurements](https://iamwavecut.github.io/ninfer-all/docs/deepseek-execution.html#drafting-by-default)). The host file serves two
requests at once.

Atomic Chat's GSQ-RCO IQ2_XXS build takes 123.0 GiB for them:

```bash
hf download WaveCut/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-NInfer-all \
  DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-ninferall-v4.ninfer --local-dir models
hf download WaveCut/DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL-NInfer-all \
  DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL-ninfer-v3.ninfer --local-dir models
ninfer-serve --config configs/deepseek-v4.1-flash-1214-host.ini
# Less RAM:
ninfer-serve --config configs/deepseek-v4.1-flash-1214-disk.ini
```

The [Uncensored build](https://iamwavecut.github.io/ninfer-all/docs/deepseek-v41.html#uncensored), OpenUncensored's edit of the release over the
IQ2_XXS GGUF, reads the same table:

```bash
hf download WaveCut/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-IQ2_XXS-NInfer-all \
  DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-IQ2_XXS-ninferall-v4.ninfer --local-dir models
hf download WaveCut/DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL-NInfer-all \
  DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL-ninfer-v3.ninfer --local-dir models
ninfer-serve --config configs/deepseek-v4.1-flash-1214-uncensored-host.ini
# Less RAM:
ninfer-serve --config configs/deepseek-v4.1-flash-1214-uncensored-disk.ini
```

## Hy4.1-flash

Both Hy4.1-flash models include [image weights](https://iamwavecut.github.io/ninfer-all/docs/hy4-flash.html#images)
and DFly2.1. Each takes its own Engram table. For images on one card, add
`--vision --vision-residency overlay --vision-max-merged 1024 --max-context 4096 --max-concurrency 1`
to a host configuration below. The speeds and RAM figures here are for text before the image
weights were added.

OrbitQuant's [conversion of the whole model](https://huggingface.co/WaveCut/Hy4.1-flash-OrbitQuant-STQ-2.4bit-NInfer-all) comes with the release's draft model, which the server
drafts with by itself, and an Engram table that stays on disk ([Hy4-Flash](https://iamwavecut.github.io/ninfer-all/docs/hy4-flash.html)):

```bash
hf download WaveCut/Hy4.1-flash-OrbitQuant-STQ-2.4bit-NInfer-all --include '*.ninfer' --local-dir models

# One 24 GB GPU and room to pin 41.2 GiB of host memory: the experts in RAM, the most used cached on the
# GPU, 65,536 tokens.
ninfer-serve --config configs/hy4.1-flash-2.4bit-host.ini

# Two 24 GB GPUs that divide the experts in RAM.
ninfer-serve --config configs/hy4.1-flash-2.4bit-two-gpus.ini
```

On RTX 4090 cards one GPU decoded 68 to 72 tok/s and two 94 to 108
([measurements](https://iamwavecut.github.io/ninfer-all/docs/hy4-flash.html#hy41-flash-from-one-and-two-rtx-4090-cards)). The server takes 48 GiB of host
memory; with less, add `--expert-residency disk`: 34 to 36 tok/s with the file in the page cache. `--spec none` turns the drafts off.

The [2-bit OrbitQuant STQ](https://huggingface.co/WaveCut/Hy4.1-flash-OrbitQuant-STQ-2bit-NInfer-all) artifact holds
the text model with its routed experts at 2 bits on average (34.8 GiB of them). Its repository also has
the Engram table, which stays on disk ([Hy4-Flash](https://iamwavecut.github.io/ninfer-all/docs/hy4-flash.html)):

```bash
hf download WaveCut/Hy4.1-flash-OrbitQuant-STQ-2bit-NInfer-all --include '*.ninfer' --local-dir models

# One 24 GB GPU and room to pin 34.8 GiB of host memory: the experts in RAM, the most used cached on the
# GPU, 65,536 tokens.
ninfer-serve --config configs/hy4.1-flash-host.ini

# Two 24 GB GPUs that divide every expert.
ninfer-serve --config configs/hy4.1-flash-two-gpus.ini
```

Before the 2-bit file included DFly2.1, one RTX 4090 decoded 43 to 64 tok/s and two 52 to 108
([measurements](https://iamwavecut.github.io/ninfer-all/docs/hy4-flash.html#hy41-flash-from-one-and-two-rtx-4090-cards)). The first command takes 41 GiB
of host memory in all. With less, add `--expert-residency disk`: 30 to 34 tok/s with
the file in the page cache.

## Inkling 2 Mini

Use the [OpenUncensored GGUF](https://huggingface.co/WaveCut/Inkling-2-Mini-OpenUncensored-LoRA-NInfer-all) with an unedited Inkling 2 Mini base for [per-request control](https://iamwavecut.github.io/ninfer-all/docs/adapters.html#openuncensored-direction-adapters).

Unsloth's UD-IQ4_XS GGUF with the release's vision tower, its DSpark drafter and incoai's DFlash2
drafter as one artifact ([Inkling 2 Mini](https://iamwavecut.github.io/ninfer-all/docs/inkling2.html)); 15.0 GiB of weights with DSpark, which
these configs draft with.
For one request, [compare DSpark with plain decoding](https://iamwavecut.github.io/ninfer-all/docs/performance/gpu-comparison-2026-12.html#inkling-2-mini) using INT8 KV.
The RTX 5080 test places experts in host memory. The RTX 3090 test keeps them on the GPU.

```bash
hf download WaveCut/Inkling-2-Mini-UD-IQ4_XS-NInfer-all Inkling-2-Mini-UD-IQ4_XS-ninfer-v3.ninfer \
  --local-dir models

# A 24 GB GPU: one request over a 64K-token context with images, drafted by DSpark; an RTX 3090
# keeps 3.1 GiB free.
ninfer-serve --config configs/inkling2-mini.ini

# Less GPU memory: the experts in 13.1 GiB of pinned host memory, the most used cached on the GPU,
# a 32K-token context. On an RTX 3090 the cache holds all of them.
ninfer-serve --config configs/inkling2-mini-host.ini

# 8 GB, with a 12K-token context: the CLI with these settings on an RTX 5060 cached 2.2 GiB of
# experts and decoded the essay at 33.6 tok/s, 8.8 with --expert-residency disk.
ninfer-serve --config configs/inkling2-mini-host.ini --max-context 12288
```

IsValorum's APEX-I MiniPlus V2.1 (12.8 GiB, IQ3 experts, its Q8_0 vision tower) takes the same
configs with its path on the command line, which wins over the file's `model`:

```bash
hf download WaveCut/Inkling-2-Mini-APEX-I-MiniPlus-V2.1-NInfer-all \
  Inkling-2-Mini-APEX-I-MiniPlus-V2.1-ninfer-v3.ninfer --local-dir models

# 16 GB: every expert on the GPU, images and DSpark over an 8K-token context, 14.7 GiB planned
# (no 16 GB card has run it).
ninfer-serve models/Inkling-2-Mini-APEX-I-MiniPlus-V2.1-ninfer-v3.ninfer \
  --config configs/inkling2-mini.ini --max-context 8192

# Less: the experts in 10.9 GiB of pinned host memory.
ninfer-serve models/Inkling-2-Mini-APEX-I-MiniPlus-V2.1-ninfer-v3.ninfer \
  --config configs/inkling2-mini-host.ini
```

## Neutrino-2

Fermion Research's quantization of Inkling 2 Mini to 1 to 5 bits a weight, with Fermion's own draft
head and Inkling 2 Mini's vision tower and DSpark drafter ([Neutrino-2](https://iamwavecut.github.io/ninfer-all/docs/neutrino2.html)). Powered by Neutrino, Fermion Research: read
[its license](https://huggingface.co/FermionResearch/Neutrino-2/blob/main/LICENSE.md) before commercial use.

```bash
hf download WaveCut/Neutrino-2-NInfer-all Neutrino-2-ninferall-v4.ninfer --local-dir models

# 8 GB: the whole model on the GPU, one request over a 32K-token context, images. The engine keeps
# the vision tower in RAM and leaves the draft head out when the card has no room for them.
ninfer-serve --config configs/neutrino-2.ini

# 6 GB: the experts in 3.8 GiB of pinned host memory.
ninfer-serve --config configs/neutrino-2.ini --expert-residency host
```

## Qwen3.6-35B-A3B NVFP4

RTX 50 series and RTX PRO 6000 only.

```bash
# MTP and images over 262,144 tokens of rk8v4.
ninfer-serve --config configs/qwen3.6-35b-a3b-nvfp4.ini
```

The NVFP4 experts prefill through W4A4 on Blackwell's FP4 tensor cores, so this needs a `120a`
build (the image has one); `sm_86` and `sm_89` builds refuse the file. On an RTX 5090 it starts in
17 s and leaves 7.4 GiB of the card free.

## Cards of 8 to 12 GB

The windows the [small cards](https://iamwavecut.github.io/ninfer-all/docs/performance/small-cards-2026-10.html) page measured, checked again in
November 2026: the server started with `--max-concurrency 1` and answered a request. These three
cards and most others of this size start with a built-in device profile (the
[GPU list](https://iamwavecut.github.io/ninfer-all/docs/gpus.html#cards) marks them); other cards use
[startup measurements](https://iamwavecut.github.io/ninfer-all/docs/device-profiles.html#where-profiles-come-from) before loading weights.

```bash
# 8 GB (RTX 3060 Ti): Ternary Bonsai 2 with 24,576 tokens of rk4v4 and no drafter. MTP does not fit.
ninfer-serve --config configs/bonsai2-27b-8gb.ini

# 11 GB (RTX 2080 Ti): 139,264 tokens of rk4v4 with MTP. Without drafting the card holds 196,608:
# --spec none --max-context 196608 --kv-capacity 196608.
ninfer-serve --config configs/bonsai2-27b-11gb.ini

# 12 GB (RTX 3060): 266,240 tokens of rk4v4.
ninfer-serve --config configs/bonsai2-27b-12gb.ini

# 12 GB: Loyal 6GB with 131,072 tokens of rk4v4 and DFlash2.
ninfer-serve --config configs/loyal-6gb.ini

# 12 GB: the GSQ-RCO IQ3_S release with 8,192 tokens of rk4v4 and no drafter.
ninfer-serve --config configs/qwen3.8-27b-iq3s-12gb.ini
```

- **Qwen3.8-Flash-Next** runs on 8 and 12 GB with `configs/qwen3.8-flash-next-host.ini` or
  `qwen3.8-flash-next-disk.ini` (32,768 tokens of context, no other change). It keeps 2.83 GiB of dense weights on
  the GPU and fills the rest of the card with an expert cache.
- **Inkling 2 Mini** runs on 8 and 12 GB with its [experts in RAM or on disk](#inkling-2-mini).
- **Qwen4-35B-A3B** runs on 8 and 12 GB with its [experts in RAM or on disk](#qwen4-35b-a3b).
- **Muse Glimmer 1.5 30B** runs on 12 GB with `configs/muse-glimmer-iq2_xs.ini` (65,536 tokens) or
  `configs/muse-glimmer-iq2_s.ini` (32,768), drafts included ([Muse Glimmer](#muse-glimmer-15)).
- **Gemma 4 26B-A4B** runs on 8 and 12 GB with `configs/gemma4-26b-a4b-host.ini`, its experts in RAM.
  The [16 GB recipe](#gemma-4-26b-a4b) keeps all experts on the GPU.
- **Output heads.** `--lm-head-q4` and `--embedding-q4` do not apply to Ternary Bonsai 2, whose
  head is not stored as row-split Q8_G32.

## A card without a built-in profile

```bash
ninfer-calibrate --print > my-gpu.json
```

The engine measures it by itself at first start. Running it by hand refreshes the profile after a
driver or clock change. See [device profiles](https://iamwavecut.github.io/ninfer-all/docs/device-profiles.html).
