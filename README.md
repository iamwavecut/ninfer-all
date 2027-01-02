# NInfer-all

Run language models on your NVIDIA GPU, from Pascal to consumer Blackwell.
**NInfer-all** is a C++/CUDA inference engine with OpenAI, Anthropic and llama.cpp APIs.
Start with [8 GB of GPU memory](#supported-gpus) by keeping experts in RAM or on disk.
On Linux and Windows, you can split supported models across up to eight GPUs.

[Documentation](https://iamwavecut.github.io/ninfer-all/docs/) · [Quick start](#quick-start) · [Choose a model](https://iamwavecut.github.io/ninfer-all/docs/choose.html) · [HTTP API](https://iamwavecut.github.io/ninfer-all/docs/serving.html) · [Troubleshooting](https://iamwavecut.github.io/ninfer-all/docs/troubleshooting.html)

**On one RTX 5090, Qwen4-35B-A3B answers a coding request at 711 tokens/s and Gemma 4 26B-A4B at 692. On one RTX 4090 they reach 530 and 478.**
Both use the release's default settings with drafts and keep all weights on the GPU. The request has 1,024 input tokens and up to 1,024 output tokens,
reasoning included. The files are GSQ-RCO IQ2_S and QAT Q4_0.

**Use the BF16 n-gram table for the quality of Qwen4.** These speeds need the table in the page cache or
[in RAM](https://iamwavecut.github.io/ninfer-all/docs/qwen4-35b-a3b.html#the-n-gram-tables), which takes 38.15 GiB. See the [quality results](https://iamwavecut.github.io/ninfer-all/docs/qwen4-validation.html#n-gram-table-quality).

<details>
<summary><b>Ten files on RTX 4090 and 5090</b> — decode speed at 1K to 64K input tokens</summary>

![Default settings on RTX 4090 and 5090. Decode speed of four requests for seven models.](docs/assets/geforce-speeds.svg)

Columns give the input length and the output limit, and cells decoded tokens a second. 1K/1K writes tests for a Python module, 1K/8K a long guide,
and the other two summarize documents.

| Model | Card | 1K/1K | 1K/8K | 8K/1K | 64K/1K |
|---|---|---:|---:|---:|---:|
| Qwen4-35B-A3B · GSQ-RCO IQ2_S | RTX 5090 | 711 | 646 | 658 | 599 |
|  | RTX 4090 | 530 | 461 | 472 | 440 |
| Qwen4-35B-A3B · UD-IQ4_XS | RTX 5090 | 574 | 588 | 598 | 545 |
|  | RTX 4090 | 421 | 375 | 380 | 363 |
| Gemma 4 26B-A4B · QAT Q4_0 | RTX 5090 | 692 | 597 | 500 | 366 |
|  | RTX 4090 | 478 | 401 | 356 | 253 |
| Inkling 2 Mini · UD-IQ4_XS | RTX 5090 | 364 | 325 | 326 | 280 |
|  | RTX 4090 | 303 | 411† | 252 | 208 |
| Ternary Bonsai 2.5 27B · PTQ1_0 | RTX 5090 | 387 | 369 | 339 | 249 |
|  | RTX 4090 | 214 | 201 | 228 | 161 |
| Qwen3.8-27B · GSQ-RCO IQ3_S | RTX 5090 | 346 | 248 | 214 | 182 |
|  | RTX 4090 | 208 | 160 | 146 | 115 |
| Muse Glimmer 1.5 30B · NVFP4 | RTX 5090 | 541 | 219 | 222 | 169 |
|  | RTX 4090 | 349 | 131 | 135 | 109 |
| [Neutrino-2](https://iamwavecut.github.io/ninfer-all/docs/neutrino2.html) | RTX 5090 | 363 | 324 | 259 | 210 |
|  | RTX 4090 | 284 | 254 | 236 | 177 |
| [Qwen3.8-Flash-Next](https://iamwavecut.github.io/ninfer-all/docs/flash-performance.html) · GSQ-RCO Q2_0, experts in RAM | RTX 5090 | 325 | 324 | 309 | 285 |
|  | RTX 4090 | 223 | 215 | 210 | 189 |
| [Mistral 5 Nano](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#measurements) · MXFP4, experts in RAM | RTX 5090 | 243 | 250 | 235 | 222 |
|  | RTX 4090 | 135 | 140 | 140 | 131 |

† A quarter or more of this answer repeats earlier text, and drafts fit such text better.

</details>

See the [first-token times and seven GPUs from Pascal to Blackwell](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html).

## What's New

- **2027-01-02** · Faster [answers under a JSON schema](https://iamwavecut.github.io/ninfer-all/docs/structured-output.html#structured-output) and [copies into JSON strings](https://iamwavecut.github.io/ninfer-all/docs/ngram.html#copies-into-and-out-of-json-strings); [CPU threads share STQ experts](https://iamwavecut.github.io/ninfer-all/docs/qwen4-validation.html#orbitquant-stq); [short requests pass a long prompt](https://iamwavecut.github.io/ninfer-all/docs/scheduling.html#interleaving-a-long-prompt); [projecting control vectors](https://iamwavecut.github.io/ninfer-all/docs/adapters.html#a-control-vector-that-projects).
- **2027-01-01** · [Agnes-3.1-Pro](https://iamwavecut.github.io/ninfer-all/docs/qwen4-conversion.html#agnes-31-pro); [sealed KV](https://iamwavecut.github.io/ninfer-all/docs/memory.html#sealed-kv) in the [shared page pool](https://iamwavecut.github.io/ninfer-all/docs/memory.html#shared-kv-page-pool); [`--strict-tools all`](https://iamwavecut.github.io/ninfer-all/docs/structured-output.html#structured-output); [`--interleave-prompts`](https://iamwavecut.github.io/ninfer-all/docs/scheduling.html#interleaving-a-long-prompt); faster [Qwen3.6 experts on Pascal to Turing](https://iamwavecut.github.io/ninfer-all/docs/build-linux.html#turing-sm_75).
- **2026-12-31** · [Agnes-3.1-Flash](https://iamwavecut.github.io/ninfer-all/docs/qwen4-conversion.html#agnes-31-flash) from GGUF, [shared Qwen4 contexts over several GPUs](https://iamwavecut.github.io/ninfer-all/docs/memory.html#shared-kv-page-pool), [strict tool calls for every agent](https://iamwavecut.github.io/ninfer-all/docs/server-options.html#--strict-tools) and [a live expert map](https://iamwavecut.github.io/ninfer-all/docs/expert-map.html).
- **2026-12-30** · [Images and DFly2.1 in both Hy4.1-flash models](https://iamwavecut.github.io/ninfer-all/docs/hy4-flash.html#images).
- **2026-12-29** · [Adaptive GPU profiles](https://iamwavecut.github.io/ninfer-all/docs/device-profiles.html#startup-measurements), [idle calibration](https://iamwavecut.github.io/ninfer-all/docs/device-profiles.html#idle-measurements), [calibration reports](https://iamwavecut.github.io/ninfer-all/docs/device-profiles.html#optional-calibration-reports), [branching conversations](https://iamwavecut.github.io/ninfer-all/docs/context-cache.html#branching-conversations), faster [Inkling 2 drafts and long prompts](https://iamwavecut.github.io/ninfer-all/docs/inkling2.html#what-runs), and experimental [INT8 rotation](https://iamwavecut.github.io/ninfer-all/docs/options.html#--kv-hadamard) and [INT8 and FP8 centering](https://iamwavecut.github.io/ninfer-all/docs/options.html#--kv-center).
- **2026-12-28** · [Neutrino-2](https://iamwavecut.github.io/ninfer-all/docs/neutrino2.html#drafting) with Fermion's own drafts; faster OrbitQuant STQ files: [Qwen4-35B-A3B](https://iamwavecut.github.io/ninfer-all/docs/qwen4-validation.html#orbitquant-stq), [Muse Glimmer](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#orbitquant-stq), [Mistral 5 Nano](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#orbitquant-stq); [Mistral 5 over two GPUs](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#pipeline-stages).
- **2026-12-27** · [Hy4.1-flash](https://iamwavecut.github.io/ninfer-all/docs/models.html#hy41-flash) with [DFly2 drafts](https://iamwavecut.github.io/ninfer-all/docs/hy4-flash.html#drafts-by-the-dfly2-draft-model); [OrbitQuant STQ](https://iamwavecut.github.io/ninfer-all/docs/weight-conversion.html#stq-matrices-from-an-orbitquant-calibration) in every family, for [Muse](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#orbitquant-stq), [Nano](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#orbitquant-stq), [Qwen4](https://iamwavecut.github.io/ninfer-all/docs/qwen4-validation.html#orbitquant-stq); faster [copied text](https://iamwavecut.github.io/ninfer-all/docs/options.html#--lookup-draft-tokens), short prompts with [experts in RAM](https://iamwavecut.github.io/ninfer-all/docs/gemma4.html#expert-residency), [Windows MoE decode](https://iamwavecut.github.io/ninfer-all/docs/build-windows.html#cuda-graphs-with-experts-in-ram-or-files).
- **2026-12-26** · [Neutrino-2](https://iamwavecut.github.io/ninfer-all/docs/neutrino2.html); [Hy4.1-flash with OrbitQuant experts](https://iamwavecut.github.io/ninfer-all/docs/hy4-flash.html#hy41-flash-with-stq-experts); [KV recall](https://iamwavecut.github.io/ninfer-all/docs/memory.html#kv-recall); faster [4-bit GGUF](https://iamwavecut.github.io/ninfer-all/docs/gguf.html#products), [OrbitQuant products](https://iamwavecut.github.io/ninfer-all/docs/maintainer/qwen3_5-model.html#orbitquant-checkpoints), [disk experts](https://iamwavecut.github.io/ninfer-all/docs/expert-disk-reads.html#how-the-experts-are-read) and prompts ([8 GB cards](https://iamwavecut.github.io/ninfer-all/docs/flash-experts.html#prompt-spans-on-small-cards), [Mistral 5 Nano](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#measurements), [Hy4-Flash](https://iamwavecut.github.io/ninfer-all/docs/hy4-flash.html#measurements)); [multi-GPU drafts](https://iamwavecut.github.io/ninfer-all/docs/performance-qwen.html#drafts-over-several-gpus).
- **2026-12-25** · small [Qwen3.5](https://iamwavecut.github.io/ninfer-all/docs/performance-qwen.html#qwen35-9b-4b-2b-and-08b), [Ternary Bonsai 2](https://iamwavecut.github.io/ninfer-all/docs/performance-bonsai.html#ternary-bonsai-2-9b-4b-and-2b); multi-slot [drafts](https://iamwavecut.github.io/ninfer-all/docs/options.html#--spec); faster [Muse Glimmer prompts](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#fast-prefill) and [Hy4-Flash](https://iamwavecut.github.io/ninfer-all/docs/hy4-flash.html#measurements); [Mistral 5 GGUFs](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#from-a-gguf); [Loyal Puli TQ1_G](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#loyal-puli-15), [Loyal 6GB](https://iamwavecut.github.io/ninfer-all/docs/recipes.html#loyal-6gb); [OrbitQuant](https://iamwavecut.github.io/ninfer-all/docs/weight-conversion.html#orbitquant-packages); [TernaryNet's Qwen4-35B-A3B](https://iamwavecut.github.io/ninfer-all/docs/qwen4-conversion.html#from-ternarynets-ggufs).
- **2026-12-24** · [DeepSeek-V4.1-Flash-1214 GSQ-RCO IQ1_M](https://iamwavecut.github.io/ninfer-all/docs/deepseek-v41.html#gsq-rco-iq1_m); [drafts by default](https://iamwavecut.github.io/ninfer-all/docs/options.html#--spec) in more families; [whole-row drafts for tables](https://iamwavecut.github.io/ninfer-all/docs/ngram.html#rows-of-a-table); faster [Muse Glimmer](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#nvfp4-prompts-through-cublas) and [multi-GPU prompts](https://iamwavecut.github.io/ninfer-all/docs/maintainer/tensor-parallelism.html#tensor-parallelism-of-muse-glimmer), [Mistral 5 Nano](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#expert-columns) and [GGUF experts](https://iamwavecut.github.io/ninfer-all/docs/device-profiles.html#what-is-calibrated).
- [Full changelog](./CHANGELOG)

> [!IMPORTANT]
> ### Looking for long-term sponsors
> I pay for this project's GPU rentals out of my own pocket: several hundred dollars a month
> for prototyping, checks, tests, fixes, and everything else. I can't keep that up indefinitely.
> If you or your company can provide steady funding or compute,
> [get in touch](https://selit.ski/#contact) and we'll work out individual terms.

> [!NOTE]
> **Like NInfer-all? Help it grow.**
>
> Help keep local AI open, accessible, and independent of proprietary platforms.
>
> - ⭐ Star this repository on GitHub.
> - Recommend NInfer-all to friends and your local AI community.
> - Share your setup or benchmarks on X, Reddit, or Discord.
> - **Content creator?** Feature NInfer-all in your next video, article, or review.
> - Help cover GPU costs through [GitHub Sponsors](https://github.com/sponsors/iamwavecut), crypto, or GPU cloud credits ([contact me](https://selit.ski/#contact)).
>
> Every star, mention, and recommendation helps. Thank you!

## Quick start

Run **Ternary Bonsai 2.5 27B PQ2_0** on a 24 GB GPU with [Docker](https://iamwavecut.github.io/ninfer-all/docs/docker.html).
For a smaller card, [choose a model by GPU memory](#supported-gpus).
Use `cuda12.9` for Pascal or Volta.

```bash
image=ghcr.io/iamwavecut/ninfer-all:cuda13.4
docker run --rm -v "$PWD/models:/models" "$image" download bonsai2.5-27b-pq2_0
docker run --rm --gpus all -p 8080:8080 --ulimit memlock=-1 \
  -v "$PWD/models:/models" -v ninfer-cache:/cache "$image" run bonsai2.5-27b-pq2_0
```

When the server is ready, open its [chat page](https://iamwavecut.github.io/ninfer-all/docs/server-endpoints.html#webui) at `http://localhost:8080/`
or send a request from a second terminal.

```bash
curl http://localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"bonsai2.5-27b","messages":[{"role":"user","content":"Hello"}]}'
```

Without Docker, `setup-chat` of the Linux or Windows package picks a model for your GPU, downloads it
and opens the chat.

[Linux package](https://iamwavecut.github.io/ninfer-all/docs/release-archive-linux.html) · [Windows package](https://iamwavecut.github.io/ninfer-all/docs/release-archive-windows.html) · [Launch recipes](https://iamwavecut.github.io/ninfer-all/docs/recipes.html)

## Supported GPUs

NInfer-all runs on [NVIDIA GPUs](https://iamwavecut.github.io/ninfer-all/docs/gpus.html#cards) from Pascal to consumer Blackwell.
[Neutrino-2](https://iamwavecut.github.io/ninfer-all/docs/recipes.html#neutrino-2) fits whole on an 8 GB GPU.
There, [Inkling 2 Mini](https://iamwavecut.github.io/ninfer-all/docs/recipes.html#inkling-2-mini) and
[Qwen3.8-Flash-Next](https://iamwavecut.github.io/ninfer-all/docs/recipes.html#cards-of-8-to-12-gb) can keep their experts in RAM or on disk.

<details>
<summary><b>Which CUDA build fits my GPU?</b> — Pascal to Blackwell</summary>

![CUDA 12.9 covers Pascal through Ada. CUDA 13.4 covers Turing through consumer Blackwell.](docs/assets/cuda-architectures.svg)

[Build targets and tested cards](https://iamwavecut.github.io/ninfer-all/docs/gpus.html#architectures) · [Docker images](https://iamwavecut.github.io/ninfer-all/docs/docker.html)

The native release pipeline also assembles a portable Windows or Linux package with **both** CUDA
backends: `ninfer-<os>-x64-cuda12.9-13.4-<commit12>`. Its small command executables share one
runtime per CUDA family. The launcher selects CUDA 12 for Pascal and Volta, CUDA 13 for consumer Blackwell,
and prefers CUDA 13 on overlapping targets when the driver supports it. All selected `--devices`
must fit one backend. Use `--cuda-backend auto|12|13` to select it explicitly. No CUDA Toolkit
installation is needed. Keep `backends/` and `help/` beside the executables. Linux also needs the
recorded Debian system libraries. `--help` and `--version` do not load CUDA.

</details>

<details>
<summary><b>Which model fits my GPU?</b> — GPU, RAM and disk options</summary>

![GPU memory examples for dense and MoE models. All seven MoE models shown support experts in RAM or on disk.](docs/assets/gpu-memory.svg)

For a smaller GPU, [keep routed experts in RAM or on disk](https://iamwavecut.github.io/ninfer-all/docs/recipes.html#where-to-keep-moe-experts).
The GPU still needs space for the other weights, the context and working memory.
The [examples by card](https://iamwavecut.github.io/ninfer-all/docs/gpus.html#what-fits-by-memory) show specific configurations.

- [Qwen4-35B-A3B IQ3_XXS Uncensored](https://iamwavecut.github.io/ninfer-all/docs/recipes.html#qwen4-35b-a3b) serves
  one chat on an 8 GB GPU with its experts in 11.3 GiB of RAM or on disk.
- [Ternary Bonsai 2.5](https://iamwavecut.github.io/ninfer-all/docs/recipes.html#ternary-bonsai-25-27b) is dense. On a 16 GB V100,
  start with PTQ1_0 and a 32,768-token context.
- [DeepSeek-V4.1-Flash-1214](https://iamwavecut.github.io/ninfer-all/docs/recipes.html#deepseek-v41-flash) has 107 GiB of routed experts in IQ1_M and 123 GiB in IQ2_XXS.
  Use the disk recipe if you cannot spare that much RAM.

</details>

## Supported Models

NInfer-all supports the Qwen3.5 family from 0.8B up, including Qwen3.6, Qwen3.8 and Ternary Bonsai,
as well as Flash-Next, Qwen4, Edge0, Gemma 4, Flint, [Mistral 5 Nano and Flash](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html), DeepSeek-V4.1-Flash, Hy4-Flash,
Inkling 2 Mini, [Neutrino-2](https://iamwavecut.github.io/ninfer-all/docs/neutrino2.html) and [Muse Glimmer 1.5](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html). It also serves [Dexter-1](https://iamwavecut.github.io/ninfer-all/docs/dexter.html) for mouse control.

[Launch recipes](https://iamwavecut.github.io/ninfer-all/docs/recipes.html) · [Download catalog](https://iamwavecut.github.io/ninfer-all/docs/models.html) · [Model guides](https://iamwavecut.github.io/ninfer-all/docs/#model-artifacts)

<details>
<summary><b>How much will I download?</b> — model files and required tables</summary>

![Download sizes in GiB for the selected models, their separate n-gram or Engram tables and the combined files.](docs/assets/model-downloads.svg)

The [download script](https://iamwavecut.github.io/ninfer-all/docs/maintainer/launcher-profiles.html) fetches the [n-gram table](https://iamwavecut.github.io/ninfer-all/docs/models.html#n-gram-tables)
with the model. The server reads table rows from disk by default.

</details>

## Highlights

Compare [seven GPUs on the same prompts](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html). The tables separate time to first token from decode speed for prompts of 1K to 64K tokens.

<details>
<summary>Decode speed by GPU and prompt length</summary>

![Decode rates of Qwen4, Inkling 2, Qwen3.8 and Ternary Bonsai 2.5 for a code request and after 64,000 input tokens, in the default settings.](docs/assets/gpu-comparison.svg)

</details>

- For Ternary Bonsai 2.5, compare [PTQ1_0 on each GPU](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html#ternary-bonsai-25-27b) or [larger windows and other KV formats](https://iamwavecut.github.io/ninfer-all/docs/performance-bonsai.html#ternary-bonsai-25-27b).
- [Expert storage](https://iamwavecut.github.io/ninfer-all/docs/recipes.html#where-to-keep-moe-experts). Keep routed weights on the GPU, in system memory or on disk.
- [Multiple GPUs](https://iamwavecut.github.io/ninfer-all/docs/maintainer/pipeline-stages.html). Split layers or divide work inside each layer.

## Features

Use the [CLI](https://iamwavecut.github.io/ninfer-all/docs/cli.html) for one request or [start a server](https://iamwavecut.github.io/ninfer-all/docs/serving.html) for applications.
The server supports [chat](https://iamwavecut.github.io/ninfer-all/docs/chat-completions.html), [Responses](https://iamwavecut.github.io/ninfer-all/docs/responses.html),
[Anthropic Messages](https://iamwavecut.github.io/ninfer-all/docs/messages.html), [typed decisions](https://iamwavecut.github.io/ninfer-all/docs/decisions.html) and [structured output](https://iamwavecut.github.io/ninfer-all/docs/structured-output.html).

## Docker

[Choose a container tag](https://iamwavecut.github.io/ninfer-all/docs/docker.html) for your GPU. Use a persistent volume for models and the device profile.

## Building

Use the [Linux](https://iamwavecut.github.io/ninfer-all/docs/build-linux.html) or [Windows](https://iamwavecut.github.io/ninfer-all/docs/build-windows.html) instructions for a source build.
See [contributing](https://iamwavecut.github.io/ninfer-all/CONTRIBUTING.html) to change the engine or documentation.

## License

NInfer-all continues [NInfer](https://github.com/Neroued/ninfer) through the NInfer-3090 line and
carries the work of several forks; [CONTRIBUTORS.md](https://iamwavecut.github.io/ninfer-all/CONTRIBUTORS.html) credits each of them.

Apache-2.0, as upstream. The Bonsai artifacts' weights come from PrismML, ProCreations and Qwen,
all Apache-2.0; their cards list the notices. The Qwen3.8-Flash-Next artifacts carry the Qwen
Community License 1.0 of their model.
