# NInfer-all

Run language models on your NVIDIA GPU, from Pascal to consumer Blackwell.
**NInfer-all** is a C++/CUDA inference engine with OpenAI, Anthropic and llama.cpp APIs.
Start with [8 GB of GPU memory](#supported-gpus) by keeping experts in RAM or on disk.
On Linux and Windows, you can split supported models across up to eight GPUs.

[Documentation](https://iamwavecut.github.io/ninfer-all/docs/) · [Quick start](#quick-start) · [Choose a model](https://iamwavecut.github.io/ninfer-all/docs/choose.html) · [HTTP API](https://iamwavecut.github.io/ninfer-all/docs/serving.html) · [Troubleshooting](https://iamwavecut.github.io/ninfer-all/docs/troubleshooting.html)

**Qwen4-35B-A3B reached 921.6 tokens/s on one RTX 5090 and 672.7 on one RTX 4090.**\*
Both peaks came from writing Python tests after a 512-token prompt with GSQ-RCO IQ2_S weights,
INT8 KV and six DFlash2 drafts. The best [three-task medians](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html#geforce-peaks)
were **873.6** and **589.6 tokens/s**, respectively.

\* The RTX 4090 used IQ4_NL in RAM for this speed test. The RTX 5090 used BF16 on disk.
**Use the BF16 n-gram table for quality.** [Load it into system RAM](https://iamwavecut.github.io/ninfer-all/docs/qwen4-35b-a3b.html#the-n-gram-tables)
if you can spare 38.15 GiB. Otherwise, keep the default disk mode. See the [quality results](https://iamwavecut.github.io/ninfer-all/docs/qwen4-validation.html#n-gram-table-quality).

<details>
<summary><b>Qwen4 and Qwen3.8 on RTX 4090 and 5090</b> — peak and median decode speed with drafting on</summary>

![Drafter on. Best medians and single-request peaks after 512 and 32,768 prompt tokens on RTX 4090 and 5090.](docs/assets/geforce-peaks.svg)

[Compare settings and tasks](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html#geforce-peaks) · [Compare GPUs from Pascal to Blackwell](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html#compare-gpus-without-drafts)

</details>

## What's New

- **2026-12-27** · [Hy4.1-flash](https://iamwavecut.github.io/ninfer-all/docs/models.html#hy41-flash) with [DFly2 drafts](https://iamwavecut.github.io/ninfer-all/docs/hy4-flash.html#drafts-by-the-dfly2-draft-model); faster [replies that repeat their context](https://iamwavecut.github.io/ninfer-all/docs/options.html#--lookup-draft-tokens), short prompts with [experts in RAM](https://iamwavecut.github.io/ninfer-all/docs/gemma4.html#expert-residency) and [MoE decode on Windows](https://iamwavecut.github.io/ninfer-all/docs/build-windows.html#cuda-graphs-with-experts-in-ram-or-files).
- **2026-12-26** · [Neutrino-2](https://iamwavecut.github.io/ninfer-all/docs/neutrino2.html); [Hy4.1-flash with OrbitQuant experts](https://iamwavecut.github.io/ninfer-all/docs/hy4-flash.html#hy41-flash-with-stq-experts); [KV recall](https://iamwavecut.github.io/ninfer-all/docs/memory.html#kv-recall); faster [4-bit GGUF](https://iamwavecut.github.io/ninfer-all/docs/gguf.html#products), [OrbitQuant products](https://iamwavecut.github.io/ninfer-all/docs/maintainer/qwen3_5-model.html#orbitquant-checkpoints), [disk experts](https://iamwavecut.github.io/ninfer-all/docs/expert-disk-reads.html#how-the-experts-are-read) and prompts ([8 GB cards](https://iamwavecut.github.io/ninfer-all/docs/flash-experts.html#prompt-spans-on-small-cards), [Mistral 5 Nano](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#measurements), [Hy4-Flash](https://iamwavecut.github.io/ninfer-all/docs/hy4-flash.html#measurements)); [multi-GPU drafts](https://iamwavecut.github.io/ninfer-all/docs/performance-qwen.html#drafts-over-several-gpus).
- **2026-12-25** · small [Qwen3.5](https://iamwavecut.github.io/ninfer-all/docs/performance-qwen.html#qwen35-9b-4b-2b-and-08b), [Ternary Bonsai 2](https://iamwavecut.github.io/ninfer-all/docs/performance-bonsai.html#ternary-bonsai-2-9b-4b-and-2b); multi-slot [drafts](https://iamwavecut.github.io/ninfer-all/docs/options.html#--spec); faster [Muse Glimmer prompts](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#fast-prefill) and [Hy4-Flash](https://iamwavecut.github.io/ninfer-all/docs/hy4-flash.html#measurements); [Mistral 5 GGUFs](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#from-a-gguf); [Loyal Puli TQ1_G](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#loyal-puli-15), [Loyal 6GB](https://iamwavecut.github.io/ninfer-all/docs/recipes.html#loyal-6gb); [OrbitQuant](https://iamwavecut.github.io/ninfer-all/docs/weight-conversion.html#orbitquant-packages); [TernaryNet's Qwen4-35B-A3B](https://iamwavecut.github.io/ninfer-all/docs/qwen4-conversion.html#from-ternarynets-ggufs).
- **2026-12-24** · [DeepSeek-V4.1-Flash-1214 GSQ-RCO IQ1_M](https://iamwavecut.github.io/ninfer-all/docs/deepseek-v41.html#gsq-rco-iq1_m); [drafts by default](https://iamwavecut.github.io/ninfer-all/docs/options.html#--spec) in more families; [whole-row drafts for tables](https://iamwavecut.github.io/ninfer-all/docs/ngram.html#rows-of-a-table); faster [Muse Glimmer](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#nvfp4-prompts-through-cublas) and [multi-GPU prompts](https://iamwavecut.github.io/ninfer-all/docs/maintainer/tensor-parallelism.html#tensor-parallelism-of-muse-glimmer), [Mistral 5 Nano](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#expert-columns) and [GGUF experts](https://iamwavecut.github.io/ninfer-all/docs/device-profiles.html#what-is-calibrated).
- **2026-12-23** · [Every llama.cpp weight format](https://iamwavecut.github.io/ninfer-all/docs/gguf.html#formats); [Gyro Coder](https://iamwavecut.github.io/ninfer-all/docs/qwen3-8-flash-next.html#gyro-ggufs); [Muse Glimmer 1.5 30B for 12 GB cards](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#gsq-rco-iq2_xs-and-iq2_s); faster [Muse Glimmer INT4](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#packed-int4).
- **2026-12-22** · [Muse Glimmer 1.5 30B in 3 bits](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#gsq-rco-iq3_xxs); [DeepSeek-V4.1-Flash-1214 loops](https://iamwavecut.github.io/ninfer-all/docs/looped-deepseek.html#looped-deepseek-v41); faster [Volta and Turing](https://iamwavecut.github.io/ninfer-all/docs/maintainer/build-system.html#turing-tier-75) and [2- and 3-bit GGUF](https://iamwavecut.github.io/ninfer-all/docs/gguf.html#products).
- **2026-12-21** · [OpenUncensored adapters](https://iamwavecut.github.io/ninfer-all/docs/adapters.html#openuncensored-direction-adapters); [Muse Glimmer LoRA](https://iamwavecut.github.io/ninfer-all/docs/adapters.html#lora-adapters-on-muse-glimmer); faster [weight uploads on Linux](https://iamwavecut.github.io/ninfer-all/docs/maintainer/artifact-container.html#device-uploads-from-the-file-cache).
- **2026-12-20** · [Muse Glimmer INT4](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#packed-int4) and [longer copies](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#longer-copies); [AnyJev-compatible decisions](https://iamwavecut.github.io/ninfer-all/docs/decisions.html#anyjev-compatibility); [Mistral 5 LoRA](https://iamwavecut.github.io/ninfer-all/docs/adapters.html#lora-adapters-on-mistral-5); faster [Muse Glimmer verification](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#nvfp4-projections).
- **2026-12-19** · [Muse Glimmer 1.5 30B](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html); [drafts without `--spec`](https://iamwavecut.github.io/ninfer-all/docs/options.html#--spec); [`--fast-prefill`](https://iamwavecut.github.io/ninfer-all/docs/options.html#--fast-prefill); [prompt log probabilities](https://iamwavecut.github.io/ninfer-all/docs/server-options.html#--prompt-logprobs); [shared growing caches](https://iamwavecut.github.io/ninfer-all/docs/memory.html#shared-growing-caches); faster [host](https://iamwavecut.github.io/ninfer-all/docs/flash-experts.html#the-expert-cache) and [disk experts](https://iamwavecut.github.io/ninfer-all/docs/expert-disk-reads.html#how-the-experts-are-read).
- **2026-12-18** · Mistral 5 Nano [tool calls](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#prompts-and-generation), [KV formats](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#model-execution), [expert parallelism](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#expert-parallelism) and [Uncensored v2](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#convert); [Mistral 5 Flash Uncensored](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#flash-422b-a24b).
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

Compare [eight GPUs on the same prompts](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html). The tables separate time to first token from decode speed at 512 and 32,768 tokens.

<details>
<summary>Decode speed by GPU and prompt length</summary>

![Short and long prompt decode rates for Qwen4, Inkling 2, Qwen3.8 and Ternary Bonsai 2.5 with weights on the GPU and drafting off.](docs/assets/gpu-comparison.svg)

</details>

- For Ternary Bonsai 2.5, compare [PTQ1_0 at 512 and 32,768 tokens](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html#ternary-bonsai-25-27b) or [larger windows and other KV formats](https://iamwavecut.github.io/ninfer-all/docs/performance-bonsai.html#ternary-bonsai-25-27b).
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

## Mistral 5 PP2 (this fork)

This fork adds Mistral 5 Nano pipeline parallelism (PP2) and related serving features that are not in the original NInfer upstream. See PR [#1461](https://github.com/iamwavecut/ninfer-all/pull/1461) and `docs/mistral5.md`.

Highlights:

- PP2 rank-local execution, state/KV/workspace ownership and StageLink residual transfers
- MTP + Vision in PP2, multi-rank CUDA graphs, context image cache
- Sealed/paged KV and host/disk expert residency in PP2
- Structured output and LoRA in PP2, fast-prefill, lookup/n-gram/suffix drafting
- Cache-aware prefix scheduling, CPU expert work-plan caching
- Opt-in fused verify head (`--fused-verify-head`) and host NUMA KV foundations (`--mistral5-host-numa-kv`)
- Deadlock fixes: `PipelineCallGate`, bounded waits/watchdog, and client cancellation deferred to the PP2 step boundary
- Concurrent mixed-load reproducer: `tests/models/mistral5/test_pp2_concurrency_real.cpp`

Validation: full `ninfer-serve`/`ninfer_tests` builds, host/unit tests pass, concurrent mixed-load reproducer passes on 2x RTX 5090, and the fused verify head GPU oracle passes.

Known limits: STQ runtime still needs an STQ artifact for end-to-end GPU validation; host NUMA KV works with non-sealed KV and falls back for sealed `sk4v4`; data-parallel replicas are not feasible on this host; expert parallelism and non-MTP speculative backends remain restricted.

## Contribuições e PRs

Trabalho desenvolvido desde o início no NInfer neste fork:

- **PR #1461 (open)** — [Mistral 5 PP2: multi-rank execution and advanced features](https://github.com/iamwavecut/ninfer-all/pull/1461): PP2 Mistral, deadlock fixes, features advanced e reproducer concorrente.
- **PR #617 (merged)** — [docs(qwen4): record the q8 safetensors conversion with vision](https://github.com/iamwavecut/ninfer-all/pull/617): documentação da conversão Qwen4 Q8 com visão.
- **PR #327 (closed)** — [fix(rope): dispatch YaRN over 12/2 head shares for tensor parallelism](https://github.com/iamwavecut/ninfer-all/pull/327): fix de YaRN em tensor parallelism.

Trabalho local adicional sem PR: patches de disk tier (writer async, budget-safe, `--no-disk-kv-write`), configs/benchmarks Qwen4/Muse/Mistral, integração OpenCode, memory guard/timers e limpeza de caches.
