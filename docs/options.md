# CLI option reference

Check syntax and defaults for `ninfer`. The [server flags](https://iamwavecut.github.io/ninfer-all/docs/server-options.html) cover `ninfer-serve`.

[Return to NInfer CLI](https://iamwavecut.github.io/ninfer-all/docs/cli.html)

## Common options

Each entry gives the accepted syntax and the default when you omit the flag.

### Input and output format

#### `--prompt`

`--prompt TEXT` · **Default** none

One user message. Exactly one of `--prompt` and `--messages` is required.

#### `--messages`

`--messages FILE` · **Default** none

A JSON chat transcript: a message array, or an object with `messages` and optional `tools` ([structured messages](https://iamwavecut.github.io/ninfer-all/docs/cli.html#structured-messages)).

#### `--json-schema`

`--json`, `--json-schema FILE` · **Default** unconstrained text

Constrain the answer to a JSON object, or to the JSON Schema in `FILE`. The two exclude each other, raw output and custom stops ([JSON output](https://iamwavecut.github.io/ninfer-all/docs/cli.html#json-and-json-schema-output)).

### Context length and memory

#### `--max-context`

`--max-context N` · **Default** `2048`

Per-sequence logical context ceiling.

#### `--rope-yarn`

**Default** off

Past the model's native window, YaRN at factor `--max-context` / native instead of plain RoPE, for every family: the Qwen3.5 text and MTP layers, Qwen3.8-Flash-Next's sparse attention with its indexer and MTP block, Gemma 4's full-attention blocks (its sliding-window blocks never leave their window); Flint and Muse Glimmer, whose full-attention blocks carry no rotation, Inkling 2 and Mistral 5 Nano, whose attention carries none, and DeepSeek-V4.1, whose compressed blocks carry the release's own YaRN, refuse it. Qwen documents the extension for its models; for Gemma 4 it is the same mathematics without a published or measured quality ([Gemma 4](https://iamwavecut.github.io/ninfer-all/docs/gemma4.html#running)).

#### `--rope-yarn-factor`

`--rope-yarn-factor F` · **Default** `1` (as `--rope-yarn` decides, or the factor of a model released with YaRN)

YaRN at a fixed factor in `[1,4]` for every position whatever `--max-context` is; it grows neither the default context nor the KV pool. A model whose own configuration scales its rotation ([Agnes-3.1-Pro](https://iamwavecut.github.io/ninfer-all/docs/qwen4-conversion.html#agnes-31-pro), factor 4) carries that factor in its artifact and runs with it unless this option names another one above `1`.

#### `--rope-scaling-factor`

`--rope-scaling-factor F` · **Default** `1` (off)

Instead of YaRN, linear position interpolation for the Qwen3.5 text and MTP layers: a position past `--rope-scaling-original-context` rotates at original + (position - original) / F, so positions up to it keep their exact angles; `[1,32]`, excludes `--rope-yarn` and `--rope-yarn-factor`, and raises neither the four-times-native window cap nor the KV pool. The DFlash adapter keeps its plain RoPE; Qwen3.8-Flash-Next and Gemma 4 refuse it and take YaRN only, Flint, Inkling 2, DeepSeek-V4.1, Mistral 5 Nano and Muse Glimmer refuse both.

#### `--rope-scaling-original-context`

`--rope-scaling-original-context N` · **Default** the native window

The interpolation threshold.

#### `--kv-capacity`

`--kv-capacity N|auto` · **Default** `2048`

Explicit shared Main Text KV capacity, or maximize it from remaining GPU memory; omitted means `--max-context`.

#### `--kv-headroom-mib`

`--kv-headroom-mib N` · **Default** `1024`

Device memory in MiB that `--kv-capacity auto` leaves free after sizing the KV pool; requires `auto`. `--vram-headroom-mib` is accepted as an alias.

#### `--kv-host-mib`

`--kv-host-mib N|auto` · **Default** `0` (off)

Qwen3.5 family on one device under Linux: continue the KV pool into N MiB of pinned host memory that the GPU reads in place, exact but slower for the part of a context there ([KV host tier](https://iamwavecut.github.io/ninfer-all/docs/memory.html#kv-host-tier)); `auto` sizes it for `--max-context`.

#### `--kv-recall`

`--kv-recall N` · **Default** `0` (off)

Lossy. Qwen3.5 family on one device: in a decode step every full-attention layer reads the newest 4,096 tokens of its KV cache and the `N` older ones that its queries weigh most, in pages of 64; prompts read all of the cache ([KV recall](https://iamwavecut.github.io/ninfer-all/docs/memory.html#kv-recall)). With `--kv-host-mib` the older part may lie in host memory at a small cost a step.

### Prompt and output limits

#### `--prefill-chunk`

`--prefill-chunk N` · **Default** `1024`; `4096` for native MoE experts in host memory or files, `16384` for one request of them on one GPU ([measurements](https://iamwavecut.github.io/ninfer-all/docs/performance-qwen.html#prompt-chunks-with-host-and-disk-experts)); up to `4096` for one sequence of Qwen4 or Qwen3.8-Flash-Next with every expert and the KV on one GPU and room for it ([prompt steps](https://iamwavecut.github.io/ninfer-all/docs/qwen4-execution.html#prompt-steps-of-one-sequence)); as few as `128` on Qwen3.8-Flash-Next with [streamed KV](https://iamwavecut.github.io/ninfer-all/docs/flash-memory.html#streamed-sparse-attention-kv) under memory pressure; `2048` for Qwen3.8-Flash-Next with `--tensor-parallel` when every device has room ([prompt pieces](https://iamwavecut.github.io/ninfer-all/docs/maintainer/tensor-parallelism.html#tensor-parallelism-of-qwen38-flash-next)); `2048` for DeepSeek-V4.1, which takes at most `4096` and a narrower chunk where the card lacks room ([its prompt chunks](https://iamwavecut.github.io/ninfer-all/docs/deepseek-execution.html#prompt-spans)); `2048` for Gemma 4, Flint, Inkling 2 and Hy4-Flash, whatever the option says, and for Muse Glimmer, which takes 512 to 4096, each narrower where the card lacks room; `8192` for Mistral 5 Nano with device, host or disk experts, at most the context and halved down to `256` where the card lacks room ([Mistral 5 Nano](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#model-execution))

Text-prefill chunk, in multiples of 128; with an `int8` or `rk*` KV cache a Qwen3.5-core model runs the nearby multiple of 128 that best fills the GPU's prompt-attention waves, up to 256 tokens more (see [device profiles](https://iamwavecut.github.io/ninfer-all/docs/device-profiles.html)). With native MoE experts in host memory or files on one GPU, a chunk above 4096 is a whole number of pieces of that width.

#### `--prefill-tail`

`--prefill-tail exact|full|N` · **Default** `exact`

DeepSeek-V4.1: the prompt rows that blocks 21 to 39, which keep no compressed cache, run: `exact` runs those the kept state and the last token's logits depend on, from the prompt chunk at or below them, so the output is `full`'s; `full` runs every row; `N` (at least 128) runs the last `N` rows before each kept state, a lossy mode: the output changes ([the prefill tail](https://iamwavecut.github.io/ninfer-all/docs/deepseek-execution.html#the-prefill-tail)).

#### `--max-new`

`--max-new N` · **Default** `128`

Requested output-token limit.

### Devices and parallelism

#### `--device`

`--device N` · **Default** `0`

CUDA device index.

#### `--devices`

`--devices A,B,...` · **Default** none

One pipeline stage per listed CUDA device (2 to 8, exactly 2 for [Mistral 5](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#pipeline-stages); the cards may differ where the build runs on each; see [pipeline stages](https://iamwavecut.github.io/ninfer-all/docs/maintainer/pipeline-stages.html)); on the Qwen3.5 family MTP, DFlash, DFlash2 and resident or CPU Vision run across the stages (the Vision tower stays on the first device; `--vision-residency overlay` is refused). Prompts longer than one `--prefill-chunk` [overlap the stages](https://iamwavecut.github.io/ninfer-all/docs/maintainer/pipeline-stages.html#overlapped-prompt-chunks); decode runs them in sequence. Excludes `--device`.

#### `--stage-layers`

`--stage-layers A,B,...` · **Default** memory-balanced

Layers per stage, in `--devices` order; omitted means a split chosen from each device's free memory.

#### `--tensor-parallel`

**Default** off

The `--devices` share every layer instead of dividing the layers: GDN heads, KV heads with their query heads and cache, and dense FFN rows or MoE experts per device, the head, the shared expert and MTP on the first; Qwen3.5-core models in every weight format, MoE experts on the devices ([tensor parallelism](https://iamwavecut.github.io/ninfer-all/docs/maintainer/tensor-parallelism.html#tensor-parallelism)); Qwen3.8-Flash-Next by GDN key heads, sparse-attention KV heads and GGUF expert banks on the devices ([its tensor parallelism](https://iamwavecut.github.io/ninfer-all/docs/maintainer/tensor-parallelism.html#tensor-parallelism-of-qwen38-flash-next)); Gemma 4, Flint, Inkling 2, Hy4-Flash and Mistral 5 Nano divide only their routed experts on the devices, DeepSeek-V4.1-Flash, Mistral 5 Nano and Hy4-Flash their host or disk experts ([expert parallelism](https://iamwavecut.github.io/ninfer-all/docs/maintainer/tensor-parallelism.html#expert-parallelism-of-the-other-moe-families)). Muse Glimmer splits attention heads, their KV and MLP rows across GPUs ([Muse tensor parallelism](https://iamwavecut.github.io/ninfer-all/docs/maintainer/tensor-parallelism.html#tensor-parallelism-of-muse-glimmer)).

#### `--tensor-split`

`--tensor-split A,B,...` · **Default** by each card's measured copy bandwidth (cards of one model take the mean of theirs), capped by its free memory beside the Engine's reservation (when the first card then lacks room for the requests' state or for whole prompt chunks of Gemma 4, Flint, Hy4-Flash, Inkling 2 or Mistral 5 Nano, the Engine measures what it needs and loads again with fewer experts there); DeepSeek-V4.1-Flash: by each card's room for its expert cache and its measured bus speed, so every card's expert misses take the same time

With `--tensor-parallel`, the relative size of each device's share, one positive number per `--devices` entry (DeepSeek-V4.1-Flash also takes `0` for the first device, which then holds no routed experts); shares end on whole stored blocks, so the split is the nearest one the weights allow; on a Qwen MoE divided by whole experts the first device's share includes the shared expert it runs, so it takes fewer routed experts.

#### `--tensor-attention`

`--tensor-attention heads|positions` · **Default** `heads`

With `--tensor-parallel` on a Qwen3.5-core model, how attention divides: `heads` gives each device a range of KV heads with their query heads and cache planes, the devices past the KV heads holding none; `positions` gives every device every head of the cache pages `p % devices == device`, and the devices merge their partial outputs ([attention by positions](https://iamwavecut.github.io/ninfer-all/docs/maintainer/tensor-parallelism.html#attention-by-positions)).

#### `--expert-placement`

`--expert-placement contiguous|hot` · **Default** `contiguous`

With `--tensor-parallel` over Gemma 4, Flint, Hy4-Flash, Inkling 2 or Mistral 5 Nano device experts, which routed experts each device holds: `contiguous` a run of consecutive experts per device, the same for every layer; `hot` each layer's most routed experts on the first device, the next most routed on the next, by the `--expert-profile` counts, embedded v4 counts or the family's built-in profile. Each device holds as many experts either way (`--tensor-split`), and the results do not change. For Gemma 4, Flint and Inkling 2, `hot` decodes faster where the split gives the first device a small share and slower at an even split ([measurements](https://iamwavecut.github.io/ninfer-all/docs/maintainer/tensor-parallelism.html#expert-parallelism-of-the-other-moe-families)); Mistral 5 Nano decoded slower with `hot` at both an even split and `1,4` ([measurements](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#expert-parallelism)).

#### `--tensor-parallel-transport`

`--tensor-parallel-transport auto|host|peer-read|peer-write` · **Default** `auto`

With `--tensor-parallel` on a Qwen3.5-core model, Qwen3.8-Flash-Next or Muse Glimmer, how the devices exchange their partial sums: through pinned host memory (`host`, any cards), by reading or by writing each other's memory (`peer-read`, `peer-write`, which need peer access between every pair of devices), or `auto`: each exchange size takes whichever route was fastest when the engine timed them on these devices at startup, which the startup log lists ([choosing a route](https://iamwavecut.github.io/ninfer-all/docs/maintainer/tensor-parallelism.html#tensor-parallelism)).

#### `--tensor-parallel-prompt-partials`

`--tensor-parallel-prompt-partials fp32|bf16|int8` · **Default** `fp32`

With `--tensor-parallel` on a Qwen3.5-core model, Qwen3.8-Flash-Next or Muse Glimmer, how a prompt chunk's partial sums cross between the GPUs: as computed (`fp32`), rounded to BF16 (`bf16`, half their bytes) or to 8-bit blocks of 32 values with a scale (`int8`, 9/32 of their bytes). Rounding speeds up prefill where host transfers bound it, but rounds each device's partial, so prompt outputs and perplexity differ slightly ([rounded prompt partials](https://iamwavecut.github.io/ninfer-all/docs/maintainer/tensor-parallelism.html#tensor-parallelism)); decode and verification keep FP32.

#### `--invariant-attention`

**Default** off

Qwen3.5-core models: every text attention call of 1 to 16 columns per sequence (64 for one sequence verifying a lookup window longer than 15) reduces its keys in fixed segments of the context, so a column's attention output is the same bytes at any decode width, verification window and batch ([invariant attention](https://iamwavecut.github.io/ninfer-all/docs/maintainer/qwen3_5-model.html#invariant-attention)); MTP attention keeps its tuned splits.

### Expert placement and execution

#### `--experts-per-token`

`--experts-per-token N` · **Default** model setting

[Experimental MoE routing](#experimental-moe-routing). Force 1 to 16 routed experts per token.

#### `--expert-token-alpha`

**Default** off

With `--experts-per-token` on Qwen3.5/3.6 MoE, Qwen4 MoE or Flash-Next, use the trained expert count to normalize router weights.

#### `--expert-residency`

`--expert-residency device|host|disk` · **Default** `device`

Routed MoE experts on GPU, in pinned host memory, or in artifact files: [native Qwen](https://iamwavecut.github.io/ninfer-all/docs/maintainer/qwen3_5-model.html#routed-expert-residency), [Gemma 4](https://iamwavecut.github.io/ninfer-all/docs/gemma4.html#expert-residency), [Flint](https://iamwavecut.github.io/ninfer-all/docs/flint.html#expert-residency), [Inkling 2](https://iamwavecut.github.io/ninfer-all/docs/inkling2.html#expert-residency), [DeepSeek-V4.1](https://iamwavecut.github.io/ninfer-all/docs/deepseek-v41.html#expert-residency), [Hy4-Flash](https://iamwavecut.github.io/ninfer-all/docs/hy4-flash.html#serving-and-placements), [Flash-Next](https://iamwavecut.github.io/ninfer-all/docs/qwen3-8-flash-next.html#run), [Qwen4-35B-A3B](https://iamwavecut.github.io/ninfer-all/docs/qwen4-35b-a3b.html#running), [Edge0](https://iamwavecut.github.io/ninfer-all/docs/edge0.html#run) and [Mistral 5 Nano](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#run). Native Qwen, Gemma 4, Flint, Inkling 2, Hy4-Flash, DeepSeek-V4.1 and Mistral 5 Nano bring misses into whole-layer device banks.

#### `--embedding-residency`

`--embedding-residency auto|device|host` · **Default** `auto`

Qwen3.5 family, Qwen3.8-Flash-Next's family (one device or pipeline stages, not `--tensor-parallel`), Mistral 5 Nano, Muse Glimmer and Hy4-Flash: the input token embedding in the GPU's weight arena, or in pinned host memory mapped into the GPU, which the gather reads in place over the bus each step. The table's VRAM goes to the KV cache and the experts (Qwen3.8-27B: 388 MiB for an IQ2_S table, 1.26 GiB for Q8; Mistral 5 Nano: 1.5 GiB; Muse Glimmer: 722 MiB, or 2.5 GiB for the BF16 table of its GGUF artifact; Hy4-Flash: 221 MiB for a 5-bit STQ table); output is unchanged. `auto` selects `host` beside the host or disk experts of Mistral 5 Nano and Hy4-Flash, for Hy4-Flash with `--tensor-parallel`, for Muse Glimmer's BF16 table where the host has room for it (not under Windows' WDDM) and, for the Qwen3.5 family, by [the server's rule](server-options.md#--embedding-residency); `device` otherwise. `host` excludes `--embedding-q4/q6` and is refused for an artifact whose embedding is tied to the output head and for the other families. On Windows (WDDM) mapped host memory may still count against the card.

#### `--model-io`

`--model-io auto|direct|buffered` · **Default** `auto`

How the start reads the model's weights. `direct` goes past the system's file cache, which would hold a second copy of them beside the memory they go to. `buffered` goes through the cache, so a later start can find them there. `auto` is `direct`, but `buffered` for a model on a network share under Windows, where a direct read also skips the server's cache: 5 GiB that an SMB 3.1.1 server had in memory took 13 s direct and 0.5 to 0.8 s buffered over a share of the same machine (its drive reads 0.4 GB/s), and a file nobody had cached took 13 s either way. On Linux the parts of a file that the page cache already holds come from it in every mode when they go straight to the GPU. Disk experts always come through the file cache, and the n-gram table has [`--ngram-io`](#--ngram-io).

#### `--expert-cache-mib`

`--expert-cache-mib N|auto` · **Default** `auto` (what is free after startup)

With host or disk experts, device memory for the most used experts; native Qwen, Gemma 4, Flint, DeepSeek-V4.1, Inkling 2 and Mistral 5 Nano allow `0` and then keep only their layer banks, and Flash-Next disk mode needs a cache. For Flash-Next, Qwen4-35B-A3B and Edge0 GGUF experts, `N` caps the sum of all device cache slots, including borrowed memory. The cache may use less. Disk slots must hold the widest layer call. With automatic KV, native Qwen gives the cache priority over KV beyond one request's context. With GGUF host or disk experts, Flash-Next and Qwen4-35B-A3B also keep experts in [context memory that no conversation has reached](https://iamwavecut.github.io/ninfer-all/docs/flash-experts.html#experts-in-unused-context-memory).

#### `--expert-host-mib`

`--expert-host-mib N` · **Default** as many as fit

Pin at most `N` MiB of host experts. The remaining experts stay in [locked host memory](#--expert-locked-mib)
or in the artifact files. The [expert profile](https://iamwavecut.github.io/ninfer-all/docs/flash-experts.html#host-experts-that-do-not-all-fit)
determines the order when available. Otherwise the engine uses artifact order.

On Windows and WSL2 every GPU in use maps the pinned memory, and all these mappings share one
budget. The automatic allowance is what remains of it divided by the number of physical GPUs, less
4 GiB (or a [KV cache streamed from RAM](#--kv-resident) with 512 MiB, where that is more) and the
sizes that `--host-cache-mib N` and `--kv-host-mib N` ask for. An explicit `N` overrides this
allowance, but still leaves the streamed KV cache its size and 512 MiB. Available RAM and the first
failed registration also limit the block.
Requires `--expert-residency host`.

#### `--expert-locked-mib`

`--expert-locked-mib N` · **Default** what the available memory holds

Host experts the pinned block does not hold: keep at most `N` MiB of them, in the pinned block's order, in ordinary host memory that the engine locks where the host allows (`mlock`, `VirtualLock`); a miss on one is copied from there into the staging buffers and the CPU share computes it in place, instead of reading the artifact's files, with the same results. By default the block takes what the available memory past the pinned block holds less 4 GiB; `0` reads them all from the files. The startup line names the locked amount ([host experts that do not all fit](https://iamwavecut.github.io/ninfer-all/docs/flash-experts.html#host-experts-that-do-not-all-fit)). Needs `--expert-residency host`.

#### `--expert-misses`

`--expert-misses staged|mapped` · **Default** `staged`

Qwen3.8-Flash-Next only, GGUF host experts: copy each missing expert to the device while the cached experts run, into a slot of the [expert cache](https://iamwavecut.github.io/ninfer-all/docs/flash-experts.html#the-expert-cache) (`staged`), or let the expert kernels read the missing ones across the bus (`mapped`).

#### `--expert-dma-share`

`--expert-dma-share F|auto` · **Default** `auto`

Host or disk experts: the GPU's share of a call's cache misses, `0..1`; the CPU computes the rest (GGUF, STQ and Qwen3.5/3.6 MoE experts: the GPU's results bit for bit); `auto` splits each such call by the copy and CPU times measured on earlier calls and copies every miss of Flash-Next native experts. Flash-Next host experts' calls of 9 to 64 tokens give the CPU only missing experts with at most eight pairs, Gemma 4, Flint, DeepSeek-V4.1, Inkling 2 and Hy4-Flash calls of 9 to 64 tokens (decode, verification or, with host experts, a short prompt) only when their experts take the vector kernels ([GGUF products](https://iamwavecut.github.io/ninfer-all/docs/gguf.html#products)); wider Flash-Next calls, other Gemma 4, Flint, DeepSeek-V4.1, Inkling 2 and Hy4-Flash calls of more than eight tokens, and Qwen3.5/3.6 and Mistral 5 calls of more than 64 tokens (13 or more with Qwen NVFP4 experts) always use the GPU ([the CPU share](https://iamwavecut.github.io/ninfer-all/docs/flash-experts.html#the-cpu-share)); DeepSeek-V4.1's `auto` copies every miss of disk experts ([its CPU share](https://iamwavecut.github.io/ninfer-all/docs/deepseek-v41.html#the-cpu-share)).

For partially pinned Qwen4-35B-A3B GGUF, an explicit `1` with automatic cache size selects [shared stream slots](https://iamwavecut.github.io/ninfer-all/docs/flash-experts.html#host-experts-that-do-not-all-fit) for single-request decode where the cache would hold less than half of the experts. Long prompts run more slowly there.

#### `--iq1m-experts`

`--iq1m-experts matrix|vector` · **Default** `matrix`

DeepSeek-V4.1 and Qwen3.8-Flash-Next: IQ1_M routed experts of calls past eight tokens on the integer matrix kernel once a call routes more than 16 rows to each expert on average for their gate and up products and 6 for their down products (the vector kernel below), or always on the vector kernel in groups of eight columns; the two round the sums differently, so outputs differ slightly ([IQ1_M experts](https://iamwavecut.github.io/ninfer-all/docs/deepseek-execution.html#iq1_m-experts-in-prompt-chunks)).

#### `--bos-expert-guard`

`--bos-expert-guard` · **Default** off

DeepSeek-V4.1-Flash-1214: keeps the 22 routed experts that amplify the first token of a text for that token, against broken answers to short prompts. Lossy: other tokens route to other experts. A model with other routers is refused ([short prompts of 1214](https://iamwavecut.github.io/ninfer-all/docs/deepseek-v41.html#short-prompts-of-1214)).

#### `--expert-tail-skip`

`--expert-tail-skip N` · **Default** off

Qwen3.8-Flash-Next only, GGUF host experts with staged misses: a decode or verification call leaves out each routed expert its device cache lacks when every token of the call ranks it past place `N` (`1..9`, below the active expert count) of its selected experts; the other experts keep their router weights, so results change.

#### `--expert-route-bias`

`--expert-route-bias B` · **Default** `0` (off)

Host or disk experts: `0..1` added to the routing score of each expert the GPU holds when a decode or verification call chooses a layer's experts, so more of them are cache hits; the chosen experts keep the weights of their unbiased scores. Lossy: which experts a call takes, and so its output, depend on what the cache holds; prompts route as trained. Not with `--tensor-parallel` or Flash-Next native host experts ([route bias](#route-bias-toward-held-experts)).

#### `--expert-prefill-buffers`

`--expert-prefill-buffers 1|2` · **Default** `2` with the automatic expert cache, else `1`

Qwen3.8-Flash-Next only, GGUF host experts: device buffers a long prompt's uncached experts are copied into; `2` copies the next layer's while the current layer's experts run, when half the free memory holds both. Where it holds not even one, long prompts [borrow a buffer from unused context memory](https://iamwavecut.github.io/ninfer-all/docs/flash-experts.html#a-prefill-buffer-from-unused-context-memory); this needs the expert cache. Within the cache limit the buffers can hold expert cache slots between prompts ([the expert cache](https://iamwavecut.github.io/ninfer-all/docs/flash-experts.html#the-expert-cache)).

#### `--expert-cpu-threads`

`--expert-cpu-threads N` · **Default** one per physical core of the process's affinity mask, with one usable CPU in eight left free. Under a CPU quota (a container's or a systemd unit's) one GPU's pool takes up to 24 threads, or the quota's share of the cores where that is more, and leaves an eighth of the quota and half a CPU free ([measurements](https://iamwavecut.github.io/ninfer-all/docs/flash-experts.html#cpu-threads-under-a-quota)). Pools of several GPUs together take that share. With disk experts one GPU's pool takes at most the cores under one L3 cache, where the processor has several and six or more cores share each ([measurements](https://iamwavecut.github.io/ninfer-all/docs/expert-disk-reads.html#the-cpu-threads-and-the-processors-caches)). A 16-core/32-thread desktop gives 16 threads (8 for disk experts when it has two dies), a 10-CPU quota on it 8, a 24-core processor without hyper-threading 21

Host or disk experts with a CPU share: `1..256` CPU threads including the caller. On Windows the pool uses at most one thread per physical core in the allowed affinity mask of the calling group, even with an explicit count. Under `--tensor-parallel` (Mistral 5 Nano, DeepSeek-V4.1) the count is the total of every GPU's pool, divided among them.

#### `--expert-cache-adaptive`

**Default** off

Qwen3.8-Flash-Next only: replace cold cached experts between calls; changes the CPU/GPU arithmetic partition.

#### `--expert-profile`

`--expert-profile PATH` · **Default** embedded v4 counts, then the family profile if available

Host or disk experts: fill the expert cache from counts recorded for the same artifact and bank geometry, with or without a `--loop-adapter` overlay; with `--expert-placement hot`, the counts that rank each layer's experts.

#### `--expert-profile-out`

`--expert-profile-out PATH` · **Default** none

Host or disk experts: record expert counts for this artifact after requests.

#### `--expert-map`

`--expert-map FILE` · **Default** none

Host or disk experts: count every expert's routes in `FILE` while serving, for a viewer in another process ([expert map](https://iamwavecut.github.io/ninfer-all/docs/expert-map.html)).

#### `--expert-mirror`

`--expert-mirror DIR` · **Default** none

Disk experts: `DIR` on a second drive holds copies of the artifact's files under the same names; reads alternate between the two drives by 1 MiB stripe of the file offset, and results do not change ([disk expert reads](https://iamwavecut.github.io/ninfer-all/docs/expert-disk-reads.html)).

#### `--expert-direct`

`--expert-direct auto|on|off` · **Default** `auto`

Disk experts on Linux: the NVMe drive writes the experts straight into device memory through NInfer's kernel modules (`kernel/ninfer-direct`); `auto` uses that when the modules are loaded and a self-test read passes, `on` fails startup otherwise; results do not change. Not yet run on hardware ([disk expert reads](https://iamwavecut.github.io/ninfer-all/docs/expert-disk-reads.html)).

### N-gram tables

#### `--ngram-table`

`--ngram-table PATH` · **Default** the model's own table

Supply a separate n-gram or Engram table. Use the table for the model and release. See [Flash-Next](https://iamwavecut.github.io/ninfer-all/docs/flash-tables.html#which-table-to-use), [Qwen4-35B-A3B](https://iamwavecut.github.io/ninfer-all/docs/qwen4-35b-a3b.html#the-n-gram-tables), [Edge0](https://iamwavecut.github.io/ninfer-all/docs/edge0.html), [DeepSeek-V4.1](https://iamwavecut.github.io/ninfer-all/docs/deepseek-v41.html#the-engram-table) and [Hy4-Flash](https://iamwavecut.github.io/ninfer-all/docs/hy4-flash.html#serving-and-placements).

#### `--ngram-residency`

`--ngram-residency disk|ram|ram-hot` · **Default** `disk`

Qwen3.8-Flash-Next: where the n-gram rows come from: the table's file, 16 rows per token, which Linux hosts with the memory to spare read into the page cache after the start; all of the table in RAM; or the rows a hot-row profile ranks first in RAM and the rest from the file (see [the n-gram rows](https://iamwavecut.github.io/ninfer-all/docs/flash-tables.html#the-n-gram-rows)); DeepSeek-V4.1 reads its Engram rows the same three ways (24 per token in each of its two Engram blocks; [the Engram table](https://iamwavecut.github.io/ninfer-all/docs/deepseek-v41.html#the-engram-table)), as [Hy4-Flash](https://iamwavecut.github.io/ninfer-all/docs/hy4-flash.html#serving-and-placements) does its own.

#### `--ngram-io`

`--ngram-io buffered|direct|mmap` · **Default** `buffered`

How the rows of an n-gram or Engram table are read from the file: through the OS page cache, past it, or out of a mapping ([the n-gram rows](https://iamwavecut.github.io/ninfer-all/docs/flash-tables.html#the-n-gram-rows)).

#### `--ngram-io-depth`

`--ngram-io-depth N` · **Default** `64`

Rows read from the file: reads in flight, `1..1024`.

#### `--ngram-dedupe`

`--ngram-dedupe on|off` · **Default** `on`

Rows read from the file: a pass that addresses one row several times (a repeated n-gram) reads it once and copies it to the others; the rows are the same either way.

#### `--ngram-read-ahead`

`--ngram-read-ahead on|off` · **Default** `on`

DeepSeek-V4.1, rows read from the file: while a prompt step computes, read the Engram rows of the sequence's next prompt step into a second pinned buffer ([the Engram table](https://iamwavecut.github.io/ninfer-all/docs/deepseek-v41.html#the-engram-table)); the rows are the same either way.

#### `--ngram-hot-profile`

`--ngram-hot-profile PATH` · **Default** selected table's embedded profile

`ram-hot`: override the selected table's embedded profile with a `ninfer-ngram-profile` file.

#### `--ngram-ram-mib`

`--ngram-ram-mib N` · **Default** `0` for disk; `4096` for ram-hot

`disk`: budget for cached rows and their index (`0` disables); `ram-hot`: budget for the profile's resident rows and index.

#### `--ngram-lock`

**Default** off

`ram`, `ram-hot`: lock the resident rows in physical memory (`mlock`, `VirtualLock`).

#### `--no-ngram-table`

**Default** off

Qwen3.8-Flash-Next: run without the n-gram table, a non-standard experimental mode (the Q2_0 release's WikiText-2 perplexity rises from 2.66 to 5.01); DeepSeek-V4.1: without its Engram table (the IQ1_M release's perplexity on a 1,112-token WikiText slice rose from 3.07 to 9.68 on October 25).

### KV formats and residency

#### `--kv-dtype`

`--kv-dtype bf16|fp16|int8|fp8|rk8v4|rk4v4|rk4v4-e8|rk2v4-e8|nvfp4|k8v4|bf16p|sk4v4|sk4v2|sk2v2|mxfp8` · **Default** `bf16`; `mxfp8` for Inkling 2; `fp8` for Mistral 5 Nano

KV-cache storage. `fp16` is [native FP16 for Flash-Next and Edge0](https://iamwavecut.github.io/ninfer-all/docs/flash-memory.html#native-fp16-kv), with FP32 K/V production and one FP16 rounding; for Gemma 4, Flint, Inkling 2 and Muse Glimmer it names the F16 cache that `bf16` selects; Qwen3.5-core models and DeepSeek-V4.1 refuse it. `rk8v4` is opt-in RotorQuant, `rk4v4` opt-in Lloyd-Max 4-bit keys, `rk4v4-e8` opt-in E8-lattice INT4 keys and `rk2v4-e8` opt-in E8 root-code keys; those nine are accepted on every build target; `bf16p` is opt-in BF16 packed losslessly into 23% fewer bytes, for Qwen3.5 and Qwen3.8-Flash-Next from sm_75, without `--tensor-attention positions` (see [Context and memory](https://iamwavecut.github.io/ninfer-all/docs/memory.html#context-and-memory)); for Qwen3.8-Flash-Next it is the storage of the sparse-attention layers' KV; for Gemma 4 the sliding-window blocks' K and V, with the full-attention blocks' one value plane in an unrotated coding (see [Gemma 4](https://iamwavecut.github.io/ninfer-all/docs/gemma4.html#kv-cache-formats)); for Inkling 2 the eight full-attention visits' planes, `int8` (int8 G64 keys and values) or int8 G64 (`rk8v4`) or Lloyd-Max 4-bit (`rk4v4`) keys over packed int4 values, `fp8` (E4M3 keys and values, one FP16 scale a row), `nvfp4` (NVFP4 keys and values), `k8v4` (those E4M3 keys over NVFP4 values), `rk4v4-e8` (E8-lattice INT4 keys over packed int4 values) or `rk2v4-e8` (E8 root-code keys over the same values), all unrotated, with the sliding visits' rings F16, and `bf16p` refused; `mxfp8`, E4M3 values over a power-of-two scale per 32, stores those planes for Inkling 2, its default (see [Inkling 2](https://iamwavecut.github.io/ninfer-all/docs/inkling2.html#kv-cache)); for Flint the 14 full-attention blocks' planes, in the same formats as Muse Glimmer's below (see [Flint](https://iamwavecut.github.io/ninfer-all/docs/flint.html#kv-cache)); for Muse Glimmer the 13 full-attention layers' planes, `int8` (int8 G64 keys and values), `rk8v4` (int8 G64 keys over packed int4 values), `rk4v4` (Hadamard-rotated Lloyd-Max 4-bit keys over the same values), `fp8` (E4M3 keys and values, one FP16 scale a row), `nvfp4` (NVFP4 keys and values), `k8v4` (those E4M3 keys over NVFP4 values), `mxfp8` (E4M3 over a power of two per 32), `rk4v4-e8` (rotated E8-lattice INT4 keys over packed int4 values) or `rk2v4-e8` (rotated E8 root-code keys over the same values), with the sliding layers' rings F16, and `bf16p` refused, as its F16 values do not pack into BF16 without loss (see [Muse Glimmer](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#kv-cache)); DeepSeek-V4.1 keeps the release's FP8/FP4 caches (`bf16` only). Mistral 5 Nano keeps its target layers' keys, values and index keys in E4M3 rows (`fp8`, its default; `int8`, `mxfp8` and `bf16p` select them too) or BF16 rows (`bf16`, `fp16`), or codes the keys and values in `k8v4`, `nvfp4`, `rk8v4`, `rk4v4`, `rk4v4-e8` or `rk2v4-e8` with the index keys exact ([Mistral 5 Nano](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#model-execution)). `sk4v4`, `sk4v2` and `sk2v2` are opt-in [sealed pages](https://iamwavecut.github.io/ninfer-all/docs/memory.html#sealed-kv): four or two bits a key and a value, trellis-coded a 64-token page at a time, for every family but Gemma 4, DeepSeek-V4.1 and Hy4-Flash, on every build target (Mistral 5 Nano: its keys and values, the index keys exact).

#### `--kv-hadamard`

`--kv-dtype int8 --kv-hadamard off|64|128` · **Default** `off`

This experiment applies a fixed sign pattern and a Walsh-Hadamard transform to each query
and key in the 128-wide full-attention layers of Flint, Inkling 2 (including Neutrino-2)
and Muse Glimmer. Width 64 transforms two halves independently. Width 128 transforms
the whole row. The key and query scale factors preserve the dot product before quantization.
The INT8 group size stays 64. Rotation leaves values and windowed layers unchanged.

#### `--kv-center`

`--kv-center off|k|v|kv` with `--kv-dtype int8` or `--kv-dtype fp8` · **Default** `off`

On the same models, keep the first 32 keys or 64 values of each full-attention head
in the selected format without centering. Compute a separate mean for each coordinate of the decoded
prefix. Subtract it before encoding each later row and add it back after decoding.
`k` selects keys, `v` selects values and `kv` selects both. A short sequence keeps its usual
encoding. Branches use a center only when the shared history contains the entire prefix.

The engine recomputes each mean from the stored rows so that chunk boundaries and
checkpoint restores use the same reference. Each selected plane uses 256 bytes of scratch
per sequence and local KV head. Layers reuse the scratch.

With INT8, you can combine both options. For example, `--kv-dtype int8 --kv-hadamard 128
--kv-center kv` rotates the keys before it computes their mean. It centers the values in their
original coordinates. The attention kernel adds the means after it decodes the INT8 groups.
The rotation alone does not change how the engine stores values.

Both options require the indicated explicit storage format. They apply to the unrotated
128-wide planes only. The engine rejects an incompatible model or format. Disk caches are
separate for each setting. Either experiment can change generated tokens, perplexity and
speed. Compare each setting with `off` on your own workload.

#### `--kv-resident`

`--kv-resident N|all|auto` · **Default** `auto`: all with tensor parallelism, otherwise 32,768 with host or disk experts; with device experts all, or on one GPU, where every position's KV would leave less than 320 MiB beside the sequences' snapshots once the rest is allocated, as many as leave that room beside a layer's staging copy and the prompt span, at least 32,768 (16,384 for a drafter when the indexer needs over half the free memory or the streamed prompt budget exceeds it)

Qwen4 and Flash-Next: positions of each sparse-attention layer's KV a sequence keeps in device memory; past them the layers' KV streams from pinned host memory (see [streamed KV](https://iamwavecut.github.io/ninfer-all/docs/flash-memory.html#streamed-sparse-attention-kv)). With tensor parallelism, explicit streaming supports [Qwen4-35B-A3B on two GPUs](https://iamwavecut.github.io/ninfer-all/docs/qwen4-execution.html#streamed-kv-with-tensor-parallelism) with INT8 KV, one sequence, device experts and ordinary decode or MTP. A [sealed](https://iamwavecut.github.io/ninfer-all/docs/memory.html#sealed-kv) KV stays on the device whole: `auto` keeps every position there and a number is refused.

### Loop adapters

#### `--loop-kv`

`--loop-kv per-pass|last-full|last-all` · **Default** `per-pass`

Inkling 2: the keys and values of its looped core's three passes. `per-pass` keeps every pass's own; `last-full` keeps only the last pass's for the core's two full-attention layers, which the earlier passes read for the positions before a call, half the KV that grows with the context in every `--kv-dtype`; `last-all` also shares the core's windowed rings, transformers' `last_loop`. Both raise the perplexity (+0.85% and +2.23% on WikiText, more for decoded tokens), depend on how the tokens are split into calls, so DSpark changes the reply, and other families refuse them (see [Inkling 2](https://iamwavecut.github.io/ninfer-all/docs/inkling2.html#shared-loop-kv)).

#### `--loop-adapter`

`--loop-adapter PATH|OWNER/REPO[:FILE]` · **Default** unset: the artifact's own `loop`, if any

A [loop adapter](https://iamwavecut.github.io/ninfer-all/docs/looped-qwen.html#running) overlay attached to a Qwen3.5-core dense, Qwen3.8-Flash-Next, Qwen4-35B-A3B or DeepSeek-V4.1 artifact of its geometry: its `loop`, and its `mtp` when it has one, replace the artifact's own.

#### `--loop-passes`

`--loop-passes N` · **Default** the adapter's: 3 for Looped Qwen3.8-27B and [Looped Qwen4-35B-A3B](https://iamwavecut.github.io/ninfer-all/docs/looped-qwen4.html#looped-qwen4-35b-a3b), 2 for [Looped Qwen3.8-Flash-Next](https://iamwavecut.github.io/ninfer-all/docs/looped-flash.html#looped-qwen38-flash-next) and [Looped DeepSeek-V4.1](https://iamwavecut.github.io/ninfer-all/docs/looped-deepseek.html#looped-deepseek-v41) (3 for 0xMagnus's 1214 adapter)

A model with a [loop adapter](https://iamwavecut.github.io/ninfer-all/docs/looped-qwen.html#running): passes over its core layers, 1 to the adapter's 8; 1 runs the base model.

#### `--loop-cd-mode`

`--loop-cd-mode hidden|logits|adaptive` · **Default** `hidden`

LoopCD's form: `hidden` extrapolates the last pass's state before the coda; `logits` (Inkling 2) runs the coda and head a second time from the reference pass's core output and extrapolates the logits from those, `adaptive` with the weight scaled by one less the top-2 probability margin ([LoopCD-Logits](https://iamwavecut.github.io/ninfer-all/docs/inkling2.html#loopcd-logits)); a loop adapter refuses `logits` and `adaptive` ([why](https://iamwavecut.github.io/ninfer-all/docs/looped-qwen.html#loopcd-logits)).

#### `--loop-cd-omega`

`--loop-cd-omega X|auto` · **Default** `auto`: the adapter's with three or more passes (0.15 for Looped Qwen3.8-27B, 0 for Looped Qwen3.8-Flash-Next and Looped Qwen4-35B-A3B), a DeepSeek-V4.1 adapter's from two (0 for the 1017 release's, 0.3 for both 1214 adapters), else 0; Inkling 2 off

LoopCD weight (`adaptive`: its largest), 0 off; a [loop adapter](https://iamwavecut.github.io/ninfer-all/docs/looped-qwen.html#running) runs a request with thinking off without it; Inkling 2 ([LoopCD-Hidden](https://iamwavecut.github.io/ninfer-all/docs/inkling2.html#loopcd-hidden), [LoopCD-Logits](https://iamwavecut.github.io/ninfer-all/docs/inkling2.html#loopcd-logits)) applies it to every request, and `logits` and `adaptive` need it.

#### `--loop-cd-ref`

`--loop-cd-ref prev|first` · **Default** the adapter's (`prev`; `first` for Looped Qwen4-35B-A3B); Inkling 2 `first`

LoopCD's reference: the pass before the last or the first.

#### `--loop-halt-threshold`

`--loop-halt-threshold X|auto` · **Default** `auto`: the adapter's (0.5 for the DeepSeek-V4.1-Flash-1214 adapters)

A DeepSeek-V4.1 adapter with a [halting head](https://iamwavecut.github.io/ninfer-all/docs/looped-deepseek.html#the-halting-head): a token keeps the state of the pass where the head's probability reaches X (0 < X < 1); 0 lets every token run every pass. Every pass still runs unless [`--loop-early-exit`](#--loop-early-exit) is on, so the value changes the answers and not the speed.

#### `--loop-early-exit`

`--loop-early-exit on|off` · **Default** `off`

DeepSeek-V4.1 with a loop adapter whose [halting head](https://iamwavecut.github.io/ninfer-all/docs/looped-deepseek.html#the-halting-head) can halt a token before the last pass: a decode step skips the passes left once every token in it has halted. Not exact: an answer then also depends on the drafts and on the requests that decode beside it.

#### `--loop-scope`

`--loop-scope all|thinking` · **Default** `all`

DeepSeek-V4.1 with a loop adapter: the generated tokens its passes apply to. `thinking` runs them [inside the reasoning only](https://iamwavecut.github.io/ninfer-all/docs/looped-deepseek.html#loops-inside-the-reasoning-only), and the answer and its tool calls after `</think>` take one pass, at about the base model's speed unless they share decode steps with a request that reasons. The tokens a prompt computes take every pass.

### Speculative decoding

#### `--spec`

`--spec none|mtp|dmtp|dflash|dflash2|dspark|dspine|dfly2|eagle3` · **Default** for Flash-Next artifacts with host experts `dflash2` with 4 drafts (with `--draft-min-p 0.7`) on one device when they carry the DFlash2 drafter (not Qwen4-35B-A3B's), else (over pipeline stages too) `mtp` with 3 drafts (with `--draft-min-p 0.5`) when they carry the MTP block, a round of several requests with a CPU share verifying at most 64 tokens ([MTP with several requests](https://iamwavecut.github.io/ninfer-all/docs/flash-drafting.html#mtp-with-several-requests)); both also with device experts at `--max-concurrency 1` ([speeds](https://iamwavecut.github.io/ninfer-all/docs/flash-drafting.html#drafting-with-every-expert-on-the-gpu)), `mtp` on one device or pipeline stages; for [Edge0](https://iamwavecut.github.io/ninfer-all/docs/edge0.html#drafting) artifacts `mtp` also with device experts and, on one card with at least 40 GiB of memory, with disk experts, at `--max-concurrency 1`; `mtp` with 6 drafts (with `--draft-min-p 0.9`) for [Qwen4-35B-A3B](https://iamwavecut.github.io/ninfer-all/docs/qwen4-35b-a3b.html#running) artifacts with host experts, at `--max-concurrency 1` on one device with [disk experts](https://iamwavecut.github.io/ninfer-all/docs/qwen4-performance.html#drafts-with-disk-experts) of which the GPU caches at least 60% and, at `--max-concurrency` 1 to 32, with device experts, plain steps for the counts of requests whose plain steps decode faster ([Adaptive MTP](https://iamwavecut.github.io/ninfer-all/docs/server-drafting.html#adaptive-mtp)) and over several cards for more than four running requests, also where they carry the DFlash2 drafter; beside Qwen4-35B-A3B's MTP, with device experts up to `--max-concurrency 32` and with host or disk experts on one device at `--max-concurrency 1`, a [context lookup](https://iamwavecut.github.io/ninfer-all/docs/qwen4-performance.html#context-lookup) of 8 tokens (`--lookup-ngram 8`); `mtp` with 6 drafts (with `--draft-min-p 0.9`) for Gemma 4 26B-A4B artifacts with their assistant, with host or disk experts and, [up to `--max-concurrency 8`](https://iamwavecut.github.io/ninfer-all/docs/gemma4.html#drafts-with-several-slots), with device experts, there beside a [context lookup](https://iamwavecut.github.io/ninfer-all/docs/gemma4.html#speculative-decoding-with-the-assistant) of 8 tokens; for [Gemma 4 31B](https://iamwavecut.github.io/ninfer-all/docs/gemma4.html#drafting-by-default) at `--max-concurrency 1` on one device `mtp`, or `dspark` for an artifact with that drafter and no assistant, with 7 drafts (with `--draft-min-p 0.7`), 3 on Volta and Turing; `dspark` with 3 drafts (with `--draft-min-p 0.5`; adapting, `--adaptive-mtp`, unless the experts are in RAM) for Inkling 2 artifacts with their drafter at `--max-concurrency 1` and, with device experts, [up to `--max-concurrency 8`](https://iamwavecut.github.io/ninfer-all/docs/inkling2.html#drafts-with-several-slots); `eagle3` with 7 drafts (with `--draft-min-p 0.6`) in its place for [Neutrino-2](https://iamwavecut.github.io/ninfer-all/docs/neutrino2.html#drafting) artifacts with Fermion Research's draft head; `mtp` with 2 drafts for [Mistral 5 Nano](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#prompts-and-generation) [up to `--max-concurrency 8`](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#drafts-with-several-slots) with device experts and with host experts on Volta and newer cards, and at `--max-concurrency 1` with disk experts on those with at least 30 GiB of memory, with host and disk experts `--draft-min-p 0.5` (0.8 on Turing), beside a context lookup of 8 tokens (`--lookup-ngram 8`); `dflash2` for [Muse Glimmer](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#drafting) artifacts with their drafter up to `--max-concurrency 8` (up to 7 drafts on Volta and newer GPUs, with a GGUF's text blocks 1 to 15 adapting (`--adaptive-mtp`) on a single Ampere or newer GPU and 3 on a single older one, up to 4 otherwise; the engine [plans the drafts](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#drafts-with-several-slots) of requests that decode together), beside a context lookup of 8 tokens (`--lookup-ngram 8`), which drafts alone for Muse Glimmer artifacts without one; `dfly2` with up to 7 drafts for Hy4-Flash artifacts with [their draft model](https://iamwavecut.github.io/ninfer-all/docs/hy4-flash.html#drafts-by-the-dfly2-draft-model), with device or host experts up to `--max-concurrency 8`, beside a context lookup for the rows of tables; a context lookup of 8 tokens (`--lookup-ngram 8`) for Flint at `--max-concurrency 1`; for Qwen3.5-core artifacts at `--max-concurrency 1` on Volta or newer cards ([several](https://iamwavecut.github.io/ninfer-all/docs/performance-qwen.html#drafts-over-several-gpus) draft as the oldest of them), [`dflash2` with 5 drafts](https://iamwavecut.github.io/ninfer-all/docs/performance-qwen.html#drafter-choice) for the dense Qwen3.8-27B on Ampere and newer cards (7 drafts on Volta, except for a GGUF's blocks) when its artifact carries the DFlash2 drafter and the official vocabulary, else `mtp` with 3 drafts when it carries the MTP block (Qwen3.6-35B-A3B too), and at `--max-concurrency` 2 to 8 `mtp` with one to three drafts adapting ([several slots](https://iamwavecut.github.io/ninfer-all/docs/performance-qwen.html#drafts-with-several-slots)), all with the copy proposals `--spec` gives them; [`dspark`](https://iamwavecut.github.io/ninfer-all/docs/deepseek-execution.html#the-dspark-drafter) for DeepSeek-V4.1 artifacts with their drafter on Volta and newer cards, at `--max-concurrency 1` with device experts and up to `--max-concurrency 2` with host experts that the CPU shares or, on a card with at least 30 GiB of memory, with disk experts; otherwise off. A drafter chosen this way that leaves the requests' state, KV and workspace too little device memory gives way: the engine warns and loads again without drafts, on Hy4-Flash with the context lookup alone. Inkling 2 also loads again without them where its host or disk experts leave room beside the drafter for less than a tenth of the experts, unless `--expert-cache-mib` sets the cache ([measurements](https://iamwavecut.github.io/ninfer-all/docs/inkling-results.html#drafts-with-a-small-expert-cache))

[DMTP](https://iamwavecut.github.io/ninfer-all/docs/qwen4-drafting.html#dmtp-drafting) requires Qwen4-35B-A3B with MTP and a companion artifact. Qwen3.8-Flash-Next takes `mtp` from an artifact converted with its MTP block (see [MTP speculative decoding](https://iamwavecut.github.io/ninfer-all/docs/flash-drafting.html#mtp-speculative-decoding)) and `dflash2` from one carrying its DFlash2 drafter (see [DFlash2 speculative decoding](https://iamwavecut.github.io/ninfer-all/docs/flash-drafting.html#dflash2-speculative-decoding); Qwen4-35B-A3B's in [DFlash2 drafting](https://iamwavecut.github.io/ninfer-all/docs/qwen4-drafting.html#dflash2-drafting)), Gemma 4 from one converted with its assistant (see [Gemma 4](https://iamwavecut.github.io/ninfer-all/docs/gemma4.html#speculative-decoding-with-the-assistant)), and the 31B `dflash` or `dspark` from one converted with that drafter (see [DFlash and DSpark drafters](https://iamwavecut.github.io/ninfer-all/docs/gemma4.html#dflash-and-dspark-drafters-for-the-31b)); DeepSeek-V4.1 takes `dspark` from an artifact converted with its DSpark drafter (see [the DSpark drafter](https://iamwavecut.github.io/ninfer-all/docs/deepseek-execution.html#the-dspark-drafter)), as Inkling 2 does (see [Inkling 2](https://iamwavecut.github.io/ninfer-all/docs/inkling2.html#what-runs)), which also takes `dflash2` from an artifact converted with incoai's DFlash2 drafter (see [DFlash2 on Inkling 2](https://iamwavecut.github.io/ninfer-all/docs/maintainer/dflash.html#inkling-2)) and `eagle3` from a Neutrino-2 artifact converted with Fermion Research's draft head (see [Neutrino-2](https://iamwavecut.github.io/ninfer-all/docs/neutrino2.html#drafting)); Muse Glimmer takes `dflash2` from an artifact converted with Meta's DFlash2 assistant (see [Muse Glimmer](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#drafting)); Hy4-Flash takes `dfly2` from an artifact converted with Hy4.1-flash's draft model (see [DFly2](https://iamwavecut.github.io/ninfer-all/docs/hy4-flash.html#drafts-by-the-dfly2-draft-model)); every family but Hy4-Flash, Mistral 5 Nano and Muse Glimmer takes `dspine` with `--draft-model` (see [DSpine](https://iamwavecut.github.io/ninfer-all/docs/maintainer/dspine.html)); Flint has no drafter of its own and takes `--lookup-ngram` without `--spec`, as DeepSeek-V4.1 does without `dspark`.

#### `--draft-model`

`--draft-model PATH` · **Default** unset

DMTP or DSpine drafter artifact trained for the model.

#### `--draft-tokens`

`--draft-tokens N` · **Default** unset (DSpark: its block, 5 or 7; Inkling 2's DFlash2, DFly2 and EAGLE-3: 7; Muse Glimmer with explicit `--spec dflash2`: 15); refused without `--spec`

DMTP takes 2 to 7 drafts including the first MTP token (default 7). `1..15` for MTP, DFlash and DFlash2; `1..7` for the DFlash2 drafters of Qwen3.8-Flash-Next and Inkling 2 (their block of 8), Gemma 4's assistant and its DFlash and DSpark drafters; DSpark up to its block, `1..5` on DeepSeek-V4.1 and `1..7` on Inkling 2 and Gemma 4; for DSpine up to its block less one and at most 15, or 7 on Gemma 4, Flint, DeepSeek-V4.1 and Inkling 2; `1..3` for Mistral 5 Nano's MTP block; `1..7` for DFly2 and EAGLE-3.

#### `--batch-draft-tokens`

`--batch-draft-tokens A,B,...` · **Default** `--draft-tokens` for every round. Each value 0 to 15.

For [Muse Glimmer](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#drafts-with-several-slots)
with explicit `--spec dflash2`: caps the drafts a request takes in a round of two requests, of three
and so on; the last value holds for every larger round, `0` leaves those to plain steps. Within the
caps the engine plans how many drafts each request verifies. A request alone keeps `--draft-tokens`,
which also bounds the list. A round verifies at most 64 tokens, the anchors included, for at most 8
requests.

#### `--no-draft-probes`

**Default** probes on. For [Muse Glimmer](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#fixed-draft-rounds)
with one slot and explicit `--spec dflash2`, disable timing-based switches to plain decoding.
Use a fixed draft limit. The probability floor and output limits still apply.
This can slow down requests that accept few drafts or have expensive grammar masks.

#### `--draft-gemv-order`

**Default** off. For [Muse Glimmer](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#single-token-projection-order)
with an NVFP4 target and explicit `--spec dflash2`, verify drafts with the projection sums of
one-token decode. Use one slot, one GPU, unsealed F16 KV and W4A16 decode, without
`--adaptive-mtp`. Slower.

#### `--draft-tree`

`--draft-tree N` · **Default** off. Range 1 to 31 proposed nodes.

For [Muse Glimmer](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#proposal-trees)
with explicit `--spec dflash2`, verify alternate continuations. Use one slot, one GPU,
any KV format but the sealed ones and a fixed draft limit. This disables timed probes and excludes
probability floors. Context lookup takes priority. Greedy requests without penalties,
grammar, banned words or logprobs use the tree when there is no copy. Other requests
use the chain.

#### `--draft-min-joint-p`

`--draft-min-joint-p P` · **Default** off. Range 0 to 1. Zero disables the cutoff.

For [Muse Glimmer](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#cumulative-confidence)
with one slot and explicit `--spec dflash2`, verify through the first token whose
cumulative confidence is at or below P. Mutually exclusive with `--draft-min-p`
and `--adaptive-mtp`. Changing the verification width can change the output.

#### `--draft-min-p`

`--draft-min-p P` · **Default** `0` (off) with `--spec`; `0.5` when the engine chooses Flash-Next MTP or Inkling 2's DSpark, `0.6` when it chooses Neutrino-2's `eagle3`, `0.9` when it chooses Qwen4-35B-A3B's or Gemma 4 26B-A4B's MTP, `0.7` when it chooses Flash-Next's DFlash2 or the seven drafts of Gemma 4 31B and `0.5` when it chooses Mistral 5 Nano's MTP beside host or disk experts, `0.8` on Turing (no `--spec`), unless set

Gemma 4 MTP, Mistral 5 Nano MTP, Flash-Next MTP and DFlash2, Inkling 2's DSpark, DFlash2 and EAGLE-3, Muse Glimmer's DFlash2, the Gemma 4 31B's DSpark, and DSpine on every family but the Qwen3.5 core, Hy4-Flash and Mistral 5 Nano: verify a round's drafts through the first at or below this probability (MTP: the proposed token’s absolute probability; DFlash2 and DSpine: the drafter's confidence; Inkling 2's DSpark and EAGLE-3: the drafter's probability of its draft; the Gemma 4 31B's DSpark: the drafter's confidence; Inkling 2's DFlash2: the selector's confidence, as Flash-Next's); rounds of several DFlash2 requests with device experts [choose their width](https://iamwavecut.github.io/ninfer-all/docs/qwen4-drafting.html#dflash2-drafting) without it; see [MTP](https://iamwavecut.github.io/ninfer-all/docs/flash-drafting.html#mtp-speculative-decoding), [DFlash2](https://iamwavecut.github.io/ninfer-all/docs/flash-drafting.html#dflash2-speculative-decoding) and [DSpine](https://iamwavecut.github.io/ninfer-all/docs/maintainer/dspine.html#verification-by-family).

#### `--draft-experts`

`--draft-experts N` · **Default** `64` with the STQ drafter and host or disk experts, otherwise all

DSpark only: each drafter block keeps its `N` most routed experts on the GPU and routes among them, the rest in pinned memory; `0` keeps all ([details](https://iamwavecut.github.io/ninfer-all/docs/deepseek-execution.html#the-drafters-experts)).

#### `--draft-confidence`

`--draft-confidence C` · **Default** `0.7` for DFly2; `0.5` for DSpark, `0.7` with disk experts of which the GPU caches fewer than half

DeepSeek-V4.1's DSpark and Hy4-Flash's [DFly2](https://iamwavecut.github.io/ninfer-all/docs/hy4-flash.html#drafts-by-the-dfly2-draft-model): verify a round's drafts up to the first its confidence head scores below `C` (`0..1`); `0` verifies every draft.

#### `--lm-head-draft`

**Default** used when the artifact stores it, except by the DFlash2 drafts of Qwen3.8-Flash-Next's family under tensor parallelism ([Qwen4-35B-A3B](https://iamwavecut.github.io/ninfer-all/docs/qwen4-drafting.html#dflash2-drafting))

Require the optimized proposal head.

#### `--full-draft-head`

**Default** off

Draft through the full output head even when the artifact stores a proposal head.

#### `--mtp-attention-window`

`--mtp-attention-window auto|N` · **Default** `auto` (Qwen3.5-core models: 4096 from position 32768)

MTP only: the draft head attends to the first 64 keys and the newest `N` before its query, verification keeps full attention; `0` reads the whole history (see [serving](https://iamwavecut.github.io/ninfer-all/docs/server-drafting.html#mtp-attention-window)).

### Copy proposals

#### `--lookup-ngram`

`--lookup-ngram N` · **Default** `0` (off); without `--spec` `8` for Flint, and for Hy4-Flash with device or host experts, up to `--max-concurrency 8`, where its artifact has no draft model, and beside the automatic MTP of Qwen4-35B-A3B (with device experts up to `--max-concurrency 32`, with host or disk experts on one device at `1`) and of Gemma 4 26B-A4B with device experts up to `--max-concurrency 8`, beside Mistral 5 Nano's automatic MTP, beside Muse Glimmer's automatic DFlash2 (alone for an artifact without its drafter), and, for the [rows of tables](https://iamwavecut.github.io/ninfer-all/docs/ngram.html#rows-of-a-table) alone, beside Hy4-Flash's automatic DFly2 and, at `--max-concurrency 1` on one device, Qwen3.8-Flash-Next's automatic drafter; `24` beside Inkling 2's automatic DSpark and Neutrino-2's automatic `eagle3`

Context-lookup drafting alongside `--spec` (Flint, DeepSeek-V4.1, Hy4-Flash, Inkling 2, Mistral 5 Nano and Muse Glimmer also without it): the last `N` tokens are matched against the sequence so far and what followed is proposed (up to `--lookup-draft-tokens`), from the occurrence the sequence was already copying while it still matches, for 64 tokens past an edit from the nearest occurrence of its last four tokens within 64 positions of that copy (`N` above 4), else from the newest. A text that the output writes with other JSON escapes than its source has is [copied too](https://iamwavecut.github.io/ninfer-all/docs/ngram.html#copies-into-and-out-of-json-strings). Where the sequence is a table, a numbered list or an array of records, the [next rows](https://iamwavecut.github.io/ninfer-all/docs/ngram.html#rows-of-a-table) are proposed with their numbers counted on. Exact, since verification rejects a wrong guess.

#### `--lookup-draft-tokens`

`--lookup-draft-tokens N` · **Default** `7`; `31` on Qwen3.8-Flash-Next's family on one device with device-resident GGUF experts; `3` on Inkling 2, DeepSeek-V4.1 and Hy4-Flash

The drafts a context lookup proposes a round, apart from the drafter's `--draft-tokens`: `1..63` on Qwen3.8-Flash-Next's family (above 31 only for full copies from the prompt after a fully accepted round of at least 31, more than 15 only on one device with device-resident GGUF experts, whose verification of up to 64 columns keeps the text of decoding without drafts; several requests share those columns), `1..7` on Gemma 4, Inkling 2, Flint, DeepSeek-V4.1 and Hy4-Flash; `1..14` on Mistral 5 Nano; `1..127` on Muse Glimmer (up to 63 with sealed KV). Above 15, a single Muse request can also extend a full DFlash2 proposal with a matching continuation from the context. The combined proposal stays within the lookup limit. Without the option a single request's copy that is accepted whole takes about twice as many drafts the next round until a draft fails, and the [rows of a table](https://iamwavecut.github.io/ninfer-all/docs/ngram.html#rows-of-a-table) take their most at once: up to 31 drafts on Muse Glimmer, 14 on Mistral 5 Nano and 7 on the families that default to 3. Needs `--lookup-ngram`; Qwen3.5-core models refuse it (their lookup stays within the drafter's round, and `--ngram-draft-tokens` copies past it).

#### `--ngram-draft-tokens`

`--ngram-draft-tokens N` · **Default** `15` with MTP, DFlash or DFlash2, otherwise `0`

Copy drafting alongside `--spec`: up to `N` tokens (1..63; with DFlash, DFlash2 or DSpine at least `--draft-tokens`) copied from earlier prompt, tool-result or output text that the last `--ngram-min-match` tokens match, verified by the target; `0` disables it; see [Ngram copy proposals](https://iamwavecut.github.io/ninfer-all/docs/ngram.html).

#### `--ngram-min-match`

`--ngram-min-match N` · **Default** `12`

Shortest match a copy is drawn from, `4..64`.

### Projection and state precision

#### `--fast-prefill`

**Default** off

Run the lossy prompt routes a family offers beyond its defaults; decode is unchanged. Qwen3.5-core models take `--prefill-cublas`: Qwen3.8-27B on an RTX 3090 reached the first token of a 68,622-token prompt in 45.1 s instead of 56.2 s and of a 4,235-token one in 1.85 s instead of 2.58 s, for +0.156% perplexity. Mistral 5 Nano and Flash multiply a prompt's text-layer matrices on the integer kernels, the weights rounded to Q8_0 once a layer and the inputs to Q8_1, except on Volta and Turing cards, which keep their FP16 tensor cores, and A100-class cards and the RTX A6000, which keep their BF16 ones: the integer kernels were not faster there (a 64,000-token prompt on an A100 PCIe took 14.6 s with them instead of 11.5 s). A prompt's routed experts run as E4M3 products as well on cards with E4M3 tensor cores (the RTX 40 series and Blackwell) and as int8 products on Ampere, including the RTX A6000. With RAM experts a 64,000-token prompt reached the first token in 4.7 s instead of 5.8 s on an RTX 5090, in 7.2 s instead of 8.8 s on an RTX 4090 and in 14.6 s instead of 17.8 s on an RTX 3090, and with disk experts in 119 s instead of 146 s on a Tesla P40, as fast as without it at 4,096 tokens; perplexity rose by 0.083% on the RTX 5090 and fell by 0.036% on the RTX 3090, and the expert cache gives up 0.19 GiB to the workspace (see [quality trades](https://iamwavecut.github.io/ninfer-all/docs/maintainer/quality-trade-experiments.html#fast-prefill)). Muse Glimmer on RTX 20 and 30 series, RTX A5000 and A100-class cards takes `--prefill-cublas`, a prompt's NVFP4 blocks as int8 matrices with int8 inputs: an RTX 3090 reads a 15,995-token prompt at 2,570 tok/s instead of 1,240, an RTX A5000 at 1,890 instead of 1,360 and a Quadro RTX 6000 at 1,100 instead of 689, for +0.12% perplexity, or +0.04% and 2,270, 1,800 and 1,020 tok/s with `--no-prefill-cublas-projections`. On RTX 40 series cards it takes the int8 tensor cores: an RTX 4090 reads 4,080 tokens at 3,020 tok/s instead of 2,500 for +0.03%, and `--prefill-cublas` reads them there at 4,890 for +0.12%. Pascal, Volta and Blackwell cards keep the default routes ([details](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#fast-prefill)). Other families keep their routes; the GGUF families' prompts already round their inputs to Q8_1.

#### `--gguf-shared-scales`

**Default** off

Round the activations of GGUF weights' dense matrix products with one scale per 128 values instead of one per 32, which the kernel then applies once. It affects passes of more than 64 columns in every family with GGUF blocks: prompts, and a verification of more than 64 rows at once (a long `--lookup-draft-tokens`, or many requests with drafts). Mistral 5's integer layers under `--fast-prefill` take it too. Every block format has the kernels but Q2_K, IQ1_M, MXFP4 and NVFP4. Turing and newer cards have the kernels, older ones ignore the option. Narrower passes, routed experts and the CPU's expert share are unchanged, so a mixture-of-experts model gains little: Qwen4-35B-A3B GSQ-RCO Q3_K on an RTX 4090 read 64,000 tokens in 5.1 s with and without it. Muse Glimmer IQ3_XXS on an RTX 3090 reached the first token of a 64,000-token prompt in 39.4 s instead of 41.8 s and of a 4,066-token one in 2.31 s instead of 2.41 s, for +0.004% perplexity (see [quality trades](https://iamwavecut.github.io/ninfer-all/docs/maintainer/quality-trade-experiments.html#shared-activation-scales)).

#### `--prefill-cublas`

**Default** off

Hand wide prefill GEMMs to cuBLAS: a large prefill speedup for a small perplexity cost, and it wants a larger `--prefill-chunk` to pay (see [quality trades](https://iamwavecut.github.io/ninfer-all/docs/maintainer/quality-trade-experiments.html)). Muse Glimmer's NVFP4 blocks take it at the default chunk on cards from Turing to Ada, Volta apart; [`--fast-prefill`](#--fast-prefill) includes it but on RTX 40 series cards.

#### `--nvfp4-w4a8-int`

**Default** off: BF16 activations (W4A16) before Blackwell, W4A4 on it

Run NVFP4 weights on the int8 tensor cores (W4A8), prefill and decode alike: activations are quantised to int8 with one scale per token and 32 columns, the stored E2M1 codes widen to int8 exactly, and their E4M3 group scales apply in FP32. About 1.2-1.4% relative error from the activation quantisation; on an RTX 50-series card it replaces the W4A4 routes, and GGUF NVFP4 routed experts (Inkling 2, Edge0's NVFP4 builds) take their int8 activations as on other cards; the NVFP4 device experts of a Qwen4-35B-A3B [NVFP4 conversion](https://iamwavecut.github.io/ninfer-all/docs/qwen4-conversion.html#from-a-modelopt-nvfp4-checkpoint) leave the BF16 tensor cores of their decode calls for the integer kernels. The device profile's `nvfp4_int8/*` keys choose the wide kernel. [Muse Glimmer](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#measurements) runs its blocks and its vision tower so and keeps its head W4A16.

#### `--int4-w4a8`

**Default** off: BF16 activations (W4A16)

Multiply packed INT4 weights (Muse Glimmer's [INT4 release](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#packed-int4)) by INT8 activations, one scale a token, in the text model's blocks and head at every width. Meta trained the release with these activations. On an RTX 4090 a 64,000-token document reads in 18.1 s instead of 35.1, for +0.36% perplexity (see [quality trades](https://iamwavecut.github.io/ninfer-all/docs/maintainer/quality-trade-experiments.html)). Cards before Ampere (`sm_60` to `sm_75`) need it for a usable prompt speed: without it they multiply a prompt one token at a time. The drafter's own matrices keep BF16 activations. Under `--tensor-parallel` each rank scales its own part of a split input. Other weights ignore the option; Muse Glimmer says so at startup.

#### `--nvfp4-w4a16`

**Default** off

On an RTX 50-series card, run NVFP4 weights on the dequantising BF16-activation routes (W4A16) instead of W4A4, more precise and slower; GGUF NVFP4 routed experts, which have no A16 matrix route, keep int8 activations as on other cards. Other cards run them so by default, so there it changes nothing. Wins over `--nvfp4-w4a8-int`.

#### `--no-prefill-cublas-projections`

**Default** projections on

With `--prefill-cublas` or `--fast-prefill`, keep the attention and GDN input projections off the int8 cuBLAS route.

#### `--lm-head-q4`

`--lm-head-q4`, `--lm-head-q6` · **Default** off

Store the output head as Q4 or Q6 while loading.

#### `--embedding-q4`

`--embedding-q4`, `--embedding-q6` · **Default** off

Store the token embedding as Q4 or Q6 while loading.

#### `--mtp-experts-q4`

**Default** off

Qwen3.6-35B-A3B: store the MTP layer's routed experts in the text layers' formats.

#### `--gdn-state-fp16`

**Default** FP32

Keep the GDN recurrent state in FP16 (Qwen3.5 core, Qwen3.8-Flash-Next, Qwen4).

#### `--mlp-a8-decode`

**Default** off

Integer-activation MLP gate_up at decode and verify widths.

#### `--no-prefill-a8`

**Default** integer routes

Return full prefill tiles to their A16 routes, which is how the integer routes are measured on a whole request.

#### `--ada-fp8`

**Default** off

Enable FP8 activations on Ada for eligible Qwen3.5 and Qwen4Exp projections and Qwen4-35B-A3B experts. The build must include `89`, as both native release variants do. Qwen3.5 requires Ada or Blackwell on every rank. Qwen4Exp uses A16 on older ranks. Blackwell keeps its native routes with either setting. See [measurements](https://iamwavecut.github.io/ninfer-all/docs/performance/rtx-4090-fp8-a8-2026-11.html) and [quality](https://iamwavecut.github.io/ninfer-all/docs/maintainer/quality-trade-experiments.html#ada-fp8-activations-sm_89).

#### `--fp8-fuse-rmsnorm`

**Default** off

Fuse attention and MLP input normalization with FP8 A8 quantization on eligible projections.

#### `--fp8-fuse-gated-norm`

**Default** off

Fuse the GDN output norm with FP8 A8 quantization on eligible projections.

### Vision

#### `--vision`

**Default** off

Enable image/video input and load Vision GPU allocations.

#### `--vision-residency`

`--vision-residency auto|resident|overlay|cpu` · **Default** `auto`

`auto` is `overlay` with the routed experts off the GPU, the tower's memory then holding more of them (a Qwen3.5-core model's tower stays), or where the tower leaves the requests' context too little device memory, and `resident` otherwise ([Vision residency](https://iamwavecut.github.io/ninfer-all/docs/server-drafting.html#vision-residency)). `overlay` keeps the Vision tower host-pinned and borrows device memory per image from the evictable text weight tail (no resident Vision cost; needs CUDA VMM); for Gemma 4 the tower's blocks stay pinned and stream through a two-block device window. `--vision-offload on|off` is accepted as an alias for `overlay|resident`. `cpu` encodes on CPU threads from host FP32 weights, with no device Vision memory and `--vision-max-merged` capped at 256 unless given. Qwen3.8-Flash-Next and Qwen4 keep it resident or, with `overlay`, in pinned memory, each item's blocks streaming through a window that starts the first device's workspace, sized at startup for `--vision-max-merged`, and refuse `cpu` ([Qwen3.8-Flash-Next](https://iamwavecut.github.io/ninfer-all/docs/flash-memory.html#sequences-kv-and-the-context-cache)); DeepSeek-V4.1 keeps it resident or, with `overlay`, streams its blocks from pinned memory through a two-block device window, and refuses `cpu` ([DeepSeek-V4.1](https://iamwavecut.github.io/ninfer-all/docs/deepseek-v41.html#images)); Inkling 2, Mistral 5 Nano, Muse Glimmer and Hy4-Flash do the same ([Inkling 2](https://iamwavecut.github.io/ninfer-all/docs/inkling2.html), [Mistral 5 Nano](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html), [Muse Glimmer](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#images-and-video), [Hy4-Flash](https://iamwavecut.github.io/ninfer-all/docs/hy4-flash.html#images)).

#### `--vision-cpu`

**Default** off

`--vision` with `--vision-residency cpu`.

#### `--vision-max-merged`

`--vision-max-merged N` · **Default** 16384

Merged-token budget of one media item; larger media downscales at preprocessing. Gemma 4: the most soft tokens an image or video frame may take, rounded down to its budgets 70, 140, 280, 560, 1120 (an image takes 280, 70 with `detail: low` and this bound with `detail: high`; a video frame 70). DeepSeek-V4.1: the most prompt positions an image's span takes, at most the release's 1024 (a quarter with `detail: low`). Mistral 5 Nano: the most cells an image takes, at most 3025 and the context. Hy4-Flash: the most prompt positions an image takes, at most 5120.

#### `--vision-min-merged`

`--vision-min-merged N` · **Default** 0 (the model's own size)

Enlarge an image that takes fewer merged tokens to about `N`, aspect kept, before the Vision tower reads it ([small images](https://iamwavecut.github.io/ninfer-all/docs/media.html#small-images)). At most `--vision-max-merged`. Images at `detail: low` and videos keep their sizes. Gemma 4 takes the next of its budgets 70, 140, 280, 560, 1120.

#### `--vision-adaptive-video`

**Default** off

Opt-in native adaptive video geometry for Qwen4/Flash-Next; bounded by the Vision window, context and live media bytes.

### Graphs and device clocks

#### `--no-cuda-graph`

**Default** automatic

The engine tries CUDA Graphs. If graph installation runs out of device memory before a launch,
the affected shape runs eagerly. If a fixed graph family fails during startup, the engine can
release the unpublished instance and load it once more with graphs off. It reports this retry.
A failed launch never triggers eager replay.

Disable CUDA Graph decode. Gemma 4, Flint, DeepSeek-V4.1, Inkling 2, Mistral 5 Nano, Muse Glimmer and Hy4-Flash with every expert on the GPU then keep 256 MiB free for kernel loading instead of their 320 MiB graph reserve.

#### `--cuda-graph`

**Default** see `--no-cuda-graph`

Enable graphs and report graph allocation failures. This overrides `cuda-graph = false` in a configuration file. Qwen4-35B-A3B's experts split between the GPU and the host then also keep their per-layer staging, whatever the cache holds.

#### `--gpu-clock-floor`

`--gpu-clock-floor MHZ` · **Default** off

Hold the graphics clock of the model's GPUs at MHZ or more while requests run and for 2 s after the last one (NVML locked clocks; an idle card then returns to the driver's clocks and idle power), so the stages of a layer pipeline do not wait at idle clocks (four RTX 3060 under Windows idled at 210 MHz between stages; two RTX 4090 under Linux kept their boost clocks without it, and decode stayed within 0.6 %). Giving the clocks back resets the cards' locked clocks, including a lock set before the start; a killed process leaves them locked until `nvidia-smi -rgc`. Needs administrator rights on Windows and root on Linux (a container usually lacks them); without them the start reports it and keeps the driver's clocks.

#### `--wddm-evictable-budget`

**Default** off

Windows builds: budget the KV cache against dedicated memory less the weights and a 512 MiB desktop floor, committing the device arenas at startup; another process taking memory can then slow generation.

### Chat and reasoning

#### `--chat-template`

`--chat-template FILE` · **Default** artifact template

Use a local Jinja template. It must write the images and videos of a message in the order of the input.

#### `--no-thinking`

**Default** template default

Disable thinking.

#### `--thinking-budget`

`--thinking-budget N` · **Default** unset

Positive model-origin thinking-token cap; omitted means unlimited.

#### `--thinking-answer-reserve`

`--thinking-answer-reserve N` · **Default** `512`

Output tokens kept for the answer, with a thinking budget or without, at most a third of `--max-new`: thinking still open there closes as at a budget; `0` keeps none.

#### `--reasoning-loop`

`--reasoning-loop off|stop|conclude` · **Default** `off`

End the reply or close the thinking when it keeps repeating itself.

#### `--reasoning-effort`

`--reasoning-effort none|off|minimal|low|medium|high|xhigh|max` · **Default** template default

Pass an effort value to the selected template (`off` aliases `none`).

### Sampling

#### `--greedy`

**Default** off

Exact argmax decoding.

#### `--post-thinking`

**Default** off

Sample the answer with the post-thinking preset (temperature `0.2`) from the token after the reasoning block closes.

#### `--post-thinking-temperature`

`--post-thinking-temperature F`, `--post-thinking-top-p F`, `--post-thinking-top-k N` · **Default** preset

Post-thinking overrides; each implies `--post-thinking`.

#### `--post-thinking-sampler`

`--post-thinking-sampler temp=F,top_p=F,top_k=N[,min_p=F,presence=F,frequency=F]` · **Default** preset

The same overrides in one flag.

#### `--temperature`

`--temperature F` · **Default** registered model/mode default

Sampling temperature override.

#### `--top-p`

`--top-p F` · **Default** registered model/mode default

Nucleus-threshold override.

#### `--top-k`

`--top-k N` · **Default** registered model/mode default

Top-k-threshold override (`0..64`; zero selects the top-64 cap).

#### `--min-p`

`--min-p F` · **Default** registered model/mode default

Min-p-threshold override.

#### `--presence-penalty`

`--presence-penalty F` · **Default** registered model/mode default

Presence-penalty override.

#### `--frequency-penalty`

`--frequency-penalty F` · **Default** registered model/mode default (`0`)

Frequency-penalty override.

#### `--seed`

`--seed N` · **Default** `0`

Sampling seed.

#### `--gumbel-sampling`

**Default** off

Draw sampled tokens by Gumbel-max over keyed noise, and the drafts of MTP-style and DSpark drafters, of the DFlash2 drafters of Muse Glimmer, Inkling 2 and Qwen3.8-Flash-Next, of Neutrino-2's EAGLE-3 drafter and of the Gemma 4 31B's DSpark drafter as the drafter's own draws under that noise ([coupled draws](https://iamwavecut.github.io/ninfer-all/docs/drafting.html#speculative-decoding)); a seed gives other tokens than the default draw.

### Adapters

#### `--lora`

Available on Qwen3.5-core, Mistral 5, [Qwen4-35B-A3B, Agnes-3.1-Flash, Inkling 2 Mini, DeepSeek-V4.1-Flash 1214](https://iamwavecut.github.io/ninfer-all/docs/adapters.html#openuncensored-direction-adapters) and [Muse Glimmer](https://iamwavecut.github.io/ninfer-all/docs/adapters.html#lora-adapters-on-muse-glimmer).

`--lora FNAME[,...]`, `--lora-scaled FNAME:SCALE[,...]` · **Default** none

GGUF adapters that remove residual directions, at scale 1 or the given scale ([adapters and control vectors](https://iamwavecut.github.io/ninfer-all/docs/adapters.html#lora-adapters-and-control-vectors)).

#### `--lora-init-without-apply`

**Default** off

Load the adapters at scale 0.

#### `--control-vector`

`--control-vector FNAME[,...]`, `--control-vector-scaled FNAME:SCALE[,...]` · **Default** none

Llama.cpp control vectors added to the residual, at scale 1 or the given scale.

#### `--control-vector-layer-range`

`--control-vector-layer-range START END` · **Default** every layer a file names

Add only the control vectors of layers START to END.

### Diagnostics

#### `--log-colours`

`--log-colours on|off` · **Default** off

`on` gives every statistic of the stderr summary a stable colour, even when stderr is redirected.

#### `--log-level`

`--log-level trace|debug|info|warning|error|critical|off` · **Default** `info`

Stderr verbosity.

## Sampling defaults and precision

[Quality trades](https://iamwavecut.github.io/ninfer-all/docs/maintainer/quality-trade-experiments.html) measures what each precision option costs.

When a sampling flag is omitted, Engine selects the general-task preset for the loaded architecture
and rendered prompt mode:

| Model | Prompt mode | Temperature | Top-p | Top-k | Min-p | Presence penalty |
|---|---|---:|---:|---:|---:|---:|
| Qwen3.6-27B, Qwen3.8-27B and the artifacts built from it | thinking | `1.0` | `0.95` | `20` | `0` | `0` |
| Qwen3.6-27B, Qwen3.8-27B and the artifacts built from it | non-thinking | `0.7` | `0.80` | `20` | `0` | `1.5` |
| Qwen3.6-35B-A3B | thinking | `1.0` | `0.95` | `20` | `0` | `1.5` |
| Qwen3.6-35B-A3B | non-thinking | `0.7` | `0.80` | `20` | `0` | `1.5` |
| Qwen3.8-Flash-Next | thinking | `1.0` | `0.95` | `20` | `0` | `0` |
| Qwen3.8-Flash-Next | non-thinking | `0.7` | `0.80` | `20` | `0` | `1.5` |

Frequency penalty is `0` in every registered preset. Task-specific profiles such as Qwen's
precise-coding profile use explicit sampling overrides. `ninfer-serve` drops the presence penalty
for a request that offers tools ([HTTP serving](https://iamwavecut.github.io/ninfer-all/docs/server-options.html#server-options)).

Repeat `--stop-token-id`, `--stop`, or `--reasoning-stop` to add stop conditions. Use
`--raw-output` to expose the frontend's raw output stream and `--print-token-ids` to include
generated token IDs in diagnostics. Repeat `--bad-word TEXT` to ban text from the reply, reasoning
included, as vLLM's `bad_words` does: a reply that completes a banned string goes back to where the
string began and writes something else there. The CLI then starts the Engine with structured-output
masks ([banned words](https://iamwavecut.github.io/ninfer-all/docs/structured-output.html#banned-words)), and its report adds the rewinds, the tokens they
dropped and the delay they added when the reply rewound. Repeat `--banned-script NAME` to keep the
letters of a Unicode script (`Han`, `Hiragana`, `Katakana`, `Hangul`, `CJK` for all four and
Bopomofo) out of the reply, as a request's [`banned_scripts`](https://iamwavecut.github.io/ninfer-all/docs/structured-output.html#banned-scripts) does; it
also starts the Engine with structured-output masks.

Run `./build/apps/ninfer --help` for the exact option contract.

### Experimental MoE routing

`--experts-per-token N` sets the number of routed experts for each token at startup. It applies
to prompt processing and generation. Shared experts keep their usual gates. The sampling option
`--top-k` controls the choice of the next token separately.

For example, compare these runs with the default eight experts on Qwen4-35B-A3B.

```bash
./build/apps/ninfer model.ninfer --prompt "Explain recursion." --experts-per-token 16
./build/apps/ninfer model.ninfer --prompt "Explain recursion." --experts-per-token 16 --expert-token-alpha
```

The first run uses the model's usual weighting rule over the selected experts. On Qwen4 the
16 weights sum to one. The second run divides each of the 16 exponentials by the sum of the
largest eight. This keeps the original eight coefficients and adds the next eight. If you select
fewer experts than the model trained with, the denominator still uses the trained count.
`--expert-token-alpha` requires `--experts-per-token` on Qwen3.5/3.6 MoE, Qwen4 MoE or Flash-Next (including Edge0).
It cannot be combined with `--expert-route-bias`.

The range is 1 to 16, up to the number of routed experts in the bank. Supported models are
[Qwen3.5 and Qwen3.6 MoE](https://iamwavecut.github.io/ninfer-all/docs/maintainer/qwen3_5-model.html#sparse-moe), Qwen4-35B-A3B,
Qwen3.8-Flash-Next, Edge0, Gemma 4 MoE, Flint, Hy4-Flash, DeepSeek-V4.1-Flash, Inkling 2 and
Mistral 5 Nano.
Qwen models use the same setting for their MoE MTP block. Separate draft models keep their
own settings. Dense models reject the override.

Both options can change output quality. More routes increase expert work and can require more
workspace and transfers. Omit both options to use the artifact's settings. The artifact stays
unchanged.

### Route bias toward held experts

`--expert-route-bias B` trades exactness for decode speed when the routed experts live in host
memory or the artifact's files (`--expert-residency host|disk`). A decode or verification call
adds `B` to the routing score of each expert whose weights the GPU holds now (its expert cache,
or a lent prefill bank) before it picks a layer's experts, so a cached expert
whose score lies within `B` of an uncached one takes its place and the call copies fewer experts
across the bus or leaves fewer to the CPU. The chosen experts are weighted by their unbiased
scores. Prompt chunks route as the model was trained, so the prompt's keys and values stay exact.
Flash-Next, Qwen4-35B-A3B and Edge0 apply this bias to GGUF host or disk experts with staged
misses (`--expert-misses staged`, the default).

The idea is EMBER's "Lite" tier (rb 0.1 on DeepSeek-V4.1).

The score is the one each router weights its experts by, so a value means different things per
family: the softmax probability for Qwen3.5/3.6 MoE, Gemma 4, Qwen3.8-Flash-Next and Edge0 (a
layer's probabilities add up to one), the sigmoid for Flint, Inkling 2 and Mistral 5 Nano (each in `0..1`;
the selection bias of Inkling 2 and Nano added) and DeepSeek-V4.1's square root of softplus with its selection
bias. Output then depends on what the cache holds, which differs between runs, prompts and cache
sizes, so two runs of the same request can answer differently even with greedy sampling.
`ninfer-perplexity --expert-route-bias B` applies the bias to its scored chunks too, which
measures its cost on every token, prompt included.

Measured on an RTX 4080 (16 GB, 320 W) with a Ryzen 9 9950X and host experts
(`--expert-residency host`), greedy, 384 new tokens after a 28- to 70-token prompt, one run each;
perplexity over the first 40 KB of `eval/corpora/perplexity-1m/data/wikitext/00.txt` at the small
cache with the bias in every scored chunk. Flash-Next and Edge0 ran with `--no-ngram-table`.

| Model | Expert cache | `B` | Decode, tok/s | Expert hits | Perplexity |
|---|---|---:|---:|---:|---:|
| Inkling 2 Mini UD-IQ4_XS | 2,048 MiB | 0 | 64.4 | 76.5% | 6.4160 |
| | | 0.05 | 73.9 (+14.8%) | 82.8% | 6.4231 (+0.11%) |
| | | 0.1 | 80.9 (+25.6%) | 86.3% | 6.4645 (+0.76%) |
| | auto | 0 / 0.1 | 106.1 / 109.3 (+3.0%) | 98.3% / 99.1% | |
| Flint UD-Q4_K_XL | 3,072 MiB | 0 | 98.4 | 48.4% | 19.409 |
| | | 0.05 | 109.8 (+11.6%) | 60.7% | 19.377 (−0.16%) |
| | | 0.1 | 117.3 (+19.2%) | 66.4% | 19.866 (+2.36%) |
| | auto | 0 / 0.1 | 133.6 / 153.1 (+14.6%) | 80.8% / 88.8% | |
| Gemma 4 26B-A4B QAT Q4_0 | 2,048 MiB | 0 | 128.9 | 71.8% | 2,241 |
| | | 0.005 | 144.5 (+12.1%) | 78.5% | 2,013 (−10.2%) |
| | | 0.02 | 165.2 (+28.2%) | 85.4% | 2,390 (+6.6%) |
| | auto | 0 / 0.02 | 190.1 / 188.4 (−0.9%) | 99.7% / 99.8% | |
| Qwen3.6-35B-A3B (official) | 3,072 MiB | 0 | 123.5 | 75.2% | 6.1888 |
| | | 0.005 | 140.1 (+13.4%) | 83.2% | 6.2677 (+1.27%) |
| | | 0.02 | 159.4 (+29.1%) | 90.5% | 7.0630 (+14.1%) |
| | auto | 0 / 0.02 | 164.9 / 175.9 (+6.7%) | 94.9% / 98.2% | |
| Qwen3.8-Flash-Next UD-IQ2_XS | 4,096 MiB | 0 | 56.2 | 50.9% | 5.3039 |
| | | 0.005 | 64.7 (+15.1%) | 65.8% | 5.4792 (+3.3%) |
| | | 0.02 | 75.0 (+33.5%) | 79.9% | 10.713 (+102%) |
| | auto | 0 / 0.02 | 65.6 / 77.0 (+17.4%) | 67.8% / 84.8% | |
| Edge0-120B-q3k | 4,096 MiB | 0 | 56.7 | 60.0% | 9.4346 |
| | | 0.005 | 58.8 (+3.7%) | 71.0% | 9.4932 (+0.62%) |
| | | 0.02 | 64.6 (+13.9%) | 82.8% | 13.380 (+41.8%) |
| | auto | 0 / 0.02 | 59.5 / 64.8 (+8.9%) | 71.4% / 85.1% | |

The cost grows faster than the gain: past the smaller value of each row, the perplexity of
Qwen3.6-35B-A3B, Flash-Next and Edge0 rises by 14-102%, and Edge0 at 0.02 no longer started its
answer within the 384 tokens it answered in at 0. Gemma 4's instruction-tuned checkpoint scores
raw wikitext at a perplexity near 2,000, where a change of 10% in either direction says little
about its answers. DeepSeek-V4.1-Flash (its artifact is 224 GiB) was checked only by the router
test, which compares every family's biased routes with an FP64 oracle
(`ninfer_expert_route_bias_test`).

The option needs host or disk experts on one device: with `--tensor-parallel` each device would
route by its own cache, and Flash-Next's native host experts keep their cache's contents on the
host, where the router cannot read them. Flash-Next also refuses it with `--expert-misses mapped`.
