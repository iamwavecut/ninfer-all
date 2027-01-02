# Contributors

NInfer-all is maintained by [iamwavecut](https://github.com/iamwavecut). It grew from
[Neroued/ninfer](https://github.com/Neroued/ninfer) through the NInfer-3090 line that
[Don-Chad](https://github.com/Don-Chad/ninfer-3090) started and
[ashalliants/ninfer-3090](https://github.com/ashalliants/ninfer-3090) continued (v0.12.0 and the
multi-GPU pipeline stages, most of both by [Warlax](https://github.com/WarlaxZ)), and it carries
work from the forks and pull requests listed below. Ported commits keep their authors and name
their source commit, so `git log` is the complete record; this page keeps the credit visible.

## Pull requests merged into the NInfer-3090 line

| Contributor | Contribution | Pull request |
| --- | --- | --- |
| [airtonix](https://github.com/airtonix) | Linux and Docker build and release support | [#1](https://github.com/Don-Chad/ninfer-3090/pull/1) |
| [justinlime](https://github.com/justinlime) | NixOS build support | [#5](https://github.com/Don-Chad/ninfer-3090/pull/5) |
| [sry9681](https://github.com/sry9681) | Device-wide GPU-memory startup fix | [#6](https://github.com/Don-Chad/ninfer-3090/pull/6) |
| [ColeWheatley](https://github.com/ColeWheatley) | SM86 runtime/GDN fixes, ECC diagnostics, and GeForce-safe Docker support | [#7](https://github.com/Don-Chad/ninfer-3090/pull/7) |
| [iamwavecut](https://github.com/iamwavecut) | swscale destination-alignment JPEG safety fix | [#11](https://github.com/Don-Chad/ninfer-3090/pull/11) |
| [nasedkinpv](https://github.com/nasedkinpv) | Tool-call parser crash fix | [#12](https://github.com/Don-Chad/ninfer-3090/pull/12) |
| [wmehanna](https://github.com/wmehanna) | In-place system-turn rendering for Claude Code prefix reuse | [#13](https://github.com/Don-Chad/ninfer-3090/pull/13) |
| [mgscreativa](https://github.com/mgscreativa) | Thinking-budget boundary fix; premature KV-loan race diagnosis and gate fix behind a vision `std::bad_alloc`; the lost wakeup that hung Flash-Next's long prefills with host experts; the `mxfp8` format and Inkling 2's converter storing its exact BF16 expert banks in it; the README's models by family; the GPU telemetry moved out of a link cycle, and calibration that holds at a lowered power limit | [#156](https://github.com/ashalliants/ninfer-3090/pull/156), [#138](https://github.com/ashalliants/ninfer-3090/pull/138) (kept in [#145](https://github.com/ashalliants/ninfer-3090/pull/145)), [#243](https://github.com/iamwavecut/ninfer-all/pull/243), [#476](https://github.com/iamwavecut/ninfer-all/pull/476), [#377](https://github.com/iamwavecut/ninfer-all/pull/377), [#1803](https://github.com/iamwavecut/ninfer-all/pull/1803), [#1810](https://github.com/iamwavecut/ninfer-all/pull/1810) |
| [liqlos](https://github.com/liqlos) (Aleksei Bukhalov) | GGUF matrix products that store BF16 after the stream-K reduction, Q4_K and Q6_K vector loads shared across lanes, and Q4_K matrix tiles staged through `cp.async` for dense layers and routed experts | [#127](https://github.com/iamwavecut/ninfer-all/pull/127), [#134](https://github.com/iamwavecut/ninfer-all/pull/134), [#257](https://github.com/iamwavecut/ninfer-all/pull/257) |
| [eruca](https://github.com/eruca) | A second window of hits for a document asked about every round, and the Host-tier workloads that showed fewer conversations cached with 4 GiB than with 2 GiB | [#256](https://github.com/iamwavecut/ninfer-all/pull/256) |
| [dzaurov](https://github.com/dzaurov) | Default device snapshot slots that give way to the KV capacity, `output_config.effort` beside disabled Thinking in the Messages API, the n-gram writer interop test's skip without its Python modules, and the RTX 5080 field report | [#283](https://github.com/iamwavecut/ninfer-all/pull/283), [#284](https://github.com/iamwavecut/ninfer-all/pull/284), [#285](https://github.com/iamwavecut/ninfer-all/pull/285) |
| [CommanderTurtle](https://github.com/CommanderTurtle) | System One `box` questions: normalized bounding boxes read as four coordinate distributions, and images kept through the digits of a long label; Q8_0 n-gram tables kept as stored, the FP16 KV cache, and zstd-compressed System One requests | [#362](https://github.com/iamwavecut/ninfer-all/pull/362), [#372](https://github.com/iamwavecut/ninfer-all/pull/372), [#652](https://github.com/iamwavecut/ninfer-all/pull/652) |
| [fakezeta](https://github.com/fakezeta) | Qwen3.8-27B GGUFs with a condensed vocabulary: token tables and output heads padded to whole 128-row tiles, and the tokenizer, configuration ids and proposal ranking moved to the condensed ids | [#359](https://github.com/iamwavecut/ninfer-all/pull/359) |
| [lededev](https://github.com/lededev) | The `sm_89` FP8 fast prompt kernel with a shared split-merge route, and the HTTP graceful stop (`POST /shutdown` behind `--admin-token`); the `sm_89` FP8 prefill route of the dense projections, Qwen4-35B-A3B's routed FP8 experts on E4M3 tensor cores, and their host and disk placement | [#333](https://github.com/iamwavecut/ninfer-all/pull/333), [#414](https://github.com/iamwavecut/ninfer-all/pull/414), [#808](https://github.com/iamwavecut/ninfer-all/pull/808), [#827](https://github.com/iamwavecut/ninfer-all/pull/827), [#830](https://github.com/iamwavecut/ninfer-all/pull/830) |
| [cedrik-fuoco](https://github.com/cedrik-fuoco) | The CUDA Graph reserve of Gemma 4, Flint, DeepSeek-V4.1 and Inkling 2 charged only where the graphs run, and the Inkling 2 Mini field report on an 8 GB RTX 3070 Ti under Windows 11 | [#467](https://github.com/iamwavecut/ninfer-all/pull/467) |
| [hksdpc255](https://github.com/hksdpc255) | The built-in device profiles and the tensor-parallel stage runtime compiled by Clang with libstdc++, and LLD links of builds of several architectures; static CUDA runtime and cuBLAS links; Mistral 5's model types compiled by Clang | [#474](https://github.com/iamwavecut/ninfer-all/pull/474), [#481](https://github.com/iamwavecut/ninfer-all/pull/481), [#589](https://github.com/iamwavecut/ninfer-all/pull/589), [#475](https://github.com/iamwavecut/ninfer-all/pull/475), [#1276](https://github.com/iamwavecut/ninfer-all/pull/1276) |
| [volkermauel](https://github.com/volkermauel) (Volker Mauel) | Inkling 2's int8 and rk8v4 key and value plane stores in one launch, and its key and value taps in one batch; quantized key and value planes for Inkling 2's full-attention visits and their shared page pool | [#473](https://github.com/iamwavecut/ninfer-all/pull/473), [#393](https://github.com/iamwavecut/ninfer-all/pull/393), [#487](https://github.com/iamwavecut/ninfer-all/pull/487) |
| [hshamilt](https://github.com/hshamilt) (Howard S. Hamilton) | Flash-Next and Edge0 host experts read by kernels at the pinned block's device address under WDDM, which ended their startup fault on Windows | [#478](https://github.com/iamwavecut/ninfer-all/pull/478) |
| [Lanzyu369](https://github.com/Lanzyu369) (Lanz Yu) | Qwen3.8-Flash-Next's and Qwen4's Vision tower kept in pinned host memory and streamed a block at a time through a device window (`--vision-residency overlay`) | [#642](https://github.com/iamwavecut/ninfer-all/pull/642) |
| [timothystewart6](https://github.com/timothystewart6) (Timothy Stewart) | Serving with no waiting requests (`--max-pending-requests 0`), for a router in front of several servers | [#689](https://github.com/iamwavecut/ninfer-all/pull/689) |
| [spk-c](https://github.com/spk-c) | Ada Tensor Core and GGUF MMQ paths and page-selective staging for streamed sparse attention; the [refused resets](https://github.com/spk-c/ninfer-all-rtx4090/issues/131) of a sequence's state under Windows | [#679](https://github.com/iamwavecut/ninfer-all/pull/679), [#728](https://github.com/iamwavecut/ninfer-all/pull/728), [#1862](https://github.com/iamwavecut/ninfer-all/pull/1862) |
| [danielwsky](https://github.com/danielwsky) | Several long-context sequences of the Qwen4 family on one card: snapshots in pinned host memory, one streamed key and value pool a layer a shared context store and compact pooled index keys | [#849](https://github.com/iamwavecut/ninfer-all/pull/849), [#850](https://github.com/iamwavecut/ninfer-all/pull/850), [#851](https://github.com/iamwavecut/ninfer-all/pull/851), [#944](https://github.com/iamwavecut/ninfer-all/pull/944) |
| [hermes-pimentel](https://github.com/hermes-pimentel) | The HTTP 500 after an aborted prefill under MTP | [#4](https://github.com/iamwavecut/ninfer-all/pull/4) |
| [wongkiller](https://github.com/wongkiller) | The row pitch of structured drafts across speculative widths | [#5](https://github.com/iamwavecut/ninfer-all/pull/5) |
| [witherhoard99](https://github.com/witherhoard99) | The token embedding in host memory (`--embedding-residency host`) | [#155](https://github.com/iamwavecut/ninfer-all/pull/155) |
| [spawn-guy](https://github.com/spawn-guy) | The Windows installer script | [#182](https://github.com/iamwavecut/ninfer-all/pull/182) |
| [bonald](https://github.com/bonald) | Context snapshots without the per-turn copy to host memory in five families, and Inkling 2's early reasoning close | [#405](https://github.com/iamwavecut/ninfer-all/pull/405) |
| [mr-september](https://github.com/mr-september) | Vector-role tensors of any GGUF block type in conversion | [#423](https://github.com/iamwavecut/ninfer-all/pull/423) |
| [Huascar321](https://github.com/Huascar321) | Constrained requests that keep their own messages (`--no-structured-output-instruction`) | [#439](https://github.com/iamwavecut/ninfer-all/pull/439) |
| [CopperMine-bg](https://github.com/CopperMine-bg) | The measured Q8_0 conversion of Qwen3.8-Flash-Next with Vision; a disk KV tier whose files stay whole while images leave memory, and its read-only mode (`--no-disk-kv-write`); Mistral 5 over two GPUs as pipeline stages | [#617](https://github.com/iamwavecut/ninfer-all/pull/617), [#1508](https://github.com/iamwavecut/ninfer-all/pull/1508), [#1461](https://github.com/iamwavecut/ninfer-all/pull/1461) |
| [ltlly](https://github.com/ltlly) | The Vision token limit and preprocessing threads applied to Flash-Next and Qwen4 | [#708](https://github.com/iamwavecut/ninfer-all/pull/708) |
| [deepinsideDrury](https://github.com/deepinsideDrury) | BF16 products that run without cuBLAS when its handle cannot be created | [#742](https://github.com/iamwavecut/ninfer-all/pull/742) |
| [Howerlock](https://github.com/Howerlock) | Streamed sparse-attention KV on two tensor-parallel GPUs, adaptive video geometry and the Vision embedding cache; temporal attention groups of a video divided over the GPUs | [#698](https://github.com/iamwavecut/ninfer-all/pull/698), [#730](https://github.com/iamwavecut/ninfer-all/pull/730), [#789](https://github.com/iamwavecut/ninfer-all/pull/789), [#811](https://github.com/iamwavecut/ninfer-all/pull/811) |
| [JohnMikron](https://github.com/JohnMikron) | Windows builds against a standard vcpkg zlib, Hub paths with native separators, and tests that hold on Windows and cards before Blackwell. Block scheduling for Dexter INT8 products on the RTX 3060. PTQ1_0 vector kernels on the RTX 3060 and single-pass matrix tile loading. Single-warp and cooperative vector kernels of the Q4_0, Q4_1, Q5_0, Q5_1, Q5_K and Q8_0 blocks below `sm_90`, with their RTX 3060 calibration, and matrix tiles of the Q6_K, Q2_K, Q3_K, IQ1 and IQ2 blocks without shared-memory bank conflicts. Attention kernels of the FP8, K8V4 and NVFP4 caches: 64-row prompt blocks and decode tiles that share one buffer. Two blocks an SM for sparse attention over a BF16 cache. Shared memory rows as wide as a head in Vision attention. Shared memory layout, four-warp blocks and asynchronous staging for chunked GDN prefill. Register-based triangular solve, warp-local snapshots and shared memory layouts for two-stage GDN prefill. Register compaction for split top-512 selection in the QSA indexer. Q4 scale layout and pipeline depth and Q5 unpacking for sparse MoE prefill, and blocks by token for its decode where L2 is small. Q4 SwiGLU prompts decoded in whole vectors, and hyper-connection blocks of twice the rows for Q8_0 matrices | [#777](https://github.com/iamwavecut/ninfer-all/pull/777), [#793](https://github.com/iamwavecut/ninfer-all/pull/793), [#795](https://github.com/iamwavecut/ninfer-all/pull/795), [#797](https://github.com/iamwavecut/ninfer-all/pull/797), [#807](https://github.com/iamwavecut/ninfer-all/pull/807), [#935](https://github.com/iamwavecut/ninfer-all/pull/935), [#1067](https://github.com/iamwavecut/ninfer-all/pull/1067), [#1079](https://github.com/iamwavecut/ninfer-all/pull/1079), [#881](https://github.com/iamwavecut/ninfer-all/pull/881), [#1022](https://github.com/iamwavecut/ninfer-all/pull/1022), [#1025](https://github.com/iamwavecut/ninfer-all/pull/1025), [#1187](https://github.com/iamwavecut/ninfer-all/pull/1187), [#1227](https://github.com/iamwavecut/ninfer-all/pull/1227), [#1245](https://github.com/iamwavecut/ninfer-all/pull/1245), [#1275](https://github.com/iamwavecut/ninfer-all/pull/1275), [#1446](https://github.com/iamwavecut/ninfer-all/pull/1446), [#1447](https://github.com/iamwavecut/ninfer-all/pull/1447), [#1460](https://github.com/iamwavecut/ninfer-all/pull/1460), [#1495](https://github.com/iamwavecut/ninfer-all/pull/1495), [#1511](https://github.com/iamwavecut/ninfer-all/pull/1511), [#1514](https://github.com/iamwavecut/ninfer-all/pull/1514), [#1561](https://github.com/iamwavecut/ninfer-all/pull/1561), [#1598](https://github.com/iamwavecut/ninfer-all/pull/1598), [#1613](https://github.com/iamwavecut/ninfer-all/pull/1613), [#1623](https://github.com/iamwavecut/ninfer-all/pull/1623), [#1638](https://github.com/iamwavecut/ninfer-all/pull/1638), [#1834](https://github.com/iamwavecut/ninfer-all/pull/1834), [#1640](https://github.com/iamwavecut/ninfer-all/pull/1640), [#1851](https://github.com/iamwavecut/ninfer-all/pull/1851) |
| [FutoTan](https://github.com/FutoTan) | DeepSeek-V4.1's fused vector SwiGLU, local expert-route sort and unrolled Sinkhorn step, its decode exchange through mapped host memory, grouped Q5_K attention outputs and calibrated single-warp Q8_0 projections; DeepSeek-V4.1's experts held off the first device and preloaded, and one staged input for the peers without direct access | [#792](https://github.com/iamwavecut/ninfer-all/pull/792), [#816](https://github.com/iamwavecut/ninfer-all/pull/816), [#861](https://github.com/iamwavecut/ninfer-all/pull/861), [#926](https://github.com/iamwavecut/ninfer-all/pull/926), [#899](https://github.com/iamwavecut/ninfer-all/pull/899), [#908](https://github.com/iamwavecut/ninfer-all/pull/908) |
| [Flo5k5](https://github.com/Flo5k5) | Strict tool calls that end open thinking | [#860](https://github.com/iamwavecut/ninfer-all/pull/860) |
| [TVHACKS](https://github.com/TVHACKS) | Shared parsing of artifact directories, device weight read-ahead and parallel pinning of host buffers; vocabulary tables reused across model loads | [#929](https://github.com/iamwavecut/ninfer-all/pull/929), [#930](https://github.com/iamwavecut/ninfer-all/pull/930), [#942](https://github.com/iamwavecut/ninfer-all/pull/942), [#943](https://github.com/iamwavecut/ninfer-all/pull/943) |
| [sociolog](https://github.com/sociolog) (Mile Vukajlovic) | Prompt scoring on `/v1/completions` in every family (`--prompt-logprobs`), LoRA adapters of Mistral 5 that remove up to four directions a site, elastic expert caches and the CPU share of misses on every device under `--tensor-parallel`, and Nano's experts stored by column | [#1047](https://github.com/iamwavecut/ninfer-all/pull/1047), [#1115](https://github.com/iamwavecut/ninfer-all/pull/1115), [#1131](https://github.com/iamwavecut/ninfer-all/pull/1131), [#1210](https://github.com/iamwavecut/ninfer-all/pull/1210), [#1213](https://github.com/iamwavecut/ninfer-all/pull/1213), [#1263](https://github.com/iamwavecut/ninfer-all/pull/1263) |
| [gdevenyi](https://github.com/gdevenyi) (Gabriel A. Devenyi) | Several long contexts of Mistral 5 that share the room for their attention rows, the AnyJev adapter (`POST /v1/decide`, `GET /v1/stats`), and tool calls of Mistral 5 and Inkling 2 whose strings hold raw control characters | [#1006](https://github.com/iamwavecut/ninfer-all/pull/1006), [#1129](https://github.com/iamwavecut/ninfer-all/pull/1129), [#1831](https://github.com/iamwavecut/ninfer-all/pull/1831) |
| [zicochaos](https://github.com/zicochaos) | Reasoning metadata accepted in a lenient Responses history, and Mistral 5's pooled KV rows backed before the prompt kernels load | [#1061](https://github.com/iamwavecut/ninfer-all/pull/1061), [#1090](https://github.com/iamwavecut/ninfer-all/pull/1090) |
| [griponpro](https://github.com/griponpro) | The Qwen4 field report on an RTX 3090 Ti, and a clean Windows build of the test bundle | [#1077](https://github.com/iamwavecut/ninfer-all/pull/1077), [#1185](https://github.com/iamwavecut/ninfer-all/pull/1185) |
| [KuehhornIT](https://github.com/KuehhornIT) | NVFP4 conversion of Muse Glimmer from BF16 checkpoints | [#1197](https://github.com/iamwavecut/ninfer-all/pull/1197) |
| [nevermore131315](https://github.com/nevermore131315) (Nevermore Team I, C, G) | Every expert's routes counted in a file that a viewer maps (`--expert-map`), and exact cache tables on the GPU after the expert cache gives memory back; the second-continuation case and measurements of conversation branches; other replies that go on while a long prompt is read (`--interleave-prompts`) in Mistral 5, Gemma 4, Flint, Inkling 2 and Hy4-Flash | [#1621](https://github.com/iamwavecut/ninfer-all/pull/1621), [#1671](https://github.com/iamwavecut/ninfer-all/pull/1671), [#1521](https://github.com/iamwavecut/ninfer-all/issues/1521) |
| [xiaojiu131619-max](https://github.com/xiaojiu131619-max) | Kernels for ternary TQ1_G matrices | [#1666](https://github.com/iamwavecut/ninfer-all/pull/1666) |
| [IronicDeGawd](https://github.com/IronicDeGawd) | Image encoding with the Hy4.1-Flash vision tower | [#1694](https://github.com/iamwavecut/ninfer-all/pull/1694) |
| [wpsadmns](https://github.com/wpsadmns) | Muse Glimmer's DFlash2 trees over every unsealed KV format, NVFP4 tiles for calls of 16 tokens, and the idea of copies that JSON escapes change | [#1855](https://github.com/iamwavecut/ninfer-all/pull/1855) |

## Work carried from other forks

| Source | Contribution |
| --- | --- |
| [TertiumOrganum1/ninfer-3090](https://github.com/TertiumOrganum1/ninfer-3090) | the `rk4v4-e8` KV cache, the 128x64 int8 tile for ternary prefill, tool-call recovery, shared-capture surplus handling, `sm_120a` on the `mma.sync` path |
| [UDPSendToFailed/ninfer-4090](https://github.com/UDPSendToFailed/ninfer-4090) (UDPSendToFailed, Daniel Parker, Matt Anderson, keylimesoda, Sergiusz Michalik) | the E8-lattice KV codecs and `rk2v4-e8`, the whole-program CUDA build, shared-memory scale reads in INT8 attention, keys past 262,144 and four times the native window with YaRN, SFU sigmoid/SiLU/softplus, `TCP_NODELAY`, the WDDM evictable budget and DirectStorage restores on Windows, MTP windows up to 15, `/metrics`, `/slots` and `/props`, the compiled-in WebUI, split compilation |
| [IMGillusion/ninfer-disk-kv](https://github.com/IMGillusion/ninfer-disk-kv) | the disk KV tier and `--context-cache-policy rolling` |
| [kido5217/frinfer](https://github.com/kido5217/frinfer) (Fedor Suchkov) | token log probabilities on Chat Completions and Responses |
| [MirkoCovizzi/ninfer-rtx5090-mobile](https://github.com/MirkoCovizzi/ninfer-rtx5090-mobile) | adaptive MTP |
| [Wallawalla47/ninfer-custom](https://github.com/Wallawalla47/ninfer-custom) and its successor [Infernix](https://github.com/wallawalla47/infernix) (Ian Ranson, Duncan Betts, Fedor Suchkov) | the fast INT8 and NVFP4 prompt-attention kernels, the hybrid prefix cache, n-gram copy drafting (with remesis), recency eviction, Device KV lease growth, the Host cache budget, automatic long anchors, `--assistant-prefill`, grouped `--help`, levelled logs, programmatic dependent launches, split-KV attention for short prefill steps, ModelOpt and Quasar NVFP4/FP8 conversion, a native Windows build, the reasoning-loop guard, FP32 head logits, the lossless `bf16p` KV form |
| [gzenz/ninfer](https://github.com/gzenz/ninfer) (Gideon Zenz, David Oelfke) | thorough admission search, value-aware demotion, concurrent prefill, worker out-of-memory recovery, the MTP attention window, post-thinking sampling, `GET /stats` and the `tools/monitor` dashboard, request-log rotation, derived session keys, CPU Vision, RoPE position interpolation, branch anchors, PackGQA |
| [tmark00/ninfer](https://github.com/tmark00/ninfer) | table-decoded E8 roots, the SM-count RMSNorm cutoff, the WebUI MCP proxy |
| [A. Ugryumov](https://github.com/quardex) (quardex/ninfer-all) | the Turing (`sm_75`) build: its MMA forms, BF16-cache attention on FP16 tensor cores, every KV coding in 64 KiB of shared memory, the Turing path of the Q8 K-split contraction and the TITAN RTX profile; the GPU clock floor (`--gpu-clock-floor`) and Flash-Next past its native window with YaRN; a pipeline stage's next pass ordered behind the copy of its stack, and the Windows and TCC tests ([#66](https://github.com/iamwavecut/ninfer-all/pull/66), [#67](https://github.com/iamwavecut/ninfer-all/pull/67), [#68](https://github.com/iamwavecut/ninfer-all/pull/68), [#69](https://github.com/iamwavecut/ninfer-all/pull/69), [#122](https://github.com/iamwavecut/ninfer-all/pull/122)) |
| [2-com-org/ninfer-qwen](https://github.com/2-com-org/ninfer-qwen) (Micky Zhang) | host-side time to first token: the n-gram index on zero pages and built beside the prefill, NFC normalization only between NFC boundaries, Jinja `strip` over the trimmed characters, word-wide prefix shortlist digests, the small-T attention modules loaded at Program startup |
| [Dylan997S/ninfer-dspine-rtx5090](https://github.com/Dylan997S/ninfer-dspine-rtx5090) | DSpine on the Qwen3.5 core: the split of its code bridge into Ops and the table form of its refinement, adapted to this tree |
| pelebel, natpate | openable server URLs and CORS preflight echoes |
| Matt Anderson | wide Q5 split tiles and an idle Engine that fails only the request it cannot place |
| hyz615, lededev, NikolaFC | schema assertions in constrained decoding; the disk tier persisted on an orderly stop and MSVC-safe test builtins ([#8](https://github.com/iamwavecut/ninfer-all/pull/8), [#9](https://github.com/iamwavecut/ninfer-all/pull/9)); Q8_0 `ssm_alpha`/`ssm_beta` in GGUF conversion ([#16](https://github.com/iamwavecut/ninfer-all/pull/16)) |
| [b1231227](https://github.com/b1231227) | a BF16 output head in the dense GGUF recipe, and the native re-quantisation of a GGUF that exposed `ssm_out`'s stored column order ([#185](https://github.com/iamwavecut/ninfer-all/pull/185)) |
| [13thblade/ninfer-all-nvfp4](https://github.com/13thblade/ninfer-all-nvfp4) (13thblade) | NVFP4 weights on GPUs without FP4 tensor cores: the wide W4A16 kernels and the W4A8 int8 routes (`--nvfp4-w4a8-int`, `--nvfp4-w4a16`) with their tensor-parallel shares ([#200](https://github.com/iamwavecut/ninfer-all/pull/200)), and the integer E2M1/E4M3 expansions of the NVFP4 and FP8 KV caches |
| [ashalliants/ninfer-3090](https://github.com/ashalliants/ninfer-3090) (AshAlliants) | the prefill stall budget (`--prefill-stall-budget-ms`); Inkling 2's BF16 expert banks held exactly as MXFP8 ([ashalliants/ninfer-3090#584](https://github.com/ashalliants/ninfer-3090/pull/584)); pictures with the colors that Pillow reads, and the input buffer that every decoded image left behind ([ashalliants/ninfer-3090#916](https://github.com/ashalliants/ninfer-3090/pull/916)) |
| [ahostbr](https://github.com/ahostbr) | the DeepSeek-V4.1 prefill proposals behind the decoder blocks' prompt tail, the IQ1_M matrix route of routed experts and the Engram rows read once and ahead ([#238](https://github.com/iamwavecut/ninfer-all/issues/238), [#239](https://github.com/iamwavecut/ninfer-all/issues/239), [#240](https://github.com/iamwavecut/ninfer-all/issues/240)) |
| [uos1231234](https://github.com/uos1231234) | the Inkling 2 Mini field report on two Tesla T10s without peer access, with its retrieval benchmark runner ([#436](https://github.com/iamwavecut/ninfer-all/issues/436)); the grouped BF16 GEMV's product selection without a stack frame ([#565](https://github.com/iamwavecut/ninfer-all/issues/565)) |
| [drowssaP](https://github.com/drowssaP) | the full-pool reproduction for the Qwen4 shared KV restore fix ([#1533](https://github.com/iamwavecut/ninfer-all/issues/1533), [#1573](https://github.com/iamwavecut/ninfer-all/pull/1573)); the Qwen4 request that never ended after a failed admission, with a fixture that shows it ([#1769](https://github.com/iamwavecut/ninfer-all/issues/1769)) |
| [kiennl](https://github.com/kiennl) | the [two-GPU Windows tests](https://github.com/iamwavecut/ninfer-all/issues/968) that helped identify the shared limit on pinned host memory and [confirmed the fix](https://github.com/iamwavecut/ninfer-all/issues/968#issuecomment-7957772064) |
| [Mecki77](https://huggingface.co/Mecki77) | the Windows measurements of [Qwen4 Q3_K on two different GPUs](https://huggingface.co/WaveCut/Qwen4-35B-A3B-GSQ-RCO-Q3_K-NInfer-all/discussions/1) and [Ternary Bonsai 2.5 on an RTX 5070 Ti](https://huggingface.co/WaveCut/Ternary-Bonsai-2.5-27B-PQ2_0-NInfer-all/discussions/2) |
| [alex0esc](https://github.com/alex0esc) | the long-response slowdown with strict tools and the comparison by tool count ([#1523](https://github.com/iamwavecut/ninfer-all/issues/1523)) |
| [theAdamColton](https://github.com/theAdamColton) | the Mistral 5 Nano host expert stall under concurrent prompts and the proposed wait between pieces ([#1564](https://github.com/iamwavecut/ninfer-all/issues/1564)) |
| [bhaal2](https://github.com/bhaal2) | the Qwen4 STQ stall report and RTX 2080 Ti configuration ([#1564](https://github.com/iamwavecut/ninfer-all/issues/1564#issuecomment-8158619267)) |
| [ZanePoe](https://github.com/ZanePoe) | the first-use allocation during CUDA Graph capture with Mistral 5 Nano STQ on Turing ([#1587](https://github.com/iamwavecut/ninfer-all/issues/1587)); the request for Agnes-3.1-Flash ([#1804](https://github.com/iamwavecut/ninfer-all/issues/1804)) |
| [slackerman94](https://github.com/slackerman94) | the Windows router that loaded a model with experts in RAM only once ([#1722](https://github.com/iamwavecut/ninfer-all/issues/1722)) |
| [kakakolaka](https://github.com/kakakolaka) | the Desktop installation that failed on the combined Windows archive ([#1774](https://github.com/iamwavecut/ninfer-all/issues/1774)) |
| [wpsadmns](https://github.com/wpsadmns) | the gain of DFlash2's selector codebooks in GPU memory, measured behind a variable ([#1837](https://github.com/iamwavecut/ninfer-all/pull/1837)), which every family now takes by itself |
| [rodolphebertrand](https://github.com/rodolphebertrand) | the case for one Qwen4 context store over two GPUs ([#1801](https://github.com/iamwavecut/ninfer-all/issues/1801)) |
| [skemp117](https://github.com/skemp117) | the count of broken tool calls from agents that never send `strict`, behind `--strict-tools` ([#1284](https://github.com/iamwavecut/ninfer-all/issues/1284)) |
| [plox9948](https://github.com/plox9948) | the [Basalt report](https://github.com/jesdga95/basalt/issues/5685) on draft prices that grow without end, which led to the same fault in the adaptive MTP planner here |
| [anttttti](https://github.com/anttttti) | the [Basalt report](https://github.com/jesdga95/basalt/issues/5704) on parity tests that a NaN passes, which led to 60 test files here |
| [老特](https://lcz.me/topic/4061) | Mistral 5 Nano on an RTX 4090 D with 48 GB, beside an RTX 5070 Ti and an RX 7900 XTX, with prompts of up to 512K tokens |
| [lupodevelop](https://github.com/lupodevelop) | the [capy-flash worker startup failure](https://github.com/ValerioDolci/capy-flash/pull/189) that prompted the check for partially started thread pools here |
| [ppgsew](https://github.com/ppgsew) | the Mistral 5 Nano STQ 3-bit field report on an RTX 4090 with DDR4 ([#1574](https://github.com/iamwavecut/ninfer-all/issues/1574)) |
| [KGoldenboy](https://github.com/KGoldenboy) | Neutrino-2 with Vision and DSpark on a GTX 1080 under Linux and the [stock 180 W calibration](https://github.com/iamwavecut/ninfer-all/issues/1552#issuecomment-8178817476) ([#1552](https://github.com/iamwavecut/ninfer-all/issues/1552)) |
| [acon96](https://github.com/acon96) | the memory breakdown and measurements for Mistral 5 Flash on two RTX 3090s ([#1221](https://github.com/iamwavecut/ninfer-all/issues/1221)) |
| [Vidub2001](https://github.com/Vidub2001) | Qwen4 throughput and draft acceptance across restarts and tensor splits on two RTX 5060 Ti cards ([#829](https://github.com/iamwavecut/ninfer-all/issues/829), [#1246](https://github.com/iamwavecut/ninfer-all/issues/1246)) |
| [coddoge](https://github.com/coddoge) | the finding that unbuffered reads of a model on a Windows share skip the server's cache, behind `--model-io` ([#1512](https://github.com/iamwavecut/ninfer-all/issues/1512)) |
| [Yinghai75](https://github.com/Yinghai75) | the request for sealed KV in the shared page pool, and its measurements on an RTX 3080 20 GB under Windows ([#1700](https://github.com/iamwavecut/ninfer-all/issues/1700)) |
| [CommanderTurtle/decisive-ninfer](https://github.com/CommanderTurtle/decisive-ninfer) (CommanderTurtle) | the first `/v1/decision` and `/v1/systemone` adapters for NInfer, proposed upstream as [Neroued/ninfer#387](https://github.com/Neroued/ninfer/pull/387), which inspired the typed decisions here |
| [Aymendje/glimmer1.5-4090-engine](https://github.com/Aymendje/glimmer1.5-4090-engine) (Aymendje) | the [weight reads that leave the L2 cache first](https://github.com/Aymendje/glimmer1.5-4090-engine/commit/f2cacf1e), built here for NVFP4 products of two or more columns |
| [LuckyKo/ninfer-all](https://github.com/LuckyKo/ninfer-all) (LuckyKo) | prompt chunks that overlap the pipeline stages, adapted to every family with stages, to any number of cards and to drafters and images; page-locked staging of session saves and the restore into a full pool |
| [dictatenimrod-bot/ninferno](https://github.com/dictatenimrod-bot/ninferno) (nimrod) | the Tesla V100's decode attention over `int8`, `rk8v4` and `rk4v4` keys and values, decoded without branches and with less code in flight |
| [Brontir/NInferno](https://github.com/Brontir/NInferno/pull/2659) by [Brontir](https://github.com/Brontir) | The idea of drafting the text that a JSON schema dictates ([#1850](https://github.com/iamwavecut/ninfer-all/pull/1850)) |
| [Brontir/NInferno](https://github.com/Brontir/NInferno/pull/2667) by [Brontir](https://github.com/Brontir) | The idea of one class for a choice between characters in grammars ([#1860](https://github.com/iamwavecut/ninfer-all/pull/1860)) |

## Pull requests to Neroued/ninfer ported here

| PR | Contribution | Author |
| --- | --- | --- |
| #54 | the exception that terminates the process is named | Aleksandr Iakimov |
| #97, #297 | incremental native compilation in container builds; layout state survives an overflow | Duncan Betts |
| #162, #163 | llama.cpp model metadata on `/v1/models`; timings during prompt progress | Héctor Ramón Jiménez |
| #197 | `ignore_eos` documented and pinned in the schema test | Thireus |
| #199, #221, #264, #268, #273, #286-#290 | sparse-MoE Q4 quads, MTP topology classes, the NVFP4 SwiGLU tail tile, the gated small-T attention epilogue, NVFP4 expert banks and the `qwen3_6_35b_a3b_nvfp4` recipe | Mykhailo Dementii |
| #282 | GGUF as a conversion source | giveen |
| #284 | the `qwen3_8_27b_q6` recipe | bingchengcc |
| #294 | structured output through xgrammar | Andrey Shvartsman |
| #295 | `reasoning.summary` and encrypted reasoning content | Mac |
| #299 | a repeated tool-call parameter keeps its last value | adubkov |
| #300 | the agent-harness XML tool-call forms | pkochubey, Ian Ranson |
| #304, #305, #307 | the speed-of-light estimator, fused attention RMSNorm with NVFP4 quantization, single-pass target log probabilities | Duncan Betts |
| #309 | quoted reasoning closes and tool-call markers | Fedor Suchkov |
| #311 | pipelined Q4/Q5 groups for the attention input | MOVIBALE |
| #316 | Copilot tool shapes and longer tool names | Damian Sromek |

Upstream `master` changes ported here keep their authors: the unified Linear templates, the
two-stage GDN prefill, parallel query tiles, MX FP8 MMA and Minnnn's column-band routing.

## Models and references

- The Ternary Bonsai 2 27B artifact combines PrismML's ternary weights, ProCreations' MTP head and
  DFlash2 adapter, and Qwen's checkpoint, all Apache-2.0.
- The Qwen3.8-Flash-Next artifacts import ISTA-DASLab's GSQ-RCO GGUF releases and Unsloth's MTP
  block, under the Qwen Community License 1.0 of the model.
- Qwen3.8-Flash-Next support was designed against the transformers, vLLM and llama.cpp
  implementations of the model and [Strata](https://github.com/Niko1221/Strata) (MIT, copyright
  2026 Niko1221 and contributors), whose transcription served as a reference for the n-gram
  hash, the expert cache and its measured pitfalls, and whose CPU-computed expert misses led to
  the CPU share. The expert tier that every MoE family with host or disk experts shares
  (`core/expert_tier`: frequency counts, rounds and their measured constants) and the residency map
  of streamed sparse-attention KV (`ops/kv_stream`: block claims and the clock sweep) follow
  Strata's designs.
- The DeepSeek-V4.1-Flash artifacts import ISTA-DASLab's GSQ-RCO IQ1_M GGUF and its Engram table
  GGUF, under the model's MIT license. Its support follows DeepSeek's release code
  (`inference/model.py`, `kernel.py` and `encoding/encoding.py`) and was measured against Strata's
  `strata-dsv41`. The order in which `--draft-experts` keeps the DSpark drafter's experts is
  [Basalt](https://github.com/jesdga95/basalt)'s profile `deepseek41-40x384-dspark.prof` (MIT,
  copyright 2026 Jesús Gulfo).
- Hy4.1-flash's images follow the makers'
  [Transformers code](https://github.com/huggingface/transformers/pull/50903) (rotary positions,
  n-grams at an image). Their sizes and the vision tower's order of operations were checked against
  [Project Maya](https://github.com/mw00/project-maya) (MIT, copyright 2026 Peasant Smith and the
  Project Maya contributors).
- The DSpine drafter artifact converts Tencent's
  [Qwen3.8-27B-DSpine-b16](https://huggingface.co/tencent/Qwen3.8-27B-DSpine-b16) (Apache-2.0).
  DSpine support follows Tencent's reference implementation
  ([Tencent/DSpine](https://github.com/Tencent/DSpine), Apache-2.0) and its paper,
  [arXiv 2609.36173](https://arxiv.org/abs/2609.36173).
- The Gemma 4 31B heretic artifact combines coder3101's heretic tune of Google's Gemma 4 31B it
  (made with p-e-w's [Heretic](https://github.com/p-e-w/heretic)) in mradermacher's i1-IQ4_XS GGUF,
  manateelazycat's DFlash drafter and Hikari07jp's DSpark drafter, built on z-lab's
  gemma-4-31B-it-DFlash, all Apache-2.0. The drafters follow z-lab's DFlash drafter
  ([z-lab/dflash](https://github.com/z-lab/dflash)); DSpark adds Hikari07jp's Markov head
  ([hikarioyama/dspark-gemma4-31b](https://github.com/hikarioyama/dspark-gemma4-31b)).
- The SiLU shared by the GPU's GGUF expert kernels and the CPU's expert products evaluates e^x with
  the single-precision polynomial of Stephen L. Moshier's Cephes Math Library.
- llama.cpp's GGUF block kernels are vendored in `third_party/ggml-quants` under their MIT license;
  its `README.ninfer.md` lists NInfer's changes to them.
- KV recall (`--kv-recall`, `ops/kv_recall`) follows Ash Hart's
  [HorizonKV](https://github.com/ashhart/HKV) (MIT): decode steps that read a few old blocks of the
  cache, chosen by an INT8 index that stays on the device. Its index of means and variances, the
  estimate and the kernels are NInfer's own.
- [OrbitQuant](https://github.com/iamwavecut/OrbitQuant)'s `orbitquant_stq` library, vendored in
  `third_party/orbitquant_stq` under its Apache-2.0 license, runs the STQ weights. Their trellis code
  is that of [sushi](https://github.com/beamivalice/sushi) (MIT).
