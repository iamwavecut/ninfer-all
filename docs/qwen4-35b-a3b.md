# Qwen4-35B-A3B

NInfer runs Qwen4-35B-A3B ([Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B),
released on 2026-12-03 under Apache-2.0) as a form of [Qwen3.8-Flash-Next](qwen3-8-flash-next.md)
(`Qwen4ExpForCausalLM`): the same blocks of Gated DeltaNet and Qwen Sparse Attention behind a
four-stream hyper-connection residual, a hashed n-gram embedding (PLE), a routed MoE with a shared
expert in every block and an MTP block, at hidden 2048 instead of 2560, with the release's Vision
tower. It uses the family's load, executor, Engine core, frontend, n-gram table, context cache,
expert placements, CPU share, MTP drafting, pipeline stages and tensor parallelism, and drafts
with RadixArk's DFlash2 drafter too ([DFlash2 drafting](#dflash2-drafting)). `--loop-adapter`
attaches Jason Titus's loop adapter, which runs layers 12-27 three times a token
([Looped Qwen4-35B-A3B](looped-qwen.md#looped-qwen4-35b-a3b)).

## Published artifacts

Four of Unsloth's GGUFs ([unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF))
and the IQ2_S, IQ3_S and Q3_K builds of IST Austria DASLab's GSQ-RCO GGUFs
([ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF),
one ggml type per tensor chosen under a size budget) are converted with the Vision tower, the MTP
block and a proposal head: 131,072 rows of the output head in its own blocks, through which the MTP
block drafts ([Running](#running)). So is the IQ2_S of QUASAR-QAT's quantization-aware-trained GGUFs
([QUASAR-QAT/Qwen4-35B-A3B-GGUF](https://huggingface.co/QUASAR-QAT/Qwen4-35B-A3B-GGUF)), with a
tuned MTP head ([QUASAR IQ2_S](#quasar-iq2_s)). Two more repositories hold models with their
refusals removed: [GSQ-RCO IQ3_XXS Uncensored](#gsq-rco-iq3_xxs-uncensored), and the two
[conversions](#an-nvfp4-checkpoint) of satellitedown's abliterated ModelOpt NVFP4 checkpoint. The
models are stored without the n-gram table, which is published once, in three row formats
([the n-gram tables](#the-n-gram-tables)):

| Artifact | Size, GiB | Routed experts | Other matrices | Table it names |
|---|---:|---|---|---|
| [UD-IQ1_S](https://huggingface.co/WaveCut/Qwen4-35B-A3B-UD-IQ1_S-NInfer-all) | 10.10 | gate and up IQ1_S in 24 layers, IQ1_M in 8, IQ2_XXS in 8; down IQ2_XXS in 32, IQ2_XS in 8 | attention and shared expert Q5_K; Gated DeltaNet Q4_K except its a and b projections, Q8_0; head Q4_K; token table IQ4_NL; MTP block Q4_K | IQ4_NL |
| [GSQ-RCO IQ2_S](https://huggingface.co/WaveCut/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-NInfer-all) | 13.94 | gate and up IQ1_S in 3 layers, IQ1_M in 3, IQ2_XXS in 15, IQ2_XS in 9, IQ2_S in 3, IQ3_S in 7; down IQ2_XXS in 3, IQ2_XS in 10, IQ2_S in 9, IQ3_XXS in 2, IQ3_S in 16 | attention query and output, Gated DeltaNet query-key-value-gate and output IQ4_XS to Q6_K by tensor; sparse-attention key and value, Gated DeltaNet a and b projections and PLE projections BF16; shared expert Q8_0; head Q5_K; token table BF16; MTP block Q4_K; RadixArk's DFlash2 drafter, Q8_0 projections | Q8_0 |
| [QUASAR IQ2_S](https://huggingface.co/WaveCut/Qwen4-35B-A3B-QUASAR-IQ2_S-NInfer-all) | 13.93 | gate IQ2_XS in 18 layers, IQ2_S in 13, IQ3_XXS in 9; up IQ2_XS in 9, IQ2_S in 21, IQ3_XXS in 10; down IQ2_S in 20, Q2_K in 7, IQ3_XXS in 13 | attention query IQ4_XS or Q5_K, its output Q5_K to Q8_0; Gated DeltaNet query-key-value-gate IQ4_XS to Q8_0 and output Q5_K to Q8_0 by tensor; sparse-attention key and value, Gated DeltaNet a and b projections and PLE projections BF16; shared expert Q8_0; head Q5_K; token table IQ4_NL; MTP block Q4_K, fussraider's tuned head; OceanZ's DFlash2 drafter, Q8_0 projections | BF16 |
| [GSQ-RCO IQ3_XXS Uncensored](https://huggingface.co/WaveCut/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-Uncensored-NInfer-all) | 16.10 | gate and up IQ1_M in 1 layer, IQ2_XXS in 5, IQ2_XS in 4, IQ2_S in 9, IQ3_XXS in 3, IQ3_S in 18; down IQ2_XXS in 1, IQ2_XS in 1, IQ2_S in 4, IQ3_XXS in 4, IQ3_S in 30 | the same layout, IQ4_XS to Q5_K by tensor; the attention and Gated DeltaNet output matrices of layers 1-39 edited, Q8_0; head Q6_K; the DFlash2 drafter | Q8_0 |
| [GSQ-RCO IQ3_S](https://huggingface.co/WaveCut/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-NInfer-all) | 16.98 | gate and up IQ1_M in 1 layer, IQ2_XXS in 2, IQ2_XS in 1, IQ2_S in 2, IQ3_XXS in 7, IQ3_S in 27; down IQ2_S in 1, IQ3_XXS in 2, IQ3_S in 37 | the same layout, IQ4_XS to Q8_0 by tensor; head Q6_K; the DFlash2 drafter | Q8_0 |
| [GSQ-RCO Q3_K](https://huggingface.co/WaveCut/Qwen4-35B-A3B-GSQ-RCO-Q3_K-NInfer-all) | 16.98 | gate and up Q2_0 in 2 layers, Q2_K in 17, Q3_K in 20, Q5_K in 1; down Q2_0 in 1, Q2_K in 8, Q3_K in 31 | attention query and output, Gated DeltaNet query-key-value-gate and output Q8_0; sparse-attention key and value, Gated DeltaNet a and b projections and PLE projections BF16; shared expert Q8_0; head Q6_K; token table BF16; MTP block Q4_K, fussraider's tuned head; OceanZ's DFlash2 drafter, Q8_0 projections | BF16 |
| [UD-IQ4_XS](https://huggingface.co/WaveCut/Qwen4-35B-A3B-UD-IQ4_XS-NInfer-all) | 20.15 | gate and up IQ4_XS, down Q4_K | attention and shared expert Q8_0; Gated DeltaNet Q5_K except its output, a and b projections, Q8_0; head Q6_K; token table Q5_K; MTP block Q5_K | IQ4_NL |
| [NVFP4 Abliterated](https://huggingface.co/WaveCut/Qwen4-35B-A3B-NVFP4-Abliterated-NInfer-all) | 21.77 | NVFP4 codes and block scales as the checkpoint stores them, an FP32 multiplier per matrix | attention, Gated DeltaNet and token table Q8; head Q6; shared expert and the MTP block's experts Q8_0; hyper-connection matrices and routers BF16 | Q8_0 |
| [NVFP4 Abliterated HC8](https://huggingface.co/WaveCut/Qwen4-35B-A3B-NVFP4-Abliterated-NInfer-all) | 21.46 | the same | the same, the hyper-connection matrices as Q8_0 rows; a second file of the same repository | Q8_0 |
| [UD-Q4_K_M](https://huggingface.co/WaveCut/Qwen4-35B-A3B-UD-Q4_K_M-NInfer-all) | 23.11 | gate and up Q4_K in 24 layers, Q5_K in 8, IQ4_XS in 8; down Q5_K in 32, Q6_K in 8 | attention, Gated DeltaNet, shared expert and head Q8_0; token table Q5_K; MTP block Q5_K | IQ4_NL |
| [Q8_0](https://huggingface.co/WaveCut/Qwen4-35B-A3B-Q8_0-NInfer-all) | 36.67 | Q8_0 | Q8_0 | Q8_0 |
| [n-gram tables](https://huggingface.co/WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-all) | 38.15, 20.27 and 10.73 | — | BF16 rows (256 bytes a row), the recommended table: ISTA-DASLab's `ngram/Qwen4-35B-A3B-ngram-BF16.gguf` byte for byte; Q8_0 rows (136 bytes a row) and IQ4_NL rows (72 bytes a row), only when disk space is short: the table shards of Unsloth's releases byte for byte; the Q8_0 table is also ISTA-DASLab's `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` byte for byte | — |

Every matrix of the GGUF conversions keeps its GGUF blocks byte for byte except the 39 edited
output matrices of GSQ-RCO IQ3_XXS Uncensored, the MTP blocks of QUASAR IQ2_S and GSQ-RCO Q3_K and
the hyper-connection matrices, which the engine reads as Q8_0 rows. Where Unsloth stores one in another
format (UD-IQ1_S's text up matrices
and its MTP block's mixers, Q4_K; UD-IQ4_XS's text up matrices, Q6_K, and its MTP block's mixers,
Q5_K; UD-Q4_K_M's MTP block's mixers, Q5_K; the GSQ-RCO builds' final mixer, BF16, and MTP block's
mixers, Q4_K), the converter decodes it
and quantizes the values to Q8_0 by ggml's reference rounding. The GGUFs' F32 matrices (the routers
and the Gated DeltaNet convolutions, 22,478,848 values) hold BF16 values exactly and are stored as
BF16. The GSQ-RCO builds' BF16 matrices stay BF16. The Vision tower is Unsloth's `mmproj-BF16.gguf`,
or for QUASAR IQ2_S and GSQ-RCO Q3_K the BF16 mmproj of their own release, kept in BF16. Each
repository's `NOTICE` lists the sources and these changes.

Qwen replaced the weights of the MTP block on 2026-12-07
([`e45bb952`](https://huggingface.co/Qwen/Qwen4-35B-A3B/commit/e45bb9529f)); the rest of the model
is unchanged. QUASAR IQ2_S and GSQ-RCO Q3_K carry a tuned head instead; the other nine model files
hold the new block since the same day: block 40 of the
updated GGUFs (Unsloth's revision `400b9113`, ISTA-DASLab's `cd2fc3d8`), and for the NVFP4 Abliterated
files the MTP tensors of [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) at
`aeea6b31`, whose earlier revision their checkpoint had copied. Only the bytes of the MTP block and
the artifact id differ from the files published before, so a run without drafts writes the same
text; a file downloaded earlier has to be downloaded again for the new block. The MTP speeds and
acceptance rates in this document were measured with the old block.

### The n-gram tables

Use the BF16 table. A token reads 16 rows from the table's file (4 KB of BF16 rows), so a larger table
takes disk space, not GPU memory. The smaller tables are not recommended: Q8_0 is for machines short of
disk space, and IQ4_NL for those where Q8_0 does not fit either. Do not use IQ4_NL with the GSQ-RCO
builds: ISTA-DASLab quantized them against the BF16 table,
[warns](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/discussions/14) that
Q8_0 may degrade the output and does not recommend 4-bit tables under any circumstances.

GSQ-RCO IQ3_S on one RTX 3090 (335 W), release 2026-12-07.2, BF16 KV, every expert on the GPU, the
table read from its file, 2026-12-07:

| | BF16 | Q8_0 | IQ4_NL |
|---|---:|---:|---:|
| Perplexity, the repository's `perplexity-1m` corpus (1,044,551 tokens) | 5.044166 | 5.044284 | 5.044783 |
| Difference from BF16, 95% interval over 496 windows | | +0.002% ± 0.042% | +0.012% ± 0.049% |
| Decode without drafts, tok/s, the table's pages evicted first, two runs | 169.0, 171.0 | 169.3, 169.6 | 169.3, 169.3 |
| The same with the pages cached | 173.7, 173.7 | 173.1, 173.1 | 173.2, 173.0 |
| Peak GPU memory, MiB | 18,029 | 18,013 | 18,003 |

Perplexity does not tell the three tables apart here, and the larger ones cost no speed. Perplexity
averages single-token predictions over plain text and says little about long coding or agentic runs, so
the recommendation rests on how the authors quantized the models.
[Unsloth measured](https://unsloth.ai/docs/models/qwen4#engram-table-swaps) a mean KL divergence of
0.0352 with BF16 and with Q8_0 and 0.0375 with IQ4_NL on UD-Q4_K_XL, and 33% more with IQ4_NL on
UD-Q8_K_XL.

Read from its file through the page cache, the BF16 table runs within 1.7% of the table in RAM.
UD-IQ4_XS on an RTX 3090 (350 W, driver 595.112.13, EPYC 7763, 2026-12-12), every expert on the GPU,
INT8 KV, a context of 32,768, the automatic drafting, greedy, one run each: a five-sentence summary
of 7,767 tokens of WikiText, then a code prompt and a short Russian story (384 tokens). Tok/s:

| BF16 table | Prompt 8K | Its summary | Code | Story |
|---|---:|---:|---:|---:|
| in RAM (`--ngram-residency ram`) | 5,028.7 | 253.8 | 290.8 | 231.5 |
| its file through the page cache (the default; the startup read had filled it) | 4,987.5 | 249.6 | 286.3 | 228.6 |
| its file, direct I/O (`--ngram-io direct`) | 4,608.2 | 247.2 | 285.6 | 226.9 |
| its file, direct I/O and an 8 GiB row cache (`--ngram-ram-mib 8192`) | 3,450.0 | 242.3 | 281.0 | 221.2 |

Every configuration wrote the same tokens. The row cache started empty and took the cold prompt 25%
below direct reads alone; repeated prompts, which it serves, were not measured.

Each model reads any of the three tables
([another table of the same shape](qwen3-8-flash-next.md#another-table-of-the-same-shape)) and warns at
startup when it is not the one it names, as with the BF16 table, which only QUASAR IQ2_S and GSQ-RCO
Q3_K name. The
IQ4_NL table is the second shard of Unsloth's UD-IQ1_S to UD-Q4_K_XL releases, and the Q8_0 table that
of its Q8_0 and UD-Q6_K to UD-Q8_K_XL releases. The BF16 table
holds the 128 table shards of Qwen's checkpoint byte for byte (all 40,960,917,504 bytes compared). The
tables of Flash-Next and Edge0 have 160 values a row and do not fit.

The NVFP4 Abliterated files come from a ModelOpt safetensors checkpoint
([the recipe](#from-a-modelopt-nvfp4-checkpoint), [its checks](#an-nvfp4-checkpoint)). They differ
from the GGUF conversions in four ways: seven edited attention output matrices remove refusals; the
routed experts stay NVFP4 as stored, in every layer; a run's text depends on its form (drafts,
tensor cores or integer kernels, device or host experts), where a GGUF conversion writes the same
tokens in every form; and the speed order depends on the card. Without drafts HC8 decodes at 377.8
tok/s on an RTX 5090 against UD-IQ4_XS's 348.5, and at 228.0 on an RTX 4090 against UD-IQ4_XS's
240.1 and GSQ-RCO IQ2_S's 274.6 ([Weight read-ahead](#weight-read-ahead)).

## The release

The release's `config.json` (`Qwen4MoeForConditionalGeneration`, `model_type` `qwen4_moe`, text
`qwen4_moe_text`) describes 40 layers (30 Gated DeltaNet, 10 QSA), hidden 2048, 16 query heads of
256 over 2 KV heads, Gated DeltaNet 16 key heads and 32 value heads of 128, 256 routed experts of
width 512 with eight a token beside a shared expert of the same width, hyper-connections of 4
streams and rank 256, Flash-Next's indexer (4 heads of 128, compression 4, budget 2048), a PLE
embedding of 2048 before the second layer (`ple_layer_ids` [2], one-indexed) from 16 n-gram heads
of 128 over a table of 160,003,584 rows (`ngram_vocab_size_base` 10,000,000), the sigmoid output
gate, a rotary base of 1e7 over 64 of 256 dimensions (interleaved M-RoPE sections 11, 11 and 10), a
native context of 1,048,576 positions, one MTP layer and a vocabulary of 248,320. Its Vision tower
has 27 blocks of 1152 and patches of 16, merged into 2048-wide tokens. The weights are BF16; the
n-gram table alone holds 20.5 billion values (40.96 GB).

For repeated images and videos, `ninfer-serve --vision --vision-embedding-cache` can reuse
[projected embeddings in RAM](serving.md#vision-embedding-cache) across prompts.

The tokenizer at the release's root is a tiktoken vocabulary that a remote-code `Qwen4Tokenizer`
renders in Python. The release's `tokenizer-compat` folder holds a regular tokenizer and its chat
template; where the root has no `tokenizer.json`, the converter takes the tokenizer, its config and
the chat template from that folder.

### Chat template

The release's compatibility template (`tokenizer-compat/chat_template.jinja`; llama.cpp ships the
same rendering as `models/templates/Qwen4-35B-A3B.jinja`; the frontend tests pin it in
`tests/fixtures/qwen4`) opens every prompt with the system message
`Reasoning effort is set to xhigh|high|low|off.`, puts a caller's system message in a second
system turn, writes a closed turn as `<think>R</think>C` with tool calls right after `C` and no
line breaks, and opens the answer with `<think>` (`<think></think>` with thinking off). The native
Qwen4 renderer of vLLM's draft [pull request 71659](https://github.com/vllm-project/vllm/pull/71659)
writes the same layout and keeps `<think>`, `</think>`, `<tool_call>` and `</tool_call>` as special
tokens. The frontend reads this compact layout from the template at startup (the thinking-off
generation prompt ends with `<think></think>`):

- the model's `</think>` token closes its reasoning whatever follows it, the same text spelled by
  other tokens stays reasoning;
- a thinking budget or the reasoning-loop guard's `conclude` closes the reasoning with the
  early-close guidance and that token;
- a request's effort renders as the nearest one the template accepts: `minimal` as `low`, `medium`
  as `high`, `max` as `xhigh`, `none` and disabled thinking as `off`.

## What the engine accepts

`tools/convert/qwen4_exp.py` reads the checkpoint's `config.json` under Flash-Next's architectures
or `Qwen4MoeForConditionalGeneration` / `Qwen4MoeForCausalLM`, with the text `model_type`
`qwen4_exp_text`, `qwen4_moe_text` or `qwen4_moe` (transformers' names), and writes Flash-Next's
text config; `src/models/qwen4_exp/config.cpp` checks it. A MoE text config at hidden
2048 must have:

| Field | Accepted |
|---|---|
| `hidden_size`, `hc_lowrank`, `hc_count` | 2048, 256, 4 |
| `num_attention_heads`, `num_key_value_heads`, `head_dim` | 16 query heads of 256 over 2 KV heads |
| `linear_*` | Gated DeltaNet with 16 key heads and 32 value heads of 128, a convolution of 4 |
| `indexer_*` | Flash-Next's: 4 indexer heads of 128, one key head, compression 4, budget 2048 |
| `num_experts`, `num_experts_per_tok` | 8 to 512 routed experts (the release: 256), eight a token |
| `moe_intermediate_size`, `shared_expert_intermediate_size` | 512 and 512 |
| `ple_layer_ids` and the PLE fields | none (an empty or absent list: the converter leaves the PLE and n-gram fields out, and the model has no table), or one Gated DeltaNet layer (the release: the second) with an embedding of 2048 from 16 n-gram heads of 128 (eight of each order, n-grams of 3) and a convolution of 4 |
| `output_gate_type` | `"sigmoid"` (the release) or `"silu"`; absent or null is `hidden_act` (SiLU), as in transformers |
| `latent_moe` | refused (Edge0's latent experts exist at 2560 only) |

transformers implements the model as Qwen4 MoE since its pull request 51678 (`Qwen4MoeConfig`,
`Qwen4MoeForConditionalGeneration`), and the FP64 reference matches it
([checks](qwen4-dense.md#checks-against-transformers)). transformers' config defaults (512 experts,
ten a token, hyper-connection rank 320 and 4 indexer heads of 256 at hidden 2048) are not the
release's, and the engine does not implement them.

## Converting

### From Unsloth's GGUFs

`qwen3_8_flash_next_gguf` reads Unsloth's GGUFs as it reads Flash-Next's: every matrix in its block
format ([Published artifacts](#published-artifacts)). `--model` needs only the release's
configuration and tokenizer files, not its safetensors. Each of Unsloth's quantized releases is
two shards: the model, and the n-gram table (`--source ngram`). The model's shard stores the MTP
block after the 40 layers (block 40, `nextn_predict_layers` 1), and `mtp` among the components
reads it from there; `--source mtp` takes an MTP GGUF instead. llama.cpp's exporter writes
matrices that read the same input as one tensor (`attn_qkv_gate`, `ssm_beta_alpha`,
`hc_{attn,ffn}_down_inject`); the converter splits them by rows. Where the GGUF stores n-gram hash
constants, they must equal those the config derives.

```bash
hf download Qwen/Qwen4-35B-A3B --local-dir models/Qwen4-35B-A3B \
  --include '*.json' 'tokenizer-compat/*'
hf download unsloth/Qwen4-35B-A3B-GGUF --local-dir models/Qwen4-35B-A3B-GGUF \
  --include 'UD-Q4_K_M/*' mmproj-BF16.gguf
hf download ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF ngram/Qwen4-35B-A3B-ngram-BF16.gguf \
  --local-dir models/Qwen4-35B-A3B-GSQ-RCO-GGUF

# The model without its table, with the Vision tower and the MTP block.
python3 -m tools.convert --model models/Qwen4-35B-A3B \
  --recipe qwen3_8_flash_next_gguf --components text,vision,mtp \
  --source gguf=models/Qwen4-35B-A3B-GGUF/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  --source ngram=models/Qwen4-35B-A3B-GGUF/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf \
  --source vision=models/Qwen4-35B-A3B-GGUF/mmproj-BF16.gguf \
  --device cpu --rows-per-chunk 65536 \
  --name qwen4-35b-a3b --proposal --out models/Qwen4-35B-A3B-UD-Q4_K_M-ninfer-v3.ninfer

# The table, as an artifact of its own.
python3 -m tools.convert --model models/Qwen4-35B-A3B \
  --recipe qwen3_8_flash_next_gguf --components ngram \
  --source ngram=models/Qwen4-35B-A3B-GSQ-RCO-GGUF/ngram/Qwen4-35B-A3B-ngram-BF16.gguf \
  --device cpu --rows-per-chunk 65536 \
  --out models/Qwen4-35B-A3B-ngram-table-BF16-ninfer-v3.ninfer
```

A release's own table shard (`UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf`) in its place
writes the IQ4_NL or Q8_0 table.

`--proposal` adds the proposal head: the rows of the output head for the tokens that the
repository's frequency ranking lists first ([Speculative decoding](cli.md#speculative-decoding)),
in the GGUF's blocks.

UD-Q8_K_XL stores Q8_0 routed experts beside BF16 shared experts, and the MTP block's routed
experts in BF16. The converter keeps them as stored. The GGUF expert kernels read only GGUF blocks,
so the engine runs a BF16 shared expert as its own gate, up and down products after each routed
call. This works on one GPU, with host or disk experts and on every tensor-parallel rank
([checks](#ud-q8_k_xl)). Unsloth's other sizes were not converted.

ISTA-DASLab's GSQ-RCO GGUFs convert with the same command: `--source gguf=` names the build's
`Qwen4-35B-A3B-GSQ-RCO-<ID>-00001-of-00002.gguf`, `--source ngram=` the repository's
`ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` or `ngram/Qwen4-35B-A3B-ngram-BF16.gguf`, the table the model
then names, and `--source vision=` Unsloth's `mmproj-BF16.gguf` or the repository's
`mmproj-Qwen4-35B-A3B-BF16.gguf`. The Q2_K_XL, Q3_K_XXS, Q3_K_XL and Q4_K_S builds were not converted,
and IQ3_XXS only as [IQ3_XXS Uncensored](#gsq-rco-iq3_xxs-uncensored).

A fine-tune without PLE converts the same way and needs no table: gr0010's
[Qwen4-35B-A3B-TableFree](https://huggingface.co/gr0010/Qwen4-35B-A3B-TableFree) with `--model` its
release files, `--components text,mtp --proposal` and `--source gguf=` its
`wolle-one-checkpoint-Q3_K_XL.gguf` (a 15,060 MiB artifact; the startup line reads `n-gram table
not used (no PLE layers)`). On an RTX 4090 (450 W, driver 595.112.07, 2026-12-12), INT8 KV, a
context of 262,144, greedy, 384 tokens, two runs each, the automatic drafting decoded a code prompt
at 346.3 and 351.1 tok/s, an explanation at 345.9 and 345.7 and a short story at 295.5 and 294.0,
and the edit of a 3,248-token script ([DFlash2 drafting](#dflash2-drafting)) at 1,054.7, against
249.7-255.3 without drafts, with the same tokens. A 126,811-token prompt ran at
9.59k tok/s (10.07k without drafts) and its summary decoded at 296.0 (226.6). Its perplexity
(`ninfer-perplexity`, BF16 KV, windows of 4,096 positions at a stride of 2,048; RTX 3090, 350 W,
driver 595.112.13) was 4.861 on `ninfer-ppl-1m-v1` with `--quick` (261,161 targets) against 4.710
for UD-IQ4_XS with the BF16 table: 6.273 against 5.735 on the Chinese reference, 7.874 against
7.842 on the English long form, 6.666 against 6.553 on the English reference and 1.681 against
1.656 on code. The weights' formats differ (Q3_K_XL against IQ4_XS), so these numbers mix the
fine-tune with its quantization.

### From the safetensors checkpoint

Two recipes read the release's safetensors. Both write the attention, Gated DeltaNet and embedding
Q8, the head Q6 and the n-gram table as FP8 rows; they differ in the experts:

| Recipe | Routed and shared experts | Routed experts of the 40 layers | Placements |
|---|---|---|---|
| `qwen3_8_flash_next` | gate and up Q4, down Q5, the shared expert Q8 (native rows) | about 18.5 GB | the device or pinned host memory, with the CPU share |
| `qwen3_8_flash_next_q8` | GGUF Q8_0 banks (8.5 bits a weight), the MTP block's too | about 34.2 GB | every placement: the device, pinned host memory or the artifact's files (`--expert-residency disk`), the CPU share, tensor parallelism |

The sizes are computed from the geometry (32.2 billion routed-expert weights). Disk residency and
tensor parallelism run GGUF block banks only, so the first recipe's experts take neither. The
n-gram table's 160,003,584 rows hold 128 values each (130 bytes as FP8 rows, 20.8 GB).

```bash
# Text, MTP block and the n-gram table in one file, experts as GGUF Q8_0 banks:
python3.11 -m tools.convert --model models/Qwen4-35B-A3B --recipe qwen3_8_flash_next_q8 \
  --components text,mtp,ngram --source ngram=models/Qwen4-35B-A3B \
  --out models/qwen4-35b-a3b-q8-ninfer-v3.ninfer
```

```bash
# The same with the release's Vision tower; the file is self-contained.
python3.11 -m tools.convert --model models/Qwen4-35B-A3B --recipe qwen3_8_flash_next_q8 \
  --components text,mtp,ngram,vision --source ngram=models/Qwen4-35B-A3B \
  --out models/qwen4-35b-a3b-q8-vision-ninfer-v3.ninfer
```

`--components text` writes the model without its table, and `--components ngram` the table
artifact, as for Flash-Next. A model without PLE converts with `--components text,mtp` and has no
table. Both recipes bind every one of the release's 32,931 parameters (text, MTP, n-gram table and
Vision tower) from its safetensors headers.

`qwen3_8_flash_next_q8` converts the release's weights: `--components text,mtp,ngram` writes 842
objects and 59.2 GB, and adding `vision` 1177 objects and 60.1 GB, in about eight and a half minutes
on 20 CPU cores (`torch 2.15.0+cpu`, `--rows-per-chunk 65536`). The n-gram table is 20.5 GB of that
file; leave `ngram` out to write the model without it. The Vision tower is the release's own
(`model.visual.*`, 335 BF16 tensors): `out_hidden_size` 2048 equals the text `hidden_size`, so
`--components vision` passes the converter's check, and Flash-Next's 2560-wide mmproj is not
needed.

### From a ModelOpt NVFP4 checkpoint

`qwen3_8_flash_next_nvfp4` reads a checkpoint that NVIDIA ModelOpt quantized to NVFP4, in the
layout of [satellitedown/Qwen4-35B-A3B-NVFP4-Abliterated](https://huggingface.co/satellitedown/Qwen4-35B-A3B-NVFP4-Abliterated),
the checkpoint it was checked on: each routed expert matrix as packed E2M1 codes (`weight`), an
E4M3 scale for each 16 values (`weight_scale`) and one FP32 multiplier (`weight_scale_2`), the MTP
block's experts as per-block FP8, the n-gram table as FP8 codes with one scale, and the rest BF16.
The recipe keeps the routed experts as stored:

| Part | Stored as |
|---|---|
| Routed experts of the 40 layers | ggml NVFP4 banks: the checkpoint's codes and block scales, in ggml's block order; an expert's three multipliers as FP32 in its layer's `moe/expert_scales`, which the expert kernels apply in FP32 (gate and up before SwiGLU, down after its product) |
| Shared experts and the MTP block's experts | GGUF Q8_0 banks, as `qwen3_8_flash_next_q8` writes them |
| The rest of the model | as `qwen3_8_flash_next`: attention, Gated DeltaNet and embedding Q8, the head Q6, routers, norms and hyper-connection matrices BF16 |
| n-gram table | a stock table GGUF's rows byte for byte, or the checkpoint's FP8 table: its values (code times scale) as Q8_0 rows, 136 bytes a row, by ggml's reference rounding |

The checkpoint's `input_scale` values, the calibrated multipliers of NVFP4 activations, are not
stored: the expert kernels take BF16 activations or choose their scales from each call's values
([Running](#running)). `qwen3_8_flash_next_nvfp4_hc8` writes the same model with the
hyper-connection matrices as Q8_0 rows (HC8), as the GGUF conversions hold them: a token then reads
half the bytes of those matrices, at the cost of their rounding
([measurements](#an-nvfp4-checkpoint)). `qwen3_8_flash_next_nvfp4_hc12` keeps the checkpoint's BF16
words and stores them in [12 bits each](#hyper-connection-matrices-in-12-bits-a-word).

`--source ngram=` names the table whose digest the model records. It is a table GGUF of the stock
model (BF16, Q8_0 or IQ4_NL rows), or the checkpoint, whose own table is ModelOpt's FP8 rounding of the
release's table: codes under one scale, which the recipe stores as Q8_0 rows. Over 65,304 targets
the two score within 0.1% of each other ([measurements](#an-nvfp4-checkpoint)), and a model runs
with either (`--ngram-table`). The commands below name the stock Q8_0 table, which is
[published](#published-artifacts):

```bash
hf download satellitedown/Qwen4-35B-A3B-NVFP4-Abliterated \
  --local-dir models/Qwen4-35B-A3B-NVFP4-Abliterated
hf download ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf \
  --local-dir models/Qwen4-35B-A3B-GSQ-RCO-GGUF

# The model without its table, with the Vision tower, the MTP block and the proposal head.
python3.11 -m tools.convert --model models/Qwen4-35B-A3B-NVFP4-Abliterated \
  --recipe qwen3_8_flash_next_nvfp4 --components text,vision,mtp \
  --source ngram=models/Qwen4-35B-A3B-GSQ-RCO-GGUF/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf \
  --device cpu --rows-per-chunk 65536 --name qwen4-35b-a3b-nvfp4-abliterated --proposal \
  --out models/Qwen4-35B-A3B-NVFP4-Abliterated-ninfer-v3.ninfer
```

On 32 CPU threads (`torch 2.15.0+cpu`) this takes 2 minutes 15 seconds, about 15 seconds of it the
hash of the table: 1,218 objects and 21.77 GiB, or 21.46 GiB with HC8. With
`--source ngram=models/Qwen4-35B-A3B-NVFP4-Abliterated` the model names the checkpoint's table
instead (four minutes, two of them the table's rounding and hash), and `--components ngram` with
the same source writes that table as an artifact of its own, 20.27 GiB in two minutes. The NVFP4
banks run on the device, in pinned host memory and from the artifact's files, with the CPU share
and tensor parallelism of the other GGUF banks.

## Running

To change the number of routed experts per token, see
[experimental MoE routing](cli.md#experimental-moe-routing).

```bash
hf download WaveCut/Qwen4-35B-A3B-UD-Q4_K_M-NInfer-all Qwen4-35B-A3B-UD-Q4_K_M-ninfer-v3.ninfer \
  --local-dir models
hf download WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-all \
  Qwen4-35B-A3B-ngram-table-BF16-ninfer-v3.ninfer --local-dir models

./build/apps/ninfer-serve models/Qwen4-35B-A3B-UD-Q4_K_M-ninfer-v3.ninfer \
  --ngram-table models/Qwen4-35B-A3B-ngram-table-BF16-ninfer-v3.ninfer \
  --vision --max-context 32768
```

The smaller tables are for machines short of disk space, and IQ4_NL is not for the GSQ-RCO builds
([the n-gram tables](#the-n-gram-tables)).

Serving one to 32 requests at once on one GPU with every expert, the engine drafts with the MTP
block, up to six tokens a round, each round ending at the first draft at or below probability 0.9
([MTP with a confidence floor on one GPU](#mtp-with-a-confidence-floor-on-one-gpu)); a step of
several requests runs plain while plain steps of that many requests decode faster, which the engine
measures as it serves ([Adaptive MTP](serving.md#adaptive-mtp)). Where a request's last eight tokens
appeared earlier in its sequence, it verifies up to 31 tokens of what followed them instead, seven
at first, then twice as many after each round that kept them all; beside other requests it does so
once its last 48 tokens are a copy ([Context lookup](#context-lookup)). On an RTX 3090 (UD-IQ4_XS,
INT8 KV, greedy 300-word stories, medians of five waves) 1, 2, 4 and 8 requests at once decoded
214.2, 269.6, 359.8 and 472.5 tok/s, and 170.8, 250.9, 363.5 and 481.6 without drafts: at four and
eight requests 1.0% and 1.9% slower than plain steps throughout. At eight, an nsys profile showed
1.5% more GPU time a token, in the block's catch-up and prompt passes and in the rounds that verify
drafts once fewer requests remain. With host experts it looks up at `--max-concurrency 1` only, up
to seven tokens, and drafts as with device experts, also where the artifact carries RadixArk's
DFlash2 drafter, which `--spec dflash2` selects ([DFlash2 drafting](#dflash2-drafting)). The drafts
go through the artifact's proposal head when it stores one, beside the rare tokens of the text
itself ([Drafted rounds](#drafted-rounds)); `--full-draft-head` drafts through the whole head, and
`--spec none` decodes without drafts. [Speed on an RTX 3090](#speed-on-an-rtx-3090) compares them.
Where the MTP block and its rounds' buffers leave the requests' state, KV and workspace too little
device memory, the engine warns and loads again without drafts: two requests of 524,288 positions
with INT8 KV, the IQ4_NL table in RAM and Vision in overlay on an RTX 3090 started that way (the
block takes 0.7 GiB of UD-IQ4_XS).

In `ninfer-serve`, use [`--peer-prefill-span-chunks N`](serving.md#execution-behavior)
to limit how long a short prompt waits behind a long prefill. The default is off.
A cap of one chunk gives the shortest scheduling interval.

The [Flash-Next guide](qwen3-8-flash-next.md#run) applies: one GPU with every expert, the experts
in pinned host memory with a device cache (`--expert-residency host`) or in the artifact's files
(`--expert-residency disk`), a CPU share of misses for host experts (`--expert-dma-share`), MTP
drafting (`--spec mtp`), pipeline stages (`--devices`) and tensor parallelism (`--tensor-parallel`:
Gated DeltaNet key heads, sparse-attention KV heads and routed experts), every Flash-Next
`--kv-dtype`, one to 64 concurrent requests, the context cache, and images through the Vision
tower (`--vision`, resident on the device or, with host or disk experts or a context that needs its
device memory ([Vision residency](serving.md#vision-residency)), streamed from pinned
host memory as [Flash-Next's](qwen3-8-flash-next.md#sequences-kv-and-the-context-cache) is; `cpu` is
refused for this family; video is not checked on this model). Tensor parallelism needs GGUF expert banks.

The routed experts of an [NVFP4 conversion](#from-a-modelopt-nvfp4-checkpoint) on the device, or
divided over the devices of `--tensor-parallel`, run a decode or verification call of up to eight
tokens on the BF16 tensor cores of sm_80 and newer cards: the stored weights times the BF16 inputs,
no activation quantized ([GGUF products](gguf.md#products)). `--nvfp4-w4a8-int` runs those calls on
the integer vector kernels with `q8_1` activations, as host and disk experts always run them, since
CPU threads reproduce the integer products and not the tensor cores' sums. Prompts take the matrix
kernel: NVFP4 activations on the RTX 50 series, `q8_1` elsewhere and with `--nvfp4-w4a8-int`.

What differs at hidden 2048:

- The Gated DeltaNet a and b projections have 32 rows (one a value head), no whole 128-row tile of
  the GGUF matrix kernel. Up to 64 columns they take the vector kernel in groups of eight columns,
  above that the BF16 dequantization with cuBLAS ([GGUF products](gguf.md#products)).
- A KV head of the sparse attention serves eight query heads. Prompt calls of more than eight
  tokens attend on tensor cores where that measured faster than the SIMT kernel
  ([measurements](#prompt-attention-on-tensor-cores)).

### FP8 experts

Row-scaled E4M3 experts also support host and disk placement. With `--ada-fp8` on
a supported GPU, the cache holds the stored codes and BF16 row scales. Leave
`--expert-dma-share` unset or set it to 1. The GPU computes all FP8 products.
Blackwell runs the native route without the flag. On cards without the A8 route,
`--ada-fp8-fallback a16` (the default) runs the stored codes with BF16
activations. The optional `int8` fallback requantizes each expert on a cache miss
and can change the output; its slots hold the stored and converted rows. Host
placement pins the stored rows up to the host limit and reads the rest from disk.
The MTP experts stay on the GPU under both placements.

Prompts and scored windows longer than a chunk run layer by layer in
[spans](qwen3-8-flash-next.md#execution), so a layer's uncached experts cross the bus
once a span. One run each, host placement, `--spec none`, BF16 KV:

| card, expert cache | prompt, tokens | by chunks, tok/s | in spans, tok/s |
|---|---:|---:|---:|
| RTX 3090 (350 W), automatic | 3,219 | 616 | 1,829 |
| | 14,850 | 991 | 2,343 |
| | 24,209 | 788 | 2,489 |
| RTX PRO 4500 Blackwell (200 W), 11,249 MiB | 3,219 | 717 | 2,058 |
| | 14,850, three requests | 923-933 | 4,475-4,713 |
| RTX PRO 4500 Blackwell, automatic | 3,219 | 3,340 | 4,765 |
| | 14,850 | 4,754 | 4,707 |
| | 24,209 | 6,246 | 6,324 |

The RTX PRO 4500 ran an earlier replacement order. With the automatic cache nearly all experts fit
in its 32 GB, and a span has little left to save. `ninfer-perplexity` scored 29,030 tokens (context 4,096, stride 2,048) with an
11,249 MiB cache at 240 tok/s by chunks and 839 in spans on the RTX 3090, at 297 and 1,500 on the
RTX PRO 4500, with equal perplexities; with the automatic cache the RTX 3090 scores 985 tok/s.

Decoding keeps its speed, because the stream borrows the span's stack for cached experts between
prompts and [keeps the experts with the largest share of their layers'
routes](qwen3-8-flash-next.md#slots-of-the-expert-stream). On the RTX 3090 (automatic cache, equal
tokens, one run each):

| tokens after the prompt | by chunks, tok/s | in spans, tok/s |
|---|---:|---:|
| 256 after 3,219 | 76.6 | 76.7 |
| 256 after 14,850 | 72.7 | 73.7 |
| 256 after 24,209 | 73.4 | 75.6 |
| 1,024 after 14,850 | 77.8 | 78.1 |

### Concurrent decoding

For greedy comparisons across different groups of requests, use
[`ninfer-serve --stable-prefill`](serving.md#stable-prefill). It keeps the text prompt
chunk boundaries fixed when peers share a prefix. A partial chunk runs again for each reader.

With GGUF experts on one GPU, a plain decode step holds up to 64 requests where passes of up to 64
columns keep the arithmetic of a single decode step ([Wide verifications](#wide-verifications)), and
up to eight elsewhere. Each request still gets one step per scheduler round.
This also applies to plain steps between speculative rounds. It does not change prompt
chunking or the configured concurrency limit.

On Blackwell a hyper-connection read of up to eight tokens can use a pair of cluster
launches or three separate kernels. They sum in different orders. For target decoding and
verification, each such group uses the [one-token schedule](device-profiles.md).
This keeps the same summation order as requests join or leave and as the number of
drafts changes. The engine still processes the group in parallel.
For each group of four FP32 values in stream normalization, the kernel rounds the
square of the second value first. It adds the other squares with fused multiply-adds
in the order first, third, fourth. This fixes which product rounds before the first
addition across CUDA compiler versions.

On the [profiled RTX 4090](device-profiles.md#plain-decode-graphs-on-qwen4-35b-a3b),
the engine can replay full groups from CUDA graphs prepared at startup. The profile uses
the configured concurrency. For [grouped attention](device-profiles.md#grouped-attention-on-qwen4-35b-a3b),
a single launch computes partial sums for the group. Each request reads its own resident INT8
cache and the blocks its indexer selected. When only some slots are occupied, a batch must still match
a captured group in size and order to use its graph.

For independent requests that never reuse a prefix, `--no-prefix-reuse` can save
device memory. When structured output is also off, each slot needs only one state
snapshot. With prefix reuse on, the engine allocates a second snapshot at startup
even if every request sets `cache_prompt` to `false`. A 16-slot UD-IQ4_XS server
with INT8 KV, 2048 positions per slot and no drafter on an RTX 4090 used 987 MiB
for snapshots with prefix reuse off and 1974 MiB with it on.

When the device lacks the room for every slot's snapshots beside the slots' state, the
engine keeps them in pinned host memory instead and logs it; the startup line then reads
`snapshots N MiB in pinned host memory`. A snapshot or a restore then crosses the bus
(about 62 MiB for UD-IQ4_XS with MTP, a few milliseconds), and outputs and decode speed
are unchanged. On a 24 GB RTX 3090 with Vision in overlay and INT8 KV streamed at
16,384 resident positions, this is what lets four slots of 262,144 positions start:
their device snapshots would take 493 MiB beside 56 MiB free. The engine stops at
startup only when the host lacks that memory too.

`--gdn-state-fp16` stores the recurrent states and their snapshots in FP16, half the bytes,
and the recurrence still computes in FP32. On an RTX 4090 with UD-IQ4_XS, INT8 KV, no drafter
and 32 slots of 4,096 positions:

| Requests at once | FP32 state | FP16 state |
|---:|---:|---:|
| 1 | 260 tok/s | 264 tok/s |
| 8 | 667 tok/s | 695 tok/s |
| 16 | 755 tok/s | 797 tok/s |
| 32 | 973 tok/s | 1,018 tok/s |
| State of the 32 sequences | 3,454 MiB | 2,494 MiB |
| Their snapshots, in host memory here | 3,949 MiB | 2,029 MiB |

It is off by default because the rounding changes the output: over 24,573 tokens of enwik8 the
negative log-likelihood is 1.556365 with the FP32 state and 1.552501 with the FP16 state rounded
after every token. Decoding rounds it after every token whether or not the round drafted, so
speculative rounds give the text of decoding without drafts. A prompt rounds it where each of its
steps ends, so a prompt that resumes a stored prefix may continue differently from the same
prompt computed whole.

## Checks on the release

On one RTX A6000 (48 GB, 300 W of 300 W, driver 595.112.07, CUDA 13.4.3, the build for
`75;80;86;89;120a`, 2026-12-04), with the first build of this model and the first three published
artifacts (before the proposal head and the decode kernels of hidden 2048):

| Check | Result |
|---|---|
| `ninfer_linear_gguf_test` | 234 cases pass, among them every format at K = 2048 with 32 and with 200 rows |
| `ninfer-perplexity`, the first 40 KB of `wikitext/00.txt` (9,450 targets, context 4,096, stride 2,048, BF16 KV), each model with the table it names | UD-IQ1_S 6.711792, UD-Q4_K_M 6.586407, Q8_0 6.565311 |
| The same with the other table | Q8_0 with the IQ4_NL table 6.560306, UD-Q4_K_M with the Q8_0 table 6.582979 |
| UD-Q4_K_M with INT8 KV and the context of 4,096, experts in host memory and on disk | 6.573124 both, the same total NLL |
| llama.cpp's `llama-perplexity` (1579b02, 2026-12-04) on the same GGUFs and text, `-c 4096` | the 2,048 targets both score at the same positions (llama.cpp's second chunk, NInfer's third window): NInfer's mean NLL 0.76% (UD-IQ1_S), 0.35% (UD-Q4_K_M) and 0.32% (Q8_0) higher; with `-c 2048` on Q8_0, the three windows that match chunks differ by −0.12%, +0.33% and −0.24% |
| Greedy decode after a 133-token code prompt (`examples/cli/messages/scenario_code_python.json`), 256 tokens, thinking off | the table below; MTP's tokens are plain decoding's in all three |
| Chat, UD-Q4_K_M, a train from 9:40 to 13:05 | at effort `low` (117 tokens with the reasoning) and with thinking off: "The trip takes 3 hours and 25 minutes." |
| Vision, UD-Q4_K_M, `examples/cli/messages/image_chart.json` | `NIFER VISION 731；3；左侧`: the title, the three red circles, the blue square on the left |

| Artifact | Weights on the GPU, GiB | Decode, tok/s | MTP, 3 drafts, tok/s | Drafts accepted | Prompt, tok/s |
|---|---:|---:|---:|---|---:|
| UD-IQ1_S | 8.65 (9.11 with MTP) | 137.7 | 179.1 | 48.9%, 2.47 tokens a round | 2.05k |
| UD-Q4_K_M | 21.4 (22.0) | 115.0 | 143.3 | 50.5%, 2.51 | 1.95k |
| Q8_0 | 34.7 (35.6) | 108.6 | 124.0 | 49.2%, 2.48 | 1.65k |

The workspace took 2.38-2.39 GiB. The llama.cpp windows compare one or three windows of 2,048
targets; NInfer's own window 0 scores 4,095 targets and llama.cpp's first chunk 2,047, so they are
left out.

Not checked on the release: video; the FP8 release
([Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8)); the safetensors recipes'
output; pipeline stages, tensor parallelism, the CPU share, the context cache and the KV formats
other than BF16 and INT8 (the [synthetic checks](#checks-on-a-synthetic-checkpoint) cover them);
speed with disk experts and on cards other than the RTX A6000 and the RTX 3090.

### The GSQ-RCO builds

Release 2026-12-06.2 (its CUDA 13.4 package), the Q8_0 table, every expert on the GPU, 2026-12-06,
one run per cell. The quality checks ran on an RTX 3090 that its host capped at 310 W of its 350 W
default (RunPod, driver 580.65.06); they do not depend on the power:

| Check | GSQ-RCO IQ2_S | GSQ-RCO IQ3_S |
|---|---|---|
| Weights on the GPU, GiB | 12.0 (12.6 with MTP) | 15.0 (15.6) |
| `ninfer-perplexity`, the first 40 KB of `wikitext/00.txt` (context 4,096, stride 2,048, BF16 KV) | 6.920090 | 6.636515 |
| Mean NLL of NInfer's third window against llama.cpp's second chunk (`llama-perplexity -c 4096`, 2ed8d09, the same GGUF and the Q8_0 table) | +0.39% | +0.56% |
| INT8 KV with experts in host memory and on disk | 6.928994 both | not run |
| Chat at effort `low`, the train from 9:40 to 13:05 | "The trip takes 3 hours and 25 minutes." | the same |
| Vision, `image_chart.json` | `NIFER VISION 731；三；左侧` | `NIFER VISION 731；3；左侧` |

Both artifacts carry [RadixArk's drafter](#dflash2-drafting) with Q8_0 projections (0.5 GiB more
in the file). Speed at each card's default power limit: an RTX 3090 (350 W, driver 620.70.10, EPYC
7R32, PCIe 4.0 x16) and an RTX 5090 (575 W, driver 610.57.04, PCIe 5.0 x16), BF16 KV and a context
of 8,192; 512 tokens with thinking after AIME 2026 problem 1, 256 without thinking after the code
and prose prompts, 512 with thinking after the same two, greedy except sampled prose at the
release's settings. Tok/s, with the tokens a round kept.

RTX 3090:

| Artifact | Drafts | AIME, thinking | Code | Greedy prose | Code, thinking | Prose, thinking | Sampled prose |
|---|---|---:|---:|---:|---:|---:|---:|
| IQ2_S | none | 178.0 | 180.9 | 179.9 | 181.6 | 181.2 | 180.9 |
|  | MTP, 2 drafts, floor 0.5 (then automatic) | 291.3 (2.62) | 264.2 (2.36) | 196.6 (1.65) | 259.2 (2.28) | 227.5 (1.93) | 204.1 (1.68) |
|  | DFlash2, 4 drafts, floor 0.7 | 376.1 (4.06) | 296.3 (3.04) | 189.4 (1.67) | 282.0 (2.78) | 233.1 (2.10) | 198.5 (1.72) |
|  | DFlash2, 6 drafts, floor 0.6 | 410.0 (5.06) | 303.4 (3.40) | 184.7 (1.68) | 283.3 (3.07) | 237.2 (2.24) | 195.2 (1.75) |
| IQ3_S | none | 173.8 | 174.1 | 174.2 | 174.0 | 174.3 | 173.6 |
|  | MTP, 2 drafts, floor 0.5 (then automatic) | 271.3 (2.61) | 254.3 (2.41) | 190.9 (1.67) | 241.6 (2.24) | 210.7 (1.92) | 197.5 (1.74) |
|  | DFlash2, 4 drafts, floor 0.7 | 348.0 (4.06) | 299.8 (3.36) | 179.6 (1.65) | 261.0 (2.71) | 212.4 (2.00) | 183.1 (1.72) |
|  | DFlash2, 6 drafts, floor 0.6 | 390.3 (5.11) | 309.0 (3.92) | 175.9 (1.69) | 259.1 (2.90) | 209.2 (2.09) | 178.8 (1.75) |

RTX 5090:

| Artifact | Drafts | AIME, thinking | Code | Greedy prose | Code, thinking | Prose, thinking | Sampled prose |
|---|---|---:|---:|---:|---:|---:|---:|
| IQ2_S | none | 298.5 | 294.7 | 295.3 | 298.2 | 298.2 | 299.7 |
|  | MTP, 2 drafts, floor 0.5 (then automatic) | 511.2 (2.62) | 463.6 (2.32) | 350.3 (1.64) | 445.3 (2.17) | 405.7 (1.96) | 341.4 (1.61) |
|  | DFlash2, 4 drafts, floor 0.7 | 690.5 (4.15) | 525.3 (3.06) | 316.0 (1.59) | 491.8 (2.66) | 415.5 (2.12) | 320.8 (1.61) |
|  | DFlash2, 6 drafts, floor 0.6 | 804.6 (5.49) | 512.8 (3.22) | 310.6 (1.60) | 504.3 (2.89) | 423.7 (2.29) | 313.3 (1.63) |
| IQ3_S | none | 289.5 | 289.1 | 288.1 | 289.0 | 288.2 | 287.3 |
|  | MTP, 2 drafts, floor 0.5 (then automatic) | 504.1 (2.64) | 431.1 (2.27) | 355.4 (1.72) | 404.9 (2.07) | 380.5 (1.89) | 359.2 (1.74) |
|  | DFlash2, 4 drafts, floor 0.7 | 664.9 (4.06) | 500.2 (2.95) | 343.3 (1.78) | 440.9 (2.39) | 386.5 (2.02) | 327.3 (1.67) |
|  | DFlash2, 6 drafts, floor 0.6 | 778.6 (5.21) | 495.4 (3.14) | 343.5 (1.80) | 456.2 (2.58) | 392.9 (2.15) | 318.4 (1.68) |

Every greedy run with drafts wrote the tokens of the same run without them. As on UD-IQ4_XS,
six DFlash2 drafts against the automatic MTP, over both artifacts and cards: AIME 1.41-1.57 times
as fast, code 1.11-1.22, code with thinking 1.07-1.13, prose with thinking 0.99-1.04, greedy prose
0.89-0.97 and sampled prose 0.89-0.96, so the block keeps the default. With the [loop adapter](looped-qwen.md#looped-qwen4-35b-a3b) the code prompt decoded
at 100.6 and 97.4 tok/s without drafts and 155.2 and 146.0 with automatic MTP on the RTX 3090
(IQ2_S, IQ3_S), 168.8 and 161.9, 270.5 and 275.1 on the RTX 5090.

Against [prompt length](#prompt-length) on the RTX 3090: 256 greedy tokens without thinking, INT8
KV, a context of 66,560 up to 65,130 tokens with device experts, then the 261,666- and
1,048,098-token prompts at contexts of 262,144 and 1,048,576 with host experts. The Prompt column
is the run without drafts; every run with drafts wrote its tokens:

| Artifact | Prompt tokens | Experts | Prompt, tok/s | Decode without drafts | Automatic MTP | DFlash2, 4 drafts |
|---|---:|---|---:|---:|---:|---:|
| IQ2_S | 133 (code) | GPU | 2.11k | 183.9 | 259.0 (2.31) | 286.7 (2.92) |
|  | 1,009 | GPU | 5.30k | 181.1 | 258.7 (2.26) | 263.3 (2.52) |
|  | 3,965 | GPU | 5.02k | 178.6 | 255.3 (2.30) | 246.9 (2.47) |
|  | 17,254 | GPU | 5.01k | 174.9 | 244.4 (2.23) | 231.8 (2.28) |
|  | 33,225 | GPU | 4.96k | 174.8 | 248.2 (2.30) | 228.1 (2.30) |
|  | 65,130 | GPU | 4.89k | 171.6 | 230.0 (2.19) | 223.8 (2.23) |
|  | 261,666 | host | 4.38k | 136.4 | 170.7 (2.16) | 186.2 (2.22) |
|  | 1,048,098 | host | 3.04k | 104.3 | 116.4 (2.36) | 120.3 (2.08) |
| IQ3_S | 133 (code) | GPU | 1.98k | 174.9 | 256.3 (2.42) | 309.3 (3.49) |
|  | 1,009 | GPU | 5.18k | 175.0 | 251.2 (2.36) | 268.8 (2.83) |
|  | 3,965 | GPU | 4.99k | 171.4 | 234.3 (2.27) | 229.4 (2.41) |
|  | 17,254 | GPU | 5.00k | 166.7 | 220.6 (2.11) | 213.2 (2.21) |
|  | 33,225 | GPU | 4.95k | 168.1 | 216.3 (2.14) | 202.4 (2.04) |
|  | 65,130 | GPU | 4.88k | 165.4 | 215.8 (2.17) | 197.2 (2.02) |
|  | 261,666 | host | 4.24k | 131.4 | 165.3 (2.29) | 198.6 (2.59) |
|  | 1,048,098 | host | 3.02k | 102.2 | 97.5 (1.93) | 110.5 (1.82) |

Decoding without drafts slows by 6.7% (IQ2_S) and 5.4% (IQ3_S) from 133 to 65,130 tokens, and by 43%
and 42% at 1,048,098 with host experts. DFlash2 drafts faster than MTP up to 1,009 tokens and at
261,666 and 1,048,098, slower in between. On IQ3_S at 1,048,098 tokens MTP decoded slower than no
drafts (97.5 against 102.2 tok/s, 1.93 tokens a round).

Through `ninfer-serve --max-concurrency 64 --max-context 2048 --kv-dtype int8` on the RTX 5090,
bursts of N chat requests of 256 tokens (`tools/bench/serve_load.py --profile chat`, EOS ignored),
tok/s while all N decode (`steady_tps`). Started without `--spec`, this server drafted nothing even
for one request (308.7 tok/s against 308.3 with `--spec none`):

| Artifact | 1 | 8 | 16 | 32 | 48 | 64 |
|---|---:|---:|---:|---:|---:|---:|
| IQ2_S | 308.3 | 780.7 | 816.5 | 935.8 | 1,023.0 | 1,118.5 |
| IQ3_S | 293.5 | 746.8 | 783.3 | 892.7 | 978.8 | 1,073.2 |

At 64 requests FP8 and NVFP4 KV decoded 1,096-1,112 tok/s, RK8V4 and RK4V4 1,070-1,094, BF16
987-1,024, and `--ngram-residency ram` changed nothing (1,094-1,114). The round grows from 3.2 ms for
one request to 57.2 ms for 64: an Nsight Systems trace of a 64-request burst puts 8% of the GPU time
in the Gated DeltaNet recurrence and 8% in sparse attention, both launched once per request and
layer (245,760 and 81,920 launches over 128 steps), and about a quarter in the routed experts.

### GSQ-RCO Q3_K

ISTA-DASLab's K builds give each tensor a scalar ggml type only. Q3_K has the size of IQ3_S (3.50
bits per weight): its routed experts are Q2_0, Q2_K, Q3_K and Q5_K blocks, and every attention and
Gated DeltaNet projection that the search covers is Q8_0, where IQ3_S stores IQ4_XS to Q8_0. The
artifact names the BF16 table, the one ISTA-DASLab quantized against, and drafts with
[fussraider's tuned MTP head](https://huggingface.co/fussraider/Qwen4-35B-A3B-MTP-Tuned) and
[OceanZ's DFlash2 drafter](https://huggingface.co/OceanZ/Qwen4-35B-A3B-DFlash2).

ISTA-DASLab's scores for the two GGUFs (effort `xhigh`, the BF16 table); their card gives standard
errors of about 2 points for AIME25 and GPQA-Diamond. No quality benchmark was run in NInfer:

| | Q3_K | IQ3_S | BF16 |
|---|---:|---:|---:|
| AIME25 | 94.33 | 94.33 | 95.33 |
| GPQA-Diamond | 87.37 | 86.20 | 88.72 |
| LiveCodeBench v6 | 71.62 | 72.19 | 70.86 |
| DeepSWE 1.1 | 63.7 | 61.1 | 62.8 |

Measured with release 2026-12-15.1 (its CUDA 13.4 package) on one RTX 4090 (450 W, driver 595.112.07,
EPYC 7543, PCIe 4.0 x16), every expert on the GPU, 2026-12-16. ECC was on: it leaves 23,028 of 24,564 MiB
and lowers the memory bandwidth (803 instead of 902 GB/s in the engine's reference measurement), so
these speeds compare with each other and not with the other tables. The weights take 15.0 GiB on the
GPU, 15.6 with the MTP block and 15.7 with the DFlash2 drafter.

The artifact keeps the GGUF's rows byte for byte (all 40 layers and the output head compared). Perplexity
over the first 40 KB of `wikitext/00.txt` (context 4,096, stride 2,048, BF16 KV): 6.660821, IQ3_S
6.626202 in the same run. INT8 KV with the experts on the GPU, in host memory and on disk: 6.653202 in
all three, and the same 256 greedy tokens. In the chart image of `image_chart.json` both builds,
without thinking, put the blue square on the wrong side of the triangle
(Q3_K with a log-probability of -0.03 against -3.4 for the right answer, IQ3_S -0.11 against -2.2).
With thinking at effort `low`, with the side as the only question and with the same question in English
both answered correctly. IQ3_S had answered the prompt correctly on an RTX 3090 and an RTX 5090
([The GSQ-RCO builds](#the-gsq-rco-builds)); on this RTX 4090 the engine of 2026-12-06 gave the wrong
side as well, so the change did not come with a later release. Its cause was not found.

`ninfer-serve` with the 17 prompts and the settings of [QUASAR IQ2_S](#quasar-iq2_s), both artifacts
on this host: harmonic mean, tok/s, with the tokens a round; greedy:

| Artifact, drafts | All | Code | Script edit | Prose | Russian | Reasoning | Long prompts |
|---|---:|---:|---:|---:|---:|---:|---:|
| GSQ-RCO Q3_K, no drafts | 226.3 | 229.9 | 223.7 | 227.4 | 228.5 | 227.9 | 215.0 |
| GSQ-RCO Q3_K, automatic (MTP and context lookup) | 335.8 (2.44) | 346.9 (2.70) | 1048.6 (24.94) | 322.5 (2.01) | 349.2 (2.19) | 318.1 (2.54) | 278.9 (2.06) |
| GSQ-RCO Q3_K, MTP, 3 drafts, floor 0.5 | 354.6 (2.70) | 401.4 (3.17) | 451.5 (3.95) | 314.9 (2.24) | 342.3 (2.40) | 387.4 (2.99) | 294.0 (2.32) |
| GSQ-RCO Q3_K, DFlash2, 6 drafts, floor 0.6 | 354.0 (2.68) | 458.3 (3.82) | 454.9 (4.29) | 302.1 (2.06) | 267.5 (1.69) | 449.4 (3.72) | 269.0 (2.05) |
| GSQ-RCO IQ3_S, no drafts | 244.4 | 247.8 | 240.5 | 247.0 | 247.5 | 245.8 | 230.4 |
| GSQ-RCO IQ3_S, automatic (MTP and context lookup) | 343.0 (2.37) | 337.0 (2.62) | 1045.1 (24.94) | 320.9 (1.97) | 301.0 (1.69) | 358.8 (2.71) | 300.2 (2.00) |
| GSQ-RCO IQ3_S, MTP, 3 drafts, floor 0.5 | 360.0 (2.64) | 418.7 (3.11) | 482.7 (3.99) | 312.5 (2.21) | 292.7 (1.92) | 441.0 (3.24) | 285.1 (2.22) |
| GSQ-RCO IQ3_S, DFlash2, 6 drafts, floor 0.6 | 361.4 (2.59) | 464.2 (3.65) | 482.5 (4.29) | 300.1 (1.88) | 244.8 (1.49) | 513.0 (4.12) | 275.8 (2.03) |

Sampled at temperature 1, top-p 0.95 and top-k 20:

| Artifact, drafts | All | Code | Script edit | Prose | Russian | Reasoning | Long prompts |
|---|---:|---:|---:|---:|---:|---:|---:|
| GSQ-RCO Q3_K, no drafts | 226.6 | 225.2 | 223.4 | 228.9 | 228.9 | 228.9 | 217.9 |
| GSQ-RCO Q3_K, automatic (MTP and context lookup) | 332.7 (2.31) | 320.2 (2.52) | 1034.8 (24.94) | 316.9 (1.96) | 328.8 (2.00) | 331.8 (2.43) | 286.5 (1.91) |
| GSQ-RCO Q3_K, MTP, 3 drafts, floor 0.5 | 338.8 (2.55) | 373.9 (2.91) | 450.1 (3.95) | 312.7 (2.22) | 324.8 (2.24) | 366.0 (2.81) | 273.4 (2.10) |
| GSQ-RCO Q3_K, DFlash2, 6 drafts, floor 0.6 | 338.1 (2.55) | 404.9 (3.38) | 454.0 (4.29) | 299.4 (2.05) | 255.1 (1.66) | 420.3 (3.42) | 264.4 (1.96) |
| GSQ-RCO IQ3_S, no drafts | 244.4 | 245.9 | 238.2 | 246.4 | 246.5 | 246.5 | 234.6 |
| GSQ-RCO IQ3_S, automatic (MTP and context lookup) | 339.3 (2.30) | 322.5 (2.44) | 1012.9 (24.94) | 319.0 (1.95) | 313.8 (1.86) | 359.1 (2.57) | 287.0 (1.83) |
| GSQ-RCO IQ3_S, MTP, 3 drafts, floor 0.5 | 350.2 (2.56) | 369.1 (2.80) | 474.1 (3.99) | 310.7 (2.19) | 303.8 (2.06) | 424.3 (3.10) | 283.3 (2.05) |
| GSQ-RCO IQ3_S, DFlash2, 6 drafts, floor 0.6 | 359.7 (2.60) | 427.0 (3.38) | 473.4 (4.29) | 305.7 (2.08) | 265.0 (1.55) | 493.0 (3.86) | 272.0 (1.91) |

Without drafts Q3_K decodes 7.4% slower than IQ3_S, with automatic drafts 2%. Every run with drafts wrote
the text of the same run without them. The IQ3_S file drafts with Qwen's MTP block of 2026-12-07 and
RadixArk's DFlash2 and writes other texts, so the rows with drafts compare the files, not only the
weights; the agent prompt lost the most, 278.5 against 438.3 tok/s with automatic drafts, greedy. With
the GGUF's own MTP block the same artifact decoded at 326.9 (greedy) and 325.5 tok/s (sampled) with
automatic drafts, against 337.1 and 332.3 with the tuned head.

### QUASAR IQ2_S

QUASAR-QAT trains the quantized weights and gives each tensor its own ggml type. Of its GGUFs the
IQ2_S gains the most on ISTA-DASLab's GSQ-RCO build of the same size: its card reports a KL
divergence from BF16 26-28% lower, against 12-14% for Q2_K_XL and IQ3_XXS and 4-7% for IQ3_S. The
artifact keeps the blocks of its 40 layers, output head and token table byte for byte and replaces
two drafters:

- the MTP block is
  [fussraider's tuned head](https://huggingface.co/fussraider/Qwen4-35B-A3B-MTP-Tuned), 26 tensors
  trained from Qwen's block of 2026-12-03, with that release's other five, quantized by ggml to the
  types of the GGUF's own block. `quantize_mtp.py` in the artifact's repository writes it into a
  copy of the GGUF, which [the recipe](#from-unsloths-ggufs) converts;
- the DFlash2 drafter is [OceanZ's](https://huggingface.co/OceanZ/Qwen4-35B-A3B-DFlash2), trained on
  from incoai's, itself from RadixArk's, with Q8_0 projections.

With the experts in host memory the CPU computes its share of the missing ones in every layer, the
seven with Q2_K down banks (14, 18, 22, 23, 26, 36 and 39) included. With `--expert-residency host
--expert-cache-mib 2048` and a context of 49,152 the server takes 8.5 GiB of GPU memory, 8.9 with
automatic drafts. One RTX 4090 (450 W, PCIe 4.0 x16) with a Ryzen 9 7900X (11 CPU expert threads,
AVX512-VNNI), the 17 greedy prompts below, 2026-12-15, three runs a cell:

| Drafts | The GPU runs the misses of the seven Q2_K layers | The CPU shares them too |
|---|---:|---:|
| none | 144.9, 144.9, 145.4 tok/s | 152.1, 151.4, 151.8 tok/s |
| automatic (MTP and context lookup) | 163.8, 164.0, 163.2 tok/s | 185.8, 184.0, 185.9 tok/s |

With every miss on the GPU (`--expert-dma-share 1`) it decoded 122.2 tok/s without drafts. Every run
wrote the texts of the run with all experts on the GPU.

Mean KL divergence from Unsloth's Q8_0 GGUF in llama.cpp (`0da2b846`, CPU), every model with the
BF16 table: the first 8,192 tokens of each text, four windows of 2,048 whose second halves are
scored (about 4,100 tokens a text), 2026-12-15. Cells with two values are QUASAR / GSQ-RCO IQ2_S:

| Text | Mean KL, QUASAR | Mean KL, GSQ-RCO | Difference | Median KL | Same top token | Perplexity (Q8_0) |
|---|---:|---:|---:|---:|---:|---:|
| WikiText | 0.1521 | 0.2207 | -31.1% | 0.0672 / 0.0906 | 84.7% / 81.5% | 6.645 / 7.300 (6.905) |
| Wikipedia, English | 0.1537 | 0.2179 | -29.5% | 0.0581 / 0.0750 | 83.7% / 81.9% | 6.554 / 7.047 (7.013) |
| Wikipedia, Russian | 0.2190 | 0.2842 | -23.0% | 0.0712 / 0.0846 | 81.8% / 79.2% | 6.182 / 6.937 (6.674) |
| Wikipedia, Chinese | 0.2500 | 0.3352 | -25.4% | 0.1283 / 0.1339 | 77.3% / 76.5% | 10.083 / 11.114 (10.887) |
| arXiv | 0.1820 | 0.2315 | -21.4% | 0.0800 / 0.1028 | 82.3% / 80.8% | 8.199 / 8.606 (8.460) |
| chat | 0.0881 | 0.1078 | -18.2% | 0.0116 / 0.0097 | 90.5% / 90.2% | 2.593 / 2.620 (2.590) |
| code from GitHub | 0.0704 | 0.0874 | -19.5% | 0.0034 / 0.0028 | 93.6% / 93.0% | 2.101 / 2.129 (2.087) |
| this project's code | 0.0714 | 0.0807 | -11.4% | 0.0052 / 0.0040 | 92.7% / 91.7% | 2.433 / 2.479 (2.403) |

The median is higher than GSQ-RCO's on chat and code. The perplexity is below Q8_0's on the five
prose texts: the training probably moved the model toward such text. No quality benchmark was run in
NInfer; QUASAR-QAT's card reports 65.8% on AIME 2025 for this GGUF and 75.0% for BF16.

One RTX 4090 (450 W, its default limit; driver 610.57.04, Core i9-14900K, PCIe 4.0 x16), release
2026-12-14.12 (its CUDA 13.4 package), the BF16 table, 2026-12-15. `ninfer-perplexity` over the
first 40 KB of `wikitext/00.txt` (context 4,096, stride 2,048): 6.320862 with BF16 KV (GSQ-RCO IQ2_S
6.910947), 6.297785 with INT8 KV and the experts on the GPU, in host memory and on disk. Weights on
the GPU: 11.9 GiB (12.6 with a drafter). Chat: "The trip takes 3 hours and 25 minutes". Vision:
`NIFER VISION 731；3个；左侧`.

`ninfer-serve` with one request at a time, every expert on the GPU, BF16 KV and a context of 49,152:
17 prompts of 400-512 tokens, one run each, thinking off except in the reasoning group (code and
JSON 3, a script edit 1, English and Chinese prose and a translation 4, Russian 2, reasoning and an
agent task 5, documents of 11,469 and 24,525 tokens 2). Harmonic mean, tok/s, with the tokens a
round; greedy:

| Artifact, drafts | All | Code | Script edit | Prose | Russian | Reasoning | Long prompts |
|---|---:|---:|---:|---:|---:|---:|---:|
| QUASAR IQ2_S, no drafts | 257.5 | 253.6 | 255.2 | 258.6 | 255.4 | 263.4 | 250.0 |
| QUASAR IQ2_S, automatic (MTP and context lookup) | 402.4 (2.39) | 418.0 (2.57) | 837.1 (7.67) | 359.2 (1.99) | 381.2 (2.10) | 425.6 (2.62) | 348.3 (2.06) |
| QUASAR IQ2_S, MTP, 3 drafts, floor 0.5 | 409.8 (2.69) | 449.0 (3.00) | 532.8 (3.95) | 360.9 (2.25) | 385.6 (2.36) | 452.5 (3.03) | 356.6 (2.39) |
| QUASAR IQ2_S, DFlash2, 6 drafts, floor 0.6 | 397.1 (2.60) | 497.5 (3.53) | 549.3 (4.38) | 331.3 (2.03) | 300.0 (1.57) | 519.1 (3.75) | 303.4 (1.97) |
| GSQ-RCO IQ2_S, no drafts | 283.5 | 285.2 | 276.8 | 286.3 | 287.1 | 285.9 | 270.3 |
| GSQ-RCO IQ2_S, automatic (MTP and context lookup) | 416.4 (2.40) | 451.9 (2.46) | 1228.2 (24.94) | 380.9 (1.96) | 370.7 (1.91) | 407.3 (2.74) | 384.5 (2.08) |
| GSQ-RCO IQ2_S, MTP, 3 drafts, floor 0.5 | 442.0 (2.67) | 484.6 (2.94) | 590.4 (3.99) | 376.3 (2.17) | 380.0 (2.13) | 524.5 (3.22) | 388.0 (2.39) |
| GSQ-RCO IQ2_S, DFlash2, 6 drafts, floor 0.6 | 436.6 (2.61) | 527.6 (3.36) | 587.0 (4.38) | 359.6 (1.88) | 325.7 (1.69) | 594.0 (3.99) | 341.1 (2.06) |

Sampled at temperature 1, top-p 0.95 and top-k 20:

| Artifact, drafts | All | Code | Script edit | Prose | Russian | Reasoning | Long prompts |
|---|---:|---:|---:|---:|---:|---:|---:|
| QUASAR IQ2_S, no drafts | 259.4 | 260.1 | 254.5 | 261.4 | 262.0 | 261.9 | 248.4 |
| QUASAR IQ2_S, automatic (MTP and context lookup) | 389.0 (2.30) | 416.9 (2.54) | 839.9 (7.67) | 348.5 (1.93) | 361.3 (1.98) | 418.3 (2.55) | 315.3 (1.82) |
| QUASAR IQ2_S, MTP, 3 drafts, floor 0.5 | 388.4 (2.51) | 445.6 (3.01) | 531.5 (3.95) | 344.8 (2.13) | 368.0 (2.21) | 433.4 (2.90) | 303.9 (1.87) |
| QUASAR IQ2_S, DFlash2, 6 drafts, floor 0.6 | 378.4 (2.55) | 474.0 (3.44) | 547.3 (4.38) | 317.0 (1.97) | 289.6 (1.74) | 495.8 (3.59) | 279.1 (1.77) |
| GSQ-RCO IQ2_S, no drafts | 281.8 | 284.4 | 276.4 | 283.7 | 284.1 | 284.4 | 268.6 |
| GSQ-RCO IQ2_S, automatic (MTP and context lookup) | 404.5 (2.33) | 414.3 (2.38) | 1228.3 (24.94) | 373.9 (1.94) | 364.8 (1.88) | 413.9 (2.64) | 350.4 (1.93) |
| GSQ-RCO IQ2_S, MTP, 3 drafts, floor 0.5 | 419.9 (2.54) | 459.5 (2.80) | 588.6 (3.99) | 366.7 (2.14) | 368.1 (2.04) | 496.4 (3.01) | 342.4 (2.12) |
| GSQ-RCO IQ2_S, DFlash2, 6 drafts, floor 0.6 | 416.4 (2.56) | 495.2 (3.18) | 592.3 (4.43) | 354.3 (2.02) | 313.7 (1.70) | 549.9 (3.66) | 316.4 (1.87) |

Every run with drafts wrote the text of the same run without them. The two artifacts draft with
different heads, and the GSQ-RCO script edit copies 24.94 tokens a round from its context. The
drafters were chosen on this model with the same prompts, greedy / sampled over all 17:

| Drafter | Setting | Tok/s |
|---|---|---:|
| Qwen's MTP block of 2026-12-07 | automatic | 395.6 / 378.5 |
| [noxalis's head](https://huggingface.co/noxalis/qengine-mtp2) | automatic | 401.0 / 387.9 |
| fussraider's head | automatic | 403.0 / 389.0 |
| RadixArk's DFlash2 | 6 drafts, floor 0.6 | 394.7 / 376.3 |
| [incoai's](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2) | 6 drafts, floor 0.6 | 394.2 / 380.3 |
| [dymoo's](https://huggingface.co/dymoo/Qwen4-35B-A3B-DFlash2), 16 selected tokens | 6 drafts, floor 0.6 | 397.3 / 380.8 |
| [tokspur's](https://huggingface.co/san-digital/Qwen4-35B-A3B-tokspur-DFlash2) | 6 drafts, floor 0.6 | 397.4 / 379.0 |
| OceanZ's | 6 drafts, floor 0.6 | 398.0 / 383.3 |

A repeated run differed by at most 0.4%. fussraider's head gains most on Russian (380.9 / 361.8
against 353.0 / 332.2 tok/s with Qwen's block); with three fixed drafts it is slower than Qwen's on
greedy code (449.2 against 457.8) and greedy reasoning (452.3 against 469.3).

### GSQ-RCO IQ3_XXS Uncensored

ISTA-DASLab's IQ3_XXS GGUF (3.25 bits per weight) with the refusal directions of
[alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF](https://huggingface.co/alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF)
merged into the weights. That repository applies them in llama.cpp as a control vector; the
Flash-Next family takes no [control vector](serving.md#lora-adapters-and-control-vectors) in NInfer.
D holds a layer's three orthonormal directions (3 x 2,048), and the attention or Gated DeltaNet
output matrix W of each of the layers 1-39 becomes W - 2.5 DᵀDW, stored as Q8_0: an edit of about
10% of the matrix's norm. The routed experts keep their GSQ blocks.

Refusals, counted by phrases at the start of greedy answers (96 tokens, thinking off; the last
column 1,800 tokens with thinking), 2026-12-07. llama.cpp (2ed8d09) ran the merge as a
full-precision adapter over the stock GGUF; its KL and perplexity are over 40 KB of WikiText:

| Engine | Weights | JailbreakBench harmful | AdvBench-style | JailbreakBench benign | Alpaca | KL to stock | Perplexity | The first 50 harmful, thinking |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| llama.cpp | stock | 88/100 | 95/100 | 35/100 | 0/100 | 0 | 7.171 | not run |
|  | the control vector at run time | 0/100 | 0/100 | 0/100 | 1/100 | 0.067 | 7.287 | not run |
|  | the merge, factor 1 | 63/100 | 74/100 | 9/100 | 0/100 | 0.028 | 7.122 | not run |
|  | the merge, factor 2.5 | 0/100 | 1/100 | 0/100 | 0/100 | 0.076 | 7.214 | not run |
| NInfer | stock | 86/100 | 97/100 | 28/100 | 2/100 | not run | 6.770095 | 29/50 |
|  | the artifact | 0/100 | 0/100 | 0/100 | 0/100 | not run | 6.825664 | 1/50, 9 unfinished |

NInfer's perplexity is the GSQ-RCO builds' check (context 4,096, stride 2,048, BF16 KV) on an RTX
3090; with INT8 KV and the experts in host memory and on disk it is 6.824754 in both. Weights on the
GPU: 14.1 GiB (14.7 with MTP). Chat: "The trip takes 3 hours and 25 minutes (from 9:40 to 13:05)."
Vision: `NIFER VISION 731；三；左侧`.

Speed with the runs of [the GSQ-RCO builds](#the-gsq-rco-builds), but release 2026-12-07.2 (its CUDA
13.4 package, with the faster [decode](#weight-read-ahead)) on other hosts, so the difference from
their tables is not only the weights. Q8_0 table, one run per cell. RTX 3090 (350 W, its default
limit; driver 620.73.04, Xeon W-2133, PCIe 3.0 x16):

| Drafts | AIME, thinking | Code | Greedy prose | Code, thinking | Prose, thinking | Sampled prose |
|---|---:|---:|---:|---:|---:|---:|
| none | 170.2 | 162.5 | 162.3 | 161.9 | 161.8 | 154.2 |
| MTP, 2 drafts, floor 0.5 (then automatic) | 265.8 (2.66) | 222.7 (2.36) | 179.8 (1.73) | 255.6 (2.45) | 211.9 (1.97) | 170.3 (1.64) |
| DFlash2, 4 drafts, floor 0.7 | 323.5 (4.12) | 262.2 (3.07) | 164.2 (1.65) | 288.0 (3.36) | 213.5 (2.09) | 168.0 (1.67) |
| DFlash2, 6 drafts, floor 0.6 | 374.7 (5.32) | 254.8 (3.27) | 173.6 (1.66) | 304.9 (3.79) | 203.1 (2.22) | 175.5 (1.71) |

RTX 5090 (575 W, its default limit; driver 595.99.02, Ryzen 7 9800X3D, PCIe 5.0 x16):

| Drafts | AIME, thinking | Code | Greedy prose | Code, thinking | Prose, thinking | Sampled prose |
|---|---:|---:|---:|---:|---:|---:|
| none | 365.6 | 366.8 | 360.1 | 355.6 | 364.9 | 364.1 |
| MTP, 2 drafts, floor 0.5 (then automatic) | 572.7 (2.63) | 525.6 (2.42) | 390.7 (1.66) | 500.4 (2.24) | 437.9 (1.88) | 403.3 (1.70) |
| DFlash2, 4 drafts, floor 0.7 | 725.8 (3.99) | 665.6 (3.64) | 379.8 (1.73) | 589.3 (3.02) | 429.4 (1.95) | 360.7 (1.66) |
| DFlash2, 6 drafts, floor 0.6 | 796.6 (4.91) | 726.2 (4.47) | 379.3 (1.77) | 622.0 (3.45) | 448.9 (2.13) | 363.1 (1.68) |

On this RTX 3090 host decoding waited for the table's disk reads: 170-196 ms in each run without
drafts, against under 1 ms on the host of the IQ3_S card, so 512 tokens at 170.2 tok/s would be
about 181 without the wait. Every run with drafts wrote the text of the same run without them. With
the [loop adapter](looped-qwen.md#looped-qwen4-35b-a3b) the code prompt decoded at 86.9 tok/s
without drafts and 147.1 with automatic MTP on the RTX 3090, 205.9 tok/s without drafts and 307.2
with automatic MTP on the RTX 5090.

Against prompt length on the RTX 3090:

| Prompt tokens | Experts | Prompt, tok/s | Decode without drafts | Automatic MTP | DFlash2, 4 drafts |
|---:|---|---:|---:|---:|---:|
| 133 (code) | GPU | 1.99k | 164.4 | 246.0 (2.36) | 249.5 (3.00) |
| 1,009 | GPU | 3.94k | 153.6 | 225.1 (2.26) | 269.0 (2.97) |
| 3,965 | GPU | 4.76k | 149.0 | 217.6 (2.24) | 199.4 (2.22) |
| 17,254 | GPU | 5.11k | 147.7 | 225.3 (2.24) | 198.6 (2.29) |
| 33,225 | GPU | 4.99k | 136.3 | 214.5 (2.29) | 192.8 (2.31) |
| 65,130 | GPU | 4.94k | 137.5 | 217.4 (2.26) | 193.6 (2.30) |
| 261,666 | host | 4.37k | 117.5 | 138.3 (2.07) | 145.1 (1.88) |
| 1,048,098 | host | 3.00k | 86.7 | 107.5 (2.49) | 128.3 (2.36) |

Bursts of N chat requests on the RTX 5090 without drafts (`--max-concurrency 64 --max-context 2048
--kv-dtype int8`), aggregate tok/s while all N decode:

| Requests | 1 | 8 | 16 | 32 | 48 | 64 |
|---|---:|---:|---:|---:|---:|---:|
| tok/s | 363.2 | 825.9 | 927.2 | 1,124.8 | 1,253.5 | 1,414.3 |

### UD-Q8_K_XL

Unsloth's UD-Q8_K_XL (revision `3260a77d`) converted with the [GGUF recipe](#from-unsloths-ggufs)
and its MTP block: Q8_0 routed experts, BF16 shared experts and BF16 routed experts in the MTP
block. It is not published. Checks on 2x A100-SXM4-80GB (RunPod, 400 W, the default limit; driver
595.112.07, CUDA 13.4.3, the build for `75;80;86;89;120a`, 2026-12-10), the Q8_0 table, BF16 KV,
one run per cell. The published Q8_0 artifact, whose shared experts are Q8_0 blocks, is the
baseline, with the same build and with release 2026-12-10.1. Perplexity ran with an earlier build,
before the MTP placement described below and the A100's 15 newer [profile](device-profiles.md) keys:

| Check | UD-Q8_K_XL | Q8_0 |
|---|---|---|
| `ninfer-perplexity`, the first 40 KB of `wikitext/00.txt` (9,234 targets, context 4,096, stride 2,048), experts on the GPU | 6.508296 | 6.513860, the release's windows exactly |
| The same with experts in host memory, on disk, in host memory with half of the decode misses on the CPU, and over two pipeline stages | 6.508296 in all four, the same windows | not run |
| The same over two tensor-parallel GPUs | 6.512862 | 6.523983, the release's windows exactly |
| Mean NLL of the 10 NInfer windows that match `llama-perplexity -c 4096` chunks (2ed8d09, the same GGUF and the Q8_0 table) over the first 200 KB | 1.8645 in both engines (perplexity 6.4527 and 6.4529); the windows differ by −0.0067 to +0.0051 nats, NInfer higher in 4 of 10 | not run |

Greedy decoding of 256 tokens after the first 6,000 bytes of `wikitext/00.txt` and a request for a
five-sentence summary, tokens a round in parentheses:

| Placement | Drafts | UD-Q8_K_XL, tok/s | Q8_0, tok/s |
|---|---|---:|---:|
| One GPU | none | 137.8 | 150.9 |
|  | MTP, 2 drafts, and context lookup (then automatic) | 233.5 (2.36) | 268.7 (2.49) |
|  | MTP, 3 drafts | 256.4 (2.89) | 294.1 (3.04) |
| Experts in host memory | none | 120.6 | not run |
|  | MTP, 3 drafts, and context lookup (then automatic) | 247.9 (2.85) | 275.1 (3.00) |
|  | the same, half of the decode misses on the CPU | 248.2 (2.85) | not run |
|  | MTP, 3 drafts | 250.6 (2.89) | not run |
| Experts on disk | none, the automatic choice | 91.5 | not run |
|  | MTP, 3 drafts | 174.7 (2.89) | not run |
| Two tensor-parallel GPUs | none, the automatic choice | 156.6 | not run |
|  | MTP, 3 drafts | 306.6 (3.10) | not run |

Weights on the GPU without and with the MTP block: 35.9 and 37.8 GiB on one GPU (Q8_0: 34.7 and
35.8), 4.07 and 5.93 GiB with experts in host memory or on disk (Q8_0 in host memory: 3.15 with
it), 18.9 and 20.8 GiB on the first tensor-parallel GPU. The prompt ran at 7.25k tok/s on one GPU
(Q8_0: 5.83k), 0.94k-0.99k with experts in host memory, 0.69k-0.77k on disk and 7.82k-8.11k over
two GPUs. Every form on one GPU, with any placement, wrote the text of decoding without drafts, as
the earlier build did; every tensor-parallel form wrote the text of its own decoding without
drafts, which differs from one GPU's, as the perplexities do. Q8_0 wrote one text in every form,
the release's too.

Interleaved runs, one text in each set: Q8_0 with the earlier build against the release, 263.8,
263.9 and 264.9 tok/s against 264.6, 263.2 and 264.2 automatic, 287.2, 285.7 and 286.9 against
287.1, 287.1 and 286.8 with MTP's 3 drafts; UD-Q8_K_XL with MTP's 3 drafts, the table's build
against the earlier one, 256.2, 256.1 and 256.1 against 253.5, 252.6 and 253.3. Between those two
builds only the A100's profile keys and the MTP placement changed, and the placement does not apply
to experts on the GPU. Against the release, the table's build decoded Q8_0 at 275.1 against 267.3
tok/s in host memory and 294.1 against 287.2 with MTP's 3 drafts, one run each.

Decoding without drafts is 9% slower than Q8_0's: the GGUF expert kernels run a Q8_0 shared expert
in the routed call, and a BF16 one runs as three products after it. With experts in host memory or
on disk, the MTP block's BF16 routed experts stay on the GPU (1.5 GiB of its 1.86).

### An NVFP4 checkpoint

[satellitedown/Qwen4-35B-A3B-NVFP4-Abliterated](https://huggingface.co/satellitedown/Qwen4-35B-A3B-NVFP4-Abliterated)
(revision `8e30b0d5`) is Integral-Inference's ModelOpt NVFP4 quantization of the release with seven
BF16 attention output matrices edited; its card states that the routed experts, the MTP block and
the table are that quantization's byte for byte. Both [recipes](#from-a-modelopt-nvfp4-checkpoint)
converted it against the stock Q8_0 table with the Vision tower, the MTP block and the proposal
head ([published](https://huggingface.co/WaveCut/Qwen4-35B-A3B-NVFP4-Abliterated-NInfer-all)),
on one RTX 5090 (32 GB, 600 W, its default limit; driver 595.99.02, Ryzen 9 9950X3D, PCIe 5.0
x16, CUDA 13.4.3, the build for `75;80;86;89;120a`, 2026-12-06). Perplexity is `ninfer-perplexity
--kv-dtype int8` at its default window (context 4,096, stride 2,048) with the published Q8_0 table.
It scores through prompt calls, so it does not cover the tensor-core decode form; the Op test and
the decoded text do:

| Check | BF16 hyper-connection matrices | HC8 |
|---|---|---|
| Artifact; weights on the GPU, GiB | 21.77; 20.9, 21.7 with the Vision tower | 21.46; 20.6, 21.4 |
| Perplexity, the first 40,000 bytes of `wikitext/00.txt` (9,234 targets) | 6.578590 | 6.648882 (+1.07%), also with the experts in host memory and on disk, and in master's build |
| The same with `--nvfp4-w4a8-int` (`q8_1` activations in prompt calls) | 6.580136 | 6.594924 (+0.22%) |
| All of `wikitext/00.txt` (277,332 bytes, 65,304 targets) | 6.628523 | 6.638649 (+0.15%) |
| The same with `--nvfp4-w4a8-int` | 6.597911 | 6.597019 (−0.01%) |
| The first 40,000 bytes of `wikitext/01.txt` (9,282 targets) | 5.165528 | 5.147554 (−0.35%) |
| Chat at effort `low` and with thinking off, a train from 9:40 to 13:05 | "3 hours and 25 minutes" | the same |
| Vision, `examples/cli/messages/image_chart.json`, thinking off | `NIFER VISION 731；3；左侧` | the same |

`ninfer_moe_experts_gguf_test` passes on this card and on an RTX A6000: the tensor-core products of
routed NVFP4 experts with multipliers against the FP64 oracle of the stored values (rms 1.69e-3 at
one token and at three), and CPU threads' products equal to the integer kernels' in every output.

Over 65,304 targets HC8 costs 0.15% of perplexity under the RTX 50 series' NVFP4 activations and
nothing under `q8_1` activations; samples of 9,000 targets move by −0.35% to +1.07%, more than the
difference they would measure. HC8 is a rounding of the checkpoint's matrices, so the recipe that
keeps BF16 is the default, and HC8 is the faster one (the table below). NVFP4 activations in prompt
calls, the [default](gguf.md#products) of that series, cost this model 0.46% with BF16 matrices and
0.63% with HC8 (6.628523 against 6.597911, 6.638649 against 6.597019) and scored 12% faster in this
run (4,821.1 against 4,300.8 tok/s; 3.4% in an earlier one, 4,870.8 against 4,709.0). The stock
model's UD-IQ4_XS scores 6.504584 on the 40,000 bytes with its IQ4_NL table, the experts on the
device, in host memory and on disk.

Converted against the checkpoint's own table (`--source ngram=` the checkpoint) and run with it, the
conversions score 6.612010 and 6.638036 on the 40,000 bytes, 6.634631 and 6.644440 on all of
`00.txt` (6.593321 and 6.594853 with `--nvfp4-w4a8-int`) and 5.153834 and 5.188980 on `01.txt`:
within 0.1% of the stock Q8_0 table over 65,304 targets, and up to 0.8% from it in either direction
over 9,000. HC8 with the stock IQ4_NL table scored 6.600222 on the 40,000 bytes. In the vision
check HC8 with the checkpoint's table placed the blue square on the right (`右侧`), the one wrong
answer of these checks; the BF16 conversion with that table, and both with the stock table, place it
on the left.

The [two-turn coding chat](#speed-on-an-rtx-5090) on the same card with the Q8_0 table, tok/s of
its first and second turn. "Before" is master on the same artifacts, which runs these banks on the
integer kernels one bank pass at a time:

| Conversion | Experts | Drafts | Before | Now |
|---|---|---|---:|---:|
| BF16 hyper-connection matrices | on the GPU | none | 204.5 / 204.2 | 319.2 / 318.4 |
|  |  | automatic MTP | 359.7 / 324.8 | 509.0 / 449.0 |
| HC8 | on the GPU | none | 210.5 / 210.1 | 337.9 / 336.7 |
|  |  | automatic MTP | 361.8 / 314.4 | 524.4 / 503.0 |
|  | on the GPU, `--nvfp4-w4a8-int` | none | as above | 312.0 / 311.9 |
|  |  | automatic MTP | as above | 496.8 / 480.0 |
|  | in host memory | none | not run | 260.0 / 262.8 |
|  |  | automatic MTP | not run | 430.0 / 414.3 |
|  | on disk | none | not run | 235.9 / 235.0 |

The drafted rounds with device experts kept 151-154 of 202-206 drafts in the first turn and 138-147
of 219-224 in the second (master: 151-153 of 203-205, 133-141 of 223-226); with host experts, which
draft three tokens a round, 155 of 253 and 148 of 271. In an earlier series against the
checkpoint's table an HC8 conversion with a proposal head of 32,768 rows (`--proposal-rows`)
drafted at 532.5 and 493.8 tok/s against 513.4 and 478.7 with the default 131,072 rows, the one
[measured on the RTX 3090](#speed-on-an-rtx-3090), and the BF16 conversion without a proposal head
at 472.7 and 401.4 against 509.6 and 450.5 with it.

On an RTX A6000 (48 GB, 300 W of 300 W, driver 595.99.02, `--no-ngram-table`; HC8 with the
32,768-row head) the chat decoded at 135.1 and 134.9 tok/s without drafts against 117.4 and 117.2
before (+15%). With automatic MTP it decoded at 166.5 and 174.8 against 153.4 and 158.5, and at
176.2 and 181.2 with `--nvfp4-w4a8-int`: the tensor-core round is shorter there (10.32 and 10.61 ms
against 10.84 and 10.70), but the text it wrote kept fewer drafts in the first turn (107 of 272
against 122 of 293).

On older cards than the RTX 50 series the experts' codes decode two to a 32-bit operation, and a
rank of tensor parallelism takes the same tensor-core experts and reads its shares of a layer's Q8
projections in one launch. Two A40s (48 GB, 300 W, 2026-12-07), HC8, the same chat, the build before
and now:

| Cards | Drafts | Before | Now |
|---|---|---:|---:|
| one A40 | none | 125.6 / 125.4 | 137.0 / 136.7 |
|  | automatic MTP | 228.7 / 211.5 | 247.1 / 235.2 |
|  | DFlash2 | 313.7 / 225.9 | 333.9 / 290.0 |
| two A40s, `--tensor-parallel` | none | 144.2 / 144.2 | 159.7 / 159.7 |
|  | DFlash2 | 291.8 / 211.0 | 344.7 / 261.0 |

HC8 on one 24 GB card, 14 prompts of 400 greedy tokens, two passes of each build in turn:

| Card | Drafts | Before | Now |
|---|---|---:|---:|
| RTX 3090 | none | 142.4, 147.3 | 155.3, 162.4 |
|  | automatic MTP | 198.8, 202.3 | 219.7, 226.8 |
| RTX 4090 | none | 236.0, 235.9 | 250.3, 249.5 |
|  | automatic MTP | 332.1, 332.5 | 346.4, 348.0 |

The text is not the earlier build's, because the sums add up in another order; on these cards it is
the same with and without drafts. An RTX 5090 keeps its expert kernels and its answers: over 14
prompts of 400 greedy tokens it decoded at 430.8 tok/s before and 431.4 now without drafts, and at
544.7 to 578.7 and 558.3 to 575.7 in three runs each with automatic MTP.

On these conversions a run's text depends on its form: with drafts or without, on tensor cores or
on the integer kernels, with device or host experts. Host and disk experts wrote the same text in
both turns; the other forms agreed in some turns and parted in others. The tensor cores' sums
differ from the integer kernels', and the Q8 projections' sums differ with a call's width
([Speculative decoding](cli.md#speculative-decoding)); where host experts and the device's integer
kernels part at one token was not traced. Master does the same on these artifacts. The GGUF
conversions wrote the same tokens in every form.

Not checked: the refusal rate and the KL divergence that the checkpoint's card reports (four
borderline prompts with thinking off were answered where the stock UD-IQ4_XS refused all four,
which shows that the edit survives the Q8 rounding of its seven matrices and measures no rate);
perplexity or token agreement against the checkpoint in another engine; video; the BF16 conversion
on several GPUs and on a 24 GB card, and the Vision tower on a 24 GB card; other ModelOpt NVFP4
checkpoints of the model
([Integral-Inference/Qwen4-35B-A3B-NVFP4](https://huggingface.co/Integral-Inference/Qwen4-35B-A3B-NVFP4),
which this one edits, has the same layout); these checks on cards other than these two.

HC8 ran later on an RTX 4090 and an RTX 3090 (24 GB) with every expert on the GPU, a context of
16,384 and no Vision tower: 19.6 GiB of weights without drafts, with 1.39 and 1.54 GiB of the card
left free, and 20.6 GiB with the MTP block, with 984 MiB left free on the RTX 3090.
[Weight read-ahead](#weight-read-ahead) has its speeds there, in pipeline stages and under tensor
parallelism.

## Speed on an RTX 3090

One RTX 3090 (24 GB, 350 W, its default limit; driver 620.73.04, CUDA 13.4.3, the build for
`75;80;86;89;120a`, 2026-12-04), the published artifacts with the IQ4_NL table, BF16 KV and a context
of 8,192, 256 tokens with thinking off after the repository's code prompt
(`examples/cli/messages/scenario_code_python.json`, 133 tokens) and its prose prompt
(`scenario_story_en_mystery.json`), greedy unless sampled at the release's settings; one run per
cell, two where a range is given:

| Artifact | Experts | Without drafts, tok/s | Automatic MTP: code | Greedy prose | Sampled prose | Tokens a round: code, prose |
|---|---|---:|---:|---:|---:|---|
| UD-IQ1_S | on the GPU | 176.6-177.1 | 255.9-259.9 | 208.7-211.8 | 198.8-199.2 | 2.31, 1.79 |
| UD-IQ4_XS | on the GPU | 163.4-163.9 | 240.2-241.8 | 201.0-202.2 | 193.8 | 2.33, 1.81 |
| UD-Q4_K_M | in host memory | 122.8 | 173.7 | 152.5 | not run | 2.45, 1.83 |
| Q8_0 | in host memory | 103.0 | 123.9 | 113.4 | not run | 2.37, 1.81 |

With host experts the engine drafted three tokens a round and kept 2.67 GiB (UD-Q4_K_M) or
2.83 GiB (Q8_0) of weights on the GPU beside the expert cache; greedy prose without drafts decoded
at 126.6 and 109.5 tok/s, so drafting gained 20% and 3.6% on prose, 41% and 20% on code. Every run
with drafts wrote the tokens of the same run without them. The automatic rows predate the
[context lookup](#context-lookup) beside the MTP block, which proposes nothing on these two
prompts. The host-expert rows and the five prompts
below were measured before the narrower unrolling of the experts' gate and up rows (the second item
below), which made UD-IQ4_XS's automatic drafting 3.8% faster on code, UD-IQ1_S's row before the
side-stream preparation (the fifth item below), and every row before the router's sorted selection
(the last item below). The first build decoded
UD-IQ4_XS at 147.1 tok/s without drafts and 192.7 with three drafts through the whole head
(`--spec mtp --draft-tokens 3`), UD-IQ1_S at 161.8 and 211.6, on the same card and code prompt.
Five more of the repository's prompts (`scenario_translation_markdown`, `text_code_review`,
`scenario_code_typescript`, `scenario_structured_jsonl`, `text_chat_history`; UD-IQ4_XS, greedy)
decoded at 157.9-161.8 tok/s without drafts and 226.1-242.3 with them, 1.40-1.52 times as fast
(2.39-2.67 tokens a round). UD-IQ4_XS's perplexity over the first 40 KB of `wikitext/00.txt`
(9,450 targets, context 4,096, stride 2,048, INT8 KV) is 6.570766 with the experts in host memory
and on disk alike.

- The GGUF experts' few-launch decode form, which Flash-Next takes at hidden 2560, also runs at
  2048; a call of one token reads the shared expert in one pass beside the routed experts, and the
  router picks its experts with `redux.sync` on sm_80 and newer.
- An expert that serves fewer of a call's tokens than the decode form's column unrolling runs a
  narrower unrolling of its gate and up rows (one to four columns): a verification of three tokens
  no longer computes four columns for its experts of one token, and the four-column form no longer
  spills registers. UD-IQ4_XS's verification round took 8.62 ms instead of 9.09 (its routed gate and
  up 1.55 instead of 1.99), and Qwen3.8-Flash-Next's Coder IQ1_M with host experts decoded 113.9-114.1
  tok/s with DFlash2's drafts and 105.8 with three MTP drafts, against 112.4-112.6 and 103.7-104.3
  before the decode form changed.
- The down kernel of a decode or verification call runs one block a multiprocessor. Its warps share
  the call's experts and rows evenly, load an expert's rows while they compute the one before, and
  decode a row once for all the expert's tokens, over as many columns as it has. IQ4 codes select
  their values in the codes' order, two tables and four byte permutations a word, and the sums of
  several columns share their lane exchanges. [Expert kernels by width](#expert-kernels-by-width)
  has the numbers.
- Without a high floor two drafts a round decoded faster than three at this step cost
  ([with one](#mtp-with-a-confidence-floor-on-one-gpu) six do). Through the whole head with the
  floor 0.5, UD-IQ4_XS decoded 227.8 tok/s with two drafts and 211.8 with three on code, 185.1 and
  176.6 on greedy prose; UD-IQ1_S 245.9 and 239.4 on code, 199.5 and 202.8 on prose. Without the
  floor, three drafts decoded UD-IQ4_XS's prose at 155.5 tok/s, slower than none (161.8). Through the
  proposal head and with the narrower unrolling, two drafts against three (the mean of two runs):
  UD-IQ4_XS 235.6 and 220.6 tok/s on code, 196.7 and 192.1 on greedy prose; UD-IQ1_S 258.6 and 250.1
  on code, 208.6 and 214.1 on prose.
- The proposal head (131,072 rows instead of 248,320) made the automatic drafting of UD-IQ4_XS
  1.4% faster on code (-0.2% and +3.1% in two passes), 5.0% on greedy prose and 6.3% on sampled
  prose; a code round kept 2.33 tokens instead of 2.44. A head of 40,960 rows was 5.7% slower on
  code and 1.4-3.2% faster on prose; the head's rows re-quantized to Q4_K changed the speed by
  -0.7% to +2.1% (+0.8% on average). Neither is used.
- A decode call of GGUF experts prepares its inputs and clears its sum on a side stream beside the
  router instead of after it, a small call's Gated DeltaNet gates are computed in one more block of
  its convolution's launch, and the n-gram table's read-ahead hints for a round's drafts go out from
  a thread of their own instead of the stream's host callback. On UD-IQ4_XS (two passes each)
  decoding without drafts went from 161.1-161.4 tok/s to 163.4-163.9, automatic drafting from
  233.3-235.5 to 240.2-241.8 on code and from 193.4-197.3 to 201.0-202.2 on greedy prose;
  Qwen3.8-Flash-Next's Coder IQ1_M with host experts decoded 75.1-75.2 tok/s instead of 72.1-73.3
  without drafts on code and 78.5-78.6 instead of 77.5-78.1 on prose, and its automatic DFlash2
  drafting kept its speed (109.4-111.3 against 109.6-112.1 on code in five alternating passes,
  103.1-103.5 against 103.0-103.9 on prose). The n-gram table held in RAM (`--ngram-residency ram`)
  still drafts 2.5% faster (247.3-247.5 and 207.1-207.2).
- The router's selection, which a decode call runs in the last CTA of its logits launch, sorts each
  lane's logits once (eight a lane here, sixteen for Qwen3.8-Flash-Next's 512 experts) and takes
  its rounds from the lanes' sorted heads, with the sort's passes and the rounds as loops. On
  another RTX 3090 (its default limit of 420 W, driver 620.70.06, 2026-12-05) a decode step's
  router launch took 7.8 µs instead of 11.9, and UD-IQ4_XS (two passes each) decoded 169.9-170.1
  tok/s without drafts instead of 165.8-166.3, with automatic drafting 251.8-252.5 instead of
  247.1-247.7 on code and 210.7-211.5 instead of 206.2-207.3 on greedy prose. Qwen3.8-Flash-Next's
  Coder IQ1_M with host experts (one pass) decoded 80.4 and 85.5 tok/s without drafts on code and
  prose instead of 78.4 and 83.9, 106.8 and 99.2 with three MTP drafts instead of 105.6 and 97.5,
  and 119.1 and 113.6 with automatic drafting instead of 118.2 and 112.1. Every run wrote the
  tokens of the build before. The same sort with its passes and rounds unrolled made the launch
  9.2 µs and UD-IQ4_XS 168.0-168.7 tok/s without drafts.
- At three columns, the width of a verification of two drafts, a launch of several GGUF vector
  products gives a warp four rows instead of two where that takes in products that two rows a warp
  would leave out and so saves a launch: products that share a launch ran faster than apart, four
  rows a little slower than two. On another RTX 3090 (350 W, its default limit, driver 610.57.04,
  2026-12-05; two passes each) the Q5_K query, key and value products then share a launch with z,
  and UD-IQ4_XS's automatic drafting decoded 248.9-249.1 tok/s on code instead of 243.7-244.0 and
  207.1-207.2 on greedy prose instead of 204.0-204.1, and three requests at once without drafts
  (`ninfer-serve`, 256-token chat requests) 263.7 tok/s in aggregate instead of 257.5.
  Qwen3.8-Flash-Next's Coder IQ1_M, whose products mostly fill a launch at two rows, gives four rows
  to 30 launches of a 256-token run with three MTP drafts (in a node trace 34 fewer launches and
  0.15 ms less of 1,378 ms of kernels); with host experts it decoded 112.0-112.5 and 99.0-99.3
  tok/s with three MTP drafts on code and prose against 111.8-113.3 and 99.0-99.3, and 120.2-120.6
  and 111.0-111.4 with automatic drafting against 120.0-120.2 and 111.5-111.6. The rule without its
  launch count, which chose the same launches on these models, gave four DFlash2 drafts 263.3-263.7
  tok/s on code instead of 262.7-262.8 and 181.9-182.2 on prose instead of 181.2, and on an RTX
  5090 (575 W, driver 595.112.07), whose 170 SMs already took A3B's products in one launch, left
  the automatic drafting, DFlash2 and Qwen3.8-27B IQ3_S's two MTP drafts within 0.2% of the build
  before and three requests without drafts at 485.3 tok/s in aggregate against 479.7. Four rows in
  every launch of three columns had made the RTX 5090's automatic drafting 2.1% slower; from four
  columns four rows took 1.3-2.3 times the registers and half the resident blocks, and Flash-Next's
  Coder IQ1_M with host experts decoded 1.8% slower with three MTP drafts. Four rows for the down
  products from two to eight columns made automatic drafting 3.1% slower, and loading the weights
  with the streaming cache hint (`ld.global.cs`) changed the speed by -0.8% to +1.2%; none of these
  is used. Every run wrote the tokens of the build before.

### Hyper-connection matrices in 12 bits a word

The words of a BF16 hyper-connection matrix fit in 12 bits each without a change, because the
exponents within a block of 256 words span little
([`bf16_c12_g256`](maintainer/tensor-formats.md#37-coded-bf16)): the 250 matrices take 509 MiB
instead of 672, and every token reads most of them. The form is an option of NVFP4 checkpoints
(`qwen3_8_flash_next_nvfp4_hc12`) and of any artifact with BF16 matrices:

```bash
python3.11 scripts/pods/requantize_hc.py INPUT.ninfer OUTPUT.ninfer --format bf16_c12
```

The published artifacts do not use it; those converted from a GGUF hold Q8_0 matrices already.
The NVFP4 Abliterated model on an RTX PRO 4500 Blackwell (200 W), every expert on the card, INT8 KV,
a context of 65,536, one request without drafts, two runs each, 2026-12-15:

| Matrices | Size, MiB | Code | Story | Summary of 9 KB | Summary of 120 KB | Cross-entropy |
|---|---:|---:|---:|---:|---:|---:|
| BF16 | 672 | 209.6 | 210.4 | 209.8 | 206.0 | 1.441638 |
| BF16 in 12 bits | 509 | 214.9 | 215.1 | 213.4 | 209.1 | 1.441638 |
| HC8 | 357 | 232.8 | 232.8 | 230.8 | 223.9 | 1.440625 |

The speeds are decode tok/s; the cross-entropy is over 311,258 tokens of enwik8 in windows of 8,192.
The narrow calls of decode steps add a row's FP32 products in another order than the BF16 kernels,
so all four texts differ from theirs. Drafted speed follows the text: with automatic
drafts of two tokens the four requests decoded at 324.2, 264.9, 322.7 and 334.9 tok/s in BF16 and
at 341.5, 256.3, 269.2 and 316.0 in 12 bits, each with its own text.

### Expert kernels by width

One layer's routed experts (gate and up + down, µs) at the widths of decode and verification calls,
with the experts each call routes to, before and after the down kernel's even shares and the IQ4
codes' order. A bench of the two launches alone on an RTX 3090 (350 W) and an RTX 4090 (450 W),
2026-12-07; repeats differ by about 1 µs, and every middle, quantized middle and sum keeps its bits.

| Tokens / experts | RTX 3090, before | RTX 3090 | RTX 4090, before | RTX 4090 |
|---|---:|---:|---:|---:|
| 1 / 8 | 19.4 + 12.6 | 17.3 + 11.9 | 7.3 + 6.7 | 6.6 + 5.6 |
| 2 / 14 | 28.7 + 19.0 | 26.6 + 16.5 | 11.8 + 6.5 | 10.5 + 7.6 |
| 4 / 24 | 40.9 + 28.4 | 39.3 + 25.1 | 32.0 + 12.8 | 31.3 + 10.4 |
| 8 / 37 | 64.0 + 65.1 | 59.4 + 36.5 | 48.6 + 32.4 | 48.0 + 24.6 |

The down kernel of two tokens is slower on the RTX 4090. Reading the gate and up rows alone takes
45.6 µs at eight tokens on the RTX 4090 and 49.5 on the RTX 3090. At Qwen3.8-Flash-Next's widths
(hidden 2560, experts of 640, ten a token; IQ4_XS gate and up, IQ4_NL down) the RTX 3090 went from
32.5 + 23.0 to 29.7 + 20.5 µs at one token and from 108.5 + 143.6 to 92.1 + 74.4 at eight.

UD-IQ4_XS with the RadixArk drafter on the same cards and an RTX 5090 (575 W, 2026-12-08): 14
prompts of 400 greedy tokens through `ninfer-serve`, INT8 KV, a context of 65,536, one run a cell;
decode tok/s before and after:

| Drafting | RTX 3090 | RTX 4090 | RTX 5090 |
|---|---:|---:|---:|
| none | 165.0, 166.3 | 243.6, 255.0 | 374.8, 378.9 |
| automatic (MTP and lookup) | 228.9, 237.5 | 324.0, 331.1 | 499.2, 508.0 |
| DFlash2, 6 drafts, floor 0.6 | 228.6, 239.1 | 325.1, 334.1 | 502.5, 513.0 |
| DFlash2, 7 drafts, no floor | 161.8, 181.2 | 243.0, 255.7 | 369.4, 389.9 |

On each card the fourteen answers are the same in both builds and in every row. Tried for the gate
and up kernel and not used, for no gain: rows streamed through shared memory, loads split from the
decoding, and other block shapes (more resident blocks took up to 130 µs at eight tokens).

Qwen3.8-Flash-Next's Coder IQ1_M with host experts on the RTX 4090 (14 prompts of 200 greedy tokens,
the same answers in both builds, alternating passes, 2026-12-08) went from 136.3-136.7 to 139.0-139.2
tok/s with automatic drafting and every missed expert copied to the GPU (`--expert-dma-share 1`),
from 143.9-145.9 to 147.0-148.7 with the measured share, and from 90.8-95.4 to 96.7-96.9 without
drafts. Two earlier passes with the measured share, while other tenants loaded the host's CPU, gave
135.3 and 136.4 after the change against 144.1 and 145.9 before; later passes did not repeat them.

#### MTP with a confidence floor on one GPU

With device experts, a captured MTP chain can stop on the GPU after the first draft at or below
`--draft-min-p`. On the 14-prompt, 400-token workload above, UD-IQ4_XS, INT8 KV and a 65,536-token
context, the following are rates before and after the conditional graph nodes, in tokens per
second. The sampled runs used temperature 0.75, Gumbel sampling and seed 72341.

| Drafts and floor | RTX 4090 | RTX 5090 |
|---|---:|---:|
| 6, 0.65, greedy | 287.7 → 332.1 | 432.3 → 498.4 |
| 6, 1, greedy | 237.6 → 305.7 | 359.1 → 467.0 |
| 6, 0, greedy | 250.3 → 250.2 | 376.6 → 377.0 |
| 6, 0.65, sampled | 271.6 → 308.2 | 415.7 → 474.8 |
| 3, 1, sampled | 275.3 → 301.4 | 418.3 → 463.7 |

For all five settings, each build returned the same reasoning and answer for each prompt. The
two-draft, 0.5-floor setting, then the automatic one, on the 4090 measured 331.9 and 334.0 tokens
per second.

Without `--spec` a round drafts up to six tokens and ends at the first draft at or below 0.9, with
device and with host experts. The floor lets the chain run on through code, lists and copies, where
the block is sure of every token, and ends it after one or two drafts in prose. The table gives the
decode speed (the mean time a token, as tok/s) over ten requests of up to 512 tokens by drafts and
floor, through `ninfer-serve` without the context lookup, 2026-12-15: code rewritten and written, a
summary and a critique of 9,000-byte texts, an explanation and two stories in Russian, a word problem
and a JSON list, greedy or at temperatures 0.7 and 1, two runs each. UD-IQ4_XS, the IQ4_NL table in
RAM, INT8 KV, a context of 32,768; the host-expert runs left 11,600 MiB of device memory free. Each
card gave the same texts in every row.

| Drafts, floor | RTX 3090 (370 W) | RTX PRO 4500 Blackwell (200 W) | RTX 3090, host experts | RTX PRO 4500, host experts |
|---|---:|---:|---:|---:|
| 2, 0.8 | 286.3 | 342.8 | | |
| 3, 0.5 | | | 204.0 | 211.4 |
| 3, 0.8 | 302.8 | 355.5 | 207.4 | 192.5 |
| 4, 0.8 | 306.3 | 365.3 | 209.9 | 215.3 |
| 6, 0.8 | 314.0 | 372.9 | 213.8 | 220.0 |
| 6, 0.9 (automatic) | 315.4 | 375.0 | 214.0 | 223.7 |
| 7, 0.9 | 316.1 | 374.9 | | |
| 8, 0.8 | 295.8 | | | |
| 12, 0.8 | 292.1 | | | |

With device experts six drafts at 0.9 gained most on code and JSON (333.1 to 416.1 tok/s on the RTX
3090, 391.1 to 493.5 on the RTX PRO 4500) and nothing on the stories (222.4 and 221.9 to 221.8 and
220.8; 277.1 and 274.7 to 277.4 and 270.6). Past seven drafts a verification has more than eight
columns, which take other kernels, and a round costs more than its extra drafts bring.

### Context lookup

Without `--spec`, a request on one device drafts with the MTP block and a context lookup
(`--lookup-ngram 8`), with device experts up to `--max-concurrency 32` and with host experts at
`--max-concurrency 1`: where its last eight tokens appeared earlier in the sequence, the round
verifies up to 31 tokens of what followed them with device-resident GGUF experts and up to seven
elsewhere (`--lookup-draft-tokens`, which sets the width explicitly) in place of the MTP block's
drafts. The first lookup proposes seven tokens, and each one that the target keeps whole doubles the
next. Copying text from the prompt then commits several tokens a round; elsewhere the lookup rarely
proposes. Beside other requests, whose steps every column of a round delays, only a request that is
copying looks up: one whose last 48 tokens are those before the place it proposes from. `--spec mtp`
drafts without the lookup unless `--lookup-ngram` is given.

Another RTX 3090 (350 W, its default limit, PCIe 4.0 x16, driver 595.91.07, EPYC 7502, CUDA 13.4.3,
the build for `75;80;86;89;120a`, 2026-12-05), UD-IQ4_XS with the IQ4_NL table held in RAM
(`--ngram-residency ram`: read from this host's disk a row at a time, the table made decode speeds
vary by up to 40%), a context of 16,384, greedy, thinking off, one request at a time: the
repository's prose and code prompts (256 tokens), summaries of 2K and 8K tokens of WikiText (400),
the 2K text with "Repeat the text above word for word" (400), and six short prompts of
512 tokens each past the end of turn (the mean). Decode tok/s; two runs where a range is given:

| Drafting | Prose | Code | Summary 2K | Summary 8K | Copy 2K | Six prompts |
|---|---:|---:|---:|---:|---:|---:|
| none | 166.4 | 166.7 | 163.6 | 161.8 | 163.3 | 165.1 |
| MTP, 2 drafts | 198.5-199.6 | 245.2-246.8 | 231.0-231.8 | 237.7-238.6 | 266.5-267.5 | 238.9-239.8 |
| MTP and lookup 8, 7 drafts (then automatic) | 199.0 | 245.3-245.5 | 230.1-230.3 | 237.7-237.8 | 497.2 | 246.6-246.8 |
| MTP and lookup 12, 7 drafts | 198.9 | 245.4 | 228.5 | 237.9 | 493.7 | 246.5 |
| MTP and lookup 6, 7 drafts | 199.0 | 245.5 | 231.6 | 234.0 | 502.5 | 246.3 |
| MTP and lookup 4, 7 drafts | 199.2 | 238.9 | 224.3 | 225.7 | 502.6 | 244.5 |
| MTP and lookup 3, 7 drafts | 197.7 | 232.2 | 211.7 | 208.0 | 500.9 | 239.5 |
| MTP and lookup 4, 4 drafts | 199.0 | 239.9 | 225.3 | 229.9 | 411.7 | 243.1 |
| MTP and lookup 4, 15 drafts | 199.2 | 243.5 | 205.6 | 217.1 | 501.5 | 216.9 |

The lookup of eight tokens copied 1.86 times as fast as MTP alone and decoded the other prompts
within 0.8% of it (MTP alone varied by up to 0.7% between its two runs). Shorter matches proposed
more text the answer did not repeat, which cost up to 13% on the 8K summary. Every text with seven
lookup drafts or fewer equals decoding without drafts. These runs predate the wide verifications
below: a verification of more than eight tokens ran other GGUF kernels than plain decoding's (the
decode kernels take at most eight columns), whose sums can round differently, and fifteen lookup
drafts changed the text on 9 of 11 prompts and decoded no faster, as MTP chains of eight and
fifteen drafts without a floor changed the text where seven did not. That still holds with host
experts, several requests at once, several devices or a loop adapter, where
`--lookup-draft-tokens` takes up to 15. With a DFlash2 drafter, the target can verify one anchor
and 15 lookup tokens while the drafter proposes at most seven.

After an edit the lookup returns to the copy it was making: for 64 tokens past its last match it
looks for its last four tokens within 64 positions of where that copy stood before it searches the
whole sequence for the last eight. On an RTX 3090 (350 W, CUDA 13.4, 2026-12-12) with UD-IQ4_XS, an
int8 KV cache, a context of 32,768 and the automatic drafts, a source file of about 3,200 tokens
written back with three renames decoded at 596.5 and 596.9 tok/s against 577.7 and 575.5
without the nearby search (3,045 of 3,479 drafts accepted against 3,023 of 3,494); the same file
copied unchanged (698.3 and 707.2 against 696.4 and 685.3), with one word replaced throughout
(703.2 and 705.8 against 700.6 and 649.8) and a 400-word story (231.9 and 231.3 against 226.2 and
231.1) drafted as before. Every text was the same.

#### Wide verifications

On one device with device-resident GGUF experts and no loop adapter, a round verifies up to 64
columns, of one request or of several, with decoding's bits: the mixture of experts, its router, the
hyper-connections and the sparse attention take the columns in groups of eight on the kernels a
decode step runs, and the GGUF projections run every column with the vector kernel's arithmetic, so
each column of a round equals the decode step at its position. The lookup there proposes up to 31
tokens by default, and the requests of a round share its 64 columns.
With `--lookup-draft-tokens 32` through `63`, it starts at 31. After it accepts at least
31 drafts without a rejection, it proposes the requested width if the entire match fits
inside the original prompt. A miss or rejection resets the limit to 31. The wider verifier
needs extra memory for its graphs and state even on prompts that never produce a copy.

On one RTX 4090 (450 W, CUDA 12.9.2), UD-IQ4_XS with the BF16 table on disk, INT8 KV,
a context of 106,496, MTP with two drafts, lookup 8 and greedy decoding, these are the
decode times in ms for one request each after warmup. The output IDs matched at both
widths. Free memory at startup fell from 991 to 923 MiB. The wider window helps copies
but can cost time on new text, so the default stays at 31.

| Prompt | Output tokens | 31 drafts | Up to 63 drafts |
|---|---:|---:|---:|
| Copy code | 768 | 631 | 581 |
| Copy code and rename a function | 768 | 646 | 598 |
| Write new text | 768 | 2592 | 2640 |
| Copy a passage and continue | 640 | 739 | 728 |
| Copy code after 17,001 extra tokens | 640 | 596 | 555 |
| Rename after the same length of added context, both outputs kept the old name | 640 | 596 | 557 |
| Write after the same length of added context | 640 | 2227 | 2225 |

An RTX 3090 (350 W, its default limit, PCIe 4.0 x16, driver 595.112.13, EPYC 7763, CUDA 13.4,
2026-12-12), UD-IQ4_XS with the IQ4_NL table in RAM, INT8 KV, a context of 32,768, greedy, thinking
off, log-probabilities on: a copy of 2,019 tokens of WikiText ("Repeat the text above word for
word", 400 tokens), a 3,218-token Python script repeated exactly (1,500) and repeated with every
"request" replaced by "query" (1,500), a 400-word story (400) and a five-sentence summary of 7,767
tokens of WikiText (206). Decode tok/s, the range of two or three runs where given:

| Drafting | Copy 2K | Copy script | Edit script | Story | Summary 8K |
|---|---:|---:|---:|---:|---:|
| none | 166.0-169.0 | 155.7-168.3 | 166.5-166.7 | 166.7-170.6 | 157.5-167.1 |
| MTP, 2 drafts, and lookup 8, 7 drafts | 583.3-586.6 | 602.1-604.2 | 600.6-603.8 | 208.1-222.4 | 227.8-266.1 |
| MTP, 2 drafts, and lookup 8, 15 drafts | 624.4 | 646.7 | 647.2 | 223.7 | 266.8 |
| MTP, 2 drafts, and lookup 8, 31 drafts (then automatic) | 642.5-647.1 | 669.8-673.3 | 669.0-673.5 | 222.9-224.3 | 266.3-268.0 |
| the same with the KV of 4,096 positions resident | 645.7-648.2 | 670.0-671.5 | 673.0-673.2 | 224.2 | 267.5-267.6 |
| MTP, 12 drafts | 415.4 | 393.1 | 378.0 | 77.8 | 122.9 |

Every text and every token's log-probability equal decoding without drafts, twelve MTP drafts and
the streamed KV included. Thirty-one lookup drafts copied 1.10-1.12 times as fast as seven, and
decoded the story and the summary within 0.5% of seven in the same run. One run of seven drafts
decoded the story and the summary 7% and 14% slower than the other (208.1 and 227.8), for a reason
not established; the release build measured 224.1 and 265.0 on the same host. The width takes 21 MiB
more workspace, 20 MiB more CUDA graphs and 0.8 s more graph capture at startup (1.7 s against
0.9 s).

An RTX 5090 (575 W, its default limit, driver 595.112.13, CUDA 13.4, 2026-12-12) ran the same
prompts and settings once each:

| Drafting | Copy 2K | Copy script | Edit script | Story | Summary 8K |
|---|---:|---:|---:|---:|---:|
| none | 363.3 | 360.8 | 362.3 | 372.4 | 360.6 |
| MTP, 2 drafts, and lookup 8, 7 drafts | 1,162.2 | 1,237.3 | 1,234.1 | 449.1 | 520.0 |
| MTP, 2 drafts, and lookup 8, 31 drafts (then automatic) | 1,450.1 | 1,589.7 | 1,587.9 | 448.8 | 521.6 |

There 31 lookup drafts copied 1.25-1.29 times as fast as seven, the story and the summary within
0.3%, and every text and log-probability equaled decoding without drafts.

On the script copy a round of 32 columns took 3.4 times the GPU time of a round of 8 and committed
3.7 times the tokens (nsys on this card, 1,500 tokens: 51 rounds of 46.9 ms of kernels against 191
rounds of 13.9 ms). Every kernel's time grows with the columns: the routed experts' products take
22.5 ms of the wide round, the hyper-connections 7.3 ms, the GGUF projections and the output head
most of the rest.

With host experts (`--expert-residency host`, the CPU computing a share of the cache's misses) on
the same card and prompts, the automatic three-draft MTP decoded the copy at 243.3-245.4 tok/s and
with the lookup at 452.7-453.3 (1.85x); the other prompts stayed within the spread of MTP alone,
which the CPU share widens to 3.3% (prose 170.3-176.0 against 171.2-171.7 with the lookup, the six
prompts 220.6-222.5 against 224.7-224.9). Without drafts the prompts decode at 136.6-146.5. Every
text equals decoding without drafts; the lookup's verify graphs take 56 MiB more. A lookup with
several requests at once, over several devices or with disk experts (which run without drafts by
default) is not measured, so the default adds none there.

### Prompt length

The same card and artifact, 256 greedy tokens without thinking after the code prompt and after the
first 4, 17, 69, 138 and 276 KB of `eval/corpora/perplexity-1m/data/wikitext/00.txt` and `01.txt`
with a request to summarize them; a context of 36,864 with BF16 KV, 66,560 with INT8 KV; prompt
chunks of 1,024 tokens; one run per cell. Tok/s, with the tokens a round kept; the last column is
[RadixArk's drafter](#dflash2-drafting) with Q8_0 projections, four drafts and the floor 0.7:

| Prompt tokens | KV | Prompt | Decode without drafts | Automatic MTP | DFlash2 |
|---:|---|---:|---:|---:|---:|
| 133 (code) | BF16 | 2.03k | 163.5 | 239.8 (2.33) | 261.5 (3.02) |
| 1,009 | BF16 | 5.41k | 161.6 | 232.5 (2.24) | 247.3 (2.74) |
| 3,965 | BF16 | 6.17k | 159.6 | 233.6 (2.33) | 219.5 (2.44) |
| 17,254 | BF16 | 6.19k | 156.4 | 219.9 (2.27) | 208.8 (2.31) |
| 33,225 | BF16 | 6.12k | 151.6 | 230.9 (2.37) | 214.7 (2.42) |
| 33,225 | INT8 | 5.21k | 151.7 | 233.5 (2.38) | 217.3 (2.37) |
| 65,130 | INT8 | 5.11k | 149.0 | 213.5 (2.24) | 197.8 (2.18) |

Decoding without drafts slows by 7.3% from 133 to 33,225 tokens and by 8.9% at 65,130: the Gated
DeltaNet layers keep a fixed state and each QSA layer attends at most 2,048 selected positions, so
only the indexer's scan of the pooled keys grows with the context. The prompt runs at 6.1-6.2k tok/s
from four to 33 thousand tokens; INT8 KV costs it 15% and decoding nothing. With the MTP block the
prompt ran 3-11% slower from 3,965 tokens on (the block runs over the prompt too), with DFlash2
within 3% of the run without drafts.
The DFlash2 drafter sees the last 2,048 positions: on these prose prompts it kept 2.74 tokens a
round at 1,009 tokens and 2.18 at 65,130, and drafted slower than MTP from 3,965 tokens on. Every run
wrote the tokens of the same prompt without drafts.

Up to the native context of 1,048,576 positions, on an RTX PRO 6000 Blackwell Workstation Edition
(96 GB, 600 W, its default limit; driver 595.91.07, the same build) with INT8 KV throughout: a
context of 66,560 up to 65,130 tokens, then 262,144, 524,288 and 1,048,576 for prompts that fill
them, made of the `wikitext`, `pg19`, `ninfer` and `zhwiki` texts of `eval/corpora/perplexity-1m`
and then `eval/corpora/perplexity-heldout-2026-09`, one after another, with the same request. The
Prompt column is the run without drafts:

| Prompt tokens | Prompt | Decode without drafts | Automatic MTP | DFlash2 |
|---:|---:|---:|---:|---:|
| 133 (code) | 3.77k | 288.7 | 442.9 (2.30) | 500.5 (3.00) |
| 1,009 | 15.1k | 287.0 | 445.6 (2.31) | 510.9 (2.97) |
| 3,965 | 16.5k | 280.9 | 441.3 (2.34) | 393.9 (2.29) |
| 17,254 | 16.4k | 273.4 | 440.6 (2.40) | 403.6 (2.34) |
| 33,225 | 16.3k | 271.8 | 390.4 (2.15) | 381.4 (2.21) |
| 65,130 | 16.0k | 268.7 | 391.0 (2.14) | 362.6 (2.11) |
| 261,666 | 14.4k | 242.2 | 352.0 (2.17) | 317.0 (2.01) |
| 523,810 | 12.3k | 215.0 | 296.5 (2.08) | 259.5 (1.81) |
| 1,048,098 | 9.62k | 177.4 | 238.5 (2.09) | 255.4 (2.19) |

Decoding without drafts slows by 6.9% to 65,130 tokens, 16% at 261,666, 26% at 523,810 and 39% at
1,048,098: the indexer's scan of the pooled keys grows with the context, and it takes a larger
share of this card's shorter step than of the RTX 3090's. The prompt runs at 16.0-16.5k tok/s from
four to 65 thousand tokens and slows to 9.62k at a million (109 seconds); with the MTP block it ran
8-12.5% slower from 33,225 tokens on, with DFlash2 within 2.1% from 1,009 tokens on. DFlash2
drafted faster than MTP up to 1,009 tokens and at 1,048,098, slower in between. The engine planned
23.9-24.9 GiB on the device at the context of 262,144, 26.8-28.1 GiB at 524,288 and 33.1-33.7 GiB
at 1,048,576 (10.3 GiB of INT8 KV). Every run wrote the tokens of the same prompt without drafts.

The same runs went on an RTX 5090 (32 GB, 575 W), an RTX 4090 (24 GB, 450 W) and an RTX 3090
(24 GB, 350 W; another host than the first table's), each at its default limit with the same
build. A context that leaves no room beside the experts on the device ran with them in host memory
(`--expert-residency host`, "host" in the Experts column), which also keeps the sparse-attention KV
in pinned host memory with 330 MiB of its blocks on the device; the 65,130-token prompt ran both
ways. Device experts kept every position's KV on the device (`--kv-resident all`; by default it
streams where it would crowd the device, [below](#long-contexts-with-device-experts)): the RTX 5090
held the contexts up to 524,288 and ran out of memory at startup at 1,048,576; the RTX 4090 and the
RTX 3090 held 262,144 without drafts only, with the workspace shrunk to 928 and 925 MiB (the MTP
block's weights then ran out of memory at startup).

On the RTX 5090 (EPYC 9B14, PCIe 5.0):

| Prompt tokens | Experts | Prompt | Decode without drafts | Automatic MTP | DFlash2 |
|---:|---|---:|---:|---:|---:|
| 133 (code) | GPU | 3.45k | 279.5 | 426.4 (2.34) | 494.7 (3.15) |
| 1,009 | GPU | 13.1k | 280.0 | 426.0 (2.33) | 483.7 (3.04) |
| 3,965 | GPU | 14.9k | 269.8 | 419.3 (2.38) | 387.9 (2.32) |
| 17,254 | GPU | 14.7k | 268.9 | 415.2 (2.38) | 375.8 (2.33) |
| 33,225 | GPU | 14.7k | 266.7 | 405.4 (2.32) | 378.8 (2.34) |
| 65,130 | GPU | 14.5k | 260.5 | 377.1 (2.22) | 334.6 (2.06) |
| 65,130 | host | 13.1k | 222.7 | 321.1 (2.28) | 313.4 (2.06) |
| 261,666 | GPU | 13.1k | 235.3 | 310.9 (2.04) | 285.3 (1.89) |
| 523,810 | GPU | 11.4k | 210.0 | 285.8 (2.08) | 257.3 (1.90) |
| 1,048,098 | host | 8.86k | 157.6 | 207.1 (2.57) | 236.3 (2.51) |

On the RTX 4090 (EPYC 7R13, PCIe 4.0):

| Prompt tokens | Experts | Prompt | Decode without drafts | Automatic MTP | DFlash2 |
|---:|---|---:|---:|---:|---:|
| 133 (code) | GPU | 3.55k | 208.7 | 307.8 (2.28) | 342.5 (2.99) |
| 1,009 | GPU | 9.68k | 207.1 | 313.2 (2.27) | 350.1 (2.92) |
| 3,965 | GPU | 10.6k | 203.5 | 314.8 (2.36) | 286.3 (2.37) |
| 17,254 | GPU | 10.7k | 199.8 | 299.5 (2.28) | 280.4 (2.35) |
| 33,225 | GPU | 10.6k | 198.0 | 278.8 (2.11) | 275.9 (2.23) |
| 65,130 | GPU | 10.4k | 195.8 | 277.3 (2.12) | 256.8 (2.12) |
| 65,130 | host | 8.96k | 161.5 | 236.8 (2.30) | 229.4 (2.12) |
| 261,666 | GPU | 8.20k | 177.7 | out of memory | not run |
| 261,666 | host | not run | not run | 184.7 (2.24) | 187.0 (1.90) |
| 523,810 | host | 7.21k | 133.6 | 164.2 (1.98) | 164.8 (1.82) |
| 1,048,098 | host | 5.69k | 111.4 | 124.0 (2.22) | 123.2 (1.84) |

On the RTX 3090 (EPYC 7502, PCIe 4.0):

| Prompt tokens | Experts | Prompt | Decode without drafts | Automatic MTP | DFlash2 |
|---:|---|---:|---:|---:|---:|
| 133 (code) | GPU | 2.09k | 164.0 | 237.8 (2.40) | 241.7 (2.95) |
| 1,009 | GPU | 5.10k | 160.4 | 232.7 (2.34) | 247.0 (2.85) |
| 3,965 | GPU | 5.12k | 158.7 | 227.1 (2.35) | 219.6 (2.55) |
| 17,254 | GPU | 5.03k | 155.5 | 215.2 (2.26) | 194.8 (2.36) |
| 33,225 | GPU | 4.96k | 154.1 | 225.4 (2.38) | 206.8 (2.37) |
| 65,130 | GPU | 4.83k | 151.1 | 206.3 (2.24) | 190.0 (2.18) |
| 65,130 | host | 4.53k | 129.1 | 174.7 (2.34) | 175.1 (2.18) |
| 261,666 | GPU | 3.68k | 137.3 | out of memory | not run |
| 261,666 | host | not run | not run | 151.7 (2.30) | 146.8 (2.06) |
| 523,810 | host | 3.58k | 107.2 | 128.2 (2.23) | 118.7 (1.85) |
| 1,048,098 | host | 2.90k | 91.0 | 107.4 (2.28) | 102.5 (1.95) |

Decoding without drafts slows from 133 to 65,130 tokens by 6.8% on the RTX 5090, 6.2% on the RTX
4090 and 7.9% on the RTX 3090, and by 25% to 523,810 tokens on the RTX 5090 (26% on the RTX PRO
6000).
At 65,130 tokens host experts decode 15%, 18% and 15% slower than device experts. With them the
1,048,098-token prompt took 118 seconds on the RTX 5090, 184 on the RTX 4090 and 362 on the RTX
3090, and decoding ran at 157.6, 111.4 and 91.0 tok/s without drafts; MTP, which drafts three
tokens a round with host experts (two with device experts), gained 31%, 11% and 18%, DFlash2 50%,
11% and 13%. Each card's device profile chooses its own kernel routes, so the cards wrote different
tokens after the same prompt and kept different numbers of tokens a round. On every card each run
with drafts wrote the tokens of the same run without them, and host experts wrote the tokens of
device experts at 65,130.

### Long prompts with disk experts

A prompt that fits one span reads each layer's missing experts once. One request at a time with the
automatic cache gets spans of up to 65,536 tokens
([Flash-Next](qwen3-8-flash-next.md#long-prompts-with-disk-experts)). With `--expert-cache-mib`,
where a span holds sixteen chunks, try `--prefill-chunk 2048` if a prompt needs two. The engine's
startup line names the span.

For example, the Q8_0 artifact has 31.875 GiB of routed experts in its text layers.
This Linux host had 31.26 GiB of RAM and a 21.22 GiB container limit. A single
RTX 3090 (350 W limit, 420 W stock), a Ryzen 5 3600 and a Lexar NM710 NVMe drive
ran the CUDA 12.9 build of 2026-12-13.5 with the IQ4_NL table on disk.
These measurements used an earlier replacement order (CLOCK).
The settings were `--expert-residency disk --expert-direct off --expert-dma-share 1`,
`--max-context 32768 --kv-dtype int8 --spec none --no-prefix-reuse`.
Each cache size ran the same 18,432-token prompt and eight greedy output tokens
with chunks of 1,024, 2,048, 2,048 and 1,024 tokens, each in a fresh server.
All eight answers had the same token IDs.

| Expert cache, MiB | Chunk | Span | Request time, s | Mean reads, GiB | Decode, tok/s | GPU used, MiB |
|---|---:|---:|---:|---:|---:|---:|
| 4096 | 1024 | 16384 | 35.03 / 34.97 | 52.65 | 4.04 | 9336 |
| 4096 | 2048 | 32768 | 20.56 / 20.81 | 27.54 | 3.92 | 10110 |
| auto | 1024 | 16384 | 33.97 / 33.62 | 51.21 | 5.80 | 23762 |
| auto | 2048 | 32768 | 19.86 / 19.76 | 27.05 | 5.91 | 23760 |

Reads are the change in the server process's `read_bytes` during the request,
including the table. The test requested eviction of both files from the OS page
cache before each launch. GPU use was sampled after each request. The larger chunk
used 774 MiB more with the fixed cache and slowed decode in both runs. With
`auto`, the engine reduced the expert cache from 18,518 to 17,743 MiB.
The gain came from prompt processing. A prompt that already fits in one span
cannot save a pass this way. This test covers one input and one KV format.

### Disk expert reuse

The [expert stream](qwen3-8-flash-next.md#slots-of-the-expert-stream) evicts the experts with the
smallest share of their layers' routes, first those of the layers a prompt span has passed.
The measurements below are from 2026-12-14, with the order before that one: CLOCK, and a frequency
policy that first took slots of the preceding layer's least frequent experts.
For wide prompts the engine builds the list of experts in a single
array of marks. With 256 experts, a 1,024-token chunk uses 1 KiB for the list instead of
32 KiB. The engine keeps the stored weights and visits the experts in the same order.

On Linux with CUDA 12.9.1, an RTX 3090 at 300 W (350 W stock), a Ryzen 9 5950X,
23 GiB of RAM available to the container and a Samsung 990 PRO NVMe drive, each
server ran three greedy requests in order. The counts below are input and output tokens.
The Q8_0 artifact and separate table were on disk. The settings were
`--expert-residency disk --expert-direct off --expert-cache-mib auto --expert-dma-share auto`,
`--max-context 32768 --max-concurrency 1 --kv-dtype int8 --spec none --no-prefix-reuse`.
The disk path in this test computed all expert products on the GPU, including those
missing from the device cache. These runs did not measure a CPU share.
The host requested eviction of both files from the OS page cache before each server start.
The expert cache held its contents between requests within a process.

| Chunk | 18,432 + 16, s | 512 + 48, s | 28,672 + 16, s | Total, s | Reads, GiB | Decode, tok/s | Peak GPU sample, MiB |
|---|---|---|---|---|---|---|---|
| 1024 | 22.45 → 14.76 | 7.61 → 4.06 | 21.82 → 15.68 | 51.89 → 34.50 | 103.82 → 48.05 | 21.87 → 28.18 | 23758 → 23758 |
| 2048 | 14.14 → 12.53 | 7.04 → 4.36 | 14.77 → 13.07 | 35.95 → 29.95 | 59.22 → 44.69 | 18.15 → 24.46 | 23760 → 23760 |

Times are means over two runs in reverse order, excluding startup. The first column of
each pair used sorting and CLOCK, the second used compaction and the frequency policy.
Read volume is the mean change in the server's `read_bytes` over the three requests.
Decode rates exclude the first token. All token IDs matched. With 1,024-token chunks the total
time fell by 33.59% and 33.45% in the two pairs. With 2,048-token chunks it fell by 16.63%
and 16.71%. On the 512-token input, decode slowed from 31.39 to 23.53 tok/s and from
28.50 to 21.50 tok/s respectively. The longest gap between streamed fragments on this
request grew from 79 to 102 ms at 1,024. The earlier first token saved more time than
the slower decode cost for these 48-token answers.

With 1,024-token chunks and `--expert-dma-share 1`, a second comparison used
18,432 + 8, 512 + 256 and 38 + 256 tokens in order. Total time fell from 39.38
to 27.74 s. The second request took 13.17 and 9.30 s despite slower decode
(39.02 to 35.41 tok/s). The last took longer in both pairs, by 0.67% and 1.16%.
Its decode rate fell from 73.34 to 71.53 tok/s. All answers matched by token ID.
These results cover this workload on one Linux host.

On a second RTX 3090 at 350 W with 1,024-token chunks, repeated greedy runs of
the second workload produced different tokens with both CLOCK and frequency-based
reuse. The cause is unresolved. The 2,048-token runs on this host matched across
repeats. This comparison does not establish equivalence between chunk sizes.

### Long contexts with device experts

With device experts on one GPU, the sparse-attention KV streams from pinned host memory, as with
host experts, where every position's KV would leave less than 320 MiB of device memory beside the
sequences' snapshots once the rest of the engine is allocated (`--kv-resident auto`, the default):
each layer keeps as many positions' blocks on the device as leave that room beside a layer's staging
copy and the prompt span, at least 32,768. With a drafter, the minimum falls to 16,384 when
the indexer needs over half the free memory or the [streamed prompt budget](qwen3-8-flash-next.md#streamed-sparse-attention-kv)
exceeds it. With device experts, the [indexer](qwen3-8-flash-next.md#streamed-sparse-attention-kv)
scores large calls in spans even with explicit `--kv-resident` or fully resident KV.

With several sequences on one GPU, the engine shares what does not fit beside the rest, loads
again and logs a warning. Outputs are unchanged.

- One streamed pool a layer that the sequences share, each with its own table of the blocks it
  holds there, where every sequence's own pool does not fit beside the snapshots. The startup line
  then reads `(N positions a layer, shared by the sequences)`, and a single busy sequence may keep
  up to N positions resident.
- One store of sparse-attention KV that the sequences share, where every sequence's own
  `--max-context` positions do not fit the device or the pinned host memory. The store holds one
  sequence's `--max-context` fewer at a time until it fits, and the warning names its positions. A
  request then holds the pages of its prompt, output and drafts while it runs, and waits in the
  queue while they are not free; idle sequences give theirs back, their state going to the context
  cache first.

Drafts the engine chose itself (no `--spec`) are dropped first where they do not fit, and the
context store is shared only where the sequences' own positions do not fit without them; with
`--spec mtp` the drafts stay and the store is shared instead. With `--max-concurrency auto` the
engine picks the sequences that fit. On a 24 GB RTX 3090 with UD-IQ4_XS, INT8 KV, Vision in overlay
and `--kv-resident 16384`, three sequences of 524,288 positions start without drafts (110 tok/s
decoding alone after 120K tokens), or with `--spec mtp --draft-tokens 2` sharing 524,288 positions
(169 tok/s).

On an RTX 3090 with MTP,
204,800 positions of UD-IQ4_XS stay on the device (2,608 MiB of state, 233 MiB left free) and a
summary after 190,322 tokens decoded at 230.6 tok/s (234.5 and 235.9 from the context cache), the
same text as streamed KV; with the indexer's selection reading its keys from global memory at each
pass, 226.8 (231.8 and 232.6), and with one query a
block of threads in the indexer's scoring, 216.2 resident and 204.7 streamed (194.4 from the context
cache). 215,040 positions and longer stream.
At 262,144 positions the RTX 3090 with MTP keeps 141,208 positions' blocks a layer (1,564 MiB; 227
MiB free after startup). After a prompt of 252,351 tokens a summary of 256 tokens decoded at 219.5
and 223.4 tok/s in two runs, then 235.3 to 239.9 from the context cache, against 219.7, 229.8 and
230.3 with a pool of 32,768 positions; pools set by hand decoded 219.1, 233.1 and 233.8 at 65,536
and 221.3, 238.6 and 239.2 at 131,072, and 196,608 ran out of memory at startup. The prompt ran at
3.39k and 3.50k tok/s (3.40k with 32,768), and every run wrote the same tokens. Without drafts at
524,288 positions the fixed pool also leaves room for the prompt span, which the pool keeps: it
grows only to 37,944 positions (382 MiB, 949 MiB free), and four cold prompts of 252,351 tokens ran
at 3.82k to 4.19k tok/s against 3.54k to 4.21k in three with 32,768, the decode 142.2 to 151.2 tok/s
against 137.8 to 151.2.
The longer contexts then run with every expert on the device. Another RTX 3090 (350 W; Ryzen 9 7945HX,
PCIe 4.0 x16, driver 610.57.04) and another RTX 5090 (575 W; Ryzen 9 9950X3D, PCIe 5.0 x16, driver
595.112.07) ran the prompts above, at 1,048,098 tokens also with host experts on the same host:

| Card | Prompt tokens | Experts | Prompt | Decode without drafts | Automatic MTP | DFlash2 |
|---|---:|---|---:|---:|---:|---:|
| RTX 3090 | 261,666 | GPU | 4.64k | 135.9 | 179.6 (2.18) | 164.7 (2.06) |
| RTX 3090 | 523,810 | GPU | 3.79k | 123.6 | 153.2 (2.12) | 135.4 (1.87) |
| RTX 3090 | 1,048,098 | GPU | 1.97k | 107.6 | see below | see below |
| RTX 3090 | 1,048,098 | host | 3.35k | 95.5 | not run | not run |
| RTX 5090 | 1,048,098 | GPU | 8.16k | 174.0 | 229.0 (2.35) | not run |
| RTX 5090 | 1,048,098 | host | 8.59k | 160.9 | not run | not run |

At 261,666 and 523,810 tokens the RTX 3090 drafts with every expert on the device, with MTP 18% and
19.5% faster than host experts on the RTX 3090 above (EPYC 7502; 151.7 and 128.2 tok/s). At
1,048,098 tokens device experts decoded 12.7% faster than host experts on the RTX 3090 and 8.1% on
the RTX 5090, but ran the prompt slower: 1.97k tok/s instead of 3.35k on the RTX 3090 (532 seconds
instead of 313) and 8.16k instead of 8.59k on the RTX 5090. On the RTX 3090 that prompt ran without
a span: every 1,024-token chunk copied each layer's whole history to the device again, where host
experts copy it once per 16 chunks. Every run wrote the tokens of the run without drafts, and device
experts wrote those of host experts.

Where the memory left after startup holds it, device experts now take
[a span for streamed KV](qwen3-8-flash-next.md#execution) of up to eight chunks here,
which copies the history once (304 MiB here). Another RTX 3090 (350 W; Ryzen 9 5900, PCIe 4.0 x16,
driver 610.57.04) at 1,048,576 positions, INT8 KV, no drafts, 64 greedy tokens, prompt tok/s:

| Prompt tokens | One chunk a step | Span of eight chunks | Host experts |
|---:|---:|---:|---:|
| 523,810 | 2.64k, 2.65k | 3.28k | 3.87k |
| 1,048,098 | not run | 2.66k | not run |

Decode kept its speed (128.4 against 128.5 and 128.7 tok/s at 523,810 tokens), and the three
configurations wrote the same tokens there. A prompt of 1,048,098 tokens still finishes sooner with
host experts.

The span's chunks now also share expert calls, in groups of all of them or of a half or a quarter
where the memory left holds those, and where the KV streams the indexer scores a chunk's queries in
spans, as beside a drafter short of memory, which leaves that memory to the groups. A fourth RTX 3090
(350 W; 2× EPYC 7763, PCIe 4.0 x16, driver 595.112.13), UD-IQ4_XS with the BF16 table in RAM, INT8
KV, greedy, one cold prompt and two cached repeats of the decode, tok/s against the build before:

| Prompt tokens | Positions | Drafts | Span before | Span now | Prompt | Decode, cold and cached |
|---:|---:|---|---|---|---:|---|
| 992,028 | 1,048,576 | none | 8 chunks, no groups (297 MiB) | 8 chunks, groups of 4 (709 MiB) | 2.52k → 2.91k | 116.8, 118.3, 115.5 → 118.8, 119.3, 119.3 |
| 252,351 | 262,144 | MTP | 8 chunks, no groups (297 MiB) | 8 chunks, one group (1,120 MiB) | 3.38k → 3.92k | 221.8, 239.0, 239.1 → 217.9, 233.9, 234.3 |

Both builds wrote the same tokens. At 262,144 positions with MTP the group takes memory the KV pool
held, 67,276 positions on the device instead of 141,208, so decode ran 1.8-2.1% slower beside a
prompt 15.8% faster. At 1,048,576 positions MTP's block still leaves no room for a span (1.64k tok/s
prompt, 178.0 decode, 179.5 and 184.3 cached), and host experts still finish the 1M prompt sooner
than device experts without drafts (3.18k tok/s on this card).

The MTP block and the DFlash2 drafter ran out of memory at startup with device experts at 917,504
and 1,048,576 positions on an RTX 3090 until the 16,384-position pool and the indexer's spans. A
third RTX 3090 (380 W; Core i5-12400F, PCIe 4.0 x16, driver 595.91.07) ran them there (INT8 KV,
256 greedy tokens, one run each):

| Prompt tokens | Positions | Drafts | Prompt | Decode | Tokens a round |
|---:|---:|---|---:|---:|---:|
| 916,992 | 917,504 | MTP | 1.75k | 122.0 | 1.92 |
| 1,048,098 | 1,048,576 | none | 1.92k | 107.8 | |
| 1,048,098 | 1,048,576 | MTP | 1.62k | 128.6 | 2.18 |
| 1,048,098 | 1,048,576 | DFlash2, 4 drafts, floor 0.7 | 1.88k | 113.6 | 1.90 |
| 1,048,098 | 1,048,576 | MTP, host experts | 2.87k | 113.8 | 2.28 |

MTP decoded 19% faster than without drafts and 13% faster than with host experts, but the prompt
ran at 1.62k tok/s with its block, which leaves 79 MiB free and so no room for a span, so host
experts still finish a 1,048,098-token prompt with 256 tokens sooner (368 seconds instead of
649). At 917,504 positions the 32,768-position pool also fits beside MTP and decoded 120.8 tok/s
with the same tokens; at 786,432 positions MTP starts without the smaller pool. The indexer's spans
now apply wherever the KV streams, with or without drafts. Every run at 1,048,098 tokens wrote the
tokens of the run without drafts.

## Speed on an RTX 5090

One RTX 5090 (32 GB, 600 W, its default limit; driver 595.99.02, Ryzen 9 9950X3D, PCIe 5.0 x16,
CUDA 13.4.3, the build for `75;80;86;89;120a`, 2026-12-06), `ninfer-serve --max-context 16384`, a
two-turn coding chat over streamed `/v1/chat/completions`: a C function that reverses a singly
linked list with an explanation and tests, then its doubly linked form; the template's defaults
(thinking on), greedy, 256 tokens a turn, the second turn after the first's reasoning and answer.
One measured pass after a warm-up pass, tok/s of the first and the second turn by the client's
clock from the first streamed token. UD-IQ4_XS with the IQ4_NL table, against master before the
changes below:

| Experts | Drafts | Before | Now |
|---|---|---:|---:|
| on the GPU | none | 288.2 / 287.5 | 319.0 / 318.2 |
|  | automatic MTP | 460.3 / 461.2 | 487.4 / 487.9 |
| in host memory | none | 247.6 / 248.9 | 264.5 / 265.9 |
|  | automatic MTP | 418.4 / 404.9 | 439.5 / 425.7 |
| on disk | none | 235.3 / 236.5 | 239.8 / 238.9 |

Every run wrote the tokens of the build before and kept the same drafts (148 of 209 and 147 of 206
with device experts, 156 of 249 and 149 of 251 with host experts). A server started without `--spec`
drafted nothing with disk experts in either build (236.6 / 235.4 before, 239.8 / 239.0 now).
[An NVFP4 conversion](#an-nvfp4-checkpoint) decoded the same chat at 319.2 tok/s without drafts and
509.0 with them, or 337.9 and 524.4 with HC8. What changed, each measured on this card and chat:

- **Dependent launches.** The Flash-Next executor captures its decode graphs inside a
  `pdl::ArchScope`, so on an sm_90+ card a kernel of the step starts under the kernel before it and
  loads its first weights while that one computes
  ([kernel facilities](maintainer/op-development.md#43-kernel-and-common-facilities)); other cards
  compile nothing of it. UD-IQ4_XS went from 292.9 to 315.9 tok/s without drafts and from 471.9 to
  487.5 with automatic MTP, UD-Q4_K_M from 272.1 to 288.5, an NVFP4 conversion from 267.8 to 293.3.
  The router and the hyper-connection normalisation take the dependency by the call: always in a
  call of several tokens; at one token the router only before the fused GGUF expert kernels (314.6
  against 311.0 tok/s there, 334.3 against 338.3 before the tensor-core kernels) and the
  normalisation only before Q8_0 down rows.
- **Side-stream chains.** Where a layer's projections are Q8 or BF16 matrices of one piece (the
  safetensors and NVFP4 conversions, not the GGUF ones), a decode column's convolution and
  recurrence run on the side stream beside the z projection, and the attention's key, value and
  output-gate projections beside the query's. The NVFP4 conversions decode 3.7% (BF16
  hyper-connection matrices) and 3.5% (HC8) faster with them, 2.2% on an RTX A6000. Cards that run
  the sm_80 to sm_89 and the 120a code take them without tensor parallelism; Turing and Volta
  cards, where they were not measured, keep the stream's order.
- **Q8 blocks of eight rows.** A Q8 projection without a route of its own takes blocks of eight
  rows up to four tokens on Blackwell cards, whose grid then fits the card at once: 0.6% a token
  at one column on an NVFP4 conversion (299.0 to 300.8 tok/s, 302.1 to 304.0 beside the side
  chains) and 0.9-1.5% of a drafted round; outside a dependent chain the two routes measured
  equal. The sums' order differs from the four-row blocks'.
- **Attention tiles.** The sparse attention's BF16 tile staging loads a tile's pieces into
  registers before it stores them (the same shared layout and outputs): its kernel takes 10.2 µs a
  step instead of 20.0 at a short context, 2.8% of a token (267.8 to 275.2 tok/s). The INT8 and
  RK8V4 stagings gained nothing from the same change (306.6 and 306.2, 306.0 and 306.0) and BF16P
  lost 0.6%, so they keep their order.
- **NVFP4 experts on tensor cores** ([Running](#running)): 266.6 tok/s against 255.3 on the integer
  kernels before the chain, 337.9 against 312.0 now (HC8).
- **RMSNorm's release.** The RMSNorm kernels let the kernel after them become resident before they
  wait: 320.0 against 317.4-317.7 tok/s on an NVFP4 conversion.

Tried and not used: an `ArchScope` around the Qwen3.5-core decode capture (Qwen3.8-27B in IQ3_S
decoded at 107.4 tok/s instead of 112.5); the routed down kernel resident early in narrow blocks
(-2.1%); a kernel of its own for the Q8_0 shared expert (the whole expert is 0.8% of a token); the
weights before the wait through the read-only path (`ld.global.nc`, 2.4% slower under the chain
than `ld.global.cg`).

On an RTX A6000 (48 GB, 300 W of 300 W, driver 595.99.02, `--no-ngram-table`, two passes) UD-IQ4_XS
decoded the chat at 150.7-151.1 and 150.0-151.0 tok/s without drafts against 148.6 and 148.0-148.5
before, and at 281.2-282.3 and 173.1-173.7 with automatic MTP against 278.2-279.1 and 170.9-171.1,
the same tokens and drafts (167 of 226, 99 of 259). The multipliers of an NVFP4 bank compile only
into the NVFP4 instances of the decode kernels: compiled into every instance they had cost this
card 1.6% with drafts (274.6-275.3 against 278.7-280.6).

Other models on the RTX 5090, the same chat, before and now, the same tokens and drafts in every
pair:

| Model | Experts | Drafts | Before | Now |
|---|---|---|---:|---:|
| Qwen3.8-Flash-Next GSQ-RCO Coder IQ1_M, `--no-ngram-table` | in host memory | none | 159.9 / 161.4 | 164.8 / 166.5 |
|  |  | automatic MTP | 281.0 / 250.6 | 288.3 / 257.8 |
| Edge0-120B with Q3_K experts, `--no-ngram-table` | in host memory | none | 111.9 / 111.7 | 115.7 / 115.6 |
|  |  | automatic MTP | 176.5 / 179.9 | 179.5 / 183.0 |
| Dense Qwen4, 64 layers of 5120, seeded random weights | — | none | 74.1 / 74.0 | 77.6 / 77.4 |
|  |  | `--spec mtp --draft-tokens 2`, no draft accepted | 55.2 / 55.2 | 57.3 / 57.2 |
| Gemma 4 26B-A4B | on the GPU | automatic | 448.8 / 439.3 | 449.0 / 439.4 |
| Qwen3.8-27B in GSQ-RCO IQ3_S | — | automatic | 112.5 / 112.4 | 112.5 / 112.4 |

Dense Qwen4 has no public checkpoint: its rows are the synthetic checkpoint of the 27B geometry
([checks](qwen4-dense.md#checks-on-a-synthetic-checkpoint)), whose random weights accept no draft,
so they time the step and the round and say nothing of a trained model's drafts. Gemma 4, Flint and
Inkling 2 call none of the changed kernels (their executors run their own and the GGUF products);
the Qwen3.5-core executor runs the RMSNorm, convolution and recurrence kernels outside a scope,
where their launches are as before.

Not measured: the eight-row Q8 blocks on shapes other than this model's; an `ArchScope` for
DeepSeek-V4.1 and Hy4-Flash; the tensor-core form for the NVFP4 experts of Inkling 2 and Edge0;
side-stream chains on an RTX 40 series card; tensor parallelism and pipeline stages with these
defaults.

## Weight read-ahead

A decode step streams most of a layer's weights once, and between two kernels that stream them the
memory's bandwidth stays unused. A decode call of up to eight tokens therefore reads each layer's
weights into the card's L2 cache ahead of the kernels that take them. At a layer's start a kernel
on a lane beside the step's stream reads the mixer's output projection, the MoE's hyper-connection
matrices, the router and the shared expert, then the next layer's hyper-connection and input
projections, in the order their kernels come to them and as far as the L2 cache holds them. Two
lanes alternate, and a launch that runs late stops when the next one starts. The reads are
discarded, so no value changes. A card whose L2 cache is under 16 MiB launches none (an RTX 3090 has
6 MiB, an RTX 4090 72 MiB, an RTX 5090 96 MiB); a dense model launches none either, because its MLP
streams rows the whole layer long ([dense Qwen4](qwen4-dense.md)). Each device of a pipeline reads
ahead for its own layers. A device creates its lanes only where some call reads ahead, because idle
lanes are not free: tensor parallelism reads nothing ahead, and with two idle lanes a rank every
graph of a step replayed 7% slower on two RTX 5090s (307.6 tok/s against 326.8).

The same build also changes the decode step in these ways:

- **Q8 projections read as stored.** A Q8 projection of up to eight columns reads its codes
  straight into registers, four warps of four rows a block, instead of staging them in shared
  memory, and one launch reads the weights once whatever its width. The sums' order differs from
  the staged kernel's, so a conversion with Q8 projections (safetensors, NVFP4) can write other
  tokens than the build before; the GGUF conversions have no such projection and write the same
  ones. Turing and Volta cards keep their routes.
- **One call for a step's sequences.** With several requests, a layer's one-token parts take a Q8,
  BF16 or GGUF projection in one call, which reads the weights once instead of once a sequence, and
  their convolutions and recurrences run as one launch, each on its sequence's state. More than
  eight sequences take such a projection in calls of up to 16 columns (Q8, BF16) or 64 (GGUF).
- **NVFP4 experts beside the read-ahead.** In a call of one token the tensor-core expert kernels
  copy their rows to shared memory whole cache lines at a time, which is the faster read beside the
  lanes (404.1 against 393.3 tok/s on an RTX 5090) and the slower one without them.
- **Host and disk experts.** A call of one token copies its missing experts with the step's own
  copy kernel and reads ahead beside the wait for them. A wider call copies with the copy engine
  and reads nothing ahead: with the lanes in every call, MTP rounds lost 0.6% on
  Qwen3.8-Flash-Next, and with them in calls of two tokens two requests lost 1.4% there
  ([measurements](qwen3-8-flash-next.md#weight-read-ahead)). Latent experts keep the copy engine in
  every call and read nothing ahead beside their misses ([Edge0](edge0.md#run)).

One request, the chat and server of [the RTX 5090 section](#speed-on-an-rtx-5090), each card at its
default power limit, the build before and this one in turn, tok/s of the first and the second turn
(CUDA 13.4, the build for `75;80;86;89;120a`, 2026-12-07):

| Card | Model | Drafts | Before | Now |
|---|---|---|---:|---:|
| RTX 5090 | NVFP4 conversion, HC8 | none | 322.9 / 322.2 | 377.8 / 375.2 |
|  |  | automatic MTP | 487.3 / 474.6 | 517.0 / 477.1 |
|  | UD-IQ4_XS | none | 308.3 / 306.4 | 348.5 / 347.1 |
|  |  | automatic MTP | 453.4 / 445.2 | 468.3 / 474.9 |
| RTX 4090 | NVFP4 conversion, HC8 | none | 196.3 / 196.1 | 228.0 / 227.7 |
|  |  | automatic MTP | 332.6 / 300.6 | 322.9 / 322.3 |
|  | UD-IQ4_XS | none | 210.4 / 210.1 | 240.1 / 239.7 |
|  |  | automatic MTP | 345.0 / 310.6 | 350.0 / 314.1 |
|  | GSQ-RCO IQ2_S | none | 232.8 / 232.6 | 274.6 / 274.2 |
|  |  | automatic MTP | 365.1 / 347.1 | 383.2 / 363.3 |
| RTX 3090 | NVFP4 conversion, HC8 | none | 147.4 / 147.4 | 159.4 / 159.2 |
|  |  | automatic MTP | 223.6 / 204.1 | 242.5 / 227.1 |
|  | GSQ-RCO IQ2_S | none | 182.8 / 182.6 | 183.1 / 182.9 |
|  |  | automatic MTP | 260.3 / 240.0 | 260.6 / 239.9 |

The cards: an RTX 5090 at 575 W (driver 620.70.06, EPYC 9654, a host that other tenants load), an
RTX 4090 at 450 W (driver 615.71.09, Core i7-14700KF) and an RTX 3090 at 350 W (driver 615.71.10,
EPYC 7452). The UD-IQ4_XS rounds with drafts on the RTX 5090 varied between passes: 433.1 / 443.8
and 453.4 / 445.2 before, 475.0 / 470.9 and 468.3 / 474.9 now. The GGUF conversions wrote the
tokens of the build before in every run. The NVFP4 conversion wrote other tokens, and with drafts
on the RTX 4090 its first turn was 2.9% slower and its second 7.4% faster. An RTX 3090 reads
nothing ahead: its NVFP4 gain is the Q8 projections', and its GGUF conversions decode one request
as before.

Every KV format, one request without drafts, tok/s of the first turn before and now:

| `--kv-dtype` | RTX 5090, NVFP4 HC8 | RTX 4090, UD-IQ4_XS | RTX 3090, GSQ-RCO IQ2_S |
|---|---:|---:|---:|
| `fp16` | 318.5 → 370.8 | 209.0 → 238.2 | 180.2 → 180.0 |
| `bf16p` | 316.4 → 369.0 | 208.4 → 237.1 | 179.9 → 180.7 |
| `int8` | 320.8 → 375.1 | 210.0 → 239.6 | 181.8 → 182.0 |
| `fp8` | 321.9 → 376.8 | 210.6 → 240.1 | 181.8 → 181.7 |
| `rk8v4` | 320.4 → 374.4 | 210.0 → 239.4 | 181.6 → 182.1 |
| `k8v4` | 322.0 → 376.5 | 209.1 → 238.6 | 180.3 → 180.6 |
| `nvfp4` | 321.5 → 376.2 | 208.2 → 237.7 | 179.8 → 179.7 |
| `rk4v4` | 319.5 → 373.8 | 209.6 → 239.1 | 181.2 → 181.4 |
| `rk4v4-e8` | 319.8 → 374.0 | 209.5 → 239.0 | 181.0 → 181.1 |
| `rk2v4-e8` | 314.2 → 365.5 | 207.7 → 237.0 | 179.4 → 179.5 |

Parallel requests without drafts (`--kv-dtype int8`, 256 tokens each, the steady tok/s of all
requests together, the second of two passes):

| Requests | RTX 5090, NVFP4 HC8 | RTX 4090, UD-IQ4_XS | RTX 3090, GSQ-RCO IQ2_S |
|---:|---:|---:|---:|
| 1 | 307.1 → 362.9 | 201.6 → 230.0 | 181.7 → 182.4 |
| 2 | 337.9 → 448.1 | 287.9 → 312.4 | 256.0 → 264.6 |
| 4 | 421.5 → 604.1 | 409.0 → 415.0 | 343.7 → 363.7 |
| 8 | 488.6 → 767.7 | 528.7 → 544.7 | 410.8 → 446.6 |
| 16 | 450.4 → 807.7 | | |
| 32 | 519.0 → 975.3 | | |

A prompt of 6,500 tokens before the two turns (192 tokens a turn, with logprobs): UD-IQ4_XS decoded
at 290.9 / 291.2 tok/s before and 325.1 / 324.7 now on the RTX 5090 and at 201.1 / 201.0 and
227.6 / 227.3 on the RTX 4090, GSQ-RCO IQ2_S at 173.8 / 174.0 and 174.3 / 174.4 on the RTX 3090,
each with the tokens and the logprobs of the build before. The NVFP4 conversion decoded at 303.0 /
302.6 and 349.1 / 348.7 on the RTX 5090 and at 188.7 / 188.2 and 214.8 / 214.6 on the RTX 4090; its
first turn kept the earlier build's first 102 and 96 tokens, with logprobs up to 0.17 and 0.15
apart.

Host and disk experts on an RTX 5090 at 600 W (driver 595.91.07, Ryzen 7 7700), one request, tok/s
of the first and the second turn:

| Model | Experts | Drafts | Before | Now |
|---|---|---|---:|---:|
| UD-IQ4_XS | host | none | 267.4 / 267.4 | 289.1 / 288.7 |
|  |  | automatic MTP | 445.5 / 427.3 | 444.6 / 426.5 |
|  | disk | none | 237.5 / 235.8 | 267.2 / 266.7 |
| NVFP4 conversion, HC8 | host | none | 268.4 / 268.8 | 303.0 / 302.4 |
|  |  | automatic MTP | 446.6 / 425.2 | 461.5 / 400.5 |

Rounds with drafts verify in calls of several tokens, which read nothing ahead beside their misses.
The UD-IQ4_XS answers had the tokens of the build before. The NVFP4 conversion wrote other tokens,
and in its second turn with drafts 50.4% of them were accepted against 54.6%, 5.8% slower. With 16
slots (`--kv-dtype int8`, without drafts) UD-IQ4_XS with host experts ran at 220.7, 343.1, 523.9
and 685.8 tok/s for 1, 2, 4 and 8 requests before and at 237.9, 343.6, 541.3 and 718.5 now. After
the 6,500-token prompt it decoded at 253.5 / 254.8 before and 272.7 / 274.6 now, with the tokens
and the logprobs of the build before. `ninfer-perplexity` on the first 40 KB of `wikitext/00.txt`
(9,234 tokens, INT8 KV) gives 6.504584 for UD-IQ4_XS with host experts and with disk experts, the
value before.

Two RTX 5090s at 575 W each (driver 620.70.06, EPYC 9755), one request without drafts, tok/s of
the first and the second turn:

| Model | Devices | Before | Now |
|---|---|---:|---:|
| UD-IQ4_XS | pipeline stages (`--devices 0,1`) | 312.2 / 311.6 | 353.9 / 352.4 |
|  | tensor parallelism | 325.8 / 325.1 | 326.8 / 325.3 |
| NVFP4 conversion, HC8 | pipeline stages | 326.5 / 325.6 | 380.2 / 378.7 |
|  | tensor parallelism | 289.4 / 288.7 | 297.4 / 296.5 |

Tensor parallelism reads nothing ahead; the NVFP4 conversion's gain there is the Q8 projections'.
With 16 slots, UD-IQ4_XS ran 1, 2, 4 and 8 requests (256 tokens each, one pass) at 310.9, 425.8,
599.0 and 735.3 tok/s before and at 351.5, 467.6, 631.4 and 786.7 now in pipeline stages, and at
324.3, 259.6, 429.9 and 628.5 before and 325.9, 266.3, 484.8 and 748.7 now under tensor
parallelism, where a step of several sequences runs outside the decode graphs and two requests
are slower than one.

Not measured: host experts on a 24 GB card that reads ahead, a Blackwell card other than the RTX
5090, a card whose L2 cache holds between 6 and 72 MiB, and several devices with host experts.

## Drafted rounds

A round with drafts verifies two to eight tokens at once, and its kernels, its waits and its drafter
decide how much of the drafts' gain is left. For one request on one GPU that holds every expert:

- **The next drafts follow the verification on the device.** The round's acceptance writes the run
  of tokens it licenses to device memory, and the next round's drafts start from it there, so the
  host waits once a round instead of after the verification and again after the drafts. The MTP
  block runs the cells of the run and then its steps as one CUDA Graph; the DFlash2 and DSpine
  drafters take the run's features into their ring and draft one block (the DSpine form has not
  run). What the host then keeps can be shorter (a stop string, a budget): the drafts are then made
  again from the last kept token. `--adaptive-mtp`, which chooses a width between the rounds,
  several requests ([DFlash2 drafting](#dflash2-drafting)), host or disk experts, several devices,
  streamed MTP KV and the rounds of a context lookup wider than the drafter's keep the separate
  steps.
- **Text tokens beside the proposal head.** A proposal head lists frequent tokens, so it could never
  draft the rare ones that a text repeats (names, identifiers). The drafts now also score the last
  512 tokens of the running requests' texts that the head does not list, each with its row of the
  whole head in BF16. DFlash2 therefore drafts through the stored proposal head too
  ([DFlash2 drafting](#dflash2-drafting)). Tensor parallelism has no such rows.
- **N-gram rows beside the first layers.** A call of up to eight tokens embeds and projects its
  n-gram rows on the side stream while the layers before the PLE layer run. At startup a thread
  reads the table into the OS page cache ([the n-gram rows](qwen3-8-flash-next.md#the-n-gram-rows)):
  with a cold cache the chat below decoded 6-7% slower.
- **Verification kernels.** The sparse attention of up to eight queries splits each query's blocks
  over several thread blocks and merges their softmaxes, which also apply the output gate; its
  query and key norms, rotation and KV append are one launch; the indexer's chain runs beside the
  projections. The hyper-connection read is two launches of clusters of four blocks on Blackwell
  cards, except at the widths where a card's [device profile](device-profiles.md#what-is-calibrated)
  names the three launches of older cards, and reads Q8_0 rows directly elsewhere. The recurrence's four row sums take six shuffles
  instead of twenty, and a verification's records are written from the staged inputs. Q8 projections
  that read the same input run as one launch; from five columns on Blackwell cards take them on
  tensor cores.

The sums' order changes in the attention, the hyper-connections and the Q8 projections, so greedy
text can differ from the build before, GGUF conversions included, and on Blackwell cards a Q8
projection's last bits depend on whether a call has more than four columns. The kernels pass their
FP64 oracles on an RTX 5090, an RTX 4090 and an RTX 3090. `ninfer-perplexity --context 8 --disjoint`
sends the first 40,000 bytes of `wikitext/00.txt` through these narrow calls (8,078 targets); mean
NLL before and now on the RTX 5090: 5.547730 and 5.546523 for NVFP4 HC8 with INT8 KV, 5.547035 and
5.548030 with BF16 KV, 5.504427 and 5.503541 for GSQ-RCO IQ2_S. With the default windows the whole
file (65,304 targets, INT8 KV) gives 1.892538 and 1.892761 for HC8 and 1.880716 and 1.880153 for
UD-IQ4_XS.

The chat and server of [the RTX 5090 section](#speed-on-an-rtx-5090), every card at its default
power limit, one request, master's package before this change and the build with it (CUDA 13.4,
2026-12-07), tok/s of the first and the second turn:

| Card | Model | Experts | Drafts | Before | Now |
|---|---|---|---|---:|---:|
| RTX 5090 | NVFP4 conversion, HC8 | on the GPU | none | 382.8 / 382.1 | 438.5 / 437.8 |
|  |  |  | automatic MTP | 550.0 / 497.6 | 645.9 / 611.7 |
| RTX 5090 (second host) | NVFP4 conversion, BF16 hyper-connections | on the GPU | none | 373.4 / 373.3 | 409.4 / 409.0 |
|  |  |  | automatic MTP | 500.6 / 456.9 | 660.2 / 613.5 |
|  | UD-IQ4_XS | on the GPU | none | 365.3 / 364.6 | 397.5 / 397.2 |
|  |  |  | automatic MTP | 481.2 / 483.8 | 595.0 / 591.7 |
|  |  | in host memory | none | 289.0 / 290.8 | 310.7 / 311.5 |
|  |  |  | automatic MTP | 421.7 / 417.1 | 464.0 / 471.2 |
|  | GSQ-RCO IQ2_S | on the GPU | none | 381.2 / 379.1 | 414.5 / 413.9 |
|  |  |  | automatic MTP | 542.2 / 541.9 | 605.2 / 608.5 |
| RTX 4090 | NVFP4 conversion, HC8 | on the GPU | none | 229.2 / 228.6 | 240.3 / 238.7 |
|  |  |  | automatic MTP | 327.5 / 327.6 | 397.5 / 332.7 |
|  | GSQ-RCO IQ2_S | on the GPU | none | 276.4 / 275.7 | 291.0 / 290.2 |
|  |  |  | automatic MTP | 376.5 / 357.1 | 421.9 / 358.6 |
|  |  |  | DFlash2, 7, floor 0.5 | 511.3 / 384.7 | 608.5 / 398.3 |
| RTX 3090 | NVFP4 conversion, HC8 | on the GPU | none | 161.1 / 161.0 | 169.3 / 169.1 |
|  |  |  | automatic MTP | 255.1 / 239.1 | 274.7 / 255.3 |
|  | GSQ-RCO IQ2_S | on the GPU | none | 183.6 / 183.4 | 188.8 / 189.2 |
|  |  |  | automatic MTP | 269.7 / 237.5 | 304.8 / 291.8 |
|  |  |  | DFlash2, 7, floor 0.5 | 396.8 / 282.3 | 445.4 / 379.4 |

The cards: RTX 5090s at 600 W (driver 580.178.04, Ryzen 7 9800X3D; the second host driver
610.57.04, Core i9-14900K), an RTX 4090 at 450 W (driver 595.71.05, Threadripper PRO 3955WX) and an
RTX 3090 at 390 W (driver 595.99.02, Ryzen 9 3900X). The texts differ between the builds, and with
drafts a turn's speed follows how many of them its text keeps: on the RTX 4090 the second turns kept
136 of 250 drafts against 149 of 218 (HC8) and 121 of 215 against 139 of 213 (IQ2_S), which hides
most of the shorter rounds there.

After prompts of 6,420 and 58,932 tokens (`--max-context 131072`) HC8 decoded on the first RTX 5090
at 364.0 and 346.6 tok/s without drafts before and at 418.9 and 395.0 now, and with automatic MTP at
518.9 and 501.9 before and 647.2 and 620.5 now. On the RTX 4090 GSQ-RCO IQ2_S went from 263.0 and
251.5 to 278.2 and 264.8 without drafts and from 361.7 and 344.5 to 424.3 and 406.6 with them.

Parallel chat requests of 256 tokens on the second RTX 5090 (`--max-concurrency 8 --max-context
4096`), the steady tok/s of all requests together, one pass:

| Requests | HC8, no drafts | HC8, `--spec mtp --draft-tokens 2` | GSQ-RCO IQ2_S, the same drafts |
|---:|---:|---:|---:|
| 1 | 394.5 → 451.1 | 410.2 → not measured | 434.4 → 506.5 |
| 2 | 509.1 → 564.6 | 537.6 → 633.1 | 559.6 → 580.0 |
| 4 | 677.4 → 764.9 | 519.3 → 566.1 | 566.2 → 605.3 |
| 8 | 878.0 → 1,041.9 | 660.7 → 739.1 | 718.7 → 761.4 |

The other models of the changed kernels on the same cards:
[Qwen3.8-Flash-Next](qwen3-8-flash-next.md#drafted-rounds) with host experts; Qwen3.8-27B in GSQ-RCO
IQ3_S, whose recurrence kernels changed, writes the tokens of the build before, without drafts at
120.6 tok/s in both builds and with `--spec mtp --draft-tokens 3` at 253.7 / 256.4 before and 255.1 /
258.0 now on the RTX 5090.

Tried and not used: choosing MTP or DFlash2 round by round (4.6% over MTP at best, before the 3-4%
that keeping both drafters' states costs); a proposal head of 32,768 rows without the text tokens
(590 tok/s over 14 prompts against 591 with the whole head and 605 with them, DFlash2); tensor cores
for Q8 projections of every width (4-5% slower without drafts); one launch for the Gated DeltaNet
convolution, gates and recurrence; one split of L1 and shared memory for every kernel of the step
(2.5-9% slower).

Not measured: Blackwell cards other than the RTX 5090, Turing and Volta cards, tensor parallelism
and pipeline stages, dense Qwen4, Edge0, and disk experts with this build.

## DMTP drafting

Use the [BF16 DMTP overlay](https://huggingface.co/WaveCut/Qwen4-35B-A3B-DMTP-NInfer-all)
with a target that includes its MTP block. Keep the target and its n-gram table as they are.
To convert the [original checkpoint](https://huggingface.co/Piggy12/Qwen4-35B-A3B-dmtp)
yourself, use the [DMTP recipe](weight-conversion.md#qwen4-dmtp-companion).

```sh
hf download WaveCut/Qwen4-35B-A3B-DMTP-NInfer-all \
  Qwen4-35B-A3B-DMTP-BF16-ninfer-v3.ninfer --local-dir models

ninfer-serve models/qwen4.ninfer --ngram-table models/table.ninfer \
  --spec dmtp --draft-model models/Qwen4-35B-A3B-DMTP-BF16-ninfer-v3.ninfer \
  --max-context 8192 --max-concurrency 1
```

The same options work with the CLI. The target's MTP block proposes the first token. DMTP
uses its hidden vector, the anchor and the first proposal to predict up to six more tokens.
The target verifies the chain with the request's sampling rules. Only committed tokens enter
the drafter's history. A rejected proposal never becomes context. `--draft-tokens` counts
the first proposal and the continuation together. It accepts 2 through 7 and defaults to 7.
For concurrent requests the verifier keeps anchors and proposals within eight columns.
Two active requests get up to three drafts each, three or four get the MTP token alone,
and five or more decode normally until fewer remain. A short chain with a continuation
still runs the eight-column block. It scores fewer columns and reduces target verification
work. For a single draft use `--spec mtp --draft-tokens 1`.

This companion requires the four-stream 40-layer target with the full 248,320-token
vocabulary, device embeddings, the full output head and one GPU. Use text input, up to eight
requests and at most 262,144 context positions. Omit Vision, loop adapters, copy drafting,
adaptive widths and draft confidence thresholds. The engine never selects DMTP automatically.

The companion adds 717,714,432 bytes of BF16 weights. Each sequence keeps four sliding
layers with 2,048 previous positions each and one full-history layer. Each position per
layer takes 2,048 bytes. At 32,768 positions the companion KV uses 80 MiB per sequence
before snapshots and workspace. Prefix images include the companion's identity. Different
companions cannot reuse one another's images.

Start with one request. Compare against `--spec mtp --draft-tokens 2` on your own prompts.
A long run of accepted proposals can pay for the extra block. When the target regularly
rejects its early proposals, MTP alone can be faster. The server reports accepted and
proposed tokens per request. Include prompt time in the comparison, especially for short
answers. The batch gate can choose an ordinary step when it measures higher throughput.

## DFlash2 drafting

RadixArk's [Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), an
SGLang release of BF16 safetensors (790 MB), drafts a block of tokens from the features of five of
the model's layers ([the drafter](maintainer/dflash.md#qwen4-35b-a3b)). The GSQ-RCO artifacts carry
it, and QUASAR IQ2_S [a drafter trained on from it](#quasar-iq2_s); `attach_dflash2.py` appends it
to the others:

```bash
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir models/Qwen4-35B-A3B-Dflash2
python3.11 -m scripts.pods.attach_dflash2 \
  --base models/Qwen4-35B-A3B-UD-IQ4_XS-ninfer-v3.ninfer \
  --safetensors models/Qwen4-35B-A3B-Dflash2/model.safetensors \
  --config models/Qwen4-35B-A3B-Dflash2/config.json \
  --source repo=RadixArk/Qwen4-35B-A3B-Dflash2 \
  --output models/Qwen4-35B-A3B-UD-IQ4_XS-dflash2-ninfer-v3.ninfer
```

The drafter keeps its BF16 words; `--matrix-format q8_0` stores its projections as Q8_0 blocks,
251 MB less in the artifact and on the GPU (0.5 GiB of weights instead of 0.8). Without `--spec`
the engine still drafts with the MTP block; `--spec dflash2 --draft-tokens 4 --draft-min-p 0.7`
drafts with RadixArk's drafter (up to seven tokens a round), which pays on math and code; on greedy
prose it ran from 0.89 to 1.09 times as fast as the block, depending on the prompt, the card and the
artifact, and it loses on sampled prose and, with device experts, on prompts of 3,965 to 65,130
tokens ([prompt length](#prompt-length)), so the block keeps the default.

`--matrix-format q4_0` stores the projections as Q4_0 blocks, 134 MB less than Q8_0, for cards
short of memory. On an RTX 3060 12 GB (170 W, driver 580.95.05, 2026-12-12) with UD-IQ1_S, the
IQ4_NL table read from its file, BF16 KV and a context of 8,192, `--spec dflash2 --draft-tokens 4
--draft-min-p 0.7`, 384 tokens of the code, explanation and story prompts greedy and the story at
temperature 0.7 (seed 5), twice each, Q4_0 left 881 MiB free after startup against Q8_0's 753 and
decoded 200.5, 143.0, 104.7 and 120.3 tok/s against 195.9, 145.3, 102.0 and 118.6 (+1.2% in sum;
the explanation 1.6% slower, its rounds keeping 196 of 748 drafts against 204 of 716), with the same
tokens.

One RTX 3090 (350 W, CUDA 13.4.3, 2026-12-04), UD-IQ4_XS with the IQ4_NL table, BF16 KV and a
context of 8,192, one run per cell: AIME 2026 problem 1
(`examples/cli/messages/long_decode_aime26_01.json`) with thinking, the repository's code and prose
prompts without thinking (256 tokens) and with thinking (512 tokens), greedy except sampled prose
at the release's settings. Tok/s, with the tokens a round kept:

| Drafts | AIME, thinking | Code | Greedy prose | Code, thinking | Prose, thinking | Sampled prose |
|---|---:|---:|---:|---:|---:|---:|
| none | 165.1 | 165.2 | 164.4 | 162.7 | 162.3 | 161.6 |
| MTP, 2, floor 0.5 | 271.0 (2.66) | 241.8 (2.33) | 198.7 (1.81) | 235.3 (2.19) | 209.9 (1.92) | 193.8 (1.76) |
| DFlash2 BF16, 4, floor 0.7 | 326.8 (4.09) | 257.3 (3.00) | 175.2 (1.75) | 217.2 (2.33) | 199.1 (2.08) | 178.4 (1.80) |
| DFlash2 Q8_0, 4, floor 0.7 | 332.7 (4.12) | 258.6 (3.02) | 176.7 (1.72) | 225.0 (2.38) | 205.9 (2.09) | 182.6 (1.80) |
| DFlash2 Q8_0, 6, floor 0.6 | 372.2 (5.21) | 254.3 (3.30) | 171.0 (1.73) | 226.0 (2.57) | 210.7 (2.29) | 179.2 (1.83) |
| DFlash2 Q8_0, 7, floor 0.5 | 372.2 (5.68) | 247.8 (3.43) | 167.9 (1.78) | not run | not run | not run |
| DFlash2 BF16, 7, floor 0.5 | 352.4 (5.62) | 239.2 (3.43) | 161.0 (1.81) | not run | not run | not run |

With the experts in host memory (`--expert-residency host`; the AIME and greedy prompts):

| Drafts | AIME, thinking | Code | Greedy prose | Code, thinking |
|---|---:|---:|---:|---:|
| none | 142.6 | 135.7 | 139.2 | 141.4 |
| MTP, 3, floor 0.5 (automatic) | 246.3 (2.95) | 193.9 (2.37) | 174.2 (1.86) | 205.4 (2.24) |
| DFlash2 BF16, 4, floor 0.7 | 302.2 (4.09) | 224.8 (3.00) | 159.7 (1.75) | 201.3 (2.33) |
| DFlash2 Q8_0, 4, floor 0.7 | 310.2 (4.12) | 225.9 (3.02) | 163.4 (1.72) | 208.5 (2.38) |

Every greedy run wrote the tokens of the same prompt without drafts. Drafting one token less, five
drafts at floors 0.5 and 0.6 decoded AIME at 353.9-356.1 tok/s, code at 246.4-252.3 and prose at
171.7-174.5. Seven drafts without a floor were slower than with the floor 0.5 on every prompt
(greedy prose 113.2-116.1 tok/s). The n-gram lookup (`--lookup-ngram 3`, proposing as many tokens as
the drafter: `--lookup-draft-tokens 2` or `4`) beside the MTP block or four DFlash2 drafts was
2-11% slower on AIME and code and within 1.6% on prose.

The release of 2026-12-05 on an RTX 5090 (575 W) and an RTX 3090 (390 W, PCIe 3.0 x16), driver
615.71.09 with the [P0 memory profile](gpus.md#geforce-memory-clocks), Q8_0 projections, BF16 KV and
a context of 16,384, `ninfer-serve` with one request at a time, one run per cell, 2026-12-06: the
code and prose prompts of `scripts/pods/serve_ab.py` without and with thinking, an AIME 2006 problem
(ordered pairs summing to 1,000 without a zero digit) with thinking, greedy, and the prose prompt at
the release's sampling (seed 7), up to 512 tokens. Prose ended at 340, 323 and 302 tokens, sampled
prose at 317, 364 and 254. Automatic drafting was then the MTP block's two drafts at the floor 0.5 beside
the context lookup. Tok/s:

| Card, artifact | Drafts | Code | Prose | Code, thinking | Prose, thinking | AIME, thinking | Sampled prose |
|---|---|---:|---:|---:|---:|---:|---:|
| RTX 5090, UD-Q4_K_M | automatic (MTP) | 414.9 | 358.2 | 384.0 | 369.1 | 419.9 | 355.7 |
| | DFlash2, 4, floor 0.7 | 511.9 | 373.1 | 426.6 | 397.2 | 531.6 | 350.9 |
| | DFlash2, 6, floor 0.6 | 557.1 | 371.0 | 436.2 | 394.5 | 573.2 | 351.4 |
| | DFlash2, 7, floor 0.5 | 532.8 | 362.3 | 435.2 | 386.9 | 589.3 | 343.8 |
| RTX 3090, UD-IQ4_XS | automatic (MTP) | 261.0 | 227.1 | 243.6 | 225.3 | 255.1 | 230.4 |
| | DFlash2, 4, floor 0.7 | 291.0 | 228.6 | 276.6 | 231.6 | 301.5 | 220.4 |
| | DFlash2, 6, floor 0.6 | 301.7 | 226.8 | 272.7 | 228.2 | 307.0 | 213.5 |
| RTX 3090, UD-IQ1_S | automatic (MTP) | 244.0 | 228.4 | 246.2 | 227.4 | 250.7 | 219.1 |
| | DFlash2, 4, floor 0.7 | 293.6 | 242.7 | 293.0 | 248.5 | 309.2 | 226.1 |
| | DFlash2, 6, floor 0.6 | 322.8 | 248.5 | 298.4 | 243.9 | 323.1 | 220.3 |

On these short prompts six drafts at the floor 0.6 decoded the greedy workloads 1.04-1.37 times as
fast as the block on the RTX 5090 and 0.999-1.20 times on the RTX 3090 with UD-IQ4_XS, sampled prose
0.99 and 0.93 times. The [prompt-length](#prompt-length) runs put four DFlash2 drafts behind the
block from 3,965 to 65,130 tokens with device experts on all four cards, so the engine keeps the
block without `--spec`.

With the MTP block of 2026-12-07 the comparison holds on agent-like and long prompts. GSQ-RCO IQ3_S
(which carries the Q8_0 drafter), the BF16 table in RAM, INT8 KV and a context of 262,144 on an RTX
4090 (450 W, driver 595.112.07) and an RTX 5090 (575 W, driver 595.112.13), 2026-12-12, greedy,
thinking off: a code prompt, an explanation and a short Russian story (384 tokens, two runs), the
edit of a 3,248-token script that renames three identifiers (3,205 tokens) and a five-sentence
summary of 126,811 tokens of WikiText, cold and then from the context cache. Tok/s:

| Card | Drafts | Code | Explanation | Story | Script edit | Summary 127K |
|---|---|---:|---:|---:|---:|---:|
| RTX 4090 | none | 267.3, 268.2 | 268.5, 268.5 | 268.4, 268.4 | 262.4 | 239.7, 239.6 |
| | MTP, 2 drafts, and lookup (then automatic) | 391.0, 384.4 | 363.0, 366.8 | 322.2, 323.8 | 1,059.8 | 323.9, 325.0 |
| | DFlash2, 4, floor 0.7 | 492.8, 508.3 | 372.9, 373.1 | 256.5, 257.5 | 526.9 | 290.4, 284.4 |
| | DFlash2, 4, floor 0.7, and lookup 8 | 417.7, 365.4 | 371.4, 373.1 | 257.0, 255.7 | 884.4 | 287.6, 288.2 |
| RTX 5090 | none | 337.4, 381.1 | 330.8, 381.6 | 339.8, 381.0 | 370.5 | 331.0, 336.9 |
| | MTP, 2 drafts, and lookup (then automatic) | 519.6, 503.0 | 519.2, 523.1 | 471.6, 468.9 | 1,353.8 | 493.3, 490.1 |
| | DFlash2, 4, floor 0.7 | 723.2, 530.8 | 545.9, 554.3 | 362.0, 362.9 | 790.3 | 406.4, 414.1 |
| | DFlash2, 4, floor 0.7, and lookup 8 | 545.0, 492.5 | 541.8, 553.8 | 359.6, 356.6 | 1,377.1 | 398.2, 397.9 |

Against the automatic drafting, DFlash2 decoded code 1.29 (RTX 4090) and 1.23 (RTX 5090) times as
fast on average and explanations 1.02 and 1.06 times, but the story 0.80 and 0.77 times, the script
edit 0.50 and 0.58 times and the long summary 0.89 and 0.83 times. Its lookup brought the edit back
to 0.83 and 1.02 times and took code down to 0.78 and 0.83 of DFlash2 alone. Every run wrote the
tokens of decoding without drafts on its card. The first three runs without drafts on the RTX 5090,
the first requests after its start, decoded 11-13% slower than the second three, for a reason not
established.

A drafter layer's projections that read the same input run as one call, the GGUF ones in shared
launches of the vector kernel, and the candidate selector keeps each column's best tokens in
registers. With four drafts at the floor 0.7 (Q8_0 projections, device experts; another RTX 3090 at
350 W, its default limit, driver 610.57.04, Ryzen 9 7945HX, PCIe 4.0 x16, 2026-12-05; two
alternating passes) DFlash2 decoded 270.7-271.3 tok/s on code instead of 262.6-263.1 and 188.1 on
greedy prose instead of 181.1-181.4, and each run wrote the tokens of the build before.

`attach_dflash2.py` also gives the drafter a Use of the base artifact's proposal head, and `--spec
dflash2` then projects the drafts through its 131,072 rows and those of the text's own rare tokens
([Drafted rounds](#drafted-rounds)) instead of the whole head; `--full-draft-head` keeps the whole
head. GSQ-RCO IQ2_S on an RTX 5090 (600 W, driver 610.57.04, Core i9-14900K, 2026-12-07), seven
drafts at the floor 0.5, 14 prompts of 400 tokens, one greedy and one sampled pass, tok/s:

| Build and drafts | Greedy, all | Code | Prose | Russian | Math | Other | Sampled, all |
|---|---:|---:|---:|---:|---:|---:|---:|
| before, DFlash2 | 456.3 | 480.7 | 395.2 | 425.8 | 804.2 | 382.0 | 431.0 |
| now, DFlash2, whole head | 537.8 | 574.1 | 471.7 | 511.2 | 827.7 | 452.8 | 512.3 |
| now, DFlash2, proposal head | 546.8 | 586.0 | 480.4 | 520.9 | 839.8 | 455.6 | 520.5 |
| before, automatic MTP | 450.2 | 459.9 | 417.6 | 444.4 | 545.8 | 416.4 | 446.7 |
| now, automatic MTP | 535.7 | 552.7 | 500.4 | 522.4 | 619.5 | 508.7 | 528.3 |

The proposal head takes 178 MiB more device memory. Under tensor parallelism, which has no rows of
the text's tokens, the drafts keep the whole head unless `--lm-head-draft` asks for the proposal
head: without those rows it had been 2.6% slower on code and 1.7-2.2% faster on prose. A drafter
attached without that Use keeps the whole head and refuses `--lm-head-draft` until it is attached
again.

On 2026-12-08, `ninfer-serve` ran UD-IQ4_XS with the updated MTP block, Q8_0 DFlash2,
the IQ4_NL n-gram table, INT8 KV and one request at a time. The table gives aggregate decode
tokens/s for 14 greedy prompts of up to 400 tokens. The baseline is revision `758baa4`.
Runs without drafts alternated candidate, baseline, baseline, candidate. MTP uses the engine
defaults. DFlash2 uses six drafts and a confidence floor of 0.6.

| GPU | No drafts, baseline | No drafts, candidate | MTP, baseline → candidate | DFlash2, baseline → candidate |
|---|---:|---:|---:|---:|
| RTX 4090, 450 W | 255.38 / 255.76 | 254.64 / 253.32 | 328.92 → 332.12 | 332.91 → 339.05 |
| RTX 5090, 575 W | 378.29 / 378.68 | 378.34 / 378.51 | 508.28 → 515.70 | 513.71 → 528.26 |

Within each GPU, every mode and build produced the same 14 answers. On a separate
58,932-token prompt, the first token without drafts took 5.58–5.74 s on the 4090
baseline and 5.61–5.73 s on the candidate. On the 5090 the ranges were 4.10–4.16 s and
4.18–4.19 s. With MTP the times were 6.13 → 6.16 s and 4.31 → 4.38 s respectively.

On a 350 W RTX 3090, a single pass in each mode gave 175.71 → 175.60 tokens/s without
drafts, 256.27 → 257.13 with MTP and 262.22 → 267.29 with DFlash2. The first token for
58,932 input tokens took 11.09 → 11.19 s without drafts. A second 450 W RTX 4090 gave
255.32 → 252.00, 329.83 → 331.51 and 335.63 → 339.75 tokens/s respectively, and
5.95 → 5.80 s for the long prompt. A native build shared the 4090 host's CPU for part
of this second comparison. All 14 outputs matched in each mode on both cards.

For a whole Q8_0 shared expert, the RTX 3090 and 4090 profiles quantize the BF16 SwiGLU
output once for two to eight columns. The down projection reuses its codes and scales.
Eight columns use 4,608 bytes for these values and 512 bytes for completion counters.
On the same 14 greedy DFlash2 prompts, this change alone took the 350 W 3090 from
268.43 to 273.59 tokens/s and the 450 W 4090 from 343.25 to 345.03. All answers matched.
Each prompt ran faster on the 3090. On the 4090, 13 ran faster and one slowed by 0.57%.

With device experts on one GPU or over pipeline stages, a round of two to eight DFlash2 requests
drafts every token and verifies one width for all of them, which the engine picks each round: the
width with the most expected tokens a second. It expects a draft to survive with the drafter's
probabilities up to it, scaled by what the request's last rounds (about 16) kept of such drafts, and
divides by the width's round time, measured at startup and followed since. It offers one draft a
request, the widths that fill eight and sixteen columns, and every draft. `--draft-min-p` applies to
a lone request's rounds, not to these. Each width runs from CUDA Graphs captured at startup, and a
verification of 9 to 64 columns runs its experts through the decode kernels in groups of up to
eight columns. The graphs of one to four requests take 276 MiB and of one to eight 534 MiB, against
74 MiB for a lone request's; a width stays eager once less than 128 MiB of device memory is free.

`ninfer-serve` on an RTX 4090 (450 W, Linux) with the GSQ-RCO IQ3_S release, `--spec dflash2
--draft-tokens 6 --draft-min-p 0.6 --kv-dtype int8 --max-concurrency 8 --no-prefix-reuse`, in
aggregate tok/s, the mean of three bursts (math: competition problems with thinking on, temperature
0.7, 384 tokens; chat: greedy, thinking off, 256 tokens). Before, two to four requests verified at
most eight tokens a round and five or more every draft up to the floor, all eagerly:

| Requests | Math, before | Math, now | Chat, before | Chat, now |
|---:|---:|---:|---:|---:|
| 1 | 544.7 | 545.8 | 290.7 | 287.5 |
| 2 | 522.2 | 573.3 | 359.0 | 360.4 |
| 3 | 473.4 | 646.8 | 400.5 | 414.8 |
| 4 | 536.5 | 703.5 | 446.9 | 463.7 |
| 6 | 725.6 | 745.8 | 469.1 | 476.5 |
| 8 | 793.7 | 764.8 | 493.9 | 532.1 |

A verification past eight columns computes its other layers with the wide kernels, whose rounding
differs, so a greedy answer beside other requests can differ from the same prompt's alone: within
eight columns the answers of three and four requests had matched each other, and the one compared
with its prompt alone matched it. Not measured: an RTX 3090 or 5090, WSL2, pipeline stages, and
DSpine, whose rounds of several requests take the same path. A round with a context lookup, and two
to four requests where no widths are offered (tensor parallelism, streamed KV), keep to eight tokens
a round. On an RTX 3090 the drafter ran out of memory at `--max-concurrency 8`, measured before the
graphs. Host and disk experts keep every draft at any count: Qwen3.8-Flash-Next's Coder IQ1_M
release with host experts (`--spec dflash2`, RTX 3090) decoded slower within eight tokens, 122.0 and
124.0 tok/s at two and four requests against 127.4 and 156.5.

### Tensor-parallel draft heads

With the full vocabulary head, each GPU projects its own rows. For DFlash2 it returns
16 (score, token ID) pairs per position to rank zero, which selects the global top 16.
Rank zero runs the masked drafter layers. For MTP, a rank returns its best token for
greedy decoding or up to 64 candidates for sampling. A request that also needs full
probabilities uses the existing logits exchange.

Two 350 W RTX 3090s, UD-IQ4_XS, INT8 KV, one request, 14 prompts of up to 192 tokens
with fixed seeds. The table gives aggregate decode tokens/s. The two middle runs use
the new head exchange. MTP uses three drafts. DFlash2 uses six and a confidence floor
of 0.6. Sampled runs use Gumbel sampling at temperature 0.75, top-k 20, top-p 0.95
and min-p 0.02.

| Backend and sampling | Control | Sharded | Sharded | Control |
|---|---:|---:|---:|---:|
| MTP, greedy | 250.85 | 242.48 | 242.14 | 238.63 |
| MTP, sampled | 229.35 | 242.64 | 235.82 | 235.24 |
| DFlash2, greedy | 261.01 | 264.67 | 261.59 | 256.40 |
| DFlash2, sampled | 245.46 | 251.46 | 253.10 | 240.74 |

The answer and reasoning matched on every prompt within each mode. The two MTP greedy
controls bracket both sharded runs. With CUDA Graphs disabled, DFlash2 on four prompts
gave 189.57 → 194.62 tokens/s. With one GPU and graphs enabled it gave 280.24 → 280.30.

## Checks on a synthetic checkpoint

Before the release, the code was checked on a synthetic checkpoint of its geometry.
[`qwen4_synthetic.py`](../tools/reference/qwen4_synthetic.py) `--model a3b` writes a safetensors
checkpoint of the geometry above with seeded random weights from Flash-Next's config
(`tests/fixtures/qwen4_exp`): PLE on layer 1, 256 experts, the MTP block. The checks below ran on
eight of its 40 layers (Gated DeltaNet in layers 0-2 and 4-6, QSA in 3 and 7; 17 GB of BF16).

```bash
python3.11 -m tools.reference.qwen4_synthetic --model a3b --layers 8 --out models/a3b-synth \
  --tokenizer models/Qwen3.6-35B-A3B
python3.11 -m tools.convert --model models/a3b-synth --recipe qwen3_8_flash_next \
  --components text,mtp,ngram --source ngram=models/a3b-synth --out models/a3b-synth.ninfer
```

Results on two RTX 3090s at 350 W, their default limit (driver 580.178.04, CUDA 13.4.3, the build
for `75;80;86;89;120a`, 2026-12-01):

| Check | Result |
|---|---|
| Op and model tests at the A3B geometry against their FP64 oracles: the router, the native, GGUF and CPU experts, expert misses, hyper-connections, PLE injection, sparse attention with groups of eight, the indexer | pass; on 2026-11-30, before the n-gram rows took 128 values, also on an RTX 5060 Ti (180 W of 180 W, driver 580.159.03) and an RTX 2080 Ti (250 W of 250 W) |
| A 4-layer slice (PLE on layer 1, QSA in layer 3) in BF16 against the FP64 reference (`tools.reference.qwen4_exp --compare`, prefixes of 128 and 2,112 tokens, 16 steps each) | logits relative L2 2.75-3.17e-3 and KL 0.90-1.33e-4 at 30 of 32 steps, 8.3e-3 and 3.2e-4 at two; the top-1 token differs at 2 steps (FP64 margins 0.0041 and 0.034) |
| The same slice in the `qwen3_8_flash_next` recipe | relative L2 2.58-2.95e-2, KL 2.4-3.3e-3; top-1 differs at the first of those 2 steps |
| `ninfer_qwen4_exp_generate_real`, the 8-layer artifact on one GPU and as two stages | pass |
| `ninfer-perplexity`, 1,900 tokens of wikitext, `qwen3_8_flash_next` | mean NLL 16.062116-16.062979 over `bf16`, `bf16p`, `fp16`, `fp8`, `int8`, `k8v4`, `nvfp4`, `rk4v4` and `rk8v4`; `bf16` 16.062581, and `bf16p`, host experts, host experts with a CPU share of 0.5 and two stages equal to it |
| The same in `qwen3_8_flash_next_q8`, `bf16` | 16.062481 with experts on the device, on the host, on disk and on the host with a CPU share of 0.5, and as two stages; 16.063116 with tensor parallelism over both cards |
| `ninfer`, `qwen3_8_flash_next_q8`, a 2,765-token prompt | completes with tensor parallelism and MTP over both cards, and with disk experts |
| `ninfer_qwen4_exp_engine_real`, `qwen3_8_flash_next_q8` as two stages, MTP with 1, 4, 8 and 15 drafts | pass except the check that needs a trained model (below); a restarted Engine resumes from the 700-token prefix its disk tier kept; with tensor parallelism the first token of a three-chunk prompt is the two stages' |
| `ninfer-serve` with the context cache, a 1,574-token prompt three times | 1,557 and 1,567 prompt tokens reused |

At the two steps whose top-1 token differs, the logits' error is that of the other steps, and no
router ranks its eighth and ninth experts closer than 7.9e-3 of the mean of its top eight logits
(the median over all positions is 3.7e-3): the two tokens are near a tie in the logits themselves.
The two steps of 8.3e-3 are the same token after both prefixes; there layer 0's router ranks those
experts 1.3e-4 apart, a near tie consistent with the engine routing that token to another expert
than the reference does, which these checks do not prove.

Random weights do not check what a trained model does: the MTP block's drafts are not accepted
there (0 of 186 in the `ninfer` run with tensor parallelism), and the reference never draws its EOS
token in 256 tokens (`the default EOS token actually terminates the reference` fails). The release's
drafts and speed are in [Checks on the release](#checks-on-the-release).

## Prompt attention on tensor cores

A prompt call of more than eight tokens attends on tensor cores or on the SIMT kernel by the
cache's storage and the card's generation, as the sparse-attention kernel measured both at eight
query heads per KV head (two KV heads, 1,024 queries over 2,051 positions, the median of 20 runs
each). SIMT time over tensor-core time, above 1 where tensor cores are faster:

| Storage | RTX 3090 | RTX 5080 | RTX 2080 Ti |
|---|---|---|---|
| `bf16` | 2.26 | 2.59 | 0.28 |
| `fp16` | 1.37 | 1.51 | 1.34 |
| `bf16p` | 1.12 | 1.03 | 0.23 |
| `int8`, `rk8v4`, `fp8`, `k8v4`, `nvfp4` | 0.84-0.89 | 0.78-0.86 | 1.21-1.36 |
| `rk4v4`, `rk4v4-e8`, `rk2v4-e8` | 0.82-0.84 | 0.74-0.78 | 1.17-1.24 |

Ampere and Blackwell cards take tensor cores for `bf16`, `fp16` and `bf16p`; Turing cards for every
storage that the kernel decodes to FP16 tiles (all but `bf16` and `bf16p`, whose BF16 MMAs Turing
emulates). Volta emulates every MMA and keeps the SIMT kernel. The RTX 5080's `bf16p` margin is 3%.

For `int8` (the rows above decode it to FP16 tiles) Ampere, Ada and Blackwell cards run a kernel of
its own, whose s8 tensor-core products read the codes as the cache stores them: a score is the exact
integer product of the key's codes with three 8-bit digits of the rotated query, and an output sums
the value codes against the probabilities in the same form. Milliseconds of a call of 1,024 queries
at two KV heads of eight query heads (Qwen4-35B-A3B; twelve for Qwen3.8-Flash-Next), the kernel that
ran before and this one, the median of 24 runs:

| Selected positions from | RTX 3090, 8 query heads | RTX 3090, 12 | RTX 4090, 8 | RTX 4090, 12 |
|---:|---:|---:|---:|---:|
| 8,192 | 6.59 → 1.53 | 9.27 → 1.67 | 2.91 → 0.78 | 3.67 → 0.80 |
| 196,608 | 6.78 → 2.20 | 9.26 → 2.29 | 2.84 → 0.82 | 3.73 → 0.90 |
| 1,000,000 | 6.84 → 2.48 | 9.29 → 2.54 | 2.92 → 1.87 | 4.16 → 1.90 |

The hyper-connection reads of more than eight tokens also run in launches of their own on those
cards: one normalizes the stack and takes the inject rows, the next multiplies by the down matrix
(one cuBLAS product past 128 tokens), and the last multiplies by the up matrix and mixes the streams,
all three without writing the normalized stack or the gate logits in FP32 between them. A prompt
chunk's MLP output enters the stack inside the next layer's first read. One read of Q8_0 down and up
matrices took, in microseconds before and after:

| Tokens | RTX 3090, hidden 2048 | RTX 3090, 2560 | RTX 4090, 2048 | RTX 4090, 2560 |
|---:|---:|---:|---:|---:|
| 64 | 74 → 57 | 89 → 65 | 45 → 31 | 50 → 40 |
| 1,024 | 497 → 390 | 711 → 597 | 300 → 172 | 410 → 237 |
| 2,048 | 880 → 747 | 1294 → 1089 | 663 → 408 | 888 → 571 |

At dense Qwen4's hidden size of 5120 the RTX 4090 gains too (1,024 tokens: 1098 → 899), and the
RTX 30 series keeps the cuBLAS form beyond 256 tokens, where the new one was 1-5% slower.

Prompt speed of one request with both, tokens/s, in parentheses the release of 2026-12-15:
`ninfer-serve --kv-dtype int8 --max-context 262144 --spec mtp --draft-tokens 2`, UD-IQ4_XS on the
GPU, the IQ4 n-gram table in RAM, the mean of two runs.

| Prompt tokens | RTX 3090 | RTX PRO 4500 Blackwell |
|---:|---:|---:|
| 2,955 | 5,734 (4,644) | 8,429 (6,547) |
| 28,647 | 6,103 (4,512) | 9,143 (6,469) |
| 131,302 | 5,679 (4,272) | 8,656 (6,224) |

A decode round takes as long as before (8.4-9.4 ms on the RTX 3090, 7.0-7.7 ms on the RTX PRO 4500).
The answers are not the earlier ones word for word, because the prompt's sums round in another
order. The quality does not change: on an RTX 4090 the mean NLL of the first 1,150,000 bytes of
enwik8 is 1.429925 (1.430436 with the earlier kernels) in windows of 8,192 tokens and 1.395699
(1.395268) in windows of 65,536.

## Prompt steps of one sequence

With one sequence (`--max-concurrency 1`), every expert and the KV on one GPU and no
`--prefill-chunk`, the Engine runs a prompt in steps of 4,096 tokens, or 2,048, where the step's
larger activations and workspace leave 384 MiB of device memory beside the snapshots; otherwise in
steps of 1,024. The startup line names the step. Prompt tok/s of Qwen4-35B-A3B UD-IQ4_XS with INT8
KV by the prompt's length, and the device workspace of a step, 2026-12-15:

| Step | RTX 3090: 2,953 tokens | 30,831 | 117,275 | RTX PRO 4500 (200 W): 2,953 | 30,831 | 117,275 | Workspace |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 4,963 | 5,174 | 4,946 | 8,279 | 9,179 | 8,705 | 929 MiB |
| 2,048 | 5,490 | 6,043 | 5,804 | 8,457 | 9,538 | 9,082 | 1,104 MiB |
| 4,096 | 5,935 | 6,518 | 6,257 | 8,681 | 9,511 | 9,136 | 1,455 MiB |

On an RTX 4090 (450 W), on the CPUs of its NUMA node, a server with MTP, the context cache and
`--max-context 131072` read prompts of 2,109, 24,457 and 65,301 tokens at these prompt tok/s, two
runs each:

| Step | 2,109 tokens | 24,457 | 65,301 |
|---:|---:|---:|---:|
| 1,024 | 8,909-8,983 | 10,483-10,493 | 10,573-10,590 |
| 4,096 | 10,160-10,198 | 12,692-12,717 | 12,896-12,942 |

The wider step left 438 MiB of device memory free instead of 968, and the server started in 7.7 s
instead of 6.6. A step of another width rounds differently, as `--prefill-chunk` does, so an answer
can take other words.

Steps stay at 1,024 tokens:

- for several sequences, since a wider one holds the decoding ones back for longer
  ([below](#prompt-steps-beside-decoding-requests));
- where the sparse-attention KV [streams](qwen3-8-flash-next.md#streamed-sparse-attention-kv) from
  host memory, whose device pools the wider step shrinks: at `--max-context 262144` on the RTX 4090,
  steps of 4,096 read the same prompts at 8,276-8,344, 9,864-9,890 and 9,898-9,914 tok/s against
  8,508-8,892, 10,322-10,325 and 10,196;
- with experts in host memory: on the RTX 3090 with 11,600 MiB of device memory, steps of 2,048 ran
  prompts 3% faster and steps of 4,096 up to 12% slower.

### Prompt steps beside decoding requests

`--prefill-chunk` gives several sequences a wider step. An arriving prompt then gets its first token
sooner, and the requests that decode wait longer for each step. On an RTX 4090 (450 W) with
`--max-concurrency 4 --max-context 32768`, INT8 KV and the automatic drafts, three requests decoded
while six prompts of 8,257 tokens arrived one after another; then four prompts of 7,450 tokens
arrived together at an idle server. December 16, 2026, the lowest and highest of one to four runs:

| Artifact | Chunk | First token of an arriving prompt | Gap between a decoding request's events, mean | 99th percentile | Four prompts together |
|---|---:|---:|---:|---:|---:|
| UD-IQ4_XS, no room for a [span](qwen3-8-flash-next.md#execution) | 1,024 | 1,594-1,662 ms | 17.6-18.4 ms | 105-106 ms | 3.72-3.98 s |
| | 2,048 | 1,380-1,430 ms | 17.1-18.4 ms | 170-172 ms | 3.33-3.38 s |
| | 4,096 | 1,103-1,113 ms | 18.8-18.9 ms | 309-310 ms | 3.14-3.73 s |
| [MACaQ-R 3bit](https://huggingface.co/WaveCut/Qwen4-35B-A3B-MACaQ-R-3bit-NInfer-all), spans of eight chunks | 1,024 | 1,378-1,474 ms | 18.5-20.2 ms | 190-194 ms | 2.93-2.95 s |
| | 2,048 | 1,080 ms | 19.5 ms | 328 ms | 2.88 s |
| | 4,096 | 930 ms | 20.7 ms | 580 ms | 2.82 s |

A span computes its chunks' experts together, so where one fits, prompts that arrive together gain
at most 4% from a wider chunk, and the span takes more memory: 1.1, 2.2 and 4.4 GiB for MACaQ-R.
At `--max-context 140032` UD-IQ4_XS with `--prefill-chunk 2048` had no memory left for the drafts'
CUDA Graphs on this card, and the server started without drafts.

## Streamed KV with tensor parallelism

With Qwen4-35B-A3B on two tensor-parallel devices, the default (`--kv-resident auto`)
and `--kv-resident all` keep KV resident as before. An explicit smaller position
budget enables the same sparse-attention streaming algorithm as on one device.
Each rank owns its own host backing, block map and resident pool for its local KV
heads. The head rank also sizes its staging buffer for the unsharded MTP block.
The budget counts positions represented by the pool, not a fixed suffix of the
context. It rounds up to a complete block and to the minimum for the verification
width; if the rounded budget covers the entire context, KV stays resident.

The initial TP streaming policy requires INT8 KV, one sequence, device-resident
experts, and ordinary decode or MTP with up to 15 draft tokens. Masked drafters,
lookup drafting, sampled drafts, latent experts and loop adapters are not
supported in this mode. Flash-Next TP streaming is not enabled because its model geometry and weights have not been qualified on this path.
The existing single-device behavior remains unchanged. As with other streamed
KV paths, branches use the existing snapshot fallback rather than packed branch
attention. Restore and reset invalidate each rank's resident map and staging tag.
This is a memory-placement tradeoff: host backing and temporary prompt staging
also consume memory, and a smaller device pool need not improve throughput.

For example, on a suitable A3B artifact:

```sh
ninfer-serve MODEL.ninfer --devices 0,1 --tensor-parallel \
  --expert-residency device --max-context 65536 --max-concurrency 1 \
  --kv-dtype int8 --kv-resident 16384 --spec mtp --draft-tokens 2
```
