# GPU comparison

How long does the first token take, and how fast does the rest of the answer arrive?
Each row is one run of the current release in its default settings, with the drafts that the server picks itself.
Where it picks none, the text below the table says so.

| Request | Input tokens | Output tokens, at most | Task |
|---|---:|---:|---|
| 1K/1K | 1,024 | 1,024 | write tests for a Python module and refactor it |
| 1K/8K | 1,024 | 8,192 | write a long guide on the subject of a text |
| 8K/1K | 8,192 | 1,024 | summarize documents |
| 64K/1K | 64,000 | 1,024 | summarize documents |

Every answer is greedy, and the requests run one at a time. An answer can end before its limit.
**First token** is the time to the first streamed text, **Prompt** the input tokens divided by it, and **Decode** the rate after it.
**GPU memory** is what `nvidia-smi` shows after the four requests. The server gives free memory to the KV and expert caches,
so this is not the memory that the model needs.

Except with Gemma 4, thinking is on, as each chat template has it by default. The server ends the reasoning in time
[to leave tokens for the answer](https://iamwavecut.github.io/ninfer-all/docs/server-options.html#--thinking-answer-reserve). In 1K/1K, up to 660 of the 1,024 tokens are reasoning, and the tests follow.
A drafter guesses such text more often than a summary, so 1K/1K is usually the fastest column.
The [methodology](https://iamwavecut.github.io/ninfer-all/docs/performance/methodology.html#published-speeds) gives the conditions of each run.

[Fastest rows](#fastest-rows) · [Compare GPUs](#compare-gpus) · [Qwen4-35B-A3B](#qwen4-35b-a3b) · [Inkling 2 Mini](#inkling-2-mini) · [Qwen3.8-27B](#qwen38-27b) · [Ternary Bonsai](#ternary-bonsai-25-27b) · [Gemma 4](#gemma-4) · [Flint](#flint) · [Muse Glimmer](#muse-glimmer-15-30b) · [Hardware](#hardware) · [Reproduce](#reproduce-the-comparison)

**Experts** names where a mixture-of-experts model keeps its routed experts: on the GPU, in pinned
system RAM, or on disk. For the disk rows we read the file once before the server started, so they
show a host whose page cache holds most of it. The KV cache has each family's default format: BF16 for
Qwen4, Qwen3.8 and Bonsai, F16 for Gemma 4, Flint and Muse Glimmer, and MXFP8 for Inkling 2.
One row names another format in its first cell.

**On one RTX 5090, Qwen4-35B-A3B answers a coding request at 711 tokens/s and Gemma 4 26B-A4B at 692. On one RTX 4090 they reach 530 and 478.**

## Fastest rows

![Default settings on RTX 4090 and 5090. Decode speed of the four requests for seven models.](assets/geforce-speeds.svg)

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

† A quarter or more of this answer repeats earlier text, and drafts fit such text better.

All speeds are decoded tokens a second with the weights on the GPU. After 64,000 input tokens the fastest file was
Qwen4-35B-A3B · GSQ-RCO IQ2_S on both cards: 599 tokens/s on the RTX 5090 and 440 on the RTX 4090.
The fastest row on any card is Muse Glimmer 1.5 30B on the RTX PRO 6000: 908 tokens/s on the code request.
Changing the weight format changes the answers. These speeds do not rank model quality.

## Compare GPUs

![Decode speed by GPU for a short code request and after 64,000 input tokens, from Tesla P40 to RTX PRO 6000.](assets/gpu-comparison.svg)

The chart shows the fastest row of each card in the tables below, so the RTX 5080 keeps the experts of Qwen4 and Inkling in RAM.
The Tesla P40 runs Qwen3.8 without drafts.
Over these four models and four requests, without the answers marked †, the RTX 5090 decoded 1.52–2.35 times as fast as the RTX 3090,
and the RTX PRO 6000 1.00–1.39 times as fast as the RTX 5090.
Results describe whole hosts. The driver, the CPU, the load of other tenants and the generated text can differ between rows.

## Qwen4-35B-A3B

Both artifacts use the [BF16 n-gram table](https://huggingface.co/WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-all) from its file,
the choice [for quality](https://iamwavecut.github.io/ninfer-all/docs/qwen4-validation.html#n-gram-table-quality). The table was in the page cache.

### UD-IQ4_XS

[Artifact](https://huggingface.co/WaveCut/Qwen4-35B-A3B-UD-IQ4_XS-NInfer-all), 20.15 GiB, with MTP drafts.

| Card | Experts | GPU memory | First token, 1K | 8K | 64K | Prompt, 8K, tok/s | 64K | Decode, 1K/1K, tok/s | 1K/8K | 8K/1K | 64K/1K |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Tesla P40 | GPU | 22,685 MiB | 1.00 s | 8.33 s | 68.9 s | 980 | 930 | 47 | 46 | 48 | 44 |
| Tesla P40 | disk | 22,521 MiB | 1.01 s | 8.14 s | 65.5 s | 1,000 | 980 | 26 | 26 | 26 | 24 |
| Tesla V100 | GPU | 28,724 MiB | 0.41 s | 2.43 s | 20.0 s | 3,300 | 3,200 | 204 | 169 | 181 | 166 |
| Tesla V100 | disk | 23,604 MiB | 0.42 s | 2.61 s | 21.1 s | 3,100 | 3,100 | 95 | 94 | 95 | 90 |
| RTX 3090 | GPU | 23,106 MiB | 0.16 s | 1.13 s | 9.54 s | 7,200 | 6,800 | 378 | 303 | 317 | 287 |
| RTX 3090 | disk | 23,048 MiB | 0.18 s | 1.25 s | 9.90 s | 6,500 | 6,500 | 166 | 160 | 161 | 150 |
| RTX 4090 | GPU | 23,330 MiB | 0.12 s | 0.63 s | 4.92 s | 12,900 | 13,100 | 421 | 375 | 380 | 363 |
| RTX 4090 | disk | 23,258 MiB | 0.12 s | 0.66 s | 5.86 s | 12,300 | 11,000 | 230 | 224 | 226 | 203 |
| RTX 5080 | RAM | 15,457 MiB | 0.21 s | 0.74 s | 6.22 s | 11,000 | 10,400 | 327 | 320 | 345 | 310 |
| RTX 5080 | disk | 15,457 MiB | 0.47 s | 0.97 s | 6.55 s | 8,300 | 9,800 | 219 | 219 | 208 | 181 |
| RTX 5090 | GPU | 28,086 MiB | 0.08 s | 0.45 s | 3.45 s | 18,200 | 18,700 | 574 | 588 | 598 | 545 |
| RTX 5090 | disk | 23,426 MiB | 0.12 s | 0.51 s | 3.97 s | 15,900 | 16,200 | 281 | 300 | 286 | 274 |
| RTX PRO 6000 | GPU | 28,064 MiB | 0.08 s | 0.39 s | 3.07 s | 20,800 | 21,000 | 796 | 599 | 636 | 591 |
| RTX PRO 6000 | disk | 50,418 MiB | 0.10 s | 0.46 s | 3.68 s | 17,700 | 17,500 | 343 | 334 | 337 | 312 |

Answers that ended before their limit: 64K/1K after 966–1,021 tokens in 6 of 14 rows.

For Qwen4 with experts on disk, the server picks no drafts, so these rows compare plain decoding with the drafts of the other rows.
They were 32–57% slower than the fastest placement on the same card. The disk is only a part of that difference. With `--spec mtp --draft-tokens 6 --draft-min-p 0.9`, the RTX 3090 decoded the four Qwen4 requests from disk at 256, 253, 263 and 224 tokens/s, with the same answers.

On an RTX PRO 6000 Server Edition with `--max-context 1048576`, a prompt of 1,003,258 tokens took 77.9 s. The answer then came at 340 tokens/s.

The n-gram table must be in memory for these speeds. In a test on an RTX 5090 whose drive took 0.4 ms for a random read, the same
answer came at 322 tokens/s with a cold table and at 655 after a pass that read every row it needs. The server
[reads the table into the page cache](https://iamwavecut.github.io/ninfer-all/docs/flash-tables.html) after it starts if 8 GiB of RAM stay free, but not with experts on disk.

### GSQ-RCO IQ2_S

[Artifact](https://huggingface.co/WaveCut/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-NInfer-all), 13.95 GiB, with MTP and DFlash2 drafters.

| Card | Experts | GPU memory | First token, 1K | 8K | 64K | Prompt, 8K, tok/s | 64K | Decode, 1K/1K, tok/s | 1K/8K | 8K/1K | 64K/1K |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Tesla V100 | GPU | 21,912 MiB | 0.52 s | 2.59 s | 21.1 s | 3,100 | 3,100 | 174 | 169 | 175 | 176 |
| Tesla V100 | disk | 20,454 MiB | 0.52 s | 2.93 s | 22.5 s | 2,800 | 2,900 | 88 | 86 | 87 | 82 |
| RTX 3090 | GPU | 20,842 MiB | 0.15 s | 1.10 s | 9.14 s | 7,400 | 7,000 | 339 | 321 | 363 | 309 |
| RTX 3090 | disk | 19,896 MiB | 0.15 s | 1.16 s | 9.35 s | 7,000 | 6,900 | 175 | 169 | 170 | 160 |
| RTX 4090 | GPU | 21,070 MiB | 0.11 s | 0.60 s | 4.94 s | 13,600 | 13,100 | 530 | 461 | 472 | 440 |
| RTX 4090 | disk | 20,108 MiB | 0.12 s | 0.68 s | 5.46 s | 11,900 | 11,800 | 258 | 250 | 247 | 231 |
| RTX 5080 | RAM | 15,456 MiB | 0.10 s | 0.74 s | 6.26 s | 11,000 | 10,300 | 475 | 389 | 406 | 367 |
| RTX 5080 | disk | 15,456 MiB | 0.23 s | 0.76 s | 5.91 s | 10,800 | 10,900 | 261 | 258 | 248 | 220 |
| RTX 5090 | GPU | 21,248 MiB | 0.09 s | 0.43 s | 3.42 s | 18,800 | 18,900 | 711 | 646 | 658 | 599 |
| RTX 5090 | disk | 20,276 MiB | 0.10 s | 0.47 s | 3.67 s | 17,400 | 17,600 | 311 | 324 | 324 | 310 |
| RTX PRO 6000 | GPU | 21,230 MiB | 0.08 s | 0.39 s | 3.14 s | 20,800 | 20,600 | 660 | 665 | 673 | 592 |
| RTX PRO 6000 | disk | 50,566 MiB | 0.09 s | 0.43 s | 3.41 s | 18,700 | 18,900 | 358 | 348 | 350 | 327 |

Answers that ended before their limit: 64K/1K after 1,003 tokens in 1 of 12 rows.

With experts on disk and no drafts, decoding was 34–56% slower. The file also has a DFlash2 drafter, which
[`--spec dflash2`](https://iamwavecut.github.io/ninfer-all/docs/qwen4-drafting.html#dflash2-drafting) selects.

## Inkling 2 Mini

[UD-IQ4_XS](https://huggingface.co/WaveCut/Inkling-2-Mini-UD-IQ4_XS-NInfer-all), 16.05 GiB, with DSpark drafts.

| Card | Experts | GPU memory | First token, 1K | 8K | 64K | Prompt, 8K, tok/s | 64K | Decode, 1K/1K, tok/s | 1K/8K | 8K/1K | 64K/1K |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Tesla P40 | GPU | 18,877 MiB | 1.71 s | 16.1 s | 224.7 s | 510 | 280 | 28 | 22 | 24 | 20 |
| Tesla P40 | disk | 20,235 MiB | 1.72 s | 16.0 s | 224.6 s | 510 | 280 | 28 | 22 | 24 | 18 |
| Tesla V100 | GPU | 19,126 MiB | 0.55 s | 4.60 s | 77.4 s | 1,800 | 820 | 117 | 98 | 94 | 72 |
| Tesla V100 | disk | 20,484 MiB | 0.57 s | 4.67 s | 78.1 s | 1,800 | 810 | 112 | 93 | 104 | 70 |
| RTX 3090 | GPU | 19,008 MiB | 0.32 s | 2.18 s | 20.5 s | 3,800 | 3,100 | 214 | 188 | 181 | 154 |
| RTX 3090 | disk | 20,366 MiB | 0.33 s | 2.19 s | 20.6 s | 3,800 | 3,100 | 203 | 179 | 177 | 147 |
| RTX 4090 | GPU | 19,158 MiB | 0.18 s | 1.10 s | 9.39 s | 7,500 | 6,800 | 303 | 411† | 252 | 208 |
| RTX 4090 | disk | 20,512 MiB | 0.19 s | 1.14 s | 9.62 s | 7,200 | 6,600 | 286 | 391† | 249 | 206 |
| RTX 5080 | RAM | 15,332 MiB | 0.25 s | 1.49 s | 13.3 s | 5,600 | 4,800 | 251 | 211 | 189 | 159 |
| RTX 5080 | disk | 15,332 MiB | 0.52 s | 1.66 s | 13.9 s | 5,000 | 4,600 | 32 | 43 | 39 | 36 |
| RTX 5090 | GPU | 19,222 MiB | 0.13 s | 0.77 s | 6.90 s | 10,700 | 9,200 | 364 | 325 | 326 | 280 |
| RTX 5090 | disk | 20,572 MiB | 0.14 s | 0.78 s | 6.93 s | 10,600 | 9,200 | 337 | 302 | 335 | 254 |
| RTX PRO 6000 | GPU | 19,268 MiB | 0.12 s | 0.68 s | 5.86 s | 12,100 | 10,800 | 392 | 495† | 326 | 281 |
| RTX PRO 6000 | disk | 20,616 MiB | 0.12 s | 0.69 s | 5.95 s | 11,900 | 10,700 | 364 | 463† | 297 | 262 |

† A quarter or more of this answer repeats earlier text, and drafts fit such text better. Do not compare this rate with other cards.

With experts on disk, the cards that hold the whole model decoded between 10% faster and 9% slower. The 16 GB RTX 5080 keeps only
part of the experts in GPU memory. On that card, experts on disk cut the code request from 251 to 32 tokens/s, so keep them in RAM.

## Qwen3.8-27B

### GSQ-RCO IQ3_S

[Artifact](https://huggingface.co/WaveCut/Qwen3.8-27B-GSQ-RCO-IQ3_S-NInfer-all), 13.99 GiB, with MTP and DFlash2 drafters.

| Card | GPU memory | First token, 1K | 8K | 64K | Prompt, 8K, tok/s | 64K | Decode, 1K/1K, tok/s | 1K/8K | 8K/1K | 64K/1K |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Tesla P40 | 21,931 MiB | 3.62 s | 32.9 s | 535.7 s | 250 | 120 | 6 | 6 | 6 | 5 |
| Tesla V100 | 31,520 MiB | 1.14 s | 9.64 s | 110.8 s | 840 | 580 | 80 | 66 | 61 | 36 |
| RTX 3090 | 23,072 MiB | 0.57 s | 4.50 s | 46.5 s | 1,800 | 1,400 | 147 | 107 | 100 | 103 |
| RTX 4090 | 23,034 MiB | 0.26 s | 2.06 s | 20.7 s | 3,900 | 3,100 | 208 | 160 | 146 | 115 |
| RTX 5080, `int8` KV | 14,898 MiB | 0.35 s | 2.82 s | 26.3 s | 2,900 | 2,400 | 152 | 135 | 169† | 115 |
| RTX 5090 | 31,214 MiB | 0.21 s | 1.63 s | 16.8 s | 5,000 | 3,800 | 346 | 248 | 214 | 182 |
| RTX PRO 6000 | 96,294 MiB | 0.19 s | 1.46 s | 14.2 s | 5,600 | 4,500 | 359 | 249 | 297† | 211 |

† A quarter or more of this answer repeats earlier text, and drafts fit such text better. Do not compare this rate with other cards.

### Official groupwise-int

[Artifact](https://huggingface.co/neroued/Qwen3.8-27B-NInfer), 19.04 GiB.

| Card | GPU memory | First token, 1K | 8K | 64K | Prompt, 8K, tok/s | 64K | Decode, 1K/1K, tok/s | 1K/8K | 8K/1K | 64K/1K |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Tesla V100 | 31,444 MiB | 1.11 s | 8.86 s | 102.0 s | 920 | 630 | 47 | 41 | 36 | 23 |
| RTX 3090 | 23,050 MiB | 0.92 s | 4.99 s | 49.0 s | 1,600 | 1,300 | 123 | 108 | 109 | 82 |
| RTX 4090 | 23,012 MiB | 0.43 s | 2.98 s | 28.1 s | 2,700 | 2,300 | 127 | 133 | 125 | 99 |
| RTX 5090 | 31,064 MiB | 0.31 s | 1.67 s | 16.5 s | 4,900 | 3,900 | 230 | 237 | 222 | 167 |
| RTX PRO 6000 | 96,202 MiB | 0.25 s | 1.56 s | 14.6 s | 5,200 | 4,400 | 228 | 236 | 221 | 169 |

On Ampere and newer cards the server picks five DFlash2 drafts for both files. Where that drafter does not fit beside 65,536 tokens, it takes
three MTP drafts: for IQ3_S on the RTX 5080 and for the official file on the RTX 3090 and RTX 4090. On the Tesla V100 it picks MTP for IQ3_S and
DFlash2 for the official file. On the Tesla P40 it picks no drafts.

The RTX 5080 has no room for 65,536 tokens of BF16 KV beside the IQ3_S file, so its row uses the lossy `int8` format. It is the only
exception from the methodology's rule that such formats stay out of these tables. The official file is larger than the memory of that card.

## Ternary Bonsai 2.5 27B

[PTQ1_0](https://huggingface.co/WaveCut/Ternary-Bonsai-2.5-27B-PTQ1_0-NInfer-all), 6.17 GiB, with MTP drafts.

| Card | GPU memory | First token, 1K | 8K | 64K | Prompt, 8K, tok/s | 64K | Decode, 1K/1K, tok/s | 1K/8K | 8K/1K | 64K/1K |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Tesla P40 | 21,921 MiB | 3.69 s | 33.5 s | 540.3 s | 240 | 120 | 28 | 26 | 25 | 15 |
| Tesla V100 | 31,542 MiB | 1.09 s | 9.27 s | 108.6 s | 880 | 590 | 93 | 92 | 85 | 46 |
| RTX 3090 | 23,076 MiB | 0.46 s | 3.91 s | 43.1 s | 2,100 | 1,500 | 165 | 215 | 158 | 133 |
| RTX 4090 | 23,048 MiB | 0.20 s | 1.73 s | 18.7 s | 4,700 | 3,400 | 214 | 201 | 228 | 161 |
| RTX 5080 | 14,828 MiB | 0.28 s | 2.35 s | 26.0 s | 3,500 | 2,500 | 304 | 220 | 240 | 157 |
| RTX 5090 | 31,172 MiB | 0.15 s | 1.32 s | 14.7 s | 6,100 | 4,400 | 387 | 369 | 339 | 249 |
| RTX PRO 6000 | 96,274 MiB | 0.14 s | 1.20 s | 12.5 s | 6,800 | 5,200 | 451 | 390 | 366 | 262 |

### Ternary Bonsai 2 27B

[Artifact](https://huggingface.co/WaveCut/Ternary-Bonsai-2-27B-NInfer-all), 8.87 GiB, with DFlash2 drafts.

| Card | GPU memory | First token, 1K | 8K | 64K | Prompt, 8K, tok/s | 64K | Decode, 1K/1K, tok/s | 1K/8K | 8K/1K | 64K/1K |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Tesla V100 | 31,456 MiB | 1.07 s | 8.85 s | 102.1 s | 920 | 630 | 117 | 84 | 81 | 43† |
| RTX 3090 | 23,026 MiB | 0.36 s | 2.94 s | 34.3 s | 2,800 | 1,900 | 276 | 192 | 177 | 171† |
| RTX 4090 | 22,988 MiB | 0.17 s | 1.33 s | 15.0 s | 6,100 | 4,300 | 293 | 236 | 220 | 204† |
| RTX 5080 | 14,794 MiB | 0.22 s | 1.75 s | 20.6 s | 4,600 | 3,100 | 274 | 243 | 214 | 191† |
| RTX 5090 | 31,062 MiB | 0.13 s | 1.05 s | 12.3 s | 7,700 | 5,300 | 435 | 361 | 335 | 321† |
| RTX PRO 6000 | 96,204 MiB | 0.12 s | 0.96 s | 10.3 s | 8,500 | 6,300 | 488 | 350 | 338 | 317† |

† A quarter or more of this answer repeats earlier text, and drafts fit such text better. Do not compare this rate with other cards.

On the RTX 5090, generation 2.5 answered the coding request at 387 tokens/s and generation 2 at 435.

## Gemma 4

### 26B-A4B

[QAT Q4_0](https://huggingface.co/WaveCut/gemma-4-26B-A4B-it-QAT-Q4_0-MTP-NInfer-all), 14.75 GiB, with Google's draft assistant.

| Card | Experts | GPU memory | First token, 1K | 8K | 64K | Prompt, 8K, tok/s | 64K | Decode, 1K/1K, tok/s | 1K/8K | 8K/1K | 64K/1K |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Tesla P40 | GPU | 16,935 MiB | 0.74 s | 6.87 s | 141.0 s | 1,200 | 450 | 37 | 32 | 26 | 11 |
| Tesla P40 | disk | 17,737 MiB | 0.74 s | 6.77 s | 141.3 s | 1,200 | 450 | 36 | 31 | 26 | 10 |
| Tesla V100 | GPU | 17,228 MiB | 0.28 s | 1.89 s | 24.4 s | 4,300 | 2,600 | 230 | 207 | 181 | 126 |
| Tesla V100 | disk | 18,030 MiB | 0.29 s | 1.86 s | 24.5 s | 4,400 | 2,600 | 213 | 190 | 165 | 114 |
| RTX 3090 | GPU | 17,096 MiB | 0.15 s | 0.96 s | 11.8 s | 8,600 | 5,400 | 351 | 295 | 269 | 159 |
| RTX 3090 | disk | 17,896 MiB | 0.16 s | 0.94 s | 11.9 s | 8,700 | 5,400 | 325 | 271 | 239 | 149 |
| RTX 4090 | GPU | 17,252 MiB | 0.09 s | 0.49 s | 5.39 s | 16,600 | 11,900 | 478 | 401 | 356 | 253 |
| RTX 4090 | disk | 18,054 MiB | 0.09 s | 0.50 s | 5.52 s | 16,200 | 11,600 | 429 | 362 | 326 | 248 |
| RTX 5080 | RAM | 15,282 MiB | 0.11 s | 0.62 s | 8.18 s | 13,100 | 7,800 | 439 | 351 | 304 | 218 |
| RTX 5080 | disk | 15,284 MiB | 0.13 s | 0.62 s | 8.22 s | 13,100 | 7,800 | 169 | 232 | 240 | 149 |
| RTX 5090 | GPU | 17,402 MiB | 0.06 s | 0.36 s | 4.45 s | 22,700 | 14,400 | 692 | 597 | 500 | 366 |
| RTX 5090 | disk | 18,178 MiB | 0.06 s | 0.35 s | 4.51 s | 23,600 | 14,200 | 596 | 516 | 447 | 323 |
| RTX PRO 6000 | GPU | 17,446 MiB | 0.06 s | 0.33 s | 3.75 s | 24,800 | 17,100 | 723 | 608 | 538 | 358 |
| RTX PRO 6000 | disk | 18,254 MiB | 0.06 s | 0.33 s | 3.80 s | 25,100 | 16,800 | 626 | 523 | 480 | 343 |

Answers that ended before their limit: 1K/8K after 2,513–3,206 tokens; 8K/1K after 903–991 tokens; 64K/1K after 884–1,007 tokens.

### 31B

[QAT Q4_0](https://huggingface.co/WaveCut/gemma-4-31B-it-QAT-Q4_0-MTP-NInfer-all), 17.77 GiB, a dense model.

| Card | GPU memory | First token, 1K | 8K | 64K | Prompt, 8K, tok/s | 64K | Decode, 1K/1K, tok/s | 1K/8K | 8K/1K | 64K/1K |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Tesla V100 | 24,202 MiB | 1.50 s | 10.2 s | 122.2 s | 800 | 520 | 81 | 68 | 59 | 35 |
| RTX 3090 | 23,376 MiB | 0.70 s | 5.28 s | 61.8 s | 1,500 | 1,000 | 123 | 90 | 75 | 42 |
| RTX 4090 | 23,534 MiB | 0.39 s | 2.51 s | 27.5 s | 3,300 | 2,300 | 169 | 123 | 107 | 68 |
| RTX 5090 | 24,454 MiB | 0.25 s | 1.83 s | 23.0 s | 4,500 | 2,800 | 272 | 187 | 167 | 103 |
| RTX PRO 6000 | 24,528 MiB | 0.24 s | 1.64 s | 19.6 s | 5,000 | 3,300 | 270 | 192 | 176 | 100 |

Answers that ended before their limit: 1K/8K after 2,535–3,168 tokens; 8K/1K after 872–917 tokens; 64K/1K after 861–925 tokens.

With experts on disk, the 26B-A4B model decoded 2–14% slower on the cards that hold it and 21–61% slower on the RTX 5080.
The 31B file is larger than the memory of the RTX 5080.
The RTX 3090's 31B row ran a build of the fix in [PR 1566](https://github.com/iamwavecut/ninfer-all/pull/1566). In release 2026-12-28.8, this
row loses its drafts and decodes at 41, 41, 40 and 32 tokens/s.

## Flint

[UD-Q4_K_XL](https://huggingface.co/WaveCut/Flint-UD-Q4_K_XL-NInfer-all), 23.39 GiB. It drafts by context lookup.

| Card | Experts | GPU memory | First token, 1K | 8K | 64K | Prompt, 8K, tok/s | 64K | Decode, 1K/1K, tok/s | 1K/8K | 8K/1K | 64K/1K |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Tesla V100 | GPU | 27,192 MiB | 0.35 s | 2.13 s | 30.2 s | 3,800 | 2,100 | 159 | 161 | 147 | 109 |
| Tesla V100 | disk | 28,464 MiB | 0.36 s | 1.89 s | 30.2 s | 4,300 | 2,100 | 123 | 126 | 132 | 91 |
| RTX 3090 | RAM | 23,692 MiB | 0.17 s | 1.02 s | 13.1 s | 8,000 | 4,900 | 241 | 181 | 162 | 118 |
| RTX 3090 | disk | 23,694 MiB | 0.23 s | 1.05 s | 13.2 s | 7,700 | 4,800 | 203 | 166 | 147 | 105 |
| RTX 4090 | RAM | 23,660 MiB | 0.15 s | 0.54 s | 6.51 s | 15,100 | 9,800 | 228 | 220 | 194 | 144 |
| RTX 4090 | disk | 23,652 MiB | 0.19 s | 0.64 s | 6.74 s | 12,700 | 9,500 | 202 | 201 | 177 | 128 |
| RTX 5080 | RAM | 15,408 MiB | 0.27 s | 0.78 s | 9.57 s | 10,400 | 6,700 | 200 | 175 | 191 | 117 |
| RTX 5080 | disk | 15,408 MiB | 0.67 s | 0.92 s | 8.90 s | 8,800 | 7,200 | 18 | 13 | 19 | 15 |
| RTX 5090 | GPU | 27,308 MiB | 0.06 s | 0.39 s | 4.62 s | 20,800 | 13,800 | 455 | 447 | 406 | 268 |
| RTX 5090 | disk | 28,568 MiB | 0.07 s | 0.37 s | 4.66 s | 21,800 | 13,700 | 292 | 293 | 269 | 211 |
| RTX PRO 6000 | GPU | 27,354 MiB | 0.06 s | 0.35 s | 4.03 s | 23,400 | 15,900 | 457 | 460 | 426 | 261 |
| RTX PRO 6000 | disk | 28,626 MiB | 0.06 s | 0.35 s | 4.15 s | 23,100 | 15,400 | 298 | 307 | 295 | 212 |

Answers that ended before their limit: 1K/8K after 6,531–8,051 tokens in 6 of 12 rows.

The Tesla V100, RTX 5090 and RTX PRO 6000 hold the whole model. The RTX 3090, RTX 4090 and RTX 5080 keep its experts in RAM.
With experts on disk, decoding was 10–36% slower on the cards that hold the model and 8–16% slower on the RTX 3090 and RTX 4090.
On the RTX 5080 it fell from 200 to 18 tokens/s on the code request, so keep the experts in RAM there.

## Muse Glimmer 1.5 30B

[NVFP4](https://huggingface.co/WaveCut/Muse-Glimmer-1.5-30B-NVFP4-NInfer-all), 17.98 GiB, with the release's DFlash2 drafter.

| Card | GPU memory | First token, 1K | 8K | 64K | Prompt, 8K, tok/s | 64K | Decode, 1K/1K, tok/s | 1K/8K | 8K/1K | 64K/1K |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Tesla V100 | 19,528 MiB | 1.06 s | 7.84 s | 73.9 s | 1,000 | 870 | 103 | 42 | 46 | 35 |
| RTX 3090 | 19,328 MiB | 0.94 s | 6.55 s | 54.4 s | 1,200 | 1,200 | 246 | 102 | 97 | 71 |
| RTX 4090 | 19,476 MiB | 0.46 s | 3.27 s | 26.8 s | 2,500 | 2,400 | 349 | 131 | 135 | 109 |
| RTX 5090 | 19,634 MiB | 0.14 s | 0.90 s | 8.39 s | 9,000 | 7,600 | 541 | 219 | 222 | 169 |
| RTX PRO 6000 | 19,684 MiB | 0.11 s | 0.73 s | 6.80 s | 11,200 | 9,400 | 908 | 225 | 237 | 143 |

The file is larger than the memory of the RTX 5080. For 16 GB, see the [IQ3_XXS file](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html).

## Hardware

Each host ran one GPU at the board's default power limit and clocks, over all of its PCIe lanes. No sample under load
showed a thermal limit. **Usable threads** and **RAM** are what the server could use of the machine.

| Card | Memory (GB) | Limit (W) | PCIe | CPU | Usable threads | RAM (GiB) | Driver |
|---|---:|---:|---|---|---:|---:|---|
| Tesla P40 | 24 | 250 | 3.0 x16 | Intel Xeon E5-2670 v3 | 23 | 85 | 580.178.04 |
| Tesla V100 | 32 | 300 | 3.0 x16 | Intel Xeon Gold 6130 | 15 | not recorded | 580.178.04 |
| RTX 3090 | 24 | 390 | 4.0 x16 | AMD Ryzen 9 3900X | 23 | 62 | 595.99.02 |
| RTX 4090 | 24 | 450 | 4.0 x16 | AMD Ryzen Threadripper PRO 3975WX | 12 | 93 | 595.112.13 |
| RTX 5080 | 16 | 360 | 5.0 x16 | Intel Core Ultra 5 250KF Plus | 17 | 62 | 595.91.07 |
| RTX 5090 | 32 | 600 | 5.0 x16 | AMD EPYC 9115 | 12 | 62 | 580.178.04 |
| RTX PRO 6000 | 96 | 600 | 5.0 x16 | AMD EPYC 9174F | 32 | 251 | 595.112.07 |

The RTX PRO 6000 is the Blackwell Workstation Edition. The Tesla V100 is the 32 GB SXM2 board, and both Tesla cards have ECC enabled.
The RTX 3090 and RTX 5090 are boards with a higher default limit than the 350 W and 575 W of the reference cards.

The RTX 4090 was part of a machine that other tenants also used. The load average there was 6–14 of 64 threads,
our server included. The Tesla hosts were parts of machines too, with a load of at most 12.
On a whole RTX 4090 machine, Bonsai 2.5 and Gemma 4 26B-A4B decoded within 1% of the rows here.
On the RTX PRO 6000, the next model file was downloading during every row except Flint's and those with experts on disk. The [methodology](https://iamwavecut.github.io/ninfer-all/docs/performance/methodology.html)
excludes such a load, so these rows are exceptions.

The two requests of 1,024 input tokens show how steady the first token is. In most rows, their times differ by at most 14%.
The exceptions are Gemma 4 31B, by up to 1.87 times on the RTX PRO 6000, and Inkling 2 with experts on disk on the RTX 5080, by 1.53 times.
The tables show the first token of the coding request.

## Reproduce the comparison

We measured the [Linux release 2026-12-28.8](https://github.com/iamwavecut/ninfer-all/releases/tag/2026-12-28.8) on 28 December 2026.
The Tesla cards used the CUDA 12.9 package and the RTX cards the CUDA 13.4 package.
On each card, a new [calibration](https://iamwavecut.github.io/ninfer-all/docs/device-profiles.html) filled the routes that the built-in profile of this release
does not have, and the server read the result through `NINFER_DEVICE_PROFILES`. Without that file, the release uses its general rules for these routes.

1. Read the model file once before a row with experts on disk, and the n-gram table before a Qwen4 row, for example with `cat`.
2. Start a server with the model. Use the defaults and a context of 65,536 tokens.

   ```bash
   ninfer-serve "$WEIGHTS" --max-context 65536 --max-concurrency 1
   ```

   - For Qwen4, add `--ngram-table "$TABLE"` with the BF16 file.
   - For a row with experts in RAM or on disk, add `--expert-residency host` or `--expert-residency disk`.
   - For Qwen3.8 IQ3_S on the RTX 5080, add `--kv-dtype int8`.

3. Run the [client](https://github.com/iamwavecut/ninfer-all/blob/master/tools/bench/run_speed_rows.py) from the `master` branch on the same host.
   It builds the prompts from this repository's files, so point `--root` at a checkout of the release's tag.

   ```bash
   git worktree add ../ninfer-release 2026-12-28.8
   python3.11 tools/bench/run_speed_rows.py http://localhost:8080 my-card --root ../ninfer-release --output rows.json
   ```

The first token covers the whole prompt, because no request shares a prefix with an earlier one. One run is not a distribution:
differences of a few percent between rows carry no meaning.

On the Tesla P40, RTX 3090 and RTX 5080 hosts, the whole n-gram table did not stay in memory. For their Qwen4 rows, a first pass of the
same requests read the rows it needed, and the server ran with `--no-prefix-reuse`. The RTX 5090 host held the table, but not
all of the UD-IQ4_XS file beside it, so its disk row includes reads from the drive.

Speeds at 512 and 32,768 input tokens, with explicit draft settings, are in the [comparison of 16 December](https://iamwavecut.github.io/ninfer-all/docs/performance/gpu-comparison-2026-12.html).
