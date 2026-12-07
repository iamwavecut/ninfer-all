# RTX 4090 combined profile quality A/B

2026-12-07. Windows SM89 RTX 4090, already hardware-unlocked, CUDA 13.4.92, 450 W unchanged. Same Heretic UD-IQ4_XS V2, Q8_0 RAM Engram, device experts and INT8 G64 KV in both arms. Reference: all eight experimental flags off. Candidate: FIXED_TUNE, SPARSE_TUNE, SPARSE_STREAM_TUNE, HC_TUNE, HC_FUSE on; UNLOCK_LT, MMQ_TUNE, MOE_TUNE off (all NINFER_SM89_ prefix). Compare same binary within each experiment. No change to stable, weights, quantization or firmware.

## Native causal perplexity

Recompiled the original three perplexity application translation units, relinked with the same patched CUDA objects and matching c9935171a base libraries as runtime-round2. The native Qwen4 scorer actually forwards <=512 tokens at a time even though the generic report lists 1024. Thus it does not exercise all 4096-chunk generation paths. It disables speculative decoding and uses causal target log probabilities, not generated-token approximations.

Paired excerpt corpus: from the six quick streams of ninfer-ppl-heldout-2026-09-v1, first and midpoint 16000 Unicode characters each (12 streams, local manifest contains hashes). Sliding context 4096, stride 2048, KV resident 4096.
| Domain | Scored tokens | PPL both arms |
|---|---:|---:|
| github_code | 8436 | 1.964380 |
| own_code | 8522 | 2.578145 |
| arxiv | 7234 | 6.457225 |
| wikipedia_en | 7354 | 6.612364 |
| wikipedia_zh | 21866 | 12.032989 |
| synthetic_chat | 9306 | 5.432405 |
| overall | 62718 | 5.897525979007131 |

All 25 window total NLL values exactly equal. Overall total NLL 111295.15676647975, score rate 4024.31 / 4145.90 tok/s. The first PowerShell wrapper falsely reported failure after the native program emitted a complete report because Start-Process ExitCode was null; verified complete report and logs before comparing.

Additional native test: all six entire quick streams (not all 12 full-mode streams), context ceiling 66049, stride 2048, resident 32768, 391000 scored tokens, six windows. Both PPL 5.024903162566472, total NLL 631232.8174077038; all six window totals exactly equal. Score rate 5160.4 / 5146.1 tok/s. These are overlapping corpora, not independent samples to add together. Initially the intended long-prefix probe compiled the original files because compile_commands used forward-slash file paths and backslashes in commands; this run is valid only as additional native 512-token scoring. Corrected source substitution before the next experiment.

## Isolated 4096-token-prefix scoring probe

Test-only executable ninfer-perplexity-prefix4096.exe, same CUDA objects; three scratch C++ files modified, actual input path substitution checked. Patch at bench/ops/sm89_prefix4096_scoring_probe.patch; **not applied to production files**. Test patch sets causal scoring prefill chunk to 4096, forwards each complete prefix block with no logits, and scores only the next 512 target tokens using the original <=512-logit path. Both arms use identical test executable. Six quick corpus streams, prefix lengths 16384/32768/49152 (65536 unavailable in those streams), context ceiling 66049, 32768 resident INT8 KV and streamed sparse KV confirmed in logs. 18 windows, 9216 scored tokens. No per-token score trace; comparing aggregate window NLL exactly. Report confirms actual 4096 prefix chunks and 512 score tiles.
| Domain | PPL both arms |
|---|---:|
| github_code | 2.000956 |
| own_code | 2.545390 |
| arxiv | 8.074528 |
| wikipedia_en | 4.764421 |
| wikipedia_zh | 11.618092 |
| synthetic_chat | 4.762427 |
| overall | 4.704502856920244 |

Overall NLL 14271.16128526944; all 18 window totals exactly equal. 64.6817 / 62.6169 seconds, suffix-scoring rate 142.48 / 147.18 tok/s (includes entire prefix computation, not normal prefill throughput). Does not establish logit identity or quality at 204800 positions; actual longest prefix 49152. No path-hit instrumentation.

## Bounded agentic coding

Same runtime-round2 server, 204800 max context, 4096 prefill chunk, DFlash2 K6/min-p 0.6, INT8 resident 32768, GPU experts, RAM Engram, CUDA graphs, greedy temperature0 seed123, reasoning off, 2048 max output per turn. Two separate server sessions. 12 existing custom coding tasks from qwen4-controlled-mtp-v017-20261206/tasks.json (SHA256 084748c49deab1f5d5cfb2ed06bc8ebaa12e5a122c40220532aef22168edc920), 102 hidden functional cases. Real OpenAI-compatible tools read_file/write_file/check_syntax/submit against an in-memory repository. First prompt 21274 tokens with unrelated synthetic project code; prefix cache enabled, tool follow-ups naturally reuse it. No arbitrary generated code executed on Windows. The tool check_syntax does not reveal hidden results. This is a bounded local tool-use benchmark, not SWE-bench, HumanEval, or Qwen Code running on a real repository.

Both profiles submitted 12/12, 49 API requests, 61 tool calls, 1064688 total reported prompt tokens (1040255 cached), 7969 completion tokens, task wall time excluding startup 27.265 / 27.297 seconds. All 12 submitted source strings and tool call argument/result-status records exactly equal. Functional evaluation independently transferred 102 cases and 12 unique candidates to disposable Linux execution sandbox; transfer hash verified, AST-unparsed source with comments/docstrings stripped for compact transfer (no candidate reads docstrings), reviewed imports and no dynamic I/O. Each task ran in separate user/network namespace with CPU/memory/file-size limits, fresh candidate namespace per case. First evaluator run's 192 MiB address-space cap caused evaluator MemoryErrors; repeated at 768 MiB without evaluator errors. Strict return types, input mutation and specified mutable alias checks. Same candidate source per task in both arms, evaluated once per unique candidate.
| Task | Passed / total (both) |
|---|---:|
| merge_intervals | 8/8 |
| dependency_order | 8/8 |
| merge_patch | 8/8 |
| pagination | 8/8 |
| sliding_window | 8/8 |
| inventory | 8/8 |
| ttl_lru | 8/8 |
| semver | 10/10 |
| utf8_stream | 8/10 |
| weighted_path | 8/8 |
| retry_scheduler | 4/8 |
| transaction_patch | 10/10 |
| total | 96/102 |

10/12 complete tasks, 94.12% cases. UTF-8 loses trailing CR on unterminated line and returns synthetic empty line for empty chunks. Retry scheduler returns tuples containing timestamp/job instead of requested retry values. These errors are identical in both profiles. No model quality regression observed on this sample; no claim that all coding tasks are solved. The agentic wall time is essentially unchanged with high cache reuse and tiny incremental prompts. No test of xhigh thinking, multi-file live repo edits, real Qwen Code/SWE-bench, or long generation.

## Reproduction and status

Local evidence: build-unlock/quality-ab/{corpus,ppl-*,ppl-long-*,ppl-prefix4096-*,agentic,long-scorer-src}; actual runtime binaries in build-unlock/runtime-round2. Native command uses --corpus manifest.json --quick --context 4096 --stride 2048 --kv-dtype int8 --expert-residency device --ngram-table PATH --ngram-residency ram --kv-resident 4096 --output DIR; for full quick native and scratch prefix scorer context 66049/resident 32768. Test-only patch must be applied only in scratch source checkout, and rebuilt with matching base/CUDA objects. Agentic generator bench/ops/sm89_agentic_eval.py accepts paths and --mode base|exact --chunk 4096 --count 12. It does not execute candidates. Evaluate hidden cases only in disposable isolated environment; do not run generated code on host. No stable promotion; full clean Windows/Linux CUDA 12.9/13.4 builds, locked-card path tests, full independent agentic benchmark, route-hit traces and broader context/vision stress tests still outstanding.
