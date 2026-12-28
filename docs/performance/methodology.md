# Performance methodology

[Performance](https://iamwavecut.github.io/ninfer-all/docs/performance.html) · [Runner usage](https://iamwavecut.github.io/ninfer-all/tools/bench/#serving-corpus-benchmark)

The [published speeds](#published-speeds) of the model pages and the README follow the first section.
The other sections are the contract of the serving corpus runners.

## Published speeds

One row is one run of one model on one card, in the fastest setup that changes no result: the
release's defaults with their drafts, routed experts on the card where they fit and in host memory
otherwise. A mixture-of-experts model gets a second row with `--expert-residency disk`, its file read
into the page cache beforehand, for machines without the memory to pin the experts. An n-gram table
that stays on disk is read into the page cache as well. No option is swept, and lossy formats stay
out of these tables.

**Requests.** The lengths are the fixed sequences of
[InferenceX](https://inferencex.semianalysis.com/about) and one long prompt of our own. A fresh
`ninfer-serve --max-context 65536 --max-concurrency 1` answers a short warm-up request and then four
greedy requests, one at a time:

| Profile | Input tokens | Output tokens, at most | Task |
|---|---:|---:|---|
| 1K/1K | 1,024 | 1,024 | write tests for a Python module and refactor it |
| 1K/8K | 1,024 | 8,192 | write a long guide on the subject of a text |
| 8K/1K | 8,192 | 1,024 | summarize documents |
| 64K/1K | 64,000 | 1,024 | summarize documents |

The prompts are this repository's documents and source, because drafts depend on what is written:
random tokens would hide them. The client fits each prompt to its length with probes of one output
token, so the lengths differ from the table by up to 2%. An answer may end before its limit. InferenceX sweeps the number of
concurrent requests on servers; these tables measure one request, the usual load of a local machine,
so the two sets of numbers share the lengths and are not a comparison.

**Metrics.** The time to the first token is measured at the client, from sending the request to the
first streamed text. The prompt rate is the input length divided by that time, so it includes the
request's preparation and the first output token. The decode rate is `(completion_tokens - 1) / (last text - first text)`, the
interactivity of InferenceX for one user, and excludes the prompt. The tables give the first token of
1K, 8K and 64K inputs, the prompt rate of 8K and 64K inputs and the decode rate of all four requests.

**Environment.** The host must not shape the number:

- the card's power limit is its default one, and its clocks are not locked;
- under load the PCIe link runs at the highest generation and width of the card;
- no other process uses the GPU, and no build, download or other load runs on the host;
- clocks, power, link, temperature and the reasons for lower clocks are sampled once a second.

A row that breaks one of these conditions is not published. The one exception is a rented server on
which other tenants use a small part of the CPU: its rows state that load.

**Table.** Every page uses the same columns; a model without experts drops the second one, and a table
of several artifacts names them after the card:

| Card | Experts | GPU memory | First token, 1K | 8K | 64K | Prompt, 8K, tok/s | 64K | Decode, 1K/1K, tok/s | 1K/8K | 8K/1K | 64K/1K |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|

Experts are on the `GPU`, in `RAM` or on `disk`. GPU memory is what `nvidia-smi` shows after the four
requests.

**Publication.** A table names the release, the date, the host, the artifact and the command. A new
row replaces the old one whether it is faster or slower. One run is not a distribution: differences
of a few percent between rows carry no meaning. Dated before and after comparisons keep their own
conditions.

**Reproduce.** With a server running and a checkout of the release's tag:

```bash
python3.11 tools/bench/run_speed_rows.py http://localhost:8080 my-card --output rows.json
```

## Serving corpus

The workloads, measurement boundaries and metrics of the serving corpus runners
(`tools/bench/run_serve_corpus.py`, `tools/bench/run_serve_concurrency.py`). Engine and Op
benchmarks have their own contracts in [bench/README.md](https://iamwavecut.github.io/ninfer-all/bench/); their rates do not
establish HTTP serving performance.

For paired 512- and 32,768-token inputs, use the [December comparison client](https://iamwavecut.github.io/ninfer-all/docs/performance/gpu-comparison-2026-12.html#reproduce-the-comparison).
It checks the token IDs after chat formatting and disables prefix reuse. Its three-task medians
are separate from the serving corpus aggregates below.

## Server profile

Every run serves one persistent `ninfer-serve` over loopback OpenAI Chat Completions with
`stream=false`, CUDA Graphs on, prefix reuse off (`--no-prefix-reuse`), 1,024-token prefill chunks
and the KV format the runner is given (`int8` by default). Startup and warmup lie outside the
measured requests. Stochastic runs pin their whole sampling profile (temperature 0.6, top-p 0.95,
top-k 20, min-p 0, presence penalty 1.0, frequency penalty 0), so a change of model defaults does
not change the method; `--sampling greedy` selects exact argmax.

| Report label | Runner mode | Server options |
|---|---|---|
| MTP0 (no speculation) | `mtp0` | `--spec none` |
| MTP3 | `mtp3` | `--spec mtp --draft-tokens 3 --lm-head-draft` |
| DFlash, block=8 | `dflash7` | `--spec dflash --draft-tokens 7 --lm-head-draft` |
| DFlash2, block=8 | `dflash2_7` | `--spec dflash2 --draft-tokens 7 --lm-head-draft` |

`K` denotes draft tokens; block size is `K+1`. Weight format, backend, draft count, and proposal
head are separate experimental dimensions.

## Workloads and measurement boundaries

### Single-request phases

The MTP0 context-length profile uses `long_niah_8k`, `long_niah_64k`, `long_niah_128k`, and
`long_niah_256k`: thinking disabled, 128 output tokens requested, five seeds per fixture.
Tables retain actual prompt lengths. This suite measures prefill, server TTFT, and baseline decode.

The speculative corpus uses three reasoning fixtures (`long_decode_aime26_01`,
`long_decode_aime26_15`, `long_decode_aime26_30`) with thinking enabled and a 65,536-token output
budget. Twelve other fixtures cover Code, Story, Translation, and Structured output, with three
fixtures per category, thinking disabled, and a 4,096-token output budget. Each fixture has five
seeds, giving 75 requests per corpus. Actual completion lengths are measurements, not budgets.

Fixture content is in [examples/cli/manifest.json](../../examples/cli/manifest.json); fixture
selection and the five seeds are in [run_serve_corpus.py](../../tools/bench/run_serve_corpus.py).
Keep their identity when comparing runs. Serial runs submit one request at a time to one
persistent server. A corpus-makespan C=1 point can also supply these phase statistics.

### Corpus makespan

Each concurrency point starts a fresh server. The runner shuffles the fixed request set once with
seed `20260811` and preserves its ordered HTTP send sequence at every C. Exactly C persistent
workers submit their next request after reading their current response. Makespan starts at worker
release and ends when the last complete HTTP response has been read. It includes prefill, decode,
workload transitions, admission waits, and drain. Average decode batch covers the entire run.

Prompts, seeds, and send order are fixed; stochastic continuations and token totals can vary with
weights, backends, and concurrency. Report token totals alongside makespan and rate.

### Decode saturation

The MTP3 waves use `long_decode_aime26_15`, thinking enabled, and an 8,192-token output budget per
request; the rendered prompt length is model-specific. At each C, a fresh server releases C requests with distinct fixed seeds and waits for every
response. Each request has a 16,384-token context ceiling; the measured automatic KV capacity is
`C * 16,384` tokens.

Steady throughput includes only complete one-second server intervals with zero computed prefill
tokens, `running=C`, `prefilling=0`, `decode_ready=C`, at least one decode round, and exactly C rows
in every round. Ramp-up, prefill, and drain are excluded. Wave makespan still spans client release
through the last complete response. Acceptance is aggregated over the full wave, not just steady
intervals. Each point is one wave, not a repeated-sample mean.

## Metrics and statistics

| Metric | Definition |
|---|---|
| Prefill phase (tok/s) | `prompt_tokens / prefill_seconds` for each serial request |
| Server TTFT (ms) | `1000 * (prepare_seconds + vision_seconds + prefill_seconds)` |
| Decode phase (tok/s) | `(completion_tokens - 1) / decode_seconds` for each serial request |
| Corpus prefill (tok/s) | Total computed prefill tokens / full corpus makespan |
| Corpus decode (tok/s) | Total decode tokens / full corpus makespan |
| Steady decode (tok/s) | Sum of committed decode tokens / sum of selected interval seconds |
| Requests/s | Number of requests / full corpus makespan |
| Spec acceptance | Accepted draft tokens / drafted tokens |
| Spec tokens/round | `1 + accepted_tokens / speculative_rounds` |

Server TTFT is an internal phase sum. It does not include ingress queueing or HTTP transport and
is not the external streaming TTFT measured by the [Serve TTFT client](https://iamwavecut.github.io/ninfer-all/tools/bench/ttft/).
The three decode rates have different time denominators and must not share an unlabeled column.
Committed decode tokens exclude the first completion token produced by prefill.

Single-request tables report arithmetic mean ± sample standard deviation of per-request values.
Category rows pool 3 fixtures × 5 seeds: their deviation includes differences between fixtures.
For greedy repetitions, within-fixture timing variation remains, while deterministic output and
acceptance values may have zero deviation. A single wave or corpus point has no sample deviation.

Acceptance in a phase table is the mean of per-request ratios. Acceptance in a corpus or wave
table is the ratio of summed accepted and drafted tokens. Do not interchange these aggregations.
Calculate new statistics and comparisons from unrounded reports. Display phase rates and their
deviations to one decimal, seconds to two decimals, acceptance to one percentage decimal, and
tokens/round and speedups to two decimals. Keep token totals and sample counts exact.

## Output checks and comparisons

Performance runs check execution failures, token accounting, termination reasons, and obvious
repetition. Pathological samples stay in fixed-corpus statistics, labeled next to the affected
results; statistics that exclude samples name the exclusions. A natural stop or high throughput
alone does not establish successful task completion.

A comparison names both runs, the metric, and the differences in configuration or workload. A
throughput speedup is `new / baseline`; a makespan speedup is `baseline / new`; relative change is
`(new / baseline - 1) * 100%`. C=1 must be the matching suite/profile baseline. Fixed-request
workloads with varying output lengths are not fixed-token measurements, and MTP0 context profiles
and speculative scenario suites use different workloads, so they cannot establish per-scenario
speculative speedups. Calculate comparisons from unrounded reports; raw reports stay local under
`profiles/bench/`.
