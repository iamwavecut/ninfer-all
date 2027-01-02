# Device route profiles

Many NInfer operations have several interchangeable schedules: CTA shapes and warp counts of the
small-T attention kernel, the column tiles of the ternary and groupwise projections, whether the
probability-times-value product accumulates in FP16, which prompt-attention kernel prefills. The
compiled tables that choose between them were measured on one card. The best choice depends on the
part: its SM count sets how many CTAs fill a wave, its memory system sets where a kernel stops being
latency-bound, and a schedule that is best on an RTX 5090 can be several times slower on an RTX 3090.

A device route profile records, for one GPU model, the schedule each operation takes per width band
as a measurement found it. The engine installs it before any operation runs; operations without an
entry keep their compiled route.

## Where profiles come from

Up to three layers answer, per route key:

1. **Your profile file.** `$NINFER_DEVICE_PROFILES`, else `$XDG_CACHE_HOME/ninfer/device-profiles.json`,
   else `~/.cache/ninfer/device-profiles.json` (`%LOCALAPPDATA%\ninfer\device-profiles.json` on
   Windows). `--device-profile-path` names another file.
2. **The built-in table.** The binary carries profiles measured on every GPU model that the Profile
   column of the [card tables](https://iamwavecut.github.io/ninfer-all/docs/gpus.html#cards) marks
   (`src/runtime/engine/device_profiles.json`), as a rule at the card's default power limit. Each
   entry records its measurements in `origin` with dates and, for nearly all
   of them, the power limit (that of the RTX 4080 Laptop GPU is not recorded). An entry holds the
   keys that the calibrations of its card measured, so an entry older than a key lacks it. Where
   whole-model runs contradicted a calibration, the entry holds their choice, as for
   `gguf_vector/q4_k` on the RTX 3090. The keys that calibration does not measure (below) come from
   such runs and from Op benchmarks. Variants that report different names have their own entries,
   such as the PRO 6000's Workstation (600 W), Max-Q (300 W) and Server editions. The Turing entries
   come from the `75` code, the only code that runs on them; its route catalog lacks the keys a
   Turing build never selects.
3. **The compiled route** of each operation, for a key neither names. Use `ninfer-calibrate` for the full sweep.

Calibration uses the built-in schedule for the current GPU, operation and width as its reference.
If the table has no applicable choice, the reference is the operation's compiled route.
A local override must beat that reference in both confirmation passes. The compiled route
can compete against a named built-in choice. An empty schedule records its win.

A tie leaves no local override. A new measurement also retires an earlier local choice for the
same widths in a compatible environment. Other widths and keys keep their previous choices.
A gap between two local overrides uses `builtin` to follow the current built-in schedule.
If no candidate wins on a fresh setup, the utility creates no profile entry.
An automatic startup check can test a width again when the cache has no override for it.

## Startup measurements

`--device-profile auto` reads each distinct CUDA device before workspace planning and graph capture.
The Qwen3.5 and Muse Glimmer tensor-parallel paths use the bound weights on each rank, after
loading the model. The other paths inspect the artifact directory before loading the weights.
Each Engine owns its routes. Its workers and Muse Glimmer rank threads inherit the choices
at startup. Calibration has a separate scope, including on failure.
The startup log reports the loaded image, free and total memory, throughput of supported instruction
types, copy rates and elapsed time. The FP16 and FP32 accumulator tests use identical FP16 operands.
Their relative speed can change on two cards of one model. It does not identify a firmware change.
A build that includes both 86 and 89 carries the Ada instructions for the FP8 probe.
An 86-only build on Ada cannot measure that rate. Unsupported operations report zero. The engine never changes a power limit or GPU firmware.

The local-memory probe uses two buffers of 16 to 128 MiB each, sized from L2. It releases them
before the schedule trials. The Qwen3.5 context cache also tests both directions of pinned transfers.
Its planner updates the cost per byte and keeps the launch and batch costs. An explicit transfer
preset takes precedence. Tensor parallelism measures rank transfers on the actual links. Cards
of the same geometry share the mean memory rate when the slower one reaches 80% of the faster one.
CPU expert work and host or disk delivery retain their runtime measurements.

The engine reads clocks, PCIe width and generation, slowdown events and power limits if NVML supplies them.
The configured power limit identifies the environment. The effective limit can change with the load, especially on laptops.
The engine shows that limit in telemetry. It does not use it as a cache key.
If only one of two profiles has a configured limit, the engine keeps their measurements separate.
If neither has a limit, the engine can compare rates alone.
Every five seconds the engine checks the configured limit and thermal slowdown.
Three consecutive changes request a fresh check when the next Engine starts in this process.
Running graphs retain their plans.

An RTX 2080 Ti with 22 GiB can use the same measured kernel geometry as the 11 GiB version.
Memory planning uses available CUDA memory and the applicable OS budget. Neither capacity nor a
momentary idle clock determines throughput. GPU name, compute capability, SM count and memory bus
identify the built-in measurements. CUDA launch and workspace limits still govern each kernel.

The pipeline diagnostic can set `NINFER_DIAGNOSTIC_ROUTES` to a separate file with a complete
route table for the exact target geometry and no calibration block. In auto mode the engine
reports the override and bypasses the local cache and schedule trials. It rejects a mismatch.

After the short probes the engine can compare candidate schedules on synthetic inputs selected by
the artifact's formats, matrix shapes, KV storage and chunk size. It checks outputs, measures three
samples per block and screens for a gain above 5%. Each of two confirmation passes must
show a gain above 2.5%. A known GPU has a three-second budget and a GPU without a built-in entry has ten
seconds per device. The budget limits admission of trials. An in-flight kernel, CUDA initialization
or allocation can extend elapsed time. A noisy probe, thermal slowdown or less than 1536 MiB free
skips the automatic sweep. Before the engine applies new decisions, a short probe checks for thermal
slowdown, a change in the configured power limit or a rate change over 15%. If the check fails,
the engine discards the new decisions and skips idle trials.

An idle GPU reaches its operating clocks only under load, while the short probe takes about 40 ms.
Before the trials, and where a lower rate excludes an otherwise compatible key that no other record
supplies, the engine loads the GPU in windows of 100 ms. It continues until the clocks of three consecutive windows
agree within 3% and their rates within 5%, for at most ten windows, and stamps the trials with those rates.
The budget starts after these windows. On a cold GTX 1070 the FP32 rate of the first window was 18% below
the settled rate, and the sixth window ended the wait. A complete cache hit needs no second probe.

| Route | What can change at startup |
| --- | --- |
| `attn_pv_f16/prompt`, `attn_pv_f16/decode` | Independent PV accumulation tests for packed KV. Local keys append the coding and query and KV head counts. Both paths test `rk8v4`, `rk4v4` and `rk4v4-e8`. Decode also tests `int8` and `rk2v4-e8`. The prompt check covers every output row. |
| `fp8_a8/{linear,add,swiglu}/NxK` | Native versus alternate A8 tiles for the registered shapes. The model's activation policy and workspace remain in force. |
| `bf16_product/{bf16,fp32}/NxK` | Chunked GEMV versus GEMM at 17 to 64 tokens. Each GEMV launch still handles at most 16. |
| `bf16_projection` | Local keys append `/m<tokens>`. At the prompt chunk width (up to 2048), a trial checks up to three unique zero-workspace plans for widths of at least 256 or a matching built-in plan. A built-in plan, including split K, becomes the reference and the usual product also competes. The trial requires identical bits on the calibration inputs. A local `builtin` result keeps the reference. |
| `nvfp4_general_prefill` | Packed versus compiled A16 prefill for the exact matrix geometry, with exact FP32 comparisons. When the local measurement is missing the closest built-in shape supplies the default. |
| `gguf_vector` | Missing Q4_K, Q5_K and Q6_K vector routes. |

The automatic sweep covers the families in this table. It leaves large sweeps such as
`gguf_matrix`, `moe_dense_rows`, `hyper_connection` and `attn_i8_small` to
`ninfer-calibrate`. For those keys the built-in measurements remain the fallback when
a local result expires. The engine cannot infer a new winning schedule from watts or
instruction throughput alone. A change to the power limit does not retune a running graph.

The general BF16 product requires FP32 sums. Its cuBLAS path disallows reduced-precision
reductions for BF16 output. The automatic Lt trials exclude split-K plans. A GEMV launch handles at most
16 columns, including when a measured band calls it several times. A single-column result
and the corresponding column of a call of up to 16 tokens must agree bit for bit.
The startup comparison can reject a faster alternative that differs only in the last
bits. The offline qualification also checks the product against an independent FP64
reference and can accept different rounding within the Linear tolerance.

An entry applies only to the same hardware class (the GPU name and compute capability) and the same
SM count, so a laptop part that shares a desktop part's name but not its SM count is calibrated on its
own. An entry with `memory_bus_bits` also applies only to cards of that memory bus width: the RTX 3060
of 12 GB (192 bits) and the one of 8 GB (128 bits) report one name and 28 SMs each, and have a
built-in profile each. Calibration records the width; an entry without it applies to any width where
no entry names the card's. With several GPUs (`--devices`), every distinct device gets its own
profile.

The CLI, server, perplexity evaluator and inference benchmark default to
`--device-profile auto`. To keep startup measurements and skip all background choices,
use `--device-profile startup`. For compiled routes only, use `--device-profile off`.
Select `calibrate` to measure the full catalog at startup. Only `auto` runs idle trials.
Set `--device-profile-path FILE` to select the local profile file.

## Idle measurements

In `auto`, the text Engine also checks products that it actually runs. It can compare
two schedules when the scheduler parks. Use `startup` for latency-sensitive service.
The worker checks for new requests between operations. CUDA can finish an operation
that the worker already submitted. This can delay a request.

| Product | What the worker compares |
| --- | --- |
| Dense GGUF Q4_K, Q5_K and Q6_K | Scalar and cooperative loads |
| Dense GGUF PTQ1_0 on Ampere and later | Direct and staged loads |
| Other dense GGUF vector formats, including IQ, Q4_0, Q8_0 and MXFP4 | Full and half grids with the same per-row arithmetic |
| General BF16 matrix-vector product | Eight and four warps per block |
| General FP8 and NVFP4 products with BF16 input | Warp count, staging, row tiles or cache policy, according to the shape |

The table applies to individual projections, including eligible GGUF fused SiLU products.
Grouped experts, row gathers, specialized kernels and wide prompts do not use these trials.
A model can use several of the listed products, or none. The startup checks remain in effect.

The worker uses a single GPU with a stable probe, a configured power limit and a temperature reading.
Suspend mode, several ranks, a shared device in this process or battery operation can prevent trials.
Other processes can still affect the results. On Blackwell, the worker measures only direct
launches. Even an unsuccessful graph trial slowed later model replays in tests. Blackwell
keeps the startup schedules for captured operations.

The worker starts only if at least 1 GiB remains free after model loading. It reserves
4.5 MiB of device workspace and 2.5 MiB of pinned RAM, plus CUDA resources for at most
two trial graphs. Its separate weight buffer takes at most 1/32 of free memory or 192 MiB,
whichever is smaller. It also limits the buffer to the payload of 0.25 ms of measured
device copies and rounds down to whole MiB.
If it cannot start, products keep their existing routes. No additional model weights
or user data enter the trial buffers.

1. The Engine counts actual calls, including launches of captured graphs. Capture alone does
   not count. The trace omits conditional child graphs because the host cannot observe the branch.
   Each graph records at most 32 distinct shapes. The Engine tracks up to 64.
2. The worker waits for 1.5 seconds of inactivity after the scheduler parks. Cache preparation
   can extend this interval. A new request interrupts the trial at the next operation boundary.
   The worker retains complete comparison blocks in RAM and waits for another idle interval.
3. At least four calls with the same shape qualify a product for a trial. The worker gives
   priority to frequent, large products. It tests individual matrices and fused SiLU products
   with up to eight columns. The row count, inner dimension and output stride cannot exceed
   40,960. The full weights must fit in the buffer. The worker never times a smaller matrix.
4. The worker compares both schedules on synthetic data. It requires identical output bytes.
   Seven blocks alternate the launch order. The median gain must reach 5% with low dispersion.
   At least six blocks must reach 2%. A second comparison must reach a median gain of 10%. It includes
   input quantization for GGUF and repeats the whole product for native weights.
   This test measures the product and its preparation. It cannot guarantee a faster model.
5. The worker saves a winner in the local profile. The key includes dimensions, width, output
   type, stride, fusion and graph or eager execution. A later eager launch or a new capture
   can use the result. Existing graphs keep their original schedules. To bypass the learned
   choices, restart with `startup`. Set `NINFER_PROFILE_DETAIL=1` for per-trial logs.

On a GTX 1070, 40 short requests with pauses of 1.5 to 3 s took the same time with `auto` and `startup`: a median
first token of 156 to 157 ms and a median answer of 549 to 553 ms in each of two runs a mode (Qwen3.5 4B UD-Q4_K_XL,
no drafts, December 31, 2026). The worker compared four products in 8 ms of GPU samples and kept all four schedules.

Trials stop after 12 attempts, 48 interruptions, 2,048 submitted units or 50 ms of timed GPU
samples. A sample longer than 0.5 ms also stops trials. These limits exclude host time.
A sustained change in active clocks or the power limit clears the worker's choices for
future launches and captures. Graphs already in use keep their schedules until recapture.
Within the remaining budget it can measure again. Those results stay in memory until restart.

Idle mode never submits a report. [Optional reports](#optional-calibration-reports)
use measurements from a one-time calibration.

## Stale and outdated profiles

Schema 3 of `ninfer.device-route-profiles` stores a built-in table as shared `templates` and
per-device overrides. A null override removes an inherited key. An empty schedule records a
measured win for the compiled route. A missing key leaves the decision to the next layer.

Each local `calibration` block names a CUDA UUID, driver, runtime, build, date and route catalog.
A local entry requires the same UUID, driver and runtime. Each measured key also stores its own
revision, schedule digest and relevant rates. The revision includes the code tier, image and
toolkit. Library-dependent keys include the cuBLASLt version. The build hashes groups of kernel
sources in `src/calibration/route_sources.cmake`. Keep the group lists current. For changes to
the measurement policy outside those files, update the family revision in
`src/calibration/route_environment.cpp`. The catalog digest records provenance.
The file can hold several entries for one card. A different driver, runtime, power range,
route revision or relevant throughput range gets a separate entry. Returning to a previous
configuration restores its measurements. Another model can add keys to a compatible entry.
At startup the engine checks each key independently across those entries. A shorter sweep
keeps the original rate and power readings for untested widths. Where measurements overlap,
the engine chooses the smallest maximum deviation as a fraction of the tolerances below.
The last write breaks a tie.
Writers lock a sibling `.lock` file while they merge the new keys and replace the cache file.
The operating system releases the lock when the writer closes the file or exits.

A key is stale when its revision changes, a relevant rate differs by more than 25% of the larger
value or the configured power limit differs by more than 12% of the larger limit. Attention includes
the mixed-to-half throughput ratio. Memory capacity, instantaneous temperature, clock samples
and PCIe measurements stay out of kernel keys. Each rank uses its own device's records.

The loader skips an unreadable file or a different schema. Saving a measurement replaces an older
schema. A newer schema remains untouched.

## Calibrating by hand

```bash
ninfer-calibrate --print > my-gpu.json
```

`ninfer-calibrate` measures every route family on the current GPU (`--device N`) and stores the profile
where the engine looks for it (`--out PATH` elsewhere); `--print` writes the stored entry, with its
`calibration` block, to stdout. `--detail` logs every candidate's time, `--only PREFIX` limits the
run to route keys with that prefix, and `--no-ternary`, `--no-groupwise`, `--no-attention` and
`--no-linear-attention` skip whole families. A limited run replaces only the keys it measured: the
other keys retain their stamps. `--print` shows the updated entry for this environment. Close other GPU work first: the measurement assumes an idle device.

The utility uses the inference dispatch with synthetic weights and caches of the model shapes.
It normally flushes L2 before each sample. Reuse tests run the same product immediately before the sample.
The utility checks candidate outputs against the reference. Some products require identical bits.
Others allow a maximum difference of 5% of the largest absolute reference value.

The offline utility makes a separate decision at each width.

1. Measure the reference and each valid candidate. Each block contains 11 samples by default
   (`--repeat`). Discard the lowest and highest fifth, rounded down, and average the remaining times.
   For fewer than five samples, use the median.
2. Keep candidates that beat half the configured margin and take at most 2% longer than the fastest
   eligible candidate. The default margin is 3% (`--margin 0.03`).
3. Measure the reference and the remaining candidates again. Repeat in reverse order.
   Triple the samples per block for both passes if several candidates remain.
   Do the same for one candidate when its initial gain exceeds the margin by at most two percentage points.
4. Compare the sum of the product times for the key. Each confirmation pass and the two
   passes combined must beat the reference by more than the full margin. A slowdown above 3%
   on any one product disqualifies the candidate in the initial check or either pass.
5. Keep the reference if no candidate qualifies. Otherwise, use the fastest confirmed candidate.
   To check for ties between candidates, divide each time by the reference time in the same pass.
   A tie requires overlapping ranges of these ratios and combined times within 1% of the fastest.
   Resolve ties in catalog order. A consistent lead can therefore win even below 1% between two candidates.

The initial times in the log can differ from the confirmation times. Close decisions can still change
between runs. The limited startup check keeps its median, single candidate and time budget.
Idle profiling uses its own comparisons. A new revision separates measurements that used
the effective power limit from measurements that use the configured limit.
The engine can reuse a local `sweep2` entry if the configured limit is available and agrees
with the stored limit within 12%. The other revision and rate checks still apply.
The engine also accepts compatible `sweep3` records from the earlier comparison against
compiled routes. Run a fresh calibration to replace those decisions with the current comparisons.

### GPU warmup and stability

Both `ninfer-calibrate` and `--device-profile calibrate` apply the same checks to each GPU.
The utility alternates scalar products, supported tensor products and local memory copies before it times any candidate.
It measures rates after each 100 ms of load. It normally applies at least two seconds of load.
A busy GPU with clock readings can qualify earlier. The GPU must still pass the stability checks.

The monitor compares three sets of rates over eleven samples.
The medians must agree within 5%. The SM and memory clocks must each stay within 3% when available.
The monitor can use rates alone without NVML. It allows up to ten seconds to start warmup samples.
It never sets clocks or power limits. A stable card can run below its advertised boost clock.

Each attention format has its own measurement group. After each group, the monitor checks three samples under load. It compares all supported rates with the warm reference.
The monitor warns if the GPU reports thermal slowdown. It accepts a stable group if each rate
is within 15% of the reference and the configured limit is within 12%. A thermal event or
a lower clock alone does not force a repeat. If rates or the configured limit fail the checks,
the monitor warms the GPU again. If it recovers, the utility repeats only the affected group once.
If the second check fails, the utility keeps the previous profile and sends no report.

For a manual sweep, the engine saves each verified group in a local file next to the profile
with the suffix `.partial-<number>`. A later run can resume after warmup if the device, build,
CUDA versions, configured limit, route catalog and options match. The engine also checks the
key revisions and rates. A rate change over 15% prevents reuse. The engine removes the
progress file after it saves the profile. A separate tensor-parallel rank check does not use this file.

The interactive report includes only new measurements. It omits groups from the progress file.
Use `--report` or `--print-report` to measure all requested groups again in one run.

Use `--detail` for individual samples and `--quiet` to suppress progress.
Set `NINFER_PROFILE_DETAIL=1` for detailed samples during server calibration.
The optional report excludes individual samples, clock readings and temperatures.
Automatic startup and idle trials do not run the full warmup.

### Optional calibration reports

The engine, server and automatic startup checks never submit a report.
You can submit a single run from `ninfer-calibrate` or
[review it in the desktop launcher](https://iamwavecut.github.io/ninfer-all/docs/desktop.html#review-a-calibration-report).

- Use `ninfer-calibrate --report` to send this run after the local save. A configuration file cannot enable submission.
- Use `ninfer-calibrate --no-report` to skip both the question and the upload. A configuration file can set `report = false`.
- Use `ninfer-calibrate --print-report` to write the report JSON to standard output after the local save.
  This skips the prompt and the upload. You can combine it with `--no-report`. The utility rejects
  `--print-report` with `--report` or `--print`.
- Without these options, the utility describes the report and asks once at the end if both input and stderr are terminals.
  Only `y` or `yes` confirms. Enter, EOF and redirected input or stderr leave the profile local.
  The utility never remembers consent.

The developer can review the measurements for inclusion in built-in profiles. **No personal data or local files are in the report.**
It excludes the GPU UUID, user and computer names, paths, prompts, models, configuration files and previous cache entries.
The separate local `--print` output includes a UUID. Do not publish it as a contribution.

The report includes only these fields.

- GPU model and compute capability, SM count, total VRAM, bus width and configured power limit.
- GPU compute rates, local memory copy rate and probe spread.
- Stability window and check counts, maximum rate drift and the rate dependencies of each key.
- CUDA driver and runtime versions, NInfer-all release and build ID. Custom labels outside the release and commit formats become generic labels.
- Full or partial run, repeat count, margin, route catalog digest, measured keys, width bands, schedules and revisions.
- Confirmation statistics for keys that had a candidate in a paired comparison. These include the
  number of comparisons, rejections and disagreements between passes, the minimum gain and the
  maximum difference between passes.

Each finalist contributes one pair of comparisons. The detail log shows the combined gain
and the difference between the two gains in basis points (100 basis points equal one percentage point).
A split means that only one pass qualified. A split disqualifies the candidate.
Several candidates can qualify at the same width. The statistics include rejected candidates.
An absent key has no paired comparison. The report includes retained choices for measured
widths so that reviews can count them. Only confirmed overrides enter the local profile.

After confirmation, the utility or launcher sends the report digest to
`POST /v1/ninfer/profiles/challenge` over HTTPS at `ninfer-all.selit.ski`.
The receiver signs a short-lived ticket for the digest. The upload uses `POST /v1/ninfer/profiles`.
The service uses the network address in memory for rate limiting. It stores no address with a report.
Repeated identical submissions have one stored copy. The ticket does not verify the hardware or the measurements.
Only reviewed data can enter a distribution. The receiver has no public download endpoint.

If the utility cannot prepare or upload a report after the local save, it returns exit status 3.
The local profile remains available. The utility does not queue a retry.

### Tensor-parallel projection tiles

On Blackwell, `ninfer-serve --device-profile calibrate` first measures the full catalog before it
loads the weights. With tensor parallelism, Qwen3.5, the Flash-Next family and Muse Glimmer then
measure FP8 A8 and NVFP4 A4 projections that use runtime shapes. Each rank supplies its own matrix
sizes and activation policies. This second pass needs at least 1536 MiB free on the GPU. It skips widths whose trial
buffers would leave less than 128 MiB free. A linear route override disables this pass.

Each trial uses the exact input size, output size and token count. Both BF16 output and FP32 partial
sums must match the original tile bit for bit. If the weights, activations, output and scratch fit in
L2, the trial also times immediate reuse. The tile must improve the combined time without slowing
any case by more than 3 %. The cache records the L2 size. A change invalidates these measurements.

The default `auto` mode reads these local decisions without running the tile trials. Other widths
keep the wave estimate for the current GPU. To test representative shapes without a model, use
`ninfer-calibrate --only fp8_share` or `ninfer-calibrate --only nvfp4_share`.

## What is calibrated

| route key | chooses | measured on |
|---|---|---|
| `fp8_share/NxK/T`, `nvfp4_share/NxK/T` | Linear tiles for an unregistered shape on Blackwell | Exact widths up to the prompt chunk size. The standalone tool tests 4352×5120 and 5120×8704, and with `nvfp4_share` Muse Glimmer's 39936×6656 and 6656×19968. NVFP4 calls of up to 16 tokens share the key of 16. Of its tiles `16x32`, 16 tokens by 32 rows, runs only where a card measured it faster. |
| `t2_i8_route` | small-T kernel or prefill GEMM per width, ternary (Bonsai) projections | the GDN layer's projections at widths 16 to 192 |
| `t2_i8_small/<N>x<K>` | row and column tile of the ternary small-T kernel; past 32 columns a single launch of 40, 48, 56 or 64 columns (`r32c40`, `r32c48`, `r32c56`, `r32c64`, `r32c64w1`, `r16c64w1`) instead of the compiled launches of 32 columns and the rest | every ternary projection shape, widths 1 to 32, 40, 48, 56 and 64 |
| `q4_q5_attn_input/...`, `q4_q5_gdn_input/...`, `q5_linear_add/...`, `q4_linear_swiglu/...` | fused groupwise (Qwen3.6/3.8) projection schedules | the model shapes, widths 1 to 64 |
| `attn_i8_small/h24/<kv>/w<W>` | warps, CTAs per SM, key block, split QK (`q`) and early fetch (`e`) of the INT8-family small-T attention; for `int8` also `8x2x32p`, the pipelined kernel that keeps V codes INT8 in shared memory and streams the next 32-key tile through two stages | query widths 1 to 8, KV windows 8K, 64K and 262K, for `int8`, `rk8v4`, `rk4v4`, `rk4v4-e8`, `rk2v4-e8`; 16 query heads over 2 KV heads (Qwen3.6-35B-A3B) run the compiled rule: the RTX 3090's tiers for the nearest query row counts changed a verification round of three MTP drafts by +0.4 % after a short prompt and -1.2 % after 45,000 tokens |
| `attn_pv_f16/prompt`, `attn_pv_f16/decode` | FP16 accumulation of the probability-times-value product per key tile | a 1024-token prompt chunk at 32K and a decode step at 131K |
| `attn_pack_gqa` | the standard INT8 prompt kernel with each KV head's query heads packed into its tiles (PackGQA) | a 1024-token prompt chunk at 32K and 131K |
| `attn_prompt_fast` | the fast prompt-attention kernel (rows kept in registers, FP16 PV per tile) | a wave-aligned prompt chunk at 32K and 131K |
| `attn_prompt_split` | whether the fast prompt kernels (the INT8 family and the row-scaled FP8 cache) may split a launch's keys over several CTAs per row block and merge their partial rows (`off`), for calls of more than 64 columns whose row blocks alone would leave SMs idle; the split count comes from a cost model over the SM count | a 256-token continuation at 32K and 131K and a wave-aligned chunk at 131K, where the fast kernel serves prompts |
| `attn_parallel_tiles` | single-row chunked small-T attention over an INT8-family cache as parallel query tiles (one batched append, one split-KV launch over every tile, one reduce) instead of serial fused chunks; widths without an exact 2-8 column tile divisor stay serial; `NINFER_ATTN_PARALLEL_TILES=0\|1` overrides | 16 and 32 verify columns at 32K and 131K |
| `q4_linear_add/5120x<k>` | the small-T Q4 residual projections (`small_t_c8`, `small_t_c16`, `small_t_c32`) for the attention or GDN output (k = 6144) and the MLP down (k = 17408) of a Q4-output artifact | widths 1 to 32 |
| `gguf_shared_middle/q8_0/2048` | `prepared` quantizes a 512-wide shared expert's BF16 SwiGLU output for its Q8_0 down rows | two to eight columns on RTX 3090 and 4090, measured with [Qwen4-35B-A3B DFlash2](https://iamwavecut.github.io/ninfer-all/docs/qwen4-drafting.html#dflash2-drafting) |
| `gguf_vector/ptq1_0` | dense PTQ1_0 products on cards with tensor cores of `sm_80` or newer. `staged` selects the single-column shared-memory kernel and the staged tensor-core schedules for 2–20 columns | each width on the 17,408x5,120 and 5,120x17,408 projections together and on the fused gate and up projection, judged by their sum; both must match the BF16 output exactly |
| `gguf_vector/q4_0`, `gguf_vector/q4_1`, `gguf_vector/q5_0`, `gguf_vector/q5_1` | Single plain and fused `[gate; up]` `Q4_0`, `Q4_1`, `Q5_0` and `Q5_1` projections with 1–8 columns below `sm_90`. `w1` uses one warp per block; missing or empty bands keep four warps. Devices with `sm_90` or higher skip these keys even in compatibility builds. | Calibration measures the 17,408×5,120 and 5,120×17,408 plain projections together and the 34,816×5,120 fused SwiGLU projection, judged by their sum. |
| `gguf_vector/q8_0` | Single unfused Q8_0 projections with 1–8 columns below `sm_90`. `w1` uses one warp per block. `aligned_w1` also uses aligned word loads when the weight address and row stride are multiples of two bytes. Shape-specific schedules take precedence. Missing or empty bands keep four warps. Devices with `sm_90` or higher skip this key even in compatibility builds. | Calibration times 1792×5120, 4608×5120, 5120×8192, 14336×5120, 12288×2048 and 129280×4096 together. A candidate must beat the configured margin (default 3%), match FP32 bits and pass the per-shape slowdown check. |
| `gguf_vector_fused/q8_0` | Single fused `[gate; up]` Q8_0 SwiGLU/GeGLU projections with 1–8 columns below `sm_90`. `w1` uses one warp per block; `aligned_w1` also uses aligned word loads when the weight address and row stride are multiples of two bytes. Missing or empty bands keep four warps. Devices with `sm_90` or higher skip this key even in compatibility builds. | Calibration times 6144×2048, 11008×4096, 14336×5120 and 17408×5120 fused SwiGLU projections together. A candidate must beat the configured margin (default 3%), match BF16 output bits and pass the per-shape slowdown check. The RTX 3060 (170 W) uses `aligned_w1` at 1–5 columns and `w1` at 6–8. |
| `gguf_vector/q4_k`, `gguf_vector/q6_k` | scalar or cooperative vector loads in the public GGUF Linear Op and SwiGLU, measured on both 17,408x5,120 and 5,120x17,408 plain projections and the 34,816x5,120 gate/up projection | widths 1 to 8, the plain pair and the fused form judged by their sum. The RTX 3090 entry takes cooperative Q4_K loads at width 1, which whole-model decode prefers: both forms gain 2 to 3 % there, less than calibration asks for |
| `gguf_vector/q5_k` | scalar or cooperative vector loads (8-lane `qh` and pair `ql` warp-shuffle sharing) in GGUF `Q5_K` Linear and fused SwiGLU projections, measured on 17,408×5,120 and 5,120×17,408 plain projections and the 34,816×5,120 gate/up projection | widths 1 to 8, the plain pair and the fused form judged by their sum. On the RTX 3090 (420 W) the two plain projections together take 172 and 162 µs at two columns, 260 and 164 at five and 348 and 186 at eight, without and with it |
| `gguf_projection/<format>/<rows>x<k>` | `static_k` specializes the row width. For Q8_0, `aligned_r2` and `aligned_r4` read packed weight bytes in groups of two or four output rows per warp. All three use the vector projection's integer products, scales and reduction order. | Three to eight columns of the Q5_K 12,288 × 2,048 projection and of eight Q8_0 target and DFlash2 projections. |
| `gguf_matrix/<format>` for `q4_0`, `q4_1`, `q5_0`, `q5_1`, `q8_0`, `iq4_nl`, `q4_k`, `q5_k`, `q2_0`, `iq4_xs`, `nvfp4`, `ptq1_0` | `async`: the format's integer matrix kernel staging both tiles through `cp.async` at each column tile (16, 32, 64 and 128 columns) (three barriers an iteration instead of four) against the compiled loop, over the 17,408x5,120 and 5,120x17,408 projections in BF16. The formats whose 256-value step is a whole number of 16-byte words copy 16 bytes at a time, Q2_0, IQ4_XS and PTQ1_0 8 bytes; rows whose bytes or start are multiples of 4 bytes only (the 704- and 2,112-wide rows of the 32-value formats) copy 4 bytes. Listed on sm_80, 86, 89 and 120a builds; taken only where the row count is a whole number of 128-row tiles, the row bytes and the weight pointer are multiples of 4 bytes and the shared memory fits (Q4_K takes 92.5 KiB at 128 columns; Q8_0 fits an RTX 3090's 99 KiB only at 64 columns and narrower). The values are those of the compiled loop | widths 9 to 4,096 (9, 16, 17, 32, 33, 64, 65, 128, 129, 256, 512, 768, 1,024, 1,280, 1,536, 2,048, 3,072, 4,096); an override requires a win above the margin in both passes. Past the last band the compiled route runs. Every measured card takes `async` at some width for every format but Q8_0 and IQ4_XS, which keep the compiled loop on most cards; the [built-in table](https://github.com/iamwavecut/ninfer-all/blob/master/src/runtime/engine/device_profiles.json) names each card's widths. The matrix kernel takes dense PTQ1_0 products past 20 columns on these cards |
| `gguf_moe_matrix/<format>` for the same formats and `iq1_m` | the same staging in the routed MoE matrix kernel, over 64 experts of 640x2,560 rows at 8 to 1,024 pairs per expert (8, 16, 17, 32, 33, 48, 64, 65, 128, 256, 512, 1,024; the pairs divided by the expert count set the tile: the narrowest of 16, 32, 64 and 128 columns that holds one and a half times as many; in the compiled loop on Ampere and Ada cards, for every format but Q2_K, and with FP4 activations, 32 columns up to 64 pairs and 128 above). Q8_0's staging buffers fit 64 columns at most, so its band at 64 pairs decides for more pairs too; IQ1_M, which has no dense matrix kernel, copies 8 bytes at a time. Taken only for banks whose expert pointers are 16-byte aligned (`MoeTable::aligned16`, which Gemma 4, Flint, Qwen3.8-Flash-Next and Edge0 set for their device banks and for the banks, slots and slot pools that bring host or disk experts to the device, and DeepSeek-V4.1 for the banks and slots that bring its host or disk experts); the row stride sets the copy as in the dense kernel | pairs per expert, 8 to 1,024. Every measured card takes `async` for every format, and at every pair count but for Q8_0, IQ1_M and NVFP4 on some cards |
| `gguf_moe_vector/q4_k/<product>`, `gguf_moe_vector/q6_k/<product>`, `gguf_moe_up/q4_k`, `gguf_moe_up/q6_k` | scalar or cooperative loads of a product over routed experts, `up`, `fused` or `down` as in `gguf_moe_columns` below, at the columns a pass that the product runs; `gguf_moe_up` for the up launch of the grouped decode kernels. Rows of fewer than 1,024 values have no loads to share and keep the scalar ones | `up` and `fused` at 640x2,560 rows and `down` at 1,536x1,536, in calls of 1, 2, 4 and 8 tokens routed as for `gguf_moe_columns`; `gguf_moe_up` with three experts and reordered slots at 640x2,560 rows and chunks 1, 2 and 4 |
| `gguf_grouped_columns/q5_k` | `four` and `eight` reuse a decoded Q5_K slice across four or eight columns of a dense group, with four rows per warp. DeepSeek-V4.1 uses this for its grouped attention output projection. A single token, a missing or empty schedule, or a shape outside the kernel's domain (packed Q5_K rows, full tiles of 4 rows for `four` or 16 for `eight`, 32-bit offsets) keeps the original routed vector product with all of a group's columns a pass. Sparse MoE never reads this key. | Each width from 2 to 8 tokens, all tokens in every one of eight groups of 1,024 rows by 4,096 values. Each sample cycles four times over six distinct weight sets after the L2 flush. The FP32 outputs must match the fallback bit for bit. |
| `gguf_moe_columns/<format>/spread/<product>`, `gguf_moe_columns/<format>/whole/<product>` for `q8_0`, `q4_0`, `q5_0`, `q1_0`, `q4_1`, `q5_1`, `q2_0`, `q2_k`, `q3_k`, `q4_k`, `q5_k`, `q6_k`, `iq2_xxs`, `iq2_xs`, `iq2_s`, `iq3_xxs`, `iq3_s`, `iq1_s`, `iq1_m`, `iq4_nl`, `iq4_xs`, `mxfp4`, `nvfp4`, `tq2_t`, `tqk6`, `tqk7`, `tqp5`, `tqp6`, `tqp7`, `t3_2` | `one`: in a decode or verification call of 2, 4 or 8 tokens a product over routed experts runs the call's tokens one column a pass instead of all of them at once, which computes the same bits. `spread` keys serve rows whose K leaves 32-value slices past whole warps (Inkling 2's 2,304 and 1,280; Q2_K and IQ2_XS have no such form), `whole` keys the others. Each product is a launch of its own and has a route of its own: `up` leaves every pair's rows (the [gate; up] matrices of DeepSeek-V4.1, Inkling 2 and Hy4-Flash, or gate and up apart), `fused` is a SwiGLU or GeGLU pair (Gemma 4's mixed-format GGUFs) or the up launch of a pair of two formats, and `down` sums the rows into the tokens' outputs. A call's rows of `up` and `down` spread [evenly over the card](https://iamwavecut.github.io/ninfer-all/docs/gguf.html#products) in most formats, while `fused` keeps a block per expert. The routes serve calls of up to eight tokens in which a token takes fewer experts than the model, or with `--tensor-parallel` the card, has; a wider call keeps the columns its layer asks for. A shared expert or a group that every token runs always takes its tokens together, for one column a pass reads its rows once a token. The grouped decode kernels, which serve most such calls of Flint, the Qwen MoE models and Gemma 4's Q4_0 experts, never read these keys | 48 experts, every token routing 8 and a call of 8 tokens routing 32 of them once and 16 twice, at 2,304x1,280 (`spread`; `t3_2`, whose blocks hold 512 values, at 2,560x512) and 2,048x1,024 (`whole`), chunks 2, 4 and 8. Calls of one or two tokens are timed six tokens at a time, and the outputs must match bit for bit. `ninfer-calibrate --only gguf_moe_` measures the loads before the columns, as a full calibration does. The built-in entries whose `origin` names full calibrations with CUDA 13.4 of December 24, 2026 hold bands measured for each product; in the others each product takes the band of the one key that all three shared |
| `moe_dense_rows/bf16`, `moe_dense_rows/mxfp8` | the routed experts over BF16 or MXFP8 rows (Inkling 2's UD-Q8_K_XL banks) on CUDA cores (`simt`) or tensor cores (`mma`: BF16 m16n8k16 products, each 32 columns' sum taken alone, MXFP8 codes entering as their values times 2^-8). Listed on sm_80, 86, 89 and 120a builds; where no band reaches a call's width, calls of 1,024 pairs or more take `mma` | an Inkling 2 layer's [gate; up] (2,304x2,304) and down (2,304x1,152) products over 128 experts, eight per token, at 64 to 16,384 pairs a call (64, 128, 256, 512, 1,024, 2,048, 4,096, 16,384). Bands differ from that rule on Ada and most Blackwell cards, which take `simt` at 1,024 pairs (some Ada cards also at 2,048), and on sm_80 and some sm_86 cards, which take `mma` at 512 pairs or fewer |
| `moe_tcq_rows` | [Neutrino-2](https://iamwavecut.github.io/ninfer-all/docs/neutrino2.html)'s routed experts over trellis rows: `simt` holds the inputs of one pair of an expert at a time and decodes four rows for it, `octets` decodes 16 rows a warp once for up to eight pairs and multiplies them on tensor cores, and `mma` multiplies 64 pairs a block on tensor cores with the rows decoded once. The routes give the same bits. Where no band reaches a call's width, calls of 24 pairs or more take `octets` and those of 2,048 or more (1,024 on Turing) `mma`; cards without tensor cores take `simt` | a layer's [gate; up] (2,304x2,304) and down (2,304x1,152) products over 128 experts of mixed widths, eight per token, with the rotation of their inputs, at 8 to 16,384 pairs a call. Calls of up to 64 pairs repeat experts from token to token as a text's drafts do |
| `moe_stq_rows` | Hy4-Flash's routed experts over [STQ rows](https://iamwavecut.github.io/ninfer-all/docs/hy4-flash.html#stq-experts): `simt` multiplies four pairs of an expert at a time and decodes its rows for each four, `mma` 64 pairs a block on tensor cores, and `wide`, the choice of cards before sm_75, 64 pairs a block on CUDA cores with the rows decoded once. The routes give the same bits. Where no band reaches a call's width, calls of 1,024 pairs or more take `mma`, and on cards without tensor cores calls of 2,048 or more `wide` | a layer's [gate; up] (3,072x1,536) and down (1,536x1,536) products at 2 bits over 512 experts, sixteen per token, with the rotation of their inputs, at 16 to 32,768 pairs a call. The RTX 4060 Ti and RTX 4090 take `simt` at 1,024 pairs |
| `hyper_connection/q8_0/<hidden>`, `hyper_connection/bf16/<hidden>` for 2,048, 2,560 and 5,120 | `narrow`: a Qwen4 or Qwen3.8-Flash-Next hyper-connection read of up to eight tokens with one matrix format runs the three launches older cards run instead of the pair of thread-block cluster launches. Listed on sm_80, 86, 89 and 120a builds; only sm_90 and newer cards have the pair, so calibration measures these keys on them alone. The two schedules sum in different orders. For Qwen4 and Flash-Next, target decode and verification calls of up to eight columns use the schedule at width one, including each group in exact wide lookup verification. Prompt and draft calls use the measured width | the fused write and read at widths 1 to 8, replayed from a CUDA Graph with the Engine's early kernel starts: with the weights in the L2 cache, as the weight read-ahead leaves them, and from DRAM; `narrow` must win both. With Q8_0 matrices the cards of up to 110 SMs take it at more widths than the RTX 5090 and RTX PRO 6000, which take it for one token at hidden 2,560; with BF16 matrices nearly every card keeps the pair. Qwen4-35B-A3B GSQ-RCO IQ3_S with host experts on an RTX 5070 (PCIe 3.0, a Xeon W-2133), one prompt with the same text: 128.2 tok/s without drafts with the pair and 131.0 with the calibrated bands (means of two servers), MTP 243.9 and 247.9, DFlash2 260.5 and 261.3 |
| `moe_route/bf16/2048`, `moe_route/bf16/2560` | `two_columns` divides the BF16 router logits across two-token tiles. The last block selects the experts after all tiles finish. | Three to eight tokens with 256 or 512 experts. Calibration checks expert IDs, weights and shared gates bit for bit. |
| `q6_head/248320x2048` | native Q6 vocabulary head, per-row GEMV at widths 1–2 and small-T MMA at widths 1–8 | widths 1 to 8 |
| `q6_head/248320x5120` | the Q6 vocabulary head's per-row GEMV (`gemv`, widths 1 and 2) or small-T MMA (`small_t`, widths up to 32) | widths 1 to 32 |
| `q8_ksplit/<rows>x<k>` | the four-K-warp form (`kw4`: at most 128 registers a thread, four CTAs an SM) of the 8-column tile of the Q8 G32 K-split contraction, which MTP heads, DFlash2 drafters and Q8 heads run, instead of the route's own schedule | the eleven contraction shapes of those layers, widths 1 to 8 |
| `unified/q4_q5_attn_input`, `unified/q4_q5_gdn_input`, `unified/q4_linear_swiglu`, `unified/q4_linear_add`, `unified/q5_linear_add/5120x<k>` | upstream's routes for the fused groupwise projections over the unified Linear templates (`unified`) instead of this line's own | the model shapes, widths 1 to 64 (the small-T launches only where those are all the switch covers) |
| `unified/q8_attn_input`, `unified/q8_gdn_input`, `unified/q8_linear_pair`, `unified/q8_linear_swiglu`, `unified/q8_linear_add` | the same switch for the fused Q8 projections of Qwen3.6-35B-A3B, its MTP block and the DFlash2 drafters. A width takes the unified routes where the shapes a key steers run at least 3 % faster together and none more than 3 % slower | every shape of the five operations, widths 1 to 128; the built-in RTX 3090, 4090 and 5090 bands come from the Op benchmarks, to width 1024 |
| `nvfp4_general_round/<rows>x<k>` | `b3`: three blocks an SM in place of two for the W4A16 products of a round of Muse Glimmer's drafts | 9 to 16 columns of its projections and head; exact FP32 bits |
| `nvfp4_general_mid/<rows>x<k>` | NVFP4 products whose geometry has no route table: Muse Glimmer's projections and head, and a tensor-parallel rank's share. `c24`, `c32`, `c40`, `c48`, `c56` and `c64` stage two 16-row tiles a block over that many columns | 17 to 64 columns of seven shapes; any other geometry takes the entry of the nearest one. Calibration requires the reference route's FP32 bits |
| `nvfp4_general_prefill/<rows>x<k>` | `packed`: the same products past 128 columns with one activation stage and three blocks an SM | 256 to 4,096 columns of the same shapes without the head; exact FP32 bits |
| `nvfp4_cublas/<rows>x<k>` | `bf16`: W4A16 products past 128 columns through cuBLAS. BF16 holds a code times its scale exactly, so slabs of up to 128 MiB of the matrix's rows are widened to BF16 for every call and multiplied with FP32 sums, which cuBLAS adds in an order of its own ([details](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#nvfp4-prompts-through-cublas)) | 256 to 4,096 columns of the four matrix shapes of Muse Glimmer's blocks, against the kernel that `nvfp4_general_prefill` chose; every other shape keeps NInfer's kernels. Calibration compares the values with that kernel's |
| `nvfp4_cublas_int8/<rows>x<k>` | with `--fast-prefill` or `--prefill-cublas`, whether a prompt pass of so many rows multiplies a matrix of Muse Glimmer's blocks as int8 through cuBLAS (`on`, `off`). Passes of more than 128 rows take it but for the widths that a band turns `off`; no band sends a narrower pass to it ([details](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#fast-prefill)) | 136 to 1,024 rows of the four matrix shapes of the blocks, on cards from Turing to Ada, against the exact product that the keys above chose |
| `fractional_q4/vector` | Muse Glimmer's packed INT4 products of one token, and of any count on cards before sm_80: `r2`, `r4` and `r8` give a warp that many output rows, which share its activation reads | one token (1, 8 and 16 before sm_80) at 39,936x6,656; exact FP32 bits |
| `fractional_q4/matrix` | `prefetch4`: the same products at 2 to 16 tokens in the `fractional_q4_g256_mma` packing read four k-steps of codes ahead instead of eight | 4 to 16 tokens at the same shape; exact FP32 bits |
| `muse_paired_rows/int8` | `single`: verification rows of one Muse Glimmer sequence read their common INT8 keys and values one by one instead of in pairs, which every card does by default from 16,384 positions on ([details](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#paired-int8-verification)) | end to end at 8 and 16 rows; `ninfer-calibrate` does not measure it |
| `mistral5_fast_prefill/dense` | `bf16`: the text matrices of Mistral 5 keep BF16 under `--fast-prefill` | end to end on the RTX A6000; `ninfer-calibrate` does not measure it |
| `unified/nvfp4_attn_input`, `unified/nvfp4_gdn_input`, `unified/nvfp4_linear_add`, `unified/nvfp4_linear_swiglu` | the switch of the NVFP4 fused projections onto the unified Linear templates (`unified`) instead of this line's own chain. Under the A16 policies both chains are registered at every width a fused launch serves, so a key names a chain rather than a width | the model shapes, widths 1 to 1024. The two chains share the T = 1 decode kernel and, above the own small-T ceiling (32 columns; 16 for SwiGLU), the same wide fused A16 MMA, so what the key really decides is the small-T band: this line's own small-T kernels against the unified SIMT and sliced-K ladder |
| `nvfp4_int8/attn_input`, `nvfp4_int8/gdn_input`, `nvfp4_int8/linear_add`, `nvfp4_int8/linear_swiglu` | the same switch for the NVFP4 fused projections under `--nvfp4-w4a8-int`, where the activation is quantised to s8 and the stored E2M1 codes feed the s8 tensor cores. The band chooses the wide mainloop -- this line's own MMQ against the unified grouped ladder -- while the narrow band runs the matching row-form kernel under either answer: MMVQ up to 8 columns where the band answers `legacy`, the unified narrow kernel at the call's exact width up to 16 where it answers `unified`. Kept apart from the `unified/nvfp4_*` keys above so calibrating one family never overwrites the other | the model shapes, widths 1 to 1024 at all four keys: this family pads its token tile instead of stopping at a small-T ceiling, so the SwiGLU key covers the whole sweep too |
| `unified/q4_linear_topk`, `unified/q8_linear_topk`, `unified/q8_dynamic_grouped_conv`, `unified/fp8_*`, `unified/bf16_*`, `unified/context_kv_materialize` | the same switch for the Q4 top-k head, the Q8 top-k head, grouped convolution and context-KV materialization, the FP8 fused projections (attention and GDN inputs with their conv forms, LinearAdd, SwiGLU, the FP8 top-k), and the BF16 attention input and LinearAdd | not calibrated: the built-in RTX 3090, 4090 and 5090 profiles carry the widths where each Op's benchmark ran faster on the unified routes over two rounds per table (at least 3 % over the geometric mean, no case more than 3 % slower), and keep them under a calibrated file entry; elsewhere a hand-edited profile entry or `NINFER_LINEAR_ROUTES` sets them. Those benchmarks ran to width 1024: a wider FP8 call with A16 activations (every FP8 call of a build other than `120a`, which alone carries the FP8 A8 routes) takes the unified LinearAdd and SwiGLU, and the unified pure Linear, where no profile band reaches its width, because the legacy A16 routes run it in 4-token passes that each read the whole weight |
| `w4_cublas/<op>`, `w4_cublas/<op>/a8` | with `--prefill-cublas`, whether a prompt call of each projection (`q4_linear_swiglu`, `linear_add/5120x17408`, `linear_add/5120x6144`, `q4_q5_gdn_input`, `q4_q5_attn_input`) takes the cuBLAS route (`on`, `off`): the plain key at widths the integer A8 mainloop cannot take, `/a8` at the multiples of its 128-column tile. Where no band reaches a width, calls of 512 columns and more take the route; no band sends a call of 128 columns or fewer (a decode or verify round) to it | widths 136 to 1,500, and 256 to 2,048 under `/a8` |
| `gdn_two_stage/h<value heads>` | the two-stage GDN prefill (fused Q/K normalization and control preparation, then one FP32-state recurrence that also writes the output) instead of the WY/state-passing/output pipeline. Up to 32 value heads follow the 32, more follow the 48. Without an entry the two stages take 64 tokens and more; Pascal always runs the pipeline | prompts of 16 to 8192 tokens, 48 and 32 value heads |

`NINFER_SMALLT_PV_F16`, `NINFER_PROMPT_PV_F16`, `NINFER_PROMPT_PACK_GQA`, `NINFER_PROMPT_FAST` and
`NINFER_GDN_TWO_STAGE` (`0` or `1`) override the profile for their route; `NINFER_PROMPT_SPLITS=0`
turns the prompt key splits off and `N` forces N splits wherever a call may split; `NINFER_LINEAR_ROUTES`
(`legacy` or `unified`) takes one table for every Linear shape and every `unified/*` switch. `--fast-prefill-kernel` turns the fast prompt kernel on regardless.

## Dexter INT8 products

Both RTX 3060 profiles set `dexter_int8_product` to `banded` for large products on
[long passes](https://iamwavecut.github.io/ninfer-all/docs/dexter.html#int8-on-the-rtx-3060).
These entries come from timing whole executor steps. The calibrator does not set it.

## Q8_0 vector projections

Dense and MoE models use the same schedule for individual Q8_0 projections. Fused SwiGLU,
grouped products and routed experts use separate kernels. The schedule changes which warp
owns each row. It preserves the order of arithmetic within the row and the output format.

The RTX 3090 profile selects `aligned_w1` for 1–6 columns and `w1` for 7–8, as nearly every sm_86
profile with this key does; the Ada profiles keep four warps up to seven columns. On an RTX 3090 at
350 W (Linux, CUDA 12.8, `sm_86`), the public BF16 Linear Op used synthetic Q8_0 weights and a cold
L2 cache. Each case compared four warps, `w1` and `aligned_w1` in that order and then in reverse,
with 30 timed launches per position. Each time is the mean of the two medians. Negative changes mean
less time.

| Cases | Faster / equal / slower vs. four warps | Median time change | Best | Worst |
| --- | ---: | ---: | ---: | ---: |
| Six calibration shapes, 1–8 columns | 47 / 1 / 0 | −8.05% | −27.36% | 0% |
| Eight [shape-specific projections](#what-is-calibrated), 1–2 columns | 13 / 3 / 0 | −2.31% | −12.50% | 0% |

Across all 64 cases the median change was −6.79%. At 4608×5120 with eight columns the time
fell from 54.272 to 39.424 µs. A fixed `w1` was slower in 11 cases (up to 8.63%) and a fixed
`aligned_w1` in one (4.53%). These figures cover the projection alone.

The probe reuses one packed weight buffer across all six shapes. It needs about 541 MiB of
device memory in addition to the calibration timer and about 537 MiB of temporary host memory.
Use `--device-profile calibrate` to refresh a complete profile. To measure this key alone,
run `ninfer-calibrate --only gguf_vector/q8_0 --out q8.json` with a separate output file
so that a partial run cannot replace a profile from an older catalog.

## Batch composition

A profile picks each width's fastest schedule, and schedules differ in the order in which they sum.
A step that serves four requests runs the projections at width four and splits the attention
differently from a step that serves one, so a request's numbers depend slightly on what shares its
steps, and a greedy answer can change where its two most likely tokens are nearly tied. In a check
on an RTX 5090 (Ternary Bonsai 2, four lanes), one request sent four times at once matched its lone
answer in one copy of four with the built-in profile, and in all four with `--device-profile off`
and `NINFER_PREFILL_ALIGN=0` (the compiled routes and requested chunks) or without the profile's ternary small-T
routes; four different documents at once matched their lone answers in one or two of four with the
profile and in three or four without it. The answers that differ part at such a word and stay
equivalent: four 60,000-token needle documents served at once returned all twelve codes in order,
with and without speculation, on `rk8v4` and `rk4v4`. Where answers should depend on batch
composition as little as possible, run with `--device-profile off` and `NINFER_PREFILL_ALIGN=0`.

## Sizes derived from the device

Some launch sizes follow the device directly and need no profile:

- **Prefill chunk.** `--prefill-chunk` is adjusted to the nearby multiple of 128 whose
  prompt-attention grid leaves the least of its last wave idle on this GPU (see
  `causal_softmax_attention_prompt_aligned_chunk`); `NINFER_PREFILL_ALIGN=0` keeps the requested
  chunk. Of a chunk that the layers take in
  [pieces](https://iamwavecut.github.io/ninfer-all/docs/maintainer/qwen3_5-model.html), the piece is adjusted.
- **Wave counts.** The chunked GDN output kernel and the sparse-MoE prefill size their grids from the
  SM count and the kernel's occupancy, and the small-T attention holds its split count to whole waves
  of the device.

## Projection, sparse attention and expert candidates

For qualification, copy the output of `ninfer-calibrate --out PATH` to a separate diagnostic
file and remove the `calibration` block. Use `NINFER_DIAGNOSTIC_ROUTES` for the experiment.
Compare the candidate with the built-in choice for the same GPU, shape and workload before
adding it to the built-in table. Each rank and pipeline
stage reads the profile of the device executing the Op.

| Key | Band axis and schedules |
| --- | --- |
| `bf16_projection/<output>/<N>x<K>/<stride>` | Token count. A BF16 product accumulates in FP32 and writes `bf16` or `fp32`. For alpha and beta in device memory, use `scaled_bf16` or `scaled_fp32`. The stride is in output elements. See the cuBLASLt schedules below. |
| `bf16_split/<N>x<K>` | Exact token counts above 16. A native BF16 Linear call with a BF16 result can use its caller's workspace for FP32 partial sums. Only built-in profiles supply these plans. |
| `gguf_matrix_tile/<type>/<N>x<K>` | Token count. `16`, `32`, `64` or `128` select the number of columns per MMQ tile. `type` is the GGUF block type ID, for example 8 for Q8_0 and 23 for IQ4_XS. The same geometry drives the fixup query and the launch. |
| `gguf_moe_tile/<type>/<N>x<K>/<active>` | Upper-bound average pairs per expert, rounded up. `active` is the call's upper bound on active experts. The same tile values apply to the routed Q8 activation path. `gguf_moe_tile_fp4` uses the same key suffix for routed FP4 activations on Blackwell. Eligibility depends on the type, row geometry and device. The tile's existing async loader checks also apply. |
| `gguf_latent_reduce/<width>/<groups>/<scaled-or-unscaled>` | Token count. `vec4` loads four adjacent rows before the per-pair fixed-point addition to the selected latent group. |
| `sparse_attention/<format>/<page>/<heads>x<group>/<split-or-simt>` | Token count. `packed` selects FP16-pair decoding in the SIMT path for `int8` or `rk8v4`. `scalar` selects the corresponding FP32-product decode in the same path. Without either, calls of more than eight tokens run on tensor cores where the card's generation is faster there. `page` is 64 for resident pages or 4 for the stream pool. `heads` counts local KV heads and `group` counts query heads per local KV head. `split` applies to up to eight queries. |

The sparse-attention and hyper-connection keys cover the Qwen4 and Flash-Next contracts where the
corresponding Ops exist. Dense attention's existing packed INT8 value route shares the codec.
The GGUF tile keys also apply to other model families where their projections reach MMQ. The
latent reduction key applies to Edge0's GGUF expert banks where the Op materializes the down
products; decode and CPU expert products keep their own routes.

### BF16 projection schedules

The RTX 3090, RTX 5070 and RTX 5090 profiles select cuBLASLt for specific token counts and library
versions. A schedule has the form `lt/version/id/tile/stages/swizzle/custom`. The version is
the integer from `cublasLtGetVersion()`. The other numbers are algorithm configuration
attributes. Separate entries for different versions with a comma. For example, the RTX 3090
profile selects `lt/130201/5/20/7/1/0,lt/130800/5/20/7/1/0` for the FP32 output of a
`3456x1152` projection at 1260 tokens. An empty band keeps the caller's GEMM.

On Ampere, Ada and Blackwell, an eager call checks up to 16 suggestions for a unique matching
algorithm with no workspace or split K. It checks the matrix layouts and requires 16-byte
alignment. The host thread caches up to 128 plans per device. A graph capture can reuse an
existing plan. A missing version, unavailable plan or cold capture uses the caller's GEMM.
Startup compares up to three unique plans. The diagnostic `lt` schedule tests the first suggestion. A different reduction order can change the low bits.

The RTX 5070 also has measured split-K schedules. A suffix such as `/s8` divides the
inner dimension into eight parts. The plan must support 2 to 16 parts and FP32 partial
sums. The lookup checks up to 16 base algorithms and up to 32 suggestions that allow
workspace. The caller budgets the largest selected plan in its token range. The limit
is 32 MiB per plan, plus up to 255 bytes to align a borrowed arena. The largest measured allocation was 9.75 MiB at 512 tokens for
`1664x6656`. A local GEMV choice or exact-width projection measurement takes precedence.
An unavailable plan or insufficient workspace leaves the usual projection path in place.
Calls without an arena can still use a zero-workspace plan. The engine never selects a
reduced-precision reduction to save workspace.

These settings apply where native BF16, dequantized GGUF, hyper-connection, vision, dense
and router projections already use a compatible GEMM. Exact NVFP4 projections use the scaled
keys for each decoded slab. The key uses the slab's row count and the full output stride.
Check both the product and the cost of the first call before adding a schedule. A plan for
a projection that runs once per image can cost more to prepare than it saves.

## Qwen4 serving on the RTX PRO 5000

The 48 GB RTX PRO 5000 Blackwell profile adds 12 measured keys at 300 W. With
Qwen4-35B-A3B Q8_0 and an IQ4_NL n-gram table, the server produced 456.1 → 458.4
output tokens/s at eight slots and 437.1 → 441.1 at sixteen. Both builds used the
one-token hyper-connection schedule for plain decode. The comparison added only the
12 keys. It tests the set as a whole. This model does not use a Q6 head.

Two runs in opposite order on Linux with CUDA 13.4, INT8 KV, greedy decoding without
drafts or prompt reuse, included prompt time. Waves combined 80-token prompts,
partially filled slots, mixed lengths and 480-token prompts. All 376 responses matched
by token ID. Both runs gained overall at each width (+0.35% and +0.67% at eight,
+1.15% and +0.71% at sixteen). Eight of 22 waves slowed down at eight slots and four
of 18 at sixteen, by up to 3.64%. At sixteen slots the longest gap between chunks
grew from 202.5 to 210.2 ms. At one slot, seven prompts per run gave 102.8 tokens/s
in both cases after rounding (−0.03%).

## Plain decode graphs on Qwen4-35B-A3B

The `qwen4_plain_graphs/int8/h2048` key uses the configured sequence count.
With `on`, the engine captures a graph for each fixed group of up to eight slots at startup.
This requires GGUF experts on one device, INT8 KV, CUDA graphs, no loop adapter and no
active MTP or block drafter. A partial batch or a different order of slots runs eagerly.
Capture stops when the device has less than 320 MiB free, or a group has too little context
left during warm-up. No graph is captured in response to a request.

The RTX 4090 profile enables this at 2, 4, 8 and 16 slots. With the UD-IQ4_XS
conversion, BF16 table, 1024-token chunks, 2048 context and no speculation, on Linux
with CUDA 12.9 at 450 W, two runs per schedule, total output tokens divided by the time
from sending the wave to its last token:

| Slots | Prompt + output per client | Eager tok/s | Fixed groups tok/s | CUDA graph memory, MiB |
|---:|---|---:|---:|---:|
| 2 | 80 + 144 | 283.6 | 349.5 | 8 to 18 |
| 4 | 80 + 144 | 406.1 | 472.9 | 8 to 20 |
| 8 | 80 + 144 | 551.0 | 628.8 | 8 to 20 |
| 16 | 60 + 80 | 469.6 | 512.8 | 8 to 34 |

Both schedules use groups of up to eight. Greedy tokens matched. With 16 slots and
mixed inputs of 64 to 1,720 tokens the rate went from 240.9 to 243.8 tok/s. With
eight slots and two or four clients, partial waves lost 0.6 to 0.7% in aggregate.
On one repeated eight-client workload throughput rose 13.6% but the largest interval
between output chunks went from 64 to 132 ms. The two- and four-slot comparisons
ran in reverse order on the second pass. At eight and sixteen slots the initial
profile file was ignored. The table uses the corrected runs of the affected arms.

## Grouped attention on Qwen4-35B-A3B

The `qwen4_sparse_rows/int8/h2048` key uses the configured sequence count.
With `on` and the plain graph profile above, a group of two to eight single-token
rows with resident INT8 KV takes two attention launches per layer. One computes
partial softmaxes. The other merges them. Each row has its own position, KV planes
and list of blocks. Appends and block selection still run per request.

On an RTX 4090 at 450 W with CUDA 12.9.1 on Linux, both builds used the same
UD-IQ4_XS weights, BF16 table on disk, 2048 positions per slot, prompt chunks of
1024 tokens, warmed graphs and no speculation or prefix reuse. Each server ran
full waves of 80+80 and 480+64 tokens, mixed prompts of 64 to 1720 tokens with 64
output tokens, and partial waves of 96+96 where applicable. The order was ABBA.
The rate divides total output tokens by total wave time. All output token IDs
matched. The last two columns give client time to first nonempty fragment in ms.

| Slots | Requests per build | Separate tok/s | Grouped tok/s | Paired rate changes | Median | p99 |
|---|---|---|---|---|---|---|
| 4 | 52 | 348.1 | 363.8 | +3.92%, +5.14% | 124.4 to 115.4 | 848.2 to 823.5 |
| 8 | 156 | 472.0 | 490.5 | +4.67%, +3.17% | 158.4 to 161.6 | 1841.4 to 1806.9 |
| 16 | 220 | 402.5 | 423.2 | +5.26%, +5.02% | 465.4 to 440.3 | 3472.4 to 3240.5 |

The RTX 4090 profile enables grouped attention at 4, 8 and 16 slots. At two slots the
rate fell from 298.5 to 295.1 tok/s over 24 requests per build (+1.91% and −4.03%
in the two pairs). The profile keeps separate launches there.

At the three enabled settings, full 80+80 waves gained in both pairs. At eight
slots a four-request wave lost 0.81%
in one pass and gained 5.73% in the other. The mixed wave lost 1.28% in one and gained
1.73% in the other. Its p99 rose from 1851 to 1882 ms. At four slots with two active
requests, p99 rose from 90 to 102 ms. At 16 slots the longest pause between response
fragments rose from 115 to 164 ms on a mixed wave. Peak device usage sampled after the
waves was within 2 MiB in every pair of workload summaries.

## Qwen4 prompt injection

On the RTX 4090 the built-in profile fuses stack normalization and Q8_0 injection for
384 to 512 columns at hidden size 2048. It reuses the low-rank scratch space. Other widths
keep the compiled route.

On a 450 W RTX 4090 (CUDA 12.9), Qwen4-35B-A3B UD-IQ4_XS, INT8 KV, 512-token chunks,
one request at a time, no drafts or prefix reuse, three code excerpts per length and two
runs per route in reverse order, the mean prompt time fell from 55.22 to 54.71 ms at
384 tokens, 65.02 to 64.23 ms at 512, and 817.63 to 801.33 ms at 8,192. The 1,024 and
4,096 token prompts also improved. All 30 pairs in this range were faster by 0.4 to 2.4%.
At 64 to 256 tokens individual runs took up to 2.4% longer. The four greedy output tokens
matched for every pair. This selects a prompt kernel only.

## Selective KV staging

The manual policy key `kv_stream/selected/int8/h2` uses the number of preceding positions
as its axis. A band of `on` lets a streamed Qwen4 or Flash-Next layer with two INT8 KV heads
stage the 64-position pages its sparse attention reads. The RTX 4090 uses `on` and the RTX 3090 uses
`on128` from 196,608 through 262,144 positions. The latter limits the copy to at most
128 queries. Neither profile needs a hardware modification.

This applies to a partial prompt chunk of 64 to 257 queries with a 512-block budget, outside
the residency pool and without a reusable contiguous stage. A full chunk keeps the contiguous
copy. Tensor parallelism keeps resident KV. For a paired measurement,
`NINFER_KV_SELECTIVE_STAGE=0` forces the contiguous copy and `1` forces the page copy on
eligible partial chunks without consulting the profile, storage or history band.

See the [request measurements](https://iamwavecut.github.io/ninfer-all/docs/flash-memory.html#selective-kv-staging).

## SparseMoe policy keys

SparseMoe, with resident or streamed experts, reads three kinds of optional keys outside automatic
calibration:

- `sparse_moe/prefill/<codec>` (`q4-q5`, `q4-q6`, `q8-q8`, `nvfp4`): a band ending at 1 stores the
  token count from which calls take the prefill route instead of Small-T. Accepted values are 2 to
  47 (13 to 47 for NVFP4); anything else keeps the compiled frontier. The workspace query and the
  launch read the same value.
- `sparse_moe/prefill-tiles/q4-q5` and `/q4-q6`, with T as the axis: `narrow` or `wide` forces the
  prefill tile width; an empty schedule keeps the automatic choice.
- `sparse_moe/prefill-spread/q4` uses a band ending at 1. The value `3` selects three pipeline
  stages for the narrow Q4 gate and up projections when the jobs spread over experts. The value
  `6`, a missing entry or an unrecognized value selects six. Packed jobs and wide tiles keep two
  stages. The setting applies to both Q5 and Q6 down projections.

The 192-bit RTX 3060 profile uses three stages. With 64 experts, seven columns and an intermediate
width of 512, the three-stage kernel took 369 µs on a 170 W RTX 3060 and 215 µs on a 350 W
RTX 3090. The six-stage kernel with the same scale layout took 485 and 185 µs respectively.
These are warm kernel times, with each card running at its default power limit.

Cards before Ampere, which have no BF16 tensor cores, take Small-T for Q8 experts up to T=46. On a
250 W Tesla V100 PCIe its calls of 14 to 46 tokens take 22% to 75% less time than the prefill route's
with every codec. An RTX 3090 keeps Small-T up to T=32 and an RTX 3060 up to T=36
(`sparse_moe/prefill/q8-q8`, 33 and 37). Where the experts of neighbouring tokens overlap as in recorded
routes, their Small-T calls of 20 tokens take 449 and 1,098 µs instead of the prefill route's 605 and
1,555 µs, and the two routes meet at 34 and 38 tokens. With independent experts Small-T takes 21% to
48% less time from T=16 to T=46. These are kernel times at 350 and 170 W.

The RTX 5090 takes the narrow Q4+Q5 tile at T=1024 (the default prompt chunk): whole generation ran
0.5% faster with identical outputs.
`ninfer_sparse_moe_bench --candidate` and `ninfer_sparse_moe_test --candidates-only` compare and
qualify the candidates a profile may name.

### Reviewing contributions

Maintainers can compare the private aggregate with a fresh, single-device calibration.
Use a separate output file for that run. Keep both inputs private.

```bash
python3.11 scripts/review-device-defaults.py review.jsonl calibration.json
```

The tool prints only local schedules with complete matching recommendations.
It checks geometry, CUDA versions, per-key revision, operating point and width coverage.
It omits conflicts and incomplete evidence. It does not update the built-in table.
Check the candidates on the target hardware with representative models before release.
