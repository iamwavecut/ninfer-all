# Troubleshooting

Keep the first error message and your launch command. Check the startup log before changing the model or the driver.

## The program does not start

| Symptom | Next step |
|---|---|
| The archive does not extract | Download all parts of one package. Verify the manifest. Follow the [Linux](https://iamwavecut.github.io/ninfer-all/docs/release-archive-linux.html) or [Windows](https://iamwavecut.github.io/ninfer-all/docs/release-archive-windows.html) instructions. |
| The launcher cannot load a backend | Keep `backends/` and `help/` beside the executable. Check the [architecture list](https://iamwavecut.github.io/ninfer-all/docs/gpus.html#architectures) and your driver. |
| Docker cannot use the GPU | Check the [container prerequisites](https://iamwavecut.github.io/ninfer-all/docs/docker.html) and pass `--gpus all`. Use the CUDA 12.9 image for Pascal or Volta. |
| A model path does not exist | Run the [configuration](https://iamwavecut.github.io/ninfer-all/docs/configuration.html) from the directory that contains `models/`. Check the volume mount inside Docker. |
| The server asks for a table | Download the [matching n-gram or Engram file](https://iamwavecut.github.io/ninfer-all/docs/models.html#n-gram-tables). Pass its path with `--ngram-table`. DeepSeek 1214 has its own table. |

## A request does not complete

For a single model on the default port, check readiness and the model ID.

```bash
curl -i http://127.0.0.1:8080/health
curl http://127.0.0.1:8080/v1/models
```

- **Connection refused.** Check the listening address, port and Docker port mapping. Read the first startup error.
- **HTTP 503 with `model_loading`.** Wait for [warmup](https://iamwavecut.github.io/ninfer-all/docs/server-endpoints.html#startup-readiness). Follow `Retry-After`.
- **HTTP 400.** Inspect the response code and field name. Check [request options](https://iamwavecut.github.io/ninfer-all/docs/chat-completions.html) and [structured output](https://iamwavecut.github.io/ninfer-all/docs/structured-output.html).
- **Requests wait in a queue.** Inspect [slots](https://iamwavecut.github.io/ninfer-all/docs/server-endpoints.html#slots) and [metrics](https://iamwavecut.github.io/ninfer-all/docs/server-endpoints.html#metrics). Compare the [queue and concurrency settings](https://iamwavecut.github.io/ninfer-all/docs/scheduling.html).

### Numerical failure

For HTTP 500 with `numerical failure`, keep the first engine error. A non-finite logit on the
selected token and an out-of-range token ID both end the request. The engine can report the
prompt length, the number of tokens reused, the cache path, and the number of generated tokens
before failure. For a branched read, the branch number starts at 1 and the prompt length includes
that branch. A failed branch ends the whole read.

Repeat the failing request after a fresh start and compare it with the original sequence of
requests. Report the build, model, GPU, launch options and both error lines. A difference in
reuse helps isolate a state restore. Remove private content and credentials before sharing logs.

### Illegal address

An unstable clock offset can end the server with `illegal address` or `misaligned address`, and the
driver's log (`dmesg` on Linux) then shows Xid 13. The kernel that fails changes from crash to crash.
Return the GPU to its stock clocks and voltage curve, then repeat the request.
In [#1260](https://github.com/iamwavecut/ninfer-all/issues/1260) an RTX 4090 with a core offset of
+150 MHz crashed in both runs of Muse Glimmer with `--fast-prefill`; at stock clocks all 72 requests
completed.

If the error stays at stock clocks, start the server with the environment variable
`CUDA_LAUNCH_BLOCKING=1`, so that the log names the operation that failed, and report that log.

## Memory runs out

Start with `--max-concurrency 1 --max-context 8192 --spec none` for a short text request.
Check for an explicit KV capacity in the [launch file](https://iamwavecut.github.io/ninfer-all/docs/configuration.html).
For a supported MoE, [move routed experts](https://iamwavecut.github.io/ninfer-all/docs/recipes.html#where-to-keep-moe-experts) to RAM or disk.
If pinning fails in Docker, check the memory limit and `--ulimit memlock=-1`.
Use the [memory guide](https://iamwavecut.github.io/ninfer-all/docs/memory.html) to decide what to increase after the first successful request.

## Generation is slow

Separate [prompt processing from decode](https://iamwavecut.github.io/ninfer-all/docs/performance.html). Compare the same artifact, context, batch size and draft settings.
Check [device calibration](https://iamwavecut.github.io/ninfer-all/docs/device-profiles.html), [expert reads](https://iamwavecut.github.io/ninfer-all/docs/expert-disk-reads.html) and [request timing](https://iamwavecut.github.io/ninfer-all/docs/request-logs.html).

With [experts in RAM](https://iamwavecut.github.io/ninfer-all/docs/recipes.html#where-to-keep-moe-experts), a decode speed that falls within minutes and returns after a pause can mean hot memory modules.
Read their temperature (`sudo sensors` on Linux where the board reports it, HWiNFO on Windows) and give them airflow.
A [server with DDR4 LRDIMMs and no airflow](https://github.com/alesha-pro/inference-optimization-playbook/blob/main/playbook/06-cpu-and-ram.md) fell from 22.7 to 6.6 tok/s.

For [an issue report](https://github.com/iamwavecut/ninfer-all/issues), include the GPU, OS, driver, build and a minimal request.
Remove keys, credentials and private prompts.
