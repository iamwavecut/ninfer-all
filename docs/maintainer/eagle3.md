# EAGLE-3 drafter of Neutrino-2

Fermion Research publishes a draft head for [Neutrino-2](https://iamwavecut.github.io/ninfer-all/docs/neutrino2.html),
[Neutrino-2-Draft](https://huggingface.co/FermionResearch/Neutrino-2-Draft). It is an autoregressive
drafter in the manner of [EAGLE-3](https://arxiv.org/abs/2503.01840): it reads the target's hidden states
at four depths and drafts one token a pass, each pass over the draft before it. NInfer-all runs it with
`--spec eagle3` from the `eagle3` component of a Neutrino-2 artifact.

This reference owns the drafter's mathematics, component and state. The public description names neither
the formulas nor the tensors' roles: they come from calls of the release's own runtime
(`fermion-research`, Apache-2.0), whose results the reference below reproduces to the rounding of BF16.
[Drafting](https://iamwavecut.github.io/ninfer-all/docs/drafting.html) and [Inkling 2](https://iamwavecut.github.io/ninfer-all/docs/inkling2.html#what-runs) describe the rounds around it.

| Code | Owns |
|---|---|
| [`tools/convert/eagle3.py`](../../tools/convert/eagle3.py), [`FermionDraftSource`](../../tools/convert/sources/fermion.py) | the component and the reader of the release's file |
| [`models/eagle3/config.h`](../../src/models/eagle3/config.h) | the config and each layer's ring size |
| [`models/eagle3/drafter.h`](../../src/models/eagle3/drafter.h), [`kernels.h`](../../src/models/eagle3/kernels.h) | the context rows and a pass |
| [`models/dspine/runtime.h`](../../src/models/dspine/runtime.h) | lanes, features, staging and the loop over passes, shared with [DSpine](https://iamwavecut.github.io/ninfer-all/docs/maintainer/dspine.html) and [DFlash](https://iamwavecut.github.io/ninfer-all/docs/maintainer/dflash.html) |

## Component

| Tensor | Shape | Format |
|---|---|---|
| `tap_norms` | `[taps, H]` | FP32 |
| `fusion` | `[layers + 1, taps, H]` | FP32 |
| `context_norms` | `[layers + 1, H]` | FP32 |
| `target_gate`, `draft_gate`, `draft_norm`, `step_bias` | `[H]` | FP32 |
| `final_norm`, `layers/i/{input,post_attention}_norm` | `[H]` | BF16 |
| `layers/i/attention/{query,key,context_key}_norm` | `[128]` | BF16 |
| `layers/i/attention/{query,key,value,output,context_key,context_value}`, `layers/i/mlp/{gate,up,down}` | matrices | `nf4_g128_fp16` as stored |

H is 2,304, with three layers of 24 query heads over 8 KV heads of 128 and an MLP of 9,216. The file also
holds a confidence network (`conf_head`), which the converter leaves out: a draft's own probability takes
its place.

## Mathematics

`rms(x, w) = x / sqrt(mean(x^2) + 1e-6) * w`. The taps `x_0 .. x_3` of a position are the target's states
after layer visits 17, 29 and 41, the last of each pass over the looped core, and its final hidden state
after the final norm (tap position 48).

**Context.** Row i of the fusion mixes the normalized taps by channel, and each layer l projects its own mix
into the keys and values of that position:

```text
f_i = sum_j fusion[i][j] * rms(x_j, tap_norms[j])          c_i = rms(f_i, context_norms[i])
K_l = rope(rms(context_key_l c_l, context_key_norm_l))     V_l = context_value_l c_l
```

**A pass.** Pass 0 reads the anchor, the token that the target selected last, at the position n after the
context. Pass s reads draft s at position n + s:

```text
u_0 = embed(anchor)    + target_gate * c_3[n - 1]                  + step_bias
u_s = embed(draft_s)   + draft_gate * rms(h_{s-1}, draft_norm)     + step_bias
```

`embed` is the target's token row after its embedding norm, `c_3` the last mix, which no layer reads, and
`h_{s-1}` the output of the pass before, ahead of the final norm. Three pre-norm layers follow, each an
attention with RMS-normalized queries and keys and a SwiGLU. The pass attends to the context rows of the
layer's last window (1,024, 8,192 and 1,024 positions before the anchor), to the rows of the earlier
passes and to its own. The draft is the largest of `30 tanh(head(rms(h_s, final_norm)) / 30)`, with the
target's head, and its confidence is its softmax probability.

## Execution

A pass multiplies the stored normal-float codes in FP32. A prompt's context rows, more than 64 in a
call, go through BF16 copies of the matrices ([`nf_linear`](../../src/ops/linear/nf/nf_linear.h)), which
any model may use: `ops::linear` takes the normal-float formats in the plain basis of their input. The
attention and the store of context rows are kernels of the drafter, without tensor cores, for every
architecture.

**State.** Each layer keeps a ring of its window, 40 MiB a lane for the three, and the runtime keeps
`target_gate * c_3` of the newest position beside them, 9 KiB. Checkpoints, copies and
[context-cache](https://iamwavecut.github.io/ninfer-all/docs/context-cache.html) images carry both. A proposal needs one committed token before its
anchor. A rewind leaves that row as it was until the sequence commits again, which can cost a draft and
never changes a token.

**Rounds.** Every pass is a CUDA Graph of its own. After each pass the engine reads the drafts and their
probabilities and stops when all of the round's requests are at or below `--draft-min-p`, so an unlikely
draft ends the work as well as the round. A round verifies up to seven drafts, as every drafter of this
family does. The target keeps a draft only where it equals the token that it draws itself.

## Tests

| Test | Checks |
|---|---|
| `tests/convert/test_neutrino2.py` | the reader's refusals, the component's layout and each matrix's stored bytes |
| `tests/ops/test_code_rows.cpp` | `ops::linear` over normal-float rows against FP64 at 1 to 200 columns |
| `tests/models/eagle3/runtime_check.py` | the runtime and drafter with random weights against an FP64 model: drafts, probabilities, windows, copies, images and the floor |
| `tests/test_cli_options.cpp`, `tests/test_serve_options.cpp` | the options and their refusals |
