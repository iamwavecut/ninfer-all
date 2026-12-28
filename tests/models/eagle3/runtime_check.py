"""The EAGLE-3 drafter (src/models/eagle3/drafter.h) in the drafter runtime
(src/models/dspine/runtime.h) against an FP64 oracle of the drafter.

Writes random weights of a small drafter of Neutrino-2's layout (12 query heads over 4 KV heads of
128, three layers whose windows are 256, 2048 and 256 positions), a target (BF16 token rows and
head), random features of two sequences and a schedule of runtime calls, runs
ninfer_eagle3_runtime_driver from the ninfer_tests bundle over them and checks:

* every proposal against the drafter's FP64 evaluation over the context its lane holds, fed the
  device's own drafts: each draft's capped logit within GAP of the oracle's best, at least AGREEMENT
  of the drafts the oracle's own choice, each draft's confidence within CONFIDENCE of the oracle's
  probability and their mean difference within MEAN_CONFIDENCE;
* the oracles with a wrong window (a narrow layer seeing the wide ring, the wide layer the narrow
  one) and with a stale input row (the context column before the last) lie at least three times
  farther from the device's confidences than the right one;
* a row that draws from its best candidate alone drafts as a greedy one does;
* a lane copied from another, and a lane loaded from another's context-cache image, propose bit for
  bit what that lane proposes, and fewer drafts are the longer proposal's first ones;
* under a floor a proposal ends after its first pass that leaves every row at or below it: the
  drafts before are those without a floor, the rest are token 0 with confidence 0.

The long sequence commits 3000 positions in one call, wider than every ring, and both sequences
commit a decode step in one row commit and then three verified rounds, one with a row wider than a
round's context call takes. Exit 77 without CUDA or without numpy and torch.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

MODULES = ("numpy", "torch")
DRIVER = "ninfer_eagle3_runtime_driver"
MAGIC, VERSION = 0x334C4745, 1

H, INNER, HEADS, KV, D = 256, 512, 12, 4, 128
WINDOWS = [256, 2048, 256]
VOCAB, TARGET_LAYERS, DOMAIN, SOFTCAP = 2048, 6, 2040, 30.0
TAPS = [1, 3, 4, 5]
EPS, THETA = 1e-6, 1_000_000.0

SEQUENCES, KEPT_STATES, MAX_CONTEXT = 2, 1, 3100
DRAFT_TOKENS, DRAFT_ROWS, COMMIT_ROWS = 7, 2, 2
FEATURE_COLUMNS, PIECE_COLUMNS = 3000, 4096
POSITIONS = (81, 3020)  # each sequence's features: a commit, a row commit, then three rounds

# The device rounds each layer's rows to BF16 and feeds a pass its predecessor's state, so an FP64
# chain that rounds in the same places strays as far from the oracle as the device does: up to 0.15
# in one late confidence, about 0.01 in their mean.
GAP, AGREEMENT, CONFIDENCE, MEAN_CONFIDENCE, DISCRIMINATION = 0.5, 0.85, 0.15, 0.02, 3.0

torch = None  # imported once main() has found it


def config() -> dict:
    return {
        "architectures": ["Eagle3"], "hidden_size": H, "intermediate_size": INNER,
        "num_hidden_layers": len(WINDOWS), "num_attention_heads": HEADS, "num_key_value_heads": KV,
        "head_dim": D, "vocab_size": VOCAB, "num_target_layers": TARGET_LAYERS,
        "rms_norm_eps": EPS, "rope_theta": THETA, "final_logit_softcapping": SOFTCAP,
        "target_layer_ids": TAPS, "layer_windows": WINDOWS,
    }


def bf16(x):
    """Values rounded to BF16, as FP64."""
    return x.float().bfloat16().double()


VALUES = ("tap_norms", "fusion", "context_norms", "target_gate", "draft_gate", "draft_norm", "step_bias")
NORMS = ("input_norm", "post_norm", "q_norm", "k_norm", "ck_norm")
MATRICES = ("q", "k", "v", "o", "ck", "cv", "gate", "up", "down")


def weights(generator) -> dict:
    """Random weights: FP32 values and BF16 norms and matrices, all as FP64."""
    normal = lambda *shape: torch.randn(*shape, generator=generator, dtype=torch.float64)
    near = lambda *shape: 1 + 0.1 * normal(*shape)
    rows, taps = len(WINDOWS) + 1, len(TAPS)
    w = {"table": bf16(normal(VOCAB, H)), "head": bf16(normal(VOCAB, H) * 4 / H**0.5),
         "tap_norms": near(taps, H).float().double(),
         "fusion": (normal(rows, taps, H) / taps**0.5).float().double(),
         "context_norms": near(rows, H).float().double(),
         "target_gate": normal(H).float().double(), "draft_gate": normal(H).float().double(),
         "draft_norm": near(H).float().double(), "step_bias": (0.2 * normal(H)).float().double(),
         "final_norm": bf16(near(H)), "layers": []}
    q, kv = HEADS * D, KV * D
    for _ in WINDOWS:
        w["layers"].append({
            "input_norm": bf16(near(H)), "post_norm": bf16(near(H)),
            "q_norm": bf16(1.7 + 0.1 * normal(D)), "k_norm": bf16(1.7 + 0.1 * normal(D)),
            "ck_norm": bf16(1.7 + 0.1 * normal(D)),
            "q": bf16(normal(q, H) / H**0.5), "k": bf16(normal(kv, H) / H**0.5),
            "v": bf16(normal(kv, H) / H**0.5), "o": bf16(normal(H, q) * 2 / q**0.5),
            "ck": bf16(normal(kv, H) / H**0.5), "cv": bf16(normal(kv, H) / H**0.5),
            "gate": bf16(normal(INNER, H) / H**0.5), "up": bf16(normal(INNER, H) / H**0.5),
            "down": bf16(normal(H, INNER) / INNER**0.5)})
    return w


def words(values) -> bytes:
    return struct.pack(f"<{len(values)}I", *values)


def bf16_bytes(x) -> bytes:
    return x.float().bfloat16().view(torch.int16).numpy().astype("<i2").tobytes()


def schedule(w, features, anchors, floor: float) -> tuple[bytes, list]:
    """The schedule's bytes and its proposals: (sequence, frontier, anchor, k) rows a draft call."""
    text = json.dumps(config()).encode()
    out = bytearray(words([MAGIC, VERSION, len(text)]))
    out += text + b"\0" * (-len(text) % 4)
    out += words([DOMAIN, SEQUENCES, KEPT_STATES, MAX_CONTEXT, DRAFT_TOKENS, DRAFT_ROWS,
                  COMMIT_ROWS, FEATURE_COLUMNS, PIECE_COLUMNS])
    out += struct.pack("<f", floor)
    out += bf16_bytes(w["table"]) + bf16_bytes(w["head"])
    for name in VALUES:
        out += w[name].float().numpy().astype("<f4").tobytes()
    out += bf16_bytes(w["final_norm"])
    for layer in w["layers"]:
        for name in NORMS + MATRICES:
            out += bf16_bytes(layer[name])
    for sequence in features:
        out += words([sequence.shape[0]]) + sequence.float().numpy().astype("<f4").tobytes()
    calls, proposals = [], []

    def store(seq, first, n, column):
        for tap in range(len(TAPS)):
            calls.append([1, seq, first, n, tap, tap % 2, column])

    def draft(rows, code=7):
        calls.append([code, len(rows), rows[0][4]] + [v for r in rows for v in (r[0], r[2], r[1])])
        proposals.append([(r[3], r[1], r[2], r[4]) for r in rows])

    lane = lambda seq, state=0: state * SEQUENCES + seq
    store(0, 0, 40, 0)
    calls.append([2, lane(0), 0, 0, 40])
    store(1, 0, 3000, 0)
    calls.append([2, lane(1), 0, 0, 3000])
    # rows: (lane, frontier, anchor, sequence, k)
    draft([(lane(0), 40, anchors[0], 0, 7), (lane(1), 3000, anchors[1], 1, 7)])
    store(0, 40, 1, 0)
    store(1, 3000, 1, 1)
    calls.append([3, 2, 0, lane(0), 40, lane(1), 3000])
    draft([(lane(0), 41, anchors[2], 0, 3)])
    draft([(lane(1), 3001, anchors[3], 1, 7)])
    calls.append([4, lane(1), lane(1, 1)])
    draft([(lane(1, 1), 3001, anchors[3], 1, 7)])
    calls.append([5, lane(1), 3001])
    calls.append([6, lane(0, 1), 3001])
    draft([(lane(0, 1), 3001, anchors[3], 1, 7)])
    draft([(lane(1), 3001, anchors[3], 1, 2)])
    for code in (7, 9):
        draft([(lane(1), 3001, anchors[3], 1, 7), (lane(0), 41, anchors[2], 0, 7)], code)
    # Three verified rounds: 3 and 8 kept positions of 9 columns a sequence, then 25 (past a round's
    # widest row) and 6, then the long sequence's 5 before the short one's 12.
    at = {0: (lane(0), 41), 1: (lane(1), 3001)}
    for round_ in (((0, 3, 9), (1, 8, 9)), ((0, 25, 27), (1, 6, 9)), ((1, 5, 9), (0, 12, 13))):
        rows, column = [], 0
        for seq, kept, width in round_:
            target, first = at[seq]
            store(seq, first, kept, column)
            rows += [target, first, column, kept]
            column += width
            at[seq] = (target, first + kept)
        calls.append([8, 2] + rows)
        draft([(at[0][0], at[0][1], anchors[0], 0, 7), (at[1][0], at[1][1], anchors[1], 1, 7)])
    out += words([len(calls)])
    for call in calls:
        out += words(call)
    return bytes(out), proposals


def rms(x, weight):
    return x / torch.sqrt((x * x).mean(-1, keepdim=True) + EPS) * weight


def rope(x, positions):
    """Split-half NeoX rotation of x [T, heads, D] at positions [T]."""
    half = D // 2
    inverse = THETA ** (-torch.arange(half, dtype=torch.float64) * 2 / D)
    angle = positions.double()[:, None] * inverse[None, :]
    cos, sin = angle.cos()[:, None, :], angle.sin()[:, None, :]
    a, b = x[..., :half], x[..., half:]
    return torch.cat([a * cos - b * sin, b * cos + a * sin], -1)


def capped_logits(w, sequence, frontier, tokens, *, windows=WINDOWS, stale=0):
    """The drafter's FP64 capped logits [passes, DOMAIN] of a pass a token of `tokens` (the anchor,
    then drafts) over the sequence's first `frontier` positions (BF16 features)."""
    taps = rms(bf16(sequence[:frontier]), w["tap_norms"][None])
    fused = [rms((taps * row[None]).sum(1), norm) for row, norm in zip(w["fusion"], w["context_norms"])]
    positions = torch.arange(frontier)
    keys, values = [], []
    for y, layer, window in zip(fused, w["layers"], windows):
        held = positions >= frontier - window
        k = rope(rms((y @ layer["ck"].T).view(frontier, KV, D), layer["ck_norm"]), positions)
        keys.append(k[held])
        values.append((y @ layer["cv"].T).view(frontier, KV, D)[held])
    out, state = [], w["target_gate"] * fused[-1][frontier - 1 - stale]
    for step, token in enumerate(tokens):
        x, at = w["table"][token] + state + w["step_bias"], torch.tensor([frontier + step])
        for l, layer in enumerate(w["layers"]):
            h = rms(x, layer["input_norm"])
            q = rope(rms((layer["q"] @ h).view(1, HEADS, D), layer["q_norm"]), at)
            keys[l] = torch.cat([keys[l], rope(rms((layer["k"] @ h).view(1, KV, D), layer["k_norm"]), at)])
            values[l] = torch.cat([values[l], (layer["v"] @ h).view(1, KV, D)])
            group = HEADS // KV
            scores = torch.einsum("hd,khd->hk", q[0], keys[l].repeat_interleave(group, 1)) / D**0.5
            attended = torch.einsum("hk,khd->hd", scores.softmax(-1),
                                    values[l].repeat_interleave(group, 1))
            x = x + layer["o"] @ attended.reshape(-1)
            h = rms(x, layer["post_norm"])
            x = x + layer["down"] @ (torch.nn.functional.silu(layer["gate"] @ h) * (layer["up"] @ h))
        logits = w["head"][:DOMAIN] @ rms(x, w["final_norm"])
        out.append(SOFTCAP * torch.tanh(logits / SOFTCAP))
        state = w["draft_gate"] * rms(x, w["draft_norm"])
    return torch.stack(out)


def check(w, features, proposals, drafts, confidences) -> list[str]:
    failures, errors, agree, total = [], [], 0, 0
    right, wrong = [], [[], [], []]
    others = ({"windows": [2048, 2048, 2048]}, {"windows": [256, 256, 256]}, {"stale": 1})
    for call, rows in enumerate(proposals):
        for j, (seq, frontier, anchor, k) in enumerate(rows):
            got, conf = drafts[call][j], confidences[call][j]
            fed = [anchor] + got[:-1]
            logits = capped_logits(w, features[seq], frontier, fed)
            law = logits.softmax(-1)
            for i, d in enumerate(got):
                best = int(logits[i].argmax())
                gap = (logits[i, best] - logits[i, d]).item()
                if gap > GAP:
                    failures.append(f"call {call} row {j} draft {i}: {d} trails the oracle's best "
                                    f"{best} by {gap:.3f}")
                errors.append(abs(conf[i] - law[i, d].item()))
                if errors[-1] > CONFIDENCE:
                    failures.append(f"call {call} row {j} draft {i}: confidence {conf[i]:.4f}, "
                                    f"oracle {law[i, d].item():.4f}")
                agree += d == best
                total += 1
            if seq != 1 or call not in (0, 2):
                continue
            right += [abs(conf[i] - law[i, d].item()) for i, d in enumerate(got)]
            for r, other in enumerate(others):
                far = capped_logits(w, features[seq], frontier, fed, **other).softmax(-1)
                wrong[r] += [abs(conf[i] - far[i, d].item()) for i, d in enumerate(got)]
    mean = lambda values: sum(values) / len(values)
    print(f"eagle3: {agree}/{total} drafts the oracle's choice; the long sequence's confidences "
          f"{mean(right):.5f} from the oracle, {', '.join(f'{mean(v):.4f}' for v in wrong)} from those "
          "whose narrow layers see the wide ring, whose wide layer sees a narrow one and whose input "
          "row is stale")
    if mean(errors) > MEAN_CONFIDENCE:
        failures.append(f"the confidences lie {mean(errors):.4f} from the oracle's on average")
    if agree < AGREEMENT * total:
        failures.append(f"only {agree} of {total} drafts are the oracle's choice")
    for what, errors in zip(("narrow windows", "wide window", "input row"), wrong):
        if mean(errors) < DISCRIMINATION * mean(right):
            failures.append(f"the confidences fit the oracle with a wrong {what} almost as well")
    for call in (3, 4):
        if drafts[call] != drafts[2] or confidences[call] != confidences[2]:
            failures.append(f"call {call} differs from the lane it copies")
    if drafts[5][0] != drafts[2][0][:2] or confidences[5][0] != confidences[2][0][:2]:
        failures.append("two drafts are not the first two of seven")
    if drafts[7] != drafts[6] or confidences[7] != confidences[6]:
        failures.append("draws from one candidate are not the greedy drafts")
    return failures


def check_floor(floor, free, stopped) -> list[str]:
    """The proposals under `floor` against those without one."""
    failures = []
    for call, (drafts, confidences) in enumerate(zip(*free)):
        k = len(drafts[0])
        ends = [next((i + 1 for i, p in enumerate(row) if p <= floor), k) for row in confidences]
        length = max(ends)
        for j, row in enumerate(drafts):
            expected = (row[:length] + [0] * (k - length),
                        confidences[j][:length] + [0.0] * (k - length))
            if (stopped[0][call][j], stopped[1][call][j]) != expected:
                failures.append(f"call {call} row {j}: under the floor {floor} a proposal of {length} "
                                "passes is not the one without it")
    return failures


def main() -> int:
    global torch
    if len(sys.argv) != 2:
        print("usage: runtime_check.py NINFER_TESTS", file=sys.stderr)
        return 2
    missing = [m for m in MODULES if importlib.util.find_spec(m) is None]
    if missing:
        print(f"SKIP: missing {', '.join(missing)}")
        return 77
    import torch as _torch
    torch = _torch
    bundle = sys.argv[1]
    probe = subprocess.run([bundle, DRIVER, "--check-cuda"])
    if probe.returncode:
        return 77 if probe.returncode == 77 else 1
    generator = torch.Generator().manual_seed(20261228)
    features = [torch.randn(n, len(TAPS), H, generator=generator, dtype=torch.float64)
                for n in POSITIONS]
    anchors = [int(a) for a in torch.randint(0, DOMAIN, (4,), generator=generator)]
    w = weights(generator)

    def run(floor: float):
        with tempfile.TemporaryDirectory() as root:
            data, proposals = schedule(w, features, anchors, floor)
            path, output = Path(root) / "schedule.bin", Path(root) / "output.bin"
            path.write_bytes(data)
            subprocess.run([bundle, DRIVER, str(path), str(output)], check=True)
            raw, at, drafts, confidences = output.read_bytes(), 0, [], []
        for rows in proposals:
            b, k = len(rows), rows[0][3]
            for form, to in (("i", drafts), ("f", confidences)):
                values = struct.unpack_from(f"<{b * k}{form}", raw, at)
                at += 4 * b * k
                to.append([list(values[j * k: (j + 1) * k]) for j in range(b)])
        return proposals, drafts, confidences

    proposals, drafts, confidences = run(0.0)
    failures = check(w, features, proposals, drafts, confidences)
    floor = sorted(p for call in confidences for row in call for p in row)[len(confidences) * 3]
    failures += check_floor(floor, (drafts, confidences), run(floor)[1:])
    for failure in failures:
        print("FAIL:", failure)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
