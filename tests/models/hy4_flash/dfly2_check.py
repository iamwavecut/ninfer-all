"""Hy4-Flash's DFly2 draft model (Executor::draft) against its FP64 reference.

Converts a small random release (tests/convert/test_hy4_flash.py) with a random draft model of its
form, runs ninfer_hy4_flash_dfly2_driver from the ninfer_tests bundle over it in every placement of
the experts, and checks each block of drafts:

* against tools/reference/hy4_flash_dfly2.py over what the block read of the target, up to the first
  draft that differs: that draft's logit is within GAP of the reference's best, and each confidence
  before and at it is within CONFIDENCE of the reference's;
* that what it read is the target's state at the block's position: the last hidden state, the chosen
  positions and their cached rows, against tools/reference/hy4_flash.py. The random target turns
  roundings into other choices of experts and pools, which later tokens inherit, so NEAR_SHARE of the
  blocks must be NEAR it; the state of another token or layer is never;
* against every other block at the same position that read the same choices, whether the target reached
  it by prompts, single steps, verified rounds or beside other sequences, and wherever its experts are.

Exit 77 without CUDA or without numpy, safetensors, torch and gguf.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile

MODULES = ("numpy", "safetensors", "torch", "gguf", "pytest")
DRIVER = "ninfer_hy4_flash_dfly2_driver"
PLACEMENTS = (("device", 0), ("paged-device", 0), ("divided-device", 0), ("host", 0), ("host", 8),
              ("disk", 8), ("divided-host", 8))
TOKENS, GAP, CONFIDENCE, SAME = 64, 0.03, 0.015, 0.005
NEAR, NEAR_SHARE = 0.25, 0.25  # of the target's state, and at how many of the positions


def main() -> int:
    binary = sys.argv[1]
    probe = subprocess.run([binary, DRIVER, "--check-cuda"])
    if probe.returncode:
        return probe.returncode
    missing = [name for name in MODULES if importlib.util.find_spec(name) is None]
    if missing:
        print(f"SKIP: the DFly2 check needs {', '.join(missing)} in {sys.executable}")
        return 77
    repository = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(repository))
    import numpy as np

    from tests.convert import test_hy4_flash as release
    from tests.convert import test_hy4_flash_dfly2 as dfly2
    from tools.artifact.reader import Artifact
    from tools.convert.hy4_flash import Hy4GGUFShards
    from tools.reference import hy4_flash as target
    from tools.reference import hy4_flash_dfly2 as drafter

    tokens = np.random.default_rng(7).integers(0, release.VOCAB - 10, TOKENS).tolist()
    with tempfile.TemporaryDirectory(prefix="ninfer-dfly2-") as scratch:
        root = Path(scratch)
        hf, shards, _ = release._build_synthetic_release(root)
        file = dfly2.write_drafter(hf, root / "draft.safetensors", None)
        artifact = root / "model.ninfer"
        converted = dfly2.convert(hf, {"gguf": shards, "dfly2": file}, artifact, "hy4_flash_gguf",
                                  "text,dfly2,engram", capture_output=True, text=True)
        if converted.returncode:
            print(converted.stdout + converted.stderr)
            print("FAIL: tools.convert refused the test release")
            return 1
        (root / "tokens.json").write_text(json.dumps(tokens))
        results = {}
        for placement, cache in PLACEMENTS:
            out = root / f"{placement}-{cache}.json"
            run = subprocess.run([binary, DRIVER, str(artifact), str(root / "tokens.json"), str(out),
                                  placement, str(cache)])
            if run.returncode:
                print(f"FAIL: the driver with {placement} experts, cache {cache} MiB")
                return run.returncode
            results[f"{placement} {cache}"] = json.loads(out.read_text())
        with Artifact(artifact) as reader:
            config = reader.directory.components["dfly2"]["config"]
        tensors = {name.removeprefix("model.dfly_layers."): value.float().double().numpy()
                   for name, value in dfly2.drafter_tensors(None).items()}
        with Hy4GGUFShards(shards) as gguf:
            reached = target.forward(gguf, tokens)
            head = target.dequantize(gguf.file("output.weight"), "output.weight")
            rows = target.dequantize(gguf.file("token_embd.weight"), "token_embd.weight")
    return verify(np, results, lambda block, domain: drafter.draft(
        tensors.__getitem__, config, block, tokens[block["position"]], block["position"],
        embedding=rows.__getitem__, head=head, theta=10_000_000.0, heads=release.HEADS_SPARSE,
        key_width=release.QK_NOPE, rotary_width=release.QK_ROPE, domain=domain),
        lambda position: drafter.target_state(reached, config, position))


def verify(np, results: dict, reference, target_state) -> int:
    """Compares each block with `reference(block, domain)`, its state with `target_state(position)`,
    and blocks at one position with one another."""
    first, failures, near, blocks_of = {}, [], {}, set()
    gaps, errors, spread, agreed, count = [0.0], [0.0], [0.0], 0, 0
    for name, result in results.items():
        for block in result["blocks"]:
            at, where = block["position"], f"{name}, {block['how']} at {block['position']}"
            for layer in block["layers"]:
                layer["rows"] = np.array(layer["rows"]).reshape(len(layer["positions"]), -1)
            want, count = reference(block, result["domain"]), count + 1
            blocks_of.add(tuple(want["drafts"]))
            for slot, (draft, right) in enumerate(zip(block["drafts"], block["confidence"])):
                errors.append(abs(right - want["confidence"][slot]))
                if errors[-1] > CONFIDENCE:
                    failures.append(f"{where}: confidence {slot} is {right}, not "
                                    f"{want['confidence'][slot]}")
                if draft != want["drafts"][slot]:
                    gaps.append(float(want["logits"][slot].max() - want["logits"][slot][draft]))
                    if gaps[-1] > GAP:
                        failures.append(f"{where}: draft {slot} is {draft}, not "
                                        f"{want['drafts'][slot]}, {gaps[-1]:.4f} logits better")
                    break
            else:
                agreed += 1
            truth = target_state(at)
            same = [np.array_equal(a["positions"], b["positions"])
                    for a, b in zip(block["layers"], truth["layers"])]
            pairs = [(block["hidden"], truth["hidden"])] + [
                (a["rows"], b["rows"]) for a, b, equal in zip(block["layers"], truth["layers"], same)
                if equal]
            off = max(np.linalg.norm(np.asarray(a) - b) / np.linalg.norm(b) for a, b in pairs)
            near.setdefault(name, []).append(all(same) and off < NEAR)
            other = first.setdefault(at, block)
            if all(np.array_equal(a["positions"], b["positions"]) and
                   np.abs(a["rows"] - b["rows"]).max() < 0.05
                   for a, b in zip(block["layers"], other["layers"])) and np.abs(
                       np.array(block["hidden"]) - other["hidden"]).max() < 0.05:
                for slot, (a, b) in enumerate(zip(block["drafts"], other["drafts"])):
                    spread.append(abs(block["confidence"][slot] - other["confidence"][slot]))
                    if spread[-1] > SAME:
                        failures.append(f"{where}: confidence {slot} is not that of {other['how']}")
                    if a != b:
                        break
    for name, right in near.items():
        if np.mean(right) < NEAR_SHARE:
            failures.append(f"{name}: only {np.mean(right):.2f} of the blocks read the target's state")
    if len(blocks_of) < 40:
        failures.append(f"only {len(blocks_of)} different blocks")
    print(f"{count} blocks at {len(first)} positions: {agreed} equal the reference's, the largest gap of "
          f"the others {max(gaps):.4f} logits; confidence within {max(errors):.4f} of the reference, "
          f"within {max(spread):.4f} of one another; the target's state as the reference's at "
          f"{np.mean([np.mean(v) for v in near.values()]):.2f} of the positions")
    for line in failures[:20]:
        print("FAIL:", line)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
