"""Hy4.1-flash's draft model beside its text component (tools/convert/hy4_flash_dfly2.py)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

from safetensors.torch import save_file

from tests.convert import test_hy4_flash as release
from tests.convert import test_hy4_flash_orbitquant as packed
from tools.artifact.reader import Artifact
from tools.artifact.schema import binding_parts

ROOT = Path(__file__).resolve().parents[2]
WIDTH, MIDDLE, RANK, BLOCK, TARGETS = 512, 256, 32, 8, [0, 1]
KV_ROWS = release.HEADS_SPARSE * (release.QK_NOPE + release.V_DIM)


def drafter_config(**changed) -> dict:
    """The draft model's keys of config.json, which stand beside `text_config`."""
    return {
        "dfly_attn_causal": True, "dfly_attn_post_proj_norm": True, "dfly_block_size": BLOCK,
        "dfly_confidence_head_with_lc": True, "dfly_context_local_window": None,
        "dfly_enable_confidence_head": True, "dfly_enable_hidden_correction": False,
        "dfly_enable_ihc": False, "dfly_enable_logit_correction": True,
        "dfly_has_own_lm_head": False, "dfly_intermediate_size": WIDTH,
        "dfly_logit_correction_intermediate_size": MIDDLE, "dfly_logit_correction_num_slots": BLOCK - 1,
        "dfly_logit_correction_rank": RANK, "dfly_mask_token_id": release.VOCAB - 9,
        "dfly_mlp_type": "dense", "dfly_mtp_fusion": "fuse012",
        "dfly_num_hidden_layers": len(TARGETS), "dfly_rms_norm_eps": 1e-5,
        "dfly_sample_from_anchor": True, "dfly_target_index_layer": TARGETS,
        "dfly_target_index_topk": release.IDX_TOPK, "dfly_target_kv_layers": TARGETS,
    } | changed


def drafter_tensors(rate: int | None, *, seed: int = 11, scale: float = 1.0) -> dict:
    """A random draft model: STQ matrices of `rate` bits per 16 weights, or (None) BF16 ones."""
    r, rng = release, np.random.default_rng(seed)
    h, heads = r.HIDDEN, r.HEADS_SPARSE

    def bf16(*shape, sigma=0.02):
        return torch.from_numpy(rng.normal(0, sigma, shape).astype(np.float32)).to(torch.bfloat16)

    tensors = {}

    def matrix(name, n, k):
        if rate is None:
            tensors[f"{name}.weight"] = bf16(n, k, sigma=scale * k ** -0.5)
            return
        tensors[f"{name}.codes_n{rate}"] = torch.from_numpy(
            rng.integers(0, 256, (n // 16, k // 16 * 2 * rate), dtype=np.uint8))
        tensors[f"{name}.norms"] = torch.from_numpy(
            rng.uniform(0.8, 1.2, n).astype(np.float32) * scale).to(torch.bfloat16)

    def norm(name, size):
        tensors[f"{name}.weight"] = bf16(size) + 1

    for i in range(len(TARGETS)):
        a = f"{i}.self_attn."
        for name, size in ((f"{i}.input_layernorm", h), (f"{i}.post_attention_layernorm", h),
                           (a + "post_proj_norm", h), (a + "q_a_layernorm", r.Q_LORA),
                           (a + "kv_a_layernorm", r.KV_LORA)):
            norm(name, size)
        tensors[a + "learnable_sink_param"] = bf16(heads)
        tensors[a + "kv_a_proj_with_mqa.weight"] = bf16(r.KV_LORA + r.QK_ROPE, h, sigma=h ** -0.5)
        for name, n, k in (("q_a_proj", r.Q_LORA, h), ("q_b_proj", heads * (r.QK_NOPE + r.QK_ROPE), r.Q_LORA),
                           ("kv_b_proj", KV_ROWS, r.KV_LORA), ("linear_gate", heads * r.V_DIM, h),
                           ("o_proj", h, heads * r.V_DIM)):
            matrix(a + name, n, k)
        for name, n, k in (("gate_proj", WIDTH, h), ("up_proj", WIDTH, h), ("down_proj", h, WIDTH)):
            matrix(f"{i}.mlp.{name}", n, k)
    norm("mtp_fusion.enorm", h)
    norm("mtp_fusion.hnorm", h)
    matrix("mtp_fusion.eh_proj", h, 2 * h)
    for suffix in ("", "1", "2"):
        tensors["mtp_fusion.gate" + suffix] = bf16(h, sigma=0.3)
    norm("final_norm", h)
    c = "logit_correction."
    norm(c + "hidden_norm", h)
    norm(c + "embed_norm", h)
    for name, n, k in (("gate_proj", MIDDLE, 2 * h), ("up_proj", MIDDLE, 2 * h),
                       ("down_proj", RANK, MIDDLE), ("out_proj", r.VOCAB, RANK)):
        matrix(c + name, n, k)
    tensors[c + "slot_scale"] = bf16(BLOCK - 1) + 1
    tensors["confidence_head.proj.weight"] = bf16(1, h + RANK, sigma=0.1)
    tensors["confidence_head.proj.bias"] = bf16(1)
    prefix = "model.dfly_layers." if rate is None else "dfly_layers."
    return {prefix + name: value for name, value in tensors.items()}


def write_drafter(hf: Path, path: Path, rate: int | None, *, metadata: dict | None = None,
                  config: dict | None = None, **options) -> Path:
    source = json.loads((hf / "config.json").read_text())
    (hf / "config.json").write_text(json.dumps(source | (config or drafter_config())))
    named = {"format": "orbitquant-stq", "rotation": "rpbh", "rotation_seed": "0",
             "block_size": "paper", "tile_order": "output_major"}
    save_file(drafter_tensors(rate, **options), path, None if rate is None else named | (metadata or {}))
    return path


def convert(hf: Path, sources: dict[str, Path], out: Path, recipe: str, components: str, **options):
    named = [part for name, path in sources.items() for part in ("--source", f"{name}={path}")]
    return subprocess.run(
        [sys.executable, "-m", "tools.convert", "--model", str(hf), "--recipe", recipe, *named,
         "--components", components, "--out", str(out), "--device", "cpu"], cwd=ROOT, **options)


class Stored:
    """The parameters of an artifact by name."""

    def __init__(self, reader) -> None:
        self.reader, self.directory = reader, reader.directory

    def object(self, name):
        parts = binding_parts(self.directory.bindings[name], self.reader.by_id)
        return self.reader.object(parts[0][0]), parts[0][1], parts[0][2]

    def words(self, name, dtype):
        target, _, _ = self.object(name)
        return np.frombuffer(bytes(self.reader.read_object(target.id)), dtype)

    def tiles(self, name, k):
        """A matrix's STQ tiles and norms as bytes."""
        target, first, last = self.object(name)
        payload, n = bytes(self.reader.read_object(target.id)), target.shape[0]
        row, begin, end = (len(payload) - 2 * n) // n, first // k, last // k
        return (target.format, payload[begin * row:end * row],
                payload[len(payload) - 2 * (n - begin):len(payload) - 2 * (n - end)])

    def tables(self, name):
        """The basis a parameter's Use names, as bytes; None without one."""
        uses = [use for use in self.directory.uses if use["parameter"] == name]
        if not uses or not uses[0].get("auxiliaries"):
            return None
        assert len(uses) == 1
        return {key: bytes(self.reader.read_object(value["object"] if isinstance(value, dict) else value))
                for key, value in uses[0]["auxiliaries"].items()}


MATRICES = {
    "fusion/projection": ("mtp_fusion.eh_proj", 2 * release.HIDDEN),
    "layers/1/attention/q_b": ("1.self_attn.q_b_proj", release.Q_LORA),
    "layers/1/attention/kv_b": ("1.self_attn.kv_b_proj", release.KV_LORA),
    "layers/0/attention/gate": ("0.self_attn.linear_gate", release.HIDDEN),
    "layers/0/mlp/gate": ("0.mlp.gate_proj", release.HIDDEN),
    "layers/0/mlp/up": ("0.mlp.up_proj", release.HIDDEN),
    "correction/down": ("logit_correction.down_proj", MIDDLE),
    "correction/output": ("logit_correction.out_proj", RANK),
}


def test_the_draft_model_is_stored_as_orbitquants_file_holds_it(tmp_path: Path):
    pytest.importorskip("orbitquant")
    hf, folder = packed.build(tmp_path)
    file = write_drafter(hf, tmp_path / "draft.safetensors", 80)
    out = tmp_path / "hy41.ninfer"
    convert(hf, {"orbitquant": folder, "dfly2": file}, out, "hy4_flash_orbitquant",
            "text,dfly2,engram", check=True)
    tensors = drafter_tensors(80)
    with Artifact(out) as reader:
        stored = Stored(reader)
        component = stored.directory.components["dfly2"]
        assert component["target"] == "text"
        assert component["config"] == {
            "architectures": ["HYV4FlashDFly2"], "model_type": "hy4_flash_dfly2",
            "num_hidden_layers": 2, "target_layer_ids": TARGETS, "block_size": BLOCK,
            "mask_token_id": release.VOCAB - 9, "intermediate_size": WIDTH, "correction_rank": RANK,
            "correction_intermediate_size": MIDDLE, "rms_norm_eps": 1e-5}
        for name, (theirs, k) in MATRICES.items():
            format, tiles, norms = stored.tiles("dfly2/" + name, k)
            assert format == "stq5_row_bf16"
            assert tiles == tensors[f"dfly_layers.{theirs}.codes_n80"].numpy().tobytes()
            assert norms == tensors[f"dfly_layers.{theirs}.norms"].view(torch.uint8).numpy().tobytes()
            assert set(stored.tables("dfly2/" + name)) == {"rpbh_permutation", "rpbh_signs"}
        # The drafter reads the latents that the target caches in the basis of its own kv_b.
        assert stored.tables("dfly2/layers/1/attention/kv_b") == \
            stored.tables("text/layers/1/attention/kv_b")
        for pair in (("layers/0/mlp/gate", "layers/0/mlp/up"), ("correction/gate", "correction/up")):
            assert len({stored.object("dfly2/" + name)[0].id for name in pair}) == 1
        assert stored.words("dfly2/layers/0/attention/kv_a_mqa", np.uint8).tobytes() == \
            tensors["dfly_layers.0.self_attn.kv_a_proj_with_mqa.weight"].view(torch.uint8).numpy().tobytes()
        gates = [tensors["dfly_layers.mtp_fusion.gate" + suffix].float() for suffix in ("", "1", "2")]
        np.testing.assert_array_equal(stored.words("dfly2/fusion/gates", np.float32),
                                      torch.cat(gates).numpy())
        np.testing.assert_array_equal(
            stored.words("dfly2/confidence", np.float32),
            tensors["dfly_layers.confidence_head.proj.weight"].float().reshape(-1).numpy())
        assert len([name for name in stored.directory.bindings if name.startswith("dfly2/")]) == \
            4 + 2 * 15 + 1 + 7 + 2


def test_a_tile_of_five_bits_decodes_to_the_formats_example():
    pytest.importorskip("orbitquant")
    from tools.convert.sources.logical import EncodedRows, LogicalSource
    from tools.convert.sources.orbitquant import stq_weights

    codes = torch.tensor([(37 * i + 11) % 256 for i in range(160)], dtype=torch.uint8)
    rows = EncodedRows("stq5_row_bf16", codes.reshape(16, 10), torch.full((16,), 4.0))
    weights = stq_weights(LogicalSource((16, 16), "tile", lambda *_: None, lambda *_: rows)) / 1.02
    np.testing.assert_allclose(weights[0, :4], [-0.205810546875, 0.145263671875, 0.9443359375,
                                                -1.2060546875], rtol=1e-6)
    np.testing.assert_allclose(weights[15, 12:], [-0.278076171875, -0.07421875, -0.94140625,
                                                  -1.0302734375], rtol=1e-6)


@pytest.mark.parametrize("rate", [80, 32, None])
def test_kv_b_goes_to_the_basis_of_the_targets_latents(tmp_path: Path, rate):
    """A GGUF's target caches plain latents, OrbitQuant's rotated ones: a kv_b of another basis is
    turned, so that its products with either are those of the checkpoint."""
    pytest.importorskip("orbitquant")
    from orbitquant.rotations import get_rpbh_rotation

    k = release.KV_LORA
    rotation = get_rpbh_rotation(k, 0, "paper")
    tensors = drafter_tensors(rate)
    if rate is None:
        plain = tensors["model.dfly_layers.1.self_attn.kv_b_proj.weight"].double()
    else:
        from tools.convert.sources.orbitquant import stq_rows, stq_weights
        from tools.convert.sources.safetensors import SafetensorsSource

        hf, _, _ = release._build_synthetic_release(tmp_path)
        file = write_drafter(hf, tmp_path / "draft.safetensors", rate)
        key = "dfly_layers.1.self_attn.kv_b_proj"
        with SafetensorsSource(file) as store:
            rows = stq_rows(store, key, f"{key}.codes_n{rate}", key + ".norms", (KV_ROWS, k),
                            {80: "stq5_row_bf16", 32: "stq2_row_bf16"}[rate])
            turned = stq_weights(rows)
        plain = rotation.apply_inverse_to_weight(turned)

    whole, gguf = tmp_path / "whole", tmp_path / "gguf"
    whole.mkdir(), gguf.mkdir()
    hf, shards, engram = release._build_synthetic_release(gguf)
    file = write_drafter(hf, gguf / "draft.safetensors", rate)
    out = gguf / "x.ninfer"
    convert(hf, {"gguf": shards, "engram": engram, "dfly2": file}, out, "hy4_flash_gguf",
            "text,dfly2", check=True)
    with Artifact(out) as reader:
        stored = Stored(reader)
        assert stored.object("dfly2/layers/1/attention/kv_b")[0].format == "bf16"
        assert stored.tables("dfly2/layers/1/attention/kv_b") is None
        assert (stored.tables("dfly2/layers/1/attention/q_b") is None) == (rate is None)
        words = stored.words("dfly2/layers/1/attention/kv_b", np.uint8)
        assert words.tobytes() == plain.to(torch.bfloat16).view(torch.uint8).numpy().tobytes()
    if rate is not None:
        return
    hf, folder = packed.build(whole)
    file = write_drafter(hf, whole / "draft.safetensors", rate)
    out = whole / "x.ninfer"
    convert(hf, {"orbitquant": folder, "dfly2": file}, out, "hy4_flash_orbitquant", "text,dfly2",
            check=True)
    with Artifact(out) as reader:
        stored = Stored(reader)
        words = stored.words("dfly2/layers/1/attention/kv_b", np.uint8)
        expected = rotation.apply_to_weight(plain).to(torch.bfloat16)
        assert words.tobytes() == expected.view(torch.uint8).numpy().tobytes()
        assert stored.tables("dfly2/layers/1/attention/kv_b") == \
            stored.tables("text/layers/1/attention/kv_b") is not None


@pytest.mark.parametrize("changed, metadata, rename, message", [
    ({"dfly_enable_hidden_correction": True}, {}, None, "dfly_enable_hidden_correction is True"),
    ({"dfly_target_kv_layers": [0, 2], "dfly_target_index_layer": [0, 2]}, {}, None,
     "must name a sparse layer"),
    ({}, {"tile_order": "input_major"}, None, "tile_order is 'input_major'"),
    ({}, {}, "dfly_layers.final_norm.weight", "dfly_layers.final_norm.weight"),
])
def test_a_draft_model_the_engine_cannot_run_is_refused(tmp_path: Path, changed, metadata, rename,
                                                        message):
    pytest.importorskip("orbitquant")
    hf, folder = packed.build(tmp_path)
    file = write_drafter(hf, tmp_path / "draft.safetensors", 80, metadata=metadata,
                         config=drafter_config(**changed))
    if rename is not None:
        packed._rewritten(file, lambda tensors: tensors.update({rename + "s": tensors.pop(rename)}), {
            "format": "orbitquant-stq", "rotation": "rpbh", "rotation_seed": "0",
            "block_size": "paper", "tile_order": "output_major"})
    failed = convert(hf, {"orbitquant": folder, "dfly2": file}, tmp_path / "x.ninfer",
                     "hy4_flash_orbitquant", "text,dfly2,engram", capture_output=True, text=True)
    assert failed.returncode != 0 and message in failed.stderr, failed.stderr[-600:]
