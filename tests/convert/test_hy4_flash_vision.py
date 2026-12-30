"""Hy4.1-flash's vision tower in the model's artifact (tools/convert/hy4_flash_vision.py)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")

from tests.convert import test_hy4_flash as release
from tools.artifact.reader import Artifact
from tools.artifact.schema import binding_parts
from tools.convert.sources.gguf import TYPE_BF16, TYPE_F32, write_gguf

ROOT = Path(__file__).resolve().parents[2]
# Two blocks of width 32 (two heads), patches of 2 pixels merged 2 x 2, a 4 x 4 position grid.
LAYERS, WIDTH, HEADS, FF, PATCH, MERGE, GRID, IMAGE_TOKEN = 2, 32, 2, 48, 2, 2, 4, 500
MERGED, TEXT = WIDTH * MERGE * MERGE, release.HIDDEN


def hf_config(section=(12, 10, 10)) -> dict:
    config = release._hf_config()
    for rope in config.get("text_config", config)["rope_parameters"].values():
        rope |= {"mrope_interleaved": True, "mrope_section": list(section)}
    return config | {
        "image_token_id": IMAGE_TOKEN,
        "vision_config": {
            "model_type": "hy_v4_flash", "projector_type": "rmsnorm_mlp_adapter",
            "hidden_act": "gelu", "interpolate_mode": "bilinear", "add_patchemb_bias": True,
            "perceive_pre_norm": True, "perceive_post_norm": False, "num_hidden_layers": LAYERS,
            "hidden_size": WIDTH, "num_attention_heads": HEADS, "intermediate_size": FF,
            "patch_size": PATCH, "spatial_merge_size": MERGE, "max_image_size": GRID * PATCH,
            "rms_norm_eps": 1e-5}}


def write_mmproj(path: Path, *, extra: bool = False, **changed) -> dict:
    """The tower as llama.cpp's clip GGUF, every tensor holding BF16 values."""

    generator, tensors, stored = np.random.default_rng(41), [], {}

    def put(name, shape, kind=TYPE_F32):
        words = generator.normal(size=shape).astype(np.float32).view(np.uint32) >> 16
        stored[name] = (words << 16).view(np.float32)
        data = words.astype(np.uint16) if kind == TYPE_BF16 else stored[name]
        tensors.append((name, shape, kind, data.tobytes()))

    put("v.patch_embd.weight", (WIDTH, 3, PATCH, PATCH))
    put("v.patch_embd.bias", (WIDTH,))
    put("v.position_embd.weight", (GRID * GRID, WIDTH))
    for i in range(LAYERS):
        g = f"v.blk.{i}."
        for name, rows, columns in (("attn_q", WIDTH, WIDTH), ("attn_k", WIDTH, WIDTH),
                                    ("attn_v", WIDTH, WIDTH), ("attn_out", WIDTH, WIDTH),
                                    ("ffn_up", FF, WIDTH), ("ffn_down", WIDTH, FF)):
            put(g + name + ".weight", (rows, columns), TYPE_BF16)
            put(g + name + ".bias", (rows,))
        for name in ("ln1", "ln2"):
            put(g + name + ".weight", (WIDTH,))
            put(g + name + ".bias", (WIDTH,))
    put("mm.pre_norm.weight", (WIDTH,))
    put("mm.0.weight", (MERGED, WIDTH, MERGE, MERGE))
    put("mm.0.bias", (MERGED,))
    put("mm.2.weight", (TEXT, MERGED, 1, 1))
    put("mm.2.bias", (TEXT,))
    put("v.image_newline", (TEXT,))
    if extra:
        put("v.post_ln.weight", (WIDTH,))
    v = "clip.vision."
    write_gguf(path, {
        "general.architecture": "clip", "clip.has_vision_encoder": True, "clip.use_gelu": True,
        "clip.projector_type": "hy_v4_flash", v + "block_count": LAYERS,
        v + "embedding_length": WIDTH, v + "attention.head_count": HEADS,
        v + "feed_forward_length": FF, v + "patch_size": PATCH, v + "projection_dim": TEXT,
        v + "image_size": GRID * PATCH, v + "spatial_merge_size": MERGE,
        v + "image_min_pixels": 64, v + "image_max_pixels": 4096,
        v + "image_mean": [0.5] * 3, v + "image_std": [0.5] * 3,
        v + "attention.layer_norm_epsilon": 1e-5} | changed, tensors)
    return stored


def convert(tmp_path: Path, mmproj: Path | None, config: dict | None = None,
            components: str = "text,engram,vision", *, stq: Path | None = None):
    """The synthetic release of test_hy4_flash with the tower's config, and the tower from `mmproj`."""

    root = tmp_path / "release"
    if root.exists():
        hf, shard = root / "hf", next(root.glob("*00001-of-00002.gguf"))
    else:
        root.mkdir()
        hf, shard, _ = release._build_synthetic_release(root)
    (hf / "config.json").write_text(json.dumps(config or hf_config()))
    out = tmp_path / (components.replace(",", "-") + ".ninfer")
    tower = () if mmproj is None else ("--source", f"vision={mmproj}")
    if stq is not None:
        tower += ("--source", f"orbitquant={stq}")
    run = subprocess.run(
        [sys.executable, "-m", "tools.convert", "--model", str(hf), "--recipe", "hy4_flash_gguf",
         "--components", components, "--source", f"gguf={shard}", *tower, "--out", str(out),
         "--device", "cpu"], cwd=ROOT, capture_output=True, text=True)
    return run, out


def test_the_tower_keeps_the_release_values(tmp_path):
    stored = write_mmproj(tmp_path / "mmproj.gguf")
    run, out = convert(tmp_path, tmp_path / "mmproj.gguf")
    assert run.returncode == 0, run.stderr
    with Artifact(out) as artifact:
        directory = artifact.directory
        assert set(directory.components) == {"text", "engram", "vision"}
        vision = directory.components["vision"]
        assert vision["target"] == "text"
        assert vision["config"] == {
            "architectures": ["HYV4FlashVisionModel"], "model_type": "hy_v4_flash_vision",
            "num_hidden_layers": LAYERS, "hidden_size": WIDTH, "num_attention_heads": HEADS,
            "intermediate_size": FF, "patch_size": PATCH, "spatial_merge_size": MERGE,
            "position_grid": GRID, "layer_norm_eps": 1e-5, "rms_norm_eps": 1e-5,
            "projection_dim": TEXT, "image_token_id": IMAGE_TOKEN, "min_pixels": 64,
            "max_pixels": 4096}
        processor = json.loads(artifact.read_object(vision["resources"]["processor_config.json"]))
        assert processor["image_processor"] == {
            "patch_size": PATCH, "merge_size": MERGE, "min_pixels": 64, "max_pixels": 4096,
            "max_aspect_ratio": 200, "resample": 1, "image_mean": [0.5] * 3,
            "image_std": [0.5] * 3, "image_token": "<｜hy_image▁pad:opensource｜>"}

        def values(name, form):
            entry = artifact.by_id[directory.bindings[name]["object"]]
            assert entry.format == form, name
            data = artifact.read_object(entry.id)
            if form == "bf16":
                return (np.frombuffer(data, np.uint16).astype(np.uint32) << 16).view(np.float32)
            return np.frombuffer(data, np.float32)

        expected = {("patch_embedding", "bf16"): ["v.patch_embd.weight"],
                    ("patch_bias", "fp32"): ["v.patch_embd.bias"],
                    ("position_embedding", "fp32"): ["v.position_embd.weight"],
                    ("projector/norm", "fp32"): ["mm.pre_norm.weight"],
                    ("projector/up", "bf16"): ["mm.0.weight"],
                    ("projector/up_bias", "fp32"): ["mm.0.bias"],
                    ("projector/out", "bf16"): ["mm.2.weight"],
                    ("projector/out_bias", "fp32"): ["mm.2.bias"],
                    ("image_newline", "fp32"): ["v.image_newline"]}
        for i in range(LAYERS):
            g, p = f"v.blk.{i}.", f"layers/{i}/"
            expected |= {(p + "attention_norm", "fp32"): [g + "ln1.weight"],
                         (p + "attention_norm_bias", "fp32"): [g + "ln1.bias"],
                         (p + "mlp_norm", "fp32"): [g + "ln2.weight"],
                         (p + "mlp_norm_bias", "fp32"): [g + "ln2.bias"],
                         (p + "attention/qkv", "bf16"): [g + f"attn_{r}.weight" for r in "qkv"],
                         (p + "attention/qkv_bias", "fp32"): [g + f"attn_{r}.bias" for r in "qkv"],
                         (p + "attention/output", "bf16"): [g + "attn_out.weight"],
                         (p + "attention/output_bias", "fp32"): [g + "attn_out.bias"],
                         (p + "mlp/up", "bf16"): [g + "ffn_up.weight"],
                         (p + "mlp/up_bias", "fp32"): [g + "ffn_up.bias"],
                         (p + "mlp/down", "bf16"): [g + "ffn_down.weight"],
                         (p + "mlp/down_bias", "fp32"): [g + "ffn_down.bias"]}
        assert ({"vision/" + name for name, _ in expected}
                == {name for name in directory.bindings if name.startswith("vision/")})
        for (name, form), sources in expected.items():
            want = np.concatenate([stored[source].reshape(-1) for source in sources])
            assert np.array_equal(values("vision/" + name, form), want), name


def test_the_text_model_beside_the_tower_is_the_one_without_it(tmp_path):
    write_mmproj(tmp_path / "mmproj.gguf")
    run, both = convert(tmp_path, tmp_path / "mmproj.gguf")
    assert run.returncode == 0, run.stderr
    run, text = convert(tmp_path, None, components="text,engram")
    assert run.returncode == 0, run.stderr
    with Artifact(both) as b, Artifact(text) as t:
        assert (set(t.directory.bindings)
                == {name for name in b.directory.bindings if not name.startswith("vision/")})

        def stored(artifact, name):
            parts = binding_parts(artifact.directory.bindings[name], artifact.by_id)
            return [(bytes(artifact.read_object(object_id)), at, count)
                    for object_id, at, count in parts]

        for name in t.directory.bindings:
            assert stored(b, name) == stored(t, name), name


@pytest.mark.parametrize("components, tower", [
    ("text,engram,vision", False), ("text,engram", True), ("vision", True), ("engram,vision", True)])
def test_the_tower_needs_its_source_and_the_text_model(tmp_path, components, tower):
    write_mmproj(tmp_path / "mmproj.gguf")
    run, out = convert(tmp_path, tmp_path / "mmproj.gguf" if tower else None, components=components)
    assert run.returncode != 0 and "vision" in run.stderr
    assert not out.exists()


def test_other_rotary_sections_are_refused(tmp_path):
    write_mmproj(tmp_path / "mmproj.gguf")
    run, out = convert(tmp_path, tmp_path / "mmproj.gguf", config=hf_config((16, 8, 8)))
    assert run.returncode != 0 and "mrope_section" in run.stderr
    assert not out.exists()


@pytest.mark.parametrize("changed, message", [
    ({"clip.projector_type": "gemma4v"}, "hy_v4_flash"),
    ({"clip.vision.block_count": LAYERS + 1}, "block_count"),
    ({"clip.vision.image_mean": [0.4] * 3}, "[-1, 1]"),
    ({"extra": True}, "tensors without a parameter")])
def test_another_tower_is_refused(tmp_path, changed, message):
    write_mmproj(tmp_path / "mmproj.gguf", **changed)
    run, out = convert(tmp_path, tmp_path / "mmproj.gguf")
    assert run.returncode != 0 and message in run.stderr
    assert not out.exists()


def test_mixed_vision_precision(tmp_path):
    pytest.importorskip("orbitquant")
    from tests.convert.test_orbitquant_folder import Rows, stq_folder, words

    mmproj = tmp_path / "mmproj.gguf"
    write_mmproj(mmproj)
    # A wider second layer also exercises the layout needed for streamed blocks.
    matrices = {"vision/layers/0/attention/qkv": (3 * WIDTH, WIDTH, 48),
                "vision/layers/1/attention/qkv": (3 * WIDTH, WIDTH, 80),
                "vision/projector/up": (MERGED, MERGED, 64)}
    folder = tmp_path / "stq"
    stored = stq_folder(folder, matrices, {})
    run, out = convert(tmp_path, mmproj, stq=folder)
    assert run.returncode == 0, run.stderr
    rows = Rows(out)
    with rows.artifact as artifact:
        based = {u["parameter"] for u in artifact.directory.uses
                 if "rpbh_signs" in u.get("auxiliaries", {})}
        assert based == set(matrices)
        for name, (n, _, rate) in matrices.items():
            rates, tiles, norms = rows.stq(name)
            assert rates == [rate] * n
            assert np.array_equal(tiles, words(stored[f"{name}.codes_n{rate}"]))
            assert np.array_equal(norms, words(stored[name + ".norms"]))
        assert rows.bytes("vision/layers/0/mlp/down")[0][0] == "bf16"
