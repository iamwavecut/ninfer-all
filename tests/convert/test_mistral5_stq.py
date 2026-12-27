"""Mistral 5 PAIR1 bank conversion and its independent scalar oracle."""

import json

import numpy as np
import pytest
import torch

from tools.artifact.reader import Artifact
from tools.convert import mistral5
from tools.convert.fetch_tensors import write_safetensors
from tools.convert.mistral5_stq import (
    PAIR1_RATES,
    add_stq_layer,
    decode_pair,
    decode_tile,
    pair_major_tiles,
    require_dense_compatible,
    stq_pack,
)
from tools.convert.model import Model
from tools.convert.pipeline import convert
from tools.convert.recipe import Recipe
from tools.convert.sources.safetensors import SafetensorsSource


def _half_to_float(bits):
    return np.asarray(bits, dtype=np.uint16).view(np.float16).astype(np.float32)


def _half_to_bits(value):
    return int(np.asarray(value, dtype=np.float16).view(np.uint16))


def _oracle_tile(words, rate):
    """Independent bit-by-bit PAIR1 decode, without the module's helpers."""
    rows = {
        24: (0x58F41BF3, 3, 0x8ED78C13, 0x8EEE8C03),
        26: (0x58F41BF3, 3, 0x8ED78C13, 0x8EEE8C03),
        28: (0x7AA2BE15, 3, 0x8ED78C13, 0x8ECE8C03),
        30: (0x7B229E11, 3, 0x8ED78C13, 0x8ECE8C03),
        32: (0x3B22BE15, 3, 0x8ED78C13, 0x8ECE8C03),
        34: (0x46C63E17, 19, 0x8F9A8E6E, 0x8E258FFE),
        36: (0x46C63E17, 19, 0x8F9A8E6E, 0x8E258FFE),
        38: (0x46C63E17, 19, 0x8E6E8F9A, 0x8E258FFE),
        40: (0x46C63E17, 19, 0x8F9A8E6E, 0x8E258FFE),
        42: (0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),
        44: (0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),
        46: (0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),
        48: (0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),
        50: (0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),
        52: (0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),
        54: (0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),
        56: (0x82439F67, 19, 0x8E6E8F9A, 0x8E258FAE),
        58: (0xE2C7FC0D, 19, 0x8F408FB0, 0x8F918F89),
        60: (0xE2C7FC0D, 19, 0x8F408FA0, 0x8F118FC9),
        62: (0xE2C7FC0D, 19, 0x8F408FA0, 0x8F118FC9),
        64: (0xE2C7FC0D, 19, 0x8F408FA0, 0x8F118FC9),
    }
    words = np.asarray(words, dtype=np.uint16)
    bits = []
    for at in range(16 * rate):
        pair = int(words[2 * (at // 32)]) | (int(words[2 * (at // 32) + 1]) << 16)
        bits.append((pair >> (31 - at % 32)) & 1)
    slots = np.empty(256, dtype=np.uint16)
    multiplier, rotation, mask0, mask1 = rows[rate]
    for pair in range(128):
        slot = 2 * pair + 1
        end = ((slot + 1) * rate) // 16
        codeword = 0
        for bit in range(16):
            at = (end - 16 + bit) % (16 * rate)
            codeword = (codeword << 1) | bits[at]
        product = (codeword * multiplier) & 0xFFFFFFFF
        rotated = ((product << rotation) | (product >> (32 - rotation))) & 0xFFFFFFFF
        decoded = []
        for halves in (product & mask0, rotated & mask1):
            lo = _half_to_float(halves & 0xFFFF)
            hi = _half_to_float((halves >> 16) & 0xFFFF)
            total = np.float16(np.float16(lo + hi))
            decoded.append(_half_to_bits(np.float16(total * np.float16(4096))))
        slots[2 * pair], slots[2 * pair + 1] = decoded
    tile = np.empty((16, 16), dtype=np.uint16)
    for lane in range(32):
        r0 = (lane % 4) * 2
        c0 = lane // 4
        for j in range(8):
            row = (r0, r0 + 1, r0 + 8, r0 + 9)[j % 4]
            tile[row, c0 + 8 * (j // 4)] = slots[8 * lane + j]
    return tile


def test_pair1_known_vector():
    assert decode_pair(0x1234, 32) == (0x3822, 0xB086)


@pytest.mark.parametrize("rate", PAIR1_RATES)
def test_pair1_tile_matches_independent_oracle(rate):
    rng = np.random.default_rng(1000 + rate)
    words = rng.integers(0, 1 << 16, size=rate, dtype=np.uint16)
    np.testing.assert_array_equal(decode_tile(words, rate), _oracle_tile(words, rate))


def _write_bank(path, *, pair_major=True, rate=36, metadata_width=4,
                switch=False, metadata=True):
    count, latent, width = 2, 128, 256
    rng = np.random.default_rng(44)
    canonical = rng.integers(0, 1 << 16,
                             size=(count, latent // 16, width // 16, rate), dtype=np.uint16)
    if switch:
        w1_base = "layers.0.mlp.switch_mlp.gate_proj.g0"
        w2_base = "layers.0.mlp.switch_mlp.down_proj.g0"
        meta_name = "layers.0.mlp.switch_mlp.pair1_meta"
    else:
        w1_base = "layers.0.experts.g0.w1"
        w2_base = "layers.0.experts.g0.w2"
        meta_name = "layers.0.experts.pair1_meta"
    stored = canonical
    name = w1_base + (".trellis_pm" if pair_major else ".trellis")
    if pair_major:
        stored = np.empty((count, width // 32, latent // 16, 2, rate), dtype=np.uint16)
        for expert, output_pair, input_tile, parity in np.ndindex(stored.shape[:4]):
            stored[expert, output_pair, input_tile, parity] = canonical[
                expert, input_tile, 2 * output_pair + parity]
    down = np.zeros((count, width // 16, latent // 16, rate), dtype=np.uint16)
    down_name = w2_base + (".trellis_pm" if pair_major else ".trellis")
    if pair_major:
        down_stored = np.empty((count, latent // 32, width // 16, 2, rate), dtype=np.uint16)
        for expert, output_pair, input_tile, parity in np.ndindex(down_stored.shape[:4]):
            down_stored[expert, output_pair, input_tile, parity] = down[
                expert, input_tile, 2 * output_pair + parity]
        down = down_stored
    tensors = {
        name: ({"dtype": "U16", "shape": list(stored.shape)}, stored.tobytes()),
        w1_base + ".suh": (
            {"dtype": "F16", "shape": [count, latent]},
            np.ones((count, latent), dtype=np.float16).tobytes()),
        w1_base + ".svh": (
            {"dtype": "F16", "shape": [count, width]},
            (-np.ones((count, width), dtype=np.float16)).tobytes()),
        down_name: ({"dtype": "U16", "shape": list(down.shape)}, down.tobytes()),
        w2_base + ".suh": (
            {"dtype": "F16", "shape": [count, width]},
            np.ones((count, width), dtype=np.float16).tobytes()),
        w2_base + ".svh": (
            {"dtype": "F16", "shape": [count, latent]},
            np.ones((count, latent), dtype=np.float16).tobytes()),
    }
    if metadata:
        tensors[meta_name] = (
            {"dtype": "U32", "shape": [1, metadata_width]},
            np.array([[count, width, rate, rate]], dtype=np.uint32)[:, :metadata_width].tobytes())
    write_safetensors(path, tensors, {"format": "stq", "codebook": "pair1"})
    return canonical, stored


def test_pair_major_tiles_preserve_every_tile_and_partial_ranges(tmp_path):
    path = tmp_path / "bank.safetensors"
    canonical, _ = _write_bank(path)
    with SafetensorsSource(path) as store:
        source = pair_major_tiles(store, "layers.0.experts.g0.w1.trellis_pm", canonical.shape)
        np.testing.assert_array_equal(source.values().numpy(), canonical.reshape(-1))
        size = canonical[0].size
        np.testing.assert_array_equal(source.values(size - 3, size + 5).numpy(),
                                      canonical.reshape(-1)[size - 3:size + 5])
        assert source.values(4, 4).numel() == 0


def test_add_stq_layer_converts_to_direct_artifact_tensors(tmp_path):
    source = tmp_path / "bank.safetensors"
    canonical, _ = _write_bank(source)
    model = Model({"text": {"config": {}, "resources": {}}})
    consumed = set()
    with SafetensorsSource(source) as store:
        add_stq_layer(model, store, "layers.0", "text/layers/0", 2, 128, 256, consumed)
    assert len(consumed) == 7
    output = tmp_path / "model.ninfer"
    convert(model, Recipe(model), output, device="cpu")
    with Artifact(output) as artifact:
        bindings = artifact.directory.bindings
        trellis = bindings["text/layers/0/experts/w1/trellis"]
        assert artifact.by_id[trellis["object"]].format == "uint16"
        assert artifact.read_object(trellis["object"]) == canonical.tobytes()
        assert artifact.by_id[bindings["text/layers/0/experts/w1/suh"]["object"]].format == "fp16"
        meta = bindings["text/layers/0/experts/pair1_meta"]
        assert artifact.by_id[meta["object"]].format == "int32"
        np.testing.assert_array_equal(
            np.frombuffer(artifact.read_object(meta["object"]), dtype=np.int32),
            np.array([2, 256, 36, 36], dtype=np.int32))


def test_pack_order_and_legacy_metadata(tmp_path):
    source = tmp_path / "bank.safetensors"
    canonical, _ = _write_bank(source, pair_major=False, rate=32, metadata_width=3)
    model = Model({"text": {"config": {}, "resources": {}}})
    with SafetensorsSource(source) as store:
        add_stq_layer(model, store, "layers.0", "text/layers/0", 2, 128, 256, set())
    output = tmp_path / "model.ninfer"
    convert(model, Recipe(model), output, device="cpu")
    with Artifact(output) as artifact:
        bindings = artifact.directory.bindings
        trellis = bindings["text/layers/0/experts/w1/trellis"]
        assert artifact.read_object(trellis["object"]) == canonical.tobytes()
        meta = bindings["text/layers/0/experts/pair1_meta"]
        np.testing.assert_array_equal(
            np.frombuffer(artifact.read_object(meta["object"]), dtype=np.int32),
            np.array([2, 256, 32, 32], dtype=np.int32))


def test_switch_names_and_synthesized_metadata(tmp_path):
    source = tmp_path / "bank.safetensors"
    canonical, _ = _write_bank(source, switch=True, metadata=False)
    model = Model({"text": {"config": {}, "resources": {}}})
    with SafetensorsSource(source) as store:
        add_stq_layer(model, store, "layers.0", "text/layers/0", 2, 128, 256, set())
    output = tmp_path / "model.ninfer"
    convert(model, Recipe(model), output, device="cpu")
    with Artifact(output) as artifact:
        bindings = artifact.directory.bindings
        trellis = bindings["text/layers/0/experts/w1/trellis"]
        assert artifact.read_object(trellis["object"]) == canonical.tobytes()
        meta = bindings["text/layers/0/experts/pair1_meta"]
        np.testing.assert_array_equal(
            np.frombuffer(artifact.read_object(meta["object"]), dtype=np.int32),
            np.array([2, 256, 36, 36], dtype=np.int32))


def test_stq_pack_checks_and_dense_codec_refusal():
    config = {
        "sushi_mistral5_pack": {"format": "mistral5_stq_v1", "pack_version": 1,
                                "expert_format": "pair1", "trunk_codec": "fast6_g1"},
        "expert_quant": {"format": "stq", "codebook": "pair1", "tile_order": "pair_major"},
    }
    assert stq_pack(config)
    config["sushi_mistral5_pack"]["expert_format"] = "stq"
    assert stq_pack(config)
    config["sushi_mistral5_pack"]["expert_format"] = "pair1"
    with pytest.raises(ValueError, match="BF16 dense"):
        require_dense_compatible(config)
    config["expert_quant"]["window"] = "16"
    assert stq_pack(config)
    config["expert_quant"]["tile_order"] = "pack"
    assert stq_pack(config)
    config["expert_quant"]["tile_order"] = "pair_major"
    assert stq_pack(config)
    config["expert_quant"]["window"] = 18
    with pytest.raises(ValueError, match="W16"):
        stq_pack(config)


def test_multi_group_bank_is_refused_before_conversion(tmp_path):
    source = tmp_path / "bank.safetensors"
    _write_bank(source)
    with SafetensorsSource(source) as store:
        # Add a second group name without touching the source file's payload semantics.
        store.weight_map["layers.0.experts.g1.w1.trellis"] = source
        model = Model({"text": {"config": {}, "resources": {}}})
        with pytest.raises(ValueError, match="one expert group"):
            add_stq_layer(model, store, "layers.0", "text/layers/0", 2, 128, 256, set())


def test_gguf_frame_rejects_stq_pack(tmp_path):
    (tmp_path / "params.json").write_text(json.dumps({
        "sushi_mistral5_pack": {"format": "mistral5_stq_v1", "pack_version": 1,
                                "expert_format": "pair1"},
        "expert_quant": {"format": "stq", "codebook": "pair1"},
    }))
    with pytest.raises(ValueError, match="safetensors converter"):
        mistral5.frame(tmp_path)


def test_stq_frame_marks_text_metadata(tmp_path, monkeypatch):
    config = {
        "hybrid_layer_pattern": "M-M*E", "n_layers": 5, "dim": 256,
        "hidden_dim": 512, "vocab_size": 40, "n_heads": 2, "head_dim": 32,
        "dsa": {"head_dim": 32, "n_heads": 4},
        "gdp": {"n_qk_heads": 5, "qk_head_dim": 8, "v_head_dim": 4},
        "residual": {"wide_residual": {"num_residuals": 3,
                                       "retention": {"max_forget": .1}}},
        "moe": {"num_experts": 6, "num_experts_per_tok": 2, "expert_latent_dim": 64,
                "expert_hidden_dim": 256, "router_bias_space": "score",
                "shortcut_moe_pos1": True, "renorm_strategy": "NORMALIZED_SIGMOID"},
        "ffn_type": "squared_relu", "nope": "nope",
        "converted": {"PackMxfp4RoutedExperts": True},
        "vision_encoder": {}, "mtp": {},
        "sushi_mistral5_pack": {"format": "mistral5_stq_v1", "pack_version": 1,
                                "expert_format": "pair1"},
        "expert_quant": {"format": "stq", "codebook": "pair1"},
    }
    (tmp_path / "params.json").write_text(json.dumps(config))
    (tmp_path / "tekken.json").write_text("{}")
    monkeypatch.setattr(mistral5, "geometry", lambda _: "Nano")
    monkeypatch.setattr(mistral5, "tekken_resources", lambda *_: {})
    _, model, stq = mistral5._frame(tmp_path, ("text",), True)
    assert stq
    assert model.components["text"]["config"]["stq"] == {
        "experts": "pair1_w16", "tile_order": "pack"}
