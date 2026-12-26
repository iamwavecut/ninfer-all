"""Hy4-Flash from OrbitQuant's files alone (tools/convert/hy4_flash_orbitquant.py)."""

from __future__ import annotations

import hashlib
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
from tools.artifact.reader import Artifact
from tools.artifact.schema import binding_parts
from tools.convert.sources import engram_steps

ROOT = Path(__file__).resolve().parents[2]
ENGRAM_WIDTH, HEAD_ROWS = engram_steps.WIDTH, (31, 37, 41, 43)
LAYERS, MAPPED = 3, release.VOCAB - 2  # the checkpoint's token map ends before the vocabulary


def config() -> dict:
    """The converter test's model with a table of 96 values a row, in two of its layers."""
    source = release._hf_config()
    text = source["text_config"]
    text["engram_layer_ids"] = [2, 3]
    text["engram_n_embed_per_ngram"] = release.HEADS_PER_NGRAM * ENGRAM_WIDTH
    text["engram_seed"] = 0
    text["engram_layer_head_vocab_sizes"] = {"2": [[31, 37], [41, 43]], "3": [[41, 43], [31, 37]]}
    return source


def table_file(path: Path, layer: int, rows: int, heads: list[int], rng) -> None:
    """An engram-steps-1 file of random rows. Each of the eight codes has 64 symbols of 7 bits and
    then 128 of 8 bits, whose canonical codes are 0 to 63 and 128 to 255."""
    base = rng.integers(80, 85, 8).astype(np.uint8)
    values = np.zeros((8, 256), np.float32)
    values[:, :192] = np.sort(rng.normal(size=(8, 192)).astype(np.float32), axis=1)
    starts = np.cumsum([0, *heads[:-1]])
    entries, data = [], bytearray()
    for first in range(0, rows, engram_steps.GROUP):
        entry = bytearray(len(data).to_bytes(5, "little"))
        for row in range(first, min(rows, first + engram_steps.GROUP)):
            if row % 29 == 3:  # 96 FP8 E4M3 codes, none of them NaN
                entry.append(63)
                data += (rng.integers(1, 120, ENGRAM_WIDTH) + 128 * rng.integers(0, 2, ENGRAM_WIDTH)
                         ).astype(np.uint8).tobytes()
                continue
            head = int(np.searchsorted(starts, row, side="right")) - 1
            level = int(rng.integers(0, 4))
            table = head // release.HEADS_PER_NGRAM * 4 + level
            bits = "".join(f"{s:07b}" if s < 64 else f"{s + 64:08b}"
                           for s in rng.integers(0, 192, ENGRAM_WIDTH))
            code = int(bits.ljust(-(-len(bits) // 8) * 8, "0"), 2).to_bytes(-(-len(bits) // 8), "big")
            entry.append(level << 6 | len(code) - int(base[table]))
            data += code
        entries.append(bytes(entry.ljust(engram_steps.ENTRY, b"\0")))
    lengths = np.zeros((8, 256), np.uint8)
    lengths[:, :64], lengths[:, 64:192] = 7, 8
    tensors = {
        "rows": np.frombuffer(bytes(data) + bytes(8), np.uint8),
        "index": np.frombuffer(b"".join(entries), np.uint8).reshape(-1, engram_steps.ENTRY),
        "code_lengths": lengths, "values": values, "base": base,
        "head_offsets": starts.astype(np.int64),
    }
    save_file({name: torch.from_numpy(np.array(value)) for name, value in tensors.items()},
              path / f"engram-layer-{layer}.safetensors",
              {"format": "engram-steps-1", "layer": str(layer)})


def build(tmp_path: Path, *, rate: int = 80, expert_rates: tuple[int, ...] = (32,), seed: int = 5,
          scale: float = 1.0) -> tuple[Path, Path]:
    """A release folder and OrbitQuant's folder of a random three-layer model. The matrices have
    `rate` bits per 16 weights, the experts of a layer take `expert_rates` in turn."""
    from orbitquant.rotations import get_rpbh_rotation

    hf, _, _ = release._build_synthetic_release(tmp_path)
    (hf / "config.json").write_text(json.dumps(config()))
    folder = tmp_path / "orbitquant"
    folder.mkdir()
    rng = np.random.default_rng(seed)
    r = release
    h, hc = r.HIDDEN, r.HC

    def bf16(*shape, sigma=0.02):
        return torch.from_numpy(rng.normal(0, sigma, shape).astype(np.float32)).to(torch.bfloat16)

    def ones(*shape):
        return torch.ones(shape, dtype=torch.bfloat16)

    def packed(rows, k, norm=1.0):
        return {f"codes_n{rate}": torch.from_numpy(
                    rng.integers(0, 256, (rows // 16, k // 16 * 2 * rate), dtype=np.uint8)),
                "norms": (torch.from_numpy(rng.uniform(0.8, 1.2, rows).astype(np.float32)) * norm
                          * scale).to(torch.bfloat16)}

    def store(target, name, *shape, norm=1.0):
        target.update({f"{name}.{key}": value for key, value in packed(*shape, norm).items()})

    rest, trunk = {}, [{} for _ in range(LAYERS)]
    rest["model.norm.weight"] = ones(h)
    for name, shape in (("fn", (hc, hc * h)), ("base", (hc,)), ("scale", (1,))):
        rest[f"model.hc_head.hc_head_{name}"] = bf16(*shape)
    for i in range(LAYERS):
        p, q, heads = f"model.layers.{i}.", f"layers.{i}.", (4, 4, 8)[i]
        for site in ("attn", "mlp"):
            for name, shape in (("fn", (2 * hc, hc * h)), ("base", (2 * hc,)), ("scale", (2,))):
                rest[f"{p}hc_{site}_layer.hc_pre.hc_{name}"] = bf16(*shape)
        after = "mlp.post_fc2_norm" if i == 0 else "mlp.combine_output_norm"
        for name in ("input_layernorm", "self_attn.post_proj_norm", "post_attention_layernorm", after):
            rest[f"{p}{name}.weight"] = ones(h)
        a, qk = p + "self_attn.", r.QK_NOPE + r.QK_ROPE
        rest[a + "q_a_layernorm.weight"] = ones(r.Q_LORA)
        rest[a + "kv_a_layernorm.weight"] = ones(r.KV_LORA)
        rest[a + "kv_a_proj_with_mqa.weight"] = bf16(r.KV_LORA + r.QK_ROPE, h, sigma=h ** -0.5)
        rest[a + "learnable_sink_param"] = bf16(heads)
        for name, *shape in (("q_a_proj", r.Q_LORA, h), ("q_b_proj", heads * qk, r.Q_LORA),
                             ("kv_b_proj", heads * (r.QK_NOPE + r.V_DIM), r.KV_LORA),
                             ("gate_proj", heads * r.V_DIM, h), ("o_proj", h, heads * r.V_DIM)):
            store(trunk[i], f"{q}self_attn.{name}", *shape)
        if i < 2:
            x = a + "compressed_indexer."
            for name, *shape in (("query_projection.weight", r.N_IDX_HEAD * r.N_IDX, r.Q_LORA),
                                 ("token_key_projection.weight", r.N_IDX, h),
                                 ("head_weight_projection.weight", r.N_IDX_HEAD, h),
                                 ("key_value_projection.weight", r.N_IDX, r.N_IDX),
                                 ("key_gate_projection.weight", r.N_IDX, r.N_IDX),
                                 ("intra_group_ape", r.KPOOL, r.N_IDX)):
                rest[x + name] = bf16(*shape, sigma=shape[-1] ** -0.5)
            for name in ("token_key_norm", "key_norm"):
                rest[f"{x}{name}.weight"] = ones(r.N_IDX)
        if i > 0:
            e, columns = p + "engram_layer.", r.N_COLS * ENGRAM_WIDTH
            for c in range(hc):
                rest[f"{e}key_projs.{c}.weight"] = bf16(h, columns, sigma=columns ** -0.5)
                rest[f"{e}key_projs.{c}.bias"] = bf16(h)
                rest[f"{e}norm_key.{c}.weight"] = bf16(h) + 1
                rest[f"{e}norm_query.{c}.weight"] = bf16(h) + 1
                rest[f"{e}unified_per_hc_scales.{c}"] = bf16(h)
            rest[e + "value_proj.weight"] = bf16(h, columns, sigma=columns ** -0.5)
            rest[e + "value_proj.bias"] = bf16(h)
            rest[e + "unified_pre_gamma"] = bf16(h) + 0.5
            for c in range(r.N_COLS):
                rest[f"{e}lookup_per_head_norms.{c}.weight"] = bf16(ENGRAM_WIDTH) + 1
            table = np.arange(MAPPED, dtype=np.int32) % 300  # a dense range that tokens share
            rest[e + "lookup_table"] = torch.from_numpy(table.copy())
        if i == 0:
            for name, *shape in (("gate_proj", r.WIDTH, h), ("up_proj", r.WIDTH, h),
                                 ("down_proj", h, r.WIDTH)):
                store(trunk[i], f"{q}mlp.{name}", *shape)
        else:
            rest[p + "mlp.gate.weight"] = bf16(r.EXPERTS, h, sigma=h ** -0.5)
            rest[p + "mlp.gate.e_score_correction_bias"] = bf16(r.EXPERTS)
            for name, *shape in (("pre_expert_proj", r.EXP_LAT, h), ("post_expert_proj", h, r.EXP_LAT),
                                 ("shared_experts.gate_proj", r.EXP_FF, h),
                                 ("shared_experts.up_proj", r.EXP_FF, h),
                                 ("shared_experts.down_proj", h, r.EXP_FF)):
                store(trunk[i], f"{q}mlp.{name}", *shape)
    save_file(rest, folder / "rest.safetensors")
    named = {"format": "orbitquant-stq", "rotation": "rpbh", "rotation_seed": "0",
             "block_size": "paper", "tile_order": "output_major"}
    for i, tensors in enumerate(trunk):
        save_file(tensors, folder / f"trunk-cal5-layer-{i:02d}.safetensors", named)
    head, embed = {}, {}
    store(head, "lm_head", r.VOCAB, h)
    store(embed, "embed_tokens", r.VOCAB, h)
    save_file(head, folder / "trunk-cal5-head.safetensors")
    save_file(embed, folder / "embed.safetensors", named)

    rotation = get_rpbh_rotation(r.EXP_LAT, 0, "paper")
    metadata = {"format": "orbitquant-stq", "bits": "2", "activation_bits": "8", "rotation": "rpbh",
                "rotation_seed": "0", "block_size": "paper", "rotation_rounds": "auto",
                "tile_order": "output_major", "activation": "absmax_int8", "rounds": "1",
                "hadamard_block": str(rotation.block_size),
                "permutation_sha256": hashlib.sha256(
                    rotation.permutation.numpy().astype("<i4").tobytes()).hexdigest(),
                "signs_sha256": hashlib.sha256(
                    rotation.signs.numpy().astype("i1").tobytes()).hexdigest()}
    for i in range(1, LAYERS):
        tensors, mixed = {}, len(expert_rates) > 1
        for item in expert_rates:
            held = [e for e in range(r.EXPERTS) if expert_rates[e % len(expert_rates)] == item]
            if mixed:
                tensors[f"layers.{i}.experts_n{item}"] = torch.tensor(held, dtype=torch.int32)
            for bank, rows, k in (("gate_up", 2 * r.EXP_FF, r.EXP_LAT), ("down", r.EXP_LAT, r.EXP_FF)):
                tensors[f"layers.{i}.{bank}_codes" + (f"_n{item}" if mixed else "")] = torch.from_numpy(
                    rng.integers(0, 256, (len(held), rows // 16, k * item // 8), dtype=np.uint8))
        for bank, rows in (("gate_up", 2 * r.EXP_FF), ("down", r.EXP_LAT)):
            tensors[f"layers.{i}.{bank}_norms"] = torch.from_numpy(
                rng.uniform(0.8, 1.2, (r.EXPERTS, rows)).astype(np.float32) * scale).to(torch.bfloat16)
        save_file(tensors, folder / f"experts-layer-{i:02d}.safetensors", metadata)
    sizes = config()["text_config"]["engram_layer_head_vocab_sizes"]
    for i in (1, 2):
        heads = [size for order in sizes[str(i + 1)] for size in order]
        table_file(folder, i, sum(heads), heads, rng)
    return hf, folder


def convert(hf: Path, folder: Path, out: Path, components: str = "text,engram", **options):
    return subprocess.run(
        [sys.executable, "-m", "tools.convert", "--model", str(hf), "--recipe",
         "hy4_flash_orbitquant", "--source", f"orbitquant={folder}", "--components", components,
         "--out", str(out), "--device", "cpu"], cwd=ROOT, **options)


@pytest.mark.parametrize("rate, stored_format", [
    (80, "stq5_row_bf16"), (28, "stq1_75_row_bf16"), (54, "stq3_375_row_bf16")])
def test_every_tensor_is_stored_as_the_files_hold_it(tmp_path: Path, rate: int, stored_format: str):
    pytest.importorskip("orbitquant")
    from tools.convert.sources.safetensors import SafetensorsSource

    hf, folder = build(tmp_path, rate=rate)
    out = tmp_path / "hy41.ninfer"
    convert(hf, folder, out, check=True)
    r = release
    with Artifact(out) as reader, SafetensorsSource(folder / "rest.safetensors") as rest:
        directory = reader.directory

        def stored(name):
            parts = binding_parts(directory.bindings[name], reader.by_id)
            return reader.object(parts[0][0]), parts[0][1], parts[0][2]

        def rows(name, file, key, k, count):
            """A matrix's STQ rows are the file's tiles, then its norms."""
            target, first, last = stored(name)
            assert (target.format, target.layout) == (stored_format, "trellis_tiles_m16_v1")
            assert last - first == count * k
            payload, n = bytes(reader.read_object(target.id)), target.shape[0]
            begin = first // k
            with SafetensorsSource(folder / file) as store:
                tiles = store.read_flat(f"{key}.codes_n{rate}").numpy().tobytes()
                norms = store.read_flat(key + ".norms").view(torch.uint8).numpy().tobytes()
            row = k * rate // 128
            assert payload[begin * row:(begin + count) * row] == tiles
            at = len(payload) - 2 * n + 2 * begin
            assert payload[at:at + 2 * count] == norms

        head_rows = r.HEADS_SWA * (r.QK_NOPE + r.V_DIM)
        rows("text/token_embedding", "embed.safetensors", "embed_tokens", r.HIDDEN, r.VOCAB)
        rows("text/output_head", "trunk-cal5-head.safetensors", "lm_head", r.HIDDEN, r.VOCAB)
        layer = "trunk-cal5-layer-02.safetensors"
        rows("text/layers/2/attention/kv_b", layer, "layers.2.self_attn.kv_b_proj", r.KV_LORA,
             head_rows)
        rows("text/layers/2/attention/gate", layer, "layers.2.self_attn.gate_proj", r.HIDDEN,
             r.HEADS_SWA * r.V_DIM)
        rows("text/layers/2/moe/routed_down", layer, "layers.2.mlp.pre_expert_proj", r.HIDDEN,
             r.EXP_LAT)
        for name, theirs in (("gate", "gate_proj"), ("up", "up_proj")):
            rows(f"text/layers/2/moe/shared_{name}", layer, f"layers.2.mlp.shared_experts.{theirs}",
                 r.HIDDEN, r.EXP_FF)
        # One parent of the pair, whose products share a pass.
        assert stored("text/layers/2/moe/shared_gate")[0] == stored("text/layers/2/moe/shared_up")[0]
        assert "text/layers/2/attention/k_b" not in directory.bindings
        for parameter, used in (("text/token_embedding", "text/token_row"),
                                ("text/output_head", "text/final_hidden"),
                                ("text/layers/2/attention/kv_b",
                                 "text/layers/2/attention/kv_latent")):
            use = next(use for use in directory.uses
                       if (use["parameter"], use["input"]) == (parameter, used))
            assert set(use["auxiliaries"]) == {"rpbh_permutation", "rpbh_signs"}

        def values(name, dtype):
            return np.frombuffer(bytes(reader.read_object(stored(name)[0].id)), dtype)

        kept = rest.read_flat("model.layers.1.self_attn.kv_a_proj_with_mqa.weight")
        assert stored("text/layers/1/attention/kv_a_mqa")[0].format == "bf16"
        assert values("text/layers/1/attention/kv_a_mqa", np.uint8).tobytes() == \
            kept.view(torch.uint8).numpy().tobytes()
        engram = "model.layers.1.engram_layer."
        keys = [rest.read_flat(f"{engram}{name}.weight")
                for name in (*(f"key_projs.{c}" for c in range(r.HC)), "value_proj")]
        assert values("text/layers/1/engram/kv", np.uint8).tobytes() == \
            torch.cat(keys).view(torch.uint8).numpy().tobytes()
        gate = [rest.read_flat(f"{engram}norm_key.{c}.weight").float()
                * rest.read_flat(f"{engram}norm_query.{c}.weight").float() for c in range(r.HC)]
        np.testing.assert_array_equal(values("text/layers/1/engram/gate", np.float32),
                                      torch.cat(gate).numpy())


def test_the_table_keeps_its_files_words(tmp_path: Path):
    pytest.importorskip("orbitquant")
    from tools.convert.sources.safetensors import SafetensorsSource

    hf, folder = build(tmp_path)
    whole, model, table = (tmp_path / f"{name}.ninfer" for name in ("whole", "model", "table"))
    convert(hf, folder, whole, check=True)
    convert(hf, folder, model, "text", check=True)
    convert(hf, folder, table, "engram", check=True)
    with Artifact(whole) as one, Artifact(model) as text, Artifact(table) as other:
        configs = [reader.directory.components["engram"]["config"] for reader in (one, text, other)]
        assert configs[0] == configs[1] == configs[2]
        assert not any(name.startswith("engram/") for name in text.directory.bindings)
        digest, heads = hashlib.sha256(), {1: [31, 37, 41, 43], 2: [41, 43, 31, 37]}
        for name, theirs in (("table", "rows"), ("index", "index"), ("code_lengths", "code_lengths"),
                             ("values", "values"), ("base", "base")):
            expected = b""
            for layer in (1, 2):
                with SafetensorsSource(folder / f"engram-layer-{layer}.safetensors") as store:
                    expected += store.read_flat(theirs).view(torch.uint8).numpy().tobytes()
            for reader in (one, other):
                assert bytes(reader.read_object(
                    reader.directory.bindings[f"engram/{name}"]["object"])) == expected
            digest.update(expected)
        stored = configs[0]
        assert (stored["format"], stored["row_width"]) == ("engram_steps_1", 96)
        assert stored["table_sha256"] == digest.hexdigest()
        # Every layer begins at a whole group of 64 rows; 152 rows are three of them, less 40.
        assert (stored["layer_rows"], stored["rows"]) == ([152, 152], 192 + 152)
        hashed = one.directory.components["text"]["config"]["engram"]
        assert hashed["offsets"] == [[0, 31, 68, 109], [192, 233, 276, 307]]
        assert hashed["primes"] == [heads[1], heads[2]]
        assert hashed["total_rows"] == stored["rows"]
        # The model's own draw: NumPy's generator from the seed and the layer's number from one.
        bound = (2 ** 63 - 1) // 300 // 2
        for layer, drawn in zip((2, 3), hashed["multipliers"]):
            generator = np.random.default_rng(10007 * layer)
            assert drawn == (generator.integers(0, bound, 3) * 2 + 1).tolist()
        token_map = np.frombuffer(bytes(one.read_object("resource/text/engram_token_map")), "<i4")
        pad = release.VOCAB - 3
        # A token past the map counts as the pad token, which has no n-gram of its own.
        expected = [token % 300 for token in range(MAPPED)] + [pad % 300] * (release.VOCAB - MAPPED)
        expected[pad] = -1
        assert token_map.tolist() == expected and hashed["pad_id"] == pad % 300


def _rewritten(file: Path, change, metadata: dict | None = None) -> None:
    from safetensors.torch import load_file

    tensors = load_file(file)
    change(tensors)
    save_file(tensors, file, metadata)


def _second_width(tensors: dict) -> None:
    tensors["embed_tokens.codes_n32"] = tensors["embed_tokens.codes_n80"][:, ::5].clone()


@pytest.mark.parametrize("file, change, metadata, message", [
    ("trunk-cal5-layer-01.safetensors", lambda tensors: None, {"rotation_seed": "1"},
     "rotation_seed is '1', the experts have '0'"),
    ("embed.safetensors", lambda tensors: None, {"tile_order": "input_major"},
     "tile_order is 'input_major'"),
    ("embed.safetensors", _second_width, None, "needs codes of one known width, it has 2"),
    ("rest.safetensors",
     lambda tensors: tensors.pop("model.layers.2.mlp.gate.e_score_correction_bias"), None,
     "model.layers.2.mlp.gate.e_score_correction_bias"),
])
def test_files_that_would_make_a_wrong_model_are_refused(tmp_path: Path, file, change, metadata,
                                                         message):
    pytest.importorskip("orbitquant")
    hf, folder = build(tmp_path)
    _rewritten(folder / file, change, metadata)
    failed = convert(hf, folder, tmp_path / "x.ninfer", capture_output=True, text=True)
    assert failed.returncode != 0 and message in failed.stderr, failed.stderr[-600:]


def test_a_table_of_other_heads_is_refused(tmp_path: Path):
    pytest.importorskip("orbitquant")
    hf, folder = build(tmp_path)
    changed = config()
    changed["text_config"]["engram_layer_head_vocab_sizes"]["3"] = [[43, 41], [31, 37]]
    (hf / "config.json").write_text(json.dumps(changed))
    failed = convert(hf, folder, tmp_path / "x.ninfer", capture_output=True, text=True)
    assert failed.returncode != 0 and "its heads begin at other rows" in failed.stderr
