"""STQ matrices of an OrbitQuant calibration in place of what a recipe gives them, in every family
(tools/convert/orbitquant.py add_orbitquant)."""

from __future__ import annotations

import json
import re

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

from safetensors.torch import save_file

from tests.convert import test_flint, test_gemma4, test_muse_glimmer
from tests.convert.test_qwen4_exp import _tiny_config
from tools.artifact.formats import TRELLIS_FORMATS
from tools.artifact.reader import Artifact
from tools.artifact.schema import TensorSpec, binding_parts
from tools.convert import qwen3_5
from tools.convert.__main__ import main
from tools.convert.methods import MethodInput, PrepareRequest
from tools.convert.model import Model, Parameter
from tools.convert.orbitquant import add_orbitquant
from tools.convert.proposal import add_official_proposal
from tools.convert.qwen4_exp import build_model
from tools.convert.recipe import Recipe
from tools.convert.sources.logical import array_source
from tools.convert.sources.orbitquant import StqFolder
from tools.convert.sources.safetensors import SafetensorsSource

FORMATS = {item.rate: item for item in TRELLIS_FORMATS.values()}
H, W, EXPERTS, VOCAB, HEAD, TOWER = 256, 64, 6, 48, 64, 32  # of the Qwen4 model
EXPERT = re.compile(r"(.+)/(gate_up|gate|up|down|w1|w2)")


def stq_folder(folder, matrices, banks, seed=9, **metadata):
    """An OrbitQuant folder of random tiles: `matrices` name: (rows, columns, bits per 16 weights),
    `banks` a layer: ({bank: (an expert's rows, columns)}, the experts of each width)."""
    rng, tensors = np.random.default_rng(seed), {}

    def add(name, count, rows, columns, rate):
        shape = (count, rows // 16, 16 * FORMATS[rate].row_bytes(columns))
        tensors[name] = torch.from_numpy(rng.integers(0, 256, shape, dtype=np.uint8))

    norms = lambda *shape: torch.from_numpy(rng.uniform(.5, 1.5, shape)).bfloat16()
    for name, (rows, columns, rate) in matrices.items():
        add(f"{name}.codes_n{rate}", 1, rows, columns, rate)
        tensors[name + ".norms"] = norms(rows)
    for layer, (shapes, widths) in banks.items():
        for rate, held in widths.items():
            tensors[f"{layer}.experts_n{rate}"] = torch.tensor(held, dtype=torch.int32)
            for bank, (rows, columns) in shapes.items():
                add(f"{layer}.{bank}_codes_n{rate}", len(held), rows, columns, rate)
        for bank, (rows, _) in shapes.items():
            tensors[f"{layer}.{bank}_norms"] = norms(sum(map(len, widths.values())), rows)
    folder.mkdir()
    save_file(tensors, folder / "layers.safetensors",
              metadata={"format": "orbitquant-stq", "rotation": "rpbh", "rotation_seed": "0",
                        "tile_order": "output_major", "activation": "absmax_int8",
                        "block_size": "16", "rotation_rounds": "1"} | metadata)
    return tensors


def words(values):
    return values.contiguous().view(torch.uint8).numpy().reshape(-1)


class Rows:
    """The rows of an artifact's parameters."""

    def __init__(self, path):
        self.artifact = Artifact(path)
        self.bindings = self.artifact.directory.bindings

    def shape(self, name):
        parts = binding_parts(self.bindings[name], self.artifact.by_id)
        stored = self.artifact.by_id[parts[0][0]].shape
        if len(stored) != 2:
            return tuple(stored)
        return sum(last - first for _, first, last in (part[:3] for part in parts)) // stored[1], stored[1]

    def stq(self, name):
        """A parameter's widths, a row each, its tiles and its norms, its rows in turn."""
        rates, tiles, norms = [], [], []
        for part in binding_parts(self.bindings[name], self.artifact.by_id):
            item = self.artifact.by_id[part[0]]
            n, k = item.shape
            size = TRELLIS_FORMATS[item.format].row_bytes(k)
            data = np.frombuffer(self.artifact.read_object(item.id), np.uint8)
            first, last = part[1] // k, part[2] // k
            tiles.append(data[first * size:last * size])
            norms.append(data[-2 * n:].reshape(n, 2)[first:last].reshape(-1))
            rates += [TRELLIS_FORMATS[item.format].rate] * (last - first)
        return rates, np.concatenate(tiles), np.concatenate(norms)

    def bytes(self, name):
        """What a parameter of any format stores: whole objects and ranges of them."""
        out = []
        for part in binding_parts(self.bindings[name], self.artifact.by_id):
            item = self.artifact.by_id[part[0]]
            out.append((item.format, tuple(part[1:3]), self.artifact.read_object(item.id)))
        return out


def qwen4_checkpoint(root, monkeypatch):
    """A random model of two layers, an MTP block and a Vision tower, whose matrices are whole tiles
    of 16 rows."""
    config = _tiny_config()
    config["architectures"] = ["Qwen4MoeForConditionalGeneration"]
    config["text_config"].update(
        model_type="qwen4_moe_text", hidden_size=H, vocab_size=VOCAB, num_attention_heads=2,
        num_key_value_heads=1, head_dim=HEAD, linear_num_key_heads=2, linear_key_head_dim=16,
        linear_num_value_heads=4, linear_value_head_dim=16, num_experts=EXPERTS,
        moe_intermediate_size=W, shared_expert_intermediate_size=W, hc_lowrank=32,
        indexer_n_heads=2, indexer_head_dim=16, ple_layer_ids=[], mtp_num_hidden_layers=1,
        mtp_use_dedicated_embeddings=False,
        mtp={"num_hidden_layers": 1, "hybrid": True, "layer_types": ["full_attention"],
             "rope_theta": 10000000, "num_experts": EXPERTS})
    config["text_config"]["rope_parameters"].update(mrope_section=[8, 4, 4])
    config["vision_config"] = {
        "depth": 2, "hidden_size": TOWER, "intermediate_size": 48, "num_heads": 2, "patch_size": 2,
        "temporal_patch_size": 2, "spatial_merge_size": 2, "num_position_embeddings": 16,
        "in_channels": 3, "hidden_act": "gelu_pytorch_tanh", "deepstack_visual_indexes": [],
        "out_hidden_size": H, "model_type": "qwen4_moe"}
    root.mkdir()
    (root / "config.json").write_text(json.dumps(config))
    for name, value in {"tokenizer.json": {"model": {"vocab": {str(i): i for i in range(6)}}},
                        "tokenizer_config.json": {}, "generation_config.json": {},
                        "preprocessor_config.json": {"patch_size": 2, "temporal_patch_size": 2,
                                                     "merge_size": 2},
                        "video_preprocessor_config.json": {"patch_size": 2, "temporal_patch_size": 2,
                                                           "merge_size": 2}}.items():
        (root / name).write_text(json.dumps(value))
    (root / "chat_template.jinja").write_text("{{ messages }}")
    # The tensors the converter names, of random values.
    shapes, add = {}, qwen3_5._Builder.add

    def record(self, name, store, source, shape, *, source_shape=None, **options):
        shapes[source] = tuple(source_shape or shape)
        add(self, name, store, source, shape, source_shape=source_shape, **options)

    save_file({"unused": torch.zeros(1)}, root / "model.safetensors")
    with monkeypatch.context() as patch, SafetensorsSource(root) as source:
        patch.setattr(qwen3_5._Builder, "add", record)
        build_model(source, components=("text", "mtp", "vision"))
    rng = np.random.default_rng(3)
    save_file({name: torch.from_numpy(rng.normal(size=shape).astype(np.float32)).bfloat16()
               for name, shape in shapes.items()}, root / "model.safetensors")


def flint_release(root, monkeypatch):
    hf, gguf, _ = test_flint._release(root)
    return ["--model", str(hf), "--recipe", "flint_gguf", "--source", f"gguf={gguf}"], test_flint.EXPERTS


def mixed_flint_release(root, monkeypatch):
    """Whose gate and up banks are matrices of their own."""
    hf, gguf, _ = test_flint._release(root, up=test_flint.TYPE_Q4_0)
    return ["--model", str(hf), "--recipe", "flint_gguf", "--source", f"gguf={gguf}"], test_flint.EXPERTS


def gemma4_release(root, monkeypatch):
    hf, gguf, _ = test_gemma4._release(root)
    vision, *_ = test_gemma4._mmproj(root)
    return ["--model", str(hf), "--recipe", "gemma4_gguf", "--source", f"gguf={gguf}", "--source",
            f"vision={vision}", "--components", "text,vision"], test_gemma4.EXPERTS


def muse_release(root, monkeypatch):
    test_muse_glimmer._write_release(root / "release")
    test_muse_glimmer._write_drafter(root / "drafter")
    return ["--model", str(root / "release"), "--recipe", "muse_glimmer_nvfp4", "--source",
            f"dflash2={root / 'drafter'}", "--components", "text,vision,dflash2"], 0


def qwen4_release(root, monkeypatch):
    qwen4_checkpoint(root / "model", monkeypatch)
    return ["--model", str(root / "model"), "--recipe", "qwen3_8_flash_next_hc8", "--components",
            "text,mtp,vision"], EXPERTS


@pytest.mark.parametrize("release", [flint_release, mixed_flint_release, gemma4_release, muse_release,
                                     qwen4_release])
def test_every_family_takes_a_folder(tmp_path, monkeypatch, release):
    """Every matrix of whole tiles and every routed expert comes from the folder bit for bit, beside
    the tables of its input; what the folder lacks stays as the recipe has it."""
    pytest.importorskip("orbitquant")
    arguments, experts = release(tmp_path, monkeypatch)
    main([*arguments, "--device", "cpu", "--out", str(tmp_path / "plain.ninfer")])
    plain = Rows(tmp_path / "plain.ninfer")
    used = {use["parameter"] for use in plain.artifact.directory.uses}
    matrices, banks = {}, {}
    for number, name in enumerate(sorted(plain.bindings)):
        shape = plain.shape(name)
        if len(shape) != 2 or any(size % 16 for size in shape) or not (
                name in used or name.endswith("/token_embedding")):
            continue
        expert = EXPERT.fullmatch(name)
        layer, bank = expert.groups() if expert else ("", "")
        if single := re.fullmatch(r"(.+/moe)/experts/0", layer):
            banks.setdefault(single[1], {})[bank] = shape
        elif re.search(r"/moe$|/experts$", layer):
            banks.setdefault(layer, {})[bank] = (shape[0] // experts, shape[1])
        elif "/moe/experts/" not in name:
            matrices[name] = (*shape, (48, 80, 80)[number % 3])
    kept = matrices.popitem()[0]
    split = {32: [0, *range(3, experts)], 44: [2], 64: [1]} if experts else {}
    folder = {}
    for layer, shapes in banks.items():
        if "gate" in shapes:  # which one bank holds in front of up
            (rows, columns), _ = shapes.pop("gate"), shapes.pop("up")
            shapes["gate_up"] = (2 * rows, columns)
        folder[layer] = (shapes, split)
    assert bool(folder) == bool(experts) and len(matrices) > 5
    stored = stq_folder(tmp_path / "stq", matrices, folder)
    main([*arguments, "--device", "cpu", "--source", f"orbitquant={tmp_path / 'stq'}", "--out",
          str(tmp_path / "stq.ninfer")])
    rows = Rows(tmp_path / "stq.ninfer")
    for name, (count, _, rate) in matrices.items():
        rates, tiles, norms = rows.stq(name)
        assert rates == [rate] * count, name
        assert np.array_equal(tiles, words(stored[f"{name}.codes_n{rate}"])), name
        assert np.array_equal(norms, words(stored[name + ".norms"])), name
    based = {(use["parameter"], use["input"]) for use in rows.artifact.directory.uses
             if "rpbh_signs" in use.get("auxiliaries", {})}
    assert {name for name in matrices} <= {name for name, _ in based}
    for layer, (shapes, widths) in folder.items():
        single = f"{layer}/experts/0/gate_up" in rows.bindings
        assert not {f"{layer}/gate", f"{layer}/up", f"{layer}/experts/0/gate"} & set(rows.bindings)
        for bank, (count, _) in shapes.items():
            held = ([rows.stq(f"{layer}/experts/{expert}/{bank}") for expert in range(experts)]
                    if single else [rows.stq(f"{layer}/{bank}")])
            place = {expert: (rate, at) for rate, those in widths.items()
                     for at, expert in enumerate(those)}
            want = [(*place[expert], expert) for expert in range(experts)]
            assert sum((item[0] for item in held), []) == [rate for rate, *_ in want
                                                           for _ in range(count)]
            assert np.array_equal(np.concatenate([item[1] for item in held]), np.concatenate(
                [words(stored[f"{layer}.{bank}_codes_n{rate}"][at]) for rate, at, _ in want]))
            assert np.array_equal(np.concatenate([item[2] for item in held]),
                                  words(stored[f"{layer}.{bank}_norms"]))
            assert (f"{layer}/experts/0/{bank}" if single else f"{layer}/{bank}") in {
                name for name, _ in based}
    rest = set(plain.bindings) & set(rows.bindings) - set(matrices) - {
        f"{layer}/{bank}" for layer, (shapes, _) in folder.items() for bank in shapes}
    assert kept in rest
    for name in rest:
        if any(name.startswith(layer + "/experts/") for layer in folder):
            continue
        before, after = plain.bytes(name), rows.bytes(name)
        # A matrix that shared an object with one of the folder's has one of its own.
        assert before == after or (plain.shape(name) == rows.shape(name) and before[0][1:] != after[0][1:]
                                   and {part[0] for part in before} == {part[0] for part in after}), name


def small_model():
    """A model with a padded vocabulary and a copy of its head that drafts."""
    values = lambda *shape: array_source(torch.randn(shape).bfloat16(), "values")
    model = Model({"text": {"config": {}, "resources": {}, "proposal": {"rows": 48}}})
    for name, shape, inputs in (
            ("text/token_embedding", (256, 64), ()), ("text/output/weight", (256, 64), ("text/hidden",)),
            ("text/layers/0/query", (32, 64), ("text/x",)), ("text/layers/0/key", (32, 64), ("text/x",)),
            ("text/layers/0/value", (32, 64), ("text/x",)), ("text/layers/0/table", (32, 64), ()),
            ("proposal/head", (256, 64), ("text/hidden",))):
        model.add(Parameter(name, shape, values(*shape), inputs=inputs))
    return model


def test_padding_groups_and_the_drafting_head(tmp_path, capsys):
    pytest.importorskip("orbitquant")
    stored = stq_folder(tmp_path / "stq", {
        "text/token_embedding": (208, 64, 80), "text/output/weight": (208, 64, 80),
        "text/layers/0/query": (32, 64, 48), "text/layers/0/key": (32, 64, 80),
        "text/layers/0/value": (32, 64, 80), "vision/fc": (32, 64, 48)}, {})
    model = small_model()
    recipe = Recipe(model)
    recipe.group(["text/layers/0/query", "text/layers/0/key", "text/layers/0/value"])
    with StqFolder(tmp_path / "stq") as folder:  # whose vision/fc is of a component left out
        add_orbitquant(recipe, folder)
        table = recipe.selections["text/token_embedding"][0].source.read_encoded(192, 256)
    assert np.array_equal(words(table.scales)[:32], words(stored["text/token_embedding.norms"])[-32:])
    assert not table.scales[16:].any() and not table.codes[16:].any()
    assert model.parameters["text/token_embedding"].inputs == ("text/token_row",)
    assert "left out 1 STQ matrices" in capsys.readouterr().out
    # Neighbours of one width stay one object; a head this narrow drafts without its copy.
    assert recipe.explicit_groups == [(("text/layers/0/key", "text/layers/0/value"), None)]
    assert "proposal/head" not in model.parameters and "proposal" not in model.components["text"]


@pytest.mark.parametrize("head_rate,rate", [(80, 48), (32, 32)])
def test_an_stq_head_drafts_with_rows_of_its_own(tmp_path, head_rate, rate):
    """--proposal beside an STQ head: the original rows of the listed tokens in tiles of at most 3
    bits, in the basis of the head's inputs."""
    pytest.importorskip("orbitquant")
    from orbitquant.codebooks.stq import decode_stq
    from orbitquant.rotations import get_rpbh_rotation

    vocab, k, rows = 64, 64, 32
    head = torch.randn(vocab, k, generator=torch.Generator().manual_seed(3)).bfloat16()
    model = Model({"text": {"config": {"vocab_size": vocab}}, "mtp": {"config": {}, "target": "text"}},
                  token_count=vocab)
    model.add(Parameter("text/output_head", (vocab, k), array_source(head, "head"),
                        inputs=("text/final_hidden", "mtp/final_hidden")))
    recipe = Recipe(model)
    stq_folder(tmp_path / "stq", {"text/output_head": (vocab, k, head_rate)}, {})
    ranking = tmp_path / "ranking.i64"
    np.random.default_rng(5).permutation(vocab).astype("<i8").tofile(ranking)
    with StqFolder(tmp_path / "stq") as folder:
        add_orbitquant(recipe, folder)
        add_official_proposal(recipe, ranking=ranking, rows=rows)
    ids = model.parameters["proposal/token_ids"].source.values().tolist()
    selection, = recipe.selections["proposal/head"]
    use = ("proposal/head", "mtp/final_hidden")
    assert selection.format == FORMATS[rate].name and recipe.policies[use] == "AllowA8"
    tables = {key: value for key, value in recipe.auxiliary_overrides.items() if key[:2] == use}
    assert {key[2]: value for key, value in tables.items()} == {
        key[2]: value for key, value in recipe.auxiliary_overrides.items()
        if key[:2] == ("text/output_head", "mtp/final_hidden")}

    class Output:
        tiles, norms = [], []

        def note_error(self, *_):
            pass

        def write_codes(self, begin, codes, norms):
            assert begin == 16 * len(self.tiles) and codes.shape == (16, FORMATS[rate].row_bytes(k))
            self.tiles.append(codes.reshape(-1))
            self.norms.append(norms)

    output = Output()
    source = model.parameters["proposal/head"].source
    selection.method(PrepareRequest(
        TensorSpec("proposal", (rows, k), selection.format, "trellis_tiles_m16_v1"),
        (MethodInput("proposal/head", source, (use,)),), {use: "AllowA8"}, {}, "cpu", 16, tables,
    )).produce(output)
    bits = rate // 16
    codes = decode_stq(torch.cat(output.tiles), bits=bits, out_features=rows, in_features=k)
    stored = codes.float() * torch.cat(output.norms).float()[:, None] * k**-0.5
    rotation = get_rpbh_rotation(k, seed=0, block_size=16)
    wanted = head[ids].float()[:, rotation.permutation] * rotation.signs
    block = torch.ones(1, 1)
    while len(block) < 16:
        block = torch.cat((torch.cat((block, block), 1), torch.cat((block, -block), 1)))
    wanted = (wanted.reshape(-1, 4, 16) @ block / 4).reshape(rows, k)
    assert ((stored - wanted).norm() / wanted.norm()) ** 2 < {2: 0.1, 3: 0.03}[bits]


def test_what_stands_beside_stq_is_an_object_a_matrix(tmp_path):
    pytest.importorskip("orbitquant")
    stq_folder(tmp_path / "stq", {"text/layers/0/query": (32, 64, 48)}, {})
    recipe = Recipe(small_model())
    recipe.group(["text/layers/0/query", "text/layers/0/key", "text/layers/0/value"])
    with StqFolder(tmp_path / "stq") as folder:
        add_orbitquant(recipe, folder)
    assert recipe.explicit_groups == []


def test_products_that_declare_no_input(tmp_path):
    """Mistral 5 keeps the release's names; the engine reads each product's basis at NAME/input."""
    pytest.importorskip("orbitquant")
    model = Model({"text": {"config": {}, "resources": {}}})
    names = ("text/tok_embeddings/weight", "text/layers/0/attention/wq/weight")
    for name in names:
        model.add(Parameter(name, (32, 64), array_source(torch.randn(32, 64).bfloat16(), "values")))
    stq_folder(tmp_path / "stq", {name: (32, 64, 80) for name in names}, {})
    recipe = Recipe(model)
    with StqFolder(tmp_path / "stq") as folder:
        add_orbitquant(recipe, folder)
    assert [model.parameters[name].inputs for name in names] == [
        ("text/token_row",), (names[1] + "/input",)]


@pytest.mark.parametrize("matrices, message", [
    ({"text/layers/7/query": (32, 64, 48)}, "no matrix of this model"),
    ({"layers/0/query": (32, 64, 48)}, "names no component"),
    ({"text/layers/0/table": (32, 64, 48)}, "takes no input"),
    ({"text/layers/0/query": (48, 64, 48)}, "does not hold"),
    ({"text/layers/0/query": (32, 128, 48)}, "does not hold")])
def test_folders_that_do_not_fit(tmp_path, matrices, message):
    pytest.importorskip("orbitquant")
    stq_folder(tmp_path / "stq", matrices, {})
    with StqFolder(tmp_path / "stq") as folder, pytest.raises(ValueError, match=message):
        add_orbitquant(Recipe(small_model()), folder)


def test_a_folder_of_experts_alone(tmp_path):
    stq_folder(tmp_path / "experts", {}, {"text/layers/1/moe": ({"gate_up": (32, 16), "down": (16, 16)},
                                                                {32: [0, 2], 48: [1]})})
    with StqFolder(tmp_path / "experts") as folder:
        assert folder.matrices() == [] and folder.expert_layers() == ["text/layers/1/moe"]
    save_file({"text/layers/0/query.codes_n48": torch.zeros(2, 768, dtype=torch.uint8)},
              tmp_path / "experts" / "bare.safetensors",
              metadata={"format": "orbitquant-stq", "rotation": "rpbh", "rotation_seed": "0",
                        "tile_order": "output_major", "activation": "absmax_int8",
                        "block_size": "16", "rotation_rounds": "1"})
    with pytest.raises(ValueError, match="has no norms"):
        StqFolder(tmp_path / "experts")
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="no STQ matrices"):
        StqFolder(tmp_path / "empty")


def test_a_folder_has_one_rotation(tmp_path):
    stq_folder(tmp_path / "stq", {"text/layers/0/query": (32, 64, 48)}, {}, rotation="hadamard")
    with pytest.raises(ValueError, match="rotation"):
        StqFolder(tmp_path / "stq")


def test_a_slice_takes_its_own_layers(tmp_path, monkeypatch):
    pytest.importorskip("orbitquant")
    qwen4_checkpoint(tmp_path / "model", monkeypatch)
    shapes = {"gate_up": (2 * W, H), "down": (H, W)}
    stq_folder(tmp_path / "stq", {"text/layers/0/gdn/z": (64, H, 80), "mtp/fc_hidden": (H, H, 64)},
               {"text/layers/0/moe": (shapes, {32: list(range(EXPERTS))}),
                "text/layers/1/moe": (shapes, {40: list(range(EXPERTS))})})
    main(["--model", str(tmp_path / "model"), "--recipe", "qwen3_8_flash_next_hc8", "--source",
          f"orbitquant={tmp_path / 'stq'}", "--device", "cpu", "--components", "text", "--layers",
          "1..2", "--out", str(tmp_path / "slice.ninfer")])
    rows = Rows(tmp_path / "slice.ninfer")
    assert set(rows.stq("text/layers/0/moe/experts/5/down")[0]) == {40}
    assert not any(name.startswith("mtp") for name in rows.bindings)
