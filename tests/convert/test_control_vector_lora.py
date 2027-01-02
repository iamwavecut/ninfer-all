import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from tools.convert import control_vector_lora as cv
from tools.convert.sources.gguf import GGUFFile, write_gguf
from tools.convert.sources.lora import LoraSource
from tools.convert.sources.safetensors import SafetensorsSource

LAYERS, WIDTH, EXPERTS = 5, 32, 4


def write_base(root: Path) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(7)
    tensors = {}
    for i in range(LAYERS):
        prefix = f"model.language_model.layers.{i}."
        mixer = "self_attn.o_proj" if i == 3 else "linear_attn.out_proj"
        for name, shape in ((mixer + ".weight", (WIDTH, 24)),
                            ("mlp.shared_expert.down_proj.weight", (WIDTH, 8)),
                            ("mlp.experts.down_proj", (EXPERTS, WIDTH, 8))):
            tensors[prefix + name] = torch.randn(shape, generator=generator).bfloat16()
    save_file(tensors, root / "model.safetensors")
    (root / "config.json").write_text(json.dumps({"text_config": {
        "num_hidden_layers": LAYERS, "hidden_size": WIDTH, "num_experts": EXPERTS}}))
    return tensors


def write_vector(path: Path, layers: range) -> dict[int, torch.Tensor]:
    generator = torch.Generator().manual_seed(11)
    vectors = {i: 3 * torch.nn.functional.normalize(torch.randn(WIDTH, generator=generator), dim=0)
               for i in layers}
    write_gguf(path, {"general.architecture": "controlvector"},
               [(f"direction.{i}", (WIDTH,), 0, v.numpy().tobytes()) for i, v in vectors.items()])
    return vectors


def removed(vectors: list[torch.Tensor]) -> torch.Tensor:
    """The orthogonal projector on the vectors' span, from the normal equations."""
    v = torch.stack(vectors, 1).double()
    return v @ torch.linalg.solve(v.T @ v, v.T)


@pytest.mark.parametrize("strength", (1.0, 1.5))
def test_both_files_hold_the_same_edit_of_every_writer(tmp_path: Path, monkeypatch,
                                                       strength: float) -> None:
    monkeypatch.setitem(cv.MODELS, (LAYERS, WIDTH, EXPERTS), "toy")
    tensors = write_base(tmp_path)
    vectors = write_vector(tmp_path / "v.gguf", range(2, LAYERS))
    cv.convert(tmp_path / "v.gguf", tmp_path, strength, 2, tmp_path / "lora", tmp_path / "d.gguf")
    with SafetensorsSource(tmp_path) as base, LoraSource(base, tmp_path / "lora") as merged, \
            GGUFFile(tmp_path / "d.gguf") as gguf:
        assert merged.updated == tuple(sorted(tensors))
        assert gguf.kv["adapter.type"] == "ninfer.direction"
        assert gguf.kv["general.architecture"] == "toy"
        for name, weight in tensors.items():
            layer = int(name.split(".")[3])
            # Layers 0 and 1 meet directions 2 and 3 first, the last layer its own alone.
            ahead = [vectors[i] for i in range(max(layer, 2), LAYERS)][:2]
            keep = torch.eye(WIDTH).double() - strength * removed(ahead)
            expected = keep @ weight.double()
            actual = merged.read_flat(name).double().reshape(weight.shape)
            torch.testing.assert_close(actual, expected, atol=4e-3, rtol=0)
            role = "ffn_output" if ".mlp." in name else "attn_output"
            basis = torch.tensor(gguf.read_direct(f"blk.{layer}.{role}.basis")).double()
            factor = torch.tensor(gguf.read_direct(f"blk.{layer}.{role}.strength")).double()
            assert basis.shape == (WIDTH, len(ahead))
            torch.testing.assert_close(torch.eye(WIDTH).double() - basis * factor @ basis.T, keep,
                                       atol=1e-5, rtol=0)


def test_refuses_directions_it_cannot_place(tmp_path: Path) -> None:
    write_base(tmp_path)
    write_vector(tmp_path / "far.gguf", range(4, LAYERS + 1))
    with pytest.raises(ValueError, match="is not a direction of a 5-layer model"):
        cv.convert(tmp_path / "far.gguf", tmp_path, 1.0, 2, tmp_path / "lora", None)
    # Tundra reads the lengths as strengths, and a vector that adds has lengths of its own.
    write_gguf(tmp_path / "lengths.gguf", {"general.architecture": "controlvector"},
               [(f"direction.{i}", (WIDTH,), 0, (i * torch.ones(WIDTH)).numpy().tobytes())
                for i in (2, 3)])
    with pytest.raises(ValueError, match="a strength per layer"):
        cv.convert(tmp_path / "lengths.gguf", tmp_path, 1.0, 2, tmp_path / "lora", None)
    write_vector(tmp_path / "v.gguf", range(2, LAYERS))
    with pytest.raises(ValueError, match="no direction adapter for this geometry"):
        cv.convert(tmp_path / "v.gguf", tmp_path, 1.0, 2, None, tmp_path / "d.gguf")
    assert not (tmp_path / "lora").exists() and not (tmp_path / "d.gguf").exists()


def test_a_repeated_direction_counts_once() -> None:
    first, second = torch.eye(WIDTH).double()[:2]
    edits = cv.bases({1: first, 2: first, 3: second}, LAYERS, 2)
    for layer, expected in enumerate(([first, second],) * 3 + ([second], [])):
        torch.testing.assert_close(
            edits[layer], torch.stack(expected, 1).float() if expected else torch.zeros(WIDTH, 0))


def test_writes_neither_file_when_the_weights_are_missing(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setitem(cv.MODELS, (LAYERS, WIDTH, EXPERTS), "toy")
    write_base(tmp_path)
    (tmp_path / "model.safetensors").unlink()
    write_vector(tmp_path / "v.gguf", range(2, LAYERS))
    with pytest.raises(ValueError, match="expected one of"):
        cv.convert(tmp_path / "v.gguf", tmp_path, 1.0, 2, tmp_path / "lora", tmp_path / "d.gguf")
    assert not (tmp_path / "lora").exists() and not (tmp_path / "d.gguf").exists()
