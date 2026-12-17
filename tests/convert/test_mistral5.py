"""Exact conversion of Mistral's adjacent-channel MXFP4 blocks, including expert boundaries."""

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from tools.convert.coded_bf16 import decode
from tools.artifact.formats import BF16_C12_G256
from tools.convert.mistral5 import configure, draft_head, expert_bank, pack_mxfp4
from tools.convert.model import Model, Parameter
from tools.convert.recipe import Recipe
from tools.convert.sources.logical import array_source
from tools.convert.sources.safetensors import SafetensorsSource


def test_stored_experts(tmp_path):
    count, rows, cols = 3, 5, 768
    rng = np.random.default_rng(42)
    raw = rng.integers(0, 256, (count * rows, cols // 2), dtype=np.uint8)
    scales = rng.integers(108, 132, (count * rows, cols // 32), dtype=np.uint8)
    path = tmp_path / "test.safetensors"
    fields = {}
    for expert in range(count):
        prefix = f"layers.5.experts.{expert}.w1"
        part = slice(expert * rows, (expert + 1) * rows)
        fields[prefix + ".weight"] = torch.from_numpy(raw[part])
        fields[prefix + ".weight_scale"] = torch.from_numpy(scales[part])
    save_file(fields, path)
    codes = np.stack((raw % 16, raw // 16), axis=-1).reshape(len(raw), cols)
    magnitude = np.array([0, .5, 1, 1.5, 2, 3, 4, 6], np.float32)
    reference = np.ldexp(np.where(codes < 8, 1, -1) * magnitude[codes % 8],
                         scales.astype(np.int32).repeat(32, axis=1) - 127)
    consumed = set()
    with SafetensorsSource(path) as store:
        source = expert_bank(store, "layers.5", "w1", count, rows, cols, consumed)
        assert consumed == set(fields)
        np.testing.assert_array_equal(source.values(19, 13 * cols + 1), reference.ravel()[19:13 * cols + 1])
        blocks = source.read_encoded(2, 13).codes.numpy().reshape(11, -1, 17)
        np.testing.assert_array_equal(blocks[..., 0], scales[2:13])
        unpacked = np.concatenate((blocks[..., 1:] % 16, blocks[..., 1:] // 16), axis=-1)
        np.testing.assert_array_equal(unpacked.reshape(11, cols), codes[2:13])


def test_draft_head():
    rng = np.random.default_rng(7)
    head = rng.normal(0, .02, (6, 96)).astype(np.float32)
    head[2, 32:64] = 0
    source = draft_head(array_source(torch.from_numpy(head).to(torch.bfloat16), "head"))
    stored = torch.from_numpy(head).to(torch.bfloat16).to(torch.float32).numpy().reshape(6, 3, 32)
    blocks = source.read_encoded(1, 6).codes.numpy().reshape(5, 3, 18)
    for row in range(5):
        for group in range(3):
            x = stored[row + 1, group].astype(np.float64)
            scale = np.frombuffer(blocks[row, group, :2].tobytes(), "<f2")[0].astype(np.float64)
            codes = np.concatenate((blocks[row, group, 2:] % 16, blocks[row, group, 2:] // 16))
            assert abs(scale) == abs(np.float16(np.abs(x).max() / 8))
            decoded = scale * (codes.astype(np.float64) - 8)
            # The value opposite the largest one saturates at seven steps.
            assert np.all(np.abs(decoded - x) <= abs(scale) * 1.001)
            np.testing.assert_array_equal(
                source.values((row + 1) * 96 + group * 32, (row + 1) * 96 + group * 32 + 32),
                decoded.astype(np.float32))


def test_invalid_blocks():
    codes = np.zeros((2, 48), dtype=np.uint8)
    with pytest.raises(ValueError, match="exponent"):
        pack_mxfp4(codes, np.zeros((2, 2), dtype=np.uint8))
    with pytest.raises(ValueError, match="reserved"):
        pack_mxfp4(codes, np.full((2, 3), 255, dtype=np.uint8))


def test_matrices_in_12_bits():
    rng = np.random.default_rng(3)
    def matrix(shape):
        return torch.from_numpy(rng.normal(0, .02, shape).astype(np.float32)).to(torch.bfloat16)
    wide = matrix((4, 512))
    wide[1, :9] = 0  # nine values below a block's range: no 12-bit form
    parameters = {"text/output/weight": matrix((6, 768)),
                  "mtp/layers/0/attention/wq/weight": matrix((3, 256)),
                  "text/layers/3/shared_experts/w2/weight": wide,
                  "text/layers/3/gate/weight": matrix((5, 256)),
                  "text/layers/3/routed_expert_down_proj/weight": matrix((2, 256)),
                  "text/tok_embeddings/weight": matrix((6, 256))}
    model = Model({"text": {"config": {}, "resources": {}}})
    for name, values in parameters.items():
        model.add(Parameter(name, tuple(values.shape), array_source(values, name)))
    recipe = Recipe(model)
    configure(model, recipe)
    coded = {name for name, (selection,) in recipe.selections.items()
             if selection.format == BF16_C12_G256.name}
    assert coded == {"text/output/weight", "mtp/layers/0/attention/wq/weight"}
    for name in coded:
        (selection,) = recipe.selections[name]
        rows = selection.source.read_encoded(1, 3).codes.numpy()
        words = parameters[name].view(torch.int16).numpy().view(np.uint16)[1:3]
        np.testing.assert_array_equal(decode(rows, BF16_C12_G256), words)
