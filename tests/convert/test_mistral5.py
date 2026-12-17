"""Exact conversion of Mistral's adjacent-channel MXFP4 blocks, including expert boundaries."""

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from tools.convert.mistral5 import expert_bank, pack_mxfp4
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


def test_invalid_blocks():
    codes = np.zeros((2, 48), dtype=np.uint8)
    with pytest.raises(ValueError, match="exponent"):
        pack_mxfp4(codes, np.zeros((2, 2), dtype=np.uint8))
    with pytest.raises(ValueError, match="reserved"):
        pack_mxfp4(codes, np.full((2, 3), 255, dtype=np.uint8))
