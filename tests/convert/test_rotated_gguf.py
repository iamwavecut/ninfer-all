"""Matrices stored over Hadamard-rotated inputs: the signs' three places, against naive products."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from tools.convert import gguf_blocks, rotated_gguf
from tools.convert.sources.gguf import (TYPE_PTQ1_0, TYPE_TQ1_0, TYPE_TQ2_0, GGUFFile,
                                        encode_ptq1_0, write_gguf)

TYPE_Q8_0 = 8
ROWS, COLUMNS = 6, 2048


def _hadamard(size: int) -> np.ndarray:
    i = np.arange(size)
    ones = np.bitwise_count(i[:, None] & i[None, :]).astype(np.int64)
    return np.where(ones % 2 == 0, 1.0, -1.0) / np.sqrt(size)


def _rotate(x: np.ndarray, signs: np.ndarray) -> np.ndarray:
    """What the Engine does to an activation: H diag(signs) x in every block of 1024 values."""

    return ((x * signs).reshape(-1, 1024) @ _hadamard(1024)).reshape(-1)


def _tq1_0(values: np.ndarray, scales: np.ndarray) -> bytes:
    """ggml's quantize_row_tq1_0 blocks of `[blocks, 256]` ternary values."""

    out = []
    for digits, scale in zip(values + 1, scales):
        at, block = 0, []
        for width, count in ((32, 5), (16, 5), (4, 4)):
            stage = digits[at:at + width * count].reshape(count, width)
            weights = 3 ** np.arange(4, 4 - count, -1)
            block += (((stage * weights[:, None]).sum(axis=0) * 256 + 242) // 243).tolist()
            at += width * count
        out.append(bytes(block) + scale.astype("<f2").tobytes())
    return b"".join(out)


def _tq2_0(values: np.ndarray, scales: np.ndarray) -> bytes:
    out = []
    for codes, scale in zip((values + 1).reshape(-1, 2, 4, 32), scales):
        packed = codes[:, 0] | codes[:, 1] << 2 | codes[:, 2] << 4 | codes[:, 3] << 6
        out.append(packed.astype(np.uint8).tobytes() + scale.astype("<f2").tobytes())
    return b"".join(out)


def _ptq1_0(values: np.ndarray, scales: np.ndarray) -> bytes:
    pairs = np.repeat(scales, 2).reshape(ROWS, -1)
    return encode_ptq1_0(values.reshape(ROWS, -1, 128), pairs).tobytes()


ENCODERS = {TYPE_TQ1_0: _tq1_0, TYPE_TQ2_0: _tq2_0, TYPE_PTQ1_0: _ptq1_0}


def _kv(mode: str, signs: np.ndarray, names=("w",)) -> dict:
    kv = {"general.architecture": "qwen35", **rotated_gguf.HEADER,
          "prism.hadamard.sign_mode": mode, "prism.hadamard.weight_names": list(names)}
    if mode != "identity":
        # A second width, which no matrix of the file has, stands first.
        kv |= {"prism.hadamard.sign_widths": [1024, COLUMNS],
               "prism.hadamard.sign_values": [1] * 1024 + signs.tolist()}
    return kv


@pytest.mark.parametrize("type_id", sorted(ENCODERS))
@pytest.mark.parametrize("mode", rotated_gguf.SIGN_MODES)
def test_the_engine_s_product_is_the_file_s(tmp_path, mode, type_id):
    rng = np.random.default_rng(type_id)
    values = rng.integers(-1, 2, size=(ROWS * COLUMNS // 256, 256))
    scales = rng.uniform(0.005, 0.02, size=len(values)).astype(np.float16)
    signs = rng.choice([-1, 1], size=COLUMNS)
    path = tmp_path / "w.gguf"
    write_gguf(path, _kv(mode, signs),
               [("w", (ROWS, COLUMNS), type_id, ENCODERS[type_id](values, scales))])
    stored = (values * scales.astype(np.float64)[:, None]).reshape(ROWS, COLUMNS)
    x = rng.normal(size=COLUMNS)
    ones = np.ones(COLUMNS)
    activation = {"identity": lambda: _rotate(x, ones), "explicit": lambda: _rotate(x, signs),
                  "explicit-post": lambda: _rotate(x, ones) * signs}[mode]()
    order = np.array([4, 0, 5, 2, 2])
    with GGUFFile(path) as gguf:
        rotation = rotated_gguf.read_rotation(gguf)
        source = gguf_blocks.text_reader(rotation)(gguf, "w", (len(order), COLUMNS),
                                                   lambda b, e: order[b:e])
        encoded = source.read_encoded(0, len(order))
        rows = source.rows(0, len(order)).double().numpy()
        assert encoded.format == "gguf_ptq1_0" and encoded.input_columns is None
        assert encoded.codes.shape == (len(order), COLUMNS // 128 * 28)
        assert torch.equal(source.read_encoded(1, 3).codes, encoded.codes[1:3])
        if type_id == TYPE_PTQ1_0 and mode != "explicit-post":
            raw = gguf.read_blocks("w", 0, ROWS)
            assert np.array_equal(encoded.codes.numpy(), raw[order]), "the stored bytes"
    engine = rows @ _rotate(x, rotation.signs[COLUMNS].numpy().astype(np.float64))
    assert np.allclose(engine, stored[order] @ activation, rtol=0, atol=1e-12)
    # Only signs change: every magnitude is the file's.
    assert np.array_equal(np.abs(rows), np.abs(stored[order]))


@pytest.mark.parametrize(("change", "message"), [
    ({"prism.hadamard.version": 2}, "version"),
    ({"prism.hadamard.block_size": 512}, "block_size"),
    ({"prism.hadamard.sign_mode": "other"}, "sign_mode"),
    ({"prism.hadamard.weight_names": []}, "empty"),
    ({"prism.hadamard.weight_names": ["absent"]}, "absent"),
    ({"prism.hadamard.sign_widths": [1024]}, "sign_values"),
    ({"prism.hadamard.sign_values": [2] * (1024 + COLUMNS)}, "sign_values"),
])
def test_other_rotations_are_refused(tmp_path, change, message):
    path = tmp_path / "w.gguf"
    blocks = _ptq1_0(np.zeros((ROWS * COLUMNS // 256, 256), dtype=np.int64),
                     np.ones(ROWS * COLUMNS // 256, dtype=np.float16))
    write_gguf(path, _kv("explicit", np.ones(COLUMNS, dtype=np.int64)),
               [("w", (ROWS, COLUMNS), TYPE_PTQ1_0, blocks)])
    with GGUFFile(path) as gguf:
        rotated_gguf.read_rotation(gguf)
        gguf.kv.update(change)
        with pytest.raises(ValueError, match=message):
            rotated_gguf.read_rotation(gguf)


def test_signs_behind_the_transform_need_ternary_values(tmp_path):
    path = tmp_path / "w.gguf"
    write_gguf(path, _kv("explicit-post", np.ones(COLUMNS, dtype=np.int64)),
               [("w", (1, COLUMNS), TYPE_Q8_0, bytes(COLUMNS // 32 * 34))])
    with GGUFFile(path) as gguf:
        with pytest.raises(ValueError, match="PTQ1_0, TQ1_0 and TQ2_0"):
            rotated_gguf.read_rotation(gguf)
