"""FP64 reference of Hy4-Flash's vision tower (the ViT and the projector into the text model) over a
llama.cpp `clip` GGUF with projector hy_v4_flash, and of its image preprocessing.

A transcription for golden values, independent of the engine's kernels: the patch projection with
its bias and the learned position grid resampled bilinearly (torch's interpolate at the scale (side
+ 0.1) / grid); per block x += attention(LN(x)) and x += MLP(LN(x)), LayerNorms with bias, separate
Q, K and V projections with bias, unmasked softmax attention with scale 1/sqrt(D) over the image's
patches, and the tanh-GELU MLP. The projector RMS-norms the patches, takes each 2 x 2 cell's values
in the order (channel, y, x), projects them with bias, applies the erf GELU and projects again with
bias. Every value is FP64 over the GGUF's values rounded to BF16 where the converter does so.

    python -m tools.reference.hy4_flash_vision --mmproj MMPROJ.gguf \\
        --patches patches.bin --grid W H --out reference.bin

`--patches` holds the engine's input, BF16 words [H * W, 3 * patch * patch], each patch's values
(channel, y, x) with x fastest and the patches row by row; `--out` receives the projector's rows
[H / 2 * W / 2, text hidden] as raw FP64 values.

`--image FILE` derives the patches from an image instead, as the release's image processor does
(needs Pillow): smart_resize, a Lanczos resize and the values (x / 255 - 0.5) / 0.5 rounded to BF16;
with `--patches` too, it prints how the two differ.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

from tools.convert.sources.gguf import GGUFFile

from .deepseek_v41_vision import bf16_words, gelu_erf, to_bf16_words


def gelu_tanh(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x ** 3)))


def axis(side: int, grid: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The two grid rows each of `side` samples lies between, and the second one's weight."""
    at = np.maximum((np.arange(side) + 0.5) / ((side + 0.1) / grid) - 0.5, 0.0)
    low = np.minimum(np.floor(at).astype(np.int64), grid - 1)
    return low, np.minimum(low + 1, grid - 1), np.clip(at - low, 0.0, 1.0)


def values(mmproj: GGUFFile, name: str) -> np.ndarray:
    """A tensor in FP64; Q8_0 rows are blocks of an FP16 scale and 32 INT8 codes."""
    info = mmproj.info(name)
    if info.type_name != "Q8_0":
        return mmproj.read_direct(name).astype(np.float64)
    blocks = np.frombuffer(bytes(mmproj.tensor_bytes(name)),
                           dtype=np.dtype([("scale", "<f2"), ("codes", "i1", 32)]))
    return (blocks["scale"].astype(np.float64)[:, None] * blocks["codes"]).reshape(info.shape)


def tower(mmproj: GGUFFile, patches: np.ndarray, grid_w: int, grid_h: int) -> np.ndarray:
    kv, v = mmproj.kv, "clip.vision."
    hidden, heads = int(kv[v + "embedding_length"]), int(kv[v + "attention.head_count"])
    eps, merge = float(kv[v + "attention.layer_norm_epsilon"]), int(kv[v + "spatial_merge_size"])
    d, n = hidden // heads, grid_w * grid_h
    if patches.shape[0] != n:
        raise ValueError("patch count does not match the grid")

    def vector(name):
        return values(mmproj, name)

    def matrix(name):  # a projection's words are BF16 in the artifact
        return bf16_words(to_bf16_words(values(mmproj, name)))

    def layer_norm(x, name):
        x = x - x.mean(axis=-1, keepdims=True)
        x = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
        return x * vector(name + ".weight") + vector(name + ".bias")

    def linear(x, name):
        return x @ matrix(name + ".weight").T + vector(name + ".bias")

    table = vector("v.position_embd.weight")
    grid = math.isqrt(table.shape[0])
    table = table.reshape(grid, grid, hidden)
    y0, y1, wy = axis(grid_h, grid)
    x0, x1, wx = axis(grid_w, grid)
    wx, wy = wx[None, :, None], wy[:, None, None]
    top = table[y0][:, x0] * (1 - wx) + table[y0][:, x1] * wx
    low = table[y1][:, x0] * (1 - wx) + table[y1][:, x1] * wx
    x = patches @ matrix("v.patch_embd.weight").reshape(hidden, -1).T + vector("v.patch_embd.bias")
    x = x + (top * (1 - wy) + low * wy).reshape(n, hidden)

    for i in range(int(kv[v + "block_count"])):
        g = f"v.blk.{i}."
        normed = layer_norm(x, g + "ln1")
        q, k, value = (linear(normed, g + "attn_" + role).reshape(n, heads, d).transpose(1, 0, 2)
                       for role in "qkv")
        o = np.empty((heads, n, d))
        for head in range(heads):
            scores = q[head] @ k[head].T / math.sqrt(d)
            scores = np.exp(scores - scores.max(axis=-1, keepdims=True))
            o[head] = scores / scores.sum(axis=-1, keepdims=True) @ value[head]
        x = x + linear(o.transpose(1, 0, 2).reshape(n, hidden), g + "attn_out")
        x = x + linear(gelu_tanh(linear(layer_norm(x, g + "ln2"), g + "ffn_up")), g + "ffn_down")

    x = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * vector("mm.pre_norm.weight")
    h, w = grid_h // merge, grid_w // merge
    cells = (x.reshape(h, merge, w, merge, hidden).transpose(0, 2, 4, 1, 3)
             .reshape(h * w, hidden * merge * merge))
    up = matrix("mm.0.weight").reshape(cells.shape[1], -1)
    out = matrix("mm.2.weight").reshape(-1, cells.shape[1])
    return gelu_erf(cells @ up.T + vector("mm.0.bias")) @ out.T + vector("mm.2.bias")


def smart_resize(height: int, width: int, cell: int, least: int, most: int) -> tuple[int, int]:
    if max(height, width) / min(height, width) > 200:
        raise ValueError("the image's aspect ratio is more than 200:1")
    h, w = (max(cell, round(side / cell) * cell) for side in (height, width))
    if h * w > most:
        beta = math.sqrt(height * width / most)
        h, w = (max(cell, math.floor(side / beta / cell) * cell) for side in (height, width))
    elif h * w < least:
        beta = math.sqrt(least / (height * width))
        h, w = (math.ceil(side * beta / cell) * cell for side in (height, width))
    return h, w


def image_patches(path: Path, mmproj: GGUFFile) -> tuple[np.ndarray, int, int]:
    """BF16 words [grid_h * grid_w, 3 * p * p] of an image and its grid (W, H)."""

    from PIL import Image

    v = "clip.vision."
    p, merge = int(mmproj.kv[v + "patch_size"]), int(mmproj.kv[v + "spatial_merge_size"])
    with Image.open(path) as source:
        image = source.convert("RGB")
    h, w = smart_resize(image.height, image.width, p * merge, int(mmproj.kv[v + "image_min_pixels"]),
                        int(mmproj.kv[v + "image_max_pixels"]))
    if (w, h) != image.size:
        image = image.resize((w, h), Image.Resampling.LANCZOS)
    x = np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / np.float32(255)
    x = (x - np.float32(0.5)) / np.float32(0.5)
    x = x.reshape(3, h // p, p, w // p, p).transpose(1, 3, 0, 2, 4).reshape(-1, 3 * p * p)
    return to_bf16_words(x), w // p, h // p


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--mmproj", required=True, type=Path)
    parser.add_argument("--patches", type=Path)
    parser.add_argument("--grid", type=int, nargs=2, metavar=("W", "H"))
    parser.add_argument("--image", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.image is None and (args.patches is None or args.grid is None):
        parser.error("give --patches and --grid, or --image")
    with GGUFFile(args.mmproj) as mmproj:
        given = None
        if args.patches is not None:
            features = 3 * int(mmproj.kv["clip.vision.patch_size"]) ** 2
            given = np.fromfile(args.patches, dtype="<u2").reshape(-1, features)
        if args.image is not None:
            words, w, h = image_patches(args.image, mmproj)
            print(f"{args.image}: grid {w} x {h} patches")
            if given is not None:
                same = given.shape == words.shape
                off = np.abs(bf16_words(given) - bf16_words(words)) if same else None
                print("patches: another grid" if not same else
                      f"patches: {np.count_nonzero(off)}/{off.size} values differ, "
                      f"at most by {off.max():.4g}")
        if given is not None and args.grid is not None:
            words, (w, h) = given, args.grid
        rows = tower(mmproj, bf16_words(words), w, h)
        print(f"projector rows {rows.shape}, mean |v| {np.abs(rows).mean():.6g}")
        if args.out is not None:
            rows.astype("<f8").tofile(args.out)


if __name__ == "__main__":
    main()
