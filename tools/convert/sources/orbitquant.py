"""STQ matrices of an OrbitQuant package: their tiles and row norms as the package stores them."""

from __future__ import annotations

from math import prod

import torch

from tools.artifact.formats import TRELLIS_FORMATS
from tools.artifact.layouts import TRELLIS_TILE_ROWS

from .logical import EncodedRows, LogicalSource
from .safetensors import SafetensorsSource

TILES = ".packed_weight_indices"
NORMS = ".row_norms"


def stq_format(store: SafetensorsSource, prefix: str, shape: tuple[int, int]) -> str:
    """The format of a packed matrix, whose width the size of its tiles tells."""
    size = prod(store.describe(prefix + TILES).shape)
    for item in TRELLIS_FORMATS.values():
        if size * 8 == prod(shape) * item.bits:
            return item.name
    raise ValueError(
        f"{prefix}{TILES}: {size} bytes for {shape} weights are not 2, 3 or 4 bits a weight"
    )


def stq_matrix_source(
    store: SafetensorsSource, prefix: str, shape: tuple[int, int], format: str
) -> LogicalSource:
    """Rows of an STQ matrix, 16 at a time: a row takes its share of its 16 rows' tiles."""
    n, k = shape
    stored = stq_format(store, prefix, shape)
    if stored != format:
        raise ValueError(f"{prefix}: the package holds {stored}, not {format}")
    if store.has(prefix + ".outlier_channels"):
        raise ValueError(
            f"{prefix}: channels kept out of the quantizer (outlier_channels) have no form here"
        )
    tiles, norms = store.describe(prefix + TILES), store.describe(prefix + NORMS)
    if tiles.dtype != "U8" or norms.dtype != "BF16" or norms.shape != (n,):
        raise ValueError(
            f"{prefix}: expected U8 tiles and {n} BF16 row norms, got {tiles.dtype} and "
            f"{norms.dtype}{norms.shape}"
        )
    row_bytes = k * TRELLIS_FORMATS[format].bits // 8

    def encoded(begin: int, end: int) -> EncodedRows:
        if not 0 <= begin < end <= n or begin % TRELLIS_TILE_ROWS or end % TRELLIS_TILE_ROWS:
            raise ValueError(
                f"{prefix}: rows [{begin},{end}) are not whole {TRELLIS_TILE_ROWS}-row tiles"
            )
        codes = store.read_flat(prefix + TILES, begin * row_bytes, end * row_bytes)
        return EncodedRows(
            format,
            codes.reshape(end - begin, row_bytes),
            store.read_flat(prefix + NORMS, begin, end),
        )

    def values(begin: int, end: int) -> torch.Tensor:
        raise ValueError(
            f"{prefix}: an OrbitQuant matrix lies in a rotated basis; import it as it is stored"
        )

    return LogicalSource(shape, f"{store.path}:{prefix} ({format})", values, encoded)
