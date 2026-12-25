"""STQ matrices of an OrbitQuant package: their tiles and row norms as the package stores them."""

from __future__ import annotations

from hashlib import sha256
import json
from math import prod
from pathlib import Path
import struct
from types import SimpleNamespace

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
    return _stq_rows(store, prefix, prefix + TILES, prefix + NORMS, shape, format)


def _stq_rows(
    store: SafetensorsSource,
    prefix: str,
    tiles_name: str,
    norms_name: str,
    shape: tuple[int, int],
    format: str,
) -> LogicalSource:
    n, k = shape
    tiles, norms = store.describe(tiles_name), store.describe(norms_name)
    if tiles.dtype != "U8" or norms.dtype != "BF16" or prod(norms.shape) != n:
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
        codes = store.read_flat(tiles_name, begin * row_bytes, end * row_bytes)
        return EncodedRows(
            format,
            codes.reshape(end - begin, row_bytes),
            store.read_flat(norms_name, begin, end),
        )

    def values(begin: int, end: int) -> torch.Tensor:
        raise ValueError(
            f"{prefix}: an OrbitQuant matrix lies in a rotated basis; import it as it is stored"
        )

    return LogicalSource(shape, f"{store.path}:{prefix} ({format})", values, encoded)


class ExpertPack:
    """The routed experts of a MoE model as OrbitQuant's calibration writes them: a folder with a
    file a layer, ``experts-layer-NN.safetensors``. Its tensors ``layers.N.gate_up_codes`` ``[E,
    bands, bytes]`` and ``layers.N.gate_up_norms`` ``[E, 2 * width]`` hold every expert's gate rows
    and then its up rows as output-major STQ tiles with a BF16 norm a row, ``down_codes`` and
    ``down_norms`` its down rows. Every file's metadata names the rotation of the inputs, the rounds
    and Hadamard block that OrbitQuant's rules gave it, and the digests of its permutation (INT32,
    little-endian) and signs (INT8), the rounds one after the other as they are applied."""

    # What the engine runs, whatever the values of the other keys.
    FIXED = {"format": "orbitquant-stq", "rotation": "rpbh", "tile_order": "output_major",
             "activation_bits": "8", "activation": "absmax_int8"}
    TENSORS = ("gate_up_codes", "gate_up_norms", "down_codes", "down_norms")
    BASIS = ("rotation_seed", "block_size", "rotation_rounds", "rounds", "hadamard_block",
             "permutation_sha256", "signs_sha256")

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.root = self.path
        self.config: dict = {}
        self._layers: dict[int, SafetensorsSource] = {}
        self.metadata: dict[str, str] = {}
        for file in sorted(self.path.glob("experts-layer-*.safetensors")):
            metadata = _metadata(file)
            for key, value in self.FIXED.items():
                if metadata.get(key) != value:
                    raise ValueError(f"{file}: {key} is {metadata.get(key)!r}, not {value!r}")
            if missing := [key for key in self.BASIS if key not in metadata]:
                raise ValueError(f"{file}: its metadata has no {', '.join(missing)}")
            basis = {key: metadata[key] for key in self.BASIS}
            if self.metadata and basis != self.metadata:
                raise ValueError(f"{file}: rotates its inputs by {basis}, other layers by "
                                 f"{self.metadata}")
            self.metadata = basis
            self._layers[int(file.stem.rsplit("-", 1)[1])] = SafetensorsSource(file)
        if not self._layers:
            raise ValueError(f"{self.path}: no experts-layer-NN.safetensors")

    def __enter__(self) -> ExpertPack:
        return self

    def __exit__(self, *_) -> None:
        self.close()

    def close(self) -> None:
        for store in self._layers.values():
            store.close()

    def matrix(self, layer: int, name: str, experts: int, shape: tuple[int, int]) -> LogicalSource:
        """The rows of every expert's ``shape`` matrix ``name``, ``gate_up`` or ``down``."""
        store = self._layers.get(layer)
        if store is None:
            raise ValueError(f"{self.path}: no experts of layer {layer}")
        known = {f"layers.{layer}.{part}" for part in self.TENSORS}
        if other := sorted(set(store.weight_map) - known):
            raise ValueError(f"{store.path}: {', '.join(other)} have no form here")
        prefix = f"layers.{layer}.{name}"
        rows, k = shape
        size = prod(store.describe(prefix + "_codes").shape)
        for item in TRELLIS_FORMATS.values():
            if size * 8 == experts * rows * k * item.bits:
                return _stq_rows(store, prefix, prefix + "_codes", prefix + "_norms",
                                 (experts * rows, k), item.name)
        raise ValueError(f"{store.path}:{prefix}_codes: {size} bytes are not {experts} experts of "
                         f"{rows}x{k} weights of 2, 3 or 4 bits")

    def check_basis(self, rounds: int, block: int, permutation: bytes, signs: bytes) -> None:
        """Refuses a basis other than the calibration's, whose tables the files name by digest."""
        stored = (int(self.metadata["rounds"]), int(self.metadata["hadamard_block"]))
        if stored != (rounds, block):
            raise ValueError(
                f"{self.path}: calibrated with {stored[0]} rounds of Hadamard blocks of {stored[1]}, "
                f"but the installed orbitquant makes {rounds} of {block}"
            )
        for name, table in (("permutation", permutation), ("signs", signs)):
            if sha256(table).hexdigest() != self.metadata[name + "_sha256"].lower():
                raise ValueError(
                    f"{self.path}: the {name} table that the installed orbitquant and torch draw from "
                    f"rotation seed {self.metadata['rotation_seed']} is not the calibration's"
                )

    def basis_config(self) -> SimpleNamespace:
        """What ``orbitquant.input_basis`` reads of an OrbitQuantConfig."""
        def whole(text: str) -> int | str:
            return int(text) if text.isdigit() else text

        return SimpleNamespace(
            rotation_seed=int(self.metadata["rotation_seed"]),
            block_size=whole(self.metadata["block_size"]),
            rotation_rounds=whole(self.metadata["rotation_rounds"]),
            activation_quantizer="absmax_int8",
        )


def _metadata(file: Path) -> dict[str, str]:
    with file.open("rb") as stream:
        length = struct.unpack("<Q", stream.read(8))[0]
        return json.loads(stream.read(length)).get("__metadata__", {})
