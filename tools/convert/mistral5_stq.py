"""Mistral 5 STQ expert-bank conversion.

The Sushi Mistral 5 pack stores two routed matrices per expert as PAIR1
trellis tiles.  Tiles may be in pack order or in sushi's pair-major order;
this module validates that contract and presents both as one canonical
``[expert][input tile][output tile][rate]`` source.  The sign vectors and
the rate metadata stay in their stored representation.

The converted direct tensors are consumed by the Mistral STQ CUDA path. FAST
dense codecs, ragged/multi-group banks, expert parallelism, and the MXFP4 CPU
share remain separate limitations.
"""

from __future__ import annotations

from dataclasses import dataclass
import re

import numpy as np
import torch

from .model import Model, Parameter
from .sources.logical import LogicalSource, array_source
from .sources.safetensors import SafetensorsSource, tensor_source


# PAIR1's immutable per-rate decode rows: multiplier, rotation, mask0, mask1.
# A tile with rate n carries n U16 words (16*n bits), hence 2*bpw bits a
# weight.  The rows are part of the pack contract; never substitute another
# rate's constants.
PAIR1_ROWS = {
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
PAIR1_RATES = tuple(PAIR1_ROWS)


def _half_to_float(bits):
    return np.asarray(bits, dtype=np.uint16).view(np.float16).astype(np.float32)


def _float_to_half(value):
    return np.asarray(value, dtype=np.float16).view(np.uint16)


def _half_sum_scaled(halves: int) -> int:
    """The pack's rounded binary16 sum of two masked halves, times 4096."""
    lo = _half_to_float(halves & 0xFFFF)
    hi = _half_to_float((halves >> 16) & 0xFFFF)
    total = np.float16(np.float16(lo + hi))
    return int(_float_to_half(np.float16(total * np.float16(4096.0))))


def _rotl32(value: int, amount: int) -> int:
    return ((value << amount) | (value >> (32 - amount))) & 0xFFFFFFFF


def decode_pair(codeword: int, rate: int) -> tuple[int, int]:
    """Decode the two binary16 weights of one PAIR1 pair."""
    if rate not in PAIR1_ROWS:
        raise ValueError(f"unsupported PAIR1 rate {rate}")
    if not 0 <= codeword <= 0xFFFF:
        raise ValueError("PAIR1 W16 codeword must fit in 16 bits")
    multiplier, rotation, mask0, mask1 = PAIR1_ROWS[rate]
    product = (codeword * multiplier) & 0xFFFFFFFF
    return (_half_sum_scaled(product & mask0),
            _half_sum_scaled(_rotl32(product, rotation) & mask1))


def _codeword(words: np.ndarray, rate: int, slot: int) -> int:
    """Read one tail-biting 16-bit window from a tile's U16 bit stream."""
    total = 16 * rate
    end = ((slot + 1) * rate) // 16
    result = 0
    for bit in range(16):
        at = (end - 16 + bit) % total
        pair = int(words[2 * (at // 32)]) | (int(words[2 * (at // 32) + 1]) << 16)
        result = (result << 1) | ((pair >> (31 - at % 32)) & 1)
    return result


def decode_tile(words, rate: int) -> np.ndarray:
    """Decode one 16x16 PAIR1 tile to binary16 words in logical order.

    The input is the tile's U16 words.  The returned array is indexed by
    ``[input row][output column]`` and uses the same tensor-core permutation
    as the STQ product.  This reference is intentionally scalar and independent
    of the CUDA decoder.
    """
    words = np.asarray(words, dtype=np.uint16).reshape(-1)
    if rate not in PAIR1_ROWS or words.size != rate:
        raise ValueError(f"expected {rate} U16 words for a PAIR1 tile")
    slots = np.empty(256, dtype=np.uint16)
    for pair in range(128):
        codeword = _codeword(words, rate, 2 * pair + 1)
        slots[2 * pair], slots[2 * pair + 1] = decode_pair(codeword, rate)
    tile = np.empty((16, 16), dtype=np.uint16)
    for lane in range(32):
        r0 = (lane % 4) * 2
        c0 = lane // 4
        rows = (r0, r0 + 1, r0 + 8, r0 + 9)
        for j in range(8):
            tile[rows[j % 4], c0 + 8 * (j // 4)] = slots[8 * lane + j]
    return tile


def pair_major_tiles(pack: SafetensorsSource, tensor: str,
                     shape: tuple[int, int, int, int]) -> LogicalSource:
    """Return canonical tiles from sushi's pair-major U16 tensor.

    ``shape`` is ``[count, input tiles, output tiles, rate]``.  The source is
    ``[count, output tiles/2, input tiles, 2, rate]``; only whole tiles move.
    Reads retain one expert at a time, as the other large-bank converters do.
    """
    count, inputs, outputs, rate = shape
    if count <= 0 or inputs <= 0 or outputs <= 0 or outputs % 2:
        raise ValueError(f"{tensor}: invalid canonical tile shape {shape}")
    info = pack.describe(tensor)
    stored = (count, outputs // 2, inputs, 2, rate)
    if info.dtype != "U16" or tuple(info.shape) != stored:
        raise ValueError(f"{tensor}: expected U16 {stored}, found {info.dtype} {list(info.shape)}")
    size = inputs * outputs * rate
    last: tuple[int, torch.Tensor] | None = None

    def expert(index: int) -> torch.Tensor:
        nonlocal last
        held = last
        if held is None or held[0] != index:
            raw = pack.read_flat(tensor, index * size, (index + 1) * size)
            tiles = raw.reshape(stored[1:]).permute(1, 0, 2, 3).reshape(-1)
            held = last = (index, tiles)
        return held[1]

    def values(begin: int, end: int) -> torch.Tensor:
        if begin == end:
            return pack.read_flat(tensor, 0, 0)
        if not 0 <= begin < end <= count * size:
            raise ValueError(f"{tensor}: logical range [{begin},{end}) is outside the bank")
        parts = []
        for index in range(begin // size, (end - 1) // size + 1):
            lo = max(begin, index * size) - index * size
            hi = min(end, (index + 1) * size) - index * size
            parts.append(expert(index)[lo:hi])
        return parts[0] if len(parts) == 1 else torch.cat(parts)

    return LogicalSource(shape, f"{pack.path}:{tensor}[pair-major]", values)


@dataclass(frozen=True, slots=True)
class StqBank:
    trellis: LogicalSource
    suh: LogicalSource
    svh: LogicalSource
    rate: int
    pair_major: bool


def read_stq_bank(store: SafetensorsSource, prefix: str, projection: str,
                  count: int, rows: int, cols: int, consumed: set[str],
                  group: int = 0, source_base: str | None = None) -> StqBank:
    """Read one uniform Mistral expert bank and mark its source tensors used.

    ``rows`` and ``cols`` are the logical matrix's output and input widths.
    Both must be on the 128-element Hadamard grid.  The returned trellis is
    always in pack order, regardless of the source's tile order.
    """
    if count <= 0 or rows % 128 or cols % 128:
        raise ValueError(f"{prefix}/{projection}: STQ needs a positive bank on the 128 grid")
    base = source_base or f"{prefix}.experts.g{group}.{projection}"
    pair_name, plain_name = base + ".trellis_pm", base + ".trellis"
    has_pair, has_plain = store.has(pair_name), store.has(plain_name)
    if has_pair == has_plain:
        raise ValueError(f"{base}: expected exactly one of trellis_pm and trellis")
    pair_major = has_pair
    trellis_name = pair_name if pair_major else plain_name
    info = store.describe(trellis_name)
    if info.dtype != "U16" or len(info.shape) not in (4, 5):
        raise ValueError(f"{trellis_name}: expected a U16 tile bank")
    rate = int(info.shape[-1])
    if rate not in PAIR1_ROWS:
        raise ValueError(f"{trellis_name}: unsupported PAIR1 rate {rate}")
    canonical = (count, cols // 16, rows // 16, rate)
    if pair_major:
        expected = (count, rows // 32, cols // 16, 2, rate)
        tiles = pair_major_tiles(store, trellis_name, canonical)
    else:
        expected = canonical
        tiles = tensor_source(store, trellis_name, canonical, source_shape=tuple(info.shape))
    if tuple(info.shape) != expected:
        raise ValueError(f"{trellis_name}: expected {expected}, found {list(info.shape)}")

    suh_name, svh_name = base + ".suh", base + ".svh"
    suh_shape, svh_shape = (count, cols), (count, rows)
    for name, shape in ((suh_name, suh_shape), (svh_name, svh_shape)):
        sign = store.describe(name)
        if sign.dtype != "F16" or tuple(sign.shape) != shape:
            raise ValueError(f"{name}: expected F16 {shape}, found {sign.dtype} {list(sign.shape)}")
    suh = tensor_source(store, suh_name, suh_shape)
    svh = tensor_source(store, svh_name, svh_shape)
    consumed.update((trellis_name, suh_name, svh_name))
    return StqBank(tiles, suh, svh, rate, pair_major)


def read_pair1_meta(store: SafetensorsSource, prefix: str,
                    consumed: set[str], name: str | None = None) -> LogicalSource:
    """Read ``experts.pair1_meta`` and normalize legacy Gx3 rows to Gx4.

    The normalized columns are expert count, padded hidden width, W1 rate and
    W2 rate.  Values are small nonnegative integers, so INT32 is exact.
    """
    name = name or prefix + ".experts.pair1_meta"
    info = store.describe(name)
    if info.dtype != "U32" or len(info.shape) != 2 or info.shape[1] not in (3, 4):
        raise ValueError(f"{name}: expected U32 [groups,3] or [groups,4]")
    groups, width = info.shape
    consumed.add(name)

    def read(begin: int, end: int) -> torch.Tensor:
        raw = store.read_flat(name).numpy().reshape(groups, width)
        if width == 3:
            raw = np.concatenate((raw, raw[:, 2:3]), axis=1)
        if np.any(raw > 0x7FFFFFFF):
            raise ValueError(f"{name}: metadata exceeds signed INT32")
        values = torch.from_numpy(raw.astype(np.int32).reshape(-1))
        return values[begin:end]

    return LogicalSource((groups, 4), f"{store.path}:{name}", read)


def add_stq_layer(model: Model, store: SafetensorsSource, prefix: str, target: str,
                  count: int, latent: int, width: int, consumed: set[str]) -> None:
    """Add one uniform STQ expert layer to a Mistral logical model.

    Both the Mistral ``experts.g0.w*`` and sushi's ``mlp.switch_mlp`` names are
    accepted.  Only one group is supported in this increment.  Metadata is
    checked when present and synthesized from the validated banks otherwise.
    """
    expert_pattern = re.compile(re.escape(prefix) + r"\.experts\.g(\d+)\.")
    switch_pattern = re.compile(
        re.escape(prefix) + r"\.mlp\.switch_mlp\.[^.]+\.g(\d+)\.")
    expert_groups = sorted({int(match.group(1)) for name in store.weight_map
                            if (match := expert_pattern.search(name))})
    switch_groups = sorted({int(match.group(1)) for name in store.weight_map
                            if (match := switch_pattern.search(name))})
    if expert_groups and switch_groups:
        raise ValueError(f"{prefix}: mixed STQ expert naming schemes")
    groups = expert_groups or switch_groups
    if groups != [0]:
        raise ValueError(f"{prefix}: STQ conversion currently requires one expert group, found {groups}")
    if switch_groups:
        sources = {
            "w1": f"{prefix}.mlp.switch_mlp.gate_proj.g0",
            "w2": f"{prefix}.mlp.switch_mlp.down_proj.g0",
        }
    else:
        sources = {
            "w1": f"{prefix}.experts.g0.w1",
            "w2": f"{prefix}.experts.g0.w2",
        }

    meta_name = next((name for name in (
        prefix + ".experts.pair1_meta",
        prefix + ".mlp.switch_mlp.pair1_meta",
        prefix + ".pair1_meta",
    ) if store.has(name)), None)
    meta = read_pair1_meta(store, prefix, consumed, meta_name) if meta_name else None
    rates = None
    if meta is not None:
        rows = meta.values().numpy().reshape(-1, 4)
        if rows.shape[0] != 1:
            raise ValueError(f"{prefix}: expected one metadata row, found {rows.shape[0]}")
        experts, padded_hidden, w1_rate, w2_rate = (int(value) for value in rows[0])
        if experts != count or padded_hidden != width:
            raise ValueError(f"{prefix}: metadata geometry {(experts, padded_hidden)} does not match "
                             f"{(count, width)}")
        rates = (w1_rate, w2_rate)

    # Validate both banks and their rates before adding any output parameter.
    banks = {}
    for projection, matrix_rows, matrix_cols in (
            ("w1", width, latent), ("w2", latent, width)):
        bank = read_stq_bank(store, prefix, projection, count, matrix_rows, matrix_cols,
                             consumed, source_base=sources[projection])
        if rates is not None and rates[0 if projection == "w1" else 1] != bank.rate:
            raise ValueError(f"{prefix}/{projection}: metadata rate does not match its trellis")
        banks[projection] = bank
    if meta is None:
        meta = array_source(torch.tensor(
            [[count, width, banks["w1"].rate, banks["w2"].rate]], dtype=torch.int32),
            f"{prefix}: synthesized pair1_meta")

    model.add(Parameter(f"{target}/experts/pair1_meta", (1, 4), meta,
                        direct_format="int32", residency="experts"))
    for projection, bank in banks.items():
        base = f"{target}/experts/{projection}"
        for part, source, format_name in (
                ("trellis", bank.trellis, "uint16"),
                ("suh", bank.suh, "fp16"),
                ("svh", bank.svh, "fp16")):
            model.add(Parameter(f"{base}/{part}", source.shape, source,
                                direct_format=format_name, residency="experts"))


def stq_pack(config: dict) -> bool:
    """Whether ``params.json`` declares a Mistral 5 STQ pack.

    The pack-level checks are deliberately independent of dense conversion so
    bank readers can validate a pack before the rest of the model is handled.
    """
    pack = config.get("sushi_mistral5_pack")
    if not isinstance(pack, dict) or pack.get("format") != "mistral5_stq_v1":
        return False
    if pack.get("pack_version") != 1 or pack.get("expert_format") not in ("pair1", "stq"):
        raise ValueError("Expected Mistral 5 STQ pack version 1 with PAIR1 experts")
    quant = config.get("expert_quant", {})
    if not isinstance(quant, dict):
        raise ValueError("Mistral 5 STQ requires an expert_quant object")
    if (quant.get("format"), quant.get("codebook")) != ("stq", "pair1"):
        raise ValueError("Mistral 5 STQ requires expert_quant format=stq, codebook=pair1")
    if quant.get("tile_order") not in (None, "pack", "pair_major"):
        raise ValueError(f"Unsupported Mistral 5 STQ tile order {quant.get('tile_order')!r}")
    if quant.get("window", 16) not in (16, "16"):
        raise ValueError("Mistral 5 STQ conversion currently requires PAIR1 W16")
    return True


def require_dense_compatible(config: dict) -> None:
    """Reject dense codecs this converter does not implement yet."""
    pack = config.get("sushi_mistral5_pack", {})
    if not isinstance(pack, dict):
        raise ValueError("Mistral 5 STQ requires a sushi_mistral5_pack object")
    unsupported = {
        key: pack.get(key, "bf16")
        for key in ("trunk_codec", "output_codec", "embedding_codec", "vision_codec")
        if pack.get(key, "bf16") != "bf16"
    }
    if unsupported:
        raise ValueError(f"Mistral 5 STQ conversion currently requires BF16 dense tensors; "
                         f"unsupported codecs: {unsupported}")
