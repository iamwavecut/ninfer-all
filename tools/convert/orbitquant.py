"""A Qwen3.5 Dense artifact whose text projections are the STQ weights of an OrbitQuant package.

OrbitQuant rotates each matrix's input with RPBH (a random permutation, random signs and a block
Hadamard transform, one or two rounds) and stores the rotated rows as STQ tiles of 2, 3 or 4 bits
with one BF16 norm per row. The tiles and norms go to the artifact as they are; a Use carries the
tables that take its input into the same basis and quantize it:

* ``rpbh_permutation`` INT32 and ``rpbh_signs`` INT8, ``[rounds, K / block, block]``;
* for Lloyd-Max activations ``activation_codebook`` FP32 ``[levels + 1]`` (the boundaries between
  the levels, the scale of the codes and the epsilon of a row's norm) and ``activation_codes`` INT8
  ``[levels]``. Without them an input is INT8 with one absmax scale per column.

OrbitQuant's own package computes them from the configuration the checkpoint names.

    python -m tools.convert --model Qwen3.8-27B --source quantized=Qwen3.8-27B-OrbitQuant \\
        --recipe qwen3_8_27b_orbitquant --out Qwen3.8-27B-OrbitQuant.ninfer

``--model`` is the original checkpoint. It also gives what the package keeps unquantized or the
engine reads in another form: the norms, the GDN A/B controls (BF16), the embedding and the output
head (FP8), the MTP head and Vision.
"""

from __future__ import annotations

from functools import cache
import json

import numpy as np
import torch

from tools.artifact.formats import TRELLIS_FORMATS
from tools.artifact.layouts import TRELLIS_TILE_ROWS

from .methods import AuxiliaryValue, fp8_row_maxabs, import_encoded
from .official_recipes import FP8, _optional


def package_config(store):
    """The OrbitQuantConfig of a package: in its config.json, or beside its weights."""
    try:
        from orbitquant import OrbitQuantConfig
    except ImportError as error:
        raise ValueError(
            "an OrbitQuant package is converted with OrbitQuant's tables: pip install orbitquant"
        ) from error
    data = store.config.get("quantization_config")
    if data is None:
        path = store.root / "quantization_config.json"
        if not path.is_file():
            raise ValueError(f"{store.path}: no OrbitQuant quantization_config")
        data = json.loads(path.read_text())
    if data.get("quant_method") != "orbitquant":
        method = data.get("quant_method")
        raise ValueError(f"{store.path}: quant_method {method!r} is not orbitquant")
    config = OrbitQuantConfig.from_dict(data)
    if config.rotation != "rpbh":
        raise ValueError(f"{store.path}: rotation {config.rotation!r} is not rpbh")
    if config.weight_quantizer != "stq":
        raise ValueError(
            f"{store.path}: {config.weight_quantizer} weights; the engine runs STQ weights "
            "(weight_quantizer='stq')"
        )
    return config


def _table(values: torch.Tensor, format: str) -> AuxiliaryValue:
    dtype = {"int32": "<i4", "int8": "i1", "fp32": "<f4"}[format]
    words = values.cpu().numpy().astype(dtype)
    return AuxiliaryValue(format, tuple(values.shape), np.ascontiguousarray(words).tobytes())


def input_basis(config, width: int) -> dict[str, AuxiliaryValue]:
    """The auxiliaries of a Use over `width` input columns."""
    from orbitquant.codebooks import get_codebook
    from orbitquant.rotations import get_pre_rotation, get_rpbh_rotation

    options = {"seed": config.rotation_seed, "block_size": config.block_size}
    rounds = [
        get_pre_rotation(width, rotation_rounds=config.rotation_rounds, **options),
        get_rpbh_rotation(width, **options),
    ]
    rounds = [rotation for rotation in rounds if rotation is not None]
    block = rounds[-1].block_size
    shape = (len(rounds), width // block, block)
    result = {
        "rpbh_permutation": _table(
            torch.stack([r.permutation for r in rounds]).reshape(shape), "int32"
        ),
        "rpbh_signs": _table(torch.stack([r.signs for r in rounds]).reshape(shape), "int8"),
    }
    if config.activation_quantizer == "absmax_int8":
        return result
    if config.activation_bits not in (2, 3, 4, 6):
        raise ValueError(
            f"{config.activation_bits}-bit Lloyd-Max activations have no INT8 codes in OrbitQuant"
        )
    try:
        from orbitquant.codebooks.int8_surrogate import fit_int8_centroid_surrogate
    except ImportError as error:
        raise ValueError(
            "Lloyd-Max activations need the INT8 codes of an OrbitQuant newer than 0.20.0: "
            "pip install --upgrade orbitquant"
        ) from error
    codebook = get_codebook(width, config.activation_bits, config.codebook_version)
    codes, scale = fit_int8_centroid_surrogate(codebook.centroids)
    result["activation_codebook"] = _table(
        torch.cat(
            (
                codebook.boundaries.to(torch.float32),
                torch.tensor([scale, config.activation_eps], dtype=torch.float32),
            )
        ),
        "fp32",
    )
    result["activation_codes"] = _table(codes, "int8")
    return result


def qwen3_8_27b_orbitquant(model, recipe, sources):
    """The text projections of an OrbitQuant package of Qwen3.5 Dense, as stored."""
    if "num_experts" in model.config:
        raise ValueError("this recipe requires Qwen3.5 Dense mathematics")
    quantized = sources["quantized"]
    config = package_config(quantized)
    basis = cache(lambda width: input_basis(config, width))
    _optional(model, recipe)
    recipe.assign("text/token_embedding", format=FP8, method=fp8_row_maxabs)
    recipe.assign(
        "text/output_head", format=FP8, method=fp8_row_maxabs, activation_policy="AllowA8"
    )
    formats = {}
    for name, parameter in model.parameters.items():
        if not name.startswith("text/layers/") or not parameter.projection:
            continue
        if name.endswith(("/gdn/a_projection", "/gdn/b_projection")):
            continue
        source = model.source(name, quantized)
        formats[name] = stored = source.read_encoded(0, TRELLIS_TILE_ROWS).format
        if stored not in TRELLIS_FORMATS:
            raise ValueError(f"{name}: the package holds {stored} rows, not STQ weights")
        recipe.assign(name, format=stored, method=import_encoded, source=source,
                      activation_policy="AllowA8")
        for input_name in parameter.inputs:
            recipe.use(name, input_name, auxiliaries=basis(parameter.shape[1]))
    for name, stored in formats.items():
        if name.endswith("/mlp/gate") and formats[name.removesuffix("gate") + "up"] != stored:
            raise ValueError(f"{name}: the MLP's gate and up projections need one weight width")


RECIPES = {"qwen3_8_27b_orbitquant": qwen3_8_27b_orbitquant}
