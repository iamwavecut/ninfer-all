"""Hy4.1-flash's vision tower from its llama.cpp mmproj GGUF: the `vision` component of a Hy4-Flash
artifact.

The tower is 27 pre-LayerNorm blocks (width 1152, 16 heads without rotary positions, a tanh-GELU
MLP) over 16 x 16 patches with a learned 128 x 128 position grid, resampled bilinearly to the
image's own grid; its projector RMS-norms the patches, merges 2 x 2 of them and maps them through an
erf-GELU MLP into the text model's width, with a learned newline row after each row of cells.

Beside the text model, `--components text,vision,...` and `--source vision=mmproj-Hy4.1-Flash.gguf`
add it to the model's artifact (`hy4_flash.py`).
"""

from __future__ import annotations

import numpy as np
import torch

from .gguf_blocks import fp32_source, stacked
from .methods import cast_direct
from .resources import _dump_json
from .sources.gguf import GGUFFile
from .sources.logical import LogicalSource, array_source

ARCHITECTURE = "HYV4FlashVisionModel"
MODEL_TYPE = "hy_v4_flash_vision"
IMAGE_TOKEN = "<｜hy_image▁pad:opensource｜>"
# The release's processor bounds an image's height over width, or width over height.
MAX_ASPECT_RATIO = 200
# Of the 32 rotary frequency pairs: by time, height and width.
MROPE_SECTION = [12, 10, 10]


def _int(value, name: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer, not {value!r}")
    return value


def vision_config(mmproj: GGUFFile, source: dict, text: dict) -> dict:
    """The `vision` component's config from the release's vision_config and image_token_id, checked
    against the mmproj's metadata and the text model's width."""

    kv = mmproj.kv
    if kv.get("general.architecture") != "clip" or not kv.get("clip.has_vision_encoder"):
        raise ValueError(f"{mmproj.path}: expected a llama.cpp clip GGUF with a vision encoder")
    if kv.get("clip.projector_type") != "hy_v4_flash" or not kv.get("clip.use_gelu"):
        raise ValueError(f"{mmproj.path}: expected Hy4-Flash's projector (hy_v4_flash), found "
                         f"{kv.get('clip.projector_type')!r}")
    raw = source.get("vision_config")
    if not isinstance(raw, dict) or raw.get("model_type") != "hy_v4_flash":
        raise ValueError("config.json has no hy_v4_flash vision_config")
    if (raw.get("projector_type") != "rmsnorm_mlp_adapter" or raw.get("hidden_act") != "gelu"
            or raw.get("interpolate_mode") != "bilinear" or not raw.get("add_patchemb_bias")
            or not raw.get("perceive_pre_norm") or raw.get("perceive_post_norm")):
        raise ValueError("config.json's vision_config is not the implemented Hy4-Flash tower")
    out = {"architectures": [ARCHITECTURE], "model_type": MODEL_TYPE}
    for key in ("num_hidden_layers", "hidden_size", "num_attention_heads", "intermediate_size",
                "patch_size", "spatial_merge_size"):
        out[key] = _int(raw.get(key), f"vision_config.{key}")
    side = _int(raw.get("max_image_size"), "vision_config.max_image_size")
    if side % out["patch_size"]:
        raise ValueError("vision_config.max_image_size must be whole patches")
    out["position_grid"] = side // out["patch_size"]
    out["layer_norm_eps"] = out["rms_norm_eps"] = float(raw["rms_norm_eps"])
    out["projection_dim"] = text["hidden_size"]
    token = source.get("image_token_id")
    if type(token) is not int or not 0 <= token < text["vocab_size"]:
        raise ValueError("config.json's image_token_id must be a token id")
    out["image_token_id"] = token
    # The engine turns the text model's heads by an image's rows and columns in these sections.
    rope = (source.get("text_config") or source).get("rope_parameters") or {}
    for kind in ("deepseek_sparse_attention", "sliding_attention"):
        axes = rope.get(kind) or {}
        if not axes.get("mrope_interleaved") or axes.get("mrope_section") != MROPE_SECTION:
            raise ValueError(f"config.json's {kind} needs interleaved mrope_section {MROPE_SECTION}")
    v = "clip.vision."
    out["min_pixels"] = _int(kv.get(v + "image_min_pixels"), v + "image_min_pixels")
    out["max_pixels"] = _int(kv.get(v + "image_max_pixels"), v + "image_max_pixels")
    expected = {"block_count": out["num_hidden_layers"], "embedding_length": out["hidden_size"],
                "attention.head_count": out["num_attention_heads"],
                "feed_forward_length": out["intermediate_size"], "patch_size": out["patch_size"],
                "projection_dim": out["projection_dim"], "image_size": side,
                "spatial_merge_size": out["spatial_merge_size"]}
    for key, value in expected.items():
        if kv.get(v + key) != value:
            raise ValueError(f"{mmproj.path}: {v + key} is {kv.get(v + key)!r}, the config's "
                             f"{value!r}")
    if (list(kv.get(v + "image_mean", [])) != [0.5] * 3
            or list(kv.get(v + "image_std", [])) != [0.5] * 3):
        raise ValueError(f"{mmproj.path}: expected pixels scaled to [-1, 1]")
    if not np.isclose(float(kv.get(v + "attention.layer_norm_epsilon", np.nan)),
                      out["layer_norm_eps"], rtol=1e-6, atol=0.0):
        raise ValueError(f"{mmproj.path}: the tower's norm epsilon differs from the config's")
    return out


def processor_config(vision: dict) -> dict:
    """The release's image preprocessing as the frontend reads it: sides rounded to whole cells
    within the pixel bounds, a Lanczos resize, and the values (x / 255 - 0.5) / 0.5."""

    return {"image_processor": {
        "patch_size": vision["patch_size"], "merge_size": vision["spatial_merge_size"],
        "min_pixels": vision["min_pixels"], "max_pixels": vision["max_pixels"],
        "max_aspect_ratio": MAX_ASPECT_RATIO, "resample": 1,
        "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
        "image_token": IMAGE_TOKEN}}


def _reshaped(gguf: GGUFFile, tensor: str, stored: tuple[int, ...],
              shape: tuple[int, int]) -> LogicalSource:
    """A convolution's stored weight as the matrix over its flattened (channel, y, x) inputs."""

    info = gguf.info(tensor)
    if tuple(info.shape) != stored:
        raise ValueError(f"{tensor}: stored {tuple(info.shape)}, expected {stored}")
    values = np.ascontiguousarray(gguf.read_direct(tensor).astype(np.float32).reshape(shape))
    return array_source(torch.from_numpy(values), tensor)


def vision_component(base, mmproj: GGUFFile, text: dict) -> tuple[dict, dict[str, bytes]]:
    """The record of the `vision` component beside the text model of config `text`, and its
    resources."""

    vc = vision_config(mmproj, base.config, text)
    name = "resource/vision/processor_config.json"
    return ({"config": vc, "target": "text", "resources": {"processor_config.json": name}},
            {name: _dump_json(processor_config(vc))})


def add_vision(model, mmproj: GGUFFile) -> None:
    """The parameters of the model's `vision` component."""

    from .model import Parameter

    vc = model.components["vision"]["config"]
    h, w, big = vc["hidden_size"], vc["intermediate_size"], vc["projection_dim"]
    patch, merge = vc["patch_size"], vc["spatial_merge_size"]
    merged, grid = h * merge ** 2, vc["position_grid"]
    used = set()

    def matrix(name, shape, inputs, source):
        model.add(Parameter("vision/" + name, shape, source, inputs=("vision/" + inputs,),
                            residency="vision"))

    def stored(tensor, shape):
        used.add(tensor)
        return fp32_source(mmproj, tensor, shape)

    def reshaped(tensor, stored_shape, shape):
        used.add(tensor)
        return _reshaped(mmproj, tensor, stored_shape, shape)

    def vector(name, tensor, shape):
        model.add(Parameter("vision/" + name, shape, stored(tensor, shape), direct_format="fp32",
                            residency="vision"))

    matrix("patch_embedding", (h, 3 * patch * patch), "patches",
           reshaped("v.patch_embd.weight", (h, 3, patch, patch), (h, 3 * patch * patch)))
    vector("patch_bias", "v.patch_embd.bias", (h,))
    vector("position_embedding", "v.position_embd.weight", (grid * grid, h))
    for i in range(vc["num_hidden_layers"]):
        g, p = f"v.blk.{i}.", f"layers/{i}/"
        vector(p + "attention_norm", g + "ln1.weight", (h,))
        vector(p + "attention_norm_bias", g + "ln1.bias", (h,))
        matrix(p + "attention/qkv", (3 * h, h), p + "attention_input",
               stacked([stored(g + f"attn_{role}.weight", (h, h)) for role in "qkv"],
                       g + "attn_qkv.weight"))
        biases = torch.cat([stored(g + f"attn_{role}.bias", (h,)).values() for role in "qkv"])
        model.add(Parameter("vision/" + p + "attention/qkv_bias", (3 * h,),
                            array_source(biases, g + "attn_qkv.bias"), direct_format="fp32",
                            residency="vision"))
        matrix(p + "attention/output", (h, h), p + "attention_output",
               stored(g + "attn_out.weight", (h, h)))
        vector(p + "attention/output_bias", g + "attn_out.bias", (h,))
        vector(p + "mlp_norm", g + "ln2.weight", (h,))
        vector(p + "mlp_norm_bias", g + "ln2.bias", (h,))
        matrix(p + "mlp/up", (w, h), p + "mlp_input", stored(g + "ffn_up.weight", (w, h)))
        vector(p + "mlp/up_bias", g + "ffn_up.bias", (w,))
        matrix(p + "mlp/down", (h, w), p + "mlp_hidden", stored(g + "ffn_down.weight", (h, w)))
        vector(p + "mlp/down_bias", g + "ffn_down.bias", (h,))
    vector("projector/norm", "mm.pre_norm.weight", (h,))
    matrix("projector/up", (merged, merged), "merged",
           reshaped("mm.0.weight", (merged, h, merge, merge), (merged, merged)))
    vector("projector/up_bias", "mm.0.bias", (merged,))
    matrix("projector/out", (big, merged), "projector_hidden",
           reshaped("mm.2.weight", (big, merged, 1, 1), (big, merged)))
    vector("projector/out_bias", "mm.2.bias", (big,))
    vector("image_newline", "v.image_newline", (big,))
    unused = sorted(set(mmproj.tensors) - used)
    if unused:
        raise ValueError(f"{mmproj.path}: tensors without a parameter: {unused[:4]}")


def assign_vision(model, recipe) -> None:
    """The tower's matrices in BF16, rounded to nearest even where the GGUF stores blocks, FP16 or
    FP32 words; vectors and the position grid in FP32."""

    for name, parameter in model.parameters.items():
        if not name.startswith("vision/"):
            continue
        if parameter.projection:
            recipe.assign(name, format="bf16", method=cast_direct, source=parameter.source,
                          activation_policy="A16Only")
        else:
            recipe.assign(name, format="fp32", method=cast_direct, source=parameter.source)
