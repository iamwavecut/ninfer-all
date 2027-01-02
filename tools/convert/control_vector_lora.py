"""Turn a control vector that projects the residual stream into edits of the matrices that write it.

Tundra's control vectors can project instead of add (`--cvec-mode project`): they run
h <- h - s (h . v_l) v_l on every residual stream after layer l. A LoRA cannot repeat that: between
the stream and the next layer's matrices, Qwen4's hyper-connections mix four streams with gates
computed from the input. This edit keeps the directions out of what the layers add to the stream:
each output y of a mixer or an expert becomes y - s V (V^T y), where V spans the first `span`
independent directions that y meets, those of its own layer and the layers after it. The token
embedding and the n-gram input stay as they are.

Two files come out, of the same edit:

- a PEFT LoRA (`adapter_config.json`, `adapter_model.safetensors`) with lora_B = -s V and
  lora_A = V^T W for the attention or DeltaNet output, the shared expert and the routed experts.
  Its A matrices belong to the base checkpoint. It merges with PEFT or at conversion
  (`--source lora=DIR`).
- a `ninfer.direction` GGUF with V and s, which the engine applies to the outputs of any
  quantization of the model (`--lora FILE`), scaled for each request.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from .sources.gguf import GGUFFile, write_gguf
from .sources.safetensors import SafetensorsSource

# The engine's names of the text geometries it edits: layers, hidden width, routed experts.
MODELS = {(40, 2048, 256): "qwen4_35b", (48, 2048, 256): "agnes_31_flash"}
MAXIMUM_SPAN = 4
_LAYER = "model.language_model.layers.{}."
_MIXERS = ("self_attn.o_proj", "linear_attn.out_proj")
_SHARED = "mlp.shared_expert.down_proj"
_EXPERTS = "mlp.experts"


def read_directions(path: Path, layers: int, width: int) -> dict[int, torch.Tensor]:
    """The file's `direction.N` tensors as FP64 unit vectors. Tundra reads a vector's length as its
    layer's strength; one strength serves every layer here, so the lengths must agree."""
    out = {}
    lengths = []
    with GGUFFile(path) as gguf:
        for name in gguf.tensors:
            head, _, index = name.partition(".")
            if head != "direction" or not index.isdigit() or int(index) >= layers:
                raise ValueError(f"{path}: {name} is not a direction of a {layers}-layer model")
            vector = torch.from_numpy(np.array(gguf.read_direct(name))).double().reshape(-1)
            norm = vector.norm()
            if vector.numel() != width or not torch.isfinite(norm) or not norm:
                raise ValueError(f"{path}: {name} is not a finite nonzero vector of {width} values")
            out[int(index)] = vector / norm
            lengths.append(norm.item())
    if not out:
        raise ValueError(f"{path}: no direction.N tensors")
    if max(lengths) > 1.01 * min(lengths):
        raise ValueError(f"{path}: the vectors are {min(lengths):.3g} to {max(lengths):.3g} long. "
                         "A control vector that adds, or one with a strength per layer, has no "
                         "such edit")
    return out


def bases(directions: dict[int, torch.Tensor], layers: int, span: int) -> list[torch.Tensor]:
    """For the writes of each layer, an orthonormal basis [width, <= span] of the first `span`
    independent directions they meet. Empty past the last direction."""
    out = []
    width = next(iter(directions.values())).numel()
    for layer in range(layers):
        ahead = torch.zeros(width, 0, dtype=torch.float64)
        basis = ahead
        for index in sorted(directions):
            if index < layer or ahead.shape[1] == span:
                continue
            tried = torch.cat([ahead, directions[index][:, None]], 1)
            q, triangle = torch.linalg.qr(tried)
            # A file may repeat one direction at many layers.
            if triangle.diagonal().abs().min() >= 1e-3:
                ahead, basis = tried, q * triangle.diagonal().sign()
        out.append(basis.float())
    return out


def write_direction(path: Path, architecture: str, edits: list[torch.Tensor],
                    strength: float) -> None:
    tensors = []
    for layer, basis in enumerate(edits):
        for role in ("attn_output", "ffn_output") if basis.shape[1] else ():
            values = torch.full((basis.shape[1],), strength)
            for key, value in (("basis", basis.contiguous()), ("strength", values)):
                tensors.append((f"blk.{layer}.{role}.{key}", tuple(value.shape), 0,
                                value.numpy().tobytes()))
    write_gguf(path, {"general.architecture": architecture, "general.type": "adapter",
                      "adapter.type": "ninfer.direction"}, tensors)


def lora_factors(source: SafetensorsSource, edits: list[torch.Tensor], strength: float,
                 span: int) -> dict[str, torch.Tensor]:
    """PEFT's factors. Layers with fewer directions get zero rows, so every rank is `span`."""
    out = {}

    def add(module: str, basis: torch.Tensor, product: torch.Tensor) -> None:
        name = "base_model.model." + module
        for side, value in (("A", product), ("B", -strength * basis)):
            half = value.half()
            if not torch.isfinite(half).all():
                raise ValueError(f"{module}: lora_{side} overflows FP16")
            out[f"{name}.lora_{side}.weight"] = half.contiguous()

    for layer, edit in enumerate(edits):
        if not edit.shape[1]:
            continue
        basis = torch.nn.functional.pad(edit, (0, span - edit.shape[1]))
        prefix = _LAYER.format(layer)
        mixers = [name for name in _MIXERS if source.has(prefix + name + ".weight")]
        if len(mixers) != 1:
            raise ValueError(f"layer {layer}: expected one of {_MIXERS}")
        for name in (mixers[0], _SHARED):
            key = prefix + name + ".weight"
            weight = source.read_flat(key).float().reshape(source.describe(key).shape)
            add(prefix + name, basis, basis.T @ weight)
        key = prefix + _EXPERTS + ".down_proj"
        experts, outputs, inputs = source.describe(key).shape
        weight = source.read_flat(key).float().reshape(experts, outputs, inputs)
        # PEFT stacks one [rank, inputs] block an expert in A and runs over the experts within
        # each rank in B (`ParamWrapper.get_delta_weight`).
        add(prefix + _EXPERTS, basis.repeat_interleave(experts, 1),
            torch.einsum("or,eoi->eri", basis, weight).reshape(experts * span, inputs))
    return out


def convert(vector: Path, model: Path, strength: float, span: int, out_lora: Path | None,
            out_direction: Path | None, base: str | None = None) -> None:
    if not 1 <= span <= MAXIMUM_SPAN or not 0 < strength < float("inf"):
        raise ValueError(f"use a positive strength and a span of 1 to {MAXIMUM_SPAN}")
    if out_direction is not None and (out_direction.suffix != ".gguf" or
                                      out_direction.resolve() == vector.resolve()):
        raise ValueError("write the direction adapter to a separate .gguf file")
    config = json.loads((model / "config.json").read_text())
    text = config.get("text_config", config)
    layers, width = text["num_hidden_layers"], text["hidden_size"]
    edits = bases(read_directions(vector, layers, width), layers, span)
    architecture = MODELS.get((layers, width, text.get("num_experts")))
    if out_direction is not None and architecture is None:
        raise ValueError(f"{model}: the engine has no direction adapter for this geometry")
    if out_lora is not None:
        with SafetensorsSource(model) as source:
            factors = lora_factors(source, edits, strength, span)
    if out_direction is not None:
        out_direction.parent.mkdir(parents=True, exist_ok=True)
        write_direction(out_direction, architecture, edits, strength)
    if out_lora is not None:
        out_lora.mkdir(parents=True, exist_ok=True)
        save_file(factors, out_lora / "adapter_model.safetensors", {"format": "pt"})
        (out_lora / "adapter_config.json").write_text(json.dumps({
            "peft_type": "LORA", "task_type": "CAUSAL_LM", "inference_mode": True,
            "base_model_name_or_path": base,
            "r": span, "lora_alpha": span, "lora_dropout": 0.0, "bias": "none",
            "fan_in_fan_out": False, "init_lora_weights": True,
            "target_modules": ["self_attn.o_proj", "linear_attn.out_proj",
                               "mlp.shared_expert.down_proj"],
            "target_parameters": ["mlp.experts.down_proj"]}, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--vector", type=Path, required=True, help="GGUF with direction.N tensors")
    parser.add_argument("--model", type=Path, required=True,
                        help="base checkpoint; --out-direction reads only its config.json")
    parser.add_argument("--strength", type=float, default=1.5,
                        help="1 removes the directions from each output, more reverses them")
    parser.add_argument("--span", type=int, default=3,
                        help="how many of the directions ahead of it each output loses")
    parser.add_argument("--out-lora", type=Path, help="directory of the PEFT LoRA")
    parser.add_argument("--base", help="the base model's repository, for the LoRA's config")
    parser.add_argument("--out-direction", type=Path, help="NInfer-all GGUF for --lora")
    args = parser.parse_args()
    if args.out_lora is None and args.out_direction is None:
        parser.error("name --out-lora, --out-direction or both")
    convert(**vars(args))
