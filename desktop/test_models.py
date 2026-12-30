"""Exercise both real directory encodings without model weights, a GPU or a display."""

import hashlib
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.artifact import v4


def write_entry(path, version, components):
    payload = b"x"
    data = {
        "components": {name: {"config": config} for name, config in components.items()},
        "objects": [
            {"id": "test", "kind": "resource", "encoding": "raw_bytes_v1", "offset": 0, "bytes": 1}
        ],
        "files": [{"path": None, "payload_bytes": 1}],
        "bindings": {},
        "uses": [],
    }
    if list(components) == ["loop"]:
        data["metadata"] = {"overlay": True}
        data["components"]["loop"]["target"] = "text"
    raw = (
        v4.encode(data, v4.Storage([v4.Extent(0, 0, 1)]), None, hashlib.sha256(payload).digest())
        if version == 4 else v4.canonical(data)
    )
    header = struct.pack("<7sBQ16s", b"NINFER", version, len(raw), hashlib.sha256(raw).digest()[:16])
    path.write_bytes((header + raw).ljust(4096, b"\0") + payload)


def fixtures(root, version):
    for name in (
        "Qwen3_5", "Qwen3_5Moe", "Qwen4", "Qwen4Exp", "Gemma4", "DeepseekV41",
        "Inkling2", "HYV4Flash", "Flint", "Mistral5", "MuseGlimmer", "Future",
    ):
        text = {
            "architectures": [name + "ForCausalLM"],
            "max_position_embeddings": 32768,
            "hidden_size": 2048,
            "vocab_size": 248320,
            "num_hidden_layers": 40,
        }
        components = {"text": text}
        if name == "Qwen4Exp":
            text.update(hc_count=4, num_experts=256, moe_intermediate_size=512)
        if name == "Inkling2":
            text.update(num_hidden_layers=24, loop={"num_passes": 3, "core_start": 4, "core_end": 16})
            components["dspark"] = {"block_size": 8}
        if name in ("Gemma4", "Qwen4Exp", "Mistral5"):
            components.update(mtp={}, vision={})
        if name == "DeepseekV41":
            components["dspark"] = {"block_size": 5}
        if name == "Qwen3_5":
            write_entry(root / "embedded-loop.ninfer", version, {**components, "loop": {}})
        if name == "MuseGlimmer":
            components["dflash2"] = {"block_size": 16}
            write_entry(root / "embedded-edit.ninfer", version, {
                **components, "ablation": {"architectures": ["MuseGlimmerAblation"]}
            })
        if name == "Qwen4Exp":
            write_entry(root / "large.ninfer", version, {"text": dict(text, num_experts=512)})
        if name == "HYV4Flash":
            components["dfly2"] = {"block_size": 6}
            write_entry(root / "hy4-vision.ninfer", version, {**components, "vision": {}})
        write_entry(root / (name + ".ninfer"), version, components)
        if name == "Qwen4Exp":
            write_entry(root / "Edge0.ninfer", version, {
                "text": dict(text, latent_moe={"groups": 8}, hidden_size=2560)
            })

    write_entry(root / "action.ninfer", version, {"text": {"architectures": ["DexterPolicy"]}})
    for layers in (40, 48):
        write_entry(root / f"draft-{layers}.ninfer", version, {
            "dspine": {"architectures": ["DSpineDraftModel"], "model_type": "qwen3",
                       "num_target_layers": layers,
                       "vocab_size": 248320, "hidden_size": 2048, "block_size": 6}
        })
    pair = {
        "architectures": ["Qwen4DmtpDraftModel"], "block_size": 8, "target": "Qwen4-35B-A3B",
        "target_layer_ids": [0, 10, 20, 30, 39], "mask_token_id": 248280,
        "max_position_embeddings": 262144,
    }
    write_entry(root / "pair.ninfer", version, {"dmtp": pair})
    write_entry(root / "wrong.ninfer", version, {"dmtp": dict(pair, target="other")})
    write_entry(root / "table.ninfer", version, {"ngram": {}})
    write_entry(root / "loop.ninfer", version, {"loop": {}})
    if version == 4:
        raw = bytearray((root / "Flint.ninfer").read_bytes())
        raw[40] ^= 1  # directory CRC
        (root / "bad.ninfer").write_bytes(raw)
    else:
        (root / "bad.ninfer").write_bytes((root / "Flint.ninfer").read_bytes()[:-1])


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        for version in (3, 4):
            fixtures(root, version)
            subprocess.run([sys.argv[1], "--model-limits", str(root)], check=True)
            print(f"v{version} model limits passed")
