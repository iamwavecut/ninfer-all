"""Embed the checked-out server's options and model catalog. No network access."""
from pathlib import Path
import json
import re
import sys

here = Path(__file__).parent
root = here.parent
source = (root / "src/serve/serve_options.cpp").read_text(encoding="utf-8")
source += "".join(p.read_text(encoding="utf-8") for p in (root / "src/product").glob("*_options.h"))
switches = set(re.findall(r'switch_option\(\w+,\s*"([\w-]+)"', source))
arguments = set(re.findall(r'(?:arg|option|flag)\s*[!=]=\s*"--([\w-]+)"', source))
options = {}


def add(key, kind, default, help_text, group):
    if key.startswith("no-") and key[3:] in switches:
        key = key[3:]
    if key == "vram-headroom-mib":
        return
    if key in switches:
        kind = "switch"
        if re.search(r"\bon\.?$", default.split(" (")[0]):
            default = "on"
    if key not in switches | arguments | {"config", "cuda-backend"}:
        raise ValueError(f"Unknown option {key}")
    options[key] = [group, kind or "flag", default, help_text]


def clean(s):
    return re.sub(r"\[([^]]+)\]\([^)]+\)", r"\1", s).replace(chr(96), "").strip()


reference = (root / "docs/server-options.md").read_text(encoding="utf-8")
for chapter in re.split("^### ", reference, flags=re.M)[1:]:
    title, *sections = re.split("^#### ", chapter, flags=re.M)
    for section in sections:
        head, body = section.split("\n", 1)
        usage = next((line for line in body.splitlines() if "**Default**" in line), "")
        syntax, _, default = usage.partition("**Default**")
        if not usage:
            syntax, default = body.strip().splitlines()[0], "off"
        names = re.findall(r"`--([\w-]+)([^`]*)`", syntax)
        if not usage:
            names = names[:1]
        for key, kind in names or [(head.strip("`")[2:], "")]:
            add(key, kind.strip(), clean(default).split(";")[0],
                clean(body.replace(usage, "").strip().split("\n\n")[0]), title.strip())

add("vision-offload", "on|off", "off", "Move vision weights to host memory.", "Vision")
add("auto-resume", "switch", "on", "Resume a suspended model on request.", "Several models and model suspend")
add("draft-gemv-order", "switch", "off", "Fixed DFlash2 single-token reduction order.", "Speculative decoding")
add("config", "FILE", "unset", "INI or JSON files in order, one path per line.", "Network and identity")
add("cuda-backend", "auto|12|13", "auto", "CUDA backend of the portable package.", "Graphs and device clocks")
missing = switches | arguments
missing -= options.keys() | {"vram-headroom-mib"}
if missing:
    raise ValueError(f"Missing desktop argument metadata: {sorted(missing)}")
models = []
for line in (root / "scripts/model-catalog.txt").read_text(encoding="utf-8").splitlines():
    if not line or line.startswith("#"):
        continue
    key, kind, repo, rev, file, size, digest, needs, config, title = line.split("|")
    if Path(file).name != file or not re.fullmatch("[a-f0-9]{64}", digest):
        raise ValueError(file)
    models.append([key, kind, repo, rev, file, int(size), digest, needs, config, title])
resources = dict(options=options, models=models, license=(root / "LICENSE").read_text(encoding="utf-8"))
for key in ["routes", "labels", "companions"]:
    resources[key] = json.loads((here / f"{key}.json").read_text(encoding="utf-8"))
payload = json.dumps(resources, ensure_ascii=False, separators=(",", ":"))
print(f"{len(options)} server options, {len(models)} artifacts")
with Path(sys.argv[1]).open("w", encoding="utf-8") as out:
    print("static constexpr const char *resources[] = {", file=out)
    for start in range(0, len(payload), 3500):
        print(json.dumps(payload[start:start+3500], ensure_ascii=False) + ",", file=out)
    print("};", file=out)
