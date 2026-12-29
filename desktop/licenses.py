"""Copy notices for the packages selected by Cargo for the target."""
from pathlib import Path
import json
import shutil
import subprocess
import sys

cargo, target, dest = sys.argv[1:]
if not target:
    target = next(line.split(": ")[1] for line in subprocess.check_output(
        ["rustc", "-vV"], text=True).splitlines() if line.startswith("host: "))
result = subprocess.check_output(
    [cargo, "metadata", "--locked", "--format-version", "1", "--filter-platform", target])
out = Path(dest)
out.mkdir(parents=True, exist_ok=True)
manifest = []
for package in json.loads(result)["packages"]:
    if package["source"] is None:
        continue
    root = Path(package["manifest_path"]).parent
    key = f'{package["name"]}-{package["version"]}'
    manifest.append(f'{key}  {package["license"] or "See package"}  https://crates.io/crates/{package["name"]}/{package["version"]}')
    for file in root.iterdir():
        if not file.name.upper().startswith(("LICENSE", "LICENCE", "NOTICE", "COPYING")):
            continue
        if file.is_file():
            (out / key).mkdir(exist_ok=True)
            shutil.copyfile(file, out / key / file.name)
        elif file.is_dir():
            shutil.copytree(file, out / key / file.name, dirs_exist_ok=True)
(out / "PACKAGES.txt").write_text("\n".join(sorted(manifest)) + "\n", encoding="utf-8")
