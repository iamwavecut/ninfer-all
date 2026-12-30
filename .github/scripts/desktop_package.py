"""Build and check a versioned archive from cmake --install, on its native runner."""
from pathlib import Path
import hashlib
import platform
import plistlib
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile


TARGETS = ("linux-x64", "linux-arm64", "windows-x64", "windows-arm64", "macos-x64", "macos-arm64")
APP = "NInfer-all.app/Contents"


def name(target, version):
    suffix = "tar.gz" if target.startswith("linux-") else "zip"
    return f"NInfer-all-{version}-{target}.{suffix}"


def deb(target, version):
    arch = {"linux-x64": "amd64", "linux-arm64": "arm64"}[target]
    return f"NInfer-all-{version}-{arch}.deb"


def paths(target):
    if target.startswith("macos-"):
        return f"{APP}/MacOS/ninfer-desktop", f"{APP}/Resources/licenses"
    return ("ninfer-desktop.exe" if target.startswith("windows-") else "ninfer-desktop"), "licenses"


def digest(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_checksums(folder):
    # The update service accepts a Desktop release only with this exact manifest name.
    manifest = folder / "SHA256SUMS.txt"
    sums = "".join(f"{digest(p)}  {p.name}\n" for p in sorted(folder.iterdir()) if p != manifest)
    manifest.write_bytes(sums.encode())


def inspect_archive(archive, target, version):
    binary, licenses = paths(target)
    if target.startswith("linux-"):
        with tarfile.open(archive, "r:gz") as tar:
            if not tar.getmember(binary).mode & 0o111:
                raise ValueError("Non-executable program")
            return inspect_files(tar.extractfile, binary, licenses, version)
    with zipfile.ZipFile(archive) as package:
        if target.startswith("macos-"):
            if not package.getinfo(binary).external_attr >> 16 & 0o111:
                raise ValueError("Non-executable Mac program")
            package.getinfo(f"{APP}/_CodeSignature/CodeResources")
            package.getinfo(f"{APP}/Info.plist")
        return inspect_files(package.open, binary, licenses, version)


def inspect_files(reader, program, licenses, version):
    with reader(licenses + "/desktop-version.txt") as f:
        if f.read().decode().strip() != version:
            raise ValueError("Wrong Desktop version")
    with reader(licenses + "/LICENSE") as f:
        if f.read() != Path("LICENSE").read_bytes():
            raise ValueError("Incorrect license")
    with reader(program) as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def bundle(root, version):
    app = root / APP
    (app / "MacOS").mkdir(parents=True)
    (app / "Resources").mkdir()
    shutil.move(root / "ninfer-desktop", app / "MacOS/ninfer-desktop")
    shutil.move(root / "licenses", app / "Resources/licenses")
    day, serial = version.split(".")
    stamp = day.replace("-", "")
    info = dict(CFBundleExecutable="ninfer-desktop", CFBundleIdentifier="org.ninfer.all",
                CFBundleName="NInfer-all", CFBundleDisplayName="NInfer-all", CFBundlePackageType="APPL",
                CFBundleVersion=f"{stamp}.{serial}", CFBundleShortVersionString=f"{stamp[:4]}.{int(stamp[4:])}.{serial}",
                NSHighResolutionCapable=True)
    (app / "Info.plist").write_bytes(plistlib.dumps(info))
    subprocess.run(["codesign", "--force", "--sign", "-", app.parent], check=True)
    subprocess.run(["codesign", "--verify", "--deep", "--strict", app.parent], check=True)


def package(target, version, root, out):
    if not re.fullmatch(r"\d{4}-\d\d-\d\d\.[1-9]\d{0,7}", version):
        raise ValueError("Not a Desktop release version")
    arch = {"x86_64": "x64", "amd64": "x64", "aarch64": "arm64", "arm64": "arm64"}[platform.machine().lower()]
    system = {"darwin": "macos", "win32": "windows", "linux": "linux"}[sys.platform]
    if target != f"{system}-{arch}":
        raise ValueError(f"{target} on {system}-{arch}")
    out.mkdir(parents=True, exist_ok=True)
    if system != "windows":
        subprocess.run(["strip", root / "ninfer-desktop"], check=True)
    if system == "macos":
        bundle(root, version)
    executable, licenses = paths(target)
    binary = root / executable
    if subprocess.check_output([binary, "--version"], text=True).strip() != f"NInfer-all {version}":
        raise ValueError("Installed executable version mismatch")
    archive = out / name(target, version)
    if system == "linux":
        with tarfile.open(archive, "w:gz") as tar:
            for path in (executable, licenses):
                tar.add(root / path, arcname=path)
        installer = out / deb(target, version)
        subprocess.run(["sh", "desktop/package-debian.sh", root, installer], check=True)
        with tempfile.TemporaryDirectory() as tmp:
            check_deb(installer, target, version, digest(binary), Path(tmp))
    else:
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as z:
            for path in sorted(root.rglob("*")):
                if path.is_file():
                    z.write(path, path.relative_to(root))
    if inspect_archive(archive, target, version) != digest(binary):
        raise ValueError("Archived executable mismatch")


def check_deb(installer, target, version, binary, directory):
    for field, expected in (("Architecture", "amd64" if target == "linux-x64" else "arm64"),
                            ("Version", version), ("Package", "ninfer-desktop")):
        actual = subprocess.check_output(["dpkg-deb", "-f", installer, field], text=True).strip()
        if actual != expected:
            raise ValueError(f"{installer} has {field} {actual}")
    subprocess.run(["dpkg-deb", "-x", installer, directory], check=True)
    if digest(directory / "usr/bin/ninfer-desktop") != binary:
        raise ValueError("Debian binary mismatch")


if __name__ == "__main__":
    package(sys.argv[1], sys.argv[2], Path(sys.argv[3]).resolve(), Path(sys.argv[4]).resolve())
