"""Publication decisions, package contents, and signed update receipts."""
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / ".github/scripts"))
import desktop_package as package
import desktop_release as release


class DesktopReleaseTest(unittest.TestCase):
    def test_channels(self):
        for path in ("catalog/models.json", "scripts/model-catalog.txt", "docs/desktop.md",
                     "desktop/test.cpp", "src/runtime/engine/device_profiles.json",
                     "src/serve/main.cpp", ".github/workflows/native-release.yml"):
            self.assertFalse(release.changed({path}), path)
        for path in ("desktop/cpu/Cargo.lock", "desktop/launcher.cpp", "desktop/fonts/UI-JP.ttf",
                     "docs/server-options.md", "src/serve/serve_options.cpp", "src/core/dtype.h",
                     "third_party/nlohmann/json.hpp", "site/logo.svg", "src/product/loop_depth_options.h"):
            self.assertTrue(release.changed({path}), path)
        self.assertTrue(release.changed({"desktop/test.cpp"}, checks=True))

    def test_latest_success(self):
        def record(tag, published, **extra):
            return dict(dict(tag_name=tag, published_at=published, prerelease=False, draft=False), **extra)
        releases = [
            record("2026-12-30.8", "2026-12-30T21:00:00Z"),
            record("desktop-2026-12-30.3", None, draft=True),
            record("desktop-2026-12-30.2", "2026-12-30T15:00:00Z", prerelease=True),
            record("desktop-2026-12-29.9", "2026-12-29T23:00:00Z"),
            record("desktop-2026-12-30.1", "2026-12-30T14:00:00Z"),
        ]
        self.assertEqual(release.latest(releases), releases[-1])
        self.assertIsNone(release.latest(releases[:3]))
        tags = {r["tag_name"] for r in releases} | {"desktop-2026-12-30.4"}
        self.assertEqual(release.version("2026-12-30", tags), "2026-12-30.5")
        self.assertEqual(release.version("2026-12-31", tags), "2026-12-31.1")

    def test_update_service_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for target in package.TARGETS:
                files = [package.name(target, "2026-12-30.1")]
                if target.startswith("linux-"):
                    files.append(package.deb(target, "2026-12-30.1"))
                for filename in files:
                    (folder / filename).write_bytes(target.encode())
                    (folder / (filename + ".sig")).write_bytes(b"proof")
            package.write_checksums(folder)
            entries = (folder / "SHA256SUMS.txt").read_text().splitlines()
            self.assertEqual(len(entries), 16)
            for entry in entries:
                checksum, filename = entry.split("  ")
                self.assertEqual(checksum, hashlib.sha256((folder / filename).read_bytes()).hexdigest())

    def test_signature(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            version = "2026-12-30.1"
            target = "windows-arm64"
            asset = work / package.name(target, version)
            with zipfile.ZipFile(asset, "w") as archive:
                archive.writestr("ninfer-desktop.exe", b"fixture")
                archive.write(ROOT / "LICENSE", "licenses/LICENSE")
                archive.writestr("licenses/desktop-version.txt", version + "\n")
            binary = package.inspect_archive(asset, target, version)
            self.assertEqual(binary, hashlib.sha256(b"fixture").hexdigest())
            with self.assertRaises(ValueError):
                package.inspect_archive(asset, target, "2026-12-30.2")
            key = work / "test.pem"
            subprocess.run(["openssl", "genpkey", "-algorithm", "ED25519", "-out", key], check=True)
            public = work / "public.pem"
            subprocess.run(["openssl", "pkey", "-in", key, "-pubout", "-out", public], check=True)
            proof = release.proof(asset, target, version, binary, key, work)
            self.assertEqual(len(proof), 194)
            digest, signature = proof.decode().splitlines()
            self.assertEqual(digest, binary)
            verification = ["openssl", "pkeyutl", "-verify", "-rawin", "-pubin", "-inkey", public,
                            "-in", work / "input", "-sigfile", work / "sig"]
            (work / "sig").write_bytes(bytes.fromhex(signature))
            for arch, ok in ((target, True), ("windows-x64", False)):
                message = "\n".join(["NInfer-all desktop v1", "desktop-" + version, arch, asset.name,
                                     str(asset.stat().st_size), package.digest(asset), digest, ""])
                (work / "input").write_bytes(message.encode())
                self.assertEqual(subprocess.run(verification, capture_output=True).returncode == 0, ok)

    def test_release_is_atomic(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(release, "sign", side_effect=ValueError("incomplete set")), \
                    patch.object(release, "git", return_value=""), \
                    patch.object(release, "paths_between", return_value=set()), \
                    patch.object(release, "releases", return_value=[]), \
                    patch.dict(release.os.environ, GITHUB_REF="refs/heads/master", GITHUB_SHA="a",
                               BASELINE="", DESKTOP_SIGNING_KEY="test"), \
                    patch("subprocess.run") as run:
                with self.assertRaisesRegex(ValueError, "incomplete set"):
                    release.publish(Path(tmp), "2026-12-30.1")
                self.assertFalse(any(c.args[0][:2] == ["gh", "release"] for c in run.call_args_list))
