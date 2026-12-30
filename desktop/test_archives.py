"""Exercise both server archive readers with the same files and late collisions."""

from pathlib import Path
import subprocess
import sys
import tempfile


def unpack(archive, destination, expected, command="unpack"):
    result = subprocess.run([sys.argv[1], command, archive, destination], capture_output=True)
    if result.returncode != expected:
        raise AssertionError((archive, result.returncode, result.stderr))


with tempfile.TemporaryDirectory() as folder:
    root = Path(folder)
    packages = root / "packages"
    packages.mkdir()
    (root / "keep").write_bytes(b"other")
    source = root / "server"
    source.mkdir()
    program = source / "ninfer-serve"
    program.write_bytes(b"program")
    program.chmod(0o755)
    (source / "help").mkdir()
    (source / "help" / "serve").write_bytes(b"help")
    for suffix, options in (("tar.zst", ["--format=gnutar", "--zstd"]), ("7z", ["--format=7zip"])):
        archive = packages / ("server." + suffix)
        out = root / suffix
        out.mkdir()
        note = out / "keep"
        note.write_bytes(b"unchanged")

        def pack(*entries, cwd=root):
            subprocess.run([sys.argv[2], "-E", "tar", "cf", archive, *options, *entries],
                           cwd=cwd, check=True)

        def rejected():
            unpack(archive, out, 30)
            assert list(out.iterdir()) == [note] and note.read_bytes() == b"unchanged"

        # Reject a duplicate, a second package root, a collision with the staged
        # archive and a path that could overwrite the note outside staging.
        pack("server", "server/ninfer-serve")
        rejected()
        (root / "second").write_bytes(b"unexpected")
        pack("server", "second")
        rejected()
        (root / archive.name).write_bytes(b"other")
        pack(archive.name)
        rejected()
        pack("../keep", cwd=source)
        rejected()

        # Cancel inside one file. No partial tree or archive can block a retry.
        program.write_bytes(b"x" * (4 * 1024 * 1024))
        pack("server/ninfer-serve")
        unpack(archive, out, 0, "cancel-unpack")
        assert list(out.iterdir()) == [note] and note.read_bytes() == b"unchanged"

        program.write_bytes(b"program")
        pack("server")
        unpack(archive, out, 0)
        installed = out / "server"
        assert (installed / "ninfer-serve").read_bytes() == b"program"
        assert (installed / "help" / "serve").read_bytes() == b"help"
        if suffix == "tar.zst" and sys.platform != "win32":
            assert (installed / "ninfer-serve").stat().st_mode & 0o100
        assert set(out.iterdir()) == {note, installed} and note.read_bytes() == b"unchanged"
