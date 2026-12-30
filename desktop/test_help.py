"""Check the launcher's public help and argument errors without a graphical session."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def run(*args, ok=True, **locale):
    result = subprocess.run(
        [sys.argv[1], *args], env={**os.environ, "SDL_VIDEO_DRIVER": "missing", **locale},
        capture_output=True, encoding="utf-8", timeout=10,
    )
    if result.returncode != (0 if ok else 1):
        raise AssertionError((args, result.returncode, result.stdout, result.stderr))
    return result.stdout if ok else result.stderr


with tempfile.TemporaryDirectory() as folder:
    data = Path(folder) / "unused"
    help_text = {}
    errors = set()
    for lang in ("ru", "en", "de", "es", "fr", "pt", "zh", "ja"):
        text = run("--language", lang, "--help", "--data-dir", str(data))
        assert run("-h", "--language", lang) == text
        for switch in ("data-dir", "capture", "language", "theme", "version", "help", "cpu"):
            assert f"--{switch}" in text, (lang, switch)
        help_text[lang] = text
        error = run("--language", lang, "--data-dir", ok=False)
        assert "--data-dir" in error
        errors.add(error)
    assert len(set(help_text.values())) == len(errors) == 8
    assert "справку" in help_text["ru"] and "Show this help" not in help_text["ru"]
    assert "Неизвестный параметр" in run("--wrong", "--language", "ru", ok=False)
    assert "пропущено значение" in run("--theme", "--language", "ru", ok=False)
    assert not data.exists()
    folder_args = ["--data-dir", str(data)]
    data.mkdir()
    settings = data / "settings.json"
    saved = json.dumps({
        "format": 1, "language": "fr", "active": "Local",
        "profiles": {"Local": {"model": "", "args": {}}},
    })
    settings.write_text(saved, encoding="utf-8")
    assert run("--help", *folder_args) == help_text["fr"]
    assert run(*folder_args, "--language", "ja", "-h") == help_text["ja"]
    assert settings.read_text(encoding="utf-8") == saved
    if sys.platform.startswith("linux"):
        env = dict(LC_ALL="ru_RU.UTF-8", LANGUAGE="")
        assert run(*folder_args, "--language", "system", "-h", **env) == help_text["ru"]
        settings.write_text("invalid", encoding="utf-8")
        assert run("--help", *folder_args, **env) == help_text["ru"]
        assert settings.read_text(encoding="utf-8") == "invalid"
        settings.unlink()
        assert run(*folder_args, "--help", **env) == help_text["ru"]
