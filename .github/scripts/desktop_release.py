"""Select Desktop inputs independently of native releases and publish a complete signed set."""
import datetime
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from change_scopes import include_lines, reached_sources
from desktop_package import TARGETS, check_deb, deb, digest, inspect_archive, name
from master_push import git, paths_between


TAG = re.compile(r"desktop-(\d{4}-\d\d-\d\d)\.([1-9]\d{0,7})")
KEY = Path("desktop/publisher.hex")
WORKFLOW = ".github/workflows/desktop.yml"


def changed(paths, *, checks=False):
    """Match the CMake sources, their project includes and generated data, except the live catalog."""
    if checks and any(p.startswith(("desktop/", ".github/scripts/desktop_", "tools/artifact/"))
                      or p in (WORKFLOW, "catalog/models.json", "tests/release/test_desktop.py")
                      for p in paths):
        return True
    if any((p.startswith("desktop/") and not p.startswith("desktop/test"))
           or p in ("LICENSE", "docs/server-options.md", "third_party/nlohmann/LICENSE.MIT",
                    "site/logo.svg", ".github/scripts/desktop_package.py")
           or re.fullmatch(r"src/product/[^/]+_options\.h", p) for p in paths):
        return True
    shared = {p for p in paths if p.startswith(("src/", "include/", "third_party/"))}
    if not shared:
        return False
    units = set(re.findall(r"\.\./((?:src|include|third_party)/[\w./-]+\.cpp)\b",
                           Path("desktop/CMakeLists.txt").read_text()))
    affected = reached_sources(shared, include_lines(("src/", "include/", "desktop/", "third_party/")))
    return bool(units & affected) or any(p.startswith("desktop/") and not p.startswith("desktop/test")
                                         for p in affected)


def latest(releases):
    published = [r for r in releases if not r["draft"] and not r["prerelease"]
                 and TAG.fullmatch(r["tag_name"])]
    return max(published, key=lambda r: r["published_at"], default=None)


def version(day, tags):
    used = [int(m[2]) for tag in tags if (m := TAG.fullmatch(tag)) and m[1] == day]
    return f"{day}.{max(used, default=0) + 1}"


def api(endpoint, *args):
    return subprocess.check_output(["gh", "api", f"repos/{os.environ['GITHUB_REPOSITORY']}/{endpoint}",
                                    *args], text=True)


def releases():
    records = api("releases?per_page=100", "--paginate", "--jq",
                  '.[] | select(.tag_name | startswith("desktop-")) | '
                  '{tag_name,draft,prerelease,published_at} | @json')
    return [json.loads(line) for line in records.splitlines()]


def plan():
    head = os.environ["GITHUB_SHA"]
    event = os.environ["GITHUB_EVENT_NAME"]
    can_publish = event != "pull_request" and os.environ["GITHUB_REF"] == "refs/heads/master"
    listed = releases() if can_publish else []
    previous = latest(listed)
    if event == "pull_request":
        build = changed(paths_between(os.environ["BASE"], head), checks=True)
    else:
        build = not previous or changed(paths_between("refs/tags/" + previous["tag_name"], head))
    tags = set(git("tag", "--list", "desktop-*").splitlines()) | {r["tag_name"] for r in listed}
    release = version(datetime.datetime.now(datetime.timezone.utc).date().isoformat(), tags)
    print(f"version={release}")
    print(f"build={str(build or event == 'workflow_dispatch').lower()}")
    print(f"publish={str(can_publish and build).lower()}")
    print(f"baseline={previous['tag_name'] if previous else ''}")


def proof(path, target, version, binary, key, work):
    message = (f"NInfer-all desktop v1\ndesktop-{version}\n{target}\n{path.name}\n"
               f"{path.stat().st_size}\n{digest(path)}\n{binary}\n").encode()
    data = work / "message"
    data.write_bytes(message)
    signature = subprocess.check_output(
        ["openssl", "pkeyutl", "-sign", "-rawin", "-inkey", key, "-in", data])
    if len(signature) != 64:
        raise ValueError("Invalid Ed25519 signature length")
    sig = work / "signature"
    sig.write_bytes(signature)
    subprocess.run(["openssl", "pkeyutl", "-verify", "-rawin", "-pubin", "-inkey", work / "public.pem",
                    "-in", data, "-sigfile", sig], check=True)
    return (binary + "\n" + signature.hex() + "\n").encode()


def sign(folder, version, key, public):
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        der = subprocess.check_output(["openssl", "pkey", "-in", key, "-pubout", "-outform", "DER"])
        if der[-32:].hex() != public:
            raise ValueError("Desktop signing key does not match the compiled publisher")
        subprocess.run(["openssl", "pkey", "-in", key, "-pubout", "-out", work / "public.pem"], check=True)
        files = {}
        for target in TARGETS:
            archive = folder / name(target, version)
            binary = inspect_archive(archive, target, version)
            files[archive] = target, binary
            if target.startswith("linux-"):
                installer = folder / deb(target, version)
                check_deb(installer, target, version, binary, work / target)
                files[installer] = target, binary
        if set(folder.iterdir()) != files.keys():
            raise ValueError("Unexpected release files")
        for path, (target, binary) in files.items():
            path.with_name(path.name + ".sig").write_bytes(proof(path, target, version, binary, key, work))
    sums = "".join(f"{digest(p)}  {p.name}\n" for p in sorted(folder.iterdir()))
    (folder / "SHA256SUMS").write_bytes(sums.encode())


def publish(folder, version):
    tag = f"desktop-{version}"
    head = os.environ["GITHUB_SHA"]
    if not TAG.fullmatch(tag) or os.environ["GITHUB_REF"] != "refs/heads/master":
        raise ValueError("Desktop can publish only from master")
    git("fetch", "--quiet", "origin", "master")
    tip = git("rev-parse", "FETCH_HEAD").strip()
    subprocess.run(["git", "merge-base", "--is-ancestor", head, tip], check=True)
    if changed(paths_between(head, tip)):
        print("A newer Desktop build supersedes this one")
        return
    listed = releases()
    previous = latest(listed)
    if (previous["tag_name"] if previous else "") != os.environ["BASELINE"]:
        raise ValueError("Published Desktop baseline changed")
    if any(r["tag_name"] == tag for r in listed) or git("ls-remote", "--tags", "origin", "refs/tags/" + tag):
        raise ValueError("Desktop version already reserved")
    with tempfile.TemporaryDirectory() as tmp:
        key = Path(tmp) / "key.pem"
        key.write_text(os.environ.pop("DESKTOP_SIGNING_KEY").strip() + "\n")
        sign(folder, version, key, KEY.read_text().strip())
    notes = ("NInfer-all Desktop for Windows, Linux and macOS on x64 and ARM64. "
             "Choose one archive for your system or the corresponding Debian package. "
             "The CUDA server and model files are separate. Server packages are available for "
             "Windows x64 and Linux x64. macOS bundles have an ad hoc signature and are not notarized.\n\n"
             "[Desktop guide](https://iamwavecut.github.io/ninfer-all/docs/desktop.html) · "
             "[Server downloads](https://github.com/iamwavecut/ninfer-all/releases/latest)")
    subprocess.run(["gh", "release", "create", tag, "--target", head, "--draft", "--latest=false",
                    "--title", "NInfer-all Desktop " + version, "--notes", notes,
                    *sorted(folder.iterdir())], check=True)
    record = json.loads(api("releases?per_page=100", "--jq", f'.[] | select(.tag_name == "{tag}")'))
    uploaded = {a["name"]: (a["size"], a["digest"]) for a in record["assets"]}
    expected = {p.name: (p.stat().st_size, "sha256:" + digest(p)) for p in folder.iterdir()}
    if not record["draft"] or record["target_commitish"] != head or uploaded != expected:
        raise ValueError("Draft asset verification failed")
    endpoint = "releases/" + str(record["id"])
    live = json.loads(api(endpoint, "-X", "PATCH", "-F", "draft=false", "-f", "make_latest=false"))
    if live["draft"] or live["prerelease"] or live["tag_name"] != tag:
        raise ValueError("Release did not publish")
    if json.loads(api("releases/latest"))["tag_name"].startswith("desktop-"):
        raise ValueError("Server latest moved")
    print(live["html_url"])


if __name__ == "__main__":
    if sys.argv[1:] == ["plan"]:
        plan()
    elif len(sys.argv) == 4 and sys.argv[1] == "publish":
        publish(Path(sys.argv[2]), sys.argv[3])
    else:
        raise SystemExit("Expected plan or publish DIRECTORY VERSION")
