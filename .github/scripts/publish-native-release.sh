#!/usr/bin/env bash
# Publish an immutable source snapshot only after all Windows and Linux packages pass their checks.
set -euo pipefail
: "${GITHUB_REPOSITORY:?}" "${GITHUB_SHA:?}" "${GITHUB_REF:?}" "${NINFER_VERSION:?the release tag the binaries report}"
[[ "$GITHUB_REF" == refs/heads/master ]] || { echo 'Publication requires master' >&2; exit 1; }
[[ "$GITHUB_SHA" =~ ^[0-9a-f]{40}$ ]] || { echo 'Invalid source revision' >&2; exit 1; }
repo="$GITHUB_REPOSITORY"
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd dist
shopt -s nullglob
checksums=(SHA256SUMS-ninfer-*.txt)
[[ ${#checksums[@]} == 6 ]] || { echo 'Expected all six single-CUDA and universal checksum manifests' >&2; exit 1; }
# Validate the exact expected variants and this source revision, not merely four arbitrary files.
for variant in {windows,linux}-x64-cuda12.9-sm60-61-70-75-80-86-89 {windows,linux}-x64-cuda13.4-sm75-80-86-89-120a {windows,linux}-x64-cuda12.9-13.4; do
  manifests=(SHA256SUMS-ninfer-"$variant-${GITHUB_SHA:0:12}.txt")
  [[ ${#manifests[@]} == 1 && -f "${manifests[0]}" ]] || { echo "Missing package: $variant" >&2; exit 1; }
done
assets=(ninfer-windows-*.7z.* ninfer-linux-*.tar.zst.*)
[[ ${#assets[@]} -ge 4 ]] || { echo 'Missing archive volumes' >&2; exit 1; }
# Refuse extra, unverified volumes and manifests with paths outside this directory.
python3.11 - "${checksums[@]}" <<'PY'
import hashlib
import json
import pathlib
import re
import sys
listed = set()
expected = {}
for filename in sys.argv[1:]:
    data = pathlib.Path(filename).read_bytes()
    expected[filename] = [len(data), 'sha256:' + hashlib.sha256(data).hexdigest()]
    lines = data.decode().splitlines()
    if not lines:
        raise SystemExit(f'Empty manifest: {filename}')
    stem = filename.removeprefix('SHA256SUMS-').removesuffix('.txt')
    extension = '7z' if stem.startswith('ninfer-windows-') else 'tar.zst'
    for index, line in enumerate(lines, 1):
        match = re.fullmatch(r'([0-9a-f]{64})  (ninfer-[A-Za-z0-9._-]+\.(?:7z|tar\.zst)\.[0-9]{3,})', line)
        if not match or match[2] != f'{stem}.{extension}.{index:03d}':
            raise SystemExit(f'Invalid volume entry: {line}')
        path = pathlib.Path(match[2])
        if not 0 < path.stat().st_size < 2 * 1024**3:
            raise SystemExit(f'Invalid asset size: {path}')
        with path.open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != match[1]:
                raise SystemExit(f'Checksum mismatch: {path}')
        expected[path.name] = [path.stat().st_size, 'sha256:' + match[1]]
        listed.add(path.name)
if listed != {p.name for pattern in ('*.7z.*', '*.tar.zst.*') for p in pathlib.Path('.').glob(pattern)}:
    raise SystemExit('Archive volumes differ from the checksum manifests')
pathlib.Path('expected-assets.json').write_text(json.dumps(expected))
PY
current="$(python3.11 "$script_dir/master_push.py" current "$GITHUB_SHA")"
if [[ "$current" != true ]]; then
  echo 'Source was superseded on master; packages remain in Actions artifacts.'
  exit 0
fi
# The binaries report the tag allocated before the build. A retry resolves this revision's release;
# a number another release or Git tag has taken since stops publication.
gh api --paginate --slurp "repos/$repo/releases?per_page=100" > releases.json
gh api --paginate --slurp "repos/$repo/git/matching-refs/tags/" > release-refs.json
read -r tag release_id draft < <(python3.11 "$script_dir/native-release-tag.py" \
  --releases releases.json --refs release-refs.json --revision "$GITHUB_SHA" --tag "$NINFER_VERSION")
published=false
if [[ "$release_id" != 0 ]]; then
  [[ "$(gh api "repos/$repo/releases/$release_id" --jq .target_commitish)" == "$GITHUB_SHA" ]] || {
    echo 'Existing release points to a different source revision' >&2; exit 1;
  }
  [[ "$draft" == true ]] || published=true
fi
notes="$(mktemp)"
trap 'rm -f "$notes"' EXIT
python3.11 "$script_dir/render-native-release-notes.py" --dist . \
  --repository "$repo" --revision "$GITHUB_SHA" --tag "$tag" --output "$notes"
if [[ "$release_id" == 0 ]]; then
  python3.11 - "$tag" "$GITHUB_SHA" "$notes" <<'PYCREATE'
import json, pathlib, sys
pathlib.Path('create-release.json').write_text(json.dumps(dict(
    tag_name=sys.argv[1], target_commitish=sys.argv[2], draft=True,
    name='NInfer ' + sys.argv[1], body=pathlib.Path(sys.argv[3]).read_text())))
PYCREATE
  # The creation response supplies the ID; no read-after-write list lookup is needed.
  release_id="$(gh api --method POST "repos/$repo/releases" --input create-release.json --jq .id)"
fi
[[ "$release_id" =~ ^[0-9]+$ ]] || { echo 'Could not resolve the draft release ID' >&2; exit 1; }
# A retry can repair only this commit's draft. Published releases are immutable here.
if [[ "$published" != true ]]; then
  gh release upload "$tag" -R "$repo" "${assets[@]}" "${checksums[@]}" --clobber
fi
# Check the remote asset digests before making the draft visible or moving latest.
# A draft's tag may not exist until publication, so the tag endpoint can return 404.
gh api "repos/$repo/releases/$release_id" > assets.json
python3.11 - <<'PY'
import json
from pathlib import Path
expected = json.loads(Path('expected-assets.json').read_text())
assets = json.loads(Path('assets.json').read_text())['assets']
if len(assets) != len(expected) or {a['name'] for a in assets} != set(expected):
    raise SystemExit('Remote assets differ from the prepared release')
for asset in assets:
    name = asset['name']
    if [asset['size'], asset.get('digest')] != expected[name]:
        raise SystemExit(f'Remote asset verification failed: {name}')
PY
current="$(python3.11 "$script_dir/master_push.py" current "$GITHUB_SHA")"
if [[ "$current" != true ]]; then
  echo "Source was superseded during upload; $tag remains a draft."
  exit 0
fi
if [[ "$published" != true ]]; then
  gh release edit "$tag" -R "$repo" --draft=false --latest --notes-file "$notes"
elif [[ "$(gh api "repos/$repo/releases/latest" --jq .tag_name)" != "$tag" ]]; then
  echo "Published release $tag is no longer latest; leaving it unchanged."
  exit 0
fi
# Verify that the published release still has the exact assets checked on the draft.
gh api "repos/$repo/releases/latest" > latest.json
python3.11 - "$tag" "$GITHUB_SHA" "$release_id" <<'PYVERIFY'
import json
from pathlib import Path
import sys

tag, revision, release_id = sys.argv[1:]
latest = json.loads(Path('latest.json').read_text())
verified = json.loads(Path('assets.json').read_text())
def inventory(release):
    return sorted((a['name'], a['size'], a['digest']) for a in release['assets'])
if (latest['id'] != int(release_id) or latest['tag_name'] != tag or latest['target_commitish'] != revision
        or latest['draft'] or latest['prerelease'] or inventory(verified) != inventory(latest)):
    raise SystemExit('Latest release or its verified assets changed')
PYVERIFY
echo "Published https://github.com/$repo/releases/tag/$tag"
