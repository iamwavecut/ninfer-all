#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
force() {
  printf '%s\n' "$1" >&2
  python3.11 "$script_dir/change_scopes.py" --force </dev/null
  exit 0
}
[[ "${GITHUB_EVENT_NAME:-}" != workflow_dispatch ]] || force 'Manual dispatch: all checks and builds requested.'
if [[ "${1:-}" == --native ]]; then
  # The router already admitted this release. Include pending code when selecting object shards.
  base="$(gh api "repos/$GITHUB_REPOSITORY/releases/latest" --jq .target_commitish)"
elif [[ "${GITHUB_EVENT_NAME:-}" == pull_request ]]; then
  base="$(git rev-parse --verify --quiet 'HEAD^1')"
elif [[ "${GITHUB_REF:-}" == refs/heads/ci/* ]]; then
  # A test branch is checked for all its changes: an earlier push's run may have failed.
  base="$(gh api "repos/$GITHUB_REPOSITORY/compare/master...$GITHUB_SHA" --jq .merge_base_commit.sha)"
else
  base=
fi
[[ "$base" =~ ^[0-9a-f]{40}$ ]] || {
  echo 'Cannot resolve an immutable comparison base; no automatic build admitted. Use manual dispatch for bootstrap.' >&2
  exit 1
}
if ! git cat-file -e "$base^{commit}" 2>/dev/null \
    && ! git fetch --quiet --no-tags --depth=1 origin "$base"; then
  echo "Base $base cannot be fetched; no automatic build admitted." >&2
  exit 1
fi
printf 'Comparing %s with HEAD\n' "$base" >&2
echo "base=$base"
git diff --name-only --no-renames -z "$base" HEAD | python3.11 "$script_dir/change_scopes.py"
