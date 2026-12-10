#!/usr/bin/env bash
# Attach a DCSLM checkpoint to a GitHub Release (weights stay out of git).
#
#   bash scripts/attach_checkpoint_release.sh <ckpt.pt> <tag> [--yes]
#
# Without --yes this is a dry run: it verifies the SHA-256 against
# docs/checkpoint.md and prints the gh commands it would run. With --yes it
# uploads <ckpt.pt> (renamed dcslm-4.1m-<tag>.pt) plus a .sha256 file to the
# release <tag>, creating the release as a draft if it does not exist.
# Needs the GitHub CLI (`gh auth login`) and write access to the repo.
set -euo pipefail
cd "$(dirname "$0")/.."

CKPT="${1:?usage: $0 <ckpt.pt> <tag> [--yes]}"
TAG="${2:?usage: $0 <ckpt.pt> <tag> [--yes]}"
DO="${3:-}"
NAME="dcslm-4.1m-${TAG}.pt"

SHA="$(shasum -a 256 "$CKPT" | awk '{print $1}')"
echo "sha256($CKPT) = $SHA"
if grep -q "$SHA" docs/checkpoint.md; then
  echo "matches a checksum recorded in docs/checkpoint.md"
else
  echo "WARNING: this checksum is not recorded in docs/checkpoint.md" >&2
fi

TMP="$(mktemp -d)"
cp "$CKPT" "$TMP/$NAME"
echo "$SHA  $NAME" > "$TMP/$NAME.sha256"

CMDS=(
  "gh release view $TAG >/dev/null 2>&1 || gh release create $TAG --draft --title $TAG --notes-file docs/checkpoint.md"
  "gh release upload $TAG $TMP/$NAME $TMP/$NAME.sha256"
)
if [ "$DO" != "--yes" ]; then
  echo "dry run; would run:"; printf '  %s\n' "${CMDS[@]}"; exit 0
fi
for c in "${CMDS[@]}"; do echo "+ $c"; eval "$c"; done
