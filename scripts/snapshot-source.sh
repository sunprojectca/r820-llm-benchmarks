#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; source "$HERE/common.sh"
require_cmd git; require_cmd tar
[[ -d "$PROJECT_DIR/.git" ]] || { echo "Missing git checkout: $PROJECT_DIR" >&2; exit 2; }
STAMP="$(date +%Y%m%d_%H%M%S)"; OUT="${1:-$OUT_ROOT/source_$STAMP}"
mkdir -p "$OUT"
git -C "$PROJECT_DIR" rev-parse HEAD > "$OUT/source-commit.txt"
git -C "$PROJECT_DIR" status --porcelain=v1 > "$OUT/git-status.txt"
git -C "$PROJECT_DIR" diff --binary > "$OUT/tracked-working-changes.patch"
git -C "$PROJECT_DIR" ls-files --others --exclude-standard -z > "$OUT/untracked-paths.nul"
# Include each untracked file without changing the repository. Exact paths are relative to repo root.
if [[ -s "$OUT/untracked-paths.nul" ]]; then
 tar --null -C "$PROJECT_DIR" -T "$OUT/untracked-paths.nul" -czf "$OUT/untracked-files.tar.gz"
fi
if [[ -x "$PROJECT_DIR/build-cpu/bin/llama-server" ]]; then
 cp -p "$PROJECT_DIR/build-cpu/bin/llama-server" "$OUT/llama-server-golden"
 sha256sum "$OUT/llama-server-golden" > "$OUT/golden.sha256"
fi
if [[ -f "$PROJECT_DIR/build-cpu/CMakeCache.txt" ]]; then cp "$PROJECT_DIR/build-cpu/CMakeCache.txt" "$OUT/CMakeCache.txt"; fi
log "Non-destructive source evidence snapshot saved to $OUT"
log 'Note: this is NOT a full source tree backup. Preserve the original checkout independently.'
