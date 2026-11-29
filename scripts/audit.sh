#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; source "$HERE/common.sh"
require_cmd git; require_cmd sha256sum; require_cmd lscpu
STAMP="$(date +%Y%m%d_%H%M%S)"; OUT="${1:-$OUT_ROOT/audit_$STAMP}"
mkdir -p "$OUT"
log "Saving read-only audit to $OUT"
{
 date -Is; uname -a; lscpu; free -h; cat /proc/sys/kernel/numa_balancing 2>/dev/null || true
 command -v numactl >/dev/null && numactl --hardware || true
} > "$OUT/host.txt" 2>&1
if [[ -d "$PROJECT_DIR/.git" ]]; then
 git -C "$PROJECT_DIR" status --short > "$OUT/git-status.txt"
 git -C "$PROJECT_DIR" rev-parse HEAD > "$OUT/source-commit.txt"
 git -C "$PROJECT_DIR" remote -v > "$OUT/remotes.txt"
 git -C "$PROJECT_DIR" diff --stat > "$OUT/diff-stat.txt"
 git -C "$PROJECT_DIR" ls-files --others --exclude-standard > "$OUT/untracked-files.txt"
fi
if [[ -f "$PROJECT_DIR/build-cpu/CMakeCache.txt" ]]; then
 cp "$PROJECT_DIR/build-cpu/CMakeCache.txt" "$OUT/CMakeCache-known-good.txt"
 grep -E '^(GGML_(IQK_AVX1_SIMDE|IQK_MUL_MAT|NATIVE|AVX|AVX2|FMA|F16C|BLAS|OPENMP|CUDA)|CMAKE_BUILD_TYPE):' "$PROJECT_DIR/build-cpu/CMakeCache.txt" > "$OUT/key-build-flags.txt" || true
fi
if [[ -x "$BIN" ]]; then sha256sum "$BIN" > "$OUT/binary.sha256"; "$BIN" --version > "$OUT/binary-version.txt" 2>&1 || true; fi
for model in "$FLASH_MODEL" "$CODER_MODEL"; do
 if [[ -f "$model" ]]; then stat -c '%n %s bytes' "$model" >> "$OUT/models.txt"; else printf 'MISSING %s\n' "$model" >> "$OUT/models.txt"; fi
done
PIDS="$(server_pids)"; printf '%s\n' "$PIDS" > "$OUT/server-pids.txt"
if [[ -n "$PIDS" ]]; then
 ps -p $PIDS -o pid,ppid,stat,%cpu,%mem,args > "$OUT/server-processes.txt" || true
 for pid in $PIDS; do
  command -v numastat >/dev/null && numastat -p "$pid" > "$OUT/numastat_$pid.txt" 2>&1 || true
  taskset -cp "$pid" > "$OUT/affinity_$pid.txt" 2>&1 || true
  ps -L -p "$pid" -o pid,tid,psr,pcpu,comm > "$OUT/threads_$pid.txt" 2>&1 || true
 done
fi
log "Done: $OUT"
