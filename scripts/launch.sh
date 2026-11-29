#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; source "$HERE/common.sh"
MODEL_ID="${1:-flash}"
case "$MODEL_ID" in flash) MODEL="$FLASH_MODEL" ;; coder) MODEL="$CODER_MODEL" ;; *) echo 'Usage: launch.sh {flash|coder}' >&2; exit 2 ;; esac
[[ -x "$BIN" ]] || { echo "Missing binary: $BIN" >&2; exit 2; }
[[ -s "$MODEL" ]] || { echo "Missing model: $MODEL" >&2; exit 2; }
require_cmd ss
PIDS="$(server_pids)"
if [[ -n "$PIDS" ]]; then
 if [[ "${STOP_EXISTING:-0}" != 1 ]]; then
  echo 'Existing llama-server instances detected. Set STOP_EXISTING=1 to intentionally stop them.' >&2
  pgrep -a -x llama-server || true; exit 3
 fi
 log "Stopping existing llama-server PIDs: $PIDS"
 kill -TERM $PIDS 2>/dev/null || { echo 'Could not signal all processes (permissions). Stop them manually.' >&2; exit 3; }
 sleep 5
 # Resume stopped tasks, allowing TERM to be handled.
 PIDS="$(server_pids)"; [[ -z "$PIDS" ]] || { kill -CONT $PIDS 2>/dev/null || true; sleep 2; }
 PIDS="$(server_pids)"; [[ -z "$PIDS" ]] || { echo "Existing servers still running: $PIDS. Refusing launch." >&2; exit 3; }
fi
if port_busy; then echo "Port $PORT is busy. Refusing launch." >&2; exit 3; fi
mkdir -p "$OUT_ROOT"
RUN="$(date +%Y%m%d_%H%M%S)_${MODEL_ID}"
LOG="$OUT_ROOT/server_${RUN}.log"
log "Binary: $BIN | model: $MODEL | port: $PORT | output: $LOG"
log "NUMA balancing current: $(cat /proc/sys/kernel/numa_balancing 2>/dev/null || echo unknown)"
log 'This script does not change the host-wide NUMA balancing setting.'
# Historical Flash defaults; Coder is a new experiment, not an established optimum.
exec env GGML_NUMA_PLACE="${GGML_NUMA_PLACE:-1}" GGML_NUMA_BLOCKED="${GGML_NUMA_BLOCKED:-1}" \
 "$BIN" -m "$MODEL" -t "${THREADS:-32}" -tb "${BATCH_THREADS:-32}" \
 -c "${CTX_SIZE:-32768}" --numa "${NUMA_MODE:-distribute}" --no-mmap \
 --jinja -ngl 0 --host "${HOST:-127.0.0.1}" --port "$PORT" \
 ${EXTRA_ARGS:+$EXTRA_ARGS} 2> >(tee -a "$LOG" >&2)
