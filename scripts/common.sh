#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="${PROJECT_DIR:-$HOME/ik_llama-r820}"
PORT="${PORT:-18089}"
BIN="${BIN:-$PROJECT_DIR/build-cpu/bin/llama-server}"
FLASH_MODEL="${FLASH_MODEL:-$HOME/models/Qwen3.8-Flash-Next-GGUF/Q8_0/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf}"
CODER_MODEL="${CODER_MODEL:-$HOME/models/Qwen3-Coder-30B/Qwen3-Coder-30B-A3B-Instruct-Q8_0.gguf}"
OUT_ROOT="${OUT_ROOT:-$HOME/r820-bench-results}"
require_cmd() { command -v "$1" >/dev/null || { echo "Missing required command: $1" >&2; exit 2; }; }
server_pids() { pgrep -x llama-server || true; }
port_busy() { ss -ltnH "sport = :$PORT" | grep -q .; }
log() { printf '[%s] %s\n' "$(date -Is)" "$*"; }
