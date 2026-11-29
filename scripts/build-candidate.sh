#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; source "$HERE/common.sh"
require_cmd cmake
[[ -d "$PROJECT_DIR/.git" ]] || { echo "Missing source tree: $PROJECT_DIR" >&2; exit 2; }
[[ "${CONFIRM_SNAPSHOT:-}" == "YES" ]] || { echo 'Set CONFIRM_SNAPSHOT=YES after saving source and golden binary. Refusing to build.' >&2; exit 2; }
BUILD_DIR="${BUILD_DIR:-$PROJECT_DIR/build-cpu-candidate}"
[[ "$BUILD_DIR" != "$PROJECT_DIR/build-cpu" ]] || { echo 'Refusing to overwrite golden build-cpu' >&2; exit 2; }
SIMDE_SETTING="${SIMDE_SETTING:-OFF}" # SOURCE DEFAULT; DO NOT ASSUME GOLDEN MATCHES
log "Candidate build: $BUILD_DIR | SIMD option: $SIMDE_SETTING"
cmake -S "$PROJECT_DIR" -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release \
 -DGGML_NATIVE=ON -DGGML_CUDA=OFF -DGGML_IQK_MUL_MAT=ON \
 -DGGML_IQK_AVX1_SIMDE="$SIMDE_SETTING" "$@"
cmake --build "$BUILD_DIR" --parallel "${BUILD_JOBS:-8}"
"$BUILD_DIR/bin/llama-server" --version
log "Built candidate; golden untouched: $BUILD_DIR/bin/llama-server"
