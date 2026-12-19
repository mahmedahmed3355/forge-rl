#!/usr/bin/env bash
set -euo pipefail
ANSWER="${FORGE_ANSWER_PATH:-${1:-vec_add.cu}}"
if [[ ! -f "$ANSWER" ]]; then
  echo "0.0"
  exit 0
fi
if ! command -v nvcc >/dev/null 2>&1; then
  echo "Verifier requires nvcc and a CUDA-capable runtime" >&2
  echo "0.0"
  exit 0
fi
BIN="$(mktemp)"
trap 'rm -f "$BIN"' EXIT
if ! nvcc -O2 tests/verify.cu "$ANSWER" -o "$BIN"; then
  echo "0.0"
  exit 0
fi
"$BIN"
