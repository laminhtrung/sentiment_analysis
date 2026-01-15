#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
DEFAULT_MAX_CTX="${PREP_MAX_CTX:-8}"

args=("$@")
has_input=0
has_output=0
has_max_ctx=0
for arg in "${args[@]}"; do
  if [[ "$arg" == "--input" ]]; then
    has_input=1
  elif [[ "$arg" == "--output" ]]; then
    has_output=1
  elif [[ "$arg" == "--max_ctx" ]]; then
    has_max_ctx=1
  fi
done

if [[ "$has_input" -eq 0 || "$has_output" -eq 0 ]]; then
  echo "Missing --input or --output." >&2
  echo "Example: $0 --input data/raw.jsonl --output data/processed/train.jsonl" >&2
  exit 1
fi

if [[ "$has_max_ctx" -eq 0 ]]; then
  args=(--max_ctx "$DEFAULT_MAX_CTX" "${args[@]}")
fi

cd "$ROOT_DIR"
PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}" "$PYTHON_BIN" scripts/prepare_data.py "${args[@]}"
