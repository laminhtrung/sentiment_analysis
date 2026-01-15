#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"

args=("$@")
has_input=0
has_out_dir=0
for arg in "${args[@]}"; do
  if [[ "$arg" == "--input" ]]; then
    has_input=1
  elif [[ "$arg" == "--out_dir" ]]; then
    has_out_dir=1
  fi
done

if [[ "$has_input" -eq 0 || "$has_out_dir" -eq 0 ]]; then
  echo "Missing --input or --out_dir." >&2
  echo "Example: $0 --input data/processed/all.json --out_dir data/splited" >&2
  exit 1
fi

cd "$ROOT_DIR"
PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}" "$PYTHON_BIN" scripts/split_data.py "${args[@]}"
