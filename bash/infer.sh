#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
DEFAULT_CONFIG="${INFER_CONFIG:-$ROOT_DIR/configs/model_text_only.yaml}"

args=("$@")
has_config=0
has_ckpt=0
has_target=0
for arg in "${args[@]}"; do
  if [[ "$arg" == "--config" ]]; then
    has_config=1
  elif [[ "$arg" == "--ckpt" ]]; then
    has_ckpt=1
  elif [[ "$arg" == "--target" ]]; then
    has_target=1
  fi
done

if [[ "$has_config" -eq 0 ]]; then
  args=(--config "$DEFAULT_CONFIG" "${args[@]}")
fi

if [[ "$has_ckpt" -eq 0 || "$has_target" -eq 0 ]]; then
  echo "Missing --ckpt or --target." >&2
  echo "Example: $0 --ckpt outputs/checkpoints/best.pt --target \"Your text\" --contexts ctx1 ctx2" >&2
  exit 1
fi

if [[ ! -f "${DEFAULT_CONFIG}" ]]; then
  echo "Config not found: ${DEFAULT_CONFIG}" >&2
  echo "Set INFER_CONFIG or pass --config <path>." >&2
  exit 1
fi

cd "$ROOT_DIR"
PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}" "$PYTHON_BIN" scripts/infer.py "${args[@]}"
