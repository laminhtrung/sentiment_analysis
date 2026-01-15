#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"

if [[ "$#" -lt 1 ]]; then
  echo "Usage: $0 name=path [name=path ...]" >&2
  exit 1
fi

declare -A files=()
for pair in "$@"; do
  if [[ "$pair" != *=* ]]; then
    echo "Invalid arg: $pair (expected name=path)" >&2
    exit 1
  fi
  name="${pair%%=*}"
  path="${pair#*=}"
  if [[ ! -f "$path" ]]; then
    echo "File not found: $path" >&2
    exit 1
  fi
  files["$name"]="$path"
done

count_lines=""
for name in "${!files[@]}"; do
  count_lines+="${name}=${files[$name]}"$'\n'
done

cd "$ROOT_DIR"
COUNT_FILES="$count_lines" PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}" "$PYTHON_BIN" - <<'PY'
import os

files = {}
for item in os.environ.get("COUNT_FILES", "").splitlines():
    if not item.strip():
        continue
    name, path = item.split("=", 1)
    files[name] = path

code_path = os.path.join(os.getcwd(), "scripts", "count_data.py")
with open(code_path, "r", encoding="utf-8") as f:
    code = f.read()

exec(compile(code, code_path, "exec"), {"files": files})
PY
