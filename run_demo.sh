#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/levantuananh/anaconda3/envs/asr/bin/python}"
if [ ! -x "$PYTHON_BIN" ]; then
  PYTHON_BIN="$(command -v python3)"
fi
echo "Starting CineLens AI Web Demo on http://localhost:8000 ..."
cd "$SCRIPT_DIR"
exec "$PYTHON_BIN" web_demo/backend/app.py
