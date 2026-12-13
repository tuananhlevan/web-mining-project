#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CF_BIN="${SCRIPT_DIR}/bin/cloudflared"
if [ ! -x "$CF_BIN" ]; then
  echo "Downloading cloudflared..."
  mkdir -p "${SCRIPT_DIR}/bin"
  curl -fsSL "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64" -o "$CF_BIN"
  chmod +x "$CF_BIN"
fi
echo "Starting Cloudflare Quick Tunnel to http://127.0.0.1:8000 ..."
exec "$CF_BIN" tunnel --url http://127.0.0.1:8000
