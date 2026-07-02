#!/usr/bin/env bash
# Start the testpaper bbox Q&A demo server.
set -euo pipefail
cd "$(dirname "$0")"

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"

echo "==> Installing dependencies (idempotent) ..."
python3 -m pip install -q -r requirements.txt

echo "==> Starting server on http://${HOST}:${PORT}"
exec python3 -m uvicorn server.app:app --host "$HOST" --port "$PORT" "$@"
