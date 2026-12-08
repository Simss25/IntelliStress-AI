#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
[[ -x venv/bin/python ]] || { echo 'Run bash setup_mac.sh first'; exit 1; }
venv/bin/python -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000 &
BACK=$!
FRONT=''
trap 'kill "$BACK" ${FRONT:-} 2>/dev/null || true' EXIT INT TERM
for i in {1..40}; do kill -0 "$BACK" 2>/dev/null || { echo 'Backend stopped; check port 8000'; exit 1; }; if curl -fsS http://127.0.0.1:8000/api/health >/dev/null; then break; fi; sleep 1; done
curl -fsS http://127.0.0.1:8000/api/health >/dev/null
venv/bin/python -m http.server 5500 --bind 127.0.0.1 --directory frontend & FRONT=$!
sleep 1; kill -0 "$FRONT"; open http://127.0.0.1:5500 || true
wait "$FRONT"
