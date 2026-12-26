#!/bin/sh
# Sets up and starts Freight Cost at http://127.0.0.1:8780. Stop it with ./stop.sh
cd "$(dirname "$0")" || exit 1
URL=http://127.0.0.1:8780
if curl -fs "$URL/api/health" >/dev/null 2>&1; then
  echo "Freight Cost is already running at $URL"
  [ "$1" = "--no-open" ] || open "$URL"
  exit 0
fi
[ -d .venv ] || { python3 -m venv .venv && .venv/bin/pip install -q -r requirements.txt; } || exit 1
[ "$1" = "--no-open" ] || (sleep 4; open "$URL") &
exec ./python.sh -m uvicorn app.main:app --host 127.0.0.1 --port 8780 --log-level warning
