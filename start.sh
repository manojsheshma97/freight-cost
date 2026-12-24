#!/bin/sh
# Sets up and starts Freight Cost at http://127.0.0.1:8780
cd "$(dirname "$0")" || exit 1
[ -d .venv ] || { python3 -m venv .venv && .venv/bin/pip install -q -r requirements.txt; } || exit 1
[ "$1" = "--no-open" ] || (sleep 4; open http://127.0.0.1:8780) &
exec .venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8780 --log-level warning
