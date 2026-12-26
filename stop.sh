#!/bin/bash
# Stops everything Freight Cost is running (the app and any training) and frees its memory.
# Only touches programs started from this folder. No files are deleted.
cd "$(dirname "$0")" || exit 1
ROOT="$(pwd -P)"
PIDS=""
for PID in $( { lsof -nP -t -iTCP:8780 -sTCP:LISTEN; pgrep -f "app.main:app|-m ml\."; } 2>/dev/null | sort -un); do
  DIR="$(lsof -a -p "$PID" -d cwd -Fn 2>/dev/null | sed -n 's/^n//p')"
  if [ "$DIR" = "$ROOT" ]; then PIDS="$PIDS $PID"; fi
done
[ -n "$PIDS" ] || { echo "Freight Cost is not running."; exit 0; }
# Ask politely, never force, so nothing is cut off while saving.
kill $PIDS 2>/dev/null
for _ in $(seq 30); do
  kill -0 $PIDS 2>/dev/null || { echo "Freight Cost is stopped."; exit 0; }
  sleep 0.5
done
echo "Still running after 15 seconds:$PIDS"
exit 1
