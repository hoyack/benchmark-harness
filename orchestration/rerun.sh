#!/bin/bash
# Re-benchmark already-completed models after a harness change, so every
# model in the table was measured under identical rules.
B="$(cd "$(dirname "$0")" && pwd)"
PY="$B/../venv/Scripts/python.exe"
idle() {
  L=$(tail -1 "$B/campaign.log" 2>/dev/null | sed 's/\r$//')
  case "$L" in *"waiting for"*|*"CAMPAIGN COMPLETE"*) return 0 ;; *) return 1 ;; esac
}
for M in "$@"; do
  until idle; do echo "[rerun] campaign active, holding for $M"; sleep 60; done
  echo "[rerun] === $M ==="
  "$PY" "$B/harness.py" --model "$M" --tier all --repeats 5 --python "$PY" 2>&1 \
    | sed 's/\r$//' | grep -E "pass [0-9]+/|bad args"
  ollama stop "$M" >/dev/null 2>&1
done
echo "[rerun] done"
