#!/bin/bash
# Late additions to the field, benchmarked after finish.sh completes.
#
# Chained on finish.sh rather than run in parallel: finish.sh upgrades Ollama
# mid-sequence, and a concurrent benchmark would be killed by the server
# restart. Also means these run on 0.40.18, matching whatever basis the drift
# check settles on.
#
#   qwen3.8:27b-q8_0       direct successor to qwen3.6:27b, the 60/60 scorer
#   qwen3.8:27b-mtp-q8_0   successor + multi-token prediction
#   qwen3.6:27b-mtp-q8_0   isolates the MTP effect on an already-measured model

B="$(cd "$(dirname "$0")" && pwd)"
PY="$B/../venv/Scripts/python.exe"
LOG="$B/extras.log"

say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

say "extras armed; waiting for finish.sh to complete"
while ! grep -qa "FINISH COMPLETE" "$B/finish.log" 2>/dev/null; do sleep 60; done
say "finish.sh done; waiting for the extra downloads"
while ! grep -qa "EXTRAS PULLS DONE" "$B/../pull_extras.log" 2>/dev/null; do sleep 60; done
say "proceeding"

for M in qwen3.8:27b-q8_0 qwen3.8:27b-mtp-q8_0 qwen3.6:27b-mtp-q8_0; do
  if ! ollama list 2>/dev/null | grep -qF "$M"; then
    say "SKIP $M (not present)"
    continue
  fi
  say "=== $M : sweep ==="
  "$PY" "$B/sweep.py" --model "$M" 2>&1 | sed 's/\r$//' | tee -a "$LOG"
  say "=== $M : 12-task suite x5 ==="
  "$PY" "$B/harness.py" --model "$M" --tier all --repeats 5 --python "$PY" 2>&1 \
    | sed 's/\r$//' | grep -E "pass [0-9]+/|bad args|server 5xx" | tee -a "$LOG"
  ollama stop "$M" >/dev/null 2>&1
  say "--- $M done ---"
done

say "EXTRAS COMPLETE"
"$PY" "$B/report.py" all 2>&1 | tee -a "$LOG"
