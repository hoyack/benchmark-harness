#!/bin/bash
# Screening campaign: follow the pull queue and benchmark each model as it
# becomes available. Writes one JSON per model per phase into results/.
#
# Safe to run alongside pull_all.sh; it waits for each model rather than
# assuming it is present.

BENCH="$(cd "$(dirname "$0")" && pwd)"
PY="$BENCH/../venv/Scripts/python.exe"
LOG="$BENCH/campaign.log"

# Same order as pull_all.sh, with the two already-local baselines first so we
# produce usable numbers immediately instead of waiting on downloads.
MODELS=(
  "qwen3-coder:latest"
  "devstral-small-2:latest"
  "laguna-xs-2.1:q8_0"
  "qwen3.6:35b-a3b-q8_0"
  "nemotron-3.5-lightning:30b-a3b-q8_0"
  "north-mini-code-1.0:q8_0"
  "glm-4.7-flash:q8_0"
  "qwen3.6:27b-q8_0"
  "muse-glimmer:30b-q8_0"
  "flint:40b-a2b-qat-int4"
  "nemotron-cascade-2:30b-a3b-q4_K_M"
  "inkling-2-mini:latest"
  "ripple-preview:65b-q4_K_M"
  "qwen3-coder-next:q4_K_M"
)

# Minutes to wait for a model to finish downloading before skipping it.
WAIT_MINUTES=${WAIT_MINUTES:-150}

say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

# Single-instance lock. Two concurrent campaigns both benchmarking the same
# GPU produce contended, meaningless throughput numbers, so refuse to start a
# second one. The pidfile also gives watchers a reliable liveness check --
# grepping `ps` for "campaign.sh" is unreliable because a watcher's own
# command line contains that string and matches itself.
LOCK="$BENCH/campaign.pid"
if [ -f "$LOCK" ] && kill -0 "$(cat "$LOCK" 2>/dev/null)" 2>/dev/null; then
  echo "refusing to start: campaign already running as pid $(cat "$LOCK")"
  exit 1
fi
echo $$ > "$LOCK"
trap 'rm -f "$LOCK"' EXIT INT TERM

say "campaign start: ${#MODELS[@]} models (pid $$)"

for M in "${MODELS[@]}"; do
  SAFE=$(echo "$M" | tr ':/' '__')
  if [ -f "$BENCH/results/${SAFE}__all.json" ]; then
    say "SKIP $M (already benchmarked)"
    continue
  fi

  # Wait for the puller to finish this model.
  WAITED=0
  until ollama list 2>/dev/null | grep -qF "$M"; do
    if [ "$WAITED" -ge "$((WAIT_MINUTES * 60))" ]; then
      say "TIMEOUT waiting for $M after ${WAIT_MINUTES}m - skipping"
      break
    fi
    [ "$((WAITED % 300))" -eq 0 ] && say "waiting for $M to download ... (${WAITED}s)"
    sleep 30
    WAITED=$((WAITED + 30))
  done
  ollama list 2>/dev/null | grep -qF "$M" || continue

  say "=== $M : throughput sweep ==="
  "$PY" "$BENCH/sweep.py" --model "$M" 2>&1 | sed 's/\r$//' | tee -a "$LOG"

  say "=== $M : full 12-task suite x5 ==="
  "$PY" "$BENCH/harness.py" --model "$M" --tier all --repeats 5 \
      --python "$PY" 2>&1 | sed 's/\r$//' | tee -a "$LOG"

  # Release VRAM before the next model loads.
  ollama stop "$M" >/dev/null 2>&1
  say "--- $M done ---"
done

say "CAMPAIGN COMPLETE"
"$PY" "$BENCH/report.py" all 2>&1 | tee -a "$LOG"
