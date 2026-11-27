#!/bin/bash
# qwen3.8-flash-next:125b-a6b-q4_K_M -- 120GB of weights against 48GB of VRAM.
#
# 6B active parameters means MoE expert offload to system RAM is viable, but
# the weights cannot be resident, so this run is bound by DDR4 bandwidth rather
# than the GPUs. RAM is at 2133 MT/s (XMP off) on this box, which is the
# limiter. Expect single-digit tokens/sec; 2 repeats keeps it tractable and the
# smaller sample is flagged in the report.

B="$(cd "$(dirname "$0")" && pwd)"
PY="$B/../venv/Scripts/python.exe"
LOG="$B/heavy.log"
M="qwen3.8-flash-next:125b-a6b-q4_K_M"
FLOOR_GB=40

say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }
free_gb() { df -BG /f | tail -1 | awk '{gsub("G","",$4); print $4}'; }

# Eliminated, self-pulled models only. Never the user's keepers, never a
# contender. Restoring from E: is a local move if any is needed again.
ARCHIVE_QUEUE=("ripple-preview:65b-q4_K_M" "muse-glimmer:30b-q8_0" "nemotron-cascade-2:30b-a3b-q4_K_M")

say "heavy armed; waiting for extras to complete"
while ! grep -qa "EXTRAS COMPLETE" "$B/extras.log" 2>/dev/null; do sleep 60; done

# Make room before the 120GB pull lands, archiving to E: rather than deleting.
while [ "$(free_gb)" -lt "$((120 + FLOOR_GB))" ]; do
  did=0
  for A in "${ARCHIVE_QUEUE[@]}"; do
    if ollama list 2>/dev/null | grep -qF "$A"; then
      say "need $((120 + FLOOR_GB))G, have $(free_gb)G -> archiving $A to E:"
      "$PY" "$B/archive_model.py" archive "$A" 2>&1 | tee -a "$LOG"
      did=1; break
    fi
  done
  [ "$did" -eq 0 ] && { say "WARNING: cannot free enough space ($(free_gb)G); continuing"; break; }
done

say "waiting for the flash-next download"
while ! grep -qa "HEAVY PULL DONE" "$B/../pull_heavy.log" 2>/dev/null; do sleep 60; done

if ! ollama list 2>/dev/null | grep -qF "$M"; then
  say "SKIP $M (download did not land)"
  say "HEAVY COMPLETE"
  exit 0
fi

say "=== $M : sweep ==="
"$PY" "$B/sweep.py" --model "$M" 2>&1 | sed 's/\r$//' | tee -a "$LOG"
say "=== $M : 12-task suite x2 (reduced sample: RAM-offloaded) ==="
"$PY" "$B/harness.py" --model "$M" --tier all --repeats 2 --python "$PY" 2>&1 \
  | sed 's/\r$//' | grep -E "pass [0-9]+/|bad args|server 5xx" | tee -a "$LOG"
ollama stop "$M" >/dev/null 2>&1

say "HEAVY COMPLETE"
"$PY" "$B/report.py" all 2>&1 | tee -a "$LOG"
