#!/bin/bash
# Does draft_num_predict alone speed up a BASE build, or do you need the
# vendor's -mtp weights?
#
# qwen3.8's mtp tag shares the base model blob exactly, so the parameter is the
# only difference. qwen3.6's mtp tag ships DIFFERENT weights of the same size,
# suggesting its base build omits the draft layers. If that is right, setting
# the parameter on qwen3.6's base will not help, while setting it on qwen3.8's
# base will -- which decides whether this is a free config win or a re-download.
#
# Derived models are created locally via Modelfiles, so they share blobs and
# cost no download.

B="$(cd "$(dirname "$0")" && pwd)"
PY="$B/../venv/Scripts/python.exe"
LOG="$B/mtp_probe.log"
say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

say "mtp_probe armed; waiting for the hard tier"
while ! grep -qa "HARDTIER COMPLETE" "$B/hardtier.log" 2>/dev/null; do sleep 60; done

for BASE in qwen3.6:27b-q8_0 qwen3.8:27b-q8_0; do
  ollama list 2>/dev/null | grep -qF "$BASE" || { say "SKIP $BASE (absent)"; continue; }
  DERIVED="probe-$(echo "$BASE" | tr ':.' '--')-draft"
  MF="$B/_probe.Modelfile"
  printf 'FROM %s\nPARAMETER draft_num_predict 4\n' "$BASE" > "$MF"
  say "creating $DERIVED from $BASE with draft_num_predict=4"
  if ! ollama create "$DERIVED" -f "$MF" >/dev/null 2>&1; then
    say "FAIL could not create $DERIVED"
    continue
  fi
  say "=== sweep: $BASE (baseline) ==="
  "$PY" "$B/sweep.py" --model "$BASE" 2>&1 | sed 's/\r$//' | tee -a "$LOG"
  say "=== sweep: $DERIVED (param only) ==="
  "$PY" "$B/sweep.py" --model "$DERIVED" 2>&1 | sed 's/\r$//' | tee -a "$LOG"
  ollama stop "$DERIVED" >/dev/null 2>&1
  ollama rm "$DERIVED" >/dev/null 2>&1
  rm -f "$MF"
done

say "MTP PROBE COMPLETE"
