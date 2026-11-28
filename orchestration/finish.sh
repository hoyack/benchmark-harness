#!/bin/bash
# Serialized post-campaign work.
#
# Replaces three independent waiters (two re-runs + the upgrade) that would all
# have fired at once when the campaign ended -- the Ollama upgrade restarts the
# server, which would have corrupted whichever benchmark was mid-run. Only one
# thing touches the GPU or the runtime at a time here.

B="$(cd "$(dirname "$0")" && pwd)"
PY="$B/../venv/Scripts/python.exe"
LOG="$B/finish.log"
FLOOR_GB=80

say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }
free_gb() { df -BG /f | tail -1 | awk '{gsub("G","",$4); print $4}'; }

bench() {           # bench <model>
  local M=$1
  say "=== $M : sweep ==="
  "$PY" "$B/sweep.py" --model "$M" 2>&1 | sed 's/\r$//' | tee -a "$LOG"
  say "=== $M : 12-task suite x5 ==="
  "$PY" "$B/harness.py" --model "$M" --tier all --repeats 5 --python "$PY" 2>&1 \
    | sed 's/\r$//' | grep -E "pass [0-9]+/|bad args|server 5xx" | tee -a "$LOG"
  ollama stop "$M" >/dev/null 2>&1
  say "--- $M done ---"
}

# Models safe to archive to E: if space runs low. All pulled by this benchmark,
# all measured and eliminated. Never the user's keepers.
ARCHIVE_QUEUE=("muse-glimmer:30b-q8_0" "nemotron-cascade-2:30b-a3b-q4_K_M" "ripple-preview:65b-q4_K_M")

ensure_space() {
  local need=$1
  while [ "$(free_gb)" -lt "$((need + FLOOR_GB))" ]; do
    local did=0
    for M in "${ARCHIVE_QUEUE[@]}"; do
      if ollama list 2>/dev/null | grep -qF "$M"; then
        say "space low ($(free_gb)G); archiving $M to E:\\ollama-models"
        "$PY" "$B/archive_model.py" archive "$M" 2>&1 | tee -a "$LOG"
        did=1; break
      fi
    done
    [ "$did" -eq 0 ] && { say "WARNING: nothing left to archive, $(free_gb)G free"; return 1; }
  done
  return 0
}

# ---- 1. wait for the campaign ------------------------------------------
say "finish.sh armed; waiting for the campaign"
while true; do
  P=$(cat "$B/campaign.pid" 2>/dev/null)
  [ -z "$P" ] && break
  kill -0 "$P" 2>/dev/null || break
  sleep 60
done
say "campaign finished"

# ---- 2. the two models the campaign could not cover --------------------
# cascade's first run lost 12/60 runs to Ollama 5xx faults before the retry
# fix; flint's campaign entry was the MLX-only tag.
bench nemotron-cascade-2:30b-a3b-q4_K_M
bench flint:40b-a2b-q4_1

# ---- 3. snapshot, then upgrade ------------------------------------------
if [ ! -d "$B/results_v0.40.16" ]; then
  cp -r "$B/results" "$B/results_v0.40.16"
  say "snapshotted pre-upgrade results to results_v0.40.16/"
fi

say "ollama before: $(ollama --version 2>&1 | tr -d '')"
BEFORE=$(curl -s --max-time 10 http://127.0.0.1:11434/api/version 2>/dev/null)

upgrade_ollama() {
  # winget can hang indefinitely; a stalled upgrade would wedge the whole
  # pipeline, so bound it. Not fatal if it fails -- later stages still run and
  # the version check below reports what actually happened.
  timeout 600 winget upgrade --id Ollama.Ollama --silent       --accept-package-agreements --accept-source-agreements 2>&1 | tail -4 | tee -a "$LOG"
  for i in $(seq 1 60); do
    curl -s --max-time 5 http://127.0.0.1:11434/api/version >/dev/null 2>&1 && return 0
    sleep 5
  done
  return 1
}

upgrade_ollama
AFTER=$(curl -s --max-time 10 http://127.0.0.1:11434/api/version 2>/dev/null)
say "version before=$BEFORE after=$AFTER"

if [ "$BEFORE" = "$AFTER" ]; then
  # The installer most often balks because the server and tray app are running.
  say "version unchanged; stopping Ollama processes and retrying once"
  taskkill //IM "ollama app.exe" //F >/dev/null 2>&1
  taskkill //IM "ollama.exe" //F >/dev/null 2>&1
  sleep 5
  upgrade_ollama
  # Relaunch in case the installer did not restart the tray app itself.
  if ! curl -s --max-time 5 http://127.0.0.1:11434/api/version >/dev/null 2>&1; then
    say "relaunching Ollama"
    ( "$LOCALAPPDATA/Programs/Ollama/ollama app.exe" >/dev/null 2>&1 & ) || true
    for i in $(seq 1 60); do
      curl -s --max-time 5 http://127.0.0.1:11434/api/version >/dev/null 2>&1 && break
      sleep 5
    done
  fi
  AFTER=$(curl -s --max-time 10 http://127.0.0.1:11434/api/version 2>/dev/null)
  say "after retry: $AFTER"
fi

if [ -z "$AFTER" ]; then
  say "ERROR: Ollama API is not responding after the upgrade attempt; aborting"
  say "FINISH COMPLETE"
  exit 1
fi
if [ "$BEFORE" = "$AFTER" ]; then
  say "WARNING: upgrade did not take ($AFTER). inkling and gpt-oss will likely"
  say "         still fail; continuing so the remaining stages are not blocked."
fi

# ---- 4. the models 0.40.16 refused -------------------------------------
for SPEC in "inkling-2-mini:latest 20" "gpt-oss:20b 13" "gpt-oss:120b 65"; do
  set -- $SPEC; M=$1; GB=$2
  ensure_space "$GB"
  say "pulling $M (~${GB}G, $(free_gb)G free)"
  if ollama pull "$M" >/dev/null 2>&1; then say "OK   $M"; else
    say "FAIL $M -- $(ollama pull "$M" 2>&1 | tail -1 | tr -d '\r')"
  fi
done

# ---- 5. version-drift controls -----------------------------------------
# If these moved, the whole field must be re-run on 0.40.18 before the table
# can be compared across models.
say "=== version-drift controls on the new runtime ==="
for M in qwen3.6:35b-a3b-q8_0 qwen3-coder:latest; do bench "$M"; done

# ---- 6. the new models --------------------------------------------------
for M in inkling-2-mini:latest gpt-oss:20b; do
  ollama list 2>/dev/null | grep -qF "$M" && bench "$M" || say "SKIP $M (not present)"
done
# 120b is 65G against 48G of VRAM, so it runs partly on system RAM and is far
# slower; 2 repeats keeps it tractable. Smaller sample, flagged in the report.
if ollama list 2>/dev/null | grep -qF "gpt-oss:120b"; then
  say "=== gpt-oss:120b : sweep + suite x2 (reduced sample: CPU-offloaded) ==="
  "$PY" "$B/sweep.py" --model gpt-oss:120b 2>&1 | sed 's/\r$//' | tee -a "$LOG"
  "$PY" "$B/harness.py" --model gpt-oss:120b --tier all --repeats 2 --python "$PY" 2>&1 \
    | sed 's/\r$//' | grep -E "pass [0-9]+/|bad args|server 5xx" | tee -a "$LOG"
  ollama stop gpt-oss:120b >/dev/null 2>&1
fi

say "FINISH COMPLETE"
"$PY" "$B/report.py" all 2>&1 | tee -a "$LOG"
