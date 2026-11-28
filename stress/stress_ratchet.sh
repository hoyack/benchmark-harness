#!/bin/bash
# Stepped all-subsystem stress ratchet: find the highest GPU power cap at which
# this machine survives full load, then prove it with a long soak.
#
# MUST be run from an elevated shell: it changes GPU power limits between steps.
#
# Design notes, from how the 2026-11-27 03:58 cut actually happened:
#  - loads GPUs *and* CPU *and* disk simultaneously; the real crash had both
#    3090s pegged with an NVMe saturated by a 119GB download, so GPU-only
#    testing would not reproduce it
#  - each step includes model unload->load TRANSITIONS, because the cut landed
#    on a transition, not during steady draw
#  - ascends from a safe cap, so the first failure identifies the threshold with
#    one crash instead of five
#  - state is flushed to disk before each step, so a power cut is self-reporting:
#    on the next launch the script sees a step that started before the current
#    boot and records it as the failing setting
#
# Usage (elevated):   bash stress_ratchet.sh
#        resume:      bash stress_ratchet.sh          (same command; it resumes)
#        report:      bash stress_ratchet.sh --report
#        reset:       bash stress_ratchet.sh --reset

B="$(cd "$(dirname "$0")" && pwd)"
PY="$B/../venv/Scripts/python.exe"
STATE="$B/stress_state.txt"
LOG="$B/stress_ratchet.log"
CSV="$B/stress_telemetry.csv"

# Ascending caps in watts. 175 should be comfortably safe; 350 is GPU0's stock
# limit. GPU1 can go to 420 but is held to the same value for symmetry.
STEPS=(175 200 225 250 275 300 350)

# Minutes of sustained load per step. The real failure arrived within ~16 min of
# heavy load starting, so a step must run comfortably longer than that before
# "survived" means anything.
DWELL_MIN=${DWELL_MIN:-25}
# Proof soak at the highest surviving cap.
SOAK_MIN=${SOAK_MIN:-180}
# Model big enough to occupy both GPUs (layer-split), so both draw power.
GPU_MODEL=${GPU_MODEL:-qwen3.6:35b-a3b-q8_0}
SCRATCH=${SCRATCH:-${SCRATCH1:-/tmp}/stress_scratch.bin}

say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

boot_epoch() {
  powershell -NoProfile -Command \
    "[int][double]::Parse((Get-Date (Get-CimInstance Win32_OperatingSystem).LastBootUpTime -UFormat %s))" \
    2>/dev/null | tr -d '\r'
}

elevated() { net session >/dev/null 2>&1; }

set_cap() {
  nvidia-smi -i 0 -pl "$1" >/dev/null 2>&1 || return 1
  nvidia-smi -i 1 -pl "$1" >/dev/null 2>&1 || return 1
  local got
  got=$(nvidia-smi --query-gpu=power.limit --format=csv,noheader,nounits | head -1 | cut -d. -f1)
  [ "$got" = "$1" ]
}

# ---------------------------------------------------------------- reporting
if [ "$1" = "--report" ]; then
  echo "=== stress ratchet state ==="
  [ -f "$STATE" ] && cat "$STATE" || echo "(no state yet)"
  echo
  echo "=== outcomes ==="
  grep -aE "SURVIVED|CRASHED|THRESHOLD|SOAK" "$LOG" 2>/dev/null || echo "(none)"
  exit 0
fi
if [ "$1" = "--reset" ]; then
  rm -f "$STATE"; : > "$LOG"; : > "$CSV"
  echo "state reset"; exit 0
fi

if ! elevated; then
  echo "ERROR: not elevated. Changing GPU power limits needs an Administrator shell."
  echo "Open an elevated terminal and run:  bash '$B/stress_ratchet.sh'"
  exit 2
fi

BOOT=$(boot_epoch)
[ -z "$BOOT" ] && { echo "ERROR: could not read boot time"; exit 2; }

# ------------------------------------------- did a previous step get cut off?
NEXT_IDX=0
if [ -f "$STATE" ]; then
  PREV_IDX=$(grep -a '^idx=' "$STATE" | tail -1 | cut -d= -f2)
  PREV_CAP=$(grep -a '^cap=' "$STATE" | tail -1 | cut -d= -f2)
  PREV_START=$(grep -a '^started=' "$STATE" | tail -1 | cut -d= -f2)
  PREV_DONE=$(grep -a '^done=' "$STATE" | tail -1 | cut -d= -f2)
  if [ "$PREV_DONE" != "1" ] && [ -n "$PREV_START" ] && [ "$PREV_START" -lt "$BOOT" ] 2>/dev/null; then
    RAN=$(( BOOT - PREV_START ))
    say "CRASHED at ${PREV_CAP}W after ~$((RAN/60))m of full load (step started before this boot)"
    say "THRESHOLD: highest surviving cap is below ${PREV_CAP}W"
    if [ "$PREV_IDX" -gt 0 ]; then
      SAFE=${STEPS[$((PREV_IDX-1))]}
      say "Proving stability at ${SAFE}W with a ${SOAK_MIN}m soak"
      set_cap "$SAFE" && say "cap set to ${SAFE}W" || say "WARNING: could not set cap"
      printf 'idx=%s\ncap=%s\nstarted=%s\ndone=0\nphase=soak\n' "$((PREV_IDX-1))" "$SAFE" "$(date +%s)" > "$STATE"
      sync
      say "=== SOAK ${SAFE}W for ${SOAK_MIN}m ==="
      bash "$B/_stress_step.sh" "$SOAK_MIN" "$GPU_MODEL" "$SCRATCH" "$CSV" "$PY" 2>&1 | tee -a "$LOG"
      printf 'done=1\n' >> "$STATE"; sync
      say "SOAK SURVIVED at ${SAFE}W for ${SOAK_MIN}m -- this is the proven-stable setting"
      say "Make it permanent: add 'nvidia-smi -i 0 -pl ${SAFE}; nvidia-smi -i 1 -pl ${SAFE}' to a SYSTEM AtStartup task"
      exit 0
    fi
    say "Even the lowest step failed; the cause is not GPU power. Focus on the AC side."
    exit 1
  fi
  if [ "$PREV_DONE" = "1" ]; then
    NEXT_IDX=$(( PREV_IDX + 1 ))
  else
    NEXT_IDX=$PREV_IDX
  fi
fi

# ---------------------------------------------------------------- the ratchet
echo "ts,gpu0_w,gpu1_w,gpu0_c,gpu1_c,gpu0_sm,gpu1_sm,cap_w" > "$CSV" 2>/dev/null || true

for (( i=NEXT_IDX; i<${#STEPS[@]}; i++ )); do
  CAP=${STEPS[$i]}
  say "=== STEP ${CAP}W : ${DWELL_MIN}m of GPU + CPU + disk load with transitions ==="
  if ! set_cap "$CAP"; then
    say "WARNING: could not set ${CAP}W; skipping"
    continue
  fi
  # Flush state BEFORE loading, so a power cut is attributable to this step.
  printf 'idx=%s\ncap=%s\nstarted=%s\ndone=0\nphase=step\n' "$i" "$CAP" "$(date +%s)" > "$STATE"
  sync
  bash "$B/_stress_step.sh" "$DWELL_MIN" "$GPU_MODEL" "$SCRATCH" "$CSV" "$PY" 2>&1 | tee -a "$LOG"
  printf 'done=1\n' >> "$STATE"; sync
  say "SURVIVED ${CAP}W for ${DWELL_MIN}m"
  sleep 60
done

say "SURVIVED EVERY STEP up to ${STEPS[-1]}W under full GPU+CPU+disk load."
say "That does not match a GPU transient cause -- the trigger is likely upstream"
say "of the PSU (AC sag) or an intermittent connector. Instrument the wall next."
exit 0
