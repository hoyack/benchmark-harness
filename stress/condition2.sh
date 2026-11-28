#!/bin/bash
# Reproduce crash CONDITION 2: ComfyUI video diffusion on one GPU while an LLM
# runs on the other -- the configuration the user reports crashing this machine,
# and the one a prior note in the operator's own render-stack compose file
# recorded as having hard-powered-off the box on 2026-11-11.
#
# Deliberately run at the CURRENT 225W caps, which are above the 200W that the
# compose file prescribes for parallel operation ("untested above 200 W"). The
# aim is a measured reproduction: eight previous crashes produced no telemetry
# at all because the load lived in WSL/Docker, which writes nothing to the
# Windows event log.
#
# Why this rather than the synthetic burner: 30 minutes of steady 448W cuBLAS
# SGEMM across both cards, plus a full CPU and NVMe load, SURVIVED -- while real
# dual-LLM work at a 357W mean (310W swing, 122W per 200ms) is the shape that
# kills it. Average watts is not the mechanism; current slew rate is. Diffusion
# plus LLM is the sharpest-swinging combination available.
#
#   bus 01:00.0  ComfyUI 0.44 (:8189, --cuda-device 0) Wan 2.2 I2V 14B fp8
#   bus 05:00.0  ollama pinned to CUDA device 1, large-prompt prefill + reloads
#
# Telemetry is sampled fast and flushed every sample, so the readings leading
# up to a cut survive the power loss. State is written BEFORE load starts, so
# after a reboot this script reports what was running and for how long.
#
# Usage:  condition2.sh [minutes]     default 20
#         condition2.sh --report
#         condition2.sh --reset

B="$(cd "$(dirname "$0")" && pwd)"
PY="$B/../venv/Scripts/python.exe"
LOG="$B/condition2.log"
CSV="$B/condition2_telemetry.csv"
STATE="$B/condition2_state.txt"
MIN=${1:-20}
LLM_PORT=11435
LLM_MODEL=${LLM_MODEL:-gpt-oss:20b}
COMFY=8189

say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }
boot_epoch() {
  powershell -NoProfile -Command \
    "[int][double]::Parse((Get-Date (Get-CimInstance Win32_OperatingSystem).LastBootUpTime -UFormat %s))" \
    2>/dev/null | tr -d '\r'
}

if [ "$1" = "--report" ]; then
  echo "=== state ==="; [ -f "$STATE" ] && cat "$STATE" || echo "(none)"
  echo; echo "=== log ==="; tail -30 "$LOG" 2>/dev/null
  exit 0
fi
if [ "$1" = "--reset" ]; then rm -f "$STATE"; : > "$LOG"; : > "$CSV"; echo reset; exit 0; fi

BOOT=$(boot_epoch)
[ -z "$BOOT" ] && { echo "ERROR: cannot read boot time"; exit 2; }

# ---- did a previous run get cut off by a power loss? -------------------
if [ -f "$STATE" ]; then
  S=$(grep -a '^started=' "$STATE" | tail -1 | cut -d= -f2)
  D=$(grep -a '^done=' "$STATE" | tail -1 | cut -d= -f2)
  C=$(grep -a '^cap=' "$STATE" | tail -1 | cut -d= -f2)
  if [ "$D" != "1" ] && [ -n "$S" ] && [ "$S" -lt "$BOOT" ] 2>/dev/null; then
    RAN=$(( BOOT - S ))
    say "=============================================================="
    say "CRASH REPRODUCED. Condition 2 ran ~$((RAN/60))m$((RAN%60))s at ${C}W caps"
    say "before the machine lost power. This is the first measured crash."
    say "Last telemetry samples before the cut:"
    tail -12 "$CSV" 2>/dev/null | sed 's/^/     /' | tee -a "$LOG"
    say "=============================================================="
    exit 1
  fi
fi

CAP=$(nvidia-smi --query-gpu=power.limit --format=csv,noheader,nounits | head -1 | cut -d. -f1)

# ---- preflight ---------------------------------------------------------
curl -s --max-time 10 "http://127.0.0.1:$COMFY/system_stats" >/dev/null 2>&1 \
  || { say "ERROR: ComfyUI not responding on :$COMFY"; exit 1; }

if ! curl -s --max-time 5 "http://127.0.0.1:$LLM_PORT/api/version" >/dev/null 2>&1; then
  say "starting ollama on :$LLM_PORT pinned to CUDA device 1"
  OLLAMA_HOST="127.0.0.1:$LLM_PORT" CUDA_VISIBLE_DEVICES=1 \
    OLLAMA_LLM_LIBRARY=cuda_v12 OLLAMA_MODELS="${OLLAMA_MODELS:-}" \
    nohup ollama serve > "$B/_ollama_c2.log" 2>&1 &
  for i in $(seq 1 40); do
    curl -s --max-time 5 "http://127.0.0.1:$LLM_PORT/api/version" >/dev/null 2>&1 && break
    sleep 3
  done
fi
curl -s --max-time 10 "http://127.0.0.1:$LLM_PORT/api/version" >/dev/null 2>&1 \
  || { say "ERROR: pinned ollama did not start"; exit 1; }

# Flush filesystem caches: this run is expected to cut power, and the 292GB
# ext4 models VHDX is mounted read-write.
powershell -NoProfile -Command \
  "Write-VolumeCache -DriveLetter F -ErrorAction SilentlyContinue; Write-VolumeCache -DriveLetter C -ErrorAction SilentlyContinue" \
  >/dev/null 2>&1

printf 'condition=2\nstarted=%s\ndone=0\ncap=%s\ncomfy_port=%s\nllm=%s\n' \
       "$(date +%s)" "$CAP" "$COMFY" "$LLM_MODEL" > "$STATE"
sync

[ -s "$CSV" ] || echo "ts,gpu0_w,gpu0_c,gpu0_sm,gpu0_util,gpu0_mem,gpu1_w,gpu1_c,gpu1_sm,gpu1_util,gpu1_mem,combined_w" > "$CSV"

# ---- fast telemetry (5 Hz) --------------------------------------------
(
  while :; do
    R=$(nvidia-smi --query-gpu=power.draw,temperature.gpu,clocks.current.sm,utilization.gpu,memory.used \
          --format=csv,noheader,nounits 2>/dev/null | tr -d ' \r' | paste -sd, -)
    W0=$(echo "$R" | cut -d, -f1 | cut -d. -f1)
    W1=$(echo "$R" | cut -d, -f6 | cut -d. -f1)
    printf '%s,%s,%s\n' "$(date +%H:%M:%S)" "$R" "$(( ${W0:-0} + ${W1:-0} ))" >> "$CSV"
    sync 2>/dev/null
    sleep 0.2
  done
) >/dev/null 2>&1 &
SAMP=$!

END=$(( $(date +%s) + MIN * 60 ))
say "=== CONDITION 2 @ ${CAP}W: Wan 2.2 I2V (stock, two-expert, spilling) on bus01 + $LLM_MODEL on bus05, ${MIN}m ==="
say "    (compose file prescribes 200W for parallel; running at ${CAP}W deliberately)"

# ---- GPU0: keep the ComfyUI queue fed -------------------------------
(
  while [ "$(date +%s)" -lt "$END" ]; do
    DEPTH=$(curl -s --max-time 20 "http://127.0.0.1:$COMFY/queue" 2>/dev/null \
            | "$PY" -c "import sys,json;q=json.load(sys.stdin);print(len(q.get('queue_running',[]))+len(q.get('queue_pending',[])))" 2>/dev/null)
    if [ "${DEPTH:-0}" -lt 2 ]; then
      # Deliberately the REAL two-expert graph, spilling and all. Wan 2.2 14B
      # (13.31 GiB) + umt5 text encoder (6.27 GiB) + VAE + video activations
      # exceeds 24 GiB, so Windows WDDM pages the overflow to host RAM and the
      # card thrashes on PCIe. That is exactly how this workload runs on this
      # machine, and it is the configuration the crashes occur in. Forcing
      # residency would test a load shape the real failures do not have.
      "$PY" "$B/wan_submit.py" --port "$COMFY" --count 2 >/dev/null 2>&1
    fi
    sleep 25
  done
) & FEEDER=$!

# ---- GPU1: LLM prefill + reload cycles -------------------------------
PROMPT=$(head -c 36000 /dev/urandom | base64 | tr -d '\n' | head -c 28000)
(
  cyc=0
  while [ "$(date +%s)" -lt "$END" ]; do
    cyc=$(( cyc + 1 ))
    for r in 1 2 3; do
      [ "$(date +%s)" -ge "$END" ] && break
      curl -s --max-time 600 "http://127.0.0.1:$LLM_PORT/api/chat" \
        -d "{\"model\":\"$LLM_MODEL\",\"stream\":false,\"keep_alive\":\"5m\",
             \"options\":{\"num_ctx\":16384,\"num_predict\":400},
             \"messages\":[{\"role\":\"user\",\"content\":\"Summarise: $PROMPT\"}]}" \
        >/dev/null 2>&1
    done
    curl -s --max-time 60 "http://127.0.0.1:$LLM_PORT/api/chat" \
      -d "{\"model\":\"$LLM_MODEL\",\"messages\":[],\"keep_alive\":0}" >/dev/null 2>&1
    sleep 2
  done
  echo "$cyc" > "$B/_c2_llm_cycles.txt"
) & HAMMER=$!

sleep 90
U=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | paste -sd/ -)
M=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | paste -sd/ -)
say "  t+90s: util ${U}%  VRAM ${M} MiB"
MINU=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | sort -n | head -1)
[ "${MINU:-0}" -lt 50 ] && say "  WARNING: one card is only at ${MINU}% -- both should be loaded"

for (( t=180; t<=MIN*60; t+=180 )); do
  sleep 180
  PK=$(awk -F, 'NR>1 && $12+0>m {m=$12+0} END {printf "%.0f", m}' "$CSV" 2>/dev/null)
  say "  t+$((t/60))m  peak combined ${PK}W   last: $(tail -1 "$CSV")"
done

kill "$FEEDER" "$HAMMER" 2>/dev/null
wait "$FEEDER" "$HAMMER" 2>/dev/null
kill "$SAMP" 2>/dev/null
printf 'done=1\n' >> "$STATE"; sync

PK=$(awk -F, 'NR>1 && $12+0>m {m=$12+0} END {printf "%.0f", m}' "$CSV" 2>/dev/null)
say "CONDITION 2 SURVIVED ${MIN}m at ${CAP}W. Peak combined GPU draw ${PK}W."
say "  LLM reload cycles: $(cat "$B/_c2_llm_cycles.txt" 2>/dev/null || echo '?')"
"$PY" "$B/c2_report.py" 2>&1 | tee -a "$LOG"
