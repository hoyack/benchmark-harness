#!/bin/bash
# One stress step: GPU + CPU + disk loaded together, with repeated model
# unload->load transitions, while telemetry is appended and flushed each second
# so a power cut cannot lose the trailing samples.
#
# args: <minutes> <gpu_model> <scratch_path> <csv> <python>

MIN=$1; MODEL=$2; SCRATCH=$3; CSV=$4; PY=$5
SECS=$(( MIN * 60 ))
END=$(( $(date +%s) + SECS ))
CAP=$(nvidia-smi --query-gpu=power.limit --format=csv,noheader,nounits | head -1 | cut -d. -f1)

# --- telemetry sampler (flushes every line) -------------------------------
(
  while [ "$(date +%s)" -lt "$END" ]; do
    R=$(nvidia-smi --query-gpu=power.draw,temperature.gpu,clocks.current.sm \
        --format=csv,noheader,nounits 2>/dev/null | tr -d ' ' | paste -sd, -)
    printf '%s,%s,%s\n' "$(date +%H:%M:%S)" "$R" "$CAP" >> "$CSV"
    sync 2>/dev/null
    sleep 1
  done
) & SAMPLER=$!

# --- CPU + disk load ------------------------------------------------------
"$PY" "$(dirname "$0")/cpu_disk_load.py" --seconds "$SECS" \
    --disk-path "$SCRATCH" --disk-chunk-mb 64 --disk-file-gb 8 \
    > /dev/null 2>&1 & LOADGEN=$!

# --- GPU load with deliberate load/unload transitions ---------------------
# A big prompt maximises prefill, which is the heaviest compute phase; the
# unload between cycles recreates the transition the real crash landed on.
PROMPT=$(head -c 24000 /dev/urandom | base64 | head -c 20000)
CYCLE=0
while [ "$(date +%s)" -lt "$END" ]; do
  CYCLE=$(( CYCLE + 1 ))
  echo "  cycle $CYCLE: load $MODEL, prefill burst, unload"
  for BURST in 1 2 3; do
    [ "$(date +%s)" -ge "$END" ] && break
    curl -s --max-time 300 http://127.0.0.1:11434/api/chat \
      -d "{\"model\":\"$MODEL\",\"stream\":false,\"keep_alive\":\"5m\",
           \"options\":{\"num_ctx\":32768,\"num_predict\":256},
           \"messages\":[{\"role\":\"user\",\"content\":\"Summarise: $PROMPT\"}]}" \
      >/dev/null 2>&1
  done
  # The transition: release the model, pause, let the next cycle reload it.
  curl -s --max-time 60 http://127.0.0.1:11434/api/chat \
    -d "{\"model\":\"$MODEL\",\"messages\":[],\"keep_alive\":0}" >/dev/null 2>&1
  sleep 5
done

kill "$LOADGEN" 2>/dev/null
kill "$SAMPLER" 2>/dev/null
wait 2>/dev/null

PEAK=$(awk -F, 'NR>1 && $2+0>m {m=$2+0} END {printf "%.0f", m}' "$CSV" 2>/dev/null)
PEAK1=$(awk -F, 'NR>1 && $3+0>m {m=$3+0} END {printf "%.0f", m}' "$CSV" 2>/dev/null)
echo "  step done: $CYCLE transition cycles, peak draw ${PEAK}W / ${PEAK1}W at ${CAP}W cap"
rm -f "$SCRATCH" 2>/dev/null
exit 0
