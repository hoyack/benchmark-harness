#!/bin/bash
# Reproduce crash CONDITION 1: both GPUs loaded with LLM models, burning hard.
#
# Why this rather than the synthetic burner: 30 minutes of FP32 SGEMM at 448W,
# plus a full CPU and disk load, did NOT crash this machine -- while the user's
# real workloads do, in minutes. So the synthetic load is missing something the
# real one has. Rather than keep approximating, run the actual condition.
#
# All four observed crash conditions share a shape: TWO INDEPENDENT workloads,
# one per GPU. ollama's default layer-split does the opposite -- it spreads one
# model across both cards and they take turns, which is why the 11-hour
# benchmark never exceeded 186W of a 225W cap. So this starts a SECOND ollama
# server pinned to GPU1 and drives both concurrently with independent request
# streams.
#
# Each stream alternates large-prompt prefill (compute bound) with generation
# (memory bound) and reloads the model periodically, which recreates the
# unload->load transitions the 03:58 crash landed on.
#
# Usage:  dual_llm.sh [minutes]        default 15
#         dual_llm.sh --stop           tear down the second server

B="$(cd "$(dirname "$0")" && pwd)"
LOG="$B/dual_llm.log"
CSV="$B/dual_llm_telemetry.csv"
MIN=${1:-15}
PORT1=11436
PORT2=11435
M0=${M0:-gemma4:31b}          # GPU0, 19 GB
M1=${M1:-gpt-oss:20b}         # GPU1, 13 GB

say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

if [ "$1" = "--stop" ]; then
  curl -s --max-time 10 "http://127.0.0.1:$PORT2/api/chat" \
       -d "{\"model\":\"$M1\",\"messages\":[],\"keep_alive\":0}" >/dev/null 2>&1
  for P in $(ps -ef 2>/dev/null | awk '/[o]llama.*serve/ {print $2}'); do kill -9 "$P" 2>/dev/null; done
  echo "second server stopped"
  exit 0
fi

# ---- start TWO servers, each pinned to exactly one card ----------------
#
# Using the default :11434 service for one of them does NOT work: it has no
# CUDA_VISIBLE_DEVICES, so it layer-splits its model across both GPUs and
# collides with the pinned instance. That left bus 05:00.0 at 24307 MiB
# (nearly full, holding layers from BOTH models) while bus 01:00.0 idled --
# the opposite of the two-independent-workloads shape being tested.
start_server() {   # start_server <port> <cuda_device> <logfile>
  curl -s --max-time 5 "http://127.0.0.1:$1/api/version" >/dev/null 2>&1 && return 0
  say "starting ollama on :$1 pinned to CUDA device $2"
  OLLAMA_HOST="127.0.0.1:$1" CUDA_VISIBLE_DEVICES="$2" \
    OLLAMA_LLM_LIBRARY=cuda_v12 OLLAMA_MODELS="${OLLAMA_MODELS:-}" \
    nohup ollama serve > "$3" 2>&1 &
  for i in $(seq 1 40); do
    curl -s --max-time 5 "http://127.0.0.1:$1/api/version" >/dev/null 2>&1 && return 0
    sleep 3
  done
  return 1
}
start_server "$PORT1" 0 "$B/_ollama1.log"
start_server "$PORT2" 1 "$B/_ollama2.log"
V1=$(curl -s --max-time 10 "http://127.0.0.1:$PORT1/api/version" 2>&1)
V2=$(curl -s --max-time 10 "http://127.0.0.1:$PORT2/api/version" 2>&1)
if [ -z "$V1" ] || [ -z "$V2" ]; then
  say "ERROR: a pinned server did not come up; see _ollama1.log / _ollama2.log"
  tail -5 "$B/_ollama1.log" "$B/_ollama2.log" 2>/dev/null | sed 's/^/     /' | tee -a "$LOG"
  exit 1
fi
say "pinned servers up: :$PORT1=$V1  :$PORT2=$V2"

# ---- telemetry ---------------------------------------------------------
[ -s "$CSV" ] || echo "ts,gpu0_w,gpu0_c,gpu0_sm,gpu0_util,gpu0_mem,gpu1_w,gpu1_c,gpu1_sm,gpu1_util,gpu1_mem" > "$CSV"
(
  while :; do
    R=$(nvidia-smi --query-gpu=power.draw,temperature.gpu,clocks.current.sm,utilization.gpu,memory.used \
          --format=csv,noheader,nounits 2>/dev/null | tr -d ' \r' | paste -sd, -)
    printf '%s,%s\n' "$(date +%H:%M:%S)" "$R" >> "$CSV"
    sync 2>/dev/null
    sleep 1
  done
) >/dev/null 2>&1 &
SAMP=$!

# ---- two independent request streams ----------------------------------
PROMPT=$(head -c 40000 /dev/urandom | base64 | tr -d '\n' | head -c 32000)
END=$(( $(date +%s) + MIN * 60 ))

hammer() {   # hammer <port> <model> <tag>
  local port=$1 model=$2 tag=$3 cycles=0
  while [ "$(date +%s)" -lt "$END" ]; do
    cycles=$(( cycles + 1 ))
    # Three prefill+generate rounds, then drop the model so the next cycle
    # reloads it -- the transition the real crash landed on.
    for r in 1 2 3; do
      [ "$(date +%s)" -ge "$END" ] && break
      curl -s --max-time 600 "http://127.0.0.1:$port/api/chat" \
        -d "{\"model\":\"$model\",\"stream\":false,\"keep_alive\":\"5m\",
             \"options\":{\"num_ctx\":16384,\"num_predict\":400},
             \"messages\":[{\"role\":\"user\",\"content\":\"Summarise this dump: $PROMPT\"}]}" \
        >/dev/null 2>&1
    done
    curl -s --max-time 60 "http://127.0.0.1:$port/api/chat" \
      -d "{\"model\":\"$model\",\"messages\":[],\"keep_alive\":0}" >/dev/null 2>&1
    sleep 2
  done
  echo "$tag: $cycles load/unload cycles" >> "$B/_dual_cycles.txt"
}

: > "$B/_dual_cycles.txt"
say "=== CONDITION 1: $M0 on CUDA0 (:$PORT1) + $M1 on CUDA1 (:$PORT2), ${MIN}m ==="
hammer "$PORT1" "$M0" "bus01:00.0/$M0" &
H0=$!
hammer "$PORT2" "$M1" "bus05:00.0/$M1" &
H1=$!

sleep 70
U=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | paste -sd/ -)
MEM=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | paste -sd/ -)
say "  after 70s: util ${U}%  VRAM ${MEM} MiB"
if ! nvidia-smi --query-compute-apps=gpu_bus_id --format=csv,noheader 2>/dev/null \
     | sort -u | grep -c . | grep -q 2; then
  say "  WARNING: compute processes are not spread across both PCI buses"
  nvidia-smi --query-compute-apps=pid,gpu_bus_id,process_name --format=csv,noheader \
    2>/dev/null | sed 's/^/     /' | tee -a "$LOG"
fi

for (( t=120; t<=MIN*60; t+=120 )); do
  sleep 120
  say "  t+$((t/60))m  $(tail -1 "$CSV")"
done

wait "$H0" "$H1" 2>/dev/null
kill "$SAMP" 2>/dev/null
say "CONDITION 1 SURVIVED ${MIN}m"
cat "$B/_dual_cycles.txt" 2>/dev/null | sed 's/^/     /' | tee -a "$LOG"
bash "$B/dual_llm.sh" --stop >/dev/null 2>&1
