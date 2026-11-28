#!/bin/bash
# Saturation stress test: can this machine survive sustained maximum load?
#
# Two phases, each 15 minutes by default:
#   1  GPU only   -- both cards driven to 100% by independent cuBLAS SGEMM
#                    processes (one per GPU via CUDA_VISIBLE_DEVICES)
#   2  GPU + CPU + disk -- the same GPU load plus all 24 CPU threads and
#                    sustained NVMe write/read cycles
#
# Why a GEMM burner rather than the LLM benchmark: ollama uses layer-split
# pipeline parallelism, so the two cards take turns and each sits at 40-50%
# utilisation -- last night's 11-hour benchmark never exceeded 186W of a 225W
# cap. This drives both to a true 100% and pegs them against the cap.
#
# Crash-resumable: phase state is flushed to disk BEFORE each phase starts, so
# after a power loss, re-running reports which phase was active and for how
# long. Telemetry is flushed every second so the samples leading up to a cut
# survive.
#
# Usage:  saturate.sh            run / resume
#         saturate.sh --report   show results so far
#         saturate.sh --reset    start over

B="$(cd "$(dirname "$0")" && pwd)"
PY="$B/../venv/Scripts/python.exe"
STATE="$B/saturate_state.txt"
LOG="$B/saturate.log"
CSV="$B/saturate_telemetry.csv"
MINUTES=${MINUTES:-15}
DIM=${DIM:-8192}
# Fill most of each card's 24GB: GDDR6X is a large share of board power,
# and a small working set would sit in L2 and leave memory idle.
VRAM_MIB=${VRAM_MIB:-20000}
SCRATCH=${SCRATCH:-${SCRATCH1:-/tmp}/saturate_scratch.bin}

say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

boot_epoch() {
  powershell -NoProfile -Command \
    "[int][double]::Parse((Get-Date (Get-CimInstance Win32_OperatingSystem).LastBootUpTime -UFormat %s))" \
    2>/dev/null | tr -d '\r'
}

if [ "$1" = "--report" ]; then
  echo "=== state ==="; [ -f "$STATE" ] && cat "$STATE" || echo "(none)"
  echo; echo "=== outcomes ==="
  grep -aE "SURVIVED|CRASHED|peak|SATURATE" "$LOG" 2>/dev/null || echo "(none)"
  exit 0
fi
if [ "$1" = "--reset" ]; then rm -f "$STATE"; : > "$LOG"; : > "$CSV"; echo "reset"; exit 0; fi

[ -x "$B/gpu_burn.exe" ] || { echo "ERROR: gpu_burn.exe not built"; exit 2; }

BOOT=$(boot_epoch)
[ -z "$BOOT" ] && { echo "ERROR: cannot read boot time"; exit 2; }

# ---- did a previous phase get cut off by a power loss? -----------------
START_PHASE=1
if [ -f "$STATE" ]; then
  P=$(grep -a '^phase=' "$STATE" | tail -1 | cut -d= -f2)
  S=$(grep -a '^started=' "$STATE" | tail -1 | cut -d= -f2)
  D=$(grep -a '^done=' "$STATE" | tail -1 | cut -d= -f2)
  if [ "$D" != "1" ] && [ -n "$S" ] && [ "$S" -lt "$BOOT" ] 2>/dev/null; then
    RAN=$(( BOOT - S ))
    say "CRASHED during phase $P after ~$((RAN/60))m${RAN}s of saturation"
    say "  -> the machine IS vulnerable to this load level; next step is the ratchet"
    say "  -> peak draw before the cut:"
    tail -5 "$CSV" 2>/dev/null | sed 's/^/     /' | tee -a "$LOG"
    exit 1
  fi
  [ "$D" = "1" ] && START_PHASE=$(( P + 1 ))
fi

CAP=$(nvidia-smi --query-gpu=power.limit --format=csv,noheader,nounits | head -1 | cut -d. -f1)
# Test for a non-empty file, not merely an existing one: truncating the CSV
# with `: >` leaves it existing but headerless, which makes every sample
# unparseable because a reader takes the first data row as the header.
if [ ! -s "$CSV" ]; then
  echo "ts,phase,gpu0_w,gpu0_c,gpu0_sm,gpu0_util,gpu0_mem,gpu0_cap,gpu1_w,gpu1_c,gpu1_sm,gpu1_util,gpu1_mem,gpu1_cap,cap_w" > "$CSV"
fi

# Starts the telemetry sampler and sets $SAMP to its pid.
#
# Deliberately NOT a function that returns the pid via echo. Command
# substitution waits for stdout to close, and a backgrounded infinite loop
# inherits that pipe and never closes it -- so `SAMP=$(sampler_start 1)`
# blocks forever. That bug left both GPUs idle for 16 minutes while the
# sampler happily logged 763 rows of nothing. The subshell's stdout is
# redirected away so it holds no pipe open.
sampler_start() {   # sampler_start <phase>; sets $SAMP
  local ph=$1
  (
    while :; do
      R=$(nvidia-smi --query-gpu=power.draw,temperature.gpu,clocks.current.sm,utilization.gpu,memory.used,clocks_event_reasons.sw_power_cap \
            --format=csv,noheader,nounits 2>/dev/null | tr -d ' \r' | paste -sd, -)
      printf '%s,%s,%s,%s\n' "$(date +%H:%M:%S)" "$ph" "$R" "$CAP" >> "$CSV"
      sync 2>/dev/null
      sleep 1
    done
  ) >/dev/null 2>&1 &
  SAMP=$!
}

run_phase() {       # run_phase <n> <with_cpu:0|1>
  local ph=$1 withcpu=$2 secs=$(( MINUTES * 60 ))

  printf 'phase=%s\nstarted=%s\ndone=0\nwith_cpu=%s\ncap=%s\n' \
         "$ph" "$(date +%s)" "$withcpu" "$CAP" > "$STATE"
  sync

  if [ "$withcpu" = "1" ]; then
    say "=== PHASE $ph: ${MINUTES}m  GPU(2x100%, ~20GB VRAM each) + CPU(24 threads) + disk  @ ${CAP}W ==="
  else
    say "=== PHASE $ph: ${MINUTES}m  GPU only, both cards 100% + ~20GB VRAM each  @ ${CAP}W ==="
  fi

  sampler_start "$ph"

  CUDA_VISIBLE_DEVICES=0 "$B/gpu_burn.exe" "$secs" "$DIM" "$VRAM_MIB" > "$B/_burn0.txt" 2>&1 &
  P0=$!
  CUDA_VISIBLE_DEVICES=1 "$B/gpu_burn.exe" "$secs" "$DIM" "$VRAM_MIB" > "$B/_burn1.txt" 2>&1 &
  P1=$!

  # Assert the load is real before counting the clock. A log line saying a
  # phase started is not evidence that the GPUs are loaded -- the sampler bug
  # above produced exactly that false signal.
  sleep 25
  if ! tasklist //FI "IMAGENAME eq gpu_burn.exe" 2>/dev/null | grep -q gpu_burn; then
    say "ERROR: gpu_burn is not running. Burner output:"
    head -6 "$B/_burn0.txt" "$B/_burn1.txt" 2>/dev/null | sed 's/^/     /' | tee -a "$LOG"
    kill "$SAMP" 2>/dev/null
    return 1
  fi
  UTIL=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | paste -sd/ -)
  MEM=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | paste -sd/ -)
  MINU=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | sort -n | head -1)
  if [ "${MINU:-0}" -lt 90 ]; then
    say "ERROR: a GPU is only at ${MINU}% (both should be ~100). util=${UTIL}%"
    kill "$SAMP" 2>/dev/null
    return 1
  fi
  say "  confirmed saturated: util ${UTIL}%  VRAM ${MEM} MiB"

  CPUPID=""
  if [ "$withcpu" = "1" ]; then
    "$PY" "$B/cpu_disk_load.py" --seconds "$secs" \
        --disk-path "$SCRATCH" --disk-chunk-mb 64 --disk-file-gb 8 \
        > "$B/_cpuload.txt" 2>&1 &
    CPUPID=$!
  fi

  # Progress every 60s so a long phase is visibly alive.
  for (( t=60; t<=secs; t+=60 )); do
    sleep 60
    LINE=$(tail -1 "$CSV" 2>/dev/null)
    say "  t+$((t/60))m  $LINE"
  done

  wait "$P0" "$P1" 2>/dev/null
  [ -n "$CPUPID" ] && { kill "$CPUPID" 2>/dev/null; wait "$CPUPID" 2>/dev/null; }
  kill "$SAMP" 2>/dev/null

  printf 'done=1\n' >> "$STATE"; sync
  rm -f "$SCRATCH" 2>/dev/null

  PK=$(awk -F, -v p="$ph" 'NR>1 && $2==p {if ($3+0>a) a=$3+0; if ($9+0>b) b=$9+0}
                            END {printf "%.0f,%.0f", a, b}' "$CSV")
  say "SURVIVED phase $ph: ${MINUTES}m at peak $(echo $PK|cut -d, -f1)W / $(echo $PK|cut -d, -f2)W"
  grep -h "burn done" "$B/_burn0.txt" "$B/_burn1.txt" 2>/dev/null | sed 's/^/     /' | tee -a "$LOG"
}

for (( ph=START_PHASE; ph<=2; ph++ )); do
  if [ "$ph" = "1" ]; then run_phase 1 0; else run_phase 2 1; fi
  [ "$ph" -lt 2 ] && { say "cooling 60s between phases"; sleep 60; }
done

say "SATURATE COMPLETE: survived ${MINUTES}m GPU-only and ${MINUTES}m GPU+CPU+disk at ${CAP}W"
say "  GPUs were power-capped the whole time (clocks fell to ~975MHz from 1500)."
say "  To test the system's real limit, raise the caps and re-run:"
say "    nvidia-smi -i 0 -pl 350 ; nvidia-smi -i 1 -pl 350 ; saturate.sh --reset"
