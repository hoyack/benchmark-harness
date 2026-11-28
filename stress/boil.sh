#!/bin/bash
# Whole-system maximum load: everything at once.
#
#   BOTH GPUs   FP16 tensor-core GEMM, ~19.5 GiB VRAM resident per card, 100%
#               util, pegged against the power cap, zero host spilling
#   CPU         all 24 logical cores
#   SYSTEM RAM  a large share of free memory, continuously rewritten so the
#               memory controller sees real traffic
#   DISK        independent write/read cycles on two drives at once
#
# Earlier attempts were each partial: the FP32 burner left the tensor cores
# untouched; condition 2 (Wan + LLM) hit 448W but only because Wan was
# PCIe-thrashing on spilled VRAM while the CPU idled at 30% and RAM and disk
# were barely used. This is the first run that loads every subsystem together.
#
# Crash-resumable: state is flushed BEFORE load starts, so after a power loss
# re-running reports what was active and for how long. Telemetry is flushed
# every sample.
#
# Usage:  boil.sh [minutes]      default 15
#         boil.sh --report
#         boil.sh --reset

B="$(cd "$(dirname "$0")" && pwd)"
PY="$B/../venv/Scripts/python.exe"
LOG="$B/boil.log"
CSV="$B/boil_telemetry.csv"
STATE="$B/boil_state.txt"
MIN=${1:-15}
DIM=${DIM:-8192}
VRAM_MIB=${VRAM_MIB:-19500}
RAM_FRAC=${RAM_FRAC:-0.55}

say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }
boot_epoch() {
  powershell -NoProfile -Command \
    "[int][double]::Parse((Get-Date (Get-CimInstance Win32_OperatingSystem).LastBootUpTime -UFormat %s))" \
    2>/dev/null | tr -d '\r'
}

if [ "$1" = "--report" ]; then
  echo "=== state ==="; [ -f "$STATE" ] && cat "$STATE" || echo "(none)"
  echo; tail -40 "$LOG" 2>/dev/null
  exit 0
fi
if [ "$1" = "--reset" ]; then rm -f "$STATE"; : > "$LOG"; : > "$CSV"; echo reset; exit 0; fi

[ -x "$B/gpu_burn2.exe" ] || { echo "ERROR: gpu_burn2.exe not built"; exit 2; }
BOOT=$(boot_epoch); [ -z "$BOOT" ] && { echo "ERROR: no boot time"; exit 2; }

# ---- did a previous run get cut off? ----------------------------------
if [ -f "$STATE" ]; then
  S=$(grep -a '^started=' "$STATE" | tail -1 | cut -d= -f2)
  D=$(grep -a '^done=' "$STATE" | tail -1 | cut -d= -f2)
  C=$(grep -a '^cap=' "$STATE" | tail -1 | cut -d= -f2)
  if [ "$D" != "1" ] && [ -n "$S" ] && [ "$S" -lt "$BOOT" ] 2>/dev/null; then
    RAN=$(( BOOT - S ))
    say "=============================================================="
    say "CRASH REPRODUCED under full-system load at ${C}W caps."
    say "Ran ~$((RAN/60))m$((RAN%60))s before the machine lost power."
    say "Final telemetry before the cut:"
    tail -15 "$CSV" 2>/dev/null | sed 's/^/     /' | tee -a "$LOG"
    say "=============================================================="
    exit 1
  fi
fi

CAP=$(nvidia-smi --query-gpu=power.limit --format=csv,noheader,nounits | head -1 | cut -d. -f1)
SECS=$(( MIN * 60 ))

# Scratch targets on two different physical disks for parallel I/O.
# Scratch targets. Point SCRATCH1/SCRATCH2 at two DIFFERENT physical
# disks for parallel I/O; both may be the same path if only one exists.
D1=${D1:-${SCRATCH1:-/tmp}/boil_scratch1.bin}
D2=${D2:-${SCRATCH2:-/tmp}/boil_scratch2.bin}

powershell -NoProfile -Command \
  "${FLUSH_CMD:-Write-VolumeCache -DriveLetter C -EA SilentlyContinue}" \
  >/dev/null 2>&1

printf 'test=boil\nstarted=%s\ndone=0\ncap=%s\nvram_mib=%s\nram_frac=%s\n' \
       "$(date +%s)" "$CAP" "$VRAM_MIB" "$RAM_FRAC" > "$STATE"
sync

if [ ! -s "$CSV" ]; then
  echo "ts,gpu0_w,gpu0_c,gpu0_sm,gpu0_util,gpu0_mem,gpu1_w,gpu1_c,gpu1_sm,gpu1_util,gpu1_mem,combined_w,cpu_pct,ram_pct" > "$CSV"
fi

# ---- telemetry: GPUs at 5Hz, CPU/RAM every ~2s ------------------------
(
  CPU=0; RAM=0; i=0
  while :; do
    R=$(nvidia-smi --query-gpu=power.draw,temperature.gpu,clocks.current.sm,utilization.gpu,memory.used \
          --format=csv,noheader,nounits 2>/dev/null | tr -d ' \r' | paste -sd, -)
    W0=$(echo "$R" | cut -d, -f1 | cut -d. -f1)
    W1=$(echo "$R" | cut -d, -f6 | cut -d. -f1)
    # Host counters are slow to query; refresh them every 10th sample.
    if [ $(( i % 10 )) -eq 0 ]; then
      HOST=$(powershell -NoProfile -Command "
\$c=(Get-CimInstance Win32_Processor | Measure-Object -Property LoadPercentage -Average).Average
\$o=Get-CimInstance Win32_OperatingSystem
\$r=[math]::Round(100-(\$o.FreePhysicalMemory/\$o.TotalVisibleMemorySize*100))
\"\$c,\$r\"" 2>/dev/null | tr -d '\r')
      CPU=$(echo "$HOST" | cut -d, -f1); RAM=$(echo "$HOST" | cut -d, -f2)
    fi
    printf '%s,%s,%s,%s,%s\n' "$(date +%H:%M:%S)" "$R" \
      "$(( ${W0:-0} + ${W1:-0} ))" "${CPU:-0}" "${RAM:-0}" >> "$CSV"
    sync 2>/dev/null
    i=$(( i + 1 ))
    sleep 0.2
  done
) >/dev/null 2>&1 &
SAMP=$!

say "=== BOIL @ ${CAP}W for ${MIN}m: 2x FP16 tensor GPU + 24 CPU threads + RAM + 2-disk I/O ==="

CUDA_VISIBLE_DEVICES=0 "$B/gpu_burn2.exe" "$SECS" "$DIM" "$VRAM_MIB" steady > "$B/_boil_g0.txt" 2>&1 &
G0=$!
CUDA_VISIBLE_DEVICES=1 "$B/gpu_burn2.exe" "$SECS" "$DIM" "$VRAM_MIB" steady > "$B/_boil_g1.txt" 2>&1 &
G1=$!
"$PY" "$B/host_load.py" --seconds "$SECS" --ram-frac "$RAM_FRAC" \
     --disk "$D1" --disk "$D2" > "$B/_boil_host.txt" 2>&1 &
H=$!

# ---- assert everything is actually loaded before counting the clock ---
sleep 60
if ! tasklist //FI "IMAGENAME eq gpu_burn2.exe" 2>/dev/null | grep -q gpu_burn2; then
  say "ERROR: gpu_burn2 not running"; head -5 "$B/_boil_g0.txt" "$B/_boil_g1.txt" | tee -a "$LOG"
  kill "$SAMP" "$G0" "$G1" "$H" 2>/dev/null; exit 1
fi
U=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | paste -sd/ -)
M=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | paste -sd/ -)
LAST=$(tail -1 "$CSV")
say "  confirmed: gpu util ${U}%  vram ${M} MiB  cpu $(echo "$LAST"|cut -d, -f13)%  ram $(echo "$LAST"|cut -d, -f14)%"
grep -h "buffers x" "$B/_boil_g0.txt" "$B/_boil_g1.txt" 2>/dev/null | sed 's/^/     /' | tee -a "$LOG"
grep -h "holding" "$B/_boil_host.txt" 2>/dev/null | sed 's/^/     /' | tee -a "$LOG"

for (( t=180; t<=SECS; t+=180 )); do
  sleep 180
  PK=$(awk -F, 'NR>1 && $12+0>m {m=$12+0} END {printf "%.0f", m}' "$CSV" 2>/dev/null)
  say "  t+$((t/60))m  peak combined ${PK}W   last: $(tail -1 "$CSV")"
done

wait "$G0" "$G1" 2>/dev/null
kill "$H" 2>/dev/null; wait "$H" 2>/dev/null
kill "$SAMP" 2>/dev/null
printf 'done=1\n' >> "$STATE"; sync
rm -f "$D1" "$D2" 2>/dev/null

say "BOIL SURVIVED ${MIN}m at ${CAP}W under full-system load."
grep -h "burn2 done" "$B/_boil_g0.txt" "$B/_boil_g1.txt" 2>/dev/null | sed 's/^/     /' | tee -a "$LOG"
"$PY" "$B/boil_report.py" 2>&1 | tee -a "$LOG"
