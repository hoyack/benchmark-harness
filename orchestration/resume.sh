#!/bin/bash
# Single serial resume after the 03:58 power loss (Kernel-Power 41), rewritten
# after two further findings:
#
#  1. Ollama 0.40.18 selects its cuda_v13 backend on driver 621.14, and that
#     build is missing SM 8.6 (Ampere) kernels for some model code paths --
#     qwen3-coder, devstral-small-2 and gemma4 all died with "CUDA error:
#     device kernel image is invalid". OLLAMA_LLM_LIBRARY=cuda_v12 fixes it,
#     and is almost certainly what 0.40.16 was using all along, so pinning it
#     restores comparability rather than breaking it.
#  2. inkling-2-mini tries to allocate a 50.8GB compute buffer at num_ctx
#     65536 and OOMs on 24GB cards. It runs at 32768, so it is included at the
#     reduced context and footnoted rather than dropped.
#
# Electrical precautions, from how the crash actually happened: no download
# ever overlaps GPU work, and there is a cooldown between models because the
# cut landed on a model unload->load transition.

B="$(cd "$(dirname "$0")" && pwd)"
PY="$B/../venv/Scripts/python.exe"
LOG="$B/resume.log"
COOLDOWN=${COOLDOWN:-30}

# Pin the working CUDA backend for every child process.
export OLLAMA_LLM_LIBRARY=cuda_v12

say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }
have() { ollama list 2>/dev/null | grep -qF "$1"; }

cool() {
  ollama stop "$1" >/dev/null 2>&1
  sleep "$COOLDOWN"
}

# sweep <model> [num_ctx]
sweep() {
  local M=$1 C=${2:-65536}
  have "$M" || return 0
  say "--- sweep $M (num_ctx=$C) ---"
  "$PY" "$B/sweep.py" --model "$M" --num-ctx "$C" 2>&1 | sed 's/\r$//' | tee -a "$LOG"
  cool "$M"
}

# suite <model> <repeats> [num_ctx]
suite() {
  local M=$1 R=${2:-5} C=${3:-65536}
  have "$M" || { say "SKIP $M (not present)"; return 0; }
  say "=== $M : suite x$R (num_ctx=$C) ==="
  "$PY" "$B/harness.py" --model "$M" --tier all --repeats "$R" \
      --num-ctx "$C" --python "$PY" 2>&1 \
    | sed 's/\r$//' | grep -E "pass [0-9]+/|bad args|server 5xx|LOAD FAILED" | tee -a "$LOG"
  cool "$M"
  say "--- $M done ---"
}

# ---- 0. preflight -------------------------------------------------------
say "resume start; backend pinned to $OLLAMA_LLM_LIBRARY"
CAP=$(nvidia-smi --query-gpu=power.limit --format=csv,noheader,nounits 2>/dev/null | head -1 | cut -d. -f1)
say "GPU power cap reads ${CAP}W (clock lock also active at 1500MHz)"
if ! grep -qa "HEAVY PULL DONE" "$B/../pull_heavy.log" 2>/dev/null; then
  say "waiting for the flash-next download"
  while ! grep -qa "HEAVY PULL DONE" "$B/../pull_heavy.log" 2>/dev/null; do sleep 60; done
fi

# ---- 1. re-measure throughput at the current settings -------------------
# Every local model, so speed numbers are internally comparable under the new
# power cap, clock lock and CUDA backend. Skips embedders, the user's keepers
# and any leftover probe- models.
say "=== re-sweeping local models at ${CAP}W / cuda_v12 ==="
for M in $(ollama list 2>/dev/null | tail -n +2 \
           | awk 'NF && $1 !~ /embed|^gemma4|cloud|^probe-/ {print $1}'); do
  case "$M" in
    inkling-2-mini*) sweep "$M" 32768 ;;
    *)               sweep "$M" ;;
  esac
done

# ---- 2. the drift control the crash interrupted -------------------------
say "=== drift control: qwen3-coder on 0.40.18 / cuda_v12 ==="
suite qwen3-coder:latest 5

# ---- 3. the models 0.40.16 could not load ------------------------------
suite inkling-2-mini:latest 5 32768
suite gpt-oss:20b 5
# 65G against 48G VRAM: offloaded, far slower, reduced sample.
suite gpt-oss:120b 2

# ---- 4. qwen3.8 and the multi-token-prediction variants ---------------
suite qwen3.8:27b-q8_0 5
suite qwen3.8:27b-mtp-q8_0 5
suite qwen3.6:27b-mtp-q8_0 5

# ---- 5. the 176.9B qwen4exp prototype ---------------------------------
suite qwen3.8-flash-next:125b-a6b-q4_K_M 2

# ---- 6. hard tier on the finalists ------------------------------------
say "=== hard tier ==="
FINALISTS=$("$PY" - "$B" <<'PYEOF'
import json, pathlib, subprocess, sys
base = pathlib.Path(sys.argv[1]) / "results"
present = subprocess.run(["ollama", "list"], capture_output=True, text=True).stdout
rows = []
for p in base.glob("*__all.json"):
    try:
        d = json.load(open(p))
    except Exception:
        continue
    if d.get("load_failed") or not d.get("records"):
        continue
    if d["model"].split(":")[0] not in present:
        continue
    rows.append((d["pass_rate"], -d.get("total_turns", 10**9), d["model"]))
rows.sort(reverse=True)
print(" ".join(m for _, _, m in rows[:6]))
PYEOF
)
say "finalists: ${FINALISTS:-<none>}"
for M in $FINALISTS; do
  C=65536
  case "$M" in inkling-2-mini*) C=32768 ;; esac
  say "=== $M : hard tier x5 ==="
  "$PY" "$B/harness.py" --model "$M" --tier hard --repeats 5 \
      --num-ctx "$C" --python "$PY" 2>&1 \
    | sed 's/\r$//' | grep -E "pass [0-9]+/|PASS|FAIL|bad args" | tee -a "$LOG"
  cool "$M"
done

# ---- 7. is speculative decoding a free config win? --------------------
# qwen3.8's -mtp tag shares the base model blob exactly and differs only by
# draft_num_predict=4, so the parameter alone should reproduce it. qwen3.6's
# -mtp tag ships DIFFERENT weights of the same size, so for that family the
# parameter alone probably will not -- which is the thing being tested.
say "=== mtp probe: draft_num_predict on base weights ==="
for BASE in qwen3.6:27b-q8_0 qwen3.8:27b-q8_0; do
  have "$BASE" || continue
  D="probe-$(echo "$BASE" | tr ':.' '--')-draft"
  printf 'FROM %s\nPARAMETER draft_num_predict 4\n' "$BASE" > "$B/_probe.Modelfile"
  if ollama create "$D" -f "$B/_probe.Modelfile" >/dev/null 2>&1; then
    say "probe: $BASE baseline vs $D (parameter only)"
    sweep "$BASE"
    sweep "$D"
    ollama rm "$D" >/dev/null 2>&1
  else
    say "probe: could not create $D"
  fi
  rm -f "$B/_probe.Modelfile"
done

say "RESUME COMPLETE"
"$PY" "$B/report.py" all 2>&1 | tee -a "$LOG"
"$PY" "$B/report.py" hard 2>&1 | tee -a "$LOG"
