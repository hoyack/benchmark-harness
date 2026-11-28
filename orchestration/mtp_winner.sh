#!/bin/bash
# Does draft_num_predict help the MoE that currently leads the field?
#
# qwen3.8:27b showed 2.41x decode and 2.1x cheaper per solved task from this
# one parameter with ZERO accuracy change, on an identical weight blob. The
# leader is qwen3.6:35b-a3b-q8_0 (60/60, 14.4 s/solved) and no -mtp tag is
# published for it -- but if its GGUF carries draft layers, the parameter alone
# should work. Testing the full suite, not just the sweep, because a speedup
# that costs accuracy would be worthless.
B="$(cd "$(dirname "$0")" && pwd)"
PY="$B/../venv/Scripts/python.exe"
LOG="$B/mtp_winner.log"
export OLLAMA_LLM_LIBRARY=cuda_v12
say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

say "armed; waiting for the gpt-oss re-runs to finish"
while ! grep -qa "GPTOSS RERUN COMPLETE" "$B/gptoss_rerun.log" 2>/dev/null; do sleep 60; done

BASE=qwen3.6:35b-a3b-q8_0
D=probe-qwen36-35b-a3b-draft
ollama list 2>/dev/null | grep -qF "$BASE" || { say "SKIP: $BASE absent"; say "MTP WINNER COMPLETE"; exit 0; }

printf 'FROM %s\nPARAMETER draft_num_predict 4\n' "$BASE" > "$B/_winner.Modelfile"
if ! ollama create "$D" -f "$B/_winner.Modelfile" >/dev/null 2>&1; then
  say "could not create $D"; say "MTP WINNER COMPLETE"; exit 1
fi
rm -f "$B/_winner.Modelfile"

say "=== sweep: $D (draft_num_predict=4 on the leader's base weights) ==="
"$PY" "$B/sweep.py" --model "$D" 2>&1 | sed 's/\r$//' | tee -a "$LOG"
ollama stop "$D" >/dev/null 2>&1; sleep 30

say "=== suite x5: $D -- confirming the speedup costs no accuracy ==="
"$PY" "$B/harness.py" --model "$D" --tier all --repeats 5 --python "$PY" 2>&1 \
  | sed 's/\r$//' | grep -E "pass [0-9]+/|bad args|server 5xx" | tee -a "$LOG"
ollama stop "$D" >/dev/null 2>&1

say "MTP WINNER COMPLETE"
"$PY" "$B/report.py" all 2>&1 | tee -a "$LOG"
