#!/bin/bash
# Re-run both gpt-oss models after the leaked-argument detector fix.
#
# Ollama's harmony template emits tool calls as bare argument objects in
# message content ({"path":"...","line_start":1}). The original detector only
# matched leaks carrying a tool name or XML wrapper, so the loop scored those
# fragments as final answers and ended tasks early -- 24 of gpt-oss:20b's
# failures were no_tool_call stops. The fix is a no-op for models that do not
# leak, so other results stay comparable.
B="$(cd "$(dirname "$0")" && pwd)"
PY="$B/../venv/Scripts/python.exe"
LOG="$B/gptoss_rerun.log"
export OLLAMA_LLM_LIBRARY=cuda_v12
say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

say "armed; waiting for the main sequence to finish"
while ! grep -qa "RESUME COMPLETE" "$B/resume.log" 2>/dev/null; do sleep 60; done
say "proceeding"
for SPEC in "gpt-oss:20b 5" "gpt-oss:120b 2"; do
  set -- $SPEC; M=$1; R=$2
  ollama list 2>/dev/null | grep -qF "$M" || { say "SKIP $M"; continue; }
  say "=== $M : suite x$R with the fixed detector ==="
  "$PY" "$B/harness.py" --model "$M" --tier all --repeats "$R" --python "$PY" 2>&1 \
    | sed 's/\r$//' | grep -E "pass [0-9]+/|bad args|server 5xx" | tee -a "$LOG"
  ollama stop "$M" >/dev/null 2>&1
  sleep 30
  say "--- $M done ---"
done
say "GPTOSS RERUN COMPLETE"
"$PY" "$B/report.py" all 2>&1 | tee -a "$LOG"
