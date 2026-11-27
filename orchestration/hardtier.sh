#!/bin/bash
# Final stage: run the 4 hard tasks on the models that cleared the main suite.
#
# The 12-task suite has a ceiling -- qwen3.6:27b scores 60/60 there, so it
# cannot rank anything at or above that level. These tasks exist to break ties
# at the top, which is what matters when accuracy is the priority.
#
# Finalists are chosen from the measured results at run time, not guessed in
# advance.

B="$(cd "$(dirname "$0")" && pwd)"
PY="$B/../venv/Scripts/python.exe"
LOG="$B/hardtier.log"
TOP_N=${TOP_N:-6}

say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

say "hardtier armed; waiting for heavy stage"
while ! grep -qa "HEAVY COMPLETE" "$B/heavy.log" 2>/dev/null; do sleep 60; done

# Top N by pass rate, restricted to models still present locally.
FINALISTS=$("$PY" - "$B" "$TOP_N" <<'PY'
import json, pathlib, subprocess, sys
base = pathlib.Path(sys.argv[1]) / "results"
top_n = int(sys.argv[2])
present = subprocess.run(["ollama", "list"], capture_output=True, text=True).stdout
rows = []
for p in base.glob("*__all.json"):
    try:
        d = json.load(open(p))
    except Exception:
        continue
    if d.get("load_failed") or not d.get("records"):
        continue
    m = d["model"]
    if m.split(":")[0] not in present:
        continue
    rows.append((d["pass_rate"], -d.get("total_turns", 10**9), m))
rows.sort(reverse=True)
print(" ".join(m for _, _, m in rows[:top_n]))
PY
)

say "finalists: ${FINALISTS:-<none>}"
[ -z "$FINALISTS" ] && { say "no finalists resolved; stopping"; exit 1; }

for M in $FINALISTS; do
  say "=== $M : hard tier x5 ==="
  "$PY" "$B/harness.py" --model "$M" --tier hard --repeats 5 --python "$PY" 2>&1 \
    | sed 's/\r$//' | tee -a "$LOG"
  ollama stop "$M" >/dev/null 2>&1
  say "--- $M hard done ---"
done

say "HARDTIER COMPLETE"
"$PY" "$B/report.py" hard 2>&1 | tee -a "$LOG"
