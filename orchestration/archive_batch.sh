#!/bin/bash
# Archive everything to E:\ollama-models except the user's keepers and the
# models still needed by the benchmark.
#
# Models still in the field are kept because a runtime-version drift check may
# force re-running the whole field on 0.40.18; restoring from E: is a local
# move (minutes) but re-downloading is ~45min each, so only models that are
# both measured and eliminated get archived while the study is live.
#
# Usage: archive_batch.sh [--dry-run]

B="$(cd "$(dirname "$0")" && pwd)"
PY="$B/../venv/Scripts/python.exe"
DRY=""
[ "$1" = "--dry-run" ] && DRY="--dry-run"

# Explicitly kept by the user.
KEEP_USER=(
  "embeddinggemma:latest"
  "qwen3-embedding:latest"
  "gemma4:31b"
  "gemma4:latest"
)

# Still needed: contenders, pending benchmarks, and the in-flight model.
KEEP_FIELD=(
  "qwen3.6:27b-q8_0"
  "qwen3.6:35b-a3b-q8_0"
  "nemotron-3.5-lightning:30b-a3b-q8_0"
  "qwen3-coder:latest"
  "devstral-small-2:latest"
  "muse-glimmer:30b-q8_0"
  "nemotron-cascade-2:30b-a3b-q4_K_M"
  "flint:40b-a2b-q4_1"
  "ripple-preview:65b-q4_K_M"
  "qwen3-coder-next:q4_K_M"
)

keep() {
  for K in "${KEEP_USER[@]}" "${KEEP_FIELD[@]}"; do
    [ "$1" = "$K" ] && return 0
  done
  return 1
}

echo "F: before: $(df -BG /f | tail -1 | awk '{print $4}') free"
echo

TOTAL=0
while read -r NAME SIZE UNIT; do
  [ -z "$NAME" ] && continue
  # Cloud-hosted models have no local weights to move.
  [ "$SIZE" = "-" ] && { echo "SKIP   $NAME (cloud model, no local blobs)"; continue; }
  if keep "$NAME"; then
    echo "KEEP   $NAME"
    continue
  fi
  echo "ARCHIVE $NAME ($SIZE $UNIT)"
  "$PY" "$B/archive_model.py" archive "$NAME" $DRY 2>&1 | sed 's/^/        /'
done < <(ollama list 2>/dev/null | tail -n +2 | awk 'NF {print $1, $3, $4}')

echo
echo "F: after:  $(df -BG /f | tail -1 | awk '{print $4}') free"
echo "E: after:  $(df -BG /e | tail -1 | awk '{print $4}') free"
echo
echo "archived inventory:"
"$PY" "$B/archive_model.py" list 2>&1
