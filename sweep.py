#!/usr/bin/env python3
"""Throughput sweep: prefill and decode speed as context occupancy grows.

An agent loop re-sends a growing transcript every turn, so decode speed at an
empty context is close to meaningless. This measures both phases at several
occupancy levels with num_ctx pinned, and records whether the model stayed
resident on the GPUs.
"""

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import requests

OLLAMA = os.environ.get("OLLAMA_HOST_URL", "http://127.0.0.1:11434")
NUM_CTX = 65536
KEEP_ALIVE = "30m"
PREDICT = 200
LEVELS = [2000, 8000, 32000, 60000]

# Filler that tokenizes at a realistic rate for code-adjacent text.
FILLER = (
    "def handler(request, context):\n"
    "    payload = request.get('payload', {})\n"
    "    if not payload:\n"
    "        raise ValueError('empty payload')\n"
    "    return {'status': 'ok', 'items': len(payload)}\n\n"
)


def build_prompt(target_tokens):
    """Approximate a target token count with repeated code-like filler."""
    chars = int(target_tokens * 3.6)
    body = (FILLER * (chars // len(FILLER) + 1))[:chars]
    return (
        "Below is a code dump. Read it, then reply with a single sentence "
        "summarising what the repeated function does.\n\n" + body
    )


def processor_split(model):
    """Return the PROCESSOR column from `ollama ps` for this model."""
    try:
        out = subprocess.run(
            ["ollama", "ps"], capture_output=True, text=True, timeout=30
        ).stdout
    except Exception:
        return "unknown"
    base = model.split(":")[0]
    for line in out.splitlines():
        if base in line:
            m = re.search(r"(\d+%/\d+%\s+CPU/GPU|\d+%\s+GPU|100%\s+GPU)", line)
            if m:
                return m.group(1).strip()
            parts = line.split()
            if len(parts) >= 4:
                return parts[3]
    return "unknown"


def peak_vram_mib():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        ).stdout
        return sum(int(x.strip()) for x in out.splitlines() if x.strip())
    except Exception:
        return 0


def one_level(model, target):
    prompt = build_prompt(target)
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "keep_alive": KEEP_ALIVE,
        "options": {"num_ctx": NUM_CTX, "num_predict": PREDICT},
    }
    t0 = time.time()
    r = requests.post(OLLAMA + "/api/chat", json=payload, timeout=900)
    r.raise_for_status()
    d = r.json()
    wall = time.time() - t0

    pe_n = d.get("prompt_eval_count") or 0
    pe_ns = d.get("prompt_eval_duration") or 0
    ev_n = d.get("eval_count") or 0
    ev_ns = d.get("eval_duration") or 0
    return {
        "target_tokens": target,
        "actual_prompt_tokens": pe_n,
        "gen_tokens": ev_n,
        "prefill_tps": round(pe_n / (pe_ns / 1e9), 1) if pe_ns else 0.0,
        "decode_tps": round(ev_n / (ev_ns / 1e9), 1) if ev_ns else 0.0,
        "wall_s": round(wall, 1),
        "processor": processor_split(model),
        "vram_mib": peak_vram_mib(),
    }


def main():
    global NUM_CTX, LEVELS
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "results"))
    ap.add_argument("--num-ctx", type=int, default=NUM_CTX)
    args = ap.parse_args()
    NUM_CTX = args.num_ctx
    # A level at or above the context window cannot be measured.
    LEVELS = [l for l in LEVELS if l < NUM_CTX * 0.92]

    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)

    # Warm load, discarded.
    try:
        requests.post(
            OLLAMA + "/api/chat",
            json={
                "model": args.model,
                "messages": [{"role": "user", "content": "ok"}],
                "stream": False,
                "keep_alive": KEEP_ALIVE,
                "options": {"num_ctx": NUM_CTX},
            },
            timeout=900,
        ).raise_for_status()
    except Exception as exc:
        print("LOAD FAILED: %s" % str(exc)[:300])
        return 1

    print("sweep: %s   num_ctx=%d   num_predict=%d" % (args.model, NUM_CTX, PREDICT))
    print("%9s %9s %11s %11s %8s  %s"
          % ("target", "actual", "prefill t/s", "decode t/s", "VRAM", "processor"))
    rows = []
    for target in LEVELS:
        try:
            row = one_level(args.model, target)
        except Exception as exc:
            print("  %d tokens: FAILED %s" % (target, str(exc)[:160]))
            rows.append({"target_tokens": target, "error": str(exc)[:300]})
            continue
        rows.append(row)
        print("%9d %9d %11.1f %11.1f %7.1fG  %s"
              % (row["target_tokens"], row["actual_prompt_tokens"],
                 row["prefill_tps"], row["decode_tps"],
                 row["vram_mib"] / 1024, row["processor"]), flush=True)

    safe = args.model.replace(":", "_").replace("/", "_")
    path = outdir / ("%s__sweep.json" % safe)
    json.dump({"model": args.model, "num_ctx": NUM_CTX, "levels": rows},
              open(path, "w"), indent=2)
    print("written: %s" % path)

    try:
        requests.post(
            OLLAMA + "/api/chat",
            json={"model": args.model, "messages": [], "keep_alive": 0}, timeout=60,
        )
    except Exception:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
