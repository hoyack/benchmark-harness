#!/usr/bin/env python3
"""Summarise saturate_telemetry.csv.

Tolerates malformed rows: the per-second sampler occasionally writes a short
line when nvidia-smi is slow to answer, and an unguarded reader crashes on the
resulting None fields -- which would hide the very data the run exists to
collect.
"""
import csv
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
CSV = HERE / "saturate_telemetry.csv"

NUM = ("gpu0_w", "gpu0_c", "gpu0_sm", "gpu0_util", "gpu0_mem",
       "gpu1_w", "gpu1_c", "gpu1_sm", "gpu1_util", "gpu1_mem", "cap_w")


def num(row, key):
    v = row.get(key)
    if v is None:
        return None
    v = v.strip()
    if not v:
        return None
    try:
        return float(v)
    except ValueError:
        return None


def stats(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    return min(vals), sum(vals) / len(vals), max(vals)


def main():
    if not CSV.exists():
        print("no telemetry at %s" % CSV)
        return 1
    # nvidia-smi emits CRLF and `paste` preserves the CR when joining its
    # lines, so early samples carry a bare \r mid-row. Python's text mode would
    # translate that into \n and split every sample into two unusable halves.
    # Read as bytes, drop stray CRs, then parse -- this recovers rows written
    # before the sampler was fixed to strip them.
    text = CSV.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"").decode(
        "utf-8", "replace")
    rows = list(csv.DictReader(text.splitlines()))
    good = [r for r in rows if num(r, "gpu0_w") is not None and num(r, "gpu1_w") is not None]
    skipped = len(rows) - len(good)

    phases = sorted({r.get("phase") for r in good if r.get("phase")})
    print("samples: %d usable, %d malformed (skipped)" % (len(good), skipped))

    for ph in phases:
        pr = [r for r in good if r.get("phase") == ph]
        if not pr:
            continue
        print("\n=== phase %s : %d samples (~%d min) ===" % (ph, len(pr), len(pr) // 60))
        for label, k0, k1 in (("power W", "gpu0_w", "gpu1_w"),
                              ("temp C", "gpu0_c", "gpu1_c"),
                              ("SM clk MHz", "gpu0_sm", "gpu1_sm"),
                              ("util %", "gpu0_util", "gpu1_util"),
                              ("VRAM MiB", "gpu0_mem", "gpu1_mem")):
            a, b = stats([num(r, k0) for r in pr]), stats([num(r, k1) for r in pr])
            if not a or not b:
                continue
            print("  %-11s GPU0 %7.0f/%7.1f/%7.0f   GPU1 %7.0f/%7.1f/%7.0f   (min/avg/max)"
                  % (label, a[0], a[1], a[2], b[0], b[1], b[2]))
        # Combined draw is the figure that matters for a PSU transient question.
        comb = [num(r, "gpu0_w") + num(r, "gpu1_w") for r in pr
                if num(r, "gpu0_w") is not None and num(r, "gpu1_w") is not None]
        if comb:
            print("  combined    GPU total %.0f W peak, %.0f W mean" % (max(comb), sum(comb) / len(comb)))
        capped = sum(1 for r in pr if (r.get("gpu0_cap") or "").strip() == "Active")
        print("  power-cap limited on GPU0 for %d of %d samples (%.0f%%)"
              % (capped, len(pr), 100.0 * capped / len(pr)))
        sat = sum(1 for r in pr
                  if (num(r, "gpu0_util") or 0) >= 95 and (num(r, "gpu1_util") or 0) >= 95)
        print("  both GPUs >=95%% util for %d of %d samples (%.0f%%)"
              % (sat, len(pr), 100.0 * sat / len(pr)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
