#!/usr/bin/env python3
"""Summarise boil_telemetry.csv across every loaded subsystem."""
import csv
import pathlib
import sys

CSV = pathlib.Path(__file__).resolve().parent / "boil_telemetry.csv"
KEYS = ("gpu0_w", "gpu0_c", "gpu0_sm", "gpu0_util", "gpu0_mem",
        "gpu1_w", "gpu1_c", "gpu1_sm", "gpu1_util", "gpu1_mem",
        "combined_w", "cpu_pct", "ram_pct")


def main():
    if not CSV.exists():
        print("no telemetry at %s" % CSV)
        return 1
    text = CSV.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"").decode(
        "utf-8", "replace")
    rows = []
    for r in csv.DictReader(text.splitlines()):
        try:
            rows.append({k: float(r[k]) for k in KEYS})
        except (TypeError, ValueError, KeyError):
            continue
    if not rows:
        print("no usable samples")
        return 1

    def st(k):
        v = [r[k] for r in rows]
        return min(v), sum(v) / len(v), max(v)

    print("\n=== full-system boil: %d samples (~%.1f min) ==="
          % (len(rows), len(rows) * 0.2 / 60))
    for label, k0, k1 in (("GPU power W", "gpu0_w", "gpu1_w"),
                          ("GPU util %", "gpu0_util", "gpu1_util"),
                          ("GPU temp C", "gpu0_c", "gpu1_c"),
                          ("GPU VRAM MiB", "gpu0_mem", "gpu1_mem"),
                          ("GPU clk MHz", "gpu0_sm", "gpu1_sm")):
        a, b = st(k0), st(k1)
        print("  %-13s bus01 %7.0f/%7.1f/%7.0f   bus05 %7.0f/%7.1f/%7.0f"
              % (label, a[0], a[1], a[2], b[0], b[1], b[2]))
    c = st("combined_w")
    print("  %-13s %.0f min / %.1f mean / %.0f PEAK W" % ("GPU combined", c[0], c[1], c[2]))
    cp, rm = st("cpu_pct"), st("ram_pct")
    print("  %-13s %.0f / %.1f / %.0f %%" % ("CPU", cp[0], cp[1], cp[2]))
    print("  %-13s %.0f / %.1f / %.0f %%" % ("RAM used", rm[0], rm[1], rm[2]))

    comb = [r["combined_w"] for r in rows]
    slew = max(abs(comb[i] - comb[i - 1]) for i in range(1, len(comb))) if len(comb) > 1 else 0
    print("\n  biggest 200ms combined change: %.0f W   total swing: %.0f W"
          % (slew, c[2] - c[0]))
    sat = sum(1 for r in rows
              if r["gpu0_util"] >= 95 and r["gpu1_util"] >= 95 and r["cpu_pct"] >= 80)
    print("  GPUs>=95%% AND cpu>=80%% simultaneously: %d of %d (%.0f%%)"
          % (sat, len(rows), 100.0 * sat / len(rows)))

    print("\n  prior runs for comparison:")
    print("    FP32 steady, GPUs+CPU+disk   449 W peak, ~0 slew   SURVIVED 30 min")
    print("    dual LLM (condition 1)       450 W peak, 122 W/200ms slew")
    print("    Wan + LLM (condition 2)      448 W peak, 120 W/200ms slew, CPU 30%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
