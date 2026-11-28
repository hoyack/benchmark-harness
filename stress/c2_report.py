#!/usr/bin/env python3
"""Summarise condition2_telemetry.csv, emphasising transients.

The question this investigation turned on is whether crashes track average
power or current slew rate, so the slew statistics matter more than the means.
Tolerates short rows: the 5 Hz sampler occasionally writes a partial line when
nvidia-smi is slow, and an unguarded reader would crash on it.
"""
import csv
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent


def load(name):
    p = HERE / name
    if not p.exists():
        return []
    raw = p.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"").decode(
        "utf-8", "replace")
    rows = []
    for r in csv.DictReader(raw.splitlines()):
        try:
            rows.append({
                "w0": float(r["gpu0_w"]), "w1": float(r["gpu1_w"]),
                "u0": float(r["gpu0_util"]), "u1": float(r["gpu1_util"]),
                "c0": float(r["gpu0_c"]), "c1": float(r["gpu1_c"]),
                "m0": float(r["gpu0_mem"]), "m1": float(r["gpu1_mem"]),
            })
        except (TypeError, ValueError, KeyError):
            continue
    return rows


def stat(v):
    return (min(v), sum(v) / len(v), max(v)) if v else (0, 0, 0)


def main():
    rows = load("condition2_telemetry.csv")
    if not rows:
        print("no usable telemetry")
        return 1
    comb = [r["w0"] + r["w1"] for r in rows]
    print("\n=== condition 2: %d samples at ~5 Hz (%.1f min) ==="
          % (len(rows), len(rows) * 0.2 / 60))
    for label, key in (("power W", "w"), ("util %", "u"),
                       ("temp C", "c"), ("VRAM MiB", "m")):
        a = stat([r[key + "0"] for r in rows])
        b = stat([r[key + "1"] for r in rows])
        print("  %-10s bus01 %7.0f/%7.1f/%7.0f   bus05 %7.0f/%7.1f/%7.0f  (min/avg/max)"
              % (label, a[0], a[1], a[2], b[0], b[1], b[2]))
    cs = stat(comb)
    print("  %-10s %.0f min / %.1f mean / %.0f PEAK W" % ("combined", cs[0], cs[1], cs[2]))

    # Slew: the mechanism under test. 200ms sampling cannot see the real
    # microsecond spikes, so treat these as a lower bound.
    def slew(v):
        return max(abs(v[i] - v[i - 1]) for i in range(1, len(v))) if len(v) > 1 else 0
    print("\n  biggest 200ms change (lower bound on real di/dt):")
    print("    bus01 %.0f W   bus05 %.0f W   combined %.0f W"
          % (slew([r["w0"] for r in rows]), slew([r["w1"] for r in rows]), slew(comb)))
    sw = cs[2] - cs[0]
    print("    combined swing across the run: %.0f W" % sw)

    both = sum(1 for r in rows if r["u0"] >= 50 and r["u1"] >= 50)
    print("\n  both cards >=50%% util: %d of %d samples (%.0f%%)"
          % (both, len(rows), 100.0 * both / len(rows)))
    print("\n  for comparison, the synthetic steady test that SURVIVED 30 min:")
    print("    combined 449 W peak, 436 W mean, near-zero slew")
    return 0


if __name__ == "__main__":
    sys.exit(main())
