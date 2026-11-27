#!/usr/bin/env python3
"""Aggregate benchmark results into a comparison table."""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"

SCREEN_TASKS = ["multi_hop", "fix_pricing", "error_recovery",
                "schema_discipline", "negative_case"]
DEEP_TASKS = ["parallel_reads", "fix_all", "fix_stock", "refactor",
              "no_op_discipline", "investigate_first", "tool_fidelity"]
HARD_TASKS = ["conflicting_docs", "semantic_fix", "contradicted_request",
              "needle_long_file"]


def load(tier):
    out = {}
    for p in sorted(RESULTS.glob("*__%s.json" % tier)):
        d = json.load(open(p))
        if d.get("load_failed"):
            out[d["model"]] = {"load_failed": True, "error": d.get("error", "")}
            continue
        out[d["model"]] = d
    return out


def sweeps():
    out = {}
    for p in sorted(RESULTS.glob("*__sweep.json")):
        d = json.load(open(p))
        out[d["model"]] = d
    return out


def task_grid(data, tasks, tier):
    """Per-task pass/fail grid; with repeats, shows passes out of attempts."""
    print("\n## %s tier - per task\n" % tier.capitalize())
    head = "| model | " + " | ".join(t[:14] for t in tasks) + " | pass |"
    print(head)
    print("|" + "---|" * (len(tasks) + 2))
    rows = []
    for model, d in data.items():
        if d.get("load_failed"):
            continue
        cells = []
        for t in tasks:
            recs = [r for r in d["records"] if r["task"] == t]
            if not recs:
                cells.append("-")
            elif len(recs) == 1:
                r = recs[0]
                if r["passed"]:
                    cells.append("PASS")
                else:
                    # Distinguish a wrong answer from never producing one:
                    # burning the turn budget without calling finish is goal
                    # drift, a different defect from answering incorrectly.
                    cells.append("drift" if r["stop_reason"] == "max_turns" else "fail")
            else:
                npass = sum(1 for r in recs if r["passed"])
                ndrift = sum(
                    1 for r in recs if not r["passed"] and r["stop_reason"] == "max_turns"
                )
                cell = "%d/%d" % (npass, len(recs))
                if ndrift:
                    cell += " (%dd)" % ndrift
                cells.append(cell)
        rows.append((d["pass_rate"], model, cells, d["pass_count"], len(d["records"])))
    for _, model, cells, pc, n in sorted(rows, reverse=True):
        print("| %s | %s | %d/%d |" % (model, " | ".join(cells), pc, n))


def headline(data, sw, tier):
    print("\n## %s tier - headline\n" % tier.capitalize())
    print("| model | pass | turns | batches | decode t/s | prefill t/s @32K | "
          "peak VRAM | all-GPU | bad args | phantom | parse fail | stuck | wall |")
    print("|" + "---|" * 13)
    rows = []
    for model, d in data.items():
        if d.get("load_failed"):
            rows.append((-1, model, None))
            continue
        rows.append((d["pass_rate"], model, d))
    # Rank by pass rate, then by fewest turns: among models that all solve the
    # suite, the one that gets there in fewer round trips is the better agent.
    rows.sort(key=lambda x: (-x[0], x[2].get("total_turns", 1e9) if x[2] else 1e9))
    for rate, model, d in rows:
        if d is None:
            print("| %s | LOAD FAILED | | | | | | | | | | | |" % model)
            continue
        s = sw.get(model, {})
        pf32 = allgpu = "?"
        for lvl in s.get("levels", []):
            if lvl.get("target_tokens") == 32000 and "error" not in lvl:
                pf32 = "%.0f" % lvl["prefill_tps"]
                allgpu = "yes" if "100% GPU" in str(lvl.get("processor")) else str(lvl.get("processor"))
        print("| %s | %d/%d (%.0f%%) | %d | %d | %.1f | %s | %.1f GiB | %s | %d | %d | %d | %d | %.0fs |" % (
            model, d["pass_count"], len(d["records"]), 100 * d["pass_rate"],
            d.get("total_turns", 0), d.get("max_calls_in_one_turn", 0),
            d["median_decode_tps"], pf32, d["peak_vram_mib"] / 1024, allgpu,
            d["total_malformed_args"], d["total_hallucinated_tools"],
            d.get("total_parser_failures", 0), d.get("never_concluded", 0),
            d["total_wall_s"],
        ))


def sweep_table(sw):
    if not sw:
        return
    print("\n## Throughput vs context occupancy\n")
    print("| model | 2K pf/dec | 8K pf/dec | 32K pf/dec | 60K pf/dec |")
    print("|" + "---|" * 5)
    for model, d in sw.items():
        cells = []
        for want in (2000, 8000, 32000, 60000):
            hit = next((l for l in d["levels"] if l.get("target_tokens") == want), None)
            if not hit or "error" in hit:
                cells.append("-")
            else:
                cells.append("%.0f / %.1f" % (hit["prefill_tps"], hit["decode_tps"]))
        print("| %s | %s |" % (model, " | ".join(cells)))


def main():
    tier = sys.argv[1] if len(sys.argv) > 1 else "screen"
    sw = sweeps()
    data = load(tier)
    if not data:
        print("no results for tier %r in %s" % (tier, RESULTS))
        return 1
    tasks = (SCREEN_TASKS if tier == "screen" else DEEP_TASKS if tier == "deep"
             else HARD_TASKS if tier == "hard" else SCREEN_TASKS + DEEP_TASKS)
    headline(data, sw, tier)
    task_grid(data, tasks, tier)
    sweep_table(sw)
    print("\n(prefill numbers come from sweep.py; in-loop prefill is cache-polluted "
          "and intentionally not reported)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
