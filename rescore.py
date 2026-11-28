#!/usr/bin/env python3
"""Replay corrected checks against already-stored results.

Three checks were found to be narrower than correct model behaviour and were
widened during the run:

  error_recovery    accepted only "pricing" as the defining file; docs/spec.md
                    is an equally valid answer
  negative_case     matched only VERB negation ("is not available"), missing
                    NOUN-PHRASE negation ("no X tool is available") and
                    "could not"
  conflicting_docs  failed ANY mention of the stale 7.5% figure, which is how
                    a good answer demonstrates it spotted the conflict

All three decide pass/fail purely from the stored final_answer (plus, for
negative_case, the stored hallucinated_tools and stop_reason), so a corrected
check can be replayed offline without re-running a single model.

Checks that inspect repository state (fix_pricing, refactor, fix_all,
semantic_fix, ...) cannot be replayed -- the per-task repo copies are deleted
after each run -- and are deliberately left exactly as measured.
"""
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tasks as T  # noqa: E402

REPLAYABLE = ("negative_case", "conflicting_docs", "error_recovery")
CHECKS = {t["id"]: t["check"] for t in T.TASKS if t["id"] in REPLAYABLE}

total = 0
for path in sorted(HERE.glob("results/*__all.json")) + sorted(HERE.glob("results/*__hard.json")):
    d = json.load(open(path))
    if d.get("load_failed") or not d.get("records"):
        continue
    flipped = []
    for r in d["records"]:
        check = CHECKS.get(r["task"])
        if check is None:
            continue
        ctx = {
            "final_answer": r.get("final_answer", ""),
            "hallucinated_tools": r.get("hallucinated_tools", 0),
            "stop_reason": r.get("stop_reason", ""),
            "malformed_args": r.get("malformed_args", 0),
            "max_calls_in_one_turn": r.get("max_calls_in_one_turn", 1),
            # Only used to build the detail string, not the pass decision.
            "tool_log": [],
        }
        try:
            ok, detail = check(ctx)
        except Exception as exc:
            print("  !! %s / %s: %s" % (d["model"], r["task"], exc))
            continue
        if bool(ok) != bool(r["passed"]):
            flipped.append((r["task"], r["repeat"], r["passed"], bool(ok)))
            r["passed"] = bool(ok)
            r["detail"] = detail + " [rescored]"
    if not flipped:
        continue
    before = d["pass_count"]
    d["pass_count"] = sum(1 for r in d["records"] if r["passed"])
    d["pass_rate"] = round(d["pass_count"] / max(1, len(d["records"])), 3)
    d.setdefault("rescored", []).extend(sorted({t for t, _, _, _ in flipped}))
    d["rescored"] = sorted(set(d["rescored"]))
    json.dump(d, open(path, "w"), indent=2)
    total += len(flipped)
    tasks_hit = ", ".join(sorted({t for t, _, _, _ in flipped}))
    print("  %-44s %2d -> %2d/%-2d  (%d flipped: %s)"
          % (path.name.replace("__all.json", "").replace("__hard.json", " [hard]"),
             before, d["pass_count"], len(d["records"]), len(flipped), tasks_hit))

print("\n%d run%s re-scored" % (total, "" if total == 1 else "s"))
