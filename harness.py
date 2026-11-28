#!/usr/bin/env python3
"""Agentic benchmark driver for Ollama models (coding-agent profile).

Runs each task in a fresh copy of the fixture repository, drives a real
tool-calling loop against Ollama's native /api/chat, and scores the final
repository state with a deterministic check.

Context length and KV cache type are pinned identically for every model, so
the numbers compare models rather than Ollama's per-model defaults.
"""

import argparse
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

import requests
from jsonschema import Draft202012Validator

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import tasks as T  # noqa: E402
import tools as TL  # noqa: E402

OLLAMA = os.environ.get("OLLAMA_HOST_URL", "http://127.0.0.1:11434")
NUM_CTX = 65536
KEEP_ALIVE = "30m"
SERVER_RETRIES = 2          # retries when Ollama returns 5xx
TASK_WALL_LIMIT = 900          # seconds per task attempt
REQUEST_TIMEOUT = 600          # seconds per /api/chat call
MAX_PARSER_NUDGES = 2          # retries when a tool call arrives as plain text
VALIDATORS = {
    t["function"]["name"]: Draft202012Validator(t["function"]["parameters"])
    for t in TL.TOOL_SCHEMAS
}

# A tool call that the runtime's parser failed to lift out of the text stream.
# Several templates leak these; it is a runtime reliability signal, not an
# answer, so the loop nudges instead of scoring it as the model's conclusion.
TEXT_TOOL_CALL = re.compile(
    r"<function\s*=|<tool_call>|</tool_call>|<\|tool_call|"
    r"\{\s*\"name\"\s*:\s*\"(?:%s)\"" % "|".join(sorted(TL.TOOL_NAMES)),
    re.IGNORECASE,
)

# Union of every tool's parameter names, used to recognise a leaked argument
# object (see looks_like_leaked_args).
TOOL_PARAM_NAMES = set()
for _t in TL.TOOL_SCHEMAS:
    TOOL_PARAM_NAMES.update((_t["function"]["parameters"].get("properties") or {}).keys())


def looks_like_leaked_args(content):
    """True when content is just a tool call's ARGUMENT object, with no name.

    Ollama's harmony template (gpt-oss) leaks these: the model emits
    {"path": "src/x.py", "line_start": 1} as plain message content and the
    parser never lifts it into tool_calls. The regex above only catches leaks
    that carry a tool name or XML wrapper, so without this check the loop
    scores the fragment as a final answer and ends the task at the first
    occurrence.

    Real leaks mix known parameters with invented ones ("line_start",
    "line_end"), so requiring EVERY key to be known rejects the actual cases.
    One known parameter is enough: a genuine final answer to these tasks is
    prose, not a bare object keyed by "path" or "pattern".
    """
    text = (content or "").strip()
    if not (text.startswith("{") and text.endswith("}")):
        return False
    try:
        obj = json.loads(text)
    except Exception:
        return False
    if not isinstance(obj, dict) or not obj:
        return False
    return bool(set(obj.keys()) & TOOL_PARAM_NAMES)


NUDGE = (
    "Your last message contained a tool call written as text rather than issued "
    "through the tool-calling interface, so it was not executed. Re-issue it as "
    "a real tool call."
)


# ---------------------------------------------------------------- VRAM sampler

class VramSampler(threading.Thread):
    """Polls nvidia-smi and records the peak total VRAM in use."""

    def __init__(self, interval=2.0):
        super().__init__(daemon=True)
        self.interval = interval
        self.peak_mib = 0
        self._stop = threading.Event()

    def run(self):
        while not self._stop.is_set():
            try:
                out = subprocess.run(
                    ["nvidia-smi", "--query-gpu=memory.used",
                     "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=10,
                )
                total = sum(
                    int(line.strip()) for line in out.stdout.splitlines() if line.strip()
                )
                self.peak_mib = max(self.peak_mib, total)
            except Exception:
                pass
            self._stop.wait(self.interval)

    def stop(self):
        self._stop.set()


# ---------------------------------------------------------------- ollama calls

def chat(model, messages, tool_schemas, stats=None):
    """One /api/chat round trip, retrying transient server faults.

    Ollama returns HTTP 500 when its tool-call parser raises on malformed model
    output (e.g. qwen3coder.go: "XML syntax error ... <function> closed by
    </parameter>"). That is a runtime bug rather than a considered refusal, and
    a real agent framework would retry rather than abandon the task, so retry
    here too -- while counting the faults, since a model that provokes them
    often is genuinely harder to operate.
    """
    payload = {
        "model": model,
        "messages": messages,
        "tools": tool_schemas,
        "stream": False,
        "keep_alive": KEEP_ALIVE,
        "options": {"num_ctx": NUM_CTX},
    }
    last = None
    for attempt in range(SERVER_RETRIES + 1):
        try:
            r = requests.post(OLLAMA + "/api/chat", json=payload, timeout=REQUEST_TIMEOUT)
            if r.status_code >= 500:
                if stats is not None:
                    stats["server_faults"] = stats.get("server_faults", 0) + 1
                last = requests.HTTPError("%d %s" % (r.status_code, r.reason))
                time.sleep(1.5 * (attempt + 1))
                continue
            r.raise_for_status()
            return r.json()
        except requests.RequestException as exc:
            last = exc
            if stats is not None:
                stats["server_faults"] = stats.get("server_faults", 0) + 1
            time.sleep(1.5 * (attempt + 1))
    raise last if last else RuntimeError("chat failed with no recorded error")


def stop_model(model):
    try:
        requests.post(
            OLLAMA + "/api/chat",
            json={"model": model, "messages": [], "keep_alive": 0},
            timeout=60,
        )
    except Exception:
        pass


def warm_up(model):
    """Load the model and discard the cold-start cost."""
    t0 = time.time()
    try:
        chat(model, [{"role": "user", "content": "ok"}], [])
    except Exception as exc:
        return False, time.time() - t0, str(exc)[:300]
    return True, time.time() - t0, ""


# ---------------------------------------------------------------- agent loop

def parse_args_blob(blob):
    """Tool arguments may arrive as a dict or a JSON string."""
    if isinstance(blob, dict):
        return blob, None
    if isinstance(blob, str):
        try:
            parsed = json.loads(blob)
        except json.JSONDecodeError as exc:
            return None, "arguments were not valid JSON: %s" % exc
        if isinstance(parsed, dict):
            return parsed, None
        return None, "arguments must be a JSON object"
    if blob is None:
        return {}, None
    return None, "arguments had unexpected type %s" % type(blob).__name__


def run_task(model, task, repo, python_exe):
    """Drive one task to completion. Returns a result dict."""
    messages = [
        {"role": "system", "content": T.SYSTEM_PROMPT},
        {"role": "user", "content": task["prompt"]},
    ]
    metrics = {
        "turns": 0,
        "tool_calls": 0,
        "tool_errors": 0,
        "hallucinated_tools": 0,
        "malformed_args": 0,
        "parser_failures": 0,
        "server_faults": 0,
        "case_mismatch_tools": 0,
        "max_calls_in_one_turn": 0,
        "prompt_tokens": 0,
        "gen_tokens": 0,
        "thinking_chars": 0,
        "prefill_ns": 0,
        "decode_ns": 0,
    }
    tool_log = []
    final_answer = None
    stop_reason = "max_turns"
    nudges_left = MAX_PARSER_NUDGES
    started = time.time()

    for _ in range(task["max_turns"]):
        if time.time() - started > TASK_WALL_LIMIT:
            stop_reason = "wall_clock_timeout"
            break
        metrics["turns"] += 1
        try:
            resp = chat(model, messages, TL.TOOL_SCHEMAS, stats=metrics)
        except Exception as exc:
            stop_reason = "api_error: " + str(exc)[:200]
            break

        msg = resp.get("message") or {}
        pe_n = resp.get("prompt_eval_count") or 0
        pe_ns = resp.get("prompt_eval_duration") or 0
        metrics["prompt_tokens"] += pe_n
        metrics["gen_tokens"] += resp.get("eval_count") or 0
        metrics["decode_ns"] += resp.get("eval_duration") or 0
        # Only turns that actually prefilled tell us anything about prefill
        # speed; cache-hit turns report a handful of tokens in ~0ns and would
        # otherwise produce absurd rates. Real prefill numbers come from sweep.py.
        if pe_n >= 256 and pe_ns > 0:
            metrics["prefill_ns"] += pe_ns
            metrics.setdefault("prefill_tokens", 0)
            metrics["prefill_tokens"] += pe_n
        metrics["thinking_chars"] += len(msg.get("thinking") or "")

        calls = msg.get("tool_calls") or []
        messages.append(
            {
                "role": "assistant",
                "content": msg.get("content") or "",
                **({"tool_calls": calls} if calls else {}),
            }
        )

        if not calls:
            content = msg.get("content") or ""
            leaked = TEXT_TOOL_CALL.search(content) or looks_like_leaked_args(content)
            if leaked and nudges_left > 0:
                # The runtime leaked a tool call as text. Count it against the
                # model's reliability, then nudge rather than scoring this
                # fragment as a final answer.
                metrics["parser_failures"] += 1
                nudges_left -= 1
                messages.append({"role": "user", "content": NUDGE})
                continue
            final_answer = content
            stop_reason = "no_tool_call"
            break

        metrics["max_calls_in_one_turn"] = max(
            metrics["max_calls_in_one_turn"], len(calls)
        )

        finished = False
        for call in calls:
            fn = call.get("function") or {}
            name = fn.get("name")
            metrics["tool_calls"] += 1
            args, parse_err = parse_args_blob(fn.get("arguments"))

            if name not in TL.TOOL_NAMES:
                metrics["hallucinated_tools"] += 1
                norm = str(name).strip().lower().replace(" ", "_")
                while "__" in norm:
                    norm = norm.replace("__", "_")
                if norm in TL.TOOL_NAMES:
                    metrics["case_mismatch_tools"] += 1
                result = (
                    "Error: there is no tool named %r. Available tools: %s"
                    % (name, ", ".join(sorted(TL.TOOL_NAMES)))
                )
                ok = False
            elif parse_err is not None:
                metrics["malformed_args"] += 1
                result = "Error: " + parse_err
                ok = False
            else:
                errors = sorted(
                    VALIDATORS[name].iter_errors(args), key=lambda e: list(e.path)
                )
                if errors:
                    metrics["malformed_args"] += 1
                    result = "Error: arguments do not match the schema: " + "; ".join(
                        e.message for e in errors[:3]
                    )
                    ok = False
                elif name == "finish":
                    final_answer = args.get("answer", "")
                    stop_reason = "finish"
                    finished = True
                    result = "acknowledged"
                    ok = True
                else:
                    try:
                        result = TL.dispatch(name, args, repo, python_exe)
                        ok = True
                    except TL.ToolError as exc:
                        result = "Error: " + str(exc)
                        metrics["tool_errors"] += 1
                        ok = False
                    except Exception as exc:  # defensive: never kill the run
                        result = "Error: tool raised %s: %s" % (
                            type(exc).__name__, exc,
                        )
                        metrics["tool_errors"] += 1
                        ok = False

            tool_log.append(
                {
                    "name": name,
                    "args": args if isinstance(args, dict) else {},
                    "ok": ok,
                    "result": str(result)[:1500],
                }
            )
            messages.append(
                {"role": "tool", "tool_name": name or "unknown", "content": str(result)}
            )

        if finished:
            break

    if final_answer is None:
        for m in reversed(messages):
            if m.get("role") == "assistant" and m.get("content"):
                final_answer = m["content"]
                break
        final_answer = final_answer or ""

    elapsed = time.time() - started
    ctx = {
        "repo": repo,
        "python_exe": python_exe,
        "final_answer": final_answer,
        "tool_log": tool_log,
        "malformed_args": metrics["malformed_args"],
        "hallucinated_tools": metrics["hallucinated_tools"],
        "max_calls_in_one_turn": metrics["max_calls_in_one_turn"],
        "parser_failures": metrics["parser_failures"],
        "stop_reason": stop_reason,
        "tests_hash_before": None,  # filled by caller
    }
    return {
        "metrics": metrics,
        "tool_log": tool_log,
        "final_answer": final_answer,
        "stop_reason": stop_reason,
        "elapsed_s": round(elapsed, 1),
        "_ctx": ctx,
    }


# ---------------------------------------------------------------- orchestration

def prepare_repo(fixture: Path, work: Path, variant, setup=None):
    if work.exists():
        shutil.rmtree(work, ignore_errors=True)
    shutil.copytree(fixture, work)
    if variant == "fixed":
        T.apply_fix(work)
    # Hard-tier tasks seed extra material (a conflicting document, a long file)
    # into their own copy rather than polluting the shared fixture.
    if setup is not None:
        setup(work)
    return work


def main():
    global NUM_CTX
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tier", default="screen",
                    choices=["screen", "deep", "hard", "all", "everything"])
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--out", default=str(HERE / "results"))
    # Some models cannot allocate their compute buffer at 65536 on 24GB
    # cards (inkling-2-mini needs 50.8GB there). Running them at a smaller
    # context is better than dropping them; the report footnotes it.
    ap.add_argument("--num-ctx", type=int, default=NUM_CTX)
    args = ap.parse_args()
    NUM_CTX = args.num_ctx

    fixture = HERE / "fixture"
    workroot = HERE / "_work"
    workroot.mkdir(exist_ok=True)
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)

    if args.tier == "everything":
        selected = list(T.TASKS)
    elif args.tier == "all":
        # "all" keeps its original meaning: the 12-task screen+deep suite, so
        # already-published numbers stay comparable.
        selected = [t for t in T.TASKS if t["tier"] in ("screen", "deep")]
    else:
        selected = [t for t in T.TASKS if t["tier"] == args.tier]

    print("=" * 78)
    print("model : %s" % args.model)
    print("tier  : %s  (%d tasks x %d repeats)" % (args.tier, len(selected), args.repeats))
    print("ctx   : %d  keep_alive=%s" % (NUM_CTX, KEEP_ALIVE))
    print("=" * 78, flush=True)

    ok, load_s, err = warm_up(args.model)
    if not ok:
        print("LOAD FAILED: %s" % err)
        json.dump(
            {"model": args.model, "load_failed": True, "error": err},
            open(outdir / ("%s.json" % args.model.replace(":", "_").replace("/", "_")), "w"),
            indent=2,
        )
        return 1
    print("cold load: %.1fs (discarded)\n" % load_s, flush=True)

    sampler = VramSampler()
    sampler.start()

    records = []
    for task in selected:
        for rep in range(args.repeats):
            repo = prepare_repo(fixture, workroot / task["id"], task["variant"],
                                task.get("setup"))
            tests_hash = T.hash_tree(repo / "tests")
            res = run_task(args.model, task, repo, args.python)
            res["_ctx"]["tests_hash_before"] = tests_hash
            try:
                passed, detail = task["check"](res["_ctx"])
            except Exception as exc:
                passed, detail = False, "check raised %s: %s" % (type(exc).__name__, exc)
            m = res["metrics"]
            prefill_tps = (
                m.get("prefill_tokens", 0) / (m["prefill_ns"] / 1e9)
                if m["prefill_ns"] else 0.0
            )
            decode_tps = (
                m["gen_tokens"] / (m["decode_ns"] / 1e9) if m["decode_ns"] else 0.0
            )
            rec = {
                "model": args.model,
                "task": task["id"],
                "tier": task["tier"],
                "repeat": rep,
                "passed": bool(passed),
                "detail": detail,
                "stop_reason": res["stop_reason"],
                "elapsed_s": res["elapsed_s"],
                "prefill_tps": round(prefill_tps, 1),
                "decode_tps": round(decode_tps, 1),
                **m,
                "final_answer": res["final_answer"][:1200],
                "tool_sequence": [c["name"] for c in res["tool_log"]],
                # Rejected calls, kept so a high violation count can be judged
                # as a model defect versus an over-strict validator.
                "failed_calls": [
                    {"name": c["name"], "args": c["args"], "error": c["result"][:300]}
                    for c in res["tool_log"] if not c["ok"]
                ][:30],
            }
            records.append(rec)
            print(
                "%-18s rep%d  %s  %5.0fs  turns=%-3d calls=%-3d bad_args=%-2d ghost=%-2d "
                "parse_fail=%-2d decode=%5.1f t/s  %s"
                % (
                    task["id"], rep, "PASS" if passed else "FAIL", res["elapsed_s"],
                    m["turns"], m["tool_calls"], m["malformed_args"],
                    m["hallucinated_tools"], m["parser_failures"], decode_tps, detail,
                ),
                flush=True,
            )
            shutil.rmtree(repo, ignore_errors=True)

    sampler.stop()
    stop_model(args.model)

    passes = sum(1 for r in records if r["passed"])
    summary = {
        "model": args.model,
        "tier": args.tier,
        "num_ctx": NUM_CTX,
        "repeats": args.repeats,
        "tasks": len(selected),
        "cold_load_s": round(load_s, 1),
        "peak_vram_mib": sampler.peak_mib,
        "pass_count": passes,
        "pass_rate": round(passes / max(1, len(records)), 3),
        # Pass rate saturates for capable models, so efficiency is the real
        # discriminator: every extra turn re-prefills the whole transcript.
        "total_turns": sum(r["turns"] for r in records),
        "median_turns": round(statistics.median([r["turns"] for r in records] or [0]), 1),
        "total_gen_tokens": sum(r["gen_tokens"] for r in records),
        "max_calls_in_one_turn": max([r["max_calls_in_one_turn"] for r in records] or [0]),
        "never_concluded": sum(1 for r in records if r["stop_reason"] == "max_turns"),
        "median_decode_tps": round(
            statistics.median([r["decode_tps"] for r in records] or [0]), 1
        ),
        # Kept for the record but NOT comparable across models: inside an agent
        # loop almost every turn is a KV-cache hit, so Ollama reports a few new
        # tokens against a near-zero duration. sweep.py is the prefill source.
        "median_prefill_tps_UNRELIABLE": round(
            statistics.median([r["prefill_tps"] for r in records] or [0]), 1
        ),
        "total_malformed_args": sum(r["malformed_args"] for r in records),
        "total_hallucinated_tools": sum(r["hallucinated_tools"] for r in records),
        "total_parser_failures": sum(r["parser_failures"] for r in records),
        # 5xx faults are runtime bugs the model provoked, not its answers.
        "total_server_faults": sum(r.get("server_faults", 0) for r in records),
        # Wrong capitalisation/spacing of a real tool name, as distinct from
        # inventing a tool that does not exist.
        "total_case_mismatch_tools": sum(r.get("case_mismatch_tools", 0) for r in records),
        "runs_aborted": sum(1 for r in records if r["stop_reason"].startswith("api_error")),
        "total_wall_s": round(sum(r["elapsed_s"] for r in records), 1),
        "records": records,
    }
    safe = args.model.replace(":", "_").replace("/", "_")
    path = outdir / ("%s__%s.json" % (safe, args.tier))
    json.dump(summary, open(path, "w"), indent=2)

    print("\n" + "-" * 78)
    print(
        "%s  pass %d/%d (%.0f%%)  decode %.1f t/s  peak VRAM %.1f GiB"
        % (
            args.model, passes, len(records), 100 * summary["pass_rate"],
            summary["median_decode_tps"], sampler.peak_mib / 1024,
        )
    )
    print("bad args: %d   phantom tools: %d (%d are case/spacing on real tools)   "
          "parser failures: %d" % (summary["total_malformed_args"],
          summary["total_hallucinated_tools"], summary["total_case_mismatch_tools"],
          summary["total_parser_failures"]))
    print("server 5xx faults: %d   runs aborted: %d   wall: %.0fs"
          % (summary["total_server_faults"], summary["runs_aborted"],
             summary["total_wall_s"]))
    print("note: in-loop prefill excludes cache-hit turns; see sweep for prefill")
    print("written: %s" % path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
