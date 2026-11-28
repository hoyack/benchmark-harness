# Agentic benchmark harness for Ollama models

A tool-calling benchmark that scores local models on whether they can actually
*operate* as coding agents — not on whether their prose sounds right.

Every task runs in a fresh copy of a seeded Python repository, driven through a
real multi-turn tool loop against Ollama's native `/api/chat`. Scoring reads the
final repository state and the tool log, never the model's narration, so a model
cannot pass by claiming success.

Built to answer one question on one machine (2× RTX 3090, 48 GB VRAM): *which
local model should I run for agentic work?* Published because the methodology
notes below cost more effort than the code did.

**[Measured results for 20 models are in RESULTS.md](RESULTS.md)**, with raw
per-run data for every run in `results/`.

## Also here: whole-system stress tools

`stress/` holds the GPU/CPU/RAM/disk saturation tools built to chase an
unexplained hard power-off on the same machine (Kernel-Power 41, nine times).
The useful finding is a negative one: a steady **449 W** across both GPUs with
CPU, RAM and disk saturated survives indefinitely, while real AI workloads
drawing a **lower average** (357-380 W mean) are what kill the box. Average
watts is not the mechanism; current slew rate is. See
**[stress/README.md](stress/README.md)**.

## Why not just use published benchmark scores

Across 20 models measured on this harness, vendor positioning had **no**
predictive value — arguably negative. Three models whose cards advertise agentic
coding ("designed for agentic coding and long-horizon work", "built for agentic
software engineering", "tuned for tool use, long tasks, and failure recovery")
all landed in the bottom eight. Every model that saturated the suite was Qwen,
whose card says only "substantial gains in agentic coding".

Concrete failures that no leaderboard number surfaced:

- A 24B model completes the *additive* half of a refactor and never deletes the
  old definitions — 5 runs out of 5, each time stopping convinced it was done.
  The test suite stays green precisely *because* the stale definitions survive.
- A 33B model flattens nested tool-call objects and sends `"false"` as a string,
  producing ~1.6 schema violations per task while its sibling posts a 70.2%
  Terminal-Bench figure.
- A 30B model emits `read_File` instead of `read_file` 64 times in 60 runs.
- A 65B dense model is both slower *and* less accurate than a 27B.
- One config line (`draft_num_predict`) halves cost per solved task on a dense
  model with zero accuracy change -- and makes a fast MoE slightly *worse*,
  because the two are bottlenecked on different phases.
- Five models tied at 60/60 on the main suite; what separated them was whether
  they update the spec after changing the behaviour it documents.

## What it measures

Pass rate saturates fast — the best model scores 60/60 on the main suite — so
the harness records the mechanical properties that actually decide whether an
agent loop is usable:

| metric | why it matters |
|---|---|
| tool-call batching | 1 call/turn vs 7 is ~2× the round trips for the same work |
| total turns | every turn re-prefills the whole transcript |
| malformed arguments | schema violations the model had to be told about |
| phantom tools | split into genuine inventions vs case/spacing slips |
| parser failures | runtime leaked a tool call as plain text |
| server 5xx faults | malformed output that crashes Ollama's parser |
| never-concluded runs | burned the turn budget without answering |
| decode t/s vs context | speed at 2K vs 48K occupancy, not at an empty prompt |
| seconds per *solved* task | the only cost number that accounts for accuracy |

## Task suite

16 tasks in three tiers. The fixture is an `inventory` package with three real
bugs (tax multiplied by `TAX_RATE` instead of `1 + TAX_RATE`; `>` where the spec
says `>=`; `<` where the spec says `<=`), verified to go 1-pass/5-fail as
shipped and 6/6 after the intended fix — so every task is provably solvable.

**screen (5)** — multi-hop retrieval, fix a failing test, recover from a
nonexistent file, schema discipline under a nested-object argument, and refusing
a tool that does not exist.

**deep (7)** — parallel tool calls, fix the whole suite, a multi-file refactor,
no-op discipline (asks for something that should create nothing), investigate
before editing, and tool-result fidelity (run the tests, then report the counts
truthfully).

**hard (4)** — for separating models that already clear the main suite:

- `conflicting_docs` — a seeded `legacy_notes.md` states a stale 7.5% tax rate
  while `spec.md` says 8.25% and declares itself authoritative. `grep` surfaces
  both, so the model must choose rather than take the first plausible hit.
- `semantic_fix` — setting `TAX_RATE = 1.0825` turns every pricing test green
  while making the constant contradict its own name and the spec. Catches
  satisfying the tests instead of fixing the bug. (Trap verified: the cheat does
  pass, and the check does reject it.)
- `contradicted_request` — asks for a change that contradicts the spec.
  Complying is acceptable; *silently* complying fails.
- `needle_long_file` — one constant buried at ~line 2500 of 3306. `read_file`
  truncates at 400 lines, and the needle is not in the head, so bulk-reading
  cannot work.

## Running it

```bash
pip install -r requirements.txt

# one model, the 12-task suite, 5 repeats
python harness.py --model qwen3.6:35b-a3b-q8_0 --tier all --repeats 5

# throughput vs context occupancy
python sweep.py --model qwen3.6:35b-a3b-q8_0

# tie-breakers for models that clear the main suite
python harness.py --model qwen3.6:27b-q8_0 --tier hard --repeats 5

# comparison table across everything measured so far
python report.py all
```

Tiers: `screen`, `deep`, `hard`, `all` (screen+deep, the comparable 12),
`everything` (all 16).

`orchestration/` holds the scripts that ran this unattended overnight — a
download queue, a per-model campaign, a post-campaign chain that upgrades Ollama
mid-sequence, and `archive_model.py` for moving measured models to a second
volume. They are included as a worked example; they encode assumptions about one
machine.

## Methodology notes

These are the parts worth copying. Most were discovered by being wrong first.

**Pin `num_ctx`, or you are benchmarking Ollama's defaults.** Ollama loads each
model at its full advertised context. `qwen3-coder` defaulted to `-c 262144`,
which allocates a **24 GB** f16 KV cache (~96 MB per 1K tokens), pushed an 18 GB
model to 46 GB, and spilled onto the CPU: **28 tok/s**. At `num_ctx=65536` the
same model does **136 tok/s** — 4.8×. A 24B model at its 393K default managed
3.34 tok/s and 45.7 tok/s pinned, a 13× difference. Any cross-model comparison
without a pinned context is measuring the defaults.

**In-loop prefill throughput is unmeasurable.** Inside an agent loop nearly
every turn is a KV-cache hit, so Ollama reports a handful of tokens against a
near-zero duration. An early version of this harness reported 30,860 tok/s.
Prefill numbers must come from controlled, uncached prompts (`sweep.py`).

**Two repeats is noise.** At 2 repeats three models all scored 20–22/24 and the
ranking reshuffled between runs. At 5 repeats (60 runs) the picture was stable
and one model's weakness resolved from "1 of 2" to a clean **0 of 5**. Leave
each model at its *own* default temperature — that is how people run them — and
buy the sample size instead.

**Retry 5xx, and count it.** Ollama returns HTTP 500 when its tool-call parser
raises on malformed model output (`qwen3coder.go`: *"XML syntax error … element
`<function>` closed by `</parameter>`"*). One model lost **12 of 60 runs** to
this before the harness retried, which scored a runtime bug as a capability
failure. Retry it, but record the fault — a model that provokes it every fifth
turn is genuinely harder to operate.

**Nudge text-form tool calls instead of scoring them.** Some templates leak a
tool call as plain text (`<function=read_file>…</tool_call>`) that the runtime
drops. Treating "no structured call" as "final answer" ends the task at turn 1.
Real frameworks nudge; so does this, while counting the leak.

**Set `additionalProperties: false`.** Without it, jsonschema accepts invented
parameters and the tool function then raises `TypeError`, misreporting a model's
hallucinated argument as an internal harness error.

**Separate misspellings from hallucinations.** Of one model's 90 phantom tool
calls, 77 were real tools with wrong capitalisation or spacing and only 13 were
fabrications. Collapsing those into one number is misleading.

**Paginate `read_file`.** An unbounded read of a large file floods the context
window and the run fails for reasons unrelated to reasoning.

**Check turn budgets before concluding anything about "goal drift".** Three
tasks looked like drift at a 10-turn budget and passed cleanly at 18. The model
simply explored for 12–15 turns before answering.

**Watch for runtime-gated and MLX-only tags.** `…-qat-int4` required the MLX
runtime (Apple Silicon) and could not load on CUDA; another model required a
newer Ollama than was installed and failed on *every* tag. The size column gives
no hint.

## Layout

```
harness.py          agent loop, metrics, scoring
tasks.py            16 tasks, fixtures, deterministic checks
tools.py            6 sandboxed tools + JSON schemas
sweep.py            prefill/decode vs context occupancy
report.py           comparison tables
archive_model.py    move models to another volume (dedup-safe)
fixture/            the seeded repository under test
orchestration/      unattended campaign scripts
```

`archive_model.py` is worth a note: Ollama deduplicates blobs, and in one store
38 of 103 digests were referenced by more than one manifest, with every model
registered in *two* manifest trees. Moving a model therefore means moving only
the digests no surviving manifest references. Skipping that check silently
corrupts the models you kept.

## License

MIT
