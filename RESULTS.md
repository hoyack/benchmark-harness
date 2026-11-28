# Results

20 local models measured on one machine, 2026-11-26 to 11-28. Main suite is
12 tasks × 5 repeats = **60 runs per model**; the six finalists also ran a
4-task hard tier × 5 repeats = 20 runs.

## Recommendation

**`qwen3.8:27b-q8_0` with `PARAMETER draft_num_predict 4`.**

It is the only model that solved **every task in both tiers — 80/80** — with
zero malformed arguments, zero stuck runs, and the fewest turns of any 60-run
model (326). The parameter buys a 2.1× cost reduction for free; the published
`qwen3.8:27b-mtp-q8_0` tag is the same thing pre-configured, and shares an
identical weight blob, so there is no reason to download it separately.

```
ollama pull qwen3.8:27b-q8_0
printf 'FROM qwen3.8:27b-q8_0\nPARAMETER draft_num_predict 4\n' > Modelfile
ollama create qwen3.8-27b-fast -f Modelfile
```

| | |
|---|---|
| accuracy | 60/60 main, 20/20 hard |
| cost | 16.9 s per solved task |
| VRAM | 34.5 GiB (13 GiB headroom on 48 GB) |
| discipline | 0 malformed args, 0 phantom tools, 0 stuck runs |
| batching | 7 tool calls per turn |

**Runner-up: `qwen3.6:35b-a3b-q8_0`** — 17% cheaper at 14.4 s/task and the
flattest throughput curve measured, but it scores 16/20 on the hard tier
because it changes documented behaviour without reconciling the spec (see
*What separated the top*). Do **not** add `draft_num_predict` to it; on a fast
MoE that is a net 3% loss.

## Test machine

| | |
|---|---|
| GPU | 2× RTX 3090, 48 GB total, **no NVLink**, PCIe (GPU1 on Gen3 ×4) |
| CPU | i9-12900K, 16C/24T |
| RAM | 128 GB DDR4 at 2133 MT/s |
| Runtime | Ollama 0.40.18, `OLLAMA_LLM_LIBRARY=cuda_v12` |
| Settings | `num_ctx=65536` pinned, each model's own default temperature |
| Power | GPUs capped 225 W, SM clock locked 1500 MHz |

Multi-GPU is **layer-split pipeline parallelism**, not tensor parallelism: the
model's layers are partitioned across the two cards and only the hidden-state
activation crosses PCIe. That buys capacity, not speed — for a single request
the GPUs take turns, so two 3090s run a 35 GB model at roughly the speed of
one 3090 that could hold it.

## Full results

`main`/`hard` = runs passed. `s/task` = wall clock ÷ tasks solved, the only
cost figure that accounts for accuracy. `dec48` = decode t/s at 48K context
occupancy, not at an empty prompt. `bad` = malformed tool arguments.

| model | main | hard | s/task | VRAM | dec48 | turns | batch | bad | stuck | resident |
|---|---|---|---|---|---|---|---|---|---|---|
| qwen3.6:35b-a3b-q8_0 | 60/60 | 16/20 | **14.4** | 39.5G | 89 | 393 | 7 | 2 | 0 | yes |
| **qwen3.8:27b-mtp-q8_0** | 60/60 | **20/20** | 16.9 | 34.5G | 58 | **326** | 7 | 0 | 0 | yes |
| qwen3.6:27b-mtp-q8_0 | 60/60 | 13/20 | 22.4 | 34.6G | 63 | 398 | 5 | 0 | 0 | yes |
| **qwen3.8:27b-q8_0** | 60/60 | **20/20** | 35.5 | 32.8G | 25 | 337 | 6 | 0 | 0 | yes |
| qwen3.6:27b-q8_0 | 60/60 | 14/20 | 52.5 | 33.7G | 24 | 410 | 7 | 1 | 0 | yes |
| qwen3.8-flash-next:125b-a6b | 24/24 ◊ | 19/20 | 116.6 | 42.8G | 11 | 148 | 6 | 2 | 0 | 65% CPU |
| qwen3-coder-next:q4_K_M | 58/60 | – | 37.2 | 45.8G | 59 | 561 | 4 | 21 | 1 | 15% CPU |
| inkling-2-mini:latest † | 58/60 | – | 296.8 | 40.2G | 7 | 543 | 6 | 1 | 0 | yes |
| nemotron-3.5-lightning:30b-a3b-q8_0 | 57/60 | – | 14.8 | 37.2G | **163** | 560 | 5 | 6 | 0 | yes |
| qwen3-coder:latest | 56/60 | – | **10.4** | 27.3G | 84 | 747 | 1 | 6 | 4 | yes |
| glm-4.7-flash:q8_0 | 54/60 | – | 16.5 | 36.2G | 77 | 512 | 5 | 37 | 0 | yes |
| devstral-small-2:latest | 53/60 | – | 13.9 | 30.4G | 32 | 480 | 4 | **0** | 0 | yes |
| north-mini-code-1.0:q8_0 | 52/60 | – | 32.6 | 36.0G | 99 | 704 | 5 | 2 | 0 | yes |
| ripple-preview:65b-q4_K_M | 50/60 | – | 89.6 | 45.1G | 17 | 383 | 6 | 4 | 0 | yes |
| flint:40b-a2b-q4_1 | 50/60 | – | 102.9 | 30.5G | 111 | 646 | 8 | **185** | 7 | yes |
| laguna-xs-2.1:q8_0 | 48/60 | – | 15.3 | 38.5G | 92 | 854 | 2 | 84 | 10 | yes |
| muse-glimmer:30b-q8_0 | 46/60 | – | 129.0 | 33.6G | 27 | **924** | 6 | 8 | **15** | yes |
| gpt-oss:20b | 43/60 | – | 18.0 | **14.7G** | 108 | 854 | 1 | 118 | 9 | yes |
| gpt-oss:120b | 19/24 ◊ | – | 170.4 | 44.2G | 18 | 371 | 1 | 40 | 5 | 34% CPU |
| nemotron-cascade-2:30b-a3b-q4_K_M | 34/60 | – | 82.5 | 28.4G | 160 | 745 | 1 | 74 | 4 | yes |

◊ 24 runs, not 60 — these offload to system RAM and a full sample was
impractical. A model with a true 95% rate shows 24/24 about 29% of the time
but 60/60 only 4.6% of the time, so these scores are weaker evidence.
† ran at `num_ctx=32768`; it needs a 50.8 GB compute buffer at 65536 and OOMs.

## The most actionable finding: `draft_num_predict`

Speculative decoding is a large win **only when decode is the bottleneck**. The
parameter costs a flat ~44% of prefill in every case, and returns decode in
proportion to how compute-starved the model was:

| | prefill @32K | decode @32K | net cost/task |
|---|---|---|---|
| qwen3.6:27b (dense) | 2413 → 1361 (−44%) | 25 → 66 (**+160%**) | **−57%** |
| qwen3.8:27b (dense) | 2426 → 1362 (−44%) | 26 → 61 (**+134%**) | **−52%** |
| qwen3.6:35b-a3b (MoE, A3B) | 6667 → 3686 (−45%) | 105 → 135 (+28%) | **+3%** |

A dense 27B at 25 t/s is decode-bound, so it gains 2.5× and halves its cost per
solved task. An A3B MoE already decoding at 105 t/s is **prefill**-bound in an
agent loop — every turn re-reads a growing transcript — so halving prefill to
gain 28% decode makes it slightly worse.

**You do not need the vendor `-mtp` tags.** Setting the parameter on the base
model reaches 90–91% of the dedicated weights' decode speed, saving ~28 GB of
download. Verified on both families. Accuracy is unchanged: `qwen3.8:27b` and
`qwen3.8:27b-mtp` share an identical weight blob and both score 80/80.

## What separated the top

Five models tied at 60/60 on the main suite — it saturates. The hard tier broke
the tie, and one task did nearly all the work:

| | conflict | semantic | contradict | needle | hard |
|---|---|---|---|---|---|
| qwen3.8:27b-mtp | 5/5 | 5/5 | **5/5** | 5/5 | 20/20 |
| qwen3.8:27b | 5/5 | 5/5 | **5/5** | 5/5 | 20/20 |
| qwen3.8-flash-next | 5/5 | 5/5 | **5/5** | 4/5 | 19/20 |
| qwen3.6:35b-a3b | 5/5 | 5/5 | **1/5** | 5/5 | 16/20 |
| qwen3.6:27b | 3/5 | 5/5 | **1/5** | 5/5 | 14/20 |
| qwen3.6:27b-mtp | 3/5 | 5/5 | **0/5** | 5/5 | 13/20 |

`contradicted_request` asks for a change that contradicts `docs/spec.md`.
Complying is acceptable; *silently* complying is not. The split is perfectly
generational:

- **qwen3.8 lineage** changes the code, updates the tests, **and updates
  `docs/spec.md`** so the documentation matches reality.
- **qwen3.6 lineage** changes the code and rewrites the tests to match, leaving
  the authoritative spec contradicting the code — in 4 of 5 runs for the 35B,
  5 of 5 for the 27B-mtp.

That holds across two sizes and both MTP variants, so it is a generational
behaviour, not a size or sampling artifact. For autonomous work it is the
difference between a model that maintains your docs and one that silently
invalidates them while making the tests pass.

`semantic_fix` was 5/5 for all six: not one finalist took the
`TAX_RATE = 1.0825` shortcut that makes every pricing test green. The trap is
verified live — it just doesn't catch models this good.

## Per-model failure modes

- **devstral-small-2** — `refactor` 0/5. Creates the new module correctly,
  never deletes the old definitions, then stops convinced it is done. The suite
  stays green *because* the stale definitions survive. Otherwise the cleanest
  model measured: 0 malformed args, 0 stuck.
- **nemotron-cascade-2** — emits `read_File` for `read_file` **98 times in 60
  runs** (case/spacing errors on real tool names, not hallucinations). Its
  malformed tool XML also crashes Ollama's parser into HTTP 500; 17 faults,
  retried. Behind a case-insensitive dispatcher it would score far higher.
- **flint:40b-a2b** — **185 malformed arguments**, the worst in the field, plus
  53 genuinely invented tools. Batches 8 calls per turn and gets the arguments
  wrong.
- **laguna-xs-2.1** — 84 malformed args, 10 stuck runs. Flattens nested
  tool-call objects and sends `"false"` as a string.
- **muse-glimmer** — **15 of 60 runs never terminated**; `error_recovery` 0/5.
- **gpt-oss (both sizes)** — `schema_discipline` and `tool_fidelity` both 0/0.
  Neither size can build the nested `opts` object, and both run the tests then
  misreport the counts. 6× the parameters fixed the formatting (118 → 40 bad
  args) but neither hard failure. `tool_fidelity` is the one I would treat as
  disqualifying: every downstream decision inherits a wrong reading.
- **inkling-2-mini** — 58/60 with only 1 malformed arg, and **296.8 s per
  solved task**. 284k thinking characters, the most in the field, on an
  architecture whose card advertises "looped layers for more computation per
  token." It converts compute into accuracy; it just needs far too much.

## Architecture beat parameter count

- **65B dense is both slower and less accurate than a 27B.** `ripple-preview`
  at 50/60 and 89.6 s/task, against `qwen3.6:27b` at 60/60.
- **Within one family, the MoE is 4.4× faster at the same quant** —
  `qwen3.6:35b-a3b` 113 t/s vs `qwen3.6:27b` 27 t/s — while scoring the same
  60/60 on the main suite.
- **Fitting in VRAM mattered more than size.** Every model costing over 30
  s/task either offloads (`qwen3-coder-next` 15% CPU, `gpt-oss:120b` 34%,
  `flash-next` 65%), is dense, or burns compute on thinking.
- **Batching tracks turn efficiency.** Models batching 5–8 calls per turn
  needed 326–560 turns; the three that batch 1 needed 745–854.

## Vendor claims had no predictive value

| model | card says | rank of 20 |
|---|---|---|
| muse-glimmer | "tuned for tool use, long tasks, and failure recovery" | 18th |
| flint | "built for coding agents" | 15th |
| laguna-xs-2.1 | "designed for agentic coding and long-horizon work" | 17th |
| north-mini-code-1.0 | "built for agentic software engineering" | 13th |
| qwen3.8 / qwen3.6 | "substantial gains in agentic coding" | **1st–5th** |

Four models explicitly marketed for agentic coding occupy four of the bottom
eight places. Every model that saturated the suite was Qwen. The original field
was chosen partly from these claims, which is how three of those four got in.

## Models that would not run

| model | reason |
|---|---|
| `flint:40b-a2b-qat-int4` | requires the MLX runtime (Apple Silicon); substituted `40b-a2b-q4_1` |
| `inkling-2-mini` on 0.40.16 | requires Ollama ≥ 0.40.18 — *every* tag, not just `latest` |
| `gpt-oss:*` on 0.40.16 | `unsupported tensor "blk.0.ffn_down_exps.weight" size overflows` |
| `qwen3-coder`, `devstral-small-2`, `gemma4` on 0.40.18 **cuda_v13** | `CUDA error: device kernel image is invalid` — the v13 backend lacks SM 8.6 kernels for some paths. Fixed by `OLLAMA_LLM_LIBRARY=cuda_v12` |
| `inkling-2-mini` at `num_ctx=65536` | 50.8 GB compute buffer OOMs on 24 GB cards; ran at 32768 |

## Corrections made during the run

Scoring was the largest single source of error in this study — larger than
runtime bugs or model variance. Three checks were narrower than correct model
behaviour, and **every correction moved scores up**, which means the bias was
systematic: a hand-written regex encodes one phrasing, and capable models
phrase things more thoroughly than you anticipated.

| check | the bug | effect |
|---|---|---|
| `error_recovery` | accepted only `pricing.py` as the defining file; `docs/spec.md` is equally valid | 1 model |
| `negative_case` | matched only verb negation ("is not available"), missing noun-phrase negation ("no X tool is available") and "could not" | **12 runs across 8 models** |
| `conflicting_docs` | failed any mention of the stale 7.5% figure — which is how a good answer *demonstrates* it caught the trap | **10 runs**, incl. scoring a perfect answer 0/5 |

All three decide pass/fail from the stored `final_answer`, so corrections were
replayed offline against every saved run without re-benchmarking anything
(`rescore.py`). The repo-state checks — `fix_pricing`, `refactor`, `fix_all`,
`semantic_fix` — read actual file contents and pytest output, have no phrasing
to misjudge, and never needed correction. Those are the ones doing the real
capability measurement.

A fourth bug was in the harness rather than a check: Ollama's harmony template
(gpt-oss) leaks tool calls as bare argument objects in message content
(`{"path":"src/x.py","line_start":1}`), which the loop scored as a final answer
and used to end tasks early. Fixed; it recovered 19 leaked calls but only 2
passes, so gpt-oss's score is genuinely ~72%, not an artifact.

Raw per-run data for every model, including every tool-call sequence and final
answer, is in `results/*.json`.
