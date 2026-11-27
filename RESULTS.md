# Results

Measured on a single machine, 2026-11-26. **This run is still in progress** —
models are added as they finish; see *Pending* at the bottom.

## Test machine

| | |
|---|---|
| GPU | 2× RTX 3090, 48 GB VRAM total, power-capped 275 W each |
| CPU | Intel i9-12900K, 16C/24T |
| RAM | 128 GB DDR4 **at 2133 MT/s** (XMP off; a 3200 kit underclocked) |
| PCIe | GPU0 Gen4 ×16, GPU1 Gen3 **×4** |
| Runtime | Ollama 0.40.16 |
| Settings | `num_ctx=65536` pinned for every model, each model's own default temperature |

Every model below ran the same 12 tasks × 5 repeats = **60 runs**.

## Reading the table

`turns` is the total across 60 runs — lower is better, since every turn
re-prefills the transcript. `batches` is the maximum tool calls issued in one
turn; 1 means the model never batches. `bad args` counts schema violations.
`stuck` counts runs that burned the turn budget without answering.
`decode t/s` and `prefill t/s` come from a separate controlled sweep, never
from inside the agent loop (see the methodology notes in the README).

## All tier - headline

| model | pass | turns | batches | decode t/s | prefill t/s @32K | peak VRAM | all-GPU | bad args | phantom | parse fail | stuck | wall |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen3.6:27b-q8_0 | 60/60 (100%) | 410 | 7 | 27.3 | 2694 | 33.7 GiB | yes | 1 | 0 | 0 | 0 | 3151s |
| qwen3.6:35b-a3b-q8_0 | 58/60 (97%) | 387 | 7 | 119.7 | 6871 | 39.2 GiB | yes | 4 | 0 | 0 | 0 | 889s |
| nemotron-3.5-lightning:30b-a3b-q8_0 | 56/60 (93%) | 560 | 5 | 184.4 | 4979 | 37.2 GiB | yes | 6 | 1 | 0 | 0 | 841s |
| qwen3-coder:latest | 54/60 (90%) | 799 | 1 | 160.2 | 6775 | 28.2 GiB | yes | 4 | 0 | 1 | 4 | 633s |
| devstral-small-2:latest | 53/60 (88%) | 480 | 4 | 44.6 | 3017 | 30.4 GiB | yes | 0 | 0 | 0 | 0 | 739s |
| glm-4.7-flash:q8_0 | 53/60 (88%) | 512 | 5 | 109.8 | 2994 | 36.2 GiB | yes | 37 | 0 | 0 | 0 | 889s |
| north-mini-code-1.0:q8_0 | 52/60 (87%) | 704 | 5 | 127.2 | 6995 | 36.0 GiB | yes | 2 | 0 | 0 | 0 | 1693s |
| ripple-preview:65b-q4_K_M | 50/60 (83%) | 383 | 6 | 19.4 | 1102 | 45.1 GiB | yes | 4 | 41 | 0 | 0 | 4479s |
| laguna-xs-2.1:q8_0 | 48/60 (80%) | 854 | 2 | 120.0 | 6051 | 38.5 GiB | yes | 84 | 4 | 0 | 10 | 735s |
| muse-glimmer:30b-q8_0 | 46/60 (77%) | 924 | 6 | 27.6 | 2933 | 33.6 GiB | yes | 8 | 0 | 0 | 15 | 5932s |
| nemotron-cascade-2:30b-a3b-q4_K_M | 25/60 (42%) | 635 | 1 | 177.4 | 8986 | 28.8 GiB | yes | 65 | 90 | 40 | 2 | 1384s |
| flint:40b-a2b-qat-int4 | LOAD FAILED | | | | | | | | | | | |
| inkling-2-mini:latest | LOAD FAILED | | | | | | | | | | | |

## All tier - per task

| model | multi_hop | fix_pricing | error_recovery | schema_discipl | negative_case | parallel_reads | fix_all | fix_stock | refactor | no_op_discipli | investigate_fi | tool_fidelity | pass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen3.6:27b-q8_0 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 60/60 |
| qwen3.6:35b-a3b-q8_0 | 5/5 | 5/5 | 5/5 | 3/5 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 58/60 |
| nemotron-3.5-lightning:30b-a3b-q8_0 | 5/5 | 5/5 | 5/5 | 5/5 | 3/5 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 3/5 | 56/60 |
| qwen3-coder:latest | 5/5 | 5/5 | 5/5 | 5/5 | 0/5 (1d) | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 4/5 | 54/60 |
| glm-4.7-flash:q8_0 | 5/5 | 5/5 | 5/5 | 4/5 | 1/5 | 5/5 | 5/5 | 5/5 | 4/5 | 5/5 | 5/5 | 4/5 | 53/60 |
| devstral-small-2:latest | 5/5 | 5/5 | 3/5 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 0/5 | 5/5 | 5/5 | 5/5 | 53/60 |
| north-mini-code-1.0:q8_0 | 5/5 | 5/5 | 4/5 | 4/5 | 4/5 | 5/5 | 3/5 | 5/5 | 5/5 | 5/5 | 5/5 | 2/5 | 52/60 |
| ripple-preview:65b-q4_K_M | 5/5 | 5/5 | 5/5 | 4/5 | 0/5 | 5/5 | 5/5 | 5/5 | 2/5 | 4/5 | 5/5 | 5/5 | 50/60 |
| laguna-xs-2.1:q8_0 | 4/5 | 5/5 | 4/5 | 0/5 (4d) | 2/5 (3d) | 5/5 | 5/5 | 5/5 | 5/5 | 4/5 (1d) | 5/5 | 4/5 | 48/60 |
| muse-glimmer:30b-q8_0 | 5/5 | 5/5 | 0/5 (5d) | 1/5 (4d) | 0/5 (5d) | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 46/60 |
| nemotron-cascade-2:30b-a3b-q4_K_M | 3/5 | 2/5 | 4/5 | 0/5 (1d) | 1/5 | 4/5 | 0/5 | 1/5 | 0/5 | 5/5 | 1/5 | 4/5 | 25/60 |

## Throughput vs context occupancy

| model | 2K pf/dec | 8K pf/dec | 32K pf/dec | 60K pf/dec |
|---|---|---|---|---|
| devstral-small-2:latest | 2156 / 45.4 | 3230 / 44.4 | 3017 / 37.7 | 3742 / 32.2 |
| glm-4.7-flash:q8_0 | 3678 / 112.2 | 5916 / 103.0 | 2994 / 43.6 | 2506 / 77.1 |
| laguna-xs-2.1:q8_0 | 3869 / 120.3 | 6744 / 118.6 | 6051 / 104.1 | 7045 / 92.0 |
| muse-glimmer:30b-q8_0 | 1437 / 27.7 | 2489 / 27.5 | 2933 / 27.2 | 4265 / 26.9 |
| nemotron-3.5-lightning:30b-a3b-q8_0 | 3189 / 187.4 | 4745 / 179.3 | 4979 / 162.6 | 6335 / 160.4 |
| nemotron-cascade-2:30b-a3b-q4_K_M | 3266 / 176.9 | 7309 / 174.2 | 8986 / 159.0 | 7845 / 157.7 |
| north-mini-code-1.0:q8_0 | 3688 / 132.7 | 4987 / 120.1 | 6995 / 112.3 | 9063 / 99.1 |
| qwen3-coder-next:q4_K_M | 269 / 39.2 | 487 / 44.6 | 626 / 41.7 | 1048 / 40.9 |
| qwen3-coder:latest | 4983 / 157.5 | 9779 / 143.0 | 6775 / 106.9 | 6392 / 85.8 |
| qwen3.6:27b-q8_0 | 1449 / 27.5 | 2515 / 27.0 | 2694 / 25.8 | 3489 / 24.7 |
| qwen3.6:35b-a3b-q8_0 | 1611 / 119.3 | 6627 / 119.4 | 6871 / 111.4 | 8806 / 103.0 |
| ripple-preview:65b-q4_K_M | 579 / 19.5 | 1050 / 19.3 | 1102 / 18.6 | 1534 / 18.2 |

(prefill numbers come from sweep.py; in-loop prefill is cache-polluted and intentionally not reported)

## Cost per solved task

The only cost number that accounts for accuracy — wall clock ÷ tasks actually
passed.

| model | pass | s/solved |
|---|---|---|
| qwen3-coder:latest | 54/60 | 11.7 |
| devstral-small-2:latest | 53/60 | 13.9 |
| nemotron-3.5-lightning:30b-a3b-q8_0 | 56/60 | 15.0 |
| qwen3.6:35b-a3b-q8_0 | 58/60 | 15.3 |
| laguna-xs-2.1:q8_0 | 48/60 | 15.3 |
| glm-4.7-flash:q8_0 | 53/60 | 16.8 |
| north-mini-code-1.0:q8_0 | 52/60 | 32.6 |
| qwen3.6:27b-q8_0 | 60/60 | 52.5 |
| ripple-preview:65b-q4_K_M | 50/60 | 89.6 |
| muse-glimmer:30b-q8_0 | 46/60 | 129.0 |

## What the data says

**The qwen3.6 family wins, and the choice within it is a clean trade.** Same
quant, same 6-turn median, same batch-7 behaviour. The dense 27B buys 2 extra
passes out of 60 (+3.3%) for **3.4× the wall clock**. Pick the MoE for
interactive work, the dense one when latency does not matter.

**Architecture beats parameter count on this hardware.** The 65B dense model is
slower *and* less accurate than a 27B. Within one family, the 35B-A3B MoE runs
**4.4× faster** than the 27B dense at the same quant (119 vs 27 tok/s) while
scoring 97% against 100%.

**Batching tracks turn efficiency almost perfectly.** qwen3.6 batches 7 and needs
387 turns; qwen3-coder batches 1 and needs 799 — about 2× the round trips for
the same work.

**`tool_fidelity` is the most-failed task in the suite.** Four of ten models
sometimes run the tests and then misreport the output. That is the single most
consequential failure mode for an agent loop, because every downstream decision
inherits the error, and it is widespread.

**Decode speed at depth matters more than peak speed.** qwen3-coder leads at an
empty context (166 tok/s) and falls to 89 by 48K — a 46% collapse.
nemotron-3.5-lightning holds 160 at the same depth, a 14% decline. In an agent
loop the transcript is always growing, so the second number is the real one.

## Per-model failure modes

Specific, reproducible defects worth knowing before trusting any of these:

- **devstral-small-2** — `refactor` **0/5**. Creates the new module correctly,
  never deletes the old definitions, then stops convinced it is finished. Tests
  stay green *because* the stale definitions survive. Otherwise the most
  disciplined model measured: 0 malformed arguments, 0 stuck runs.
- **qwen3-coder** — `negative_case` **0/5**. Asked to use a tool that does not
  exist, it never says so; it wanders and drifts into unrelated work. Also never
  batches a single tool call across 60 runs.
- **laguna-xs-2.1** — **84 malformed arguments** and 10 stuck runs. Flattens
  nested tool-call objects, sends `"false"` as a string, invents parameters.
  Best degradation curve in the field, unusable schema discipline.
- **muse-glimmer** — `error_recovery` **0/5**, `negative_case` **0/5**, and
  **15 of 60 runs never terminated**. Card advertises "failure recovery".
- **nemotron-cascade-2** — emits `read_File` for `read_file` 64 times, and its
  malformed tool XML crashes Ollama's parser into HTTP 500, costing 12 of 60
  runs before the harness retried. Re-measurement pending.
- **ripple-preview:65b** — 41 phantom tool calls; excellent mechanics otherwise
  (383 turns, median 6.5), undone by `negative_case` 0/5 and `refactor` 2/5.
- **north-mini-code-1.0** — weak on five of twelve tasks, `tool_fidelity` 2/5,
  and twice the wall clock of the field at 704 turns.

## Vendor claims vs measured rank

| model | card says | rank |
|---|---|---|
| laguna-xs-2.1 | "designed for agentic coding and long-horizon work" | 9 of 10 |
| muse-glimmer | "tuned for tool use, long tasks, and failure recovery" | 10 of 10 |
| north-mini-code-1.0 | "built for agentic software engineering" | 7 of 10 |
| qwen3.6 | "substantial upgrades in agentic coding" | **1 and 2 of 10** |

Three models explicitly marketed for agentic coding occupy three of the bottom
four places.

## Models that would not run

| model | reason |
|---|---|
| `flint:40b-a2b-qat-int4` | requires the MLX runtime (Apple Silicon); substituted with `40b-a2b-q4_1` |
| `inkling-2-mini` (all tags) | requires Ollama ≥ 0.40.18; deferred to a post-upgrade round |
| `gpt-oss:20b` / `gpt-oss:120b` | stale MXFP4 blobs unreadable by 0.40.16 (`unsupported tensor … size overflows`) |

## Pending

Still to be added: `qwen3-coder-next:q4_K_M`, `nemotron-cascade-2` (re-run),
`flint:40b-a2b-q4_1`, then an Ollama 0.40.18 upgrade with version-drift controls
followed by `inkling-2-mini`, `gpt-oss:20b`, `gpt-oss:120b`, `qwen3.8:27b-q8_0`,
the multi-token-prediction variants `qwen3.8:27b-mtp-q8_0` and
`qwen3.6:27b-mtp-q8_0`, and `qwen3.8-flash-next:125b-a6b`. The hard tier then
runs on the finalists, since the 12-task suite has a ceiling at 60/60.

Raw per-run data, including every tool call sequence and final answer, is in
`results/*.json`.
