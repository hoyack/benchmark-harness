# Whole-system stress tools

Built to answer a hardware question, not a model question: **this machine
hard-powers-off under real AI workloads** (Kernel-Power 41, no bugcheck, no
WHEA, no minidump — nine times), and the goal was to reproduce that under
instrumentation.

They are published because the *negative* results are the interesting part:
a steady 449 W across both GPUs plus a saturated CPU, RAM and disk survives
indefinitely, while real workloads drawing **less average power** are what kill
the box. If you are chasing an unexplained power-off on a multi-GPU
workstation, the measurement approach here is reusable even though the numbers
are specific to one machine.

Power and clock tuning commands, with their measured cost, are in
**[gpu-tuning.md](gpu-tuning.md)**.

## Reference hardware

Every number in this directory came from this configuration:

| | |
|---|---|
| GPU | 2× RTX 3090 (24 GB each), **no NVLink**, PCIe (one card on Gen3 ×4) |
| CPU | i9-12900K, 16C/24T |
| RAM | 128 GB DDR4 at 2133 MT/s |
| PSU | Corsair 1200 W Gold, ~3 years old |
| OS | Windows 11, WSL2 (Ubuntu) + Docker Desktop |
| Caps during testing | `nvidia-smi -pl 225`, SM clock locked 1500 MHz |

## The tools

| file | what it loads |
|---|---|
| `gpu_burn.cu` | FP32 cuBLAS SGEMM, operands cycled across most of VRAM |
| `gpu_burn2.cu` | FP16 **tensor-core** GEMM; `steady`, `burst <hz>`, `mixed` modes |
| `host_load.py` | all cores + a target share of system RAM, continuously rewritten + multi-drive I/O |
| `cpu_disk_load.py` | simpler CPU + single-disk predecessor |
| `boil.sh` | **everything at once** — both GPUs, CPU, RAM, two disks |
| `saturate.sh` | two phases: GPUs alone, then GPUs + CPU + disk |
| `stress_ratchet.sh` | steps the GPU power cap upward to find a failure threshold |
| `dual_llm.sh` | two independent LLMs, one per GPU (real workload) |
| `condition2.sh` | video diffusion on one GPU + LLM on the other (real workload) |
| `wan_submit.py` | drives Wan 2.2 I2V jobs into a ComfyUI worker over its API |

### Build the GPU burners

Needs the CUDA toolkit and, on Windows, MSVC for `nvcc`'s host compiler:

```bash
nvcc -O3 -arch=sm_86 -o gpu_burn.exe  gpu_burn.cu  -lcublas
nvcc -O3 -arch=sm_86 -o gpu_burn2.exe gpu_burn2.cu -lcublas
```

Change `-arch` to match your cards (`sm_86` Ampere, `sm_89` Ada, `sm_90`
Hopper). On Windows, run from a shell where `vcvars64.bat` has been sourced, or
nvcc fails with `Cannot find compiler 'cl.exe' in PATH`.

### Run the full boil

```bash
MINUTES=20 \
VRAM_MIB=19500 \        # per-GPU allocation; leave ~4 GB headroom
RAM_FRAC=0.70 \         # share of AVAILABLE ram (hard-capped at 0.75)
SCRATCH1=/mnt/f SCRATCH2=/mnt/d \   # two different physical disks
DIM=8192 \              # GEMM dimension
bash boil.sh 20
```

All of those are environment variables with defaults, so it runs unmodified on
other hardware. `boil.sh --report` prints progress, `--reset` starts over.

**Tune `VRAM_MIB` to your cards.** The burner allocates that much and declines
to exceed free VRAM minus a margin. Going too high is counter-productive on
Windows: WDDM silently pages the overflow to system RAM, and the card then
reads ~99% "busy" while drawing 117 W because it is stalled on PCIe instead of
computing. Leave real headroom.

**`RAM_FRAC` is capped at 0.75 of *available* memory on purpose.**
Oversubscribing drives the OS into swapping, which makes the machine
unresponsive and can force the very hard reset you are trying to characterise.

### Crash resumability

Each script flushes its state to disk *before* load starts. After a power loss,
re-running the same script detects that the run began before the current boot
and reports which phase was active, for how long, and the final telemetry
samples — then exits non-zero. That is the only way to get data out of a
failure that leaves no OS-side trace.

## What we measured

| test | GPU combined | CPU | RAM | result |
|---|---|---|---|---|
| FP32 steady, both GPUs + CPU + disk, 30 min | **449 W** peak, 436 W mean | 100% | — | **survived** |
| FP16 tensor, both GPUs + CPU + RAM + 2 disks, 20 min | **444 W** peak, 427 W mean | 100% | 82% | **survived** |
| Two independent LLMs, one per GPU | 450 W peak, **357 W mean** | low | — | survived ~10 min |
| Wan 2.2 diffusion + LLM | 448 W peak, **380 W mean** | 30% | low | survived ~10 min |

The synthetic tests draw **more average power** than the real workloads, and
survive. What differs is the shape:

- synthetic steady: largest step between consecutive samples **24 W**
- real dual-LLM: **122 W per 200 ms**
- real diffusion + LLM: **120 W per 200 ms**

*Sampling caveat:* the real-workload figures come from a true 5 Hz sampler. The
boil's CPU/RAM query blocks its loop, so that run effectively sampled at
~0.2 Hz (240 rows in 20 minutes) and its slew figure is not directly comparable.
A 5 Hz sampler is in any case far too slow to see the microsecond transients
that trip over-current protection — treat every slew number as a **lower
bound**. Only a scope with a current clamp measures the real thing.

## Conclusions

**Average watts is not the failure mechanism.** The machine tolerates a higher
steady draw than the bursty draw that kills it. The leading explanation is
current slew rate (di/dt) tripping the PSU's over-current protection — 3090s
transiently spike to roughly double their nominal TDP, and two spiking together
is the condition that matters.

**Power caps are a weak mitigation for this.** `nvidia-smi -pl` is *reactive*:
the GPU boosts, overshoots, then gets pulled back. Locking the maximum clock
(`nvidia-smi -lgc 0,<mhz>`) is *preventive* and suppresses spike amplitude more
directly. Measured cost of 225 W + 1500 MHz versus stock on an LLM workload was
only ~6%, because decode is memory-bandwidth-bound and the memory clock is
untouched.

**Windows hides the evidence.** Work running in WSL2 or Docker writes nothing to
the Windows System event log, so a crash under that load looks like a crash at
idle. One of these incidents was misdiagnosed as an idle failure for exactly
that reason, which sent the investigation down a wrong path for days. Do not
treat event-log silence as evidence of no load.

**Task Manager cannot see CUDA on this system.** Its GPU engine counters expose
`3d, copy, videodecode, videoencode, …` and **no `compute` type at all**; the
burner PIDs appeared in *zero* counter instances while drawing 448 W and
producing 43 TFLOP/s. Power draw via `nvidia-smi` is the only trustworthy
signal here, and GPU index order differs between `nvidia-smi` (PCI-ordered),
CUDA, and Task Manager — identify cards by **PCI bus ID**, never by index.

## If you are debugging the same symptom

1. Check PCIe power cable topology — each card wants its 8-pins on *separate*
   runs from the PSU, never daisy-chained. Costs nothing to verify and can trip
   a per-cable limit far below the PSU's rating.
2. Instrument the wall. A line-interactive UPS with AVR and input-voltage
   logging is both the fix and the only instrument that can confirm or kill an
   AC-sag theory.
3. Prefer an ATX 3.0/3.1 PSU sized well above steady draw. Those are rated to
   ride out ~200% transient excursions, which is precisely this failure mode,
   and the digital-telemetry models let you actually watch the rails.
4. Serialise GPU work before lowering caps. Single-card operation at full power
   was stable on this machine where two cards at a lower cap were not.
