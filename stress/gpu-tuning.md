# GPU power and clock tuning

Commands for capping GPU power and clocks, what each one actually does, and the
measured cost on the reference hardware (2× RTX 3090, i9-12900K, 1200 W PSU).

Relevant if you are chasing transient-related instability on a multi-GPU
workstation, or just want to trade a little throughput for a lot of headroom.

## The two levers are not equivalent

**Power limit (`-pl`) is reactive.** The GPU boosts freely, overshoots its
budget, and the power controller then pulls it back. Average draw falls, but the
*spike* that precedes each correction is still there. This is the lever everyone
reaches for and it is the weaker one for transient problems.

**Clock lock (`-lgc`) is preventive.** The boost ramp never happens, so spike
amplitude is suppressed directly rather than corrected after the fact.

They stack, and on the reference machine the combination cost far less
throughput than expected.

## Commands

All of these need **Administrator** (Windows) or **root** (Linux). They do not
persist across a reboot. Nothing here is an overclock — these are
driver-enforced *limits*, so no setting below can make a card unstable or
produce wrong results.

```bash
# Inspect current state and the permitted range
nvidia-smi --query-gpu=index,pci.bus_id,power.limit,power.default_limit,\
power.min_limit,power.max_limit,clocks.max.sm --format=csv

# Persistence mode: keeps the driver resident so limits are not reset
# when the last process using a card exits
nvidia-smi -pm 1

# Power limit, per card, in watts
nvidia-smi -i 0 -pl 225
nvidia-smi -i 1 -pl 225

# Lock the MAXIMUM SM clock (MHz). The 0 is the floor; leave it at 0.
nvidia-smi -i 0 -lgc 0,1500
nvidia-smi -i 1 -lgc 0,1500

# --- undo ---
nvidia-smi -i 0 -rgc            # release the clock lock
nvidia-smi -i 1 -rgc
nvidia-smi -i 0 -pl 350         # back to each card's own default_limit
nvidia-smi -i 1 -pl 420         # (query it first - cards differ, even same model)
```

Two things that bite:

- **Identify cards by PCI bus ID, not index.** `nvidia-smi` orders by PCI bus,
  CUDA uses its own order, and Task Manager uses Windows adapter order. On the
  reference machine CUDA device 0 is `nvidia-smi` index 1. Verify with
  `--query-gpu=index,pci.bus_id`.
- **Two cards of the same model can have different default limits.** The pair
  here defaults to 350 W and 420 W. Read `power.default_limit` before you
  "restore" anything.

## Making it persist

Limits reset on reboot. On Windows, a SYSTEM-level scheduled task at startup:

```powershell
# gpu-power-limit.ps1
$smi = "C:\Windows\System32\nvidia-smi.exe"
& $smi -pm 1
& $smi -i 0 -pl 225
& $smi -i 1 -pl 225
& $smi -i 0 -lgc 0,1500
& $smi -i 1 -lgc 0,1500
```

```powershell
# Register it (elevated)
$a = New-ScheduledTaskAction -Execute "powershell.exe" `
     -Argument "-NoProfile -ExecutionPolicy Bypass -File C:\path\gpu-power-limit.ps1"
$t = New-ScheduledTaskTrigger -AtStartup
$p = New-ScheduledTaskPrincipal -UserId "SYSTEM" -RunLevel Highest
Register-ScheduledTask -TaskName "GPU-PowerLimit-Startup" -Action $a -Trigger $t -Principal $p
```

**Verify the task exists afterwards.** On the reference machine a task was
believed to be doing this for months and in fact had never been created — the
script and its documentation were both on disk, so the caps *looked* managed
while actually being applied by hand, inconsistently. That invalidated a
long stretch of crash data:

```powershell
Get-ScheduledTask -TaskName "GPU-PowerLimit-Startup"
nvidia-smi --query-gpu=index,power.limit --format=csv    # after a reboot
```

Linux equivalent is a systemd unit with `Type=oneshot` and
`ExecStart=/usr/bin/nvidia-smi -pl 225`, wanted by `multi-user.target`.

Caps set on a Windows host **propagate automatically** into WSL2 and Docker
containers using `--gpus all` — they are enforced at the driver level, so no
configuration is needed inside the guest. Note that `nvidia-smi` *inside* WSL2
can read limits but **cannot set them** (`Insufficient Permissions`), so tuning
has to happen on the host.

## Measured cost on the reference hardware

LLM inference, `qwen3.6:35b-a3b-q8_0`, stock (275 W / unlocked clocks) versus
225 W + 1500 MHz lock:

| | 275 W stock | 225 W + 1500 MHz | cost |
|---|---|---|---|
| decode @2K ctx | 119.3 t/s | 110.5 t/s | −7.4% |
| decode @48K ctx | 103.0 t/s | 96.7 t/s | **−6.1%** |
| prefill @48K ctx | 8806 t/s | 8432 t/s | −4.2% |

**~6% for an 18% power reduction.** Cheap, because LLM decode is
memory-bandwidth-bound and `-lgc` does not touch the memory clock (9751 MHz
throughout). A compute-bound workload pays more: `qwen3-coder` lost 13.6%
(160 → 138 t/s) because it was running at higher clocks to begin with.

Accuracy is unaffected — across 20 models and 60 runs each, capping changed
pass rates by at most one run in sixty, which is inside the measured noise.

## What the cap does under saturation

Under a synthetic cuBLAS load both cards peg at the cap and the clock collapses
well below the lock:

| workload | per-card draw | SM clock | note |
|---|---|---|---|
| FP32 SGEMM, small working set | 224 W | ~975 MHz | power-limited, `sw_power_cap=Active` |
| FP32 SGEMM, ~20 GB VRAM cycled | 224 W | ~1350 MHz | memory waits free up power budget |
| FP16 tensor, ~20 GB VRAM | 220 W | **1500 MHz** | at the lock, not power-limited |

So the binding constraint shifts with the workload. No synthetic test exceeded
the cap, which is the point: **a power cap bounds average draw, and the
remaining risk is in the transients it does not bound.** See
[README.md](README.md) for why that distinction mattered here.

## Choosing a value

There is no universal number; it depends on your PSU's transient response, your
cable topology, and how many cards spike together. On the reference machine:

- Single card at 275 W: stable.
- Two cards at 275 W with a loaded CPU: hard power-off.
- Two cards at 225 W + 1500 MHz: survived every test run (but see the README —
  the original fault was not reproduced, so this is "no failures observed",
  not "proven safe").

Start near your cards' default, halve the gap to `power.min_limit` whenever you
see an unexplained power-off, and lock clocks before cutting power deeply —
it costs less performance for the same reduction in spike amplitude.
