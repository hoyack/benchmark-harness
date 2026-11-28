#!/usr/bin/env python3
"""Whole-host load generator: CPU, system RAM bandwidth, and multi-drive I/O.

Companion to gpu_burn2 for a genuine whole-system saturation test. Earlier
runs loaded the GPUs hard but left the CPU at ~30% and barely touched RAM or
disk, so they were not maximal.

  CPU   one spin worker per logical core, cache-resident so it draws power
        rather than stalling on memory
  RAM   allocates a target share of free memory and CONTINUOUSLY rewrites it,
        which generates real memory-controller traffic instead of merely
        reserving address space
  DISK  independent write/read cycles per target drive, bounded file sizes so
        no volume can fill

RAM sizing is deliberately conservative: oversubscribing drives Windows into
swapping, which makes the box unresponsive and can force the hard reset this
test is trying to characterise rather than cause. Default targets 55% of
*available* RAM and refuses to exceed 75%.
"""

import argparse
import ctypes
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path


def available_gb():
    """Free physical RAM in GiB (Windows)."""
    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    m = MEMORYSTATUSEX()
    m.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.ullAvailPhys / 2**30, m.ullTotalPhys / 2**30


def cpu_worker(stop_at):
    x = 1.000001
    acc = 0
    while time.time() < stop_at:
        for _ in range(200000):
            acc = (acc * 31 + 17) & 0xFFFFFFFF
            x = x * 1.0000001 + 0.0000001
    return acc


def ram_worker(stop_at, gb, chunk_mb=256):
    """Hold `gb` GiB and keep rewriting it, for sustained memory traffic."""
    nchunks = max(1, int(gb * 1024 / chunk_mb))
    blocks = []
    try:
        for i in range(nchunks):
            blocks.append(bytearray(chunk_mb * 1024 * 1024))
            # Touch every page so it is really committed, not just reserved.
            mv = memoryview(blocks[-1])
            for off in range(0, len(mv), 4096):
                mv[off] = 1
    except MemoryError:
        print("ram worker: stopped allocating at %d chunks (%.1f GiB)"
              % (len(blocks), len(blocks) * chunk_mb / 1024), flush=True)
    print("ram worker: holding %.1f GiB across %d chunks"
          % (len(blocks) * chunk_mb / 1024, len(blocks)), flush=True)
    pat = 0
    while time.time() < stop_at and blocks:
        pat = (pat + 1) & 0xFF
        for b in blocks:
            # Slice assignment is a bulk memset: pure write bandwidth.
            b[:] = bytes([pat]) * len(b)
            if time.time() >= stop_at:
                break
    return len(blocks)


def disk_worker(stop_at, path, chunk_mb, file_gb):
    target = Path(path)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        print("disk worker %s: cannot create parent: %s" % (path, exc), flush=True)
        return 0
    chunk = os.urandom(chunk_mb * 1024 * 1024)
    written = 0
    try:
        while time.time() < stop_at:
            with open(target, "wb", buffering=0) as f:
                n = 0
                while n < file_gb * 1024 and time.time() < stop_at:
                    f.write(chunk)
                    n += chunk_mb
                    written += chunk_mb
                f.flush()
                os.fsync(f.fileno())
            with open(target, "rb", buffering=0) as f:
                while f.read(chunk_mb * 1024 * 1024) and time.time() < stop_at:
                    pass
    except Exception as exc:
        print("disk worker %s stopped: %s" % (path, exc), flush=True)
    finally:
        try:
            target.unlink()
        except OSError:
            pass
    return written


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=int, required=True)
    ap.add_argument("--cpu-workers", type=int, default=0, help="0 = one per core")
    ap.add_argument("--ram-frac", type=float, default=0.55,
                    help="share of AVAILABLE ram to hold (hard-capped at 0.75)")
    ap.add_argument("--ram-gb", type=float, default=0, help="override --ram-frac")
    ap.add_argument("--disk", action="append", default=[],
                    help="scratch file path; repeat for multiple drives")
    ap.add_argument("--disk-chunk-mb", type=int, default=64)
    ap.add_argument("--disk-file-gb", type=int, default=8)
    a = ap.parse_args()

    avail, total = available_gb()
    if a.ram_gb > 0:
        ram = a.ram_gb
    else:
        ram = avail * min(a.ram_frac, 0.75)
    ram = max(0.0, min(ram, avail * 0.75))

    workers = a.cpu_workers or os.cpu_count() or 8
    stop_at = time.time() + a.seconds
    print("host load: %ds | cpu %d workers | ram %.1f GiB of %.1f avail (%.1f total)"
          " | disks %s" % (a.seconds, workers, ram, avail, total,
                           a.disk or ["none"]), flush=True)

    procs = []
    for _ in range(workers):
        p = mp.Process(target=cpu_worker, args=(stop_at,), daemon=True)
        p.start()
        procs.append(p)
    if ram >= 1:
        p = mp.Process(target=ram_worker, args=(stop_at, ram), daemon=True)
        p.start()
        procs.append(p)
    for d in a.disk:
        p = mp.Process(target=disk_worker,
                       args=(stop_at, d, a.disk_chunk_mb, a.disk_file_gb),
                       daemon=True)
        p.start()
        procs.append(p)

    for p in procs:
        p.join(timeout=a.seconds + 90)
    for p in procs:
        if p.is_alive():
            p.terminate()
    print("host load finished", flush=True)
    return 0


if __name__ == "__main__":
    mp.freeze_support()
    sys.exit(main())
