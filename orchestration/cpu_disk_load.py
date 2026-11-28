#!/usr/bin/env python3
"""All-core CPU load plus sustained disk I/O, for the stress ratchet.

Run alongside the GPU load so the whole system is loaded at once -- the crash
being investigated happened with both GPUs pegged AND an NVMe saturated by a
119GB download, so testing the GPUs alone would not reproduce it.

Disk writes are bounded and recycled so the volume cannot fill, and total
written bytes are reported so the wear cost is visible rather than hidden.
"""

import argparse
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path


def cpu_worker(stop_at):
    """Integer+float spin. Deliberately cache-friendly so it draws power
    rather than stalling on memory."""
    x = 1.000001
    acc = 0
    while time.time() < stop_at:
        for _ in range(200000):
            acc = (acc * 31 + 17) & 0xFFFFFFFF
            x = x * 1.0000001 + 0.0000001
    return acc, x


def disk_worker(stop_at, path, chunk_mb, file_gb):
    """Sequential write/read cycles against a bounded scratch file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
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
            # Read it straight back so the device sees mixed traffic.
            with open(target, "rb", buffering=0) as f:
                while f.read(chunk_mb * 1024 * 1024) and time.time() < stop_at:
                    pass
    except Exception as exc:
        print("disk worker stopped: %s" % exc, flush=True)
    finally:
        try:
            target.unlink()
        except OSError:
            pass
    return written


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=int, required=True)
    ap.add_argument("--cpu-workers", type=int, default=0,
                    help="0 = one per logical core")
    ap.add_argument("--disk-path", default=None,
                    help="scratch file path; omit to skip disk load")
    ap.add_argument("--disk-chunk-mb", type=int, default=64)
    ap.add_argument("--disk-file-gb", type=int, default=8)
    a = ap.parse_args()

    workers = a.cpu_workers or os.cpu_count() or 8
    stop_at = time.time() + a.seconds
    print("cpu load: %d workers for %ds" % (workers, a.seconds), flush=True)

    procs = []
    for _ in range(workers):
        p = mp.Process(target=cpu_worker, args=(stop_at,), daemon=True)
        p.start()
        procs.append(p)

    disk = None
    if a.disk_path:
        print("disk load: %s (%dGB file, %dMB chunks)"
              % (a.disk_path, a.disk_file_gb, a.disk_chunk_mb), flush=True)
        disk = mp.Process(
            target=disk_worker,
            args=(stop_at, a.disk_path, a.disk_chunk_mb, a.disk_file_gb),
            daemon=True,
        )
        disk.start()

    for p in procs:
        p.join(timeout=a.seconds + 60)
    if disk:
        disk.join(timeout=60)
        if disk.is_alive():
            disk.terminate()
    print("load generators finished", flush=True)
    return 0


if __name__ == "__main__":
    mp.freeze_support()
    sys.exit(main())
