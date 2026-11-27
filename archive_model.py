#!/usr/bin/env python3
"""Archive and restore Ollama models to a secondary volume.

Ollama deduplicates blobs: 38 of 103 digests in this store are referenced by
more than one manifest, and every model is registered in BOTH manifest trees
(registry.ollama.ai and ollama.com). So archiving a model means:

  1. collect every manifest file belonging to that model, in every tree
  2. collect the digests those manifests reference
  3. subtract every digest still referenced by some OTHER model
  4. move only the remainder, plus the manifest files themselves

Skipping step 3 would move shared layers out from under models that are
staying, silently corrupting them.
"""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

MODELS = Path(os.environ.get("OLLAMA_MODELS", r"F:\Ollama\models"))
ARCHIVE = Path(os.environ.get("OLLAMA_ARCHIVE", r"E:\ollama-models"))
TREES = ("manifests", "manifests-v2")


def manifest_files(model):
    """Every manifest file for 'name:tag', across both registry trees."""
    name, _, tag = model.partition(":")
    tag = tag or "latest"
    found = []
    for tree in TREES:
        root = MODELS / tree
        if not root.exists():
            continue
        for mp in root.rglob(tag):
            if mp.is_file() and mp.parent.name == name:
                found.append(mp)
    return found


def digests_of(mp):
    try:
        d = json.loads(mp.read_text())
    except Exception:
        return []
    out = []
    cfg = d.get("config") or {}
    if cfg.get("digest"):
        out.append(cfg["digest"])
    for layer in d.get("layers") or []:
        if layer.get("digest"):
            out.append(layer["digest"])
    return out


def all_manifests():
    for tree in TREES:
        root = MODELS / tree
        if root.exists():
            for mp in root.rglob("*"):
                if mp.is_file():
                    yield mp


def blob_path(digest):
    return MODELS / "blobs" / digest.replace(":", "-")


def plan(model):
    mine = manifest_files(model)
    if not mine:
        return None, "no manifest found for %r" % model
    mine_set = {m.resolve() for m in mine}
    my_digests = set()
    for m in mine:
        my_digests.update(digests_of(m))
    other_digests = set()
    for mp in all_manifests():
        if mp.resolve() in mine_set:
            continue
        other_digests.update(digests_of(mp))
    movable = sorted(my_digests - other_digests)
    shared = sorted(my_digests & other_digests)
    size = sum(blob_path(d).stat().st_size for d in movable if blob_path(d).exists())
    return {
        "model": model,
        "manifests": mine,
        "movable": movable,
        "shared_kept": shared,
        "bytes": size,
    }, None


def do_archive(model, dry_run):
    p, err = plan(model)
    if err:
        print("ERROR: %s" % err)
        return 1
    print("%s: %d blobs movable (%.1f GiB), %d shared layers left in place"
          % (model, len(p["movable"]), p["bytes"] / 2**30, len(p["shared_kept"])))
    if dry_run:
        for d in p["movable"]:
            f = blob_path(d)
            print("  would move %s (%.1f MiB)"
                  % (f.name, f.stat().st_size / 2**20 if f.exists() else 0))
        for m in p["manifests"]:
            print("  would move manifest %s" % m.relative_to(MODELS))
        return 0

    (ARCHIVE / "blobs").mkdir(parents=True, exist_ok=True)
    index = {"model": model, "blobs": [], "manifests": []}
    for d in p["movable"]:
        f = blob_path(d)
        if not f.exists():
            continue
        shutil.move(str(f), str(ARCHIVE / "blobs" / f.name))
        index["blobs"].append(f.name)
    for m in p["manifests"]:
        rel = m.relative_to(MODELS)
        dest = ARCHIVE / "manifests" / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(m), str(dest))
        index["manifests"].append(str(rel).replace("\\", "/"))

    idx_dir = ARCHIVE / "index"
    idx_dir.mkdir(parents=True, exist_ok=True)
    safe = model.replace(":", "_").replace("/", "_")
    (idx_dir / (safe + ".json")).write_text(json.dumps(index, indent=2))
    print("archived %s -> %s (%.1f GiB)" % (model, ARCHIVE, p["bytes"] / 2**30))
    return 0


def do_restore(model, dry_run):
    safe = model.replace(":", "_").replace("/", "_")
    idx = ARCHIVE / "index" / (safe + ".json")
    if not idx.exists():
        print("ERROR: no archive index for %r" % model)
        return 1
    index = json.loads(idx.read_text())
    print("%s: restoring %d blobs, %d manifests"
          % (model, len(index["blobs"]), len(index["manifests"])))
    if dry_run:
        return 0
    for name in index["blobs"]:
        src = ARCHIVE / "blobs" / name
        if src.exists():
            shutil.move(str(src), str(MODELS / "blobs" / name))
    for rel in index["manifests"]:
        src = ARCHIVE / "manifests" / Path(rel)
        dest = MODELS / Path(rel)
        if src.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dest))
    idx.unlink()
    print("restored %s" % model)
    return 0


def do_list():
    idx_dir = ARCHIVE / "index"
    if not idx_dir.exists():
        print("(nothing archived)")
        return 0
    total = 0
    for f in sorted(idx_dir.glob("*.json")):
        index = json.loads(f.read_text())
        size = sum((ARCHIVE / "blobs" / b).stat().st_size
                   for b in index["blobs"] if (ARCHIVE / "blobs" / b).exists())
        total += size
        print("  %-38s %6.1f GiB  %d blobs" % (index["model"], size / 2**30, len(index["blobs"])))
    print("  %-38s %6.1f GiB total" % ("", total / 2**30))
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["archive", "restore", "list", "plan"])
    ap.add_argument("model", nargs="?")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.action == "list":
        return do_list()
    if not a.model:
        print("ERROR: model required for %s" % a.action)
        return 2
    if a.action == "plan":
        return do_archive(a.model, dry_run=True)
    if a.action == "archive":
        return do_archive(a.model, dry_run=a.dry_run)
    return do_restore(a.model, dry_run=a.dry_run)


if __name__ == "__main__":
    sys.exit(main())
