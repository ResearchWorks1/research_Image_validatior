"""Source-photo grouping and leakage control for Phase 2 manifests.

group_id identifies the SOURCE PHOTO ("coco:<id>", "opensdi_megalith:<id>", ...).
Every derived image (all generators, mask types, variations, our non-AI edits)
carries the group_id of its source photo, and a group may occur in ONE split only.
"""
from __future__ import annotations
import hashlib
import json
import os
from collections import Counter, defaultdict

import numpy as np
from PIL import Image


def split_consistency(rows):
    """Groups appearing in more than one split (must be empty)."""
    by = defaultdict(set)
    for r in rows:
        by[r["group_id"]].add(r["split"])
    return {g: sorted(s) for g, s in by.items() if len(s) > 1}


def cross_dataset_overlap(rows, external: dict[str, set[str]]):
    """For each external set of group ids: overlap with our rows per split."""
    ours = defaultdict(set)
    for r in rows:
        ours[r["split"]].add(r["group_id"])
    return {name: {sp: len(ids & ext) for sp, ids in ours.items()} | {"external_size": len(ext)}
            for name, ext in external.items()}


def exclude_groups(rows, groups: set[str], splits=("training",)):
    """Drop rows whose group is in `groups` from the given splits; returns (kept, dropped_count)."""
    kept = [r for r in rows if not (r["split"] in splits and r["group_id"] in groups)]
    return kept, len(rows) - len(kept)


def pixel_md5(path):
    with Image.open(path) as im:
        return hashlib.md5(np.asarray(im.convert("RGB")).tobytes()).hexdigest()


def exact_duplicates(rows, base):
    """Exact pixel duplicates; flags cross-split / cross-class duplicates (leakage or label noise)."""
    by = defaultdict(list)
    for r in rows:
        r["pixel_md5"] = r.get("pixel_md5") or pixel_md5(os.path.join(base, r["image_path"]))
        by[r["pixel_md5"]].append(r)
    groups = [v for v in by.values() if len(v) > 1]
    return {"duplicate_sets": len(groups),
            "cross_split": sum(1 for v in groups if len({r["split"] for r in v}) > 1),
            "cross_class": sum(1 for v in groups if len({r["image_class"] for r in v}) > 1),
            "same_class_same_split": sum(1 for v in groups if len({r["split"] for r in v}) == 1
                                         and len({r["image_class"] for r in v}) == 1)}


def dedupe_authentic(rows):
    """The same original appears under several object categories (identical full-size
    file). Keep one authentic row per (split, pixel_md5)."""
    seen, out, dropped = set(), [], 0
    for r in rows:
        if r["image_class"] == "A":
            k = (r["split"], r["pixel_md5"])
            if k in seen:
                dropped += 1; continue
            seen.add(k)
        out.append(r)
    return out, dropped


def matched_authentic(rows):
    """The size/format-matched authentic set: exactly the originals the P edits were made
    from (same pixel size as each edit). Returns the set of image_paths."""
    return {r["orig_path"] for r in rows if r["image_class"] == "P" and r.get("orig_path")}


def summarize(rows):
    c = Counter((r["split"], r["image_class"], r.get("method")) for r in rows)
    return {f"{s}|{k}|{m}": n for (s, k, m), n in sorted(c.items())}


def write_manifest(rows, path_jsonl):
    os.makedirs(os.path.dirname(path_jsonl), exist_ok=True)
    with open(path_jsonl, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n")
    try:
        import csv
        keys = sorted({k for r in rows for k in r})
        with open(path_jsonl.replace(".jsonl", ".csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    except Exception:
        pass


def read_manifest(path_jsonl):
    with open(path_jsonl, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]
