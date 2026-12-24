"""Resumable progress tracking and atomic per-unit outputs.

A *unit* is the smallest restartable piece of work, e.g. ("pair", "training", "cat") or
("opensdi_scan", "train", "data/sd15-00012-of-00070.parquet"). For each finished unit:
  * its rows are written to <work>/parts/<stage>/<safe unit name>.jsonl atomically
    (tmp file + os.replace), then
  * one line is appended to <work>/progress.jsonl (flush + fsync).
On restart, units listed in progress.jsonl whose part file exists are skipped. Keep <work>
on Google Drive so progress survives a Colab VM reset; keep bulky raw data on the VM disk.
"""
from __future__ import annotations
import json
import os
import re
import time


def _safe(s):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", s)[:180]


def atomic_write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, default=_default) + "\n")
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, default=_default); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def _default(o):
    if hasattr(o, "item"):
        return o.item()
    if hasattr(o, "tolist"):
        return o.tolist()
    return str(o)


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


class Progress:
    def __init__(self, work_dir):
        self.work = work_dir
        os.makedirs(work_dir, exist_ok=True)
        self.log = os.path.join(work_dir, "progress.jsonl")
        self._done = {}
        for r in read_jsonl(self.log):
            if r.get("forget"):
                self._done.pop(tuple(r["unit"]), None)
            else:
                self._done[tuple(r["unit"])] = r

    def part_path(self, stage, unit, kind="rows"):
        return os.path.join(self.work, "parts", stage, kind, _safe("__".join(map(str, unit))) + ".jsonl")

    def done(self, stage, unit):
        key = (stage, *map(str, unit))
        rec = self._done.get(key)
        return bool(rec) and all(os.path.exists(self.resolve(p)) for p in rec.get("files", []))

    def resolve(self, p):
        """Part paths are stored relative to the work dir (v6). Older absolute paths (e.g. run 1's
        /content/phase2_work/parts/...) are re-rooted at this work dir, so a restored or moved work dir resumes."""
        p = p.replace("\\", "/")
        if "/parts/" in p and os.path.isabs(p):
            p = "parts/" + p.split("/parts/", 1)[1]
        return p if os.path.isabs(p) else os.path.join(self.work, p)

    def complete(self, stage, unit, outputs: dict, info=None):
        """outputs: {kind: rows}. Writes each part atomically, then logs the unit as done."""
        files = []
        for kind, rows in outputs.items():
            p = self.part_path(stage, unit, kind)
            atomic_write_jsonl(p, rows); files.append(os.path.relpath(p, self.work).replace(os.sep, "/"))
        rec = {"unit": [stage, *map(str, unit)], "files": files, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
               "info": info or {}}
        with open(self.log, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, default=_default) + "\n"); f.flush(); os.fsync(f.fileno())
        self._done[tuple(rec["unit"])] = rec

    def forget(self, stage, unit, reason):
        """Mark a finished unit as not done (append-only: the original record and part files stay on disk
        until the unit is recomputed). Used when a unit's bulky VM-side outputs were lost and no backup exists."""
        key = (stage, *map(str, unit))
        if key not in self._done:
            return False
        rec = {"unit": list(key), "forget": True, "reason": reason, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        with open(self.log, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n"); f.flush(); os.fsync(f.fileno())
        self._done.pop(key)
        return True

    def gather(self, stage, kind="rows"):
        d = os.path.join(self.work, "parts", stage, kind)
        rows = []
        if os.path.isdir(d):
            for fn in sorted(os.listdir(d)):
                if fn.endswith(".jsonl"):
                    rows += read_jsonl(os.path.join(d, fn))
        return rows

    def gather_done(self, stage, kind="rows"):
        """Like gather(), but only from units that are currently done (a forgotten unit's stale part file is ignored)."""
        rows = []
        for key, rec in sorted(self._done.items()):
            if key[0] != stage or not self.done(stage, key[1:]):
                continue
            for f in rec.get("files", []):
                if f"/{kind}/" in f.replace("\\", "/"):
                    rows += read_jsonl(self.resolve(f))
        return rows

    def info(self, stage):
        return [r for k, r in self._done.items() if k[0] == stage]
