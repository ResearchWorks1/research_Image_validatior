"""Persistent backups for Colab runs: storage checks, report snapshots, dataset archives, checkpoints.

Why: on Colab, only Google Drive survives a runtime reset. Writing to /content/drive/... when Drive is NOT
mounted silently creates an ordinary VM folder, so outputs look saved but are lost. `storage_status`
detects this. Bulky derived data (non-AI edits, LaMa edits, the OpenSDI sample) lived only on the VM
disk, so a reset left `progress.jsonl` saying "done" while the images were gone. `archive_dir` +
`restore_archive` close that gap.

Every backup is append-only: nothing existing on Drive is overwritten or deleted, except that
`backup_checkpoint` deletes checkpoint copies that *it* created, beyond `keep`.
"""
from __future__ import annotations
import hashlib
import json
import os
import shutil
import tarfile
import time

from .progress import atomic_write_json


def sha256_file(path, block=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(block), b""):
            h.update(b)
    return h.hexdigest()


def storage_status(target_dir, mount_point="/content/drive", in_colab=None):
    """Return {persistent, kind, reason} for target_dir. Persistent means: on a mounted Google Drive,
    or (outside Colab) an ordinary local disk that survives the process."""
    if in_colab is None:
        in_colab = os.path.isdir("/content")
    target = os.path.abspath(target_dir)
    if not in_colab:
        return {"persistent": True, "kind": "local disk", "reason": "not running on Colab"}
    on_drive_path = target.startswith(os.path.abspath(mount_point) + os.sep)
    mounted = os.path.ismount(mount_point) and os.path.isdir(os.path.join(mount_point, "MyDrive"))
    if on_drive_path and mounted:
        return {"persistent": True, "kind": "Google Drive", "reason": f"{mount_point} is mounted"}
    if on_drive_path:
        return {"persistent": False, "kind": "VM disk (Drive NOT mounted)",
                "reason": f"{mount_point} is not a mount point; files there are lost when the runtime resets"}
    return {"persistent": False, "kind": "VM disk", "reason": "path is outside Google Drive"}


def describe(path):
    """(n_files, bytes) of a file or directory tree; (0, 0) if missing."""
    if os.path.isfile(path):
        return 1, os.path.getsize(path)
    n = b = 0
    for a, _, fs in os.walk(path):
        for f in fs:
            n += 1
            b += os.path.getsize(os.path.join(a, f))
    return n, b


def snapshot(src_dir, dst_root, label, exts=(".json", ".jsonl", ".txt", ".md")):
    """Copy the small text outputs of src_dir into dst_root/<label>_<timestamp>/ with a SHA-256 manifest,
    so a later run that rewrites src_dir never loses the earlier version. Skipped (returns None) when the
    content is identical to the newest existing snapshot with the same label."""
    if not os.path.isdir(src_dir):
        return None
    files = {}
    for a, _, fs in os.walk(src_dir):
        for f in sorted(fs):
            if f.endswith(exts) and not f.endswith(".tmp"):
                p = os.path.join(a, f)
                files[os.path.relpath(p, src_dir).replace(os.sep, "/")] = sha256_file(p)
    if not files:
        return None
    os.makedirs(dst_root, exist_ok=True)
    prev = sorted(d for d in os.listdir(dst_root) if d.startswith(label + "_"))
    if prev:
        mp = os.path.join(dst_root, prev[-1], "SHA256SUMS.json")
        if os.path.exists(mp) and json.load(open(mp)).get("files") == files:
            return None
    out = os.path.join(dst_root, f"{label}_{time.strftime('%Y%m%d-%H%M%S')}")
    for rel in files:
        d = os.path.join(out, rel)
        os.makedirs(os.path.dirname(d), exist_ok=True)
        shutil.copy2(os.path.join(src_dir, rel), d)
    atomic_write_json(os.path.join(out, "SHA256SUMS.json"),
                      {"source": src_dir, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "files": files})
    return out


def _tree_index(src_dir):
    idx = {}
    for a, _, fs in os.walk(src_dir):
        for f in sorted(fs):
            p = os.path.join(a, f)
            idx[os.path.relpath(p, src_dir).replace(os.sep, "/")] = os.path.getsize(p)
    return dict(sorted(idx.items()))


def archive_dir(src_dir, dst_dir, name):
    """Write src_dir as dst_dir/<name>.tar (uncompressed: PNG/JPEG do not compress further) plus
    <name>.manifest.json with per-file SHA-256. Streams file by file (bounded memory). If an archive with the
    same file list and sizes already exists, nothing is written. Returns the manifest dict."""
    os.makedirs(dst_dir, exist_ok=True)
    tar_p = os.path.join(dst_dir, name + ".tar")
    man_p = os.path.join(dst_dir, name + ".manifest.json")
    idx = _tree_index(src_dir) if os.path.isdir(src_dir) else {}
    if not idx:
        return {"name": name, "files": 0, "skipped": "source empty or missing", "source": src_dir}
    if os.path.exists(tar_p) and os.path.exists(man_p):
        old = json.load(open(man_p))
        if {k: v["bytes"] for k, v in old["files"].items()} == idx:
            return {**old, "skipped": "unchanged"}
    files = {}
    tmp = tar_p + ".tmp"
    with tarfile.open(tmp, "w") as t:
        for rel in idx:
            p = os.path.join(src_dir, rel)
            files[rel] = {"bytes": idx[rel], "sha256": sha256_file(p)}
            t.add(p, arcname=rel, recursive=False)
    if os.path.exists(tar_p):            # keep the previous archive rather than overwrite it
        stamp = time.strftime("%Y%m%d-%H%M%S")
        os.replace(tar_p, os.path.join(dst_dir, f"{name}.{stamp}.tar"))
        if os.path.exists(man_p):
            os.replace(man_p, os.path.join(dst_dir, f"{name}.{stamp}.manifest.json"))
    os.replace(tmp, tar_p)
    man = {"name": name, "source": src_dir, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
           "n_files": len(files), "bytes": sum(v["bytes"] for v in files.values()),
           "tar_sha256": sha256_file(tar_p), "files": files}
    atomic_write_json(man_p, man)
    return man


def verify_archive(dst_dir, name):
    """Re-read the archive from storage and check every member's SHA-256 against the manifest."""
    tar_p = os.path.join(dst_dir, name + ".tar")
    man = json.load(open(os.path.join(dst_dir, name + ".manifest.json")))
    seen, bad = set(), []
    with tarfile.open(tar_p, "r") as t:
        for m in t:
            if not m.isfile():
                continue
            h = hashlib.sha256()
            f = t.extractfile(m)
            for b in iter(lambda: f.read(1 << 20), b""):
                h.update(b)
            seen.add(m.name)
            if man["files"].get(m.name, {}).get("sha256") != h.hexdigest():
                bad.append(m.name)
    missing = sorted(set(man["files"]) - seen)
    return {"name": name, "ok": not bad and not missing, "checked": len(seen), "bad": bad[:20], "missing": missing[:20]}


def restore_archive(dst_dir, name, target_dir, only_if_missing=True):
    """Extract <name>.tar into target_dir (safe paths only). With only_if_missing, files already present
    with the right size are left alone. Returns the number of files written."""
    tar_p = os.path.join(dst_dir, name + ".tar")
    if not os.path.exists(tar_p):
        return 0
    base = os.path.abspath(target_dir)
    n = 0
    with tarfile.open(tar_p, "r") as t:
        for m in t:
            if not m.isfile():
                continue
            out = os.path.abspath(os.path.join(base, m.name))
            if not out.startswith(base + os.sep):
                raise ValueError(f"unsafe path in archive: {m.name}")
            if only_if_missing and os.path.exists(out) and os.path.getsize(out) == m.size:
                continue
            os.makedirs(os.path.dirname(out), exist_ok=True)
            with t.extractfile(m) as src, open(out + ".tmp", "wb") as dst:
                shutil.copyfileobj(src, dst)
            os.replace(out + ".tmp", out)
            n += 1
    return n


def backup_checkpoint(path, dst_dir, keep=3, tag=None):
    """Copy a training checkpoint to persistent storage with its SHA-256 and keep the newest `keep`
    copies made by this function (others it made are removed). Files it did not create are never touched."""
    os.makedirs(dst_dir, exist_ok=True)
    base = os.path.basename(path)
    name = f"{tag or time.strftime('%Y%m%d-%H%M%S')}__{base}"
    out = os.path.join(dst_dir, name)
    shutil.copyfile(path, out + ".tmp")
    digest = sha256_file(out + ".tmp")
    if digest != sha256_file(path):
        os.remove(out + ".tmp")
        raise IOError(f"checkpoint copy differs from source: {path}")
    os.replace(out + ".tmp", out)
    log_p = os.path.join(dst_dir, "checkpoints.jsonl")
    with open(log_p, "a", encoding="utf-8") as f:
        f.write(json.dumps({"file": name, "source": path, "sha256": digest, "bytes": os.path.getsize(out),
                            "time": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")
        f.flush(); os.fsync(f.fileno())
    mine = [json.loads(l)["file"] for l in open(log_p, encoding="utf-8") if l.strip()]
    mine = [m for m in mine if m.endswith("__" + base) and os.path.exists(os.path.join(dst_dir, m))]
    for old in mine[:-keep] if keep else []:
        os.remove(os.path.join(dst_dir, old))
    return {"file": out, "sha256": digest}
