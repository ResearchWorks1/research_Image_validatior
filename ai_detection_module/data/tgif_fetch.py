"""Reproducible, storage-aware download of TGIF from its official imec share.

TGIF ships one .tar.gz per (folder, split), e.g. sd2-sp_training.tar.gz. Inside,
members are <split>/<category>/<file>. The category folder is part of the identity:
the same COCO image is reused for several object categories, so BASENAMES COLLIDE
across categories (5,710 mask basenames in training) while full paths are unique.
Never flatten paths.

Category folders are contiguous inside each tar (verified), so a subset of
categories can be streamed and the download stopped once they are complete;
nothing outside the requested categories is written to disk.

    python -m ai_detection_module.data.tgif_fetch --out data/tgif --split testing \
        --folder orig --categories elephant airplane "stop sign"
"""
from __future__ import annotations
import argparse
import json
import os
import re
import tarfile
import time

SHARE_TOKEN = "xEeAzrY7ES9KA8o"          # https://cloud.ilabt.imec.be/index.php/s/xEeAzrY7ES9KA8o
BASE = f"https://cloud.ilabt.imec.be/index.php/s/{SHARE_TOKEN}"
FOLDERS = ["orig", "masks", "sd2-sp", "ps-sp", "sd2-fr", "sdxl-fr"]
SPLITS = ["training", "validation", "testing"]
_SAFE = re.compile(r"^[A-Za-z0-9 _.\-]+$")


def _session():
    try:
        import truststore
        truststore.inject_into_ssl()          # TLS-intercepting networks: use the OS trust store
    except ImportError:
        pass
    import requests
    s = requests.Session()
    s.get(BASE, timeout=60).raise_for_status()
    return s


def _safe_parts(member_name: str):
    """'<split>/<category>/<file>' -> (split, category, file), rejecting anything else."""
    parts = member_name.split("/")
    if len(parts) != 3 or not all(_SAFE.match(p) for p in parts) or any(p in (".", "..") for p in parts):
        return None
    return parts


def coco_id_of(filename: str):
    """Leading digits of a TGIF file name (<cocoid>_orig_512.png, <cocoid>_mask_bbox..., ...) -> int or None."""
    m = re.match(r"^(\d+)_", filename)
    return int(m.group(1)) if m else None


def fetch(out_root: str, folder: str, split: str, categories=None, first_n_categories: int | None = None,
          progress: bool = True, photo_ids=None) -> dict:
    """Stream <folder>_<split>.tar.gz and write files of the selected categories to
    <out_root>/<folder>/<split>/<category>/<file>. Returns a log dict (also saved as
    <out_root>/_fetchlog/<folder>_<split>.json)."""
    if folder not in FOLDERS or split not in SPLITS:
        raise ValueError((folder, split))
    s = _session()
    url = f"{BASE}/download?path=/{folder}&files={folder}_{split}.tar.gz"
    r = s.get(url, stream=True, timeout=120)
    r.raise_for_status()
    r.raw.decode_content = True
    want = set(categories) if categories else None
    pid = {int(x) for x in photo_ids} if photo_ids is not None else None     # T1: keep only these COCO ids
    streamed = 0
    seen_order, done, saved, skipped_unsafe = [], set(), 0, 0
    current = None
    t0 = time.time()
    with tarfile.open(fileobj=r.raw, mode="r|gz") as tf:
        for m in tf:
            if not m.isfile():
                continue
            parts = _safe_parts(m.name)
            if parts is None:
                skipped_unsafe += 1
                continue
            sp, cat, fn = parts
            streamed += m.size
            if cat != current:                       # category boundary
                if current is not None:
                    done.add(current)
                if want is None and first_n_categories and len(seen_order) >= first_n_categories:
                    current = None                   # stop BEFORE entering the next category
                    break
                current = cat
                seen_order.append(cat)
            sel = (want is None and (not first_n_categories or len(seen_order) <= first_n_categories)) \
                or (want is not None and cat in want)
            if sel and pid is not None and coco_id_of(fn) not in pid:
                sel = False
            if sel:
                d = os.path.join(out_root, folder, sp, cat)
                os.makedirs(d, exist_ok=True)
                with open(os.path.join(d, fn), "wb") as g:
                    g.write(tf.extractfile(m).read())
                saved += 1
            if want is not None and want <= done:
                break
            if progress and saved and saved % 200 == 0:
                print(f"\r  {folder}_{split}: {saved} files, categories seen {len(seen_order)}", end="", flush=True)
    r.close()
    if current is not None and want is None:
        done.add(current)
    log = {"folder": folder, "split": split, "requested": sorted(want) if want else None,
           "first_n_categories": first_n_categories, "saved_files": saved,
           "categories_seen_in_order": seen_order, "completed": sorted(done & (want or set(seen_order))),
           "missing": sorted((want or set()) - set(seen_order)), "unsafe_member_names_skipped": skipped_unsafe,
           "seconds": round(time.time() - t0, 1), "photo_id_filter": len(pid) if pid is not None else None,
           "member_bytes_streamed": streamed,
           "member_MB_per_s": round(streamed / 1e6 / max(time.time() - t0, 1e-3), 2)}
    os.makedirs(os.path.join(out_root, "_fetchlog"), exist_ok=True)
    with open(os.path.join(out_root, "_fetchlog", f"{folder}_{split}.json"), "w") as g:
        json.dump(log, g, indent=1)
    if progress:
        print(f"\r  {folder}_{split}: saved {saved} files from {log['completed']} in {log['seconds']} s"
              + (f"; MISSING {log['missing']}" if log["missing"] else ""))
    return log


def categories_in(out_root: str, folder: str, split: str):
    d = os.path.join(out_root, folder, split)
    return sorted(os.listdir(d)) if os.path.isdir(d) else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/tgif")
    ap.add_argument("--split", required=True, choices=SPLITS)
    ap.add_argument("--folder", required=True, choices=FOLDERS)
    ap.add_argument("--categories", nargs="*")
    ap.add_argument("--first-n-categories", type=int)
    a = ap.parse_args()
    fetch(a.out, a.folder, a.split, a.categories, a.first_n_categories)


if __name__ == "__main__":
    main()
