"""OpenSDI (HF nebula/OpenSDI_train, nebula/OpenSDI_test): bounded-memory scan, analysis, sample.

Memory: one Parquet row group (~100 rows, ~10-20 MB) at a time; image headers are parsed
(format, size) without decoding pixels. Each shard is one resumable unit (progress.py).
Key layout (verified): <entire|partial>/<generator>/<fake|real>/<number>.<ext>
"""
from __future__ import annotations
import io
import os
import re
from collections import Counter, defaultdict

import numpy as np
from PIL import Image

REPOS = {"train": "nebula/OpenSDI_train", "test": "nebula/OpenSDI_test"}


def _fs():
    try:
        import truststore; truststore.inject_into_ssl()
    except ImportError:
        pass
    from huggingface_hub import HfFileSystem
    return HfFileSystem()


def shard_files(repo):
    from huggingface_hub import HfApi
    return sorted(s.rfilename for s in HfApi().dataset_info(repo).siblings if s.rfilename.endswith(".parquet"))


def parse_key(key):
    """Structured keys: <entire|partial>/<generator>/<fake|real>/<num>.<ext>.
    The Colab run (2026-11-20) found 4,000 *flat* keys in OpenSDI_test sd15 shards (e.g. '4085469.png',
    label 1 = PNG; '000002033.jpg', label 0 = JPEG). They carry no type/class path and are reported as
    type 'unstructured' (class from the label column only), never parsed as an 'entire'/'partial' row."""
    p = key.split("/")
    num = re.search(r"(\d+)", p[-1])
    base = {"num": int(num.group(1)) if num else None, "ext": p[-1].rsplit(".", 1)[-1].lower()}
    if len(p) < 4:
        return {"type": "unstructured", "generator": None, "cls": "unknown", **base}
    return {"type": p[0], "generator": p[1], "cls": p[-2], **base}


def group_of(t, num):
    """entire/real images are COCO train2017 photos (verified pixel-identical by id, 4/4, 2026-11-20);
    entire/fake shares the id of the COCO photo it was prompted from. Partial ids are Megalith-10M ids."""
    if t == "entire":
        return f"coco:{num}"
    if t == "partial":
        return f"opensdi_partial:{num}"
    return f"opensdi_{t}:{num}"


def iter_row_groups(repo, fname, columns, max_row_groups=None, fs=None, block_size=16 << 20):
    import pyarrow.parquet as pq
    fs = fs or _fs()
    with fs.open(f"datasets/{repo}/{fname}", "rb", block_size=block_size) as fh:
        pf = pq.ParquetFile(fh)
        n = pf.num_row_groups if max_row_groups is None else min(max_row_groups, pf.num_row_groups)
        for g in range(n):
            yield pf.read_row_group(g, columns=columns).to_pylist()


def scan_shard(repo, fname, read_images=True, max_row_groups=None, fs=None):
    """Metadata rows for one shard (no pixels kept)."""
    cols = ["key", "label"] + (["image", "mask"] if read_images else [])
    out = []
    for rg in iter_row_groups(repo, fname, cols, max_row_groups, fs, block_size=(16 << 20) if read_images else (1 << 20)):
        for r in rg:
            k = parse_key(r["key"])
            m = {"repo": repo, "shard": fname, "key": r["key"], "label": r["label"], **k}
            if read_images:
                ib = (r.get("image") or {}).get("bytes")
                if ib:
                    with Image.open(io.BytesIO(ib)) as im:
                        m.update(format=im.format, width=im.width, height=im.height, mode=im.mode, file_bytes=len(ib))
                mb = (r.get("mask") or {}).get("bytes") if r.get("mask") else None
                m["has_mask"] = bool(mb)
                if mb:
                    with Image.open(io.BytesIO(mb)) as mm:
                        m.update(mask_width=mm.width, mask_height=mm.height)
            out.append(m)
    return out


def analyze(meta, external_ids: dict[str, set]):
    """meta: scan rows of one or both repos. external_ids: {name: set('coco:<id>', ...)}."""
    rep = {}
    by = defaultdict(list)
    for m in meta:
        by[(m["repo"].split("_")[-1], m["generator"], m["type"], m["cls"])].append(m)
    rep["counts"] = {"|".join(map(str, k)): len(v) for k, v in sorted(by.items())}
    rep["label_consistency"] = {
        "|".join(map(str, k)): dict(Counter(f"{m['cls']}|label={m['label']}" for m in v)) for k, v in sorted(by.items())}
    rep["formats"] = {"|".join(map(str, k)): dict(Counter(m.get("format") for m in v)) for k, v in sorted(by.items())}

    def dims(v):
        w = np.array([m["width"] for m in v if m.get("width")]); h = np.array([m["height"] for m in v if m.get("height")])
        if not w.size:
            return None
        ls = np.maximum(w, h)
        return {"median_wh": [int(np.median(w)), int(np.median(h))], "long_side_p5_p50_p95": [int(x) for x in np.percentile(ls, [5, 50, 95])],
                "share_square": round(float((w == h).mean()), 4), "share_long_1024": round(float((ls == 1024).mean()), 4),
                "median_bytes_per_pixel": round(float(np.median([m["file_bytes"] / (m["width"] * m["height"]) for m in v if m.get("width")])), 4)}
    rep["dimensions"] = {"|".join(map(str, k)): dims(v) for k, v in sorted(by.items())}
    rep["masks"] = {"|".join(map(str, k)): {"with_mask": sum(1 for m in v if m.get("has_mask")),
                                           "mask_size_matches_image": sum(1 for m in v if m.get("has_mask") and
                                                                          (m.get("mask_width"), m.get("mask_height")) == (m.get("width"), m.get("height")))}
                    for k, v in sorted(by.items())}
    ids = defaultdict(set)
    for m in meta:
        ids[(m["repo"].split("_")[-1], m["type"], m["cls"])].add(m["num"])
    rep["fake_real_shared_ids"] = {f"{r}|{t}": len(ids[(r, t, "fake")] & ids[(r, t, "real")])
                                   for r in ("train", "test") for t in ("entire", "partial") if (r, t, "fake") in ids}
    rep["train_test_shared_ids"] = {f"{t}|{c}": len(ids[("train", t, c)] & ids[("test", t, c)])
                                    for t in ("entire", "partial") for c in ("fake", "real")}
    rep["train_test_shared_ids_any_class"] = {t: len((ids[("train", t, "fake")] | ids[("train", t, "real")]) &
                                                     (ids[("test", t, "fake")] | ids[("test", t, "real")])) for t in ("entire", "partial")}
    groups = defaultdict(set)
    for (r, t, c), s in ids.items():
        groups[f"{r}|{t}|{c}"] |= {group_of(t, n) for n in s}
    rep["external_overlap"] = {g: {name: len(s & ext) for name, ext in external_ids.items()} for g, s in sorted(groups.items())}
    dup = Counter(m["key"] for m in meta)
    rep["duplicate_keys"] = sum(1 for v in dup.values() if v > 1)
    return rep


def sample(repo, files, per_type, out_dir, data_base, fs=None, seed=0):
    """Save up to `per_type` images per (type, cls) with their original bytes; returns manifest rows."""
    rng = np.random.default_rng(seed)
    want = {("entire", "fake"), ("entire", "real"), ("partial", "fake"), ("partial", "real")}
    got = Counter(); rows = []
    order = list(files); rng.shuffle(order)
    for fname in order:
        if all(got[t] >= per_type for t in want):
            break
        for rg in iter_row_groups(repo, fname, ["key", "label", "image", "mask"], max_row_groups=2, fs=fs):
            for r in rg:
                k = parse_key(r["key"]); t = (k["type"], k["cls"])
                if t not in want or got[t] >= per_type:
                    continue
                name = os.path.basename(r["key"])
                if not re.match(r"^[0-9A-Za-z_.-]+$", name):
                    continue
                d = os.path.join(out_dir, repo.split("/")[-1], k["type"], k["cls"]); os.makedirs(d, exist_ok=True)
                p = os.path.join(d, name); ib = r["image"]["bytes"]
                with open(p, "wb") as g:
                    g.write(ib)
                im = Image.open(io.BytesIO(ib))
                mp = None
                if r.get("mask") and r["mask"].get("bytes"):
                    mp = p.rsplit(".", 1)[0] + "__mask.png"
                    Image.open(io.BytesIO(r["mask"]["bytes"])).convert("L").save(mp)
                cls = {"entire/fake": "F", "entire/real": "A", "partial/fake": "P", "partial/real": "A"}[f"{k['type']}/{k['cls']}"]
                rel = lambda x: os.path.relpath(x, data_base).replace("\\", "/") if x else None
                rows.append({"dataset": repo.split("/")[-1].lower(), "split": "external_or_candidate", "category": None,
                             "variant": f"{k['type']}/{k['cls']}", "image_class": cls,
                             # partial edit kind is UNKNOWN until verified -> 'unverified' blocks label maps
                             "edit_kind": {"F": "fully_ai", "A": "authentic", "P": "unverified_partial"}[cls],
                             "edit_family": {"F": "full_generation", "A": "none", "P": "diffusion_inpainting"}[cls],
                             "method": f"opensdi:{k['generator']}:{k['type']}/{k['cls']}",
                             "generator": k["generator"] if cls in "PF" else "none",
                             "group_id": group_of(k["type"], k["num"]), "sample_id": f"{repo}/{r['key']}",
                             "image_path": rel(p), "mask_path": rel(mp), "width": im.width, "height": im.height,
                             "format": im.format, "file_bytes": len(ib), "source_shard": fname,
                             "pairing_status": "ok", "pairing_note": "opensdi sample", "validation_path": "n/a"})
                got[t] += 1
    return rows, dict(Counter(f"{a}/{b}" for a, b in got.elements()))
