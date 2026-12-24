"""Verify TGIF image/mask alignment and edit types on a small streamed sample.

    .venv\\Scripts\\python.exe tools\\tgif_inspect.py [--per-variant 12]

Downloads masks_testing.tar.gz (5 MB) fully, streams only the first N members of
each manipulated test tar (stopping early -- no full download), then streams
orig_testing.tar.gz until the matching originals are found.
For every sample it measures, against the original and the mask:
  * sizes / formats, mask value set and polarity,
  * |edited - original| inside vs outside the mask (spliced should be ~0 outside;
    fully regenerated should change everywhere),
  * pixel ROC-AUC of the difference map for predicting the mask (alignment quality).
Files go to data/external/tgif_sample/ (basenames only). Report -> reports/tgif_inspection.json
"""
from __future__ import annotations
import argparse
import io
import json
import os
import re
import tarfile

import numpy as np
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "data", "external", "tgif_sample")
TOK = "xEeAzrY7ES9KA8o"
BASE = f"https://cloud.ilabt.imec.be/index.php/s/{TOK}"
VARIANTS = ["sd2-sp", "ps-sp", "sd2-fr", "sdxl-fr"]


def session():
    try:
        import truststore; truststore.inject_into_ssl()
    except ImportError:
        pass
    import requests
    s = requests.Session(); s.get(BASE, timeout=60)
    return s


def stream_tar(s, folder, split, want=None, limit=None):
    """Yield (basename, bytes) for regular files; stop at limit or when `want` is satisfied."""
    r = s.get(f"{BASE}/download?path=/{folder}&files={folder}_{split}.tar.gz", stream=True, timeout=120)
    r.raise_for_status(); r.raw.decode_content = True
    got = 0
    with tarfile.open(fileobj=r.raw, mode="r|gz") as tf:
        for m in tf:
            if not m.isfile():
                continue
            name = os.path.basename(m.name)
            if want is not None and not want(name):
                continue
            yield name, tf.extractfile(m).read()
            got += 1
            if limit and got >= limit:
                break
    r.close()


def coco_id(name):
    m = re.match(r"(\d+)", name)
    return m.group(1) if m else None


def auc(score, label):
    from sklearn.metrics import roc_auc_score
    label = label.ravel(); score = score.ravel()
    if label.min() == label.max():
        return None
    idx = np.random.default_rng(0).choice(len(label), min(len(label), 200_000), replace=False)
    return float(roc_auc_score(label[idx], score[idx]))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--per-variant", type=int, default=12)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    s = session()
    files = {}
    print("masks_testing (full) ...", flush=True)
    for n, b in stream_tar(s, "masks", "testing"):
        files[("masks", n)] = b
    print(f"  {len(files)} mask files; e.g. {sorted(n for _, n in files)[:4]}")
    for v in VARIANTS:
        print(f"{v}: first {a.per_variant} members ...", flush=True)
        for n, b in stream_tar(s, v, "testing", limit=a.per_variant):
            files[(v, n)] = b
    ids = {coco_id(n) for (f, n) in files if f in VARIANTS}
    need = set(ids)
    print(f"orig: streaming until {len(need)} coco ids are covered ...", flush=True)
    for n, b in stream_tar(s, "orig", "testing", want=lambda n: coco_id(n) in ids):
        files[("orig", n)] = b; need.discard(coco_id(n))
        if not need:
            break
    for (f, n), b in files.items():
        d = os.path.join(OUT, f); os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, n), "wb") as g:
            g.write(b)

    def load(f, n):
        return np.asarray(Image.open(io.BytesIO(files[(f, n)])))

    rows = []
    for (f, n) in sorted(k for k in files if k[0] in VARIANTS):
        cid = coco_id(n)
        im = Image.open(io.BytesIO(files[(f, n)]))
        ed = np.asarray(im.convert("RGB")).astype(np.int16)
        H, W = ed.shape[:2]
        origs = [k for k in files if k[0] == "orig" and coco_id(k[1]) == cid]
        o = next((k for k in origs if Image.open(io.BytesIO(files[k])).size == (W, H)), None)
        mtype = "bbox" if "bbox" in n else ("segm" if "segm" in n else "?")
        masks = [k for k in files if k[0] == "masks" and coco_id(k[1]) == cid]
        cand = [k for k in masks if Image.open(io.BytesIO(files[k])).size == (W, H)]
        pref = [k for k in cand if mtype in k[1] and (("ps_mask" in k[1]) == (f == "ps-sp"))] or \
               [k for k in cand if mtype in k[1]] or cand
        row = {"variant": f, "file": n, "coco_id": cid, "format": im.format, "size": f"{W}x{H}",
               "mask_type": mtype, "orig_match": o[1] if o else None,
               "mask_file": pref[0][1] if pref else None,
               "masks_available": [k[1] for k in masks], "origs_available": [k[1] for k in origs]}
        if o and pref:
            org = np.asarray(Image.open(io.BytesIO(files[o])).convert("RGB")).astype(np.int16)
            mraw = np.asarray(Image.open(io.BytesIO(files[pref[0]])).convert("L"))
            vals = np.unique(mraw)
            m = mraw > 127
            diff = np.abs(ed - org).mean(2)
            row.update({
                "mask_values": [int(vals.min()), int(vals.max()), int(len(vals))],
                "mask_fraction_white": float(m.mean()),
                "mean_absdiff_in_white": float(diff[m].mean()) if m.any() else None,
                "mean_absdiff_in_black": float(diff[~m].mean()) if (~m).any() else None,
                "frac_changed_px_outside(>2)": float((diff[~m] > 2).mean()) if (~m).any() else None,
                "frac_identical_px_outside": float((diff[~m] == 0).mean()) if (~m).any() else None,
                "diff_to_mask_pixel_auc": auc(diff, m),
            })
        rows.append(row)
        print(f"{f:8s} {n[:44]:44s} {row['size']:>9s} {row['format']:4s} mask={str(row.get('mask_file'))[:30]:30s} "
              f"in={row.get('mean_absdiff_in_white') or 0:6.2f} out={row.get('mean_absdiff_in_black') or 0:5.2f} "
              f"identical_out={row.get('frac_identical_px_outside') or 0:5.3f} auc={row.get('diff_to_mask_pixel_auc') or 0:.3f}")
    summ = {}
    for v in VARIANTS:
        rr = [r for r in rows if r["variant"] == v and r.get("diff_to_mask_pixel_auc") is not None]
        if rr:
            summ[v] = {k: float(np.median([r[k] for r in rr])) for k in
                       ["mean_absdiff_in_white", "mean_absdiff_in_black", "frac_identical_px_outside",
                        "frac_changed_px_outside(>2)", "diff_to_mask_pixel_auc", "mask_fraction_white"]}
            summ[v]["n"] = len(rr)
            summ[v]["n_without_matching_orig_or_mask"] = sum(1 for r in rows if r["variant"] == v) - len(rr)
    print("\nmedians per variant:"); print(json.dumps(summ, indent=1))
    json.dump({"summary": summ, "rows": rows}, open(os.path.join(ROOT, "reports", "tgif_inspection.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
