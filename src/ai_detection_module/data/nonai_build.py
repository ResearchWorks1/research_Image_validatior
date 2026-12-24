"""Build matched non-AI (class N) images from accepted generative edits (class P).

One N image per unique (original, intended mask) pair -- i.e. per original + mask + size --
because TGIF's 3 variations of a P edit share the same original and mask; generating one N
per variation would create near-copies (and exact copies for the deterministic Telea/NS).
Methods are balanced across pairs by a deterministic hash. Splice donors are other source
photos of the SAME split. Output images are PNG at the original's size (like TGIF edits).
"""
from __future__ import annotations
import hashlib
import os
import time

import numpy as np
from PIL import Image

from . import nonai


def _seed(s):
    return int(hashlib.md5(s.encode()).hexdigest(), 16) % (2 ** 32)


def pairs_from_p(p_rows):
    pairs = {}
    for r in p_rows:
        if r["image_class"] == "P" and r.get("orig_path") and r.get("mask_path"):
            k = (r["split"], r["orig_path"], r["mask_path"])
            pairs.setdefault(k, []).append(r)
    return pairs


def build_nonai(p_rows, base, out_root, donor_pool=None, methods=nonai.METHODS):
    """p_rows: accepted P rows of ONE split (dataset tgif). base: dir that row paths are relative to.
    donor_pool: [(orig_path, group_id)] of the same split (defaults to the originals of p_rows).
    Returns (n_rows, failures, timing)."""
    pairs = pairs_from_p(p_rows)
    if donor_pool is None:
        donor_pool = sorted({(r["orig_path"], r["group_id"]) for rs in pairs.values() for r in rs})
    out, fails, timing = [], [], {}
    for (split, opath, mpath), rs in sorted(pairs.items()):
        r0 = sorted(rs, key=lambda x: x["sample_id"])[0]
        key = f"{opath}|{mpath}"
        meth = methods[_seed(key) % len(methods)]
        seed = _seed("seed|" + key)
        o = np.asarray(Image.open(os.path.join(base, opath)).convert("RGB"))
        m = np.asarray(Image.open(os.path.join(base, mpath)).convert("L"))
        donor = donor_group = donor_path = None
        if meth == "splice":
            cands = [d for d in donor_pool if d[1] != r0["group_id"]]
            if not cands:
                fails.append({"pair": key, "method": meth, "reason": "no donor from another source photo in this split"}); continue
            donor_path, donor_group = cands[seed % len(cands)]
            donor = np.asarray(Image.open(os.path.join(base, donor_path)).convert("RGB"))
        t0 = time.time()
        try:
            e, src = nonai.make_edit(meth, o, m, seed, donor)
        except ValueError as ex:
            fails.append({"pair": key, "method": meth, "reason": str(ex), "split": split,
                          "matched_to": [x["sample_id"] for x in rs]}); continue
        timing.setdefault(meth, []).append(time.time() - t0)
        stem = os.path.basename(mpath)[:-4]
        p = os.path.join(out_root, "nonai", split, r0.get("category") or "_", f"{stem}__{meth}.png")
        os.makedirs(os.path.dirname(p), exist_ok=True)
        Image.fromarray(e).save(p)
        sp = None
        if src is not None:
            sp = p[:-4] + "__source_mask.png"; Image.fromarray(src).save(sp)
        diff = np.abs(e.astype(np.int16) - o.astype(np.int16)).max(2)
        hard = m >= 128; core_out = m <= 16
        rel = lambda x: os.path.relpath(x, base).replace("\\", "/") if x else None
        out.append({"dataset": r0["dataset"], "derived_by": "aawf_nonai_v2", "split": split, "category": r0.get("category"),
                    "variant": f"nonai:{meth}", "image_class": "N", "edit_kind": "non_ai",
                    "edit_family": "classical_inpainting" if meth in ("telea", "ns") else meth,
                    "method": f"nonai:{meth}", "generator": "none", "splice_mode": "spliced",
                    "coco_id": r0.get("coco_id"), "group_id": r0["group_id"], "mask_type": r0.get("mask_type"),
                    "sample_id": f"nonai/{split}/{r0.get('category')}/{stem}__{meth}",
                    "matched_to": sorted(x["sample_id"] for x in rs), "matched_variants": sorted({x["variant"] for x in rs}),
                    "image_path": rel(p), "orig_path": opath, "mask_path": mpath, "donor_mask_path": rel(sp),
                    "donor_image_path": donor_path, "donor_group": donor_group, "seed": seed,
                    "width": int(e.shape[1]), "height": int(e.shape[0]), "format": "PNG", "file_bytes": os.path.getsize(p),
                    "mask_area": float(hard.mean()), "changed_in_mask": float((diff[hard] > 2).mean()),
                    "identical_out_mask": float((diff[core_out] == 0).mean()),
                    "pixel_md5": hashlib.md5(e.tobytes()).hexdigest(),
                    "pairing_status": "ok", "pairing_note": "generated", "validation_path": "generated"})
    return out, fails, timing
