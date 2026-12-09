"""TGIF loader: parse, pair (collision-safe), validate, and emit manifest rows.

Identity of a file = (split, category, filename). Basenames are NOT unique in the
training split because one COCO image is reused for several object categories.

Naming conventions (verified on the official tars):
    orig     {id}_orig.png | {id}_orig_512.png | {id}_orig_1024.png
    masks    {id}_mask_{segm|bbox}[.png_ps_mask.png | _512.png | _1024.png | .png]
    sd2-sp   {id}_mask_{t}.png_ps_mask.png_sd2_{v}.png      spliced (feathered PS-style mask)
    ps-sp    {id}_mask_{t}.png_ps_{v}.png                    spliced by Photoshop/Firefly
    sd2-fr   {id}_mask_{t}.png_sd2-512_{v}.png               fully regenerated, 512 crop
    sdxl-fr  {id}_mask_{t}.png_sdxl-1024_{v}.png             fully regenerated, 1024 crop

Pairing: the intended mask and original follow from the edited filename + equal
pixel size; the pair is ACCEPTED only if the observed change agrees with the mask:
    spliced:     diff-to-mask pixel AUC >= 0.95 and >= 90 % of out-of-mask pixels identical
    regenerated: diff-to-mask pixel AUC >= 0.65 and <= 50 % of out-of-mask pixels identical
(v1 of the regenerated rule required >= 30 % of out-of-mask pixels changed by > 2 levels; that
mixed up "pairing is right" with "change is large" and rejected faintly regenerated images over
flat regions -- e.g. 44652: AUC 0.95-0.99, only 13-17 % identical. Revised 2026-11-19 before any
model work; it decides data validity, not a reported result.)
Intended edit mask and observed change map are stored separately.
"""
from __future__ import annotations
import os
import re

import numpy as np
from PIL import Image

VARIANTS = {
    # folder: (edit_kind, edit_family, generator, splice_mode)
    "sd2-sp":  ("ai_spliced",     "diffusion_inpainting", "sd2",           "spliced"),
    "ps-sp":   ("ai_spliced",     "diffusion_inpainting", "adobe_firefly", "spliced"),
    "sd2-fr":  ("ai_regenerated", "diffusion_inpainting", "sd2",           "regenerated"),
    "sdxl-fr": ("ai_regenerated", "diffusion_inpainting", "sdxl",          "regenerated"),
}
_EDIT_RE = {
    "sd2-sp":  re.compile(r"^(\d+)_mask_(segm|bbox)\.png_ps_mask\.png_sd2_(\d)\.png$"),
    "ps-sp":   re.compile(r"^(\d+)_mask_(segm|bbox)\.png_ps_(\d)\.png$"),
    "sd2-fr":  re.compile(r"^(\d+)_mask_(segm|bbox)\.png_sd2-512_(\d)\.png$"),
    "sdxl-fr": re.compile(r"^(\d+)_mask_(segm|bbox)\.png_sdxl-1024_(\d)\.png$"),
}
_ORIG_RE = re.compile(r"^(\d+)_orig(?:_(512|1024))?\.png$")
_MASK_RE = re.compile(r"^(\d+)_mask(?:_(segm|bbox))?(?:_(512|1024))?(\.png_ps_mask)?\.png$")
THRESH = {"spliced": {"auc": 0.95, "identical_out": 0.90},
          "regenerated": {"auc": 0.65, "max_identical_out": 0.50}}
CHANGE_T = 2      # |diff| > 2 grey levels (max over RGB) counts as changed


def parse_edited(folder, fname):
    m = _EDIT_RE[folder].match(fname)
    if not m:
        return None
    return {"coco_id": m.group(1), "mask_type": m.group(2), "var_id": int(m.group(3))}


def intended_mask_names(folder, cid, mtype):
    """Masks implied by the edited filename, most specific first."""
    if folder in ("sd2-sp", "ps-sp"):
        return [f"{cid}_mask_{mtype}.png_ps_mask.png", f"{cid}_mask_{mtype}.png",
                f"{cid}_mask_{mtype}_1024.png"]
    if folder == "sd2-fr":
        return [f"{cid}_mask_{mtype}_512.png"]
    return [f"{cid}_mask_{mtype}_1024.png", f"{cid}_mask_{mtype}.png"]


def intended_orig_names(folder, cid):
    if folder == "sd2-fr":
        return [f"{cid}_orig_512.png"]
    if folder == "sdxl-fr":
        return [f"{cid}_orig_1024.png", f"{cid}_orig.png"]
    return [f"{cid}_orig.png", f"{cid}_orig_1024.png"]


def _size(path):
    with Image.open(path) as im:
        return im.size, im.format


def _pixel_auc(score, label, n=200_000, seed=0):
    from sklearn.metrics import roc_auc_score
    label = label.ravel(); score = score.ravel()
    if label.min() == label.max():
        return None
    idx = np.random.default_rng(seed).choice(label.size, min(label.size, n), replace=False)
    return float(roc_auc_score(label[idx], score[idx]))


def change_stats(edited, orig, mask_gray):
    """Observed change vs intended mask. Returns (stats dict, uint8 diff map)."""
    diff = np.abs(edited.astype(np.int16) - orig.astype(np.int16)).max(axis=2).astype(np.uint8)
    m = mask_gray >= 128
    soft = (mask_gray > 16) & (mask_gray < 240)
    core_out = ~m & ~soft
    ch = diff > CHANGE_T
    st = {"mask_area": float(m.mean()),
          "mask_soft_fraction": float(soft.mean()),
          "changed_in_mask": float(ch[m].mean()) if m.any() else None,
          "changed_out_mask": float(ch[core_out].mean()) if core_out.any() else None,
          "identical_out_mask": float((diff[core_out] == 0).mean()) if core_out.any() else None,
          "mean_diff_in": float(diff[m].mean()) if m.any() else None,
          "mean_diff_out": float(diff[core_out].mean()) if core_out.any() else None,
          "diff_mask_auc": _pixel_auc(diff.astype(np.float32), m)}
    return st, diff


def judge(splice_mode, st):
    t = THRESH[splice_mode]
    if st["diff_mask_auc"] is None:
        return False, "mask empty or full"
    if st["diff_mask_auc"] < t["auc"]:
        return False, f"diff-mask AUC {st['diff_mask_auc']:.3f} < {t['auc']}"
    if splice_mode == "spliced" and (st["identical_out_mask"] or 0) < t["identical_out"]:
        return False, f"identical outside {st['identical_out_mask']:.3f} < {t['identical_out']}"
    if splice_mode == "regenerated" and (st["identical_out_mask"] or 0) > t["max_identical_out"]:
        return False, f"identical outside {st['identical_out_mask']:.3f} > {t['max_identical_out']} (not regenerated?)"
    return True, "ok"


def index_tree(root, folder, split):
    """{(category, filename): abs path} for one folder/split of the local mirror."""
    out = {}
    d = os.path.join(root, folder, split)
    if not os.path.isdir(d):
        return out
    for cat in sorted(os.listdir(d)):
        for fn in sorted(os.listdir(os.path.join(d, cat))):
            out[(cat, fn)] = os.path.join(d, cat, fn)
    return out


def _rel(p, base):
    return os.path.relpath(p, base).replace("\\", "/") if p else None


def _md5(arr):
    import hashlib
    return hashlib.md5(np.ascontiguousarray(arr).tobytes()).hexdigest()


def categories_present(root, split):
    cats = set()
    for folder in ["orig"] + list(VARIANTS):
        d = os.path.join(root, folder, split)
        if os.path.isdir(d):
            cats |= set(os.listdir(d))
    return sorted(cats)


def build_unit(root, split, category, derived_root, save_change_maps=True, review_dir=None,
               max_files=None, diagnose_rejects=True):
    """Pair + validate every edited file of ONE (split, category); emit manifest rows for
    edited (class P) and authentic (class A) images, plus detailed reject records.
    Memory: one image triple at a time. Paths are relative to the parent of `root`."""
    from . import rejects as RJ
    base = os.path.dirname(os.path.abspath(root))
    origs = {k: v for k, v in index_tree(root, "orig", split).items() if k[0] == category}
    masks_all = index_tree(root, "masks", split)
    masks = {k: v for k, v in masks_all.items() if k[0] == category}
    by_cid = {}
    for (c2, n2), p2 in masks_all.items():
        mm = re.match(r"(\d+)_mask", n2)
        if mm:
            by_cid.setdefault(mm.group(1), []).append(((c2, n2), p2))
    rows, rejects = [], []
    for folder, (edit_kind, family, gen, mode) in VARIANTS.items():
        edited = sorted((k, v) for k, v in index_tree(root, folder, split).items() if k[0] == category)
        if max_files:
            edited = edited[:max_files]
        for (cat, fn), path in edited:
            row = {"dataset": "tgif", "split": split, "category": cat, "variant": folder,
                   "image_class": "P", "edit_kind": edit_kind, "edit_family": family,
                   "method": f"tgif:{folder}", "generator": gen, "splice_mode": mode,
                   "sample_id": f"tgif/{split}/{cat}/{fn}", "image_path": _rel(path, base)}
            info = parse_edited(folder, fn)
            if info is None:
                rejects.append({**row, "pairing_status": "fail", "reject_stage": "parse",
                                "reject_reason": "filename does not match the TGIF naming rule for this folder"})
                continue
            cid = info["coco_id"]
            row.update(info, group_id=f"coco:{int(cid)}")
            (W, H), fmt = _size(path)
            row.update(width=W, height=H, format=fmt, file_bytes=os.path.getsize(path))
            o_names, m_names = intended_orig_names(folder, cid), intended_mask_names(folder, cid, info["mask_type"])
            cand_o = {n: _size(origs[(cat, n)])[0] for n in o_names if (cat, n) in origs}
            cand_m = {n: _size(masks[(cat, n)])[0] for n in m_names if (cat, n) in masks}
            o = next((n for n in o_names if cand_o.get(n) == (W, H)), None)
            mk = next((n for n in m_names if cand_m.get(n) == (W, H)), None)
            if o is None or mk is None:
                what = [w for w, x in (("original", o), ("mask", mk)) if x is None]
                rejects.append({**row, "pairing_status": "fail", "reject_stage": "pair_lookup",
                                "reject_reason": f"no same-size {' and '.join(what)} for {W}x{H} in category folder",
                                "candidates_orig": {k: list(v) for k, v in cand_o.items()},
                                "candidates_mask": {k: list(v) for k, v in cand_m.items()},
                                "expected_orig_names": o_names, "expected_mask_names": m_names})
                continue
            ed = np.asarray(Image.open(path).convert("RGB"))
            og = np.asarray(Image.open(origs[(cat, o)]).convert("RGB"))
            mg = np.asarray(Image.open(masks[(cat, mk)]).convert("L"))
            st, diff = change_stats(ed, og, mg)
            ok, note = judge(mode, st)
            row.update(orig_path=_rel(origs[(cat, o)], base), mask_path=_rel(masks[(cat, mk)], base),
                       mask_name=mk, pixel_md5=_md5(ed), **st, validation_path="primary" if ok else None)
            if save_change_maps:
                cp = os.path.join(derived_root, "change", split, cat, fn)
                os.makedirs(os.path.dirname(cp), exist_ok=True)
                Image.fromarray(diff).save(cp)
                row["change_path"] = _rel(cp, base)
            # competitor masks: same photo, same size -- this category and OTHER categories
            comp = {}
            for (c2, n2), p2 in by_cid.get(cid, []):
                if (c2, n2) != (cat, mk) and _size(p2)[0] == (W, H):
                    comp[f"{c2}/{n2}"] = np.asarray(Image.open(p2).convert("L"))
            other_cat = {k: v for k, v in comp.items() if not k.startswith(cat + "/")}
            if other_cat:   # negative control: what basename-flattening would have paired
                k0 = sorted(other_cat)[0]
                row["wrong_category_mask"] = k0
                row["wrong_category_mask_auc"] = _pixel_auc(diff.astype(np.float32), other_cat[k0] >= 128)
            if not ok and diagnose_rejects:
                d, maps = RJ.diagnose(ed, og, mg, comp)
                row.update(diagnostics=d, primary_reject_reason=note)
                if d["verdict"] == "accept_shift_corrected" and mode == "regenerated":
                    ok = True
                    row.update(validation_path="shift_corrected",
                               pairing_note=f"primary rule failed ({note}); accepted: {d['best_alt_measure']} "
                                            f"AUC {d['best_alt_auc']} >= {RJ.T_ALT}, intended mask best candidate")
                if review_dir:
                    os.makedirs(os.path.join(review_dir, split, cat), exist_ok=True)
                    rp = os.path.join(review_dir, split, cat, fn[:-4] + "__review.jpg")
                    RJ.review_sheet(ed, og, mg, maps, rp)
                    row["review_sheet"] = _rel(rp, base)
            if ok:
                row.update(pairing_status="ok", pairing_note=row.get("pairing_note", note))
                rows.append(row)
            else:
                row.update(pairing_status="fail", reject_stage="validation", reject_reason=note,
                           reject_thresholds=THRESH[mode])
                rejects.append(row)
    # authentic images of this category that are referenced by at least one accepted edit
    used = {r["orig_path"] for r in rows}
    for (cat, fn), path in sorted(origs.items()):
        m = _ORIG_RE.match(fn)
        if not m or _rel(path, base) not in used:
            continue
        (W, H), fmt = _size(path)
        rows.append({"dataset": "tgif", "split": split, "category": cat, "variant": f"orig_{m.group(2) or 'full'}",
                     "image_class": "A", "edit_kind": "authentic", "edit_family": "none",
                     "method": "tgif:orig", "generator": "none", "splice_mode": None,
                     "coco_id": m.group(1), "group_id": f"coco:{int(m.group(1))}",
                     "sample_id": f"tgif/{split}/{cat}/{fn}", "image_path": _rel(path, base),
                     "width": W, "height": H, "format": fmt, "file_bytes": os.path.getsize(path),
                     "pixel_md5": _md5(np.asarray(Image.open(path).convert("RGB"))),
                     "pairing_status": "ok", "pairing_note": "authentic (original of an accepted edit)",
                     "validation_path": "n/a"})
    return rows, rejects


def build_rows(root, split, derived_root, save_change_maps=True, progress=True, **kw):
    """All categories present locally for `split` (laptop pilot compatibility)."""
    rows, rejects = [], []
    for cat in categories_present(root, split):
        r, f = build_unit(root, split, cat, derived_root, save_change_maps, **kw)
        rows += r; rejects += f
        if progress:
            print(f"  {split}/{cat}: {sum(1 for x in r if x['image_class'] == 'P')} valid, {len(f)} rejected")
    return rows, rejects
