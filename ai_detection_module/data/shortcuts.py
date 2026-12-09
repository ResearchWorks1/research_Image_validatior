"""Shortcut analysis: can a trivial property predict the class?

For each class contrast, the ROC-AUC of single metadata features (best direction,
0.5 = no information, 1.0 = perfect shortcut). Categorical properties (format,
dataset source, size bucket) are scored by the AUC of their per-category class rate.
Features are computed per image; groups are not collapsed, so the number reflects
what a model could exploit on the training distribution actually used.
"""
from __future__ import annotations
from collections import defaultdict

import numpy as np
from sklearn.metrics import roc_auc_score

CONTRASTS = {
    "A_vs_P": ({"A"}, {"P"}),
    "N_vs_P": ({"N"}, {"P"}),
    "A_vs_N": ({"A"}, {"N"}),
    "AN_vs_PF (AI involvement)": ({"A", "N"}, {"P", "F"}),
    "F_vs_rest": ({"A", "N", "P"}, {"F"}),
}
NUMERIC = ["width", "height", "n_pixels", "aspect", "file_bytes", "bytes_per_pixel", "mask_area"]
CATEGORICAL = ["format", "dataset", "size_bucket"]
WARN, CRIT = 0.70, 0.90


def _feat(r):
    w, h = r.get("width") or 0, r.get("height") or 0
    return {"width": w, "height": h, "n_pixels": w * h, "aspect": (w / h) if h else 0,
            "file_bytes": r.get("file_bytes") or 0,
            "bytes_per_pixel": (r.get("file_bytes") or 0) / max(1, w * h),
            "mask_area": r.get("mask_area"), "format": r.get("format"), "dataset": r.get("dataset"),
            "size_bucket": f"{w}x{h}" if (w, h) in {(512, 512), (1024, 1024)} else
                           ("long1024" if max(w, h) == 1024 else f"long{max(w, h) // 128 * 128}")}


def _auc(y, s):
    if len(set(y)) < 2 or len(set(s)) < 2:
        return 0.5
    a = roc_auc_score(y, s)
    return float(max(a, 1 - a))


def analyze(rows, contrasts=CONTRASTS):
    feats = [_feat(r) for r in rows]
    cls = [r["image_class"] for r in rows]
    out = {}
    for name, (neg, pos) in contrasts.items():
        idx = [i for i, c in enumerate(cls) if c in neg | pos]
        y = [1 if cls[i] in pos else 0 for i in idx]
        if len(set(y)) < 2:
            out[name] = {"n": len(idx), "note": "class missing"}
            continue
        res = {"n": len(idx), "n_pos": int(sum(y))}
        for f in NUMERIC:
            vals = [(feats[i][f], yy) for i, yy in zip(idx, y) if feats[i][f] is not None]
            if f == "mask_area":
                continue           # A/F have no mask: only meaningful within edited classes (below)
            res[f] = round(_auc([v[1] for v in vals], [v[0] for v in vals]), 4)
        for f in CATEGORICAL:
            rate = defaultdict(lambda: [0, 0])
            for i, yy in zip(idx, y):
                rate[feats[i][f]][0] += yy; rate[feats[i][f]][1] += 1
            score = [rate[feats[i][f]][0] / rate[feats[i][f]][1] for i in idx]
            res[f] = round(_auc(y, score), 4)
        if name == "N_vs_P":
            vals = [(feats[i]["mask_area"], yy) for i, yy in zip(idx, y) if feats[i]["mask_area"] is not None]
            res["mask_area"] = round(_auc([v[1] for v in vals], [v[0] for v in vals]), 4)
        res["flags"] = {k: ("CRITICAL" if v >= CRIT else "warn")
                        for k, v in res.items() if isinstance(v, float) and v >= WARN}
        out[name] = res
    return out


def format_table(report):
    keys = NUMERIC + CATEGORICAL
    lines = [f"{'contrast':28s} {'n':>6s} " + " ".join(f"{k[:11]:>11s}" for k in keys)]
    for name, r in report.items():
        if "note" in r:
            lines.append(f"{name:28s} {r['n']:6d}  ({r['note']})"); continue
        lines.append(f"{name:28s} {r['n']:6d} " + " ".join(
            f"{r.get(k, float('nan')):11.3f}" if isinstance(r.get(k), float) else f"{'-':>11s}" for k in keys))
    return "\n".join(lines)
