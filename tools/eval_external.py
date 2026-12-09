"""Out-of-distribution evaluation of a trained bundle on an external labelled set.

    .venv\\Scripts\\python.exe tools\\eval_external.py --bundle models\\cifake_v1\\models\\cifake_v1_deep
        --data data\\external\\susy_test --name susy_test

Pre-registered PRIMARY setting: the bundle's training-time preprocessing and the model
card threshold, both unchanged. The other preprocessing variants are DIAGNOSTICS: they
show sensitivity and are not tuned results (no threshold is fitted on this data).

Expects <data>/manifest.csv with columns file,label,source (as written by
tools/fetch_susy_sample.py) or, if absent, <data>/real/** and <data>/ai/**.
"""
from __future__ import annotations
import argparse
import csv
import dataclasses
import json
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from ai_detection_module import metrics                                       # noqa: E402
from ai_detection_module.model_io import load_bundle                           # noqa: E402
from ai_detection_module.featurize import prepare_global, global_features_batch  # noqa: E402

IMG_EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff")
VARIANTS = [  # (name, overrides) -- first entry is the pre-registered primary setting
    ("PRIMARY training-default (area)", {}),
    ("diag: cubic", {"global_resize_interp": "cubic"}),
    ("diag: center-crop + area", {"global_center_crop": True}),
    ("diag: area + jpeg75", {"global_jpeg_quality": 75}),
]


def items_from(data):
    man = os.path.join(data, "manifest.csv")
    if os.path.exists(man):
        return [(os.path.join(data, r["file"]), int(r["label"]), r["source"])
                for r in csv.DictReader(open(man, encoding="utf-8"))]
    out = []
    for lab, sub in ((0, "real"), (1, "ai")):
        for root, _, fs in os.walk(os.path.join(data, sub)):
            for f in sorted(fs):
                if f.lower().endswith(IMG_EXT):
                    out.append((os.path.join(root, f), lab, os.path.relpath(root, data)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--primary-only", action="store_true")
    a = ap.parse_args()

    clf, cfg, card = load_bundle(a.bundle, device="cpu")
    thr = card["decision_threshold"]
    variants = VARIANTS[:1] if a.primary_only else VARIANTS
    cfgs = [dataclasses.replace(cfg, **ov) for _, ov in variants]
    deep = None
    if card["uses_deep_features"]:
        from ai_detection_module.features_deep import DeepFeatureExtractor
        deep = DeepFeatureExtractor(cfg); assert deep.available, getattr(deep, "reason", "")

    items = items_from(a.data)
    small = [[] for _ in variants]; y, src, files, sizes = [], [], [], []
    for k, (p, lab, s) in enumerate(items):
        try:
            im = np.asarray(Image.open(p).convert("RGB"))
        except Exception as e:
            print(f"[skip] {p}: {e}"); continue
        for v, c in enumerate(cfgs):
            small[v].append(prepare_global(im, c))
        y.append(lab); src.append(s); files.append(p); sizes.append(im.shape[:2])
        print(f"\rdecoded {k + 1}/{len(items)}", end="", flush=True)
    print()
    y = np.array(y); src = np.array(src)
    print(f"bundle {card['name']} | threshold {thr:.4f} (card, unchanged) | "
          f"{len(y)} images: {int((y == 0).sum())} real, {int((y == 1).sum())} AI")
    print(f"median input size {int(np.median([h for h, w in sizes]))}x{int(np.median([w for h, w in sizes]))} "
          f"-> {cfg.global_input_size}x{cfg.global_input_size}")

    report = {"bundle": card["name"], "threshold": thr, "data": a.data, "n": int(len(y)), "variants": {}}
    score_rows = {f: {"file": f, "label": int(l), "source": s} for f, l, s in zip(files, y, src)}
    for (vname, _), ims in zip(variants, small):
        # images are already at the training size -> featurize applies no further preprocessing
        s = clf.predict_batch(global_features_batch(ims, cfg, deep, progress=False, batch_size=32))
        r = metrics.binary_report(y, s, threshold=thr)
        per = {}
        for so in sorted(set(src)):
            m = src == so
            lab = int(y[m][0])
            rate = float((s[m] >= thr).mean())
            per[so] = {"label": lab, "n": int(m.sum()), "flagged_ai_rate": rate,
                       "metric": ("TPR" if lab == 1 else "FPR"), "mean_p_ai": float(s[m].mean()),
                       "auc_vs_all_real": (float(metrics.binary_report(
                           np.r_[np.zeros((y == 0).sum()), np.ones(m.sum())],
                           np.r_[s[y == 0], s[m]])["roc_auc"]) if lab == 1 else None)}
        report["variants"][vname] = {"overall": r, "per_source": per}
        print("\n" + "=" * 78)
        print(metrics.pretty(r, f"{vname}:"))
        print(f"  {'source':22s} {'n':>4s} {'rate flagged AI':>16s} {'mean P(AI)':>11s} {'AUC vs real':>12s}")
        for so, d in per.items():
            auc = "" if d["auc_vs_all_real"] is None else f"{d['auc_vs_all_real']:.3f}"
            print(f"  {so:22s} {d['n']:4d} {d['metric']+' '+format(d['flagged_ai_rate'], '.3f'):>16s} "
                  f"{d['mean_p_ai']:11.3f} {auc:>12s}")
        for f, sc in zip(files, s):
            score_rows[f][vname] = round(float(sc), 6)

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "reports")
    os.makedirs(out, exist_ok=True)
    base = os.path.join(out, f"external_{a.name}_{card['name']}")
    json.dump(report, open(base + ".json", "w"), indent=2)
    with open(base + "_scores.csv", "w", newline="", encoding="utf-8") as g:
        rows = list(score_rows.values())
        w = csv.DictWriter(g, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("\nwrote", os.path.abspath(base + ".json"))


if __name__ == "__main__":
    main()
