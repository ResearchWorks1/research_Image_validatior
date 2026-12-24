"""Probe how a trained bundle reacts to degradations and to inference preprocessing.

    .venv\\Scripts\\python.exe tools\\probe_preprocessing.py --bundle models\\cifake_v1\\models\\cifake_v1_deep [--n 200]

Uses CIFAKE official-test images (in-distribution content) so any change is caused
by the transform alone. For every condition it reports ROC-AUC (does the model
still RANK AI above real?) separately from accuracy / TPR / FPR at the card
threshold (is the fixed threshold still valid?). This separates "signal destroyed"
from "scores shifted past the threshold".

Conditions
  degrade : Gaussian blur sigma sweep, down/up-resize factor sweep, JPEG quality sweep
  resample: image upscaled x8 (bicubic, like a large photo) and brought back to 32x32
            through prepare_global with each inference option -> how much does the
            choice of downscaling alone move the scores of new, large images?
"""
from __future__ import annotations
import argparse
import csv
import dataclasses
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from ai_detection_module import metrics                        # noqa: E402
from ai_detection_module.model_io import load_bundle            # noqa: E402
from ai_detection_module.featurize import global_features_batch  # noqa: E402

DEFAULT_ROOT = os.path.expanduser(
    r"~\.cache\kagglehub\datasets\birdy654\cifake-real-and-ai-generated-synthetic-images\versions\3")


def jpeg(rgb, q):
    _, e = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.cvtColor(cv2.imdecode(e, 1), cv2.COLOR_BGR2RGB)


def resize(rgb, s):          # same as the notebook's robustness transform
    h, w = rgb.shape[:2]
    return cv2.resize(cv2.resize(rgb, (max(8, int(w * s)), max(8, int(h * s))),
                                 interpolation=cv2.INTER_AREA), (w, h))


def gblur(rgb, sigma):
    return cv2.GaussianBlur(rgb, (0, 0), sigma)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--cifake-root", default=DEFAULT_ROOT)
    ap.add_argument("--n", type=int, default=200, help="test images per class")
    ap.add_argument("--only", choices=["degrade", "resample"], default=None)
    a = ap.parse_args()

    clf, cfg, card = load_bundle(a.bundle, device="cpu")
    thr = card["decision_threshold"]
    deep = None
    if card["uses_deep_features"]:
        from ai_detection_module.features_deep import DeepFeatureExtractor
        deep = DeepFeatureExtractor(cfg)
        assert deep.available, getattr(deep, "reason", "")
    rng = np.random.default_rng(0)
    imgs, y = [], []
    for lab, c in ((0, "REAL"), (1, "FAKE")):
        d = os.path.join(a.cifake_root, "test", c); fs = sorted(os.listdir(d))
        for i in rng.choice(len(fs), a.n, replace=False):
            imgs.append(np.asarray(Image.open(os.path.join(d, fs[i])).convert("RGB"))); y.append(lab)
    y = np.array(y)

    conds = []
    if a.only in (None, "degrade"):
        conds += [("clean", "-", lambda x: x, cfg)]
        conds += [(f"blur sigma={s}", "blur", (lambda s: lambda x: gblur(x, s))(s), cfg) for s in (0.3, 0.5, 0.8, 1.2)]
        conds += [(f"resize x{f}", "resize", (lambda f: lambda x: resize(x, f))(f), cfg) for f in (0.9, 0.75, 0.5)]
        conds += [(f"jpeg q{q}", "jpeg", (lambda q: lambda x: jpeg(x, q))(q), cfg) for q in (95, 50, 30)]
    if a.only in (None, "resample"):
        up = lambda x: cv2.resize(x, (256, 256), interpolation=cv2.INTER_CUBIC)
        for interp in ("auto", "cubic", "lanczos", "nearest"):
            for q in (None, 75):
                c2 = dataclasses.replace(cfg, global_resize_interp=interp, global_jpeg_quality=q)
                conds.append((f"x8 up -> 32 via {interp}{' +jpeg75' if q else ''}", "resample", up, c2))

    rows = []
    print(f"bundle {card['name']} | threshold {thr:.4f} | {len(y)} CIFAKE test images ({a.n}/class)\n")
    print(f"{'condition':34s} {'AUC':>6s} {'acc':>6s} {'TPR':>6s} {'FPR':>6s} {'mean P(AI) real':>16s} {'fake':>6s}")
    for name, group, fn, c in conds:
        X = global_features_batch([fn(im) for im in imgs], c, deep, progress=False, batch_size=32)
        s = clf.predict_batch(X)
        r = metrics.binary_report(y, s, threshold=thr)
        row = {"condition": name, "group": group, "auc": r["roc_auc"], "accuracy": r["accuracy"],
               "tpr": r["recall"], "fpr": r["false_positive_rate"],
               "mean_score_real": float(s[y == 0].mean()), "mean_score_fake": float(s[y == 1].mean())}
        rows.append(row)
        print(f"{name:34s} {row['auc']:6.3f} {row['accuracy']:6.3f} {row['tpr']:6.3f} {row['fpr']:6.3f} "
              f"{row['mean_score_real']:16.3f} {row['mean_score_fake']:6.3f}", flush=True)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "reports")
    os.makedirs(out, exist_ok=True)
    p = os.path.join(out, f"probe_{card['name']}.csv")
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("\nwrote", os.path.abspath(p))


if __name__ == "__main__":
    main()
