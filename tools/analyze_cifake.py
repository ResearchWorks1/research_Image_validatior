"""Dataset-level diagnostics for CIFAKE (no trained model needed, no training).

    .venv\\Scripts\\python.exe tools\\analyze_cifake.py [CIFAKE_ROOT]

1. File/encoding properties per class (format, size, JPEG quantisation tables,
   chroma subsampling) -> would reveal an encoding shortcut.
2. Exact duplicates over all 120k images (decoded pixels), within and across
   classes and across the official train/test split.
3. Sharpness / high-frequency statistics on the NATIVE 32x32 pixels, with the
   single-feature ROC-AUC of each (a "shortcut probe": 1 number, no model).
4. What blur / resize / JPEG do to those statistics for FAKE images: where the
   degraded fakes land relative to the REAL distribution.
"""
from __future__ import annotations
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict

import cv2
import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score

DEFAULT_ROOT = os.path.expanduser(
    r"~\.cache\kagglehub\datasets\birdy654\cifake-real-and-ai-generated-synthetic-images\versions\3")


def files(root):
    out = {}
    for split in ("train", "test"):
        for cls in ("REAL", "FAKE"):
            d = os.path.join(root, split, cls)
            out[(split, cls)] = sorted(os.path.join(d, f) for f in os.listdir(d))
    return out


def jpeg_info(path):
    im = Image.open(path)
    q = getattr(im, "quantization", None) or {}
    q0 = tuple(q.get(0, ()))[:8]          # first row of luma table identifies quality
    try:
        from PIL import JpegImagePlugin
        ss = JpegImagePlugin.get_sampling(im)
    except Exception:
        ss = None
    return im.format, im.size, im.mode, q0, ss


def hf_ratio(gray):
    """Fraction of spectral magnitude in the outer half of the radius (native size)."""
    g = gray.astype(np.float32) - gray.mean()
    f = np.abs(np.fft.fftshift(np.fft.fft2(g)))
    h, w = g.shape
    yy, xx = np.indices((h, w))
    r = np.hypot(yy - h // 2, xx - w // 2); r /= r.max()
    return float(f[r > 0.5].sum() / (f.sum() + 1e-9))


def stats(rgb):
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    lap = cv2.Laplacian(g, cv2.CV_32F)
    gx = np.diff(g, axis=1); gy = np.diff(g, axis=0)
    return {"lap_var": float(lap.var()),
            "grad_mean": float((np.abs(gx).mean() + np.abs(gy).mean()) / 2),
            "hf_ratio": hf_ratio(g),
            "sat_mean": float(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[..., 1].mean())}


def jpeg(rgb, q):
    _, e = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.cvtColor(cv2.imdecode(e, 1), cv2.COLOR_BGR2RGB)


def resize(rgb, s=0.5):  # identical to the notebook's robustness transform
    h, w = rgb.shape[:2]
    return cv2.resize(cv2.resize(rgb, (max(8, int(w * s)), max(8, int(h * s))),
                                 interpolation=cv2.INTER_AREA), (w, h))


def blur(rgb, k=3):
    return cv2.GaussianBlur(rgb, (k, k), 0)


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_ROOT
    F = files(root)
    rng = np.random.default_rng(0)
    report = {}

    # ---------------- 1. encoding properties ----------------
    print("=" * 72, "\n1. File / encoding properties (1000 random files per class/split)")
    enc = {}
    for k, fl in F.items():
        smp = [fl[i] for i in rng.choice(len(fl), 1000, replace=False)]
        infos = [jpeg_info(p) for p in smp]
        sizes = [os.path.getsize(p) for p in smp]
        enc[f"{k[0]}/{k[1]}"] = {
            "format": dict(Counter(i[0] for i in infos)),
            "dims": dict(Counter(f"{i[1][0]}x{i[1][1]}" for i in infos)),
            "mode": dict(Counter(i[2] for i in infos)),
            "luma_qtable_row0": {str(q): n for q, n in Counter(i[3] for i in infos).most_common(3)},
            "chroma_subsampling": dict(Counter(str(i[4]) for i in infos)),
            "file_bytes_median": float(np.median(sizes))}
        print(f"{k[0]:5s}/{k[1]:4s}", json.dumps(enc[f'{k[0]}/{k[1]}']))
    report["encoding"] = enc

    # ---------------- load all images once ----------------
    print("\nloading all 120k images ...", flush=True)
    imgs, meta = [], []
    for (split, cls), fl in F.items():
        for p in fl:
            imgs.append(np.asarray(Image.open(p).convert("RGB")))
            meta.append((split, cls, os.path.basename(p)))

    # ---------------- 2. exact duplicates ----------------
    print("=" * 72, "\n2. Exact duplicates (decoded pixels, all 120k)")
    by_hash = defaultdict(list)
    for im, m in zip(imgs, meta):
        by_hash[hashlib.md5(im.tobytes()).hexdigest()].append(m)
    groups = [v for v in by_hash.values() if len(v) > 1]
    cnt = Counter()
    for g in groups:
        classes = {m[1] for m in g}; splits = {m[0] for m in g}
        if len(classes) > 1:
            cnt["cross_class_groups(label_conflict)"] += 1
        for c in classes:
            if splits == {"train", "test"}:
                cnt[f"{c}: groups spanning train+test"] += 1
                cnt[f"{c}: TEST images with a TRAIN twin"] += sum(
                    1 for m in g if m[0] == "test" and m[1] == c)
            cnt[f"{c}: images in duplicate groups"] += sum(1 for m in g if m[1] == c)
    dup = {"duplicate_groups": len(groups), **dict(cnt),
           "largest_group_size": max((len(g) for g in groups), default=1),
           "example_groups": [g[:4] for g in sorted(groups, key=len, reverse=True)[:3]]}
    for k, v in dup.items():
        print(f"  {k}: {v}")
    report["duplicates"] = dup

    # ---------------- 3. sharpness / HF on native pixels ----------------
    print("=" * 72, "\n3. Native-32x32 statistics, official TEST split (single-feature ROC-AUC)")
    te = [i for i, m in enumerate(meta) if m[0] == "test"]
    y = np.array([1 if meta[i][1] == "FAKE" else 0 for i in te])
    S = [stats(imgs[i]) for i in te]
    keys = list(S[0])
    arr = {k: np.array([s[k] for s in S]) for k in keys}
    st = {}
    for k in keys:
        a = roc_auc_score(y, arr[k])
        st[k] = {"real_median": float(np.median(arr[k][y == 0])),
                 "fake_median": float(np.median(arr[k][y == 1])),
                 "auc_fake_higher": float(a), "auc_best_direction": float(max(a, 1 - a))}
        print(f"  {k:10s} real med {st[k]['real_median']:9.3f} | fake med {st[k]['fake_median']:9.3f}"
              f" | AUC(fake higher) {a:.4f}")
    report["native_stats_test"] = st

    # ---------------- 4. degraded fakes vs real distribution ----------------
    print("=" * 72, "\n4. Degraded FAKE (and REAL) test images: median statistic and percentile vs clean REAL")
    fake_i = [te[j] for j in np.where(y == 1)[0]][:2000]
    real_i = [te[j] for j in np.where(y == 0)[0]][:2000]
    real_ref = {k: np.sort(arr[k][y == 0]) for k in keys}
    deg = {}
    for tname, fn in [("clean", lambda x: x), ("jpeg_q75", lambda x: jpeg(x, 75)),
                      ("jpeg_q50", lambda x: jpeg(x, 50)), ("resize_0.5", resize), ("blur_k3", blur)]:
        row = {}
        for cname, idx in (("FAKE", fake_i), ("REAL", real_i)):
            sd = [stats(fn(imgs[i])) for i in idx]
            for k in ("lap_var", "grad_mean", "hf_ratio"):
                med = float(np.median([s[k] for s in sd]))
                pct = float(np.searchsorted(real_ref[k], med) / len(real_ref[k]) * 100)
                row[f"{cname}_{k}_median"] = med
                row[f"{cname}_{k}_pct_of_clean_real"] = pct
        deg[tname] = row
        print(f"  {tname:10s} FAKE lap_var med {row['FAKE_lap_var_median']:8.1f} "
              f"(= {row['FAKE_lap_var_pct_of_clean_real']:5.1f}th pct of clean REAL) | "
              f"FAKE hf_ratio {row['FAKE_hf_ratio_median']:.4f} ({row['FAKE_hf_ratio_pct_of_clean_real']:5.1f}th pct) | "
              f"REAL lap_var {row['REAL_lap_var_median']:8.1f}")
    report["degradation"] = deg

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "reports")
    os.makedirs(out, exist_ok=True)
    p = os.path.abspath(os.path.join(out, "cifake_dataset_analysis.json"))
    json.dump(report, open(p, "w"), indent=2, default=str)
    print("\nwrote", p)


if __name__ == "__main__":
    main()
