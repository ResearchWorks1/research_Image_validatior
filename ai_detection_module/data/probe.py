"""Pixel-statistics shortcut probe: can TRIVIAL image properties identify a class?

A logistic regression on cheap statistics (size, aspect, JPEG 8x8 grid strength, sharpness,
high-frequency share, colour) with GroupKFold by source photo. It is a diagnostic, not a
detector: a high AUC means the class is identifiable by dataset traces (encoding, size,
source pipeline) and the training data/preprocessing must be fixed before trusting a model.

Four preprocessing policies are compared (`matched` is the one the class F gate uses):
  raw         images as stored
  loader      the training loader's class-independent augmentation (loader.augment)
  canonical   strong canonicalisation: resize long side to U[448, 1024] AND always JPEG q U[70, 95]
"""
from __future__ import annotations
import io
import os

import cv2
import numpy as np
from PIL import Image

FEATURES = ["width", "height", "log_pixels", "aspect", "jpeg_grid", "lap_var_log", "hf_ratio",
            "sat_mean", "val_mean", "val_std"]


def jpeg_grid_strength(gray):
    """Mean |horizontal+vertical gradient| on 8-px block boundaries / elsewhere (1 = no grid)."""
    g = gray.astype(np.float32)
    dh = np.abs(np.diff(g, axis=1)); dv = np.abs(np.diff(g, axis=0))
    on = (dh[:, 7::8].mean() + dv[7::8, :].mean()) / 2
    off = (dh.mean() + dv.mean()) / 2 + 1e-6
    return float(on / off)


def features(rgb):
    h, w = rgb.shape[:2]
    small = rgb if max(h, w) <= 1024 else cv2.resize(rgb, (int(w * 1024 / max(h, w)), int(h * 1024 / max(h, w))), interpolation=cv2.INTER_AREA)
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gs = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32)
    f = np.abs(np.fft.fftshift(np.fft.fft2(gs - gs.mean())))
    yy, xx = np.indices(f.shape); r = np.hypot(yy - f.shape[0] // 2, xx - f.shape[1] // 2); r /= r.max()
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV).astype(np.float32)
    return [w, h, np.log(w * h), w / h, jpeg_grid_strength(g),
            np.log1p(cv2.Laplacian(gs, cv2.CV_32F).var()), float(f[r > 0.5].sum() / (f.sum() + 1e-9)),
            hsv[..., 1].mean() / 255, hsv[..., 2].mean() / 255, hsv[..., 2].std() / 255]


def canonical(rgb, rng):
    h, w = rgb.shape[:2]
    L = int(rng.integers(448, 1025)); s = L / max(h, w)
    rgb = cv2.resize(rgb, (max(16, int(w * s)), max(16, int(h * s))), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    buf = io.BytesIO(); Image.fromarray(rgb).save(buf, "JPEG", quality=int(rng.integers(70, 96)))
    return np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))


def matched(rgb, rng, side=512):
    """What a tile-based model sees: random square crop of the short side, resized to side x side, then JPEG
    with a class-independent quality U[70, 95]. Removes size and aspect entirely."""
    h, w = rgb.shape[:2]
    s = min(h, w)
    y = int(rng.integers(0, h - s + 1)); x = int(rng.integers(0, w - s + 1))
    rgb = cv2.resize(rgb[y:y + s, x:x + s], (side, side), interpolation=cv2.INTER_AREA if s > side else cv2.INTER_CUBIC)
    buf = io.BytesIO(); Image.fromarray(rgb).save(buf, "JPEG", quality=int(rng.integers(70, 96)))
    return np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))


def feature_table(rows, base, policy="raw", seed=0, max_side_load=None):
    from .loader import augment, AugConfig
    rng = np.random.default_rng(seed)
    X = []
    for r in rows:
        with Image.open(os.path.join(base, r["image_path"])) as im:
            rgb = np.asarray(im.convert("RGB"))
        if policy == "loader":
            rgb, _, _ = augment(rgb, np.zeros(rgb.shape[:2], np.uint8), rng, AugConfig())
        elif policy == "canonical":
            rgb = canonical(rgb, rng)
        elif policy == "matched":
            rgb = matched(rgb, rng)
        X.append(features(rgb))
    return np.asarray(X, np.float64)


def _model():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))


def oof_scores(X, y, groups, n_splits=5):
    """Out-of-fold probabilities from GroupKFold (no source photo in both the fitting and the scored fold)."""
    from sklearn.model_selection import GroupKFold
    y = np.asarray(y); groups = np.asarray(groups)
    k = min(n_splits, len(np.unique(groups)))
    oof = np.zeros(len(y))
    for tr, te in GroupKFold(k).split(X, y, groups):
        if len(np.unique(y[tr])) < 2:
            continue
        oof[te] = _model().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return oof


def probe_auc(X, y, groups, n_splits=5, seed=0):
    """GroupKFold logistic regression -> out-of-fold ROC-AUC (+ per-feature single AUCs)."""
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y); groups = np.asarray(groups)
    oof = oof_scores(X, y, groups, n_splits)
    single = {}
    for j, n in enumerate(FEATURES):
        a = roc_auc_score(y, X[:, j]) if len(np.unique(X[:, j])) > 1 else 0.5
        single[n] = round(float(max(a, 1 - a)), 4)
    return {"probe_auc": round(float(roc_auc_score(y, oof)), 4), "single_feature_auc": single,
            "n": int(len(y)), "n_pos": int(np.sum(y)), "n_groups": int(len(np.unique(groups)))}


# ------------------------------------------------------------------------------------------------ run 3
def group_bootstrap_ci(y, scores, groups, n_boot=2000, seed=0, alpha=0.05):
    """95 % percentile CI of the ROC-AUC of fixed (out-of-fold) scores, resampling SOURCE PHOTOS (groups) with
    replacement, so photos that contribute two images (F and its own source A) move together."""
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y); s = np.asarray(scores); g = np.asarray(groups)
    ug = np.unique(g); idx = {u: np.flatnonzero(g == u) for u in ug}
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        take = np.concatenate([idx[u] for u in rng.choice(ug, len(ug), replace=True)])
        if len(np.unique(y[take])) < 2:
            continue
        vals.append(roc_auc_score(y[take], s[take]))
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)]) if vals else (np.nan, np.nan)
    return [round(float(lo), 4), round(float(hi), 4)], len(vals)


def probe_report(X, y, groups, gate=None, n_boot=2000, seed=0):
    """probe_auc + group-bootstrap 95 % CI. `gate` (e.g. 0.65): the approved rule is applied to the POINT
    estimate (unchanged); the CI is reported alongside and `ci_includes_gate` says whether the conclusion is
    statistically uncertain at this sample size."""
    from sklearn.metrics import roc_auc_score
    r = probe_auc(X, y, groups)
    oof = oof_scores(X, y, groups)
    ci, nb = group_bootstrap_ci(y, oof, groups, n_boot=n_boot, seed=seed)
    r.update(ci95=ci, n_boot=nb, oof_auc_check=round(float(roc_auc_score(y, oof)), 4))
    if gate is not None:
        r.update(gate=gate, point_status="PASS" if r["probe_auc"] <= gate else "FAIL",
                 ci_includes_gate=bool(ci[0] <= gate <= ci[1]))
    return r


def transfer_matrix(tables):
    """tables: {name: (X, y, groups)} with disjoint photos per name (e.g. one per generator, F vs its own A).
    Fit on one name, score every other -> AUC. Diagonal = out-of-fold AUC. High off-diagonal values mean
    the cue is SHARED across generators (shared components, family, or a generic generation trace);
    low ones mean generator-specific cues."""
    from sklearn.metrics import roc_auc_score
    names = list(tables)
    M = {}
    for a in names:
        Xa, ya, ga = tables[a]
        M[a] = {}
        m = _model().fit(Xa, ya) if len(np.unique(ya)) == 2 else None
        for b in names:
            Xb, yb, gb = tables[b]
            if a == b:
                M[a][b] = round(float(roc_auc_score(yb, oof_scores(Xb, yb, gb))), 4)
            elif m is not None and len(np.unique(yb)) == 2:
                M[a][b] = round(float(roc_auc_score(yb, m.predict_proba(Xb)[:, 1])), 4)
            else:
                M[a][b] = None
    return M
