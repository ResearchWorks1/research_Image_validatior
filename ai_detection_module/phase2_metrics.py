"""Phase-2 evaluation metrics (three families + calibration), with source-grouped CIs.

Image classes: 0 A, 1 N, 2 P, 3 F.  Pixel classes: labels.py (255 = ignore).
Thresholds are ALWAYS chosen on validation data (threshold_at_fpr) and then applied
unchanged to test/external data.
"""
from __future__ import annotations
import numpy as np
from sklearn.metrics import (confusion_matrix, f1_score, balanced_accuracy_score,
                             roc_auc_score, precision_score, recall_score)

CLASSES = ["A", "N", "P", "F"]
AI_CLASSES = (2, 3)


# ----------------------------------------------------------------- thresholds
def threshold_at_fpr(y_neg_pos, score, target_fpr):
    """Smallest threshold whose FPR (negatives scored >= t) is <= target_fpr.
    Decision rule: positive if score >= t."""
    y = np.asarray(y_neg_pos, int); s = np.asarray(score, float)
    neg = np.sort(s[y == 0])[::-1]
    if neg.size == 0:
        raise ValueError("no negatives")
    k = int(np.floor(target_fpr * neg.size))          # number of negatives allowed above t
    if k >= neg.size:
        return float(neg[-1])
    t = np.nextafter(neg[k], np.inf)                   # strictly above the (k+1)-th highest negative
    return float(t)


def binary_at(y, s, t):
    y = np.asarray(y, int); p = (np.asarray(s, float) >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    return {"threshold": float(t), "n": int(len(y)), "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
            "accuracy": (tp + tn) / max(1, len(y)), "precision": tp / max(1, tp + fp),
            "recall_tpr": tp / max(1, tp + fn), "fpr": fp / max(1, fp + tn),
            "f1": 2 * tp / max(1, 2 * tp + fp + fn)}


def _auc(y, s):
    y = np.asarray(y)
    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else None


# ------------------------------------------------------- (a) image level
def image_level(y_true, proba, thresholds=None):
    """y_true in {0..3}; proba [n,4]. thresholds: {'manip':{'fpr1':t,'fpr5':t}, 'ai':{...}}
    from validation (if None, they are computed here -> only valid ON validation data)."""
    y = np.asarray(y_true, int); P = np.asarray(proba, float)
    pred = P.argmax(1)
    out = {"n": int(len(y)), "macro_f1": float(f1_score(y, pred, labels=[0, 1, 2, 3], average="macro", zero_division=0)),
           "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
           "per_class_precision": dict(zip(CLASSES, precision_score(y, pred, labels=[0, 1, 2, 3], average=None, zero_division=0).round(4).tolist())),
           "per_class_recall": dict(zip(CLASSES, recall_score(y, pred, labels=[0, 1, 2, 3], average=None, zero_division=0).round(4).tolist())),
           "confusion_rows_true_cols_pred": confusion_matrix(y, pred, labels=[0, 1, 2, 3]).tolist(),
           "ovr_auc": {c: _auc((y == i).astype(int), P[:, i]) for i, c in enumerate(CLASSES)}}
    tasks = {"manip": ((y != 0).astype(int), 1 - P[:, 0]),                       # manipulated vs authentic
             "ai": (np.isin(y, AI_CLASSES).astype(int), P[:, 2] + P[:, 3])}      # AI-involved vs not
    thr = thresholds or {}
    for name, (yb, sb) in tasks.items():
        th = thr.get(name) or {f"fpr{int(f*100)}": threshold_at_fpr(yb, sb, f) for f in (0.01, 0.05)}
        thr[name] = th
        out[name] = {"auc": _auc(yb, sb), **{k: binary_at(yb, sb, t) for k, t in th.items()}}
    # critical errors at the AI 1 %/5 % operating points
    for k, t in thr["ai"].items():
        ai_flag = (P[:, 2] + P[:, 3]) >= t
        out[f"critical_{k}"] = {"A_called_AI": float(ai_flag[y == 0].mean()) if (y == 0).any() else None,
                                "N_called_AI": float(ai_flag[y == 1].mean()) if (y == 1).any() else None}
    out["thresholds_used"] = thr
    return out


# ------------------------------------------------------- (b) attribution
def attribution(region_is_ai, region_ai_score, threshold=None, target_tpr=0.9):
    """Edited regions only: region_is_ai = 1 for AI (pixel class 2/3), 0 for non-AI (class 1).
    Reports AUC, and N->AI misattribution at a fixed AI recall (threshold from val if given)."""
    y = np.asarray(region_is_ai, int); s = np.asarray(region_ai_score, float)
    if threshold is None:
        pos = np.sort(s[y == 1])
        threshold = float(pos[int(np.floor((1 - target_tpr) * pos.size))]) if pos.size else 0.5
    b = binary_at(y, s, threshold)
    return {"auc": _auc(y, s), "threshold": threshold, "ai_recall": b["recall_tpr"],
            "misattribution_N_to_AI": b["fpr"], "n_ai": int(y.sum()), "n_non_ai": int((y == 0).sum())}


# ------------------------------------------------------- (c) localisation
def localization(prob_map, label_map, target_classes=(2,), threshold=0.5):
    """prob_map: HxW P(pixel in target classes); label_map: HxW labels.py classes.
    Ignore pixels (255) excluded. Returns pixel F1/IoU at the fixed threshold, pixel AUC and
    the per-image best-threshold F1 (optimistic upper bound, reported separately)."""
    lab = np.asarray(label_map); p = np.asarray(prob_map, float)
    valid = lab != 255
    gt = np.isin(lab, target_classes)[valid]; pr = p[valid]
    pred = pr >= threshold
    tp = int((pred & gt).sum()); fp = int((pred & ~gt).sum()); fn = int((~pred & gt).sum())
    f1 = 2 * tp / max(1, 2 * tp + fp + fn); iou = tp / max(1, tp + fp + fn)
    best = None
    if gt.any() and (~gt).any():
        order = np.argsort(-pr); g = gt[order]
        ctp = np.cumsum(g); cfp = np.cumsum(~g)
        f1s = 2 * ctp / (ctp + cfp + gt.sum())
        best = float(f1s.max())
    return {"f1": f1, "iou": iou, "pixel_auc": _auc(gt.astype(int), pr) if gt.any() and (~gt).any() else None,
            "best_threshold_f1_upper_bound": best, "gt_fraction": float(gt.mean()) if gt.size else 0.0}


# ------------------------------------------------------- (d) calibration
def calibration(y_true_binary, prob, bins=15):
    y = np.asarray(y_true_binary, float); p = np.clip(np.asarray(prob, float), 0, 1)
    edges = np.linspace(0, 1, bins + 1); ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi) if hi < 1 else (p >= lo) & (p <= hi)
        if m.any():
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return {"ece": float(ece), "brier": float(np.mean((p - y) ** 2))}


# ------------------------------------------------------- grouped bootstrap
def cluster_bootstrap(metric_fn, groups, *arrays, B=1000, seed=0, alpha=0.05):
    """95 % CI resampling SOURCE PHOTOS (all images of a group together)."""
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    idx_by = {g: np.where(groups == g)[0] for g in uniq}
    rng = np.random.default_rng(seed)
    point = metric_fn(*arrays)
    vals = []
    for _ in range(B):
        pick = rng.choice(uniq, uniq.size, replace=True)
        ii = np.concatenate([idx_by[g] for g in pick])
        try:
            v = metric_fn(*[np.asarray(a)[ii] for a in arrays])
        except ValueError:
            continue
        if v is not None:
            vals.append(v)
    lo, hi = (np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)]) if vals else (np.nan, np.nan))
    return {"point": point, "ci_low": float(lo), "ci_high": float(hi), "n_groups": int(uniq.size), "B_effective": len(vals)}
