"""Diagnostics for image-mask pairs that fail the primary validation rule.

Principle: a LARGE change outside the intended mask does NOT by itself mean the pair is
wrong. Fully regenerated inpainting re-synthesises the whole image, and generators (SDXL in
particular) apply global colour/tone shifts that can swamp the local edit in a raw
difference map. The diagnostics separate "global shift hides a correctly paired edit"
from "the mask does not belong to this image".

Measures (all against the intended mask; core = mask minus feathered rim):
  raw_auc         diff-to-mask pixel AUC of |edited - original| (max over RGB)
  shift           per-channel robust affine fit edited ~ gain*orig + offset on out-of-mask pixels
  corrected_auc   AUC after removing that global affine shift
  structural_auc  AUC of |grad(edited) - grad(orig)| (insensitive to smooth global shifts)
  highpass_auc    AUC of the difference after removing each image's local mean (sigma 8 px)
  candidates      AUC of every other same-size mask of the same photo covering a DIFFERENT region
                  (overlap coefficient < 0.5: other objects / categories) with the best evidence
                  measure. Masks of the same region (the other mask type of the same object,
                  e.g. segm inside its bbox) are reported as same_region_alternatives and do NOT
                  count against the pair (fix found in the 2026-11-19 dry run on real TGIF files).

Verdict (thresholds fixed 2026-11-19 BEFORE inspecting the 16 rejected test-pilot pairs):
  accept_shift_corrected  best of (corrected, structural, highpass) AUC >= 0.85 AND the intended
                          mask is the best candidate by >= 0.05 (or has no competitor)
  possible_mismatch       another candidate mask beats the intended one by >= 0.05
  unresolved              otherwise (stays quarantined)
"""
from __future__ import annotations
import cv2
import numpy as np

T_ALT, MARGIN = 0.85, 0.05


def _auc(score, label, n=150_000, seed=0):
    from sklearn.metrics import roc_auc_score
    label = np.asarray(label).ravel(); score = np.asarray(score, np.float32).ravel()
    if label.min() == label.max():
        return None
    idx = np.random.default_rng(seed).choice(label.size, min(label.size, n), replace=False)
    return float(roc_auc_score(label[idx], score[idx]))


def global_shift(edited, orig, outside, n=200_000, seed=0):
    """Per-channel least-squares fit edited = a*orig + b on (a subsample of) out-of-mask pixels,
    trimmed once to reduce the influence of residual local edits."""
    rng = np.random.default_rng(seed)
    ys, xs = np.nonzero(outside)
    if ys.size == 0:
        return np.ones(3), np.zeros(3)
    k = rng.choice(ys.size, min(ys.size, n), replace=False)
    a, b = np.ones(3), np.zeros(3)
    for c in range(3):
        o = orig[ys[k], xs[k], c].astype(np.float64); e = edited[ys[k], xs[k], c].astype(np.float64)
        A = np.vstack([o, np.ones_like(o)]).T
        coef = np.linalg.lstsq(A, e, rcond=None)[0]
        r = np.abs(e - A @ coef); keep = r <= np.percentile(r, 90)
        a[c], b[c] = np.linalg.lstsq(A[keep], e[keep], rcond=None)[0]
    return a, b


def _grad(x):
    g = cv2.cvtColor(x, cv2.COLOR_RGB2GRAY).astype(np.float32)
    return np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))


def evidence_maps(edited, orig):
    e = edited.astype(np.float32); o = orig.astype(np.float32)
    return {"raw": np.abs(e - o).max(2),
            "structural": np.abs(_grad(edited) - _grad(orig)),
            "highpass": np.abs((e - cv2.GaussianBlur(e, (0, 0), 8)) - (o - cv2.GaussianBlur(o, (0, 0), 8))).max(2)}


def diagnose(edited, orig, mask_gray, candidates=None):
    """candidates: {name: mask_gray} other same-size masks of the same photo (may be empty)."""
    hard = mask_gray >= 128
    soft = (mask_gray > 16) & (mask_gray < 240)
    outside = ~hard & ~soft
    a, b = global_shift(edited, orig, outside)
    corrected = np.clip(orig.astype(np.float32) * a + b, 0, 255)
    maps = evidence_maps(edited, orig)
    maps["corrected"] = np.abs(edited.astype(np.float32) - corrected).max(2)
    aucs = {f"{k}_auc": _auc(v, hard) for k, v in maps.items()}
    alt = [aucs[k] for k in ("corrected_auc", "structural_auc", "highpass_auc") if aucs[k] is not None]
    best_alt = max(alt) if alt else None
    best_key = max(("corrected", "structural", "highpass"), key=lambda k: aucs[f"{k}_auc"] or 0)
    cand, same_region = {}, {}
    for name, m in (candidates or {}).items():
        mh = m >= 128
        if m.shape != hard.shape or not mh.any() or np.array_equal(mh, hard):
            continue
        a_ = _auc(maps[best_key], mh)
        if a_ is None:                               # a mask covering the whole image has no AUC
            continue
        # overlap coefficient |A n B| / min(|A|, |B|): the other mask type of the SAME object
        # (segm inside its bbox) covers the same region -> not a competitor, reported separately
        ov = float((mh & hard).sum() / max(1, min(mh.sum(), hard.sum())))
        (same_region if ov >= 0.5 else cand)[name] = a_
    intended = aucs[f"{best_key}_auc"]
    best_other = max(cand.values()) if cand else None
    corr_out = maps["corrected"][outside]
    d = {**{k: (round(v, 4) if v is not None else None) for k, v in aucs.items()},
         "shift_gain": [round(float(x), 4) for x in a], "shift_offset": [round(float(x), 2) for x in b],
         "mean_abs_shift_out": round(float(np.abs(edited.astype(np.float32) - orig.astype(np.float32))[outside].mean()), 3) if outside.any() else None,
         "corrected_identical_out(<=2)": round(float((corr_out <= 2).mean()), 4) if corr_out.size else None,
         "best_alt_measure": best_key, "best_alt_auc": round(best_alt, 4) if best_alt is not None else None,
         "candidates_auc": {k: round(v, 4) for k, v in cand.items() if v is not None},
         "same_region_alternatives_auc": {k: round(v, 4) for k, v in same_region.items()},
         "best_competitor_auc": round(best_other, 4) if best_other is not None else None}
    if best_other is not None and intended is not None and best_other >= intended + MARGIN:
        d["verdict"] = "possible_mismatch"
    elif best_alt is not None and best_alt >= T_ALT and (best_other is None or intended >= best_other + MARGIN):
        d["verdict"] = "accept_shift_corrected"
    else:
        d["verdict"] = "unresolved"
    return d, maps


def review_sheet(edited, orig, mask_gray, maps, path, width=1280):
    """orig | edited | mask | raw diff | corrected diff, side by side (for human review)."""
    def norm(x):
        x = x.astype(np.float32); x = 255 * x / max(1.0, np.percentile(x, 99.5))
        return cv2.cvtColor(np.clip(x, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2RGB)
    tiles = [orig, edited, cv2.cvtColor(mask_gray, cv2.COLOR_GRAY2RGB), norm(maps["raw"]), norm(maps["corrected"])]
    h = 256
    tiles = [cv2.resize(t, (max(1, int(t.shape[1] * h / t.shape[0])), h), interpolation=cv2.INTER_AREA) for t in tiles]
    sheet = np.concatenate(tiles, 1)
    if sheet.shape[1] > width:
        sheet = cv2.resize(sheet, (width, int(sheet.shape[0] * width / sheet.shape[1])), interpolation=cv2.INTER_AREA)
    from PIL import Image
    Image.fromarray(sheet).save(path)
