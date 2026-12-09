"""SD1: identify how TGIF produced its "original" images from COCO val2017, and E2: apply the identified
processing to any image (COCO-train sources and F2 alike).

Why: run 2 found that COCO-train photos (OpenSDI reals) are separable from TGIF originals (probe 0.76 after
matched preprocessing). TGIF originals are PNGs at 512x512 or 1024 px long side, made from 640-px COCO JPEGs,
so they carry an upscaling/resampling signature that our COCO-train sources lack. If the processing can be
identified, applying it to both A and F2 (E2) removes that dataset cue by construction - which the probe then
has to confirm.

Methodology
  * For each (TGIF original, COCO val2017 original of the same id) pair, every candidate transform is applied
    to the COCO image and compared with the TGIF file (PSNR, after matching size):
      long-side resize to the TGIF long side   x  {PIL nearest/bilinear/bicubic/lanczos, cv2 area/linear/cubic/lanczos4}
      square 512: {squash, centre-crop-then-resize}  x  the same interpolations
  * The best candidate per pair and the median PSNR per candidate across pairs are reported. A spec is
    accepted as "identified" only if one candidate wins on most pairs with a clear PSNR margin - otherwise
    E2 is reported as unidentified rather than guessed.
Inputs: lists of (tgif_path, coco_path). Outputs: fit report; `apply(rgb, spec)`.
"""
from __future__ import annotations
import collections

import cv2
import numpy as np
from PIL import Image

PIL_INTERP = {"pil_nearest": Image.NEAREST, "pil_bilinear": Image.BILINEAR, "pil_bicubic": Image.BICUBIC, "pil_lanczos": Image.LANCZOS}
CV2_INTERP = {"cv2_area": cv2.INTER_AREA, "cv2_linear": cv2.INTER_LINEAR, "cv2_cubic": cv2.INTER_CUBIC, "cv2_lanczos4": cv2.INTER_LANCZOS4}
INTERPS = [*PIL_INTERP, *CV2_INTERP]


def _resize(rgb, w, h, interp):
    if interp in PIL_INTERP:
        return np.asarray(Image.fromarray(rgb).resize((w, h), PIL_INTERP[interp]))
    return cv2.resize(rgb, (w, h), interpolation=CV2_INTERP[interp])


def apply(rgb, spec):
    """spec: {"kind": "long_side", "size": 1024, "interp": ...} or {"kind": "square", "size": 512, "mode": "squash"|"center_crop", "interp": ...}."""
    h, w = rgb.shape[:2]
    if spec["kind"] == "long_side":
        s = spec["size"] / max(h, w)
        return _resize(rgb, int(round(w * s)), int(round(h * s)), spec["interp"])
    if spec["mode"] == "center_crop":
        m = min(h, w); t, l = (h - m) // 2, (w - m) // 2
        rgb = rgb[t:t + m, l:l + m]
    return _resize(rgb, spec["size"], spec["size"], spec["interp"])


def candidates(tgif_shape):
    H, W = tgif_shape[:2]
    if H == W:
        return [{"kind": "square", "size": W, "mode": m, "interp": i} for m in ("squash", "center_crop") for i in INTERPS]
    return [{"kind": "long_side", "size": max(H, W), "interp": i} for i in INTERPS]


def psnr(a, b):
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 99.0 if mse == 0 else 10 * np.log10(255 ** 2 / mse)


def spec_name(s):
    return f"{s['kind']}{s['size']}" + (f"_{s['mode']}" if s["kind"] == "square" else "") + f"_{s['interp']}"


def fit_pair(tgif_rgb, coco_rgb):
    res = []
    for s in candidates(tgif_rgb.shape):
        y = apply(coco_rgb, s)
        if y.shape != tgif_rgb.shape:
            res.append((spec_name(s), s, None)); continue
        res.append((spec_name(s), s, round(psnr(y, tgif_rgb), 2)))
    return res


def fit(pairs, min_win_share=0.6, min_margin_db=1.0):
    """pairs: [(tgif_rgb, coco_rgb)]. Groups by TGIF size kind (square vs long side) and reports per group."""
    by_kind = collections.defaultdict(list)
    for t, c in pairs:
        by_kind["square" if t.shape[0] == t.shape[1] else "long_side"].append(fit_pair(t, c))
    out = {}
    for kind, fits in by_kind.items():
        wins, vals, specs = collections.Counter(), collections.defaultdict(list), {}
        for f in fits:
            ok = [(n, s, p) for n, s, p in f if p is not None]
            for n, s, p in ok:
                vals[n].append(p); specs[n] = s
            if ok:
                wins[max(ok, key=lambda x: x[2])[0]] += 1
        med = {n: round(float(np.median(v)), 2) for n, v in vals.items()}
        ranked = sorted(med, key=lambda n: -med[n])
        best = ranked[0] if ranked else None
        margin = round(med[ranked[0]] - med[ranked[1]], 2) if len(ranked) > 1 else None
        share = round(wins[best] / max(1, len(fits)), 3) if best else 0
        identified = bool(best and share >= min_win_share and (margin is None or margin >= min_margin_db))
        out[kind] = {"pairs": len(fits), "best": best, "best_spec": specs.get(best), "best_median_psnr_db": med.get(best),
                     "margin_to_second_db": margin, "win_share": share, "identified": identified,
                     "median_psnr_by_candidate": dict(sorted(med.items(), key=lambda kv: -kv[1])[:8]),
                     "rule": f"identified if the best candidate wins >= {min_win_share:.0%} of pairs and leads by >= {min_margin_db} dB"}
    return out
