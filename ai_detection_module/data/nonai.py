"""Matched NON-AI manipulations (class N) for Phase 2.

Each N image is made from the SAME original, at the SAME size, with the SAME
intended mask as one generative edit (class P), so mask shape/location, object,
image size and encoding cannot separate N from P -- only the fill mechanism differs.

Methods (all non-generative):
    telea       OpenCV fast-marching inpainting (Telea 2004)
    ns          OpenCV Navier-Stokes inpainting (Bertalmio et al. 2001)
    copy_move   same-shaped region copied from elsewhere in the SAME image
    splice      same-shaped region taken from ANOTHER real photo (same split, other source photo)

Blending: alpha = the intended mask's own soft values (TGIF PS masks are feathered);
binary masks get a light Gaussian feather (sigma 1.5 px). Pixels outside the alpha
support are bit-identical to the original. Labels: target region -> NON_AI_EDIT;
copy-move source region stays AUTHENTIC (genuine pixels; recorded as donor_mask).
"""
from __future__ import annotations
import hashlib

import cv2
import numpy as np

METHODS = ["telea", "ns", "copy_move", "splice"]


def _alpha(mask_gray):
    m = mask_gray.astype(np.float32) / 255.0
    soft = ((mask_gray > 16) & (mask_gray < 240)).mean() > 0.0005
    if not soft:
        m = cv2.GaussianBlur((mask_gray >= 128).astype(np.float32), (0, 0), 1.5)
    return np.clip(m, 0, 1)[..., None]


def _blend(fill, orig, alpha):
    out = alpha * fill.astype(np.float32) + (1 - alpha) * orig.astype(np.float32)
    out = np.clip(np.rint(out), 0, 255).astype(np.uint8)
    out[alpha[..., 0] == 0] = orig[alpha[..., 0] == 0]          # guarantee untouched outside
    return out


def inpaint_classical(orig, mask_gray, method="telea", radius=5):
    hard = (mask_gray >= 128).astype(np.uint8)
    hard = cv2.dilate(hard, np.ones((5, 5), np.uint8))           # cover the feathered rim too
    flag = cv2.INPAINT_TELEA if method == "telea" else cv2.INPAINT_NS
    bgr = cv2.cvtColor(orig, cv2.COLOR_RGB2BGR)
    fill = cv2.cvtColor(cv2.inpaint(bgr, hard * 255, radius, flag), cv2.COLOR_BGR2RGB)
    return _blend(fill, orig, _alpha(mask_gray)), None


def copy_move(orig, mask_gray, rng, tries=200):
    """Copy the content under a shifted copy of the mask onto the mask region."""
    H, W = mask_gray.shape
    hard = mask_gray >= 128
    ys, xs = np.nonzero(hard)
    if ys.size == 0:
        raise ValueError("empty mask")
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    guard = cv2.dilate(hard.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    for _ in range(tries):
        dy = int(rng.integers(-y0, H - y1)); dx = int(rng.integers(-x0, W - x1))
        if abs(dy) < 8 and abs(dx) < 8:
            continue
        src = np.zeros_like(hard); src[ys + dy, xs + dx] = True
        if (src & guard).any():
            continue                                   # source must not touch the target
        M = np.float32([[1, 0, -dx], [0, 1, -dy]])     # fill(p) = orig(p + d)
        fill = cv2.warpAffine(orig, M, (W, H), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT)
        return _blend(fill, orig, _alpha(mask_gray)), src.astype(np.uint8) * 255
    raise ValueError("no non-overlapping source position found (mask too large)")


def splice(orig, mask_gray, donor, rng):
    """Region from another real photo, resized to cover the target and placed under the mask."""
    H, W = mask_gray.shape
    dh, dw = donor.shape[:2]
    s = max(H / dh, W / dw)
    d = cv2.resize(donor, (max(W, int(round(dw * s))), max(H, int(round(dh * s)))), interpolation=cv2.INTER_AREA
                   if s < 1 else cv2.INTER_CUBIC)
    oy = int(rng.integers(0, d.shape[0] - H + 1)); ox = int(rng.integers(0, d.shape[1] - W + 1))
    fill = d[oy:oy + H, ox:ox + W]
    return _blend(fill, orig, _alpha(mask_gray)), None


def choose_method(sample_id: str) -> str:
    """Deterministic hash-based assignment, independent of processing order."""
    return METHODS[int(hashlib.md5(sample_id.encode()).hexdigest(), 16) % len(METHODS)]


def assign_methods(p_rows):
    """One method per matched P row such that rows sharing (original, mask) -- e.g. TGIF's
    3 variations -- get DIFFERENT methods (telea/ns are deterministic: the same method on
    the same original+mask would produce identical duplicate images)."""
    groups = {}
    for r in p_rows:
        groups.setdefault((r["orig_path"], r["mask_path"]), []).append(r)
    out = {}
    for key, rs in groups.items():
        start = int(hashlib.md5("|".join(key).encode()).hexdigest(), 16) % len(METHODS)
        for i, r in enumerate(sorted(rs, key=lambda x: (x.get("var_id", 0), x["sample_id"]))):
            out[r["sample_id"]] = METHODS[(start + i) % len(METHODS)]
    return out


def make_edit(method, orig, mask_gray, seed, donor=None):
    rng = np.random.default_rng(seed)
    if method in ("telea", "ns"):
        return inpaint_classical(orig, mask_gray, method)
    if method == "copy_move":
        return copy_move(orig, mask_gray, rng)
    if method == "splice":
        if donor is None:
            raise ValueError("splice needs a donor photo")
        return splice(orig, mask_gray, donor, rng)
    raise ValueError(method)
