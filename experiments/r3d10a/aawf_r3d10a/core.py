"""R3-D10-a core: frozen configuration (criteria L1-L8, hypotheses T1-T4, verdict rules), fixed-operator low-level feature
families (R1, R2, S1, F1, T1; D8 diagnostic only), crops, symmetric smoothness matching, conditions, grouped folds.
SUPPORTING investigation for AAWF; EXPLORATORY PILOT. Design: docs/PHASE2_R3D10_LOW_LEVEL_TRACE_DESIGN.md (v2 + final corrections)."""
from __future__ import annotations

import hashlib
import io
import json
import re

import cv2
import numpy as np
from PIL import Image
from scipy.stats import kurtosis, skew

from aawf_r3d8 import mitigation as M8

VERSION = "r3d10a_v1"
SEEDS = [0, 1, 2]
C_GRID = [0.01, 0.1, 1.0, 10.0]
B = 2000
N_PERM = 999
CROP, N_CROPS = 256, 4
SIGMA_GRID = [round(0.30 + 0.05 * i, 2) for i in range(11)]          # 0.30 .. 0.80
L3_CONDS = ["blur0.4", "blur0.8", "jpeg60", "jpeg80", "down0.5", "down0.75", "noise2", "noise4"]
PRIMARY_TRANSFER_GENS = ["pixart_sigma_512", "sd35_medium"]
FAMILIES = ["R1", "R2", "S1", "F1", "T1"]
DIAG = ["D8"]

CRIT = {
    "L1": {"min_auc": 0.75, "min_ci_lower": 0.65},
    "L2": {"min_auc_matched": 0.70, "min_ci_lower_matched": 0.55, "min_auc_original_on_matched": 0.60, "max_blur_fpr_increase": 0.10,
           "max_kernel_control_auc": 0.60, "min_matchable_photos": 80},
    "L3": {"min_auc": 0.70, "min_ci_lower": 0.55},
    "L4": {"min_auc": 0.75, "min_ci_lower": 0.60, "min_tpr": 0.40, "max_fpr": 0.10},
    "L5": {"min_decoder_auc": 0.65, "min_family_auc": 0.60},
    "L6": {"min_auc": 0.65, "max_fpr_increase": 0.10, "max_abs_fpr": 0.15},
    "L7": {"alpha": 0.01, "n_permutations": N_PERM},
    "L8": {"max_d8_excess": 0.05},
}

CONFIG = {
    "experiment": "R3-D10-a low-level forensic trace investigation (SUPPORTING; AAWF-F1 is primary)", "version": VERSION,
    "status": "EXPLORATORY PILOT: no verdict approves a CNN, CP2 or Phase 3, changes the 0.65 F2 gate, or states that a trace is generally useful",
    "approved_by_user": "2026-11-26 (design v2 + final corrections)",
    "data": {"S": "119 training photos (SDXL 46, PixArt 39, SD3.5 34): every fit, selection, threshold and criterion",
             "C": "28 validation photos: EXPLORATORY SECOND LOOK ONLY (seen in R3-D9)", "X": "55 FLUX photos: exploratory",
             "T": "28 test candidates: untouched", "E": "TGIF sd2-fr / sd2-sp (<= 40 each, training split): exploratory, isolated; sdxl-fr and ps-sp never used"},
    "types": {"A": "original COCO JPEG", "A1": "E1(dec A), source tables", "V": "VAE reconstruction (E1)", "Vp": "VAE reconstruction (lossless PNG)",
              "F_e1": "F2 (E1)", "F_master": "F2 at source geometry (PNG)", "F_native": "F2 native resolution (PNG)",
              "S_A": "E1(blur(dec A, sigma_A))", "S_V": "E1(blur(Vp, sigma_V))", "K_A2": "E1(blur(dec A, sigma_V)) kernel control",
              "A1b": "E1(blur(dec A, 0.8)) smoothness false-positive control"},
    "limitations_documented": ["no lossless authentic images exist: every comparison with a PNG is DIAGNOSTIC ONLY",
                               "SDXL F2 was downscaled (x0.488-0.625, INTER_AREA): its decoder trace is resampled, so SDXL is reported separately and "
                               "excluded from the primary transfer criterion (L4); SDXL F_native is a diagnostic only",
                               "period-8 measures (D8) share the JPEG grid period: diagnostic evidence only, never proof of JPEG independence"],
    "features": {"crops": "4 native-resolution 256x256 crops per image at positions that are multiples of 8, drawn from rng(seed_of('r3d10a', group, seed)), "
                          "identical for every type of a photo (F_native: independent positions); image score = mean crop logit",
                 "R1": "residuals of 1st-order (h, v), 2nd-order (h, v) and 3x3 KV kernels per RGB channel: log variance, skewness, kurtosis; "
                       "KV residual correlations R-G and G-B; luminance KV log variance",
                 "R2": "2nd-order horizontal + vertical residual of Y, q = 1, T = 2, 3rd-order co-occurrences, sign- and reversal-symmetrised, normalised",
                 "S1": "d = x - NN_up(NN_down(x, 2)) at phases (0,0) and (1,1) on Y: mean |d|, std, skewness, kurtosis, 16-bin histogram on [-8, 8]; "
                       "phase ratios; per-channel std at phase (0,0)",
                 "F1": "log power of the Y 2nd-order residual (4-neighbour Laplacian; the separable KV kernel would null the axis frequencies): 32 radial bins; log peak ratios at 1/2 and 1/4 cycles/pixel (h, v, diagonal). Period 8 excluded",
                 "T1": "32x32 patches: residual log variance, NPR magnitude, gradient energy; CV and IQR across patches; tercile means; rich/poor "
                       "(top vs bottom gradient tercile) log ratios; correlation of gradient and residual energy",
                 "D8": "DIAGNOSTIC ONLY: 8x8 block-DCT log variances (28 zig-zag coefficients), AC zero fraction, JPEG grid strength, period-8 peaks of the Laplacian residual spectrum",
                 "LL": "primary = R1 + R2 + S1 + F1 + T1; D8 never part of a claim; no data-driven feature selection; fixed bins and kernels"},
    "classifier": "crop rows; Pipeline(StandardScaler, LogisticRegression(C, class_weight='balanced', max_iter=5000)); C by inner grouped 4-fold CV "
                  "(image-level AUC; ties -> smaller C) inside outer grouped 5-fold CV; folds = rank of sha256('r3d10a|<salt>|<group>') mod k",
    "levels": {"L0": "as stored (A vs Vp; A vs F_master; A1 vs Vp): DIAGNOSTIC", "L1": "matched E1 (A1, V, F_e1): PRIMARY",
               "L1-S": "symmetric smoothness matching: both classes blurred (sigma >= 0.30) to h* = 0.95 x min(hf(A1), hf(V)) and re-encoded E1; "
                       "sigma = smallest grid value (0.30..0.80, step 0.05) with hf_ratio(E1 output) <= h*; photos not reachable on either side excluded and reported",
               "L2": "R3-D9 Vn view (native 224 crop + JPEG q U[70,95]); features on the whole 224 view", "L2g": "R3-D9 Vg view (512 tile); 4 quadrant crops",
               "L3": "approved condition then Vn: " + ", ".join(L3_CONDS)},
    "conditions": {"order": "blur -> resample -> noise -> jpeg", "noise": "additive iid Gaussian sigma {2, 4} grey levels (0-255), per pixel and channel, float64, "
                   "rint, clip [0, 255]; rng = default_rng(seed_of('r3d10a_noise', group, condition)): the SAME field for every type of a photo; exploratory only, "
                   "loader.AugConfig unchanged", "reserved_refused": ["blur sigma >= 1.0", "webp", "social chains"]},
    "threshold": "tau = 95th percentile (numpy linear) of inner out-of-fold A1 image scores of the outer fold's training photos (5 % FPR operating point)",
    "permutation": f"L7: statistic = grouped 5-fold OOF AUC of LL at L1 with C fixed to the modal C of M1's outer folds; null = {N_PERM} permutations "
                   "swapping the A1/V labels WITHIN a photo independently with p = 0.5 (grouping and folds unchanged); "
                   "p = (1 + #{null >= observed}) / (N + 1) (finite-sample correction; resolution 1/(N+1))",
    "criteria": CRIT,
    "criteria_text": {
        "L1": "M1 (A1 vs V, L1) AUC >= 0.75 and photo-bootstrap CI lower >= 0.65",
        "L2": "M2b (matched pairs) AUC >= 0.70, CI lower >= 0.55; M2a (L1 model on matched pairs) AUC >= 0.60; M3 FPR increase (A1b vs A1 at tau) <= 0.10; "
              "M2c kernel control AUC <= 0.60 (else INCONCLUSIVE); >= 80 matchable photos (else INCONCLUSIVE); unmatched photos, matching rates and "
              "selection-bias comparisons reported",
        "L3": "M4 at L2 (Vn): AUC >= 0.70 and CI lower >= 0.55 (L2g reported)",
        "L4": "M5 at L1 on PixArt + SD3.5 photos: A1 vs F_e1 AUC >= 0.75, CI lower >= 0.60, TPR at tau >= 0.40 and absolute FPR (A1) at tau <= 0.10; "
              "SDXL reported separately (resampled), never required",
        "L5": "M6: held-out-decoder A1-vs-V AUC >= 0.65 for each of SDXL, PixArt, SD3.5; M6f: both architecture-family directions >= 0.60",
        "L6": "M7: each of 8 approved conditions: A1-vs-V AUC >= 0.65, FPR increase on A1 <= 0.10, absolute FPR <= 0.15",
        "L7": "observed L1 statistic beats the grouped permutation null: p <= 0.01",
        "L8": "AUC(D8 alone) - AUC(LL) <= 0.05 at L1 (diagnostic evidence only; never proof of JPEG independence)"},
    "hypotheses": {"T1": "M1 AUC > 0.5", "T2": "M2b AUC > 0.5", "T3": "M5 (PixArt + SD3.5, L1) A1 vs F_e1 AUC > 0.5", "T4": "M4 (Vn) AUC > 0.5",
                   "test": "one-sided paired photo bootstrap B 2000; p = (1 + #{AUC_b <= 0.5}) / (B + 1); p = max over crop seeds; Holm over 4, alpha 0.05"},
    "verdict": {"1": "TRACE SUPPORTED (pilot level): L1, L2, L3, L4, L7, L8 pass; qualified as DECODER-DEPENDENT if L5 fails and DEGRADATION-SENSITIVE if L6 fails",
                "2": "TRACE PARTIAL: L1, L2, L7, L8 pass; L3 and/or L4 fail (named); same qualifiers",
                "3": "TRACE NOT SUPPORTED otherwise; sub-labels SMOOTHNESS-CONFOUNDED (L1 pass, L2 fail), JPEG-CONFOUNDED (L8 fail), INCONCLUSIVE CONTROL (L2 inconclusive)",
                "note": "a detected low-level trace does NOT automatically justify a production CNN; no verdict states a trace is generally useful"},
    "every_seed": "criteria with random crops/views must pass for every seed 0, 1, 2",
    "safeguards": ["matched encoding primary; lossless comparisons diagnostic", "source grouping in every fold, bootstrap and permutation",
                   "write-once freeze before C, X and TGIF", "validation and FLUX exploratory second looks only", "test candidates untouched",
                   "reserved conditions refused; TGIF sdxl-fr / ps-sp never used", "AEROBLADE-style follow-up NOT part of this experiment"],
}


def config_json():
    return json.dumps(CONFIG, indent=1, sort_keys=True, default=str)


def config_sha256():
    return hashlib.sha256(config_json().encode()).hexdigest()


seed_of, rng_of = M8.seed_of, M8.rng_of


def folds(groups, k, salt):
    n = len(groups)
    order = sorted(range(n), key=lambda i: hashlib.sha256(f"r3d10a|{salt}|{groups[i]}".encode()).hexdigest())
    f = np.empty(n, int)
    for rank, i in enumerate(order):
        f[i] = rank % k
    idx = np.arange(n)
    return [(idx[f != j], idx[f == j]) for j in range(min(k, n))]


# ------------------------------------------------------------------------------------------------ conditions
_TOK = re.compile(r"^(blur|jpeg|down|noise)([0-9.]+)$")


def degrade(img, cond, group):
    if cond == "clean":
        return img
    if "webp" in cond or "social" in cond:
        raise ValueError(f"reserved condition refused: {cond}")
    m = _TOK.match(cond)
    if not m:
        raise ValueError(f"unknown condition {cond}")
    op, v = m.group(1), float(m.group(2))
    h, w = img.shape[:2]
    if op == "blur":
        if not 0 < v < 1.0:
            raise ValueError(f"reserved or invalid blur sigma {v}")
        return cv2.GaussianBlur(img, (0, 0), v)
    if op == "down":
        s = cv2.resize(img, (max(16, round(w * v)), max(16, round(h * v))), interpolation=cv2.INTER_AREA)
        return cv2.resize(s, (w, h), interpolation=cv2.INTER_CUBIC)
    if op == "noise":
        if v not in (2.0, 4.0):
            raise ValueError(f"noise sigma {v} not approved for R3-D10-a")
        r = rng_of("r3d10a_noise", group, cond)
        return np.clip(np.rint(img.astype(np.float64) + r.normal(0.0, v, img.shape)), 0, 255).astype(np.uint8)
    buf = io.BytesIO(); Image.fromarray(np.ascontiguousarray(img)).save(buf, "JPEG", quality=int(v), subsampling=2)
    return np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))


# ------------------------------------------------------------------------------------------------ crops
def crop_positions(h, w, group, seed, salt="r3d10a", n=N_CROPS, size=CROP):
    r = rng_of(salt, group, seed)
    ys = (np.arange(0, max(h - size, 0) + 1, 8)); xs = (np.arange(0, max(w - size, 0) + 1, 8))
    return [(int(r.choice(ys)), int(r.choice(xs))) for _ in range(n)]


def crops(img, pos, size=CROP):
    return [img[y:y + size, x:x + size] for y, x in pos]


# ------------------------------------------------------------------------------------------------ feature families
_K1H = np.array([[0, 0, 0], [0, -1, 1], [0, 0, 0]], np.float64)
_K2H = np.array([[0, 0, 0], [1, -2, 1], [0, 0, 0]], np.float64)
_KV = np.array([[-1, 2, -1], [2, -4, 2], [-1, 2, -1]], np.float64) / 4.0
_LAP = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], np.float64)   # spectra: non-zero response on the axes (KV is separable and nulls them)


def _res(x, k):
    return cv2.filter2D(x, cv2.CV_64F, k, borderType=cv2.BORDER_REFLECT)[2:-2, 2:-2]


def _mom(r):
    r = r.ravel()
    return [float(np.log(r.var() + 1e-6)), float(skew(r)), float(np.clip(kurtosis(r), -50, 500))]


def _Y(rgb):
    return rgb.astype(np.float64) @ np.array([0.299, 0.587, 0.114])


def f_R1(rgb):
    out = []
    ch = [rgb[..., c].astype(np.float64) for c in range(3)]
    kv = []
    for x in ch:
        r1 = np.concatenate([_res(x, _K1H).ravel(), _res(x, _K1H.T).ravel()])
        r2 = np.concatenate([_res(x, _K2H).ravel(), _res(x, _K2H.T).ravel()])
        r3 = _res(x, _KV); kv.append(r3.ravel())
        out += _mom(r1) + _mom(r2) + _mom(r3)
    out += [float(np.corrcoef(kv[0], kv[1])[0, 1]), float(np.corrcoef(kv[1], kv[2])[0, 1]), float(np.log(_res(_Y(rgb), _KV).var() + 1e-6))]
    return np.nan_to_num(np.array(out))


_TRIP = None


def _triplet_index():
    global _TRIP
    if _TRIP is None:
        vals = range(-2, 3); canon = {}
        for a in vals:
            for b in vals:
                for c in vals:
                    t = (a, b, c); key = min(t, tuple(-v for v in t), t[::-1], tuple(-v for v in t[::-1]))
                    canon[t] = key
        keys = sorted(set(canon.values())); pos = {k: i for i, k in enumerate(keys)}
        lut = np.zeros(125, int)
        for (a, b, c), k in canon.items():
            lut[(a + 2) * 25 + (b + 2) * 5 + (c + 2)] = pos[k]
        _TRIP = (lut, len(keys))
    return _TRIP


def f_R2(rgb):
    lut, nk = _triplet_index()
    y = _Y(rgb); h = np.zeros(nk)
    for r in (_res(y, _K2H), _res(y, _K2H.T).T):
        q = np.clip(np.rint(r), -2, 2).astype(int) + 2
        code = q[:, :-2] * 25 + q[:, 1:-1] * 5 + q[:, 2:]
        h += np.bincount(lut[code.ravel()], minlength=nk)
    return h / h.sum()


def _npr(x, phase):
    if phase == 0:
        rep = x[0::2, 0::2]
    else:
        rep = x[1::2, 1::2]
    up = np.repeat(np.repeat(rep, 2, 0), 2, 1)
    H, W = min(x.shape[0], up.shape[0]), min(x.shape[1], up.shape[1])
    return (x[:H, :W] - up[:H, :W])


_EDGES = np.linspace(-8, 8, 17)


def f_S1(rgb):
    y = _Y(rgb); out = []; st = []
    hist = np.zeros(16)
    for ph in (0, 1):
        d = _npr(y, ph).ravel()
        st.append((np.abs(d).mean(), d.std(), float(np.clip(kurtosis(d), -50, 500))))
        out += [np.abs(d).mean(), d.std(), float(skew(d)), st[-1][2]]
        hist += np.histogram(np.clip(d, -8, 8), _EDGES)[0]
    out += list(hist / hist.sum())
    out += [np.log((st[0][0] + 1e-6) / (st[1][0] + 1e-6)), np.log((st[0][1] + 1e-6) / (st[1][1] + 1e-6)), st[0][2] - st[1][2]]
    out += [float(_npr(rgb[..., c].astype(np.float64), 0).std()) for c in range(3)]
    return np.nan_to_num(np.array(out, float))


def _spectrum(r):
    P = np.abs(np.fft.fft2(r - r.mean())) ** 2
    return P


def _peak(P, fy, fx):
    H, W = P.shape
    yy, xx = int(round(fy * H)) % H, int(round(fx * W)) % W
    v = P[yy, xx]
    nb = [P[(yy + dy) % H, (xx + dx) % W] for dy in (-2, -1, 1, 2) for dx in (-2, -1, 1, 2)]
    return float(np.log((v + 1e-9) / (np.mean(nb) + 1e-9)))


def f_F1(rgb):
    r = _res(_Y(rgb), _LAP); P = _spectrum(r)
    H, W = P.shape
    fy, fx = np.meshgrid(np.fft.fftfreq(H), np.fft.fftfreq(W), indexing="ij")
    rad = np.sqrt(fx ** 2 + fy ** 2) / np.sqrt(0.5)
    b = np.minimum((rad * 32).astype(int), 31)
    radial = np.bincount(b.ravel(), P.ravel(), 32) / np.maximum(np.bincount(b.ravel(), minlength=32), 1)
    out = list(np.log(radial + 1e-9))
    out += [_peak(P, 0, 0.5), _peak(P, 0.5, 0), _peak(P, 0.5, 0.5), _peak(P, 0, 0.25), _peak(P, 0.25, 0), _peak(P, 0.25, 0.25)]
    return np.array(out)


def f_T1(rgb):
    y = _Y(rgb); r = _res(y, _KV)
    gx, gy = cv2.Sobel(y, cv2.CV_64F, 1, 0), cv2.Sobel(y, cv2.CV_64F, 0, 1)
    ge = gx * gx + gy * gy
    P = 32; H, W = (r.shape[0] // P) * P, (r.shape[1] // P) * P
    if H == 0 or W == 0:
        return np.zeros(15)
    re_ = np.log(r[:H, :W].reshape(H // P, P, W // P, P).var((1, 3)).ravel() + 1e-6)
    d = np.abs(_npr(y, 0))[:H, :W]
    npr = d.reshape(H // P, P, W // P, P).mean((1, 3)).ravel()
    g = np.log(ge[2:2 + H, 2:2 + W].reshape(H // P, P, W // P, P).mean((1, 3)).ravel() + 1e-6)
    cv = lambda v: float(v.std() / (abs(v.mean()) + 1e-6))
    iqr = lambda v: float(np.subtract(*np.percentile(v, [75, 25])))
    t = np.quantile(g, [1 / 3, 2 / 3]); lo, mid, hi = g <= t[0], (g > t[0]) & (g <= t[1]), g > t[1]
    m = lambda v, s: float(v[s].mean()) if s.any() else 0.0
    out = [cv(re_), iqr(re_), cv(npr), iqr(npr), m(re_, lo), m(re_, mid), m(re_, hi), m(npr, lo), m(npr, mid), m(npr, hi),
           m(re_, hi) - m(re_, lo), float(np.log((m(npr, hi) + 1e-6) / (m(npr, lo) + 1e-6))),
           float(np.corrcoef(g, re_)[0, 1]) if len(g) > 2 else 0.0, float(np.corrcoef(g, npr)[0, 1]) if len(g) > 2 else 0.0, float(re_.mean())]
    return np.nan_to_num(np.array(out))


_ZZ = sorted(((u, v) for u in range(8) for v in range(8) if (u, v) != (0, 0)), key=lambda t: (t[0] + t[1], t[0]))[:28]


def f_D8(rgb):
    from scipy.fft import dctn
    y = _Y(rgb); H, W = (y.shape[0] // 8) * 8, (y.shape[1] // 8) * 8
    Bk = y[:H, :W].reshape(H // 8, 8, W // 8, 8).transpose(0, 2, 1, 3)
    D = dctn(Bk - 128.0, axes=(2, 3), norm="ortho")
    out = [float(np.log(D[..., u, v].var() + 1e-6)) for u, v in _ZZ]
    ac = np.concatenate([D[..., u, v].ravel() for u, v in _ZZ])
    out.append(float(np.mean(np.abs(ac) < 0.5)))
    dh, dv = np.abs(np.diff(y, axis=1)), np.abs(np.diff(y, axis=0))
    out.append(float(((dh[:, 7::8].mean() + dv[7::8, :].mean()) / 2) / ((dh.mean() + dv.mean()) / 2 + 1e-6)))
    P = _spectrum(_res(y, _LAP))
    out += [_peak(P, 0, 0.125), _peak(P, 0.125, 0), _peak(P, 0.125, 0.125)]
    return np.array(out)


FAMILY_FN = {"R1": f_R1, "R2": f_R2, "S1": f_S1, "F1": f_F1, "T1": f_T1, "D8": f_D8}


def features(rgb_crop):
    """-> dict family -> vector for one crop (or a whole small view)."""
    return {k: fn(rgb_crop) for k, fn in FAMILY_FN.items()}


def family_dims():
    x = np.random.default_rng(0).integers(0, 255, (CROP, CROP, 3)).astype(np.uint8)
    return {k: len(v) for k, v in features(x).items()}


# ------------------------------------------------------------------------------------------------ smoothness matching
def hf_ratio(rgb):
    from ai_detection_module.data import probe
    return float(probe.features(rgb)[6])


def match_sigmas(decA, Vp, e1):
    """Symmetric matching. e1: function rgb -> E1-encoded rgb (source tables). Returns dict with sigma_A, sigma_V (or None),
    target h*, the hf values, and the matched images S_A, S_V and the kernel control K_A2."""
    hA1, hV = hf_ratio(e1(decA)), hf_ratio(e1(Vp))
    target = 0.95 * min(hA1, hV)

    def find(x):
        for s in SIGMA_GRID:
            y = e1(cv2.GaussianBlur(x, (0, 0), s))
            if hf_ratio(y) <= target:
                return s, y
        return None, None
    sA, SA = find(decA); sV, SV = find(Vp)
    rec = {"hf_A1": hA1, "hf_V": hV, "target": target, "sigma_A": sA, "sigma_V": sV, "matched": sA is not None and sV is not None}
    imgs = {}
    if rec["matched"]:
        imgs = {"S_A": SA, "S_V": SV, "K_A2": e1(cv2.GaussianBlur(decA, (0, 0), sV))}
    return rec, imgs
