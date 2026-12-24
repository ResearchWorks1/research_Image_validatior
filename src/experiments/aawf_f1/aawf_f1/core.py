"""AAWF-F1 core: frozen configuration (criteria, hypotheses, verdict rules), degradation conditions, the label-free
image-condition measurements, and deterministic source-grouped folds. EXPLORATORY PILOT; global detection only.

Design: docs/AAWF_FUSION_PILOT_DESIGN.md (v2, approved 2026-11-26 with final corrections).
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import re

import cv2
import numpy as np
from PIL import Image

from aawf_r3d8 import mitigation as M8

VERSION = "aawf_f1_v1"
SEEDS = [0, 1, 2]
VIEWS = ["Vg", "Vn"]
C_GRID = [0.01, 0.1, 1.0, 10.0]
LAMBDAS = [0.1, 1.0, 10.0, 100.0]
B = 2000
ALPHA = 0.05
DETECTORS = {"D1": ("TF", "clip"), "D2": ("TF", "dino"), "D3": ("TV", "clip")}
DET_NAMES = {"D1": "CLIP-F2", "D2": "DINO-F2", "D3": "CLIP-aligned"}
K_TRAIN = ["clean", "blur0.4", "blur0.8", "jpeg60", "jpeg80", "down0.5", "down0.75", "up1.5", "noise2", "noise4"]
K_UNK = ["blur0.6", "jpeg70", "down0.6", "noise3", "blur0.4+jpeg70", "down0.75+jpeg60", "noise2+jpeg80", "blur0.8+down0.75"]
FAMILIES = ["blur", "jpeg", "resample", "noise"]
STEP_ORDER = {"blur": 0, "resample": 1, "noise": 2, "jpeg": 3}
NOISE_SIGMAS = (2.0, 3.0, 4.0)
METHODS = ["M1", "M2", "M3", "M4", "M5", "M6", "M6r", "M7", "M8"]
ABLATIONS = ["M6noq", "M6swap"]
GATED = ["M5", "M6", "M6noq", "M7", "M8"]
MEAS_NAMES = ["log_lap_var", "log_tenengrad", "hf_ratio", "immerkaer_sigma", "log_blockiness", "dct_ac_zero_frac",
              "log_dct_hf_mean", "resample_peak_rows", "resample_peak_cols", "mscn_std", "mscn_kurt", "mscn_h_mean",
              "mscn_h_std", "mscn_v_mean", "mscn_v_std", "mscn_d_mean", "mscn_d_std"]

CRIT = {  # exact numbers (v2 + final corrections); every seed 0, 1, 2 must satisfy a criterion
    "A1": {"min_delta_auc": 0.020, "ci_lower_gt": 0.0},
    "A2": {"auc_superiority": 0.010, "wfpr_superiority": 0.050, "auc_noninferiority_ci_lower": -0.010,
           "wfpr_noninferiority_ci_upper": 0.020, "holm_required": True},
    "A3": {"max_wfpr": 0.10, "max_fpr_increase": 0.10, "min_wfpr_reduction_vs_best": 0.05},
    "A4": {"max_tpr_drop": 0.05, "min_condition_tpr": 0.50},
    "A5": {"auc_noninferiority_vs_M5": -0.010, "max_wfpr_unk": 0.15, "min_worst_auc_unk": 0.75},
    "A6": {"max_ece_pooled": 0.05, "max_ece_condition": 0.10, "max_brier_excess_vs_M5": 0.005},
    "A7": {"min_family_auc_per_class": 0.80, "max_class_gap": 0.10, "max_leakage_auc": 0.70, "max_swap_auc_loss": 0.020},
    "A8": {"min_conformal_coverage": 0.87, "min_decision_coverage": 0.70, "max_inconclusive": 0.30,
           "min_selective_accuracy": 0.95, "max_class_rejection": 0.40},
    "PI2": {"min_wfpr_reduction_vs_best": 0.05, "ci_upper_lt": 0.0},
    "DLR": {"max_fpr_increase": 0.10, "min_worst_auc": 0.75},
}

CONFIG = {
    "experiment": "AAWF-F1 first AI-aware attack-adaptive weighted fusion pilot", "version": VERSION,
    "status": "EXPLORATORY PILOT (primary investigation): global AI-generation detection only; no partial-edit claim; "
              "no verdict approves CP2, Phase 3, deployment or a change to the 0.65 F2 gate",
    "approved_by_user": "2026-11-26 (design v2 + final corrections)",
    "data": {"S": "R3-D9 training photos (119: SDXL 46, PixArt 39, SD3.5 34): every learned component, criterion and verdict",
             "C": "28 validation photos: EXPLORATORY SECOND LOOK ONLY (previously evaluated in R3-D9); never fitted, selected or tuned on",
             "X": "55 FLUX photos: exploratory only", "T": "28 test candidates: untouched (loader guard)",
             "E": "TGIF sd2-fr / sd2-sp (<= 40 each, training split): exploratory global-score illustration; no partial-edit claim; "
                  "sdxl-fr and ps-sp excluded"},
    "detectors": {k: {"contrast": v[0], "backbone": v[1], "name": DET_NAMES[k],
                      "S_out_of_fold": "recipe (view in Vg/Vn, C in C_GRID) RE-SELECTED inside every fold by grouped CV on that fold's "
                                       "training photos (R3-D9 grid and rule); trained on clean images; raw logit",
                      "C_X_E": "frozen R3-D9 model (freeze 042d144c...), verified with require_freeze"} for k, v in DETECTORS.items()},
    "leakage_controls": ["no R3-D9 out-of-fold file or tau is used for S", "recipe re-selection inside folds",
                         "all images, conditions and views of a photo share its fold", "automated canary test"],
    "conditions": {"K_train": K_TRAIN, "K_unk": K_UNK, "reserved_refused": ["blur sigma >= 1.0", "webp", "social chains"],
                   "order_inside_condition": "blur -> resample -> noise -> jpeg; then the R3-D9 view (crop/tile + JPEG q U[70,95])",
                   "blur": "cv2.GaussianBlur(ksize (0,0), sigma)", "down": "INTER_AREA to x k, INTER_CUBIC back to the original size",
                   "up": "INTER_CUBIC to x k, INTER_AREA back", "jpeg": "PIL quality q, 4:2:0",
                   "noise": "additive iid Gaussian, sigma in {2, 3, 4} grey levels on the 0-255 scale, per pixel and channel, float64, "
                            "np.rint, clip [0,255], uint8; rng = numpy default_rng(seed_of('aawf_f1_noise', group, condition)) with "
                            "seed_of = int(sha256('r3d8|aawf_f1_noise|<group>|<condition>')[:16], 16) mod 2^63: the SAME noise field "
                            "for every image type of a photo; exploratory only, loader.AugConfig unchanged",
                   "types": "A and F under every condition; A1 and V under K_train (secondary aligned-proxy task)"},
    "estimator": {"measurements": MEAS_NAMES, "model": "4 one-vs-rest LogisticRegression(C=1, StandardScaler) on K_train A and F images; "
                  "targets = applied families", "q_hat": FAMILIES,
                  "ood": "squared Mahalanobis (Ledoit-Wolf, standardised measurements); OOD if > 99th percentile of 4-fold cross-fitted "
                         "training distances; OOD inputs: M6, M6r, M7 fall back to M5 and use alpha 0.02"},
    "methods": {"M1": "D1 only", "M2": "D2 only", "M3": "D3 only", "M4": "mean of calibrated logits",
                "M5": "optimised fixed weights: f = b0 + sum_k softplus(a_k) z_k", "M6": "PRIMARY adaptive: f = b0 + sum_k softplus(a_k + B_k.q_hat) z_k (no q_hat main effect)",
                "M6r": "reliability-weighted: w_k ~ sum_c pi_c(q_hat) max(0, AUC_k(c) - 0.5), pi_c ~ exp(-|q_hat - proto_c|^2 / 0.1)",
                "M7": "M6 + disagreement main effects d = (|z1-z2|, sd(z), 1[sign z1 != sign z2])", "M8": "ORACLE (true family indicators): diagnostic only",
                "M6noq": "ablation: M6 with q_hat randomly permuted across images (condition information removed, capacity kept); "
                         "a constant q_hat would be identical to M5",
                "M6swap": "ablation: trained M6 applied with each image's q_hat swapped with its paired other-class image (same photo, condition)",
                "M6clean": "ablation: M6 vs M5 on clean images only",
                "BEST": "best single detector: highest pooled K_train AUC on the level-1 training data of the same fold (training-only selection)",
                "penalty": "mean weighted log-loss + (lambda / n_photos) * (||B||^2 + ||c||^2) + (0.001 / n_photos) * ||a||^2: lambda shrinks ONLY the adaptive gates B and disagreement terms c towards the fixed-weight solution; lambda in LAMBDAS by inner grouped CV log-loss (ties -> larger lambda); for M5 (no adaptive terms) lambda has no effect",
                "weights": "rows weighted so classes balance and conditions are equal", "calibration": "Platt per detector on level-1 training rows (K_train, A and F)"},
    "nesting": "outer 5 folds x inner 4 folds (level-1 data) x recipe-selection 4 folds; folds = rank of sha256('aawf_f1|<salt>|<group>') mod k",
    "operating_points": {"OP1": "tau = 95th percentile (numpy linear) of inner out-of-fold fused scores on authentic K_train images (5 % pooled FPR)",
                         "OP2": "threshold giving pooled TPR 0.80 on inner out-of-fold AI K_train images",
                         "OP3": "abstain when |p - 0.5| < delta; delta = 20th percentile of inner out-of-fold |p - 0.5| (80 % coverage target)",
                         "rule": "all selected on training data only; evaluation-set-derived operating points would be retrospective diagnostics "
                                 "(none are computed)"},
    "uncertainty": {"method": "Mondrian split-conformal, class x estimated condition family (clean if max q_hat < 0.5), nonconformity 1 - p(true class), "
                              "alpha 0.10 (OOD 0.02), one score per photo per cell, cells with < 20 photos fall back to class-only",
                    "decisions": "{AI} -> AI, {authentic} -> AUTHENTIC, both or empty -> INCONCLUSIVE",
                    "sensitivity": "also inconclusive when sign(z1) != sign(z2) and |z1 - z2| > inner out-of-fold 90th percentile",
                    "metrics": "empirical conformal coverage per class (true label in set) vs decision coverage (fraction decided); "
                               "selective accuracy; inconclusive rate; class-specific rejection; exact counts, Wilson and photo-bootstrap CIs",
                    "assumptions": "exchangeability across photos; correlated variants of a photo handled by one score per photo per cell; "
                                   "marginal (not per-variant) guarantee; no guarantee under shift (K_unk, FLUX, TGIF): empirical diagnostics only"},
    "criteria": CRIT,
    "criteria_text": {
        "A1": "AUC_pool(K_train)[m] - [BEST] >= 0.020 and bootstrap CI lower > 0",
        "A2": "MAIN M6 vs M5: (a) dAUC >= 0.010 and HF1 Holm-rejected, with non-inferiority wFPR(M6) - wFPR(M5) CI upper <= 0.020; "
              "or (b) wFPR(M5) - wFPR(M6) >= 0.050 and HF2 Holm-rejected, with non-inferiority dAUC CI lower >= -0.010",
        "A3": "wFPR(K_train)[m] <= 0.10; max_c FPR increase vs clean <= 0.10; wFPR[m] <= wFPR[BEST] - 0.05",
        "A4": "TPR_pool[m] >= TPR_pool[BEST] - 0.05 (and >= TPR_pool[M5] - 0.05 for M6); min_c TPR_c[m] >= 0.50",
        "A5": "K_unk: AUC_pool[M6] >= AUC_pool[M5] - 0.010 (for M6); wFPR(K_unk)[m] <= 0.15; worst-condition AUC(K_unk)[m] >= 0.75",
        "A6": "QUALIFYING: ECE <= 0.05 pooled K_train and <= 0.10 per condition; Brier[M6] <= Brier[M5] + 0.005",
        "A7": "per family, q_hat AUC >= 0.80 on authentic AND on AI images separately, class gap <= 0.10; leakage AUC (q_hat only, clean A vs F) <= 0.70; "
              "AUC[M6] - AUC[M6swap] <= 0.020 on clean and pooled; passing A7 is NOT proof that shortcut learning is eliminated",
        "A8": "QUALIFYING (M6, K_train): conformal coverage >= 0.87 per class; decision coverage >= 0.70; inconclusive <= 0.30; "
              "selective accuracy >= 0.95; per-class rejection <= 0.40",
        "PI1": "primary improvement 1 (discrimination): A1 passes for M5 or M6",
        "PI2": "primary improvement 2 (false positives): for M5 or M6, wFPR[m] <= wFPR[BEST] - 0.05 with CI upper of wFPR[m] - wFPR[BEST] < 0, and A4 passes",
        "PI3": "primary improvement 3 (adaptivity): A2 passes",
        "DLR": "PROVISIONAL exploratory only: FPR increase <= 0.10 for every K_train condition and worst-condition AUC >= 0.75; absolute FPR reported"},
    "hypotheses": {"HF1": "MAIN: AUC_pool(K_train)[M6] > [M5]", "HF2": "MAIN: wFPR(K_train)[M6] < [M5]",
                   "HF3": "AUC_pool(K_train)[M6] > [BEST]", "HF4": "log-loss[M7] < log-loss[M6]",
                   "test": "one-sided paired photo bootstrap, B 2000, seed 0; p = (1 + #{stat_b <= 0}) / (B + 1); p = max over seeds; Holm over 4, alpha 0.05"},
    "verdict": {"1": "ADAPTIVE FUSION SUPPORTED (pilot level): A2 and A7 pass, and A1, A3, A4, A5 pass for M6",
                "2": "FUSION SUPPORTED, ADAPTIVITY NOT SHOWN: rule 1 fails; A1, A3, A4, A5 pass for M5 or M6",
                "3": "PARTIAL: rules 1-2 fail; at least one of PI1, PI2, PI3 holds",
                "4": "NOT SUPPORTED: no primary improvement holds",
                "qualifiers": "A6 or A8 failing => no claim of reliable calibration or deployment readiness; DLR provisional; C and FLUX never change the verdict"},
    "statistics": {"bootstrap": "photo-level (all rows of a photo together), B 2000, seed 0, percentile 95 % CI, same resamples for every method",
                   "proportion_ci": "Wilson 95 %", "pooled_auc": "over all (A, F) rows of a condition set; fold-specific models pooled"},
    "safeguards": ["validation (28) and FLUX are exploratory second looks only; never used to tune",
                   "test candidates untouched; reserved conditions refused; TGIF sdxl-fr / ps-sp excluded",
                   "write-once freeze before C, X and TGIF", "the F2 gate stays 0.65; CP2 and Phase 3 NOT APPROVED",
                   "global detection only: no partial AI-edit detection claim", "passing A7 does not prove absence of shortcut learning"],
}


def config_json():
    return json.dumps(CONFIG, indent=1, sort_keys=True, default=str)


def config_sha256():
    return hashlib.sha256(config_json().encode()).hexdigest()


seed_of, rng_of = M8.seed_of, M8.rng_of


# ------------------------------------------------------------------------------------------------ conditions
_TOK = re.compile(r"^(blur|jpeg|down|up|noise)([0-9.]+)$")


def parse_condition(cond):
    """-> list of (family, op, value) in processing order. Refuses reserved / unknown conditions."""
    if cond == "clean":
        return []
    low = cond.lower()
    if "webp" in low or "social" in low:
        raise ValueError(f"reserved condition refused: {cond}")
    steps = []
    for tok in cond.split("+"):
        m = _TOK.match(tok)
        if not m:
            raise ValueError(f"unknown condition token: {tok}")
        op, val = m.group(1), float(m.group(2))
        if op == "blur":
            if not 0 < val < 1.0:
                raise ValueError(f"reserved or invalid blur sigma (>= 1.0 is reserved): {val}")
            fam = "blur"
        elif op == "jpeg":
            if not 1 <= val <= 100:
                raise ValueError(f"invalid jpeg quality {val}")
            fam = "jpeg"
        elif op == "down":
            if not 0 < val < 1:
                raise ValueError(f"invalid down factor {val}")
            fam = "resample"
        elif op == "up":
            if not 1 < val <= 1.5:
                raise ValueError(f"invalid up factor {val} (approved range <= 1.5)")
            fam = "resample"
        else:
            if val not in NOISE_SIGMAS:
                raise ValueError(f"noise sigma {val} not approved (only {NOISE_SIGMAS})")
            fam = "noise"
        steps.append((fam, op, val))
    fams = [s[0] for s in steps]
    if len(set(fams)) != len(fams):
        raise ValueError(f"a family appears twice: {cond}")
    return sorted(steps, key=lambda s: STEP_ORDER[s[0]])


def family_vector(cond):
    fams = {s[0] for s in parse_condition(cond)}
    return np.array([1.0 if f in fams else 0.0 for f in FAMILIES])


def degrade(img, cond, group):
    """Apply a condition to a uint8 RGB image. Class-independent: noise depends only on (group, condition)."""
    x = img
    for fam, op, v in parse_condition(cond):
        h, w = x.shape[:2]
        if op == "blur":
            x = cv2.GaussianBlur(x, (0, 0), v)
        elif op == "down":
            s = cv2.resize(x, (max(16, round(w * v)), max(16, round(h * v))), interpolation=cv2.INTER_AREA)
            x = cv2.resize(s, (w, h), interpolation=cv2.INTER_CUBIC)
        elif op == "up":
            s = cv2.resize(x, (round(w * v), round(h * v)), interpolation=cv2.INTER_CUBIC)
            x = cv2.resize(s, (w, h), interpolation=cv2.INTER_AREA)
        elif op == "noise":
            r = rng_of("aawf_f1_noise", group, cond)
            x = np.clip(np.rint(x.astype(np.float64) + r.normal(0.0, v, x.shape)), 0, 255).astype(np.uint8)
        elif op == "jpeg":
            buf = io.BytesIO(); Image.fromarray(np.ascontiguousarray(x)).save(buf, "JPEG", quality=int(v), subsampling=2)
            x = np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))
    return np.ascontiguousarray(x)


# ------------------------------------------------------------------------------------------------ label-free measurements
_IMM = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float64)


def _grey(img):
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float64) if img.ndim == 3 else img.astype(np.float64)


def _peak_ratio(sig2d, axis):
    p = np.abs(np.fft.rfft(sig2d - sig2d.mean(axis=axis, keepdims=True), axis=axis))
    p = p.mean(axis=1 - axis) if p.ndim == 2 else p
    n = len(p)
    lo = max(2, int(0.05 * 2 * (n - 1)))
    band = p[lo:]
    return float(np.log((band.max() + 1e-9) / (np.median(band) + 1e-9))) if len(band) > 3 else 0.0


def measure(img):
    """17 no-reference, label-free condition measurements of the RECEIVED image (before any view)."""
    g = _grey(img)
    H, W = g.shape
    lap = cv2.Laplacian(g, cv2.CV_64F)
    gx, gy = cv2.Sobel(g, cv2.CV_64F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_64F, 0, 1, ksize=3)
    P = np.abs(np.fft.fft2(g - g.mean())) ** 2
    fy, fx = np.meshgrid(np.fft.fftfreq(H), np.fft.fftfreq(W), indexing="ij")
    r = np.sqrt(fx ** 2 + fy ** 2) / 0.5
    hf = float(P[r > 0.5].sum() / max(P[r > 0].sum(), 1e-12))
    c = cv2.filter2D(g, cv2.CV_64F, _IMM)[1:-1, 1:-1]
    imm = float(math.sqrt(math.pi / 2) * np.abs(c).sum() / (6 * (W - 2) * (H - 2)))
    dh, dv = np.abs(np.diff(g, axis=1)), np.abs(np.diff(g, axis=0))
    bh = np.zeros(dh.shape[1], bool); bh[7::8] = True
    bv = np.zeros(dv.shape[0], bool); bv[7::8] = True
    blk = float(np.log(((dh[:, bh].mean() + dv[bv].mean()) / 2 + 1e-6) / ((dh[:, ~bh].mean() + dv[~bv].mean()) / 2 + 1e-6)))
    h8, w8 = (H // 8) * 8, (W // 8) * 8
    from scipy.fft import dctn
    blocks = g[:h8, :w8].reshape(h8 // 8, 8, w8 // 8, 8).transpose(0, 2, 1, 3)
    D = dctn(blocks - 128.0, axes=(2, 3), norm="ortho")
    uu, vv = np.meshgrid(np.arange(8), np.arange(8), indexing="ij")
    ac = D[..., (uu + vv) > 0]
    zf = float(np.mean(np.abs(ac) < 0.5))
    hfm = float(np.log(np.mean(np.abs(D[..., (uu + vv) >= 8])) + 1e-6))
    d2r = np.abs(g[:, 2:] - 2 * g[:, 1:-1] + g[:, :-2])
    d2c = np.abs(g[2:, :] - 2 * g[1:-1, :] + g[:-2, :])
    pr_rows, pr_cols = _peak_ratio(d2r, 1), _peak_ratio(d2c.T, 1)
    mu = cv2.GaussianBlur(g, (7, 7), 7 / 6)
    sd = np.sqrt(np.abs(cv2.GaussianBlur(g * g, (7, 7), 7 / 6) - mu * mu))
    m = (g - mu) / (sd + 1.0)
    from scipy.stats import kurtosis
    hm, vm, dm = m[:, :-1] * m[:, 1:], m[:-1] * m[1:], m[:-1, :-1] * m[1:, 1:]
    return np.array([np.log(lap.var() + 1e-6), np.log(np.mean(gx * gx + gy * gy) + 1e-6), hf, imm, blk, zf, hfm, pr_rows, pr_cols,
                     m.std(), float(kurtosis(m.ravel())), hm.mean(), hm.std(), vm.mean(), vm.std(), dm.mean(), dm.std()], float)


# ------------------------------------------------------------------------------------------------ folds
def folds(groups, k, salt):
    """Deterministic source-grouped folds over positions 0..n-1 (one photo per position).
    fold = rank of sha256('aawf_f1|<salt>|<group>') mod k. -> list of (train_positions, test_positions)."""
    n = len(groups)
    order = sorted(range(n), key=lambda i: hashlib.sha256(f"aawf_f1|{salt}|{groups[i]}".encode()).hexdigest())
    f = np.empty(n, int)
    for rank, i in enumerate(order):
        f[i] = rank % k
    idx = np.arange(n)
    return [(idx[f != j], idx[f == j]) for j in range(min(k, n))]
