"""AAWF-F2 core: frozen configuration (criteria P1-P8, hypotheses H1-H4, exact verdict rules), finite-sample thresholds,
cells, simplex grids and folds. EXPLORATORY PILOT on development data. Design: docs/AAWF_F2_ROBUST_FUSION_DESIGN.md (sec. 12 frozen spec)."""
from __future__ import annotations

import hashlib
import json

import numpy as np

from aawf_f1 import core as F1

VERSION = "aawf_f2_v1"
SEEDS = [0, 1, 2]
ALPHA = 0.10
ALPHA_CONS = 0.05
ALPHAS = [0.05, 0.075, 0.10, 0.125, 0.15]
B = 2000
K_TRAIN, K_UNK = list(F1.K_TRAIN), list(F1.K_UNK)
CELLS = ["clean", "smoothing", "jpeg", "noise"]
GRID_STEP = {2: 0.01, 3: 0.02}
GUARD = 0.005
SWEEPS = 5
KAPPAS = [0.0, 1.0, 2.0, 4.0]
DET_SETS = {"base": ["D1", "D2"], "all3": ["D1", "D2", "D3"], "d23": ["D2", "D3"], "d13": ["D1", "D3"]}
EST_VARIANTS = ["E1", "E2", "E3", "E4"]
LEAK_SELECT, LEAK_EVAL, LEAK_EVAL_CI = 0.65, 0.70, 0.75
OP_SIGMA = 0.6

CRIT = {"P1": {"max_wfpr": 0.10, "max_dfpr": 0.10, "min_wauc": 0.75, "min_tpr": 0.50},
        "P2": {"max_wfpr": 0.15, "min_wauc": 0.75, "min_tpr": 0.50},
        "P3": {"min_tpr_gain": 0.03, "max_wfpr_excess_ci_upper": 0.02, "min_auc_diff_ci_lower": -0.010, "holm": True},
        "P4": {"min_wfpr_reduction": 0.05, "ci_upper_lt": 0.0},
        "P5": {"min_tpr_gain": 0.05},
        "P6": {"max_leak": LEAK_EVAL, "max_leak_ci_upper": LEAK_EVAL_CI, "min_cell_acc": 0.70, "max_class_gap": 0.10, "max_swap_loss": 0.02},
        "P7": {"max_ece_pooled": 0.05, "max_ece_condition": 0.10, "max_brier_excess": 0.005},
        "P8": {"min_decision_coverage": 0.70, "min_selective_accuracy": 0.95, "max_inconclusive": 0.30, "max_class_rejection": 0.40,
               "min_conformal_coverage": 0.87, "risk_target": 0.05, "risk_conf": 0.95}}

CONFIG = {
    "experiment": "AAWF-F2 robustness-constrained adaptive weighted fusion (primary)", "version": VERSION,
    "status": "EXPLORATORY PILOT ON DEVELOPMENT DATA: the 119 training photos influenced earlier design decisions; no verdict approves CP2, "
              "Phase 3, deployment or a change of the 0.65 F2 gate; global detection only",
    "approved_by_user": "2026-11-26 (design v1 + final corrections; frozen spec = design sec. 12)",
    "inputs": {"features": "AAWF-F1 stored feature and measurement files (read-only, hash-verified against the F1 review record)",
               "level0": "F1 code and folds (aawf_f1.fusion.level0_cross / fit_detector); stage 0 requires exact equality with F1 S/zout",
               "C_X_E_level0": "frozen R3-D9 models (freeze 042d144c...)",
               "E4": "measurements of blur(x, sigma 0.6) computed in memory from existing images, identical for both classes; nothing overwritten"},
    "data": {"S": "119 training photos: development data (exploratory)", "C": "28 validation photos: exploratory second look",
             "X": "55 FLUX: exploratory", "T": "28 test candidates: untouched", "E": "TGIF sd2 illustration only; sdxl-fr / ps-sp excluded",
             "reserved": ["blur sigma >= 1.0", "webp", "social chains"]},
    "thresholds": {"rule": "AI if f >= tau; per condition k = floor(alpha * n_c); tau_c = nextafter(s_(k+1), +inf) with s sorted descending "
                           "(at most k training authentic flagged; ties never flagged)",
                   "ROB10": "max_c tau_c at alpha 0.10 (= 90th percentile)", "ROB05": "max_c tau_c at alpha 0.05 (95th percentile), same weights",
                   "POOL10": "the rule on pooled K_train authentic rows", "CELL10": "per estimated cell: max over true conditions within the cell "
                   "(conditions with < 10 rows use the cell-pooled rule; empty cell -> ROB10)", "F1-OP1": "F1 pooled numpy-linear 95th percentile",
                   "fitting": "inner out-of-fold (cross-fitted) fused scores of the outer-fold training photos"},
    "objectives": {"NP": "maximise pooled TPR at tau_ROB(w; alpha) over the simplex grid; tie-break TPR, min-condition TPR, pooled AUC, DINOv2 weight, grid order",
                   "grid": GRID_STEP, "RA": f"block-coordinate ascent over cells {CELLS}, <= {SWEEPS} sweeps, guard {GUARD}",
                   "F1-M5S": "simplex grid + unregularised logistic (s, b); condition-equal class-balanced log-loss",
                   "DRO-F": "min over grid w and (s, b) (Nelder-Mead from the logistic start) of max_c class-balanced log-loss",
                   "DRO-A": "per-cell w by coordinate descent on max_c loss with (s, b) of DRO-F, then one (s, b) refit",
                   "AN": "f = w2 z2 + w1 min(z1, z2 + kappa), kappa in {0, 1, 2, 4}, NP objective, tie-break smaller kappa",
                   "note": "discrete-grid optimum, not a continuous optimum"},
    "estimator": {"cells": CELLS, "true_cell_priority": "smoothing > noise > jpeg", "variants": {"E1": "17 measurements, A+F", "E2": "A only",
                  "E3": "screened: drop measurements with max(AUC, 1-AUC) > 0.60 clean A vs clean F inside the fold",
                  "E4": "M(x) - M(blur(x, 0.6)), A+F"}, "model": "multinomial LogisticRegression(C=1) on standardised inputs",
                  "selection": f"leakage (grouped OOF logistic on posteriors, clean A vs F) <= {LEAK_SELECT}; max class-balanced macro cell accuracy",
                  "not_evaluable": "no eligible variant in some outer fold -> adaptive arms not evaluable"},
    "criteria": CRIT,
    "hypotheses": {"H1": "TPR(RA) > TPR(RF) at ROB10", "H2": "wFPR(RF, ROB10) < wFPR(F1-M5, F1-OP1)", "H3": "TPR(RF) > TPR(R2) at ROB10",
                   "H4": "evaluation leakage < 0.70", "test": "one-sided paired photo bootstrap B 2000 seed 0; p = max over seeds; Holm over 4"},
    "verdict": {"0": "ADAPTIVE NOT EVALUABLE WITHOUT LEAKAGE (prefix) if no eligible estimator in some outer fold or P6 leakage fails",
                "1": "ROBUST ADAPTIVE SUPPORTED: P6, P1(RA), P2(RA), P3",
                "2": "THRESHOLD-ONLY SUFFICIENT: P1(RT), P2(RT)",
                "3": "ROBUST FIXED SUFFICIENT: some m in {RF, DRO-F, AN}: P1(m), P2(m), P4(m) or P5(m)",
                "4": "PARTIAL: P1(m) for some fused m or P3",
                "5": "NOT FEASIBLE (within the tested methods, detectors, grids and data; not a proof of impossibility)",
                "qualifiers": "P7/P8 failing -> no claim of reliable calibration/uncertainty; every verdict exploratory (development data)"},
    "safeguards": ["source-grouped nested procedures only", "no tuning on C, X or TGIF", "test candidates untouched", "reserved conditions refused",
                   "write-once freeze before C, X, E", "F2 gate 0.65 unchanged; CP2 / Phase 3 not approved"],
}


def config_json():
    return json.dumps(CONFIG, indent=1, sort_keys=True, default=str)


def config_sha256():
    return hashlib.sha256(config_json().encode()).hexdigest()


def folds(groups, k, salt):
    n = len(groups)
    order = sorted(range(n), key=lambda i: hashlib.sha256(f"aawf_f2|{salt}|{groups[i]}".encode()).hexdigest())
    f = np.empty(n, int)
    for r, i in enumerate(order):
        f[i] = r % k
    idx = np.arange(n)
    return [(idx[f != j], idx[f == j]) for j in range(min(k, n))]


# ------------------------------------------------------------------------------------------------ cells
def true_cell(cond):
    fams = {s[0] for s in F1.parse_condition(cond)}
    if fams & {"blur", "resample"}:
        return "smoothing"
    if "noise" in fams:
        return "noise"
    if "jpeg" in fams:
        return "jpeg"
    return "clean"


# ------------------------------------------------------------------------------------------------ thresholds (finite sample)
def tau_rule(scores, alpha):
    """tau such that at most floor(alpha n) of `scores` are >= tau; ties at the cut are never flagged."""
    s = np.sort(np.asarray(scores, float))[::-1]
    k = int(np.floor(alpha * len(s) + 1e-12))
    if k >= len(s):
        return -np.inf
    return float(np.nextafter(s[k], np.inf))


def tau_rob(f, y, cond, alpha, conds=None):
    conds = conds or K_TRAIN
    return max(tau_rule(f[(y == 0) & (cond == c)], alpha) for c in conds if np.any((y == 0) & (cond == c)))


def tau_pool(f, y, cond, alpha):
    return tau_rule(f[(y == 0) & np.isin(cond, K_TRAIN)], alpha)


def tau_cells(f, y, cond, cell, alpha):
    out = {}
    fallback = tau_rob(f, y, cond, alpha)
    for g in CELLS:
        m = (y == 0) & (cell == g) & np.isin(cond, K_TRAIN)
        if not m.any():
            out[g] = fallback
            continue
        ts = [tau_rule(f[m & (cond == c)], alpha) for c in K_TRAIN if np.sum(m & (cond == c)) >= 10]
        out[g] = max(ts) if ts else tau_rule(f[m], alpha)
    return out


def tau_rob_matrix(Fm, y, cond, alpha, conds=None):
    """Vectorised over columns of Fm (rows x P): per-column robust threshold."""
    conds = conds or K_TRAIN
    taus = []
    for c in conds:
        A = Fm[(y == 0) & (cond == c)]
        if len(A) == 0:
            continue
        k = int(np.floor(alpha * len(A) + 1e-12))
        kth = -np.partition(-A, k, axis=0)[k]
        taus.append(np.nextafter(kth, np.inf))
    return np.max(np.stack(taus), 0)


def simplex_grid(K, step=None):
    step = step or GRID_STEP[K]
    n = int(round(1 / step))
    if K == 2:
        a = np.arange(n + 1) / n
        return np.column_stack([a, 1 - a])
    pts = [(i / n, j / n, (n - i - j) / n) for i in range(n + 1) for j in range(n + 1 - i)]
    return np.array(pts)
