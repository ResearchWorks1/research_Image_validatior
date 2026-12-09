"""AAWF-F3 T1/T2 reproduction checks (design v5 §6.1a). Pure comparisons on arrays and stored F2 outputs; no model fitting.

Targets (read-only): F1 S/zout_s*.npz (T1), F2 S/recs_s*.json, S/flat_s*.npz, S_results.json (T2).
V1 numerical ROB10 anchor | V2 independent tau05 recomputation | V3 decision-implied interval | V4 decisions + counts.
Decision agreement BOUNDS a threshold to an interval; it never determines its numerical value.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from aawf_f3 import core as K


# ------------------------------------------------------------------------------------------------ stored targets
def f2_targets(seed):
    S = K.F2_DIR / "S"
    flat = np.load(K.guard_path(S / f"flat_s{seed}.npz"))
    recs = json.loads(K.guard_path(S / f"recs_s{seed}.json").read_text(encoding="utf-8"))
    res = json.loads(K.guard_path(K.F2_DIR / "S_results.json").read_text(encoding="utf-8"))["seeds"][str(seed)]["metrics"]
    keep = ["pos", "cond", "y", "fold", "scores|RF@0.05", "scores|RF", "dec|RF@0.05|ROB05", "dec|RF|ROB05", "dec|RF|ROB10", "dec|RF@0.05|ROB10"]
    return {"flat": {k: flat[k] for k in keep},
            "weights": {o: {m: rec["weights"][m]["w"] for m in ("RF@0.05", "RF")} for o, rec in enumerate(recs)},
            "thr_ROB10": {o: {m: rec["thr_ROB10"][m] for m in ("RF@0.05", "RF")} for o, rec in enumerate(recs)},
            "metrics": {k: res[k] for k in K.REFERENCE_KEYS}}


def f1_zout(seed):
    z = np.load(K.guard_path(K.F1_DIR / "S" / f"zout_s{seed}.npz"))
    return {k: z[k] for k in z.files}


# ------------------------------------------------------------------------------------------------ independent threshold rule (V2)
def tau_independent(scores, y, cond, alpha, conds=None):
    """Separate implementation of the frozen finite-sample rule: per condition c, sort authentic scores descending,
    k = floor(alpha * n_c), tau_c = the next float above the (k+1)-th largest; tau = max_c tau_c (ties never flagged)."""
    conds = conds or K.K_TRAIN
    taus = []
    for c in conds:
        a = np.sort(np.asarray(scores)[(np.asarray(y) == 0) & (np.asarray(cond) == c)])[::-1]
        if a.size == 0:
            continue
        k = int(np.floor(alpha * a.size + 1e-12))
        taus.append(np.nextafter(a[k], np.inf))
    return float(max(taus))


def decision_interval(scores, decisions):
    """Interval (lo, hi] implied by decisions: any tau in it reproduces the decisions; it does NOT determine tau."""
    s, d = np.asarray(scores), np.asarray(decisions, bool)
    lo = float(s[~d].max()) if (~d).any() else -np.inf
    hi = float(s[d].min()) if d.any() else np.inf
    return lo, hi


# ------------------------------------------------------------------------------------------------ checks
def check_T1(zout_new, zout_stored, tol=0.0):
    diffs = {}
    for k, v in zout_stored.items():
        d, c, t = k.split("|")
        if (c, t) in zout_new.get(d, {}):
            a, b = zout_new[d][(c, t)], v
            m = np.isfinite(b)
            diffs[k] = float(np.max(np.abs(a[m] - b[m]))) if m.any() else 0.0
    mx = max(diffs.values()) if diffs else np.inf
    return {"max_abs_diff": mx, "n_arrays": len(diffs), "pass": bool(diffs) and mx <= tol}


def check_T2(seed, recs_new, flat_new, metrics_new, targets=None, fallback_tol=1e-9):
    """recs_new: F3 recs (pipeline.run_seed_f3); flat_new: dict of arrays in the stored flat row order; metrics_new: per key
    {K_train/K_unk metrics} from the F2 evaluation code. Returns exact and fallback verdicts with all four checks."""
    t = targets or f2_targets(seed)
    out = {"seed": seed}
    # weights exact
    out["weights_exact"] = all(np.array_equal(np.asarray(r["weights"][m]), np.asarray(t["weights"][r["fold"]][m]))
                               for r in recs_new for m in ("RF@0.05", "RF"))
    # V1: ROB10 numerical anchor
    d10 = [abs(r["thr"][m]["ROB10"] - t["thr_ROB10"][r["fold"]][m]) for r in recs_new for m in ("RF@0.05", "RF")]
    out["V1_max_abs_diff_tau10"] = float(max(d10)); out["V1_exact"] = max(d10) == 0.0
    # V2: independent recomputation of tau05 (and tau10) from the recorded level-1 cross-fitted OOF vector
    v2 = []
    for r in recs_new:
        rows = r["level1_rows"]
        for m in ("RF@0.05", "RF"):
            for rule, a in (("ROB05", 0.05), ("ROB10", 0.10)):
                v2.append(tau_independent(r["level1_oof"][m], rows["y"], rows["cond"], a) == r["thr"][m][rule])
    out["V2_independent_tau_equal"] = all(v2)
    # V3: tau05 inside the stored decision-implied interval (per fold)
    f = t["flat"]; v3 = []
    for r in recs_new:
        mk = f["fold"] == r["fold"]
        for m, key in (("RF@0.05", "dec|RF@0.05|ROB05"), ("RF", "dec|RF|ROB05")):
            lo, hi = decision_interval(f[f"scores|{m}"][mk], f[key][mk])
            v3.append(lo < r["thr"][m]["ROB05"] <= hi)
    out["V3_tau05_in_decision_interval"] = all(v3)
    # per-row scores and V4 decisions
    out["scores_max_abs_diff"] = float(max(np.max(np.abs(flat_new[f"scores|{m}"] - f[f"scores|{m}"])) for m in ("RF@0.05", "RF")))
    out["V4_decisions_identical"] = all(np.array_equal(flat_new[k], f[k]) for k in ("dec|RF@0.05|ROB05", "dec|RF|ROB05", "dec|RF|ROB10"))
    out["V4_counts_identical"] = all(_counts(metrics_new[k]) == _counts(t["metrics"][k]) for k in K.REFERENCE_KEYS)
    exact = out["weights_exact"] and out["V1_exact"] and out["V2_independent_tau_equal"] and out["V3_tau05_in_decision_interval"] \
        and out["scores_max_abs_diff"] == 0.0 and out["V4_decisions_identical"] and out["V4_counts_identical"]
    fallback = (not exact) and out["weights_exact"] and out["V1_max_abs_diff_tau10"] <= fallback_tol and out["scores_max_abs_diff"] <= fallback_tol \
        and out["V2_independent_tau_equal"] and out["V3_tau05_in_decision_interval"] and out["V4_decisions_identical"] and out["V4_counts_identical"]
    out["status"] = ("PASS (bit-exact)" if exact else
                     "PASS (reproduced at decision level; numerical exactness not established)" if fallback else "FAIL -> NOT EVALUABLE")
    return out


def _counts(m):
    """All confusion counts of one stored metric entry (K_train and K_unk, pooled and per condition)."""
    out = {}
    for part in ("K_train", "K_unk"):
        e = m[part]
        out[part] = {k: e[k] for k in ("TP", "FP", "TN", "FN") if k in e}
        out[part]["per_condition"] = {c: {k: v[k] for k in ("TP", "FP", "TN", "FN")} for c, v in e.get("per_condition", {}).items()}
    return out


def stored_decision_intervals():
    """Design check on stored outputs only: per seed and fold, the ROB05/ROB10 decision-implied intervals of RF@0.05 and RF,
    and whether each stored ROB10 lies inside its own interval."""
    out = {}
    for s in K.SEEDS:
        t = f2_targets(s); f = t["flat"]
        for o in np.unique(f["fold"]):
            mk = f["fold"] == o
            for m in ("RF@0.05", "RF"):
                for rule in ("ROB05", "ROB10"):
                    key = f"dec|{m}|{rule}"
                    if key not in f:
                        continue
                    lo, hi = decision_interval(f[f"scores|{m}"][mk], f[key][mk])
                    rec = {"lo": lo, "hi": hi, "width": hi - lo}
                    if rule == "ROB10":
                        rec["stored_tau10"] = t["thr_ROB10"][int(o)][m]; rec["stored_inside"] = bool(lo < rec["stored_tau10"] <= hi)
                    out[f"s{s}|f{int(o)}|{m}|{rule}"] = rec
    return out
