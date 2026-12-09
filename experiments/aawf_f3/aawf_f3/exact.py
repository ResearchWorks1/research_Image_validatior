"""AAWF-F3 exact decision arithmetic (P1 corrections, approved 2026-12-01; decision review §5).

Policy (no tolerance anywhere):
  * Thresholds are the design's decimal numbers held as EXACT rationals (Fraction("0.05") = 1/20). They are copied verbatim from
    core.CRITERIA as decimal strings (THRESHOLDS); a test asserts Fraction(repr(CRITERIA value)) == Fraction(string) for every one.
  * Decision statistics are exact rationals: rates, min-TPR, wFPR, increase, deltas and Mann-Whitney AUC are ratios of integers
    (integer bootstrap weights keep them exact); means over seeds, bootstrap percentiles (numpy 'linear' definition) and p-values
    are computed exactly. Inherently floating inputs (calibrated probabilities for G10; the score comparison s >= tau that yields
    the counts) are taken at their exact binary value.
  * Operators are exactly those of the design: <= and >= pass at equality; < and > fail at equality.
Reported numbers stay floats for readability; the exact value behind every decision is stored as an "n/d" string.
"""
from __future__ import annotations

from fractions import Fraction

from aawf_f3 import core as K

# verbatim decimal strings of every numeric threshold in core.CRITERIA (test: identical values)
THRESHOLDS = {
    "G1.min_mean_delta_min_tpr": "0.10", "G1.ci_lower_gt": "0.0", "G1.every_seed_min_delta": "0.05", "G1.alpha_fw": "0.05",
    "G2.max_mean_wfpr": "0.10", "G2.max_seed_wfpr": "0.125", "G2.max_mean_increase": "0.08",
    "G3.clean_auc_ni_margin": "-0.02",
    "G4.min_mean_worst_auc": "0.85", "G4.max_drop_vs_B": "0.01",
    "G5.max_mean_unk_wfpr": "0.12", "G5.min_mean_delta_unk_min_tpr": "0.10", "G5.ci_lower_gt": "0.0", "G5.every_seed_min_delta": "0.05",
    "G6.max_family_fpr": "0.15",
    "G7.min_auc": "0.85", "G7.max_wfpr": "0.15",
    "G10.max_pooled_ece": "0.05", "G10.max_condition_ece": "0.10",
    "SEL.min_delta_pool": "0.05",          # design v5 §6.5 SELECTION-SENSITIVE: 'mean delta min-TPR (D - B) < 0.05'
}
Q_LO, Q_HI = Fraction(1, 40), Fraction(39, 40)     # 2.5 % and 97.5 % (95 % percentile interval)


def thr(key):
    return Fraction(THRESHOLDS[key])


def ex(v):
    """Exact value: Fraction stays; int -> Fraction; float -> its exact binary value; (num, den) -> Fraction(num, den)."""
    if isinstance(v, Fraction):
        return v
    if isinstance(v, tuple):
        return Fraction(int(v[0]), int(v[1]))
    if hasattr(v, "item"):
        v = v.item()
    if isinstance(v, bool):
        raise TypeError("boolean is not a number")
    return Fraction(v)


def mean(vals):
    vals = [ex(v) for v in vals]
    return sum(vals, Fraction(0)) / len(vals)


OPS = {"<=": lambda a, b: a <= b, ">=": lambda a, b: a >= b, "<": lambda a, b: a < b, ">": lambda a, b: a > b}


def cmp(stat, op, threshold):
    """Exact comparison; threshold is a THRESHOLDS key or a decimal string."""
    t = thr(threshold) if threshold in THRESHOLDS else Fraction(threshold)
    return bool(OPS[op](ex(stat), t))


def percentile(vals, q):
    """numpy's default 'linear' percentile, computed exactly: sorted v, h = (n - 1) q, v[floor h] + (h - floor h)(v[ceil h] - v[floor h])."""
    v = sorted(ex(x) for x in vals)
    h = (len(v) - 1) * ex(q)
    lo = h.numerator // h.denominator
    frac = h - lo
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + frac * (v[hi] - v[lo])


def ci(vals):
    return percentile(vals, Q_LO), percentile(vals, Q_HI)


def p_one_sided(deltas):
    """p = (1 + #{delta* <= 0}) / (B + 1) on exact replicate values (an exact zero counts as <= 0)."""
    d = [ex(x) for x in deltas]
    return Fraction(1 + sum(1 for x in d if x <= 0), len(d) + 1)


def holm(pvals, alpha_key="G1.alpha_fw"):
    """Exact Holm step-down over the given p-values and the Holm-adjusted p-values
    p_adj(i) = max_{j <= i} min(1, (m - j) p_(j)). Rejection <=> p_adj <= alpha (identical to the step-down rule)."""
    a = thr(alpha_key)
    keys = sorted(pvals, key=lambda k: (ex(pvals[k]), k))
    m = len(keys); rej, adj, stop, run = {}, {}, False, Fraction(0)
    for i, k in enumerate(keys):
        p = ex(pvals[k])
        ok = (not stop) and p <= a / (m - i)
        stop = stop or not ok
        rej[k] = bool(ok)
        run = max(run, min(Fraction(1), (m - i) * p)); adj[k] = run
    return rej, adj


def s(v):
    """'n/d' string of an exact value (None stays None)."""
    if v is None:
        return None
    f = ex(v)
    return f"{f.numerator}/{f.denominator}"


def criteria_decimal_check():
    """Every numeric core.CRITERIA value equals its decimal string exactly (thresholds unchanged)."""
    bad = []
    for key, txt in THRESHOLDS.items():
        g, k = key.split(".", 1)
        if g == "SEL":
            continue
        v = K.CRITERIA[g][k]
        if Fraction(repr(v)) != Fraction(txt):
            bad.append(key)
    numeric = {f"{g}.{k}" for g, d in K.CRITERIA.items() for k, v in d.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
    missing = sorted(numeric - set(THRESHOLDS))
    return {"ok": not bad and not missing, "mismatch": bad, "not_covered": missing}
