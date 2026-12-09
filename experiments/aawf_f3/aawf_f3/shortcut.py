"""AAWF-F3 shortcut diagnostics SD1-SD5 (design v5 §7.1; descriptive only, never change the verdict). P1, 2026-11-30.

Pure array computations on held-out scores and stored clean measurements, EXCEPT `fit_propensity` (SD3, decision D1), which fits
5 small logistic models and therefore requires the guarded factory (propensity_factory_real, operation f3_experiment; P6 C1/C4);
tests use a registered stub.

Inputs:
  rec   arm-seed record of one method: {"test": {pos, cond, y, score, fold}, ...} (held-out rows)
  meas  {"A": (n, 17), "F": (n, 17)} clean measurements per photo position, columns in aawf_f1.core.MEAS_NAMES order
"""
from __future__ import annotations

import numpy as np

from aawf_f3 import metrics as MT

MEAS_NAMES = ["log_lap_var", "log_tenengrad", "hf_ratio", "immerkaer_sigma", "log_blockiness", "dct_ac_zero_frac", "log_dct_hf_mean",
              "resample_peak_rows", "resample_peak_cols", "mscn_std", "mscn_kurt", "mscn_h_mean", "mscn_h_std", "mscn_v_mean", "mscn_v_std",
              "mscn_d_mean", "mscn_d_std"]                       # = aawf_f1.core.MEAS_NAMES (checked in tests)
SD2_MEASURES = ["hf_ratio", "log_lap_var", "log_tenengrad"]       # design v5 §7.1 SD2
S0_MATCH = ["log_lap_var", "log_tenengrad", "hf_ratio"]          # S0 smoothness index family (SD5 "defined exactly as in S0")
SD1_STRESS = ["blur0.8", "down0.5"]
SD_METHODS = ["R1", "R2", "RF@0.05", "RF", "DAVG"]               # heads (CLIP, DINOv2) and fusions
GATE = {"threshold": 0.65, "measured": 0.8345, "status": "FAIL (unchanged by construction)"}


def _rows(rec, cond, y):
    t = rec["test"]
    m = (np.asarray(t["cond"]) == cond) & (np.asarray(t["y"]) == y)
    return np.asarray(t["pos"], int)[m], np.asarray(t["score"], float)[m]


def sd1(rec):
    """Cross-condition stress AUC: clean AI vs blur0.8 authentic, and clean AI vs down0.5 authentic (and the clean AUC)."""
    _, ai = _rows(rec, "clean", 1)
    out = {"clean_auc": MT.weighted_auc(_rows(rec, "clean", 0)[1], ai)}
    for c in SD1_STRESS:
        out[f"stress_auc_{c}"] = MT.weighted_auc(_rows(rec, c, 0)[1], ai)
    return out


def rankdata(x):
    """Average ranks (ties averaged), 1-based."""
    x = np.asarray(x, float)
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    xs = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and xs[j + 1] == xs[i]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return r


def spearman(a, b):
    ra, rb = rankdata(a), rankdata(b)
    ra, rb = ra - ra.mean(), rb - rb.mean()
    den = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / den) if den > 0 else float("nan")


def sd2(rec, meas):
    """Within-class Spearman of the score with hf_ratio, log_lap_var, log_tenengrad: clean authentic and clean AI separately."""
    out = {}
    for lab, t in ((0, "A"), (1, "F")):
        pos, s = _rows(rec, "clean", lab)
        for m in SD2_MEASURES:
            out[f"{'authentic' if lab == 0 else 'ai'}|{m}"] = spearman(s, np.asarray(meas[t])[pos, MEAS_NAMES.index(m)])
    return out


def sd3(rec, prop):
    """Overlap-weighted clean AUC with weights e(1 - e) from the out-of-fold propensity (prop = {"eA": (n,), "eF": (n,)})."""
    pa, sa = _rows(rec, "clean", 0); pf, sf = _rows(rec, "clean", 1)
    eA, eF = np.asarray(prop["eA"], float), np.asarray(prop["eF"], float)
    return {"overlap_weighted_clean_auc": MT.weighted_auc(sa, sf, eA[pa] * (1 - eA[pa]), eF[pf] * (1 - eF[pf])),
            "unweighted_clean_auc": MT.weighted_auc(sa, sf)}


def smoothness_index(meas):
    """S0 definition: mean of the AUTHENTIC-standardised log_lap_var, log_tenengrad, hf_ratio (higher = sharper)."""
    ix = [MEAS_NAMES.index(m) for m in S0_MATCH]
    A, F = np.asarray(meas["A"], float)[:, ix], np.asarray(meas["F"], float)[:, ix]
    mu, sd = A.mean(0), A.std(0)
    return ((A - mu) / sd).mean(1), ((F - mu) / sd).mean(1)


def sd5(rec, meas):
    """S0 within-pair accuracy P(score_F > score_A) at the clean condition on discordant (F as sharp or sharper than its own A,
    gap >= 0) vs concordant pairs. One seed (S0 averaged the per-seed values; F3 reports per seed and the mean)."""
    sA, sF = smoothness_index(meas)
    gap = sF - sA
    pa, a = _rows(rec, "clean", 0); pf, f = _rows(rec, "clean", 1)
    n = len(gap)
    A = np.full(n, np.nan); Fv = np.full(n, np.nan); A[pa] = a; Fv[pf] = f
    ok = np.isfinite(A) & np.isfinite(Fv)
    disc = np.flatnonzero(ok & (gap >= 0)); conc = np.flatnonzero(ok & (gap < 0)); allp = np.flatnonzero(ok)
    acc = lambda idx: float((Fv[idx] > A[idx]).mean()) if len(idx) else None
    out = {"n_discordant": int(len(disc)), "n_concordant": int(len(conc)), "all_pairs": acc(allp), "discordant": acc(disc), "concordant": acc(conc)}
    out["discordant_minus_concordant"] = None if out["discordant"] is None or out["concordant"] is None else out["discordant"] - out["concordant"]
    return out


def sd4():
    return dict(GATE)


def fit_propensity(meas, groups, factory, folds):
    """SD3 propensity (decision D1, 2026-11-30): P(AI | 17 clean measurements), photo-grouped out-of-fold over the existing F1
    outer photo folds `folds` = [(train_pos, test_pos)]; StandardScaler + LogisticRegression(C=1, max_iter=2000) as in S0.
    factory(X, y) must return a fitted model with decision_function; a real factory needs the f3_experiment approval.
    Returns {"eA": (n,), "eF": (n,), "fold_of_pos": (n,)} (A and F of a photo always in the same fold)."""
    _assert_propensity_factory(factory)       # C4 (P6)
    A, F = np.asarray(meas["A"], float), np.asarray(meas["F"], float)
    n = len(A)
    lg = np.full((2, n), np.nan); fold_of = np.full(n, -1)
    for o, (tr, te) in enumerate(folds):
        tr, te = np.asarray(tr, int), np.asarray(te, int)
        assert not set(tr.tolist()) & set(te.tolist())
        X = np.vstack([A[tr], F[tr]]); y = np.r_[np.zeros(len(tr)), np.ones(len(tr))]
        m = factory(X, y)
        lg[0, te] = m.decision_function(A[te]); lg[1, te] = m.decision_function(F[te]); fold_of[te] = o
    if not np.all(np.isfinite(lg)):
        raise MT.MissingCondition("propensity not available for every photo")
    e = 1 / (1 + np.exp(-lg))
    return {"eA": e[0], "eF": e[1], "fold_of_pos": fold_of, "logit_A": lg[0], "logit_F": lg[1]}


class GuardedPropensityFactory:
    """The real SD3 propensity factory. Constructed only by propensity_factory_real after core.require_fit_context(operation)."""

    def __init__(self, operation, _token=None):
        if _token is not _CONSTRUCT:
            raise PermissionError("GuardedPropensityFactory is created only by propensity_factory_real")
        self.operation = operation

    def __call__(self, X, y):
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(X, y)


_CONSTRUCT = object()


def propensity_factory_real(operation="f3_experiment"):
    """Real factory for fit_propensity (never used in tests). C1 (P6): the operation's full validator AND its run-time context
    (f3_experiment: an active orchestrated execution) are required; an existing record alone is not sufficient."""
    from aawf_f3 import core as K
    K.require_fit_context(operation)
    return GuardedPropensityFactory(operation, _CONSTRUCT)


def _assert_propensity_factory(factory):
    """C4 (P6): fit_propensity accepts only the guarded real factory, a counting wrapper around it (attribute `guarded`), or a
    registered test stub."""
    from aawf_f3 import core as K
    f = factory
    for _ in range(5):
        if isinstance(f, GuardedPropensityFactory) or K.is_registered_stub(f):
            return True
        f = getattr(f, "guarded", None)
        if f is None:
            break
    raise K.FittingNotApproved("unguarded propensity factory refused: use shortcut.propensity_factory_real(operation)")


def all_sd(rec, meas, prop):
    return {"SD1": sd1(rec), "SD2": sd2(rec, meas), "SD3": sd3(rec, prop), "SD4": sd4(), "SD5": sd5(rec, meas)}
