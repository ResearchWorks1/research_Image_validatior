"""AAWF-F3 metric definitions (design v5 §6.0, §6.3) and the photo bootstrap with ROB05 thresholds re-estimated in every
replicate. Pure array computations on stored predictions; no model fitting.

Inputs per arm and seed ("arm-seed record"):
  test:  dict of arrays over outer-held-out rows: pos, cond, y, score, fold
  folds: {fold: {"pos", "cond", "y", "oof"}}  level-1 cross-fitted OOF fused scores of that fold's outer-training photos
"""
from __future__ import annotations

import numpy as np

from aawf_f3 import core as K

ALPHA = 0.05


def weighted_tau(scores, w, alpha=ALPHA):
    """Finite-sample rule on a weighted (bootstrap-resampled) sample: k = floor(alpha * sum w); tau = nextafter of the first
    score (descending) whose cumulative weight exceeds k. With unit weights this equals the unweighted rule."""
    s, w = np.asarray(scores, float), np.asarray(w, float)
    keep = w > 0
    s, w = s[keep], w[keep]
    order = np.argsort(-s, kind="stable")
    cum = np.cumsum(w[order])
    k = int(np.floor(alpha * w.sum() + 1e-12))
    return float(np.nextafter(s[order][int(np.argmax(cum > k))], np.inf))


def rob_tau(fold_rec, photo_w=None, alpha=ALPHA, conds=None):
    conds = conds or K.K_TRAIN
    pos, cond, y, f = (np.asarray(fold_rec[k]) for k in ("pos", "cond", "y", "oof"))
    w = np.ones(len(pos)) if photo_w is None else photo_w[pos]
    taus = [weighted_tau(f[(y == 0) & (cond == c)], w[(y == 0) & (cond == c)], alpha) for c in conds if np.any((y == 0) & (cond == c) & (w > 0))]
    return max(taus)


def condition_rates(rec, photo_w=None, alpha=ALPHA, conds=None, taus=None):
    """Per-condition held-out FPR/TPR with per-fold ROB thresholds (re-estimated under photo weights if given)."""
    conds = conds or K.K_TRAIN
    t = rec["test"]
    pos, cond, y, s, fold = (np.asarray(t[k]) for k in ("pos", "cond", "y", "score", "fold"))
    w = np.ones(len(pos)) if photo_w is None else photo_w[pos]
    taus = taus or {o: rob_tau(rec["folds"][o], photo_w, alpha) for o in rec["folds"]}
    tau_row = np.array([taus[o] for o in fold])
    hit = s >= tau_row
    fpr, tpr = {}, {}
    for c in conds:
        a = (cond == c) & (y == 0); f = (cond == c) & (y == 1)
        fpr[c] = float((w[a] * hit[a]).sum() / w[a].sum()); tpr[c] = float((w[f] * hit[f]).sum() / w[f].sum())
    return fpr, tpr, taus


def auc(neg, pos):
    neg, pos = np.asarray(neg, float), np.asarray(pos, float)
    M = (pos[None, :] > neg[:, None]) + 0.5 * (pos[None, :] == neg[:, None])
    return float(M.mean())


def summary(rec, conds=None):
    """wFPR, min-TPR, increase over clean (= stored F2 'dmax'), per-condition AUC, worst AUC, clean AUC (design v5 §6.0)."""
    conds = conds or K.K_TRAIN
    fpr, tpr, taus = condition_rates(rec, conds=conds)
    t = rec["test"]; cond, y, s = (np.asarray(t[k]) for k in ("cond", "y", "score"))
    aucs = {c: auc(s[(cond == c) & (y == 0)], s[(cond == c) & (y == 1)]) for c in conds}
    out = {"wfpr": max(fpr.values()), "min_tpr": min(tpr.values()), "fpr": fpr, "tpr": tpr, "auc": aucs, "worst_auc": min(aucs.values()),
           "taus": taus}
    if "clean" in conds:
        out["increase"] = max(fpr[c] - fpr["clean"] for c in conds)
        out["clean_auc"] = aucs["clean"]
    return out


def boot_delta_min_tpr(recB, recD, n_photos, B=K.B_BOOT, seed=0, conds=None):
    """Mean over seeds of [min-TPR(D) - min-TPR(B)] under photo resampling, thresholds re-estimated per replicate.
    recB/recD: {seed: arm-seed record}. Returns array (B,)."""
    rng = np.random.default_rng(seed)
    out = np.zeros(B)
    for b in range(B):
        w = np.bincount(rng.integers(0, n_photos, n_photos), minlength=n_photos).astype(float)
        d = []
        for s in recB:
            _, tB, _ = condition_rates(recB[s], w, conds=conds); _, tD, _ = condition_rates(recD[s], w, conds=conds)
            d.append(min(tD.values()) - min(tB.values()))
        out[b] = np.mean(d)
    return out


def one_sided_p(delta_boot):
    d = np.asarray(delta_boot)
    return float((1 + np.sum(d <= 0)) / (len(d) + 1))


def holm(pvals, alpha=0.05):
    keys = sorted(pvals, key=lambda k: pvals[k])
    m, rej, stop = len(keys), {}, False
    for i, k in enumerate(keys):
        if not stop and pvals[k] <= alpha / (m - i):
            rej[k] = True
        else:
            stop = True; rej[k] = False
    return rej


def ece_equal_count(p, y, bins=10):
    p, y = np.asarray(p, float), np.asarray(y, float)
    order = np.argsort(p, kind="stable")
    e = 0.0
    for chunk in np.array_split(order, bins):
        if len(chunk):
            e += len(chunk) / len(p) * abs(p[chunk].mean() - y[chunk].mean())
    return float(e)


# ------------------------------------------------------------------------------------------------ P1 additions (2026-11-30)
class MissingCondition(ValueError):
    """A required threshold or evaluation condition has no rows: the quantity is NOT EVALUABLE (decision D8)."""


def boot_weights(n_photos, B=K.B_BOOT, seed=0):
    """The ONE shared photo-bootstrap matrix (B x n): replicate b = bincount of rng.integers(0, n, n), drawn in the same order as
    boot_delta_min_tpr (default_rng(0)), so every test and CI is paired on identical replicates."""
    rng = np.random.default_rng(seed)
    W = np.zeros((B, n_photos))
    for b in range(B):
        W[b] = np.bincount(rng.integers(0, n_photos, n_photos), minlength=n_photos)
    return W


def weighted_auc(neg, pos, w_neg=None, w_pos=None):
    """Mann-Whitney AUC with photo weights (ties 1/2): sum_ij w_i w_j [pos_j > neg_i] / (sum w_i sum w_j). Unit weights = auc()."""
    neg, pos = np.asarray(neg, float), np.asarray(pos, float)
    wn = np.ones(len(neg)) if w_neg is None else np.asarray(w_neg, float)
    wp = np.ones(len(pos)) if w_pos is None else np.asarray(w_pos, float)
    Mx = (pos[None, :] > neg[:, None]) + 0.5 * (pos[None, :] == neg[:, None])
    return float(wn @ Mx @ wp / (wn.sum() * wp.sum()))


def ece_weighted(p, y, w=None, bins=10):
    """Equal-count 10-bin ECE on the bootstrap-expanded sample (each row repeated by its integer weight); unit weights =
    ece_equal_count."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    if w is None:
        return ece_equal_count(p, y, bins)
    rep = np.asarray(w, int)
    return ece_equal_count(np.repeat(p, rep), np.repeat(y, rep), bins)


class Prepared:
    """One arm-seed record prepared for fast evaluation under photo weights.

    rec        {"test": {pos, cond, y, score, fold}, "folds": {fold: {pos, cond, y, oof}}}
    tau_conds  conditions whose authentic level-1 rows define ROB thresholds (K_train; LOFO: K_train minus h). STRICT: every
               condition must have authentic rows in every fold, otherwise MissingCondition (never skipped silently)
    eval_conds conditions evaluated on held-out rows (each needs authentic and AI rows, otherwise MissingCondition)
    auc_conds  conditions whose AUC is needed
    Threshold rule = metrics.weighted_tau = frozen C.tau_rule with unit weights."""

    def __init__(self, rec, tau_conds, eval_conds, auc_conds=(), alpha=ALPHA):
        self.alpha, self.tau_conds, self.eval_conds, self.auc_conds = alpha, list(tau_conds), list(eval_conds), list(auc_conds)
        t = rec["test"]
        self.pos = np.asarray(t["pos"], int); cond = np.asarray(t["cond"]); y = np.asarray(t["y"]); self.s = np.asarray(t["score"], float)
        fold = np.asarray(t["fold"], int)
        if not np.all(np.isfinite(self.s)):
            raise MissingCondition("non-finite held-out scores")
        self.folds = sorted(int(o) for o in rec["folds"])
        if set(np.unique(fold).tolist()) - set(self.folds):
            raise MissingCondition("held-out rows from a fold without level-1 records")
        self.fold_index = np.array([self.folds.index(int(o)) for o in fold])
        self.parts = []
        for o in self.folds:
            fr = rec["folds"][o] if o in rec["folds"] else rec["folds"][str(o)]
            p, c, yy, f = (np.asarray(fr[k]) for k in ("pos", "cond", "y", "oof"))
            p = p.astype(int); f = f.astype(float)
            pl = []
            for cc in self.tau_conds:
                m = (yy == 0) & (c == cc)
                if not m.any():
                    raise MissingCondition(f"fold {o}: no authentic level-1 rows for threshold condition {cc}")
                order = np.argsort(-f[m], kind="stable")
                pl.append((p[m][order], f[m][order]))
            self.parts.append(pl)
        self.rows = {}
        for c in self.eval_conds:
            a = np.flatnonzero((cond == c) & (y == 0)); b = np.flatnonzero((cond == c) & (y == 1))
            if not len(a) or not len(b):
                raise MissingCondition(f"evaluation condition {c}: no held-out authentic or AI rows")
            self.rows[c] = (a, b)
        self.cmp = {}
        for c in self.auc_conds:
            a, b = self.rows[c]
            # AUC per outer fold pair structure is pooled over folds (scores on the fused scale, as in design v5 §6.0)
            self.cmp[c] = (self.s[b][None, :] > self.s[a][:, None]) + 0.5 * (self.s[b][None, :] == self.s[a][:, None])

    def taus(self, w=None):
        out = np.zeros(len(self.folds))
        for i, pl in enumerate(self.parts):
            vals = []
            for p_sorted, s_sorted in pl:
                ww = np.ones(len(p_sorted)) if w is None else w[p_sorted]
                tot = ww.sum()
                if tot <= 0:                       # condition absent under this replicate only (as rob_tau with w > 0)
                    continue
                cum = np.cumsum(ww); k = int(np.floor(self.alpha * tot + 1e-12))
                vals.append(np.nextafter(s_sorted[int(np.argmax(cum > k))], np.inf))
            out[i] = max(vals)
        return out

    def quantities(self, w=None):
        """-> {"tau": per fold, "fpr": {c}, "tpr": {c}, "auc": {c}} under photo weights w (None = point estimate)."""
        tau = self.taus(w)
        hit = self.s >= tau[self.fold_index]
        wr = np.ones(len(self.pos)) if w is None else w[self.pos]
        fpr, tpr, aucs = {}, {}, {}
        for c, (a, b) in self.rows.items():
            fpr[c] = float((wr[a] * hit[a]).sum() / wr[a].sum()); tpr[c] = float((wr[b] * hit[b]).sum() / wr[b].sum())
        for c, Mx in self.cmp.items():
            a, b = self.rows[c]
            aucs[c] = float(wr[a] @ Mx @ wr[b] / (wr[a].sum() * wr[b].sum()))
        return {"tau": tau.tolist(), "fpr": fpr, "tpr": tpr, "auc": aucs}

    def quantities_exact(self, w=None):
        """As quantities(), but FPR / TPR / AUC as exact Fractions (P1 corrections 2026-12-01): with integer photo weights (bootstrap
        counts) every rate is a ratio of integers and the Mann-Whitney AUC is (2 * sum_ij w_i w_j M_ij) / (2 * sum w_i * sum w_j) with
        M in {0, 1/2, 1}. Thresholds and hits are identical to quantities()."""
        from fractions import Fraction
        tau = self.taus(w)
        hit = (self.s >= tau[self.fold_index]).astype(np.int64)
        wr = np.ones(len(self.pos), np.int64) if w is None else np.asarray(w)[self.pos].astype(np.int64)
        if w is not None and not np.array_equal(np.asarray(w)[self.pos], wr):
            raise ValueError("exact quantities need integer photo weights")
        fpr, tpr, aucs = {}, {}, {}
        for c, (a, b) in self.rows.items():
            fpr[c] = Fraction(int((wr[a] * hit[a]).sum()), int(wr[a].sum())); tpr[c] = Fraction(int((wr[b] * hit[b]).sum()), int(wr[b].sum()))
        for c, Mx in self.cmp.items():
            a, b = self.rows[c]
            M2 = np.rint(2 * Mx).astype(np.int64)
            aucs[c] = Fraction(int(wr[a] @ M2 @ wr[b]), 2 * int(wr[a].sum()) * int(wr[b].sum()))
        return {"tau": tau.tolist(), "fpr": fpr, "tpr": tpr, "auc": aucs}


def derived(q, train_conds, unk_conds=()):
    """wFPR, min-TPR, inc (max FPR increase over clean, = F2 dmax), clean AUC, worst AUC on train_conds; K_unk analogues."""
    out = {"wfpr": max(q["fpr"][c] for c in train_conds), "min_tpr": min(q["tpr"][c] for c in train_conds)}
    if "clean" in train_conds:
        out["increase"] = max(q["fpr"][c] - q["fpr"]["clean"] for c in train_conds)
    if q["auc"]:
        if "clean" in q["auc"]:
            out["clean_auc"] = q["auc"]["clean"]
        tc = [c for c in train_conds if c in q["auc"]]
        if tc:
            out["worst_auc"] = min(q["auc"][c] for c in tc); out["worst_auc_condition"] = min(tc, key=lambda c: (q["auc"][c], tc.index(c)))
    if unk_conds:
        out["unk_wfpr"] = max(q["fpr"][c] for c in unk_conds); out["unk_min_tpr"] = min(q["tpr"][c] for c in unk_conds)
    return out


def percentile_ci(v):
    v = np.asarray(v, float)
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
