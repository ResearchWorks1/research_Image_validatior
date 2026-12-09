"""AAWF-F2 condition estimators E1-E4 (cells clean / smoothing / jpeg / noise), training-fold selection under the leakage gate."""
from __future__ import annotations

import numpy as np

from aawf_f2 import core as C
from aawf_r3d9 import core as K9


def features(variant, M, Mop):
    return M - Mop if variant == "E4" else M


class CellEstimator:
    def fit(self, variant, M, Mop, y, cond, cell_true):
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        X = features(variant, M, Mop)
        use = np.ones(len(y), bool) if variant != "E2" else (y == 0)
        self.variant = variant
        self.cols = np.arange(X.shape[1])
        if variant == "E3":                               # fold-internal screening (training rows only)
            cm = cond == "clean"; keep = []
            for j in range(X.shape[1]):
                a = K9.auc_pairs(X[cm & (y == 0), j], X[cm & (y == 1), j])
                if max(a, 1 - a) <= 0.60:
                    keep.append(j)
            self.cols = np.array(keep if keep else [int(np.argmin([abs(K9.auc_pairs(X[cm & (y == 0), j], X[cm & (y == 1), j]) - 0.5)
                                                                     for j in range(X.shape[1])]))])
        self.sc = StandardScaler().fit(X[use][:, self.cols])
        lab = np.array([C.CELLS.index(c) for c in cell_true])
        self.lr = LogisticRegression(C=1.0, max_iter=3000).fit(self.sc.transform(X[use][:, self.cols]), lab[use])
        return self

    def posteriors(self, M, Mop):
        X = features(self.variant, M, Mop)[:, self.cols]
        P = np.zeros((len(X), len(C.CELLS)))
        P[:, self.lr.classes_] = self.lr.predict_proba(self.sc.transform(X))
        return P


def cells_of(P):
    return np.array(C.CELLS)[P.argmax(1)]


def leakage_auc(P, y, cond, pos, fold_of_pos):
    """grouped out-of-fold logistic on posteriors, clean A vs clean F."""
    from sklearn.linear_model import LogisticRegression
    cm = cond == "clean"; X, yy, ff = P[cm], y[cm], fold_of_pos[pos[cm]]
    s = np.full(len(yy), np.nan)
    for o in np.unique(ff):
        tr, te = ff != o, ff == o
        if len(np.unique(yy[tr])) == 2:
            s[te] = LogisticRegression(max_iter=2000).fit(X[tr], yy[tr]).decision_function(X[te])
    ok = np.isfinite(s)
    return K9.auc_pairs(s[ok & (yy == 0)], s[ok & (yy == 1)])


def cell_accuracy(P, y, cond, conds=None):
    """class-wise macro accuracy over true cells (K_train rows)."""
    conds = conds or C.K_TRAIN
    m = np.isin(cond, conds); pred = cells_of(P); truth = np.array([C.true_cell(c) for c in cond])
    out = {}
    for lab, name in ((0, "authentic"), (1, "ai")):
        accs = [np.mean(pred[m & (y == lab) & (truth == g)] == g) for g in C.CELLS if np.any(m & (y == lab) & (truth == g))]
        out[name] = float(np.mean(accs))
    out["gap"] = abs(out["authentic"] - out["ai"])
    return out


def select(T, groups_of_pos, salt):
    """Inside one outer-training set: cross-fitted posteriors per variant over inner folds; gate leakage <= 0.65; max class-balanced
    macro accuracy. Returns the selected variant (or None), its cross-fitted posteriors for T and the table."""
    up = np.unique(T["pos"])
    fl = C.folds([groups_of_pos[p] for p in up], 4, salt)
    fold_of_pos = np.full(int(T["pos"].max()) + 1, -1)
    for j, (_, te) in enumerate(fl):
        fold_of_pos[up[te]] = j
    cell_true = np.array([C.true_cell(c) for c in T["cond"]])
    table, Ps = {}, {}
    for v in C.EST_VARIANTS:
        P = np.zeros((len(T["y"]), len(C.CELLS)))
        for j in range(len(fl)):
            te = fold_of_pos[T["pos"]] == j
            est = CellEstimator().fit(v, T["M"][~te], T["Mop"][~te], T["y"][~te], T["cond"][~te], cell_true[~te])
            P[te] = est.posteriors(T["M"][te], T["Mop"][te])
        leak = leakage_auc(P, T["y"], T["cond"], T["pos"], fold_of_pos)
        acc = cell_accuracy(P, T["y"], T["cond"])
        table[v] = {"leakage": round(float(leak), 4), "acc_authentic": round(acc["authentic"], 4), "acc_ai": round(acc["ai"], 4),
                    "eligible": bool(leak <= C.LEAK_SELECT)}
        Ps[v] = P
    elig = [v for v in C.EST_VARIANTS if table[v]["eligible"]]
    if not elig:
        return None, None, table, fold_of_pos
    v = sorted(elig, key=lambda v: (-(table[v]["acc_authentic"] + table[v]["acc_ai"]), C.EST_VARIANTS.index(v)))[0]
    return v, Ps[v], table, fold_of_pos
