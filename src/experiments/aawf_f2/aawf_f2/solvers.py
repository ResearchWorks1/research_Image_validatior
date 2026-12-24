"""AAWF-F2 solvers (exact, deterministic; discrete-grid optima). Z = calibrated logits (rows x K) of the chosen detector set."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from aawf_f2 import core as C
from aawf_r3d9 import core as K9


def _auc(f, y):
    return K9.auc_pairs(f[y == 0], f[y == 1])


def _tpr_stats(Fm, y, cond, tau):
    pos = y == 1
    tpr = (Fm[pos] >= tau).mean(0)
    mins = np.min(np.stack([(Fm[pos & (cond == c)] >= tau).mean(0) for c in C.K_TRAIN if np.any(pos & (cond == c))]), 0)
    return tpr, mins


def _pick(G, tpr, mins, Fm, y, dino_col, extra_order=None):
    """lexicographic: TPR, min-condition TPR, pooled AUC, DINOv2 weight, grid order."""
    best = np.flatnonzero(np.isclose(tpr, tpr.max(), atol=1e-12))
    best = best[np.isclose(mins[best], mins[best].max(), atol=1e-12)]
    if len(best) > 1:
        aucs = np.array([_auc(Fm[:, i], y) for i in best])
        best = best[np.isclose(aucs, aucs.max(), atol=1e-12)]
    if len(best) > 1 and dino_col is not None:
        dw = G[best, dino_col]
        best = best[np.isclose(dw, dw.max())]
    return int(best[0])


def np_fix(Z, y, cond, alpha, dino_col=None, G=None):
    G = C.simplex_grid(Z.shape[1]) if G is None else G
    Fm = Z @ G.T
    tau = C.tau_rob_matrix(Fm, y, cond, alpha)
    tpr, mins = _tpr_stats(Fm, y, cond, tau)
    i = _pick(G, tpr, mins, Fm, y, dino_col)
    return {"w": G[i], "tpr": float(tpr[i]), "min_tpr": float(mins[i]), "tau": float(tau[i])}


def ada_scores(Z, cell, W):
    f = np.zeros(len(Z))
    for g, w in W.items():
        m = cell == g
        f[m] = Z[m] @ w
    return f


def np_ada(Z, y, cond, cell, alpha, w0, dino_col=None, G=None):
    """Block-coordinate ascent over cells (fixed order), <= SWEEPS sweeps; a cell keeps w0 unless the gain >= GUARD."""
    G = C.simplex_grid(Z.shape[1]) if G is None else G
    W = {g: np.array(w0, float) for g in C.CELLS}
    i0 = int(np.argmin(np.abs(G - np.asarray(w0)).sum(1)))
    history = []
    for sweep in range(C.SWEEPS):
        changed = False
        for g in C.CELLS:
            m = cell == g
            if not m.any():
                continue
            f = ada_scores(Z, cell, W)
            Fm = np.repeat(f[:, None], len(G), 1)
            Fm[m] = Z[m] @ G.T
            tau = C.tau_rob_matrix(Fm, y, cond, alpha)
            tpr, mins = _tpr_stats(Fm, y, cond, tau)
            i = _pick(G, tpr, mins, Fm, y, dino_col)
            cand = G[i] if tpr[i] - tpr[i0] >= C.GUARD else G[i0]
            if not np.allclose(cand, W[g]):
                W[g] = cand.copy(); changed = True
        f = ada_scores(Z, cell, W)
        tau = C.tau_rob(f, y, cond, alpha)
        history.append(float(np.mean(f[y == 1] >= tau)))
        if not changed:
            break
    return {"W": {g: w.tolist() for g, w in W.items()}, "tpr_history": history}


def an_transform(Z12, kappa):
    """columns: [min(z1, z2 + kappa), z2]"""
    return np.column_stack([np.minimum(Z12[:, 0], Z12[:, 1] + kappa), Z12[:, 1]])


def an_fit(Z12, y, cond, alpha):
    best = None
    for kappa in C.KAPPAS:                      # increasing kappa: ties keep the smaller kappa (stronger anchor)
        r = np_fix(an_transform(Z12, kappa), y, cond, alpha, dino_col=1)
        key = (round(r["tpr"], 12), round(r["min_tpr"], 12))
        if best is None or key > best[0]:
            best = (key, dict(r, kappa=kappa))
    return best[1]


def balanced_weights(y, cond):
    w = np.ones(len(y))
    for c in np.unique(cond):
        for lab in (0, 1):
            m = (cond == c) & (y == lab)
            if m.any():
                w[m] = 1.0 / m.sum()
    return w / w.sum()


def _ll(f, y, w):
    p = np.clip(expit(f), 1e-12, 1 - 1e-12)
    return float(-np.sum(w * (y * np.log(p) + (1 - y) * np.log(1 - p))) / np.sum(w))


def _logit_fit(f, y, w):
    from sklearn.linear_model import LogisticRegression
    m = LogisticRegression(C=1e6, max_iter=2000).fit(f.reshape(-1, 1), y, sample_weight=w * len(w))
    return float(m.coef_[0, 0]), float(m.intercept_[0])


def ll_simplex(Z, y, cond, G=None):
    G = C.simplex_grid(Z.shape[1]) if G is None else G
    w = balanced_weights(y, cond); best = None
    for i, g in enumerate(G):
        f = Z @ g; s, b = _logit_fit(f, y, w)
        if s <= 0:
            continue
        L = _ll(s * f + b, y, w)
        if best is None or L < best[0] - 1e-12:
            best = (L, i, s, b)
    return {"w": G[best[1]], "s": best[2], "b": best[3], "loss": best[0]}


def cond_losses(f, y, cond):
    out = []
    for c in np.unique(cond):
        l = []
        for lab in (0, 1):
            m = (cond == c) & (y == lab)
            if m.any():
                p = np.clip(expit(f[m]), 1e-12, 1 - 1e-12)
                l.append(-np.mean(np.log(p) if lab == 1 else np.log(1 - p)))
        out.append(np.mean(l))
    return np.array(out)


def _dro_sb(f, y, cond, start):
    obj = lambda t: float(np.max(cond_losses(np.exp(t[0]) * f + t[1], y, cond)))
    r = minimize(obj, np.array([np.log(max(start[0], 1e-3)), start[1]]), method="Nelder-Mead",
                 options={"xatol": 1e-6, "fatol": 1e-7, "maxiter": 400})
    return float(np.exp(r.x[0])), float(r.x[1]), float(r.fun)


def dro_fix(Z, y, cond, G=None):
    G = C.simplex_grid(Z.shape[1]) if G is None else G
    w = balanced_weights(y, cond); best = None
    for i, g in enumerate(G):
        f = Z @ g; s0, b0 = _logit_fit(f, y, w)
        s, b, v = _dro_sb(f, y, cond, (abs(s0), b0))
        if best is None or v < best[0] - 1e-12:
            best = (v, i, s, b)
    return {"w": G[best[1]], "s": best[2], "b": best[3], "max_loss": best[0]}


def dro_ada(Z, y, cond, cell, base, G=None):
    G = C.simplex_grid(Z.shape[1]) if G is None else G
    W = {g: np.array(base["w"], float) for g in C.CELLS}; s, b = base["s"], base["b"]
    for sweep in range(C.SWEEPS):
        changed = False
        for g in C.CELLS:
            m = cell == g
            if not m.any():
                continue
            f = ada_scores(Z, cell, W)
            vals = []
            for gp in G:
                ff = f.copy(); ff[m] = Z[m] @ gp
                vals.append(np.max(cond_losses(s * ff + b, y, cond)))
            cand = G[int(np.argmin(vals))]
            if not np.allclose(cand, W[g]):
                W[g] = cand.copy(); changed = True
        if not changed:
            break
    s, b, v = _dro_sb(ada_scores(Z, cell, W), y, cond, (s, b))
    return {"W": {g: w.tolist() for g, w in W.items()}, "s": s, "b": b, "max_loss": v}
