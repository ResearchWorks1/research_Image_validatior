"""AAWF-F3 level-0 wrapper: the AAWF-F1 level-0 procedure (select_recipe / fit_detector / level0_cross) with ONE change:
the training rows of each candidate fit can include degraded K_train conditions (design v5 §4.1, §5.3).

Mirrors aawf_f1/fusion.py line by line (folds, salts, search order, tie-breaks, pooled inner OOF AUC). With
train_conds == ["clean"] and the F1 selection objective it must reproduce F1 exactly (gate T1). Every real fit goes through
core.FitGuard, so nothing here can fit a real model without a written approval record. P6 (C4): every entry point refuses a factory
that is not a FitGuard, a counting wrapper around one, or a registered test stub (core.assert_guarded_factory).

P1 (2026-11-30): optional `exclude_conds` (LOFO, design v5 §5.5). With the default (None) every function behaves exactly as before
(golden test t_p1_default_paths_unchanged). When given, the excluded conditions can enter neither training rows nor the selection
objective, and any attempt raises.
"""
from __future__ import annotations

import numpy as np

from aawf_f3 import core as K


def training_rows(M, contrast, FEAT, v, b, idx, groups, train_conds, clean_weight=None, forbid=()):
    """Stack K9.training_set over train_conds (fixed order = train_conds order). Returns X, y, w (sample weights or None).
    forbid: held-out conditions (LOFO) that must never enter training rows."""
    Xs, ys, ws = [], [], []
    for c in train_conds:
        K.check_condition(c)
        if c not in K.K_TRAIN:
            raise ValueError(f"only K_train conditions may enter training rows: {c}")
        if c in forbid:
            raise ValueError(f"held-out condition in training rows: {c}")
        X, y, _ = M["K9"].training_set(contrast, FEAT[c][v][b], np.asarray(idx), groups)
        Xs.append(X); ys.append(y)
        if clean_weight is not None:
            nd = len(train_conds) - 1
            ws.append(np.full(len(y), clean_weight if c == "clean" else (1 - clean_weight) / max(nd, 1)))
    w = np.concatenate(ws) if clean_weight is not None else None
    return np.vstack(Xs), np.concatenate(ys), w


def _fit(model, X, y, w):
    if w is None:
        return model.fit(X, y)
    return model.fit(X, y, logisticregression__sample_weight=w)


def select_recipe(M, factory, contrast, backbone, FEAT, idx, groups, salt, train_conds, objective="f1_clean_auc", clean_weight=None,
                  exclude_conds=None):
    """F1 rule: (view, C) by pooled grouped-CV AUC; ties -> smaller C, then Vg. Objective f1_clean_auc scores the clean own-task
    rows of the held-out inner photos (identical to F1). pooled_ktrain_auc (sensitivity arms only) pools own-task rows of all
    K_train conditions of the held-out inner photos."""
    K.assert_guarded_factory(factory)                      # C4 (P6): no raw model factory reaches a fit
    F, FU = M["F1"], M["FU"]
    idx = np.asarray(idx)
    sub = [groups[i] for i in idx]
    n_, p_ = FU._own(contrast)
    eval_conds = ["clean"] if objective == "f1_clean_auc" else list(K.K_TRAIN)
    forbid = tuple(exclude_conds or ())
    if forbid:
        eval_conds = [c for c in eval_conds if c not in forbid]
        if not eval_conds or set(train_conds) & set(forbid):
            raise ValueError(f"held-out conditions {forbid} in the selection objective or training conditions")
    table = {}
    for v in F.VIEWS:
        for C in F.C_GRID:
            sn = {c: np.full(len(idx), np.nan) for c in eval_conds}; sp = {c: np.full(len(idx), np.nan) for c in eval_conds}
            for tr, te in F.folds(sub, 4, salt):
                X, y, w = training_rows(M, contrast, FEAT, v, backbone, idx[tr], groups, train_conds, clean_weight, forbid)
                m = _fit(factory(C), X, y, w)
                for c in eval_conds:
                    Fv = FEAT[c][v][backbone]
                    sn[c][te] = m.decision_function(Fv[n_][idx[te]]); sp[c][te] = m.decision_function(Fv[p_][idx[te]])
            table[(v, C)] = FU._auc(np.concatenate([sn[c] for c in eval_conds]), np.concatenate([sp[c] for c in eval_conds]))
    best = sorted(table, key=lambda vc: (-round(table[vc], 10), vc[1], F.VIEWS.index(vc[0])))[0]
    return best[0], best[1], {f"{v}|{C}": round(a, 4) for (v, C), a in table.items()}


def fit_detector(M, factory, det, FEAT, idx, groups, salt, arm, exclude_conds=None):
    """F1 fit_detector with arm-specific training rows for D1/D2 (D3 always clean-trained, identical in every arm).
    exclude_conds (LOFO): removed from the arm's training conditions; never in training rows or the selection objective."""
    K.assert_guarded_factory(factory)                      # C4 (P6)
    contrast, backbone = M["F1"].DETECTORS[det]
    a = K.ARMS[arm]
    conds = a["train_conds"] if det in K.DA_DETECTORS else ["clean"]
    objective = a["selection"] if det in K.DA_DETECTORS else "f1_clean_auc"
    cw = a.get("clean_weight") if det in K.DA_DETECTORS else None
    if exclude_conds:
        if "clean" in exclude_conds:
            raise ValueError("the clean condition can never be held out")
        conds = [c for c in conds if c not in exclude_conds]
        v, C, table = select_recipe(M, factory, contrast, backbone, FEAT, idx, groups, salt, conds, objective, cw, exclude_conds=exclude_conds)
        X, y, w = training_rows(M, contrast, FEAT, v, backbone, np.asarray(idx), groups, conds, cw, tuple(exclude_conds))
        return {"det": det, "view": v, "C": C, "model": _fit(factory(C), X, y, w), "table": table, "train_conds": conds}
    v, C, table = select_recipe(M, factory, contrast, backbone, FEAT, idx, groups, salt, conds, objective, cw)
    X, y, w = training_rows(M, contrast, FEAT, v, backbone, np.asarray(idx), groups, conds, cw)
    return {"det": det, "view": v, "C": C, "model": _fit(factory(C), X, y, w), "table": table, "train_conds": conds}


def level0_cross(M, factory, FEAT, idx, groups, salt, arm, k=4, exclude_conds=None):
    """F1 level0_cross with the F3 fit_detector (same folds, salts and recipe re-selection). exclude_conds: LOFO only."""
    K.assert_guarded_factory(factory)                      # C4 (P6)
    F, FU = M["F1"], M["FU"]
    idx = np.asarray(idx)
    n = len(groups)
    Z = {d: {} for d in FU.DETS}
    choices = []
    for j, (tr, te) in enumerate(F.folds([groups[i] for i in idx], k, salt)):
        for det in FU.DETS:
            m = (fit_detector(M, factory, det, FEAT, idx[tr], groups, f"{salt}|sel{j}", arm) if not exclude_conds else
                 fit_detector(M, factory, det, FEAT, idx[tr], groups, f"{salt}|sel{j}", arm, exclude_conds=exclude_conds))
            choices.append({"fold": j, "det": det, "view": m["view"], "C": m["C"]})
            for key, s in FU.score_detector(m, FEAT, idx[te]).items():
                Z[det].setdefault(key, np.full(n, np.nan))[idx[te]] = s
    return Z, choices
