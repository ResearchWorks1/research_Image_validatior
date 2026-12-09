"""AAWF-F1 fusion: level-0 detectors (R3-D9 recipes re-selected inside folds), level-1 calibration, condition estimator,
OOD fallback, reliability table, the nine methods + ablations, training-only operating points and conformal quantiles,
and the fully nested source-grouped procedure.

Data layout for one seed and one photo set (positions 0..n-1, one photo each):
  FEAT[cond][view][backbone][type] -> (n, d) features (types A, F; plus A1, V where computed)
  MEAS[cond][type]                 -> (n, 17) label-free measurements of the received image
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from aawf_f1 import core as F
from aawf_r3d9 import core as K9

DETS = list(F.DETECTORS)


# ------------------------------------------------------------------------------------------------ level 0
def _own(contrast):
    return {"TF": ("A", "F"), "TV": ("A1", "V")}[contrast]


def _auc(neg, pos):
    return K9.auc_pairs(np.asarray(neg), np.asarray(pos))


def select_recipe(contrast, backbone, FEAT, idx, groups, salt):
    """R3-D9 rule inside the given training photos: (view, C) by pooled grouped-CV AUC on the contrast's own task (clean);
    ties -> smaller C, then Vg."""
    idx = np.asarray(idx)
    sub = [groups[i] for i in idx]
    n_, p_ = _own(contrast)
    table = {}
    for v in F.VIEWS:
        Fv = FEAT["clean"][v][backbone]
        for C in F.C_GRID:
            sn, sp = np.full(len(idx), np.nan), np.full(len(idx), np.nan)
            for tr, te in F.folds(sub, 4, salt):
                X, y, _ = K9.training_set(contrast, Fv, idx[tr], groups)
                m = K9.make_model(C).fit(X, y)
                sn[te] = m.decision_function(Fv[n_][idx[te]]); sp[te] = m.decision_function(Fv[p_][idx[te]])
            table[(v, C)] = _auc(sn, sp)
    best = sorted(table, key=lambda vc: (-round(table[vc], 10), vc[1], F.VIEWS.index(vc[0])))[0]
    return best[0], best[1], {f"{v}|{C}": round(a, 4) for (v, C), a in table.items()}


def fit_detector(det, FEAT, idx, groups, salt):
    contrast, backbone = F.DETECTORS[det]
    v, C, table = select_recipe(contrast, backbone, FEAT, idx, groups, salt)
    X, y, _ = K9.training_set(contrast, FEAT["clean"][v][backbone], np.asarray(idx), groups)
    return {"det": det, "view": v, "C": C, "model": K9.make_model(C).fit(X, y), "table": table}


def score_detector(d, FEAT, idx):
    """-> {(cond, type): raw logits for photos idx}"""
    b = F.DETECTORS[d["det"]][1]
    out = {}
    for cond in FEAT:
        for t, X in FEAT[cond][d["view"]][b].items():
            out[(cond, t)] = d["model"].decision_function(X[np.asarray(idx)])
    return out


def level0_cross(FEAT, idx, groups, salt, k=4):
    """Out-of-fold raw level-0 scores over the photos idx: each photo scored by detectors trained (with recipe re-selection)
    on the other folds of idx only. -> Z[det][(cond, type)] = (n,) with nan outside idx; and the recipe choices."""
    idx = np.asarray(idx)
    n = len(groups)
    Z = {d: {} for d in DETS}
    choices = []
    for j, (tr, te) in enumerate(F.folds([groups[i] for i in idx], k, salt)):
        for det in DETS:
            m = fit_detector(det, FEAT, idx[tr], groups, f"{salt}|sel{j}")
            choices.append({"fold": j, "det": det, "view": m["view"], "C": m["C"]})
            for key, s in score_detector(m, FEAT, idx[te]).items():
                Z[det].setdefault(key, np.full(n, np.nan))[idx[te]] = s
    return Z, choices


# ------------------------------------------------------------------------------------------------ level-1 rows
def make_rows(Z, MEAS, idx, conds, types=(("A", 0), ("F", 1))):
    """Rows for photos idx: pos, cond, type, y, R (n, 3 raw logits), M (n, 17), Q (n, 4 true families), pair (other-class row)."""
    pos, cnd, typ, y, R, M, Q = [], [], [], [], [], [], []
    for c in conds:
        for t, lab in types:
            if (c, t) not in Z[DETS[0]]:
                continue
            for i in idx:
                pos.append(i); cnd.append(c); typ.append(t); y.append(lab)
                R.append([Z[d][(c, t)][i] for d in DETS]); M.append(MEAS[c][t][i]); Q.append(F.family_vector(c))
    T = {"pos": np.array(pos, int), "cond": np.array(cnd), "type": np.array(typ), "y": np.array(y, float),
         "R": np.array(R, float), "M": np.array(M, float), "Q": np.array(Q, float)}
    key = {(p, c, t): r for r, (p, c, t) in enumerate(zip(T["pos"], T["cond"], T["type"]))}
    other = {"A": "F", "F": "A", "A1": "V", "V": "A1"}
    T["pair"] = np.array([key.get((p, c, other[t]), r) for r, (p, c, t) in enumerate(zip(T["pos"], T["cond"], T["type"]))], int)
    assert np.all(np.isfinite(T["R"])), "every level-1 row needs an out-of-fold level-0 score"
    return T


def subset(T, mask):
    mask = np.asarray(mask)
    S = {k: v[mask] for k, v in T.items() if k != "pair"}
    old = np.where(mask)[0]; remap = -np.ones(len(T["y"]), int); remap[old] = np.arange(len(old))
    p = remap[T["pair"][old]]
    S["pair"] = np.where(p >= 0, p, np.arange(len(old)))
    return S


def row_weights(T):
    """classes balanced and conditions equal."""
    w = np.ones(len(T["y"]))
    for c in np.unique(T["cond"]):
        for lab in (0, 1):
            m = (T["cond"] == c) & (T["y"] == lab)
            if m.any():
                w[m] = 1.0 / m.sum()
    return w / w.sum()


# ------------------------------------------------------------------------------------------------ level-1 components
def fit_platt(r, y):
    from sklearn.linear_model import LogisticRegression
    m = LogisticRegression(C=1e6, max_iter=1000).fit(r.reshape(-1, 1), y)
    return float(m.coef_[0, 0]), float(m.intercept_[0])


class Estimator:
    """4 one-vs-rest logistic models for the degradation families + Mahalanobis OOD with a cross-fitted threshold."""
    def fit(self, M, Q, pos, groups_of_pos, salt):
        from sklearn.covariance import LedoitWolf
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        self.sc = StandardScaler().fit(M)
        Xs = self.sc.transform(M)
        self.lr = []
        for j in range(Q.shape[1]):
            yj = Q[:, j]
            self.lr.append(LogisticRegression(C=1.0, max_iter=2000).fit(Xs, yj) if 0 < yj.sum() < len(yj) else float(yj.mean()))
        self.lw = LedoitWolf().fit(Xs)
        up = np.unique(pos)
        d = np.full(len(pos), np.nan)
        for tr, te in F.folds([groups_of_pos[p] for p in up], 4, salt):
            mtr, mte = np.isin(pos, up[tr]), np.isin(pos, up[te])
            lw = LedoitWolf().fit(Xs[mtr])
            d[mte] = lw.mahalanobis(Xs[mte])
        self.thr = float(np.quantile(d, 0.99))
        return self

    def qhat(self, M):
        Xs = self.sc.transform(M)
        return np.column_stack([m.predict_proba(Xs)[:, 1] if not isinstance(m, float) else np.full(len(M), m) for m in self.lr])

    def ood(self, M):
        return self.lw.mahalanobis(self.sc.transform(M)) > self.thr


def softplus(u):
    return np.logaddexp(0.0, u)


def gated_logit(theta, Zc, G, Hm):
    K, J = Zc.shape[1], G.shape[1]
    b0, a = theta[0], theta[1:1 + K]
    Bm = theta[1 + K:1 + K + K * J].reshape(K, J)
    c = theta[1 + K + K * J:]
    U = a[None, :] + G @ Bm.T
    return b0 + np.sum(softplus(U) * Zc, 1) + (Hm @ c if Hm.shape[1] else 0.0), U


def fit_gated(Zc, G, Hm, y, w, lam, n_photos):
    """min sum_i w_i logloss_i + (lam / n_photos) * (||B||^2 + ||c||^2) + (1e-3 / n_photos) * ||a||^2.
    Only the ADAPTIVE terms (gates B, disagreement c) are shrunk by lambda, towards the fixed-weight solution; the base
    weights a get a tiny fixed ridge (numerical stability). Weights >= 0 by softplus. Deterministic L-BFGS-B."""
    K, J, Hd = Zc.shape[1], G.shape[1], Hm.shape[1]
    pv = np.concatenate([[0.0], np.full(K, 1e-3), np.full(K * J + Hd, lam)]) / max(n_photos, 1)

    def fg(theta):
        f, U = gated_logit(theta, Zc, G, Hm)
        p = expit(f)
        loss = -np.sum(w * (y * np.log(np.clip(p, 1e-12, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-12, 1))))
        r = w * (p - y)
        sig = expit(U)
        ga = (r[:, None] * sig * Zc)
        g = np.concatenate([[r.sum()], ga.sum(0), (ga.T @ G).ravel(), Hm.T @ r if Hd else []])
        loss += np.sum(pv * theta ** 2)
        g += 2 * pv * theta
        return loss, g
    theta0 = np.zeros(1 + K + K * J + Hd)
    res = minimize(fg, theta0, jac=True, method="L-BFGS-B", options={"maxiter": 2000, "gtol": 1e-8})
    return res.x


def disagreement(Zc):
    return np.column_stack([np.abs(Zc[:, 0] - Zc[:, 1]), Zc.std(1), (np.sign(Zc[:, 0]) != np.sign(Zc[:, 1])).astype(float)])


PROTO = {c: F.family_vector(c) for c in F.K_TRAIN}


def m6r_logit(Zc, qh, rel):
    conds = list(rel)
    P = np.array([PROTO[c] for c in conds])
    d2 = ((qh[:, None, :] - P[None]) ** 2).sum(2)
    pi = np.exp(-(d2 - d2.min(1, keepdims=True)) / 0.1); pi /= pi.sum(1, keepdims=True)
    A = np.array([[max(0.0, rel[c][k] - 0.5) for k in range(Zc.shape[1])] for c in conds])
    wk = pi @ A
    s = wk.sum(1, keepdims=True)
    wk = np.where(s > 0, wk / np.where(s > 0, s, 1), 1.0 / Zc.shape[1])
    return np.sum(wk * Zc, 1), wk


class Level1Core:
    """Everything fitted on one set of level-1 training rows (K_train, A and F)."""
    def fit(self, T, groups_of_pos, salt, lams):
        self.platt = [fit_platt(T["R"][:, k], T["y"]) for k in range(len(DETS))]
        Zc = self.calib(T["R"])
        self.est = Estimator().fit(T["M"], T["Q"], T["pos"], groups_of_pos, salt + "|ood")
        qh = self.est.qhat(T["M"])
        self.rel = {c: [_auc(Zc[(T["cond"] == c) & (T["y"] == 0), k], Zc[(T["cond"] == c) & (T["y"] == 1), k]) for k in range(len(DETS))]
                    for c in F.K_TRAIN if (T["cond"] == c).any()}
        pooled = [_auc(Zc[T["y"] == 0, k], Zc[T["y"] == 1, k]) for k in range(len(DETS))]
        self.best = int(np.argmax(pooled)); self.pooled_auc = pooled
        w, y = row_weights(T), T["y"]
        n_ph = len(np.unique(T["pos"]))
        self.perm_train = F.rng_of("aawf_f1_noq", salt).permutation(len(y))
        E = np.zeros((len(y), 0))
        inputs = {"M5": (E, E), "M6": (qh, E), "M6noq": (qh[self.perm_train], E), "M7": (qh, disagreement(Zc)), "M8": (T["Q"], E)}
        self.theta = {m: {lam: fit_gated(Zc, G, Hm, y, w, lam, n_ph) for lam in lams} for m, (G, Hm) in inputs.items()}
        self.salt = salt
        return self

    def calib(self, R):
        return np.column_stack([a * R[:, k] + b for k, (a, b) in enumerate(self.platt)])

    def predict(self, T, lam_of, swap=True):
        """-> dict method -> logit, and aux. lam_of: method -> lambda (must be among the fitted ones)."""
        Zc = self.calib(T["R"])
        qh = self.est.qhat(T["M"]); ood = self.est.ood(T["M"])
        E = np.zeros((len(Zc), 0))
        out = {"M1": Zc[:, 0], "M2": Zc[:, 1], "M3": Zc[:, 2], "M4": Zc.mean(1), "BEST": Zc[:, self.best]}
        perm = F.rng_of("aawf_f1_noq_pred", self.salt, len(Zc)).permutation(len(Zc))
        G = {"M5": E, "M6": qh, "M6noq": qh[perm], "M7": qh, "M8": T["Q"]}
        H = {"M5": E, "M6": E, "M6noq": E, "M7": disagreement(Zc), "M8": E}
        U6 = None
        for m in F.GATED:
            out[m], U = gated_logit(self.theta[m][lam_of[m]], Zc, G[m], H[m])
            if m == "M6":
                U6 = U
        out["M6r"], w6r = m6r_logit(Zc, qh, self.rel)
        if swap:
            out["M6swap"], _ = gated_logit(self.theta["M6"][lam_of["M6"]], Zc, qh[T["pair"]], E)
        for m in ("M6", "M6r", "M7"):                       # unknown-condition fallback
            out[m] = np.where(ood, out["M5"], out[m])
        aux = {"z": Zc, "qhat": qh, "ood": ood, "w_M6": softplus(U6), "w_M6r": w6r, "d": disagreement(Zc)}
        return out, aux


def _logloss(f, y, w):
    p = np.clip(expit(f), 1e-12, 1 - 1e-12)
    return float(-np.sum(w * (y * np.log(p) + (1 - y) * np.log(1 - p))) / np.sum(w))


EVAL_METHODS = F.METHODS + ["BEST", "M6noq", "M6swap"]


def fit_level1(T, groups_of_pos, salt, lams=F.LAMBDAS):
    """Cross-fit over inner folds (lambda per gated method by inner log-loss), final core on all rows, and every
    threshold / conformal quantile from the inner out-of-fold fused scores (training data only)."""
    up = np.unique(T["pos"])
    oof = {lam: {} for lam in lams}; aux_oof = {}
    n = len(T["y"])
    for j, (tr, te) in enumerate(F.folds([groups_of_pos[p] for p in up], 4, salt + "|cf")):
        mtr, mte = np.isin(T["pos"], up[tr]), np.isin(T["pos"], up[te])
        core = Level1Core().fit(subset(T, mtr), groups_of_pos, f"{salt}|cf{j}", lams)
        Tte = subset(T, mte)
        for lam in lams:
            o, a = core.predict(Tte, {m: lam for m in F.GATED})
            for m, v in o.items():
                oof[lam].setdefault(m, np.full(n, np.nan))[mte] = v
            if lam == lams[0]:
                for k, v in a.items():
                    aux_oof.setdefault(k, np.full((n,) + np.shape(v)[1:], np.nan))[mte] = v
    w = row_weights(T)
    lam_of = {m: sorted(lams, key=lambda l: (round(_logloss(oof[l][m], T["y"], w), 10), -l))[0] for m in F.GATED}
    fused = {m: (oof[lam_of[m]][m] if m in F.GATED else oof[lams[0]][m]) for m in oof[lams[0]]}
    ood = aux_oof["ood"].astype(bool)                       # OOD fallback uses M5 at ITS selected lambda
    fused["M6"] = np.where(ood, fused["M5"], oof[lam_of["M6"]]["M6"])
    fused["M7"] = np.where(ood, fused["M5"], oof[lam_of["M7"]]["M7"])
    fused["M6r"] = np.where(ood, fused["M5"], oof[lams[0]]["M6r"])
    fused["M6swap"] = oof[lam_of["M6"]]["M6swap"]
    core = Level1Core().fit(T, groups_of_pos, salt + "|final", sorted({lam_of[m] for m in F.GATED}))
    L1 = {"core": core, "lam": lam_of, "thr": thresholds(fused, T, aux_oof, groups_of_pos, salt), "inner_oof": fused, "inner_aux": aux_oof}
    return L1


# ------------------------------------------------------------------------------------------------ operating points, conformal
def cell_of(qh):
    """estimated condition family cell: 'clean' when max q_hat < 0.5, else the argmax family."""
    qh = np.atleast_2d(qh)
    return np.where(qh.max(1) < 0.5, "clean", np.array(F.FAMILIES)[qh.argmax(1)])


def _conf_q(scores, alpha):
    n = len(scores)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    return float(np.inf) if k > n else float(np.sort(scores)[k - 1])


def thresholds(fused, T, aux, groups_of_pos, salt):
    y = T["y"]; out = {}
    cells = cell_of(aux["qhat"])
    rng = F.rng_of("aawf_f1_conformal", salt)
    order = rng.permutation(len(y))                         # one score per photo per (class, cell): first in a seeded order
    seen, pick = set(), np.zeros(len(y), bool)
    for r in order:
        key = (T["pos"][r], y[r], cells[r])
        if key not in seen:
            seen.add(key); pick[r] = True
    seen2, pick_cls = set(), np.zeros(len(y), bool)         # class-only fallback: one per photo per class
    for r in order:
        if (T["pos"][r], y[r]) not in seen2:
            seen2.add((T["pos"][r], y[r])); pick_cls[r] = True
    dz = np.abs(aux["z"][:, 0] - aux["z"][:, 1])
    out["disagree_p90"] = float(np.quantile(dz, 0.90))
    for m, f in fused.items():
        p = expit(f)
        q = {}
        for lab in (0, 1):
            s_all = 1 - (p if lab == 1 else 1 - p)
            for alpha in (0.10, 0.02):
                base = s_all[pick_cls & (y == lab)]
                q[f"{lab}|*|{alpha}"] = _conf_q(base, alpha)
                for c in ["clean"] + F.FAMILIES:
                    sel = pick & (y == lab) & (cells == c)
                    q[f"{lab}|{c}|{alpha}"] = _conf_q(s_all[sel], alpha) if sel.sum() >= 20 else q[f"{lab}|*|{alpha}"]
        out[m] = {"tau": float(np.quantile(f[y == 0], 0.95)), "tau_tpr80": float(np.quantile(f[y == 1], 0.20)),
                  "delta_cov80": float(np.quantile(np.abs(p - 0.5), 0.20)), "conformal": q}
    return out


def decide(m, f, aux, thr):
    """-> dict of decisions for method m on rows: op1 (AI flag), op2, op3 (abstain flag + AI flag), conformal set + decision."""
    t = thr[m if m != "M6swap" else "M6swap"]
    p = expit(f)
    cells = cell_of(aux["qhat"]); ood = aux["ood"].astype(bool)
    inc = {}
    for lab in (0, 1):
        s = 1 - (p if lab == 1 else 1 - p)
        q = np.array([t["conformal"][f"{lab}|{c}|{0.02 if o else 0.10}"] for c, o in zip(cells, ood)])
        inc[lab] = s <= q
    dec = np.where(inc[1] & ~inc[0], 1, np.where(inc[0] & ~inc[1], 0, -1))
    dz = np.abs(aux["z"][:, 0] - aux["z"][:, 1])
    dis = (np.sign(aux["z"][:, 0]) != np.sign(aux["z"][:, 1])) & (dz > thr["disagree_p90"])
    return {"op1": f >= t["tau"], "op2": f >= t["tau_tpr80"], "op3_abstain": np.abs(p - 0.5) < t["delta_cov80"], "op3_ai": p >= 0.5,
            "set_auth": inc[0], "set_ai": inc[1], "conf_dec": dec, "conf_dec_dis": np.where(dis, -1, dec)}


# ------------------------------------------------------------------------------------------------ nested procedure (S)
def run_seed(FEAT, MEAS, groups, log=print, k_outer=5):
    """Fully nested S procedure for one seed. -> prediction table over outer-test rows, per-fold records, Z_out."""
    n = len(groups)
    gpos = {i: groups[i] for i in range(n)}
    conds_all = [c for c in F.K_TRAIN + F.K_UNK if c in FEAT]
    table = {"rows": [], "pred": {}, "dec": {}, "aux": {}}
    records = []
    Z_out = {d: {} for d in DETS}
    for o, (tr, te) in enumerate(F.folds(groups, k_outer, "outer")):
        Zin, ch_in = level0_cross(FEAT, tr, groups, f"inner|{o}")
        dets = {d: fit_detector(d, FEAT, tr, groups, f"sel|{o}") for d in DETS}
        Zte = {d: score_detector(dets[d], FEAT, te) for d in DETS}
        Zfull = {d: {} for d in DETS}
        for d in DETS:
            for key, s in Zte[d].items():
                Zfull[d].setdefault(key, np.full(n, np.nan))[te] = s
                Z_out[d].setdefault(key, np.full(n, np.nan))[te] = s
        T = make_rows(Zin, MEAS, tr, [c for c in F.K_TRAIN if c in FEAT])
        L1 = fit_level1(T, gpos, f"l1|{o}")
        Tm = make_rows(Zfull, MEAS, te, conds_all)
        Ts = make_rows(Zfull, MEAS, te, [c for c in F.K_TRAIN if c in FEAT], types=(("A1", 0), ("V", 1)))
        for part, TT in (("AF", Tm), ("AV", Ts)):
            out, aux = L1["core"].predict(TT, L1["lam"])
            dec = {m: decide(m, out[m], aux, L1["thr"]) for m in EVAL_METHODS}
            table["rows"].append({"part": part, "fold": o, "pos": TT["pos"], "cond": TT["cond"], "type": TT["type"], "y": TT["y"]})
            for m, v in out.items():
                table["pred"].setdefault(m, []).append(v)
            for m, dd in dec.items():
                for k2, v in dd.items():
                    table["dec"].setdefault(f"{m}|{k2}", []).append(v)
            for k2, v in aux.items():
                table["aux"].setdefault(k2, []).append(v)
        records.append({"fold": o, "train_photos": len(tr), "test_photos": len(te), "lambda": L1["lam"],
                        "best_single": DETS[L1["core"].best], "best_pooled_auc_train": [round(a, 4) for a in L1["core"].pooled_auc],
                        "recipes_outer": {d: {"view": dets[d]["view"], "C": dets[d]["C"]} for d in DETS},
                        "recipes_inner": ch_in, "ood_threshold": L1["core"].est.thr,
                        "tau": {m: L1["thr"][m]["tau"] for m in EVAL_METHODS},
                        "weights_M5": weights_summary(L1["core"], L1["lam"])})
        log(f"[nested] fold {o}: lambda {L1['lam']} | best single {DETS[L1['core'].best]} | recipes "
            f"{ {d: (dets[d]['view'], dets[d]['C']) for d in DETS} }")
    flat = {"rows": {k: np.concatenate([r[k] for r in table["rows"]]) for k in ("pos", "cond", "type", "y")},
            "part": np.concatenate([[r["part"]] * len(r["y"]) for r in table["rows"]]),
            "fold": np.concatenate([[r["fold"]] * len(r["y"]) for r in table["rows"]]),
            "pred": {m: np.concatenate(v) for m, v in table["pred"].items()},
            "dec": {m: np.concatenate(v) for m, v in table["dec"].items()},
            "aux": {k: np.concatenate(v) for k, v in table["aux"].items()}}
    return flat, records, Z_out


def weights_summary(core, lam):
    th = core.theta["M5"][lam["M5"]]
    return [round(float(softplus(a)), 4) for a in th[1:1 + len(DETS)]]


# ------------------------------------------------------------------------------------------------ final (for C, X, E)
def fit_final(Z_out, MEAS, groups):
    gpos = {i: g for i, g in enumerate(groups)}
    T = make_rows(Z_out, MEAS, np.arange(len(groups)), [c for c in F.K_TRAIN if (c, "A") in Z_out[DETS[0]]])
    return fit_level1(T, gpos, "l1|final")


def frozen_raw(models9, FEAT, recipes):
    """Raw logits of the frozen R3-D9 models. models9[det] = npz dict (mean, scale, coef, intercept); recipes[det]['view']."""
    Z = {d: {} for d in DETS}
    for d in DETS:
        b = F.DETECTORS[d][1]; mod = models9[d]; v = recipes[d]["view"]
        for cond in FEAT:
            for t, X in FEAT[cond][v][b].items():
                Z[d][(cond, t)] = ((X - mod["mean"]) / mod["scale"]) @ mod["coef"] + mod["intercept"][0]
    return Z


def predict_set(L1, Z, MEAS, n, conds, types=(("A", 0), ("F", 1))):
    T = make_rows(Z, MEAS, np.arange(n), conds, types)
    out, aux = L1["core"].predict(T, L1["lam"])
    dec = {m: decide(m, out[m], aux, L1["thr"]) for m in EVAL_METHODS}
    return T, out, aux, dec
