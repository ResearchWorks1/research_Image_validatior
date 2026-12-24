"""AAWF-F2 nested pipeline. Level 0 = AAWF-F1 code and folds (exact reproduction); level 1 = F1 references (F1 code, F1 salts) and the F2
robust methods, cross-fitted over inner folds for thresholds, calibration, abstention and conformal quantiles (training folds only)."""
from __future__ import annotations

import numpy as np
from scipy.special import expit
from scipy.stats import beta as _beta

from aawf_f1 import core as F1, fusion as FU
from aawf_f2 import core as C, solvers as SV, estim as ES

SETS = {"base": [0, 1], "all3": [0, 1, 2], "d23": [1, 2], "d13": [0, 2]}
DINO = {"base": 1, "all3": 1, "d23": 0, "d13": None}
PARETO = [a for a in C.ALPHAS if a != C.ALPHA]


def method_names():
    m = ["R1", "R2", "R3", "F1M5S", "RF", "RA", "DROF", "DROA", "AN", "OR"]
    m += [f"{x}_{s}" for s in ("all3", "d23", "d13") for x in ("RF", "RA")]
    m += [f"{x}@{a}" for a in PARETO for x in ("RF", "RA", "AN")]
    return m


ADAPTIVE = {"RA", "DROA", "OR", "RA_all3", "RA_d23", "RA_d13"} | {f"RA@{a}" for a in PARETO}


def make_rows(Z, MEAS, MEASOP, idx, conds):
    T = FU.make_rows(Z, MEAS, idx, conds)
    Mop = []
    for c in conds:
        for t in ("A", "F"):
            if (c, t) not in Z[FU.DETS[0]]:
                continue
            for i in idx:
                Mop.append(MEASOP[c][t][i])
    T["Mop"] = np.array(Mop, float)
    T["cell_true"] = np.array([C.true_cell(c) for c in T["cond"]])
    return T


def _parse(name):
    base, alpha = (name.split("@")[0], float(name.split("@")[1])) if "@" in name else (name, C.ALPHA)
    kind, s = (base.split("_") + ["base"])[:2] if "_" in base else (base, "base")
    return kind, s, alpha


def fit_methods(Zc, y, cond, cells, cell_true, names, adaptive_ok):
    P = {}
    for name in names:
        kind, s, a = _parse(name)
        cols, dino = SETS[s], DINO[s]
        Z = Zc[:, cols]
        if kind in ("R1", "R2", "R3"):
            P[name] = {}
        elif kind == "F1M5S":
            P[name] = SV.ll_simplex(Z, y, cond)
        elif kind == "RF":
            P[name] = SV.np_fix(Z, y, cond, a, dino)
        elif kind in ("RA", "OR"):
            if not adaptive_ok and kind == "RA":
                P[name] = {"W": {g: P[name.replace("RA", "RF", 1)]["w"].tolist() for g in C.CELLS}, "not_evaluable": True}
                continue
            w0 = P[name.replace("RA", "RF", 1) if kind == "RA" else "RF"]["w"]
            P[name] = SV.np_ada(Z, y, cond, cells if kind == "RA" else cell_true, a, w0, dino)
        elif kind == "DROF":
            P[name] = SV.dro_fix(Z, y, cond)
        elif kind == "DROA":
            P[name] = SV.dro_ada(Z, y, cond, cells, P["DROF"]) if adaptive_ok else dict(P["DROF"], W={g: list(P["DROF"]["w"]) for g in C.CELLS})
        elif kind == "AN":
            P[name] = SV.an_fit(Z, y, cond, a)
    return P


def score_method(name, p, Zc, cells, cell_true):
    kind, s, a = _parse(name)
    Z = Zc[:, SETS[s]]
    if kind in ("R1", "R2", "R3"):
        return Zc[:, int(kind[1]) - 1]
    if kind in ("F1M5S", "RF"):
        return Z @ np.asarray(p["w"])
    if kind in ("RA", "OR"):
        return SV.ada_scores(Z, cells if kind == "RA" else cell_true, {g: np.asarray(w) for g, w in p["W"].items()})
    if kind == "DROF":
        return Z @ np.asarray(p["w"])
    if kind == "DROA":
        return SV.ada_scores(Z, cells, {g: np.asarray(w) for g, w in p["W"].items()})
    if kind == "AN":
        return SV.an_transform(Z, p["kappa"]) @ np.asarray(p["w"])
    raise ValueError(name)


def calibrators(R, y):
    return [FU.fit_platt(R[:, k], y) for k in range(R.shape[1])]


def apply_cal(cal, R):
    return np.column_stack([a * R[:, k] + b for k, (a, b) in enumerate(cal)])


def thresholds(f, y, cond, cells, alpha_own):
    t = {"ROB10": C.tau_rob(f, y, cond, C.ALPHA), "ROB05": C.tau_rob(f, y, cond, C.ALPHA_CONS), "POOL10": C.tau_pool(f, y, cond, C.ALPHA),
         "CELL10": C.tau_cells(f, y, cond, cells, C.ALPHA)}
    for a in C.ALPHAS:
        t[f"ROB@{a}"] = C.tau_rob(f, y, cond, a)
    t["OWN"] = C.tau_rob(f, y, cond, alpha_own)
    return t


def platt_cells(f, y, cells):
    pooled = FU.fit_platt(f, y)
    per = {}
    for g in C.CELLS:
        m = cells == g
        per[g] = FU.fit_platt(f[m], y[m]) if m.sum() >= 20 and len(np.unique(y[m])) == 2 else pooled
    return pooled, per


def p_cells(f, cells, per):
    return np.array([expit(per[g][0] * v + per[g][1]) for v, g in zip(f, cells)])


def risk_band(p, y, cells, target=0.05, conf=0.95):
    out = {}
    for g in C.CELLS:
        m = cells == g
        if not m.any():
            out[g] = 0.0; continue
        chosen = 0.5
        for d in np.arange(0, 0.50, 0.01):
            dec = m & (np.abs(p - 0.5) >= d)
            n = int(dec.sum())
            if n == 0:
                break
            err = int(np.sum(dec & ((p >= 0.5) != (y == 1))))
            ub = 1.0 if err == n else float(_beta.ppf(conf, err + 1, n - err))
            if ub <= target:
                chosen = float(round(d, 2)); break
        out[g] = chosen
    return out


def conformal_q(p, y, cells, pos, alpha=0.10):
    rng = np.random.default_rng(0); order = rng.permutation(len(y))
    pick, seen = np.zeros(len(y), bool), set()
    for r in order:
        k = (pos[r], y[r], cells[r])
        if k not in seen:
            seen.add(k); pick[r] = True
    q = {}
    for lab in (0, 1):
        s_all = 1 - (p if lab == 1 else 1 - p)
        base = s_all[pick & (y == lab)]
        q[(lab, "*")] = FU._conf_q(base, alpha)
        for g in C.CELLS:
            sel = pick & (y == lab) & (cells == g)
            q[(lab, g)] = FU._conf_q(s_all[sel], alpha) if sel.sum() >= 20 else q[(lab, "*")]
    return q


def fit_level1(T, gpos, salt, names=None):
    """Estimator selection, cross-fitted inner OOF scores, final fits, thresholds, calibration, abstention, conformal."""
    names = names or method_names()
    v, Pcf, table, fold_of_pos = ES.select(T, gpos, salt)
    adaptive_ok = v is not None
    cellsT = ES.cells_of(Pcf) if adaptive_ok else np.full(len(T["y"]), "clean")
    y, cond, ct = T["y"], T["cond"], T["cell_true"]
    oof = {m: np.full(len(y), np.nan) for m in names}
    for j in np.unique(fold_of_pos[T["pos"]]):
        tr = fold_of_pos[T["pos"]] != j; te = ~tr
        cal = calibrators(T["R"][tr], y[tr]); Zc = apply_cal(cal, T["R"])
        P = fit_methods(Zc[tr], y[tr], cond[tr], cellsT[tr], ct[tr], names, adaptive_ok)
        for m in names:
            oof[m][te] = score_method(m, P[m], Zc[te], cellsT[te], ct[te])
    cal = calibrators(T["R"], y); Zc = apply_cal(cal, T["R"])
    P = fit_methods(Zc, y, cond, cellsT, ct, names, adaptive_ok)
    thr = {m: thresholds(oof[m], y, cond, cellsT if m != "OR" else ct, _parse(m)[2]) for m in names}
    calib, risk, conf = {}, {}, {}
    for m in ("RA", "RF"):
        pooled, per = platt_cells(oof[m], y, cellsT)
        pc = p_cells(oof[m], cellsT, per)
        calib[m] = {"pooled": pooled, "per_cell": per}
        risk[m] = risk_band(pc, y, cellsT)
        conf[m] = conformal_q(pc, y, cellsT, T["pos"])
    est = ES.CellEstimator().fit(v, T["M"], T["Mop"], y, cond, ct) if adaptive_ok else None
    return {"names": names, "est_variant": v, "est_table": table, "adaptive_ok": adaptive_ok, "est": est, "cal": cal, "params": P, "thr": thr,
            "calib": calib, "risk": risk, "conf": conf, "oof": oof, "cellsT": cellsT}


def predict(L, Tm):
    y = Tm["y"]
    Zc = apply_cal(L["cal"], Tm["R"])
    if L["adaptive_ok"]:
        post = L["est"].posteriors(Tm["M"], Tm["Mop"]); cells = ES.cells_of(post)
    else:
        post = np.zeros((len(y), len(C.CELLS))); post[:, 0] = 1; cells = np.full(len(y), "clean")
    S = {m: score_method(m, L["params"][m], Zc, cells, Tm["cell_true"]) for m in L["names"]}
    S["RAswap"] = score_method("RA", L["params"]["RA"], Zc, cells[Tm["pair"]], Tm["cell_true"])
    D = {}
    for m in L["names"]:
        t = L["thr"][m]; cg = Tm["cell_true"] if m == "OR" else cells
        for rule in ("ROB10", "ROB05", "POOL10", "OWN") + tuple(f"ROB@{a}" for a in C.ALPHAS):
            D[f"{m}|{rule}"] = S[m] >= t[rule]
        D[f"{m}|CELL10"] = S[m] >= np.array([t["CELL10"][g] for g in cg])
    D["RAswap|ROB10"] = S["RAswap"] >= L["thr"]["RA"]["ROB10"]
    U = {}
    for m in ("RA", "RF"):
        pc = p_cells(S[m], cells, L["calib"][m]["per_cell"]); pp = expit(L["calib"][m]["pooled"][0] * S[m] + L["calib"][m]["pooled"][1])
        band = np.array([L["risk"][m][g] for g in cells])
        decided = np.abs(pc - 0.5) >= band
        inc = {}
        for lab in (0, 1):
            s = 1 - (pc if lab == 1 else 1 - pc)
            inc[lab] = s <= np.array([L["conf"][m][(lab, g)] for g in cells])
        U[m] = {"p_cell": pc, "p_pooled": pp, "risk_decided": decided, "risk_ai": pc >= 0.5, "set_auth": inc[0], "set_ai": inc[1]}
    return {"scores": S, "dec": D, "cells": cells, "post": post, "unc": U, "z": Zc}


def f1_ref_arms(L1, T, cellsT, Tm, cells_test):
    """F1 references with F1-OP1 and F2 threshold rules (thresholds from F1 inner OOF fused scores)."""
    out, aux = L1["core"].predict(Tm, L1["lam"])
    S, D = {}, {}
    for m, name in (("M4", "F1M4"), ("M5", "F1M5"), ("M6", "F1M6")):
        S[name] = out[m]
        f_in = L1["inner_oof"][m]
        t = thresholds(f_in, T["y"], T["cond"], cellsT, C.ALPHA)
        D[f"{name}|OP1"] = out[m] >= L1["thr"][m]["tau"]
        for rule in ("ROB10", "ROB05", "POOL10") + tuple(f"ROB@{a}" for a in C.ALPHAS):
            D[f"{name}|{rule}"] = out[m] >= t[rule]
        D[f"{name}|CELL10"] = out[m] >= np.array([t["CELL10"][g] for g in cells_test])
    return S, D


def run_seed(FEAT, MEAS, MEASOP, groups, log=print):
    n = len(groups); gpos = {i: groups[i] for i in range(n)}
    conds_all = [c for c in C.K_TRAIN + C.K_UNK if c in FEAT]
    ktr = [c for c in C.K_TRAIN if c in FEAT]
    rows, recs = [], []
    Z_out = {d: {} for d in FU.DETS}
    for o, (tr, te) in enumerate(F1.folds(groups, 5, "outer")):
        Zin, _ = FU.level0_cross(FEAT, tr, groups, f"inner|{o}")
        dets = {d: FU.fit_detector(d, FEAT, tr, groups, f"sel|{o}") for d in FU.DETS}
        Zfull = {d: {} for d in FU.DETS}
        for d in FU.DETS:
            for key, s in FU.score_detector(dets[d], FEAT, te).items():
                Zfull[d].setdefault(key, np.full(n, np.nan))[te] = s
                Z_out[d].setdefault(key, np.full(n, np.nan))[te] = s
        T = make_rows(Zin, MEAS, MEASOP, tr, ktr)
        L1 = FU.fit_level1(T, gpos, f"l1|{o}")                       # F1 references, exact F1 salts
        L = fit_level1(T, gpos, f"f2|{o}")
        Tm = make_rows(Zfull, MEAS, MEASOP, te, conds_all)
        pr = predict(L, Tm)
        S1, D1 = f1_ref_arms(L1, T, L["cellsT"], Tm, pr["cells"])
        pr["scores"].update(S1); pr["dec"].update(D1)
        rows.append({"fold": o, "pos": Tm["pos"], "cond": Tm["cond"], "y": Tm["y"], "cell_true": Tm["cell_true"], **pr})
        recs.append({"fold": o, "estimator": L["est_variant"], "adaptive_ok": L["adaptive_ok"], "est_table": L["est_table"],
                     "weights": {m: {k: (np.asarray(v).tolist() if not isinstance(v, (dict, float, int, bool)) else v) for k, v in p.items()
                                     if k in ("w", "W", "kappa", "s", "b")} for m, p in L["params"].items()},
                     "thr_ROB10": {m: L["thr"][m]["ROB10"] for m in L["names"]}, "risk": L["risk"]})
        log(f"[F2] fold {o}: estimator {L['est_variant']} (adaptive {'ok' if L['adaptive_ok'] else 'NOT EVALUABLE'}) | RF w {np.round(L['params']['RF']['w'], 2)} "
            f"| RA cells {({g: np.round(w, 2).tolist() for g, w in L['params']['RA']['W'].items()})} | AN kappa {L['params']['AN']['kappa']}")
    return rows, recs, Z_out


def flatten(rows):
    out = {k: np.concatenate([r[k] for r in rows]) for k in ("pos", "cond", "y", "cell_true", "cells")}
    out["fold"] = np.concatenate([np.full(len(r["y"]), r["fold"]) for r in rows])
    out["post"] = np.concatenate([r["post"] for r in rows])
    out["z"] = np.concatenate([r["z"] for r in rows])
    for k in ("scores", "dec"):
        out[k] = {m: np.concatenate([r[k][m] for r in rows]) for m in rows[0][k]}
    out["unc"] = {m: {k: np.concatenate([r["unc"][m][k] for r in rows]) for k in rows[0]["unc"][m]} for m in rows[0]["unc"]}
    return out


def fit_final(Z_out, MEAS, MEASOP, groups):
    gpos = {i: g for i, g in enumerate(groups)}
    T = make_rows(Z_out, MEAS, MEASOP, np.arange(len(groups)), [c for c in C.K_TRAIN if (c, "A") in Z_out[FU.DETS[0]]])
    return fit_level1(T, gpos, "f2|final"), T


def predict_set(L, Z, MEAS, MEASOP, n, conds):
    Tm = make_rows(Z, MEAS, MEASOP, np.arange(n), conds)
    pr = predict(L, Tm)
    return {"fold": np.zeros(len(Tm["y"]), int), "pos": Tm["pos"], "cond": Tm["cond"], "y": Tm["y"], "cell_true": Tm["cell_true"], **pr}
