"""AAWF-F3 reviewer replay (design v5 §8). P1, 2026-11-30; exact decisions added 2026-12-01 (P1 corrections).

Recomputes every reported number, flag, exact decision value ("n/d" strings) and the provisional outcome of S_results.json from the
per-image files ALONE (per_image/*.npz + meta.json), with code that is independent of aawf_f3.metrics / aawf_f3.evaluate /
aawf_f3.verdict / aawf_f3.exact (it imports only numpy and the standard library). Thresholds are read as the design's DECIMAL
STRINGS from meta.json (hashed by the freeze) and compared exactly; nothing is fitted.

Usage:  python -m aawf_f3.replay <experiment_dir>        exit 0 = every replayed value matches S_results.json; 1 = mismatch
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from fractions import Fraction as Fr
from pathlib import Path

import numpy as np

TOL = 1e-12


# ------------------------------------------------------------------------------------------------ primitives (independent)
def draw_weights(n, B, seed):
    g = np.random.default_rng(seed)
    return [np.bincount(g.integers(0, n, n), minlength=n).astype(np.int64) for _ in range(B)]


def rob_rule(scores, weights, alpha):
    keep = weights > 0
    s, w = scores[keep], weights[keep]
    if s.size == 0:
        return None
    idx = np.argsort(-s, kind="stable")
    s, w = s[idx], w[idx]
    limit = math.floor(alpha * float(w.sum()) + 1e-12)
    acc = 0
    for i in range(len(s)):
        acc += int(w[i])
        if acc > limit:
            return float(np.nextafter(s[i], np.inf))
    return float(np.nextafter(s[-1], np.inf))


def wauc_exact(neg, pos, wn, wp):
    """Weighted Mann-Whitney, exact: sum over AI rows of wp * (2 * weight below + weight tied) / (2 * sum wn * sum wp)."""
    order = np.argsort(neg, kind="stable")
    ns, nw = neg[order], np.asarray(wn, np.int64)[order]
    cw = np.concatenate([[0], np.cumsum(nw)])
    lo = np.searchsorted(ns, pos, side="left"); hi = np.searchsorted(ns, pos, side="right")
    num2 = int(np.sum(np.asarray(wp, np.int64) * (2 * cw[lo] + (cw[hi] - cw[lo]))))
    return Fr(num2, 2 * int(nw.sum()) * int(np.sum(wp)))


def ece_bins(n):
    return [n // 10 + (1 if i < n % 10 else 0) for i in range(10)]


def ece_exact(p, y):
    order = np.argsort(p, kind="stable"); n = len(p); e, start = Fr(0), 0
    for sz in ece_bins(n):
        if sz:
            ch = order[start:start + sz]
            e += Fr(sz, n) * abs(sum((Fr(float(v)) for v in p[ch]), Fr(0)) / sz - Fr(int(round(float(y[ch].sum()))), sz))
        start += sz
    return e


def ece_float(p, y):
    order = np.argsort(p, kind="stable"); n = len(p); e, start = 0.0, 0
    for sz in ece_bins(n):
        if sz:
            ch = order[start:start + sz]
            e += sz / n * abs(float(p[ch].mean()) - float(y[ch].mean()))
        start += sz
    return e


def avg_rank(x):
    vals, inv = np.unique(x, return_inverse=True)
    counts = np.bincount(inv)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    return (starts + (counts - 1) / 2.0 + 1.0)[inv]


def rho(a, b):
    ra, rb = avg_rank(np.asarray(a, float)), avg_rank(np.asarray(b, float))
    ra, rb = ra - ra.mean(), rb - rb.mean()
    d = math.sqrt(float((ra ** 2).sum()) * float((rb ** 2).sum()))
    return float((ra * rb).sum()) / d if d > 0 else float("nan")


def pct_float(v):
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def pct_exact(v, q):
    """numpy 'linear' definition, exactly: position (n - 1) q between sorted neighbours."""
    v = sorted(v); h = (len(v) - 1) * q
    i = h.numerator // h.denominator
    j = min(i + 1, len(v) - 1)
    return v[i] + (h - i) * (v[j] - v[i])


QL, QH = Fr(1, 40), Fr(39, 40)


def p_one(v):
    return Fr(1 + sum(1 for x in v if x <= 0), len(v) + 1)


def holm_exact(p, alpha):
    keys = sorted(p, key=lambda k: (p[k], k)); m = len(keys); rej, adj, stopped, run = {}, {}, False, Fr(0)
    for i, k in enumerate(keys):
        ok = (not stopped) and p[k] <= alpha / (m - i)
        stopped = stopped or not ok
        rej[k] = bool(ok); run = max(run, min(Fr(1), (m - i) * p[k])); adj[k] = run
    return rej, adj


def S(f):
    return f"{f.numerator}/{f.denominator}"


def mean(v):
    return sum(v, Fr(0)) / len(v)


# ------------------------------------------------------------------------------------------------ one arm-seed-method
class Unit:
    def __init__(self, test, lev, method, tau_conds, eval_conds, auc_conds, alpha):
        self.alpha = alpha
        self.pos = test["pos"].astype(int); self.cond = test["cond"]; self.y = test["y"].astype(int)
        self.fold = test["fold"].astype(int); self.s = test[f"score|{method}"].astype(float)
        self.tau_rec = test[f"tau05|{method}"].astype(float); self.dec_rec = test[f"dec05|{method}"].astype(int)
        self.lp, self.lc, self.ly, self.lf = lev["pos"].astype(int), lev["cond"], lev["y"].astype(int), lev["fold"].astype(int)
        self.lo = lev[f"oof|{method}"].astype(float)
        self.tau_conds, self.eval_conds, self.auc_conds = tau_conds, eval_conds, auc_conds
        self.folds = sorted(set(self.fold.tolist()))
        for o in self.folds:                      # strict presence (decision D8)
            for c in tau_conds:
                if not np.any((self.lf == o) & (self.lc == c) & (self.ly == 0)):
                    raise ValueError(f"missing threshold condition {c} in fold {o}")
        for c in eval_conds:
            if not (np.any((self.cond == c) & (self.y == 0)) and np.any((self.cond == c) & (self.y == 1))):
                raise ValueError(f"missing evaluation condition {c}")

    def fold_taus(self, w):
        out = {}
        for o in self.folds:
            vals = []
            for c in self.tau_conds:
                m = (self.lf == o) & (self.lc == c) & (self.ly == 0)
                t = rob_rule(self.lo[m], w[self.lp[m]], self.alpha)
                if t is not None:
                    vals.append(t)
            out[o] = max(vals)
        return out

    def check_records(self):
        one = np.ones(int(max(self.pos.max(), self.lp.max())) + 1, np.int64)
        tau = self.fold_taus(one)
        t_row = np.array([tau[o] for o in self.fold])
        return bool(np.array_equal(t_row, self.tau_rec)) and bool(np.array_equal((self.s >= t_row).astype(int), self.dec_rec))

    def q(self, w):
        tau = self.fold_taus(w)
        hit = (self.s >= np.array([tau[o] for o in self.fold])).astype(np.int64)
        wr = w[self.pos]
        fpr, tpr, auc = {}, {}, {}
        for c in self.eval_conds:
            a = (self.cond == c) & (self.y == 0); b = (self.cond == c) & (self.y == 1)
            fpr[c] = Fr(int(np.sum(wr[a] * hit[a])), int(np.sum(wr[a]))); tpr[c] = Fr(int(np.sum(wr[b] * hit[b])), int(np.sum(wr[b])))
        for c in self.auc_conds:
            a = (self.cond == c) & (self.y == 0); b = (self.cond == c) & (self.y == 1)
            auc[c] = wauc_exact(self.s[a], self.s[b], wr[a], wr[b])
        return {"fpr": fpr, "tpr": tpr, "auc": auc}


TOKENS = {"blur": ("blur",), "resize": ("down", "up"), "jpeg": ("jpeg",), "noise": ("noise",)}


def related(h, KU):
    return [c for c in KU if any(p.startswith(t) for p in c.split("+") for t in TOKENS[h])]


def summarise(q, variant, meta):
    KT, KU, FAM = meta["K_train"], meta["K_unk"], meta["families"]
    if "-LOFO-" in variant:
        h = variant.split("-LOFO-")[1]; rel = related(h, KU)
        out = {"fpr_h": max(q["fpr"][c] for c in FAM[h]), "min_tpr_h": min(q["tpr"][c] for c in FAM[h]),
               "h_related_unseen_wfpr": max(q["fpr"][c] for c in rel), "h_related_unseen_min_tpr": min(q["tpr"][c] for c in rel)}
    else:
        out = {"wfpr": max(q["fpr"][c] for c in KT), "min_tpr": min(q["tpr"][c] for c in KT),
               "increase": max(q["fpr"][c] - q["fpr"]["clean"] for c in KT)}
        if q["auc"]:
            out["clean_auc"] = q["auc"]["clean"]
            out["worst_auc"] = min(q["auc"][c] for c in KT if c in q["auc"])
        if "-LOGO-" not in variant:
            out["unk_wfpr"] = max(q["fpr"][c] for c in KU); out["unk_min_tpr"] = min(q["tpr"][c] for c in KU)
    out["fpr"], out["tpr"], out["auc"] = q["fpr"], q["tpr"], q["auc"]
    return out


def numbers(d, pre=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(numbers(v, f"{pre}{k}/"))
        elif isinstance(v, (int, float, Fr)) and not isinstance(v, bool):
            out[f"{pre}{k}"] = float(v)
    return out


def fl(o):
    if isinstance(o, Fr):
        return float(o)
    if isinstance(o, dict):
        return {k: fl(v) for k, v in o.items()}
    if isinstance(o, list):
        return [fl(v) for v in o]
    return o


# ------------------------------------------------------------------------------------------------ full replay
def replay(exp_dir):
    d = Path(exp_dir) / "per_image"
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    file_ok = {f: hashlib.sha256((d / f).read_bytes()).hexdigest() == h for f, h in meta["files"].items()}
    T_ = {k: Fr(v) for k, v in meta["thresholds_decimal"].items()}
    KT, seeds, B, alpha = meta["K_train"], meta["seeds"], meta["bootstrap_B"], meta["alpha"]
    ph = dict(np.load(d / "photos.npz", allow_pickle=False))
    n = len(ph["pos"])
    W = draw_weights(n, B, meta["bootstrap_seed"])
    units, records_ok = {}, {}
    for variant, vm in meta["variants"].items():
        sc = vm["scope"]
        for s in seeds:
            test = dict(np.load(d / f"test_{variant}_s{s}.npz", allow_pickle=False)); lev = dict(np.load(d / f"level1_{variant}_s{s}.npz", allow_pickle=False))
            for m in vm["methods"]:
                if f"score|{m}" not in test or (variant not in ("B", "D") and m != "RF@0.05"):
                    continue
                try:
                    u = Unit(test, lev, m, sc["tau_conds"], sc["eval_conds"], sc["auc_conds"] if m == "RF@0.05" else [], alpha)
                except ValueError:
                    continue
                units[(variant, m, s)] = u
                records_ok[f"{variant}|{m}|{s}"] = u.check_records()
    one = np.ones(n, np.int64)
    P = {k: summarise(u.q(one), k[0], meta) for k, u in units.items()}
    BS = {k: [summarise(u.q(w), k[0], meta) for w in W] for k, u in units.items()}
    res = {"per_seed": {}}
    for (v, m, s), sp in P.items():
        nb = [numbers(x) for x in BS[(v, m, s)]]
        res["per_seed"].setdefault(v, {}).setdefault(m, {})[str(s)] = {"point": fl(sp), "ci": {k: pct_float([x[k] for x in nb]) for k in numbers(sp)}}

    def pv(v, m, s, k, b=None):
        return P[(v, m, s)][k] if b is None else BS[(v, m, s)][b][k]

    def dlt(vt, mt, vc, mc, k):
        ds = [pv(vt, mt, s, k) - pv(vc, mc, s, k) for s in seeds]
        return ds, [mean([pv(vt, mt, s, k, b) - pv(vc, mc, s, k, b) for s in seeds]) for b in range(B)]

    def mb(v, m, k):
        return [mean([pv(v, m, s, k, b) for s in seeds]) for b in range(B)]

    T, boots = {}, {}
    for H, a in {"H1": ("D", "RF@0.05", "B", "RF@0.05"), "H2": ("D", "R1", "B", "R1"), "H3": ("D", "R2", "B", "R2"), "H4": ("D", "DAVG", "B", "RF@0.05")}.items():
        ds, bt = dlt(*a, "min_tpr")
        p, lo, hi, mu = p_one(bt), pct_exact(bt, QL), pct_exact(bt, QH), mean(ds)
        T[H] = {"delta_seeds": [float(x) for x in ds], "mean": float(mu), "p_one_sided": float(p), "ci": [float(lo), float(hi)],
                "exact": {"mean": S(mu), "p_one_sided": S(p), "ci": [S(lo), S(hi)], "delta_seeds": [S(x) for x in ds]}}
        boots[H] = (ds, bt)
    hr, adj = holm_exact({H: Fr(T[H]["exact"]["p_one_sided"]) for H in T}, T_["G1.alpha_fw"])
    for H in T:
        T[H]["p_holm_adjusted"] = float(adj[H]); T[H]["exact"]["p_holm_adjusted"] = S(adj[H])
    res["tests"], res["holm"], res["holm_adjusted"] = T, hr, {H: float(v) for H, v in adj.items()}
    G = {}
    d1, b1 = boots["H1"]; m1, lo1 = mean(d1), pct_exact(b1, QL)
    G["G1"] = {"pass": bool(m1 >= T_["G1.min_mean_delta_min_tpr"] and lo1 > T_["G1.ci_lower_gt"] and all(x >= T_["G1.every_seed_min_delta"] for x in d1) and hr["H1"]),
               "mean": float(m1), "per_seed": [float(x) for x in d1], "ci_lower": float(lo1), "holm_H1": hr["H1"],
               "exact": {"mean": S(m1), "ci_lower": S(lo1), "per_seed": [S(x) for x in d1]}}
    wf = [pv("D", "RF@0.05", s, "wfpr") for s in seeds]; inc = [pv("D", "RF@0.05", s, "increase") for s in seeds]
    mw, mx, mi = mean(wf), max(wf), mean(inc)
    G["G2"] = {"pass": bool(mw <= T_["G2.max_mean_wfpr"] and mx <= T_["G2.max_seed_wfpr"] and mi <= T_["G2.max_mean_increase"]),
               "mean_wfpr": float(mw), "max_seed_wfpr": float(mx), "mean_increase": float(mi), "per_seed_wfpr": [float(x) for x in wf],
               "per_seed_increase": [float(x) for x in inc], "exact": {"mean_wfpr": S(mw), "max_seed_wfpr": S(mx), "mean_increase": S(mi)}}
    da, ba = dlt("D", "RF@0.05", "B", "RF@0.05", "clean_auc"); lo3, m3 = pct_exact(ba, QL), mean(da)
    G["G3"] = {"pass": bool(lo3 >= T_["G3.clean_auc_ni_margin"]), "ci_lower": float(lo3), "mean": float(m3), "per_seed": [float(x) for x in da],
               "exact": {"ci_lower": S(lo3), "mean": S(m3)}}
    mD = mean([pv("D", "RF@0.05", s, "worst_auc") for s in seeds]); mB = mean([pv("B", "RF@0.05", s, "worst_auc") for s in seeds])
    bt_, bc_ = not (mD >= T_["G4.min_mean_worst_auc"]), not (mD >= mB - T_["G4.max_drop_vs_B"])
    w4 = mb("D", "RF@0.05", "worst_auc")
    G["G4"] = {"pass": bool(not bt_ and not bc_), "mean_D": float(mD), "mean_B": float(mB), "below_target": bool(bt_), "below_comparator": bool(bc_),
               "exact": {"mean_D": S(mD), "mean_B": S(mB)},
               "worst_condition_per_seed": [min(KT, key=lambda c: (P[("D", "RF@0.05", s)]["auc"][c], KT.index(c))) for s in seeds],
               "ci_mean_D": [float(pct_exact(w4, QL)), float(pct_exact(w4, QH))]}
    du, bu = dlt("D", "RF@0.05", "B", "RF@0.05", "unk_min_tpr")
    uw, md, lo5 = mean([pv("D", "RF@0.05", s, "unk_wfpr") for s in seeds]), mean(du), pct_exact(bu, QL)
    G["G5"] = {"pass": bool(uw <= T_["G5.max_mean_unk_wfpr"] and md >= T_["G5.min_mean_delta_unk_min_tpr"] and lo5 > T_["G5.ci_lower_gt"]
                            and all(x >= T_["G5.every_seed_min_delta"] for x in du)), "mean_unk_wfpr": float(uw), "mean_delta": float(md),
               "ci_lower": float(lo5), "per_seed_delta": [float(x) for x in du], "exact": {"mean_unk_wfpr": S(uw), "mean_delta": S(md), "ci_lower": S(lo5)}}
    lofo, g6, f6, FAM, FLAG = {}, {}, [], meta["families"], meta["g6_flags"]
    # C7 (P6, defect D-R1): meta.json is written with sorted keys, so the dict order of "families" is alphabetical. The canonical family
    # order (core.FAMILIES: blur, resize, jpeg, noise) is stored explicitly as the list "family_order" and is the only order used here.
    ORDER = list(meta["family_order"])
    if sorted(ORDER) != sorted(FAM) or len(set(ORDER)) != len(ORDER):
        raise ValueError(f"family_order {ORDER} inconsistent with families {sorted(FAM)}")
    for h in ORDER:
        vD, vB = f"D-LOFO-{h}", f"B-LOFO-{h}"
        if not all((v, "RF@0.05", s) in P for v in (vD, vB) for s in seeds):
            g6[h] = {"pass": None}; f6.append(None); continue
        fD = [pv(vD, "RF@0.05", s, "fpr_h") for s in seeds]; tD = [pv(vD, "RF@0.05", s, "min_tpr_h") for s in seeds]
        tB = [pv(vB, "RF@0.05", s, "min_tpr_h") for s in seeds]; fB = [pv(vB, "RF@0.05", s, "fpr_h") for s in seeds]
        dl = [a - b for a, b in zip(tD, tB)]
        fam = FAM[h]
        arg = lambda dct, f: f(fam, key=lambda c: (dct[c] if f is min else -dct[c], fam.index(c)))
        mbD, mbT, mbB = mb(vD, "RF@0.05", "fpr_h"), mb(vD, "RF@0.05", "min_tpr_h"), mb(vB, "RF@0.05", "min_tpr_h")
        cis = {"mean_fpr_h_D": mbD, "mean_min_tpr_h_D": mbT, "mean_min_tpr_h_B": mbB, "mean_delta": [a - b for a, b in zip(mbT, mbB)]}
        lofo[h] = {"fpr_h_D_seeds": [float(x) for x in fD], "min_tpr_h_D_seeds": [float(x) for x in tD], "min_tpr_h_B_seeds": [float(x) for x in tB],
                   "fpr_h_B_seeds": [float(x) for x in fB], "delta_seeds": [float(x) for x in dl],
                   "attaining_conditions": {"fpr_h_D": [arg(P[(vD, "RF@0.05", s)]["fpr"], max) for s in seeds],
                                            "min_tpr_h_D": [arg(P[(vD, "RF@0.05", s)]["tpr"], min) for s in seeds],
                                            "min_tpr_h_B": [arg(P[(vB, "RF@0.05", s)]["tpr"], min) for s in seeds],
                                            "fpr_h_B": [arg(P[(vB, "RF@0.05", s)]["fpr"], max) for s in seeds]},
                   "ci": {k: [float(pct_exact(v, QL)), float(pct_exact(v, QH))] for k, v in cis.items()},
                   "exact": {"fpr_h_D_seeds": [S(x) for x in fD], "min_tpr_h_D_seeds": [S(x) for x in tD], "min_tpr_h_B_seeds": [S(x) for x in tB],
                             "fpr_h_B_seeds": [S(x) for x in fB], "delta_seeds": [S(x) for x in dl]},
                   "h_related_unseen_wfpr_D_seeds": [float(pv(vD, "RF@0.05", s, "h_related_unseen_wfpr")) for s in seeds],
                   "h_related_unseen_min_tpr_D_seeds": [float(pv(vD, "RF@0.05", s, "h_related_unseen_min_tpr")) for s in seeds]}
        mf, mtD, mtB = mean(fD), mean(tD), mean(tB)
        cf, ct = bool(mf <= T_["G6.max_family_fpr"]), bool(mtD >= mtB)
        flags = [FLAG["NO_DETECTION"]] if (mtD == 0 and mtB == 0) else []
        bad = [i for i in range(len(seeds)) if not (fD[i] <= T_["G6.max_family_fpr"]) or tD[i] < tB[i]]
        if bad:
            flags.append(FLAG["SEED_INCONSISTENT"] + ": seed " + ", seed ".join(map(str, bad)))
        g6[h] = {"pass": cf and ct, "clause_fpr": cf, "clause_tpr": ct, "mean_fpr_h_D": float(mf), "mean_min_tpr_h_D": float(mtD), "mean_min_tpr_h_B": float(mtB),
                 "mean_delta": float(mtD - mtB), "flags": flags,
                 "exact": {"mean_fpr_h_D": S(mf), "mean_min_tpr_h_D": S(mtD), "mean_min_tpr_h_B": S(mtB), "mean_delta": S(mtD - mtB)}}
        f6.append(cf and ct)
    g6["pass"] = None if None in f6 else all(f6)
    g6["families_failing"] = [h for h in ORDER if g6[h]["pass"] is False]; g6["families_not_evaluable"] = [h for h in ORDER if g6[h]["pass"] is None]
    G["G6"] = g6
    logo, g7, f7 = {}, {}, []
    for g in meta["train_gens"]:
        vD, vB = f"D-LOGO-{g}", f"B-LOGO-{g}"
        if not all((v, "RF@0.05", s) in P for v in (vD, vB) for s in seeds):
            g7[g] = {"pass": None}; f7.append(None); continue
        logo[g] = {f"{k}_{a}_seeds": [float(pv(f"{a}-LOGO-{g}", "RF@0.05", s, k)) for s in seeds] for a in ("D", "B") for k in ("clean_auc", "wfpr", "min_tpr")}
        a_ = mean([pv(vD, "RF@0.05", s, "clean_auc") for s in seeds]); w_ = mean([pv(vD, "RF@0.05", s, "wfpr") for s in seeds])
        ok = bool(a_ >= T_["G7.min_auc"] and w_ <= T_["G7.max_wfpr"])
        g7[g] = {"pass": ok, "mean_clean_auc_D": float(a_), "mean_wfpr_D": float(w_), "exact": {"mean_clean_auc_D": S(a_), "mean_wfpr_D": S(w_)}}; f7.append(ok)
    g7["pass"] = None if None in f7 else all(f7); G["G7"] = g7
    per = {}
    for h, H in (("CLIP", "H2"), ("DINOv2", "H3")):
        mu = mean(boots[H][0])
        per[h] = {"mean_delta": float(mu), "holm_rejected": hr[H], "pass": bool(mu > 0 and hr[H]), "exact": {"mean_delta": S(mu)}}
    G["G8"] = {"pass": all(v["pass"] for v in per.values()), "per_head": per, "heads_failed": [h for h, v in per.items() if not v["pass"]]}
    m9 = mean(boots["H4"][0])
    G["G9"] = {"pass": bool(m9 > 0 and hr["H4"]), "mean_delta": float(m9), "holm_rejected": hr["H4"], "exact": {"mean_delta": S(m9)}}
    e, prob_ok = [], True
    for s in seeds:
        t = dict(np.load(d / f"test_D_s{s}.npz", allow_pickle=False))
        pl = meta["variants"]["D"]["g10_platt"][str(s)]
        a = np.array([pl[str(o)]["a"] for o in t["fold"]]); b = np.array([pl[str(o)]["b"] for o in t["fold"]])
        p = 1 / (1 + np.exp(-(a * t["score|RF@0.05"] + b)))
        prob_ok = prob_ok and bool(np.array_equal(p, t["prob|RF@0.05"]))
        kt = np.isin(t["cond"], KT); yy = t["y"].astype(float); cnd = t["cond"]; pos = t["pos"].astype(int)
        pc = {c: ece_exact(p[cnd == c], yy[cnd == c]) for c in KT}
        pooled, mxc = ece_exact(p[kt], yy[kt]), max(pc.values())

        def rep(msk, w):
            k = w[pos[msk]]
            return ece_float(np.repeat(p[msk], k), np.repeat(yy[msk], k))
        bs = [(rep(kt, w), max(rep(cnd == c, w) for c in KT)) for w in W]
        e.append({"pooled_ece": float(pooled), "max_condition_ece": float(mxc), "per_condition_ece": {c: float(v) for c, v in pc.items()},
                  "exact": {"pooled_ece": S(pooled), "max_condition_ece": S(mxc)}, "_x": (pooled, mxc),
                  "ci_pooled_ece": pct_float([x[0] for x in bs]), "ci_max_condition_ece": pct_float([x[1] for x in bs])})
    pm, mm = mean([x["_x"][0] for x in e]), mean([x["_x"][1] for x in e])
    for x in e:
        x.pop("_x")
    G["G10"] = {"pass": bool(pm <= T_["G10.max_pooled_ece"] and mm <= T_["G10.max_condition_ece"]), "mean_pooled_ece": float(pm),
                "mean_max_condition_ece": float(mm), "exact": {"mean_pooled_ece": S(pm), "mean_max_condition_ece": S(mm)}, "per_seed": e}
    res["G"], res["lofo"], res["logo"] = G, lofo, logo
    sel_sens = False
    if all((v, "RF@0.05", s) in P for v in ("B_pool", "D_pool") for s in seeds):
        dp = [pv("D_pool", "RF@0.05", s, "min_tpr") - pv("B_pool", "RF@0.05", s, "min_tpr") for s in seeds]
        dpm, m1x = mean(dp), Fr(T["H1"]["exact"]["mean"])
        sg = lambda v: (v > 0) - (v < 0)
        sel_sens = bool(dpm < T_["SEL.min_delta_pool"] or sg(dpm) != sg(m1x))
        res["selection_sensitivity"] = {"delta_pool_seeds": [float(x) for x in dp], "delta_pool_mean": float(dpm), "delta_primary_mean": float(m1x),
                                        "selection_sensitive": sel_sens, "exact": {"delta_pool_mean": S(dpm), "delta_primary_mean": S(m1x)}}
    if all(("D_half", "RF@0.05", s) in P for s in seeds):
        res["d_half"] = {"delta_min_tpr_vs_B_seeds": [float(pv("D_half", "RF@0.05", s, "min_tpr") - pv("B", "RF@0.05", s, "min_tpr")) for s in seeds],
                         "wfpr_seeds": [float(pv("D_half", "RF@0.05", s, "wfpr")) for s in seeds]}
    res["shortcut"] = shortcut(d, meta, ph, seeds)
    sec = {k: G[k]["pass"] for k in ("G4", "G5", "G6", "G7", "G8", "G9", "G10")}
    res["secondary"] = sec
    if not G["G1"]["pass"]:
        v = "NOT SUPPORTED"
    elif not (G["G2"]["pass"] and G["G3"]["pass"]):
        v = "PARTIAL: ROBUSTNESS AT A COST"
    else:
        v = "DEGRADATION-AWARE TRAINING SUPPORTED"
    Q, ql = meta["qualifiers"], []
    for k, ok in sec.items():
        if not ok:
            lab = Q[k].format(heads=", ".join(G["G8"]["heads_failed"] or ["?"]))
            if lab not in ql:
                ql.append(lab)
    if sel_sens:
        ql.append(Q["SEL"])
    res["provisional_outcome"] = {"category": v, "qualifiers": ql}
    res["_checks"] = {"files_hash_ok": all(file_ok.values()), "records_consistent": records_ok, "g10_prob_consistent": prob_ok}
    return res


def shortcut(d, meta, ph, seeds):
    names = meta["meas_names"]
    A = np.column_stack([ph[f"A|{m}"] for m in names]); F = np.column_stack([ph[f"F|{m}"] for m in names])
    ix = [names.index(m) for m in ("log_lap_var", "log_tenengrad", "hf_ratio")]
    mu, sd = A[:, ix].mean(0), A[:, ix].std(0)
    gap = ((F[:, ix] - mu) / sd).mean(1) - ((A[:, ix] - mu) / sd).mean(1)

    def wauc_f(neg, pos, wn, wp):
        order = np.argsort(neg, kind="stable"); ns, nw = neg[order], np.asarray(wn, float)[order]
        cw = np.concatenate([[0.0], np.cumsum(nw)])
        lo = np.searchsorted(ns, pos, side="left"); hi = np.searchsorted(ns, pos, side="right")
        return float(np.sum(wp * (cw[lo] + 0.5 * (cw[hi] - cw[lo])))) / (float(nw.sum()) * float(np.sum(wp)))
    out = {}
    for v in ("B", "D"):
        for m in ("R1", "R2", "RF@0.05", "RF", "DAVG"):
            if m not in meta["variants"][v]["methods"]:
                continue
            for s in seeds:
                t = dict(np.load(d / f"test_{v}_s{s}.npz", allow_pickle=False))
                sc, cond, y, pos = t[f"score|{m}"], t["cond"], t["y"].astype(int), t["pos"].astype(int)
                sel = lambda c, lab: ((cond == c) & (y == lab))
                ai = sc[sel("clean", 1)]
                one = lambda k: np.ones(k)
                sd1 = {"clean_auc": wauc_f(sc[sel("clean", 0)], ai, one(sel("clean", 0).sum()), one(len(ai)))}
                for c in ("blur0.8", "down0.5"):
                    sd1[f"stress_auc_{c}"] = wauc_f(sc[sel(c, 0)], ai, one(sel(c, 0).sum()), one(len(ai)))
                sd2 = {}
                for lab, Xm in ((0, A), (1, F)):
                    mk = sel("clean", lab)
                    for mm in ("hf_ratio", "log_lap_var", "log_tenengrad"):
                        sd2[f"{'authentic' if lab == 0 else 'ai'}|{mm}"] = rho(sc[mk], Xm[pos[mk], names.index(mm)])
                ma, mf = sel("clean", 0), sel("clean", 1)
                wa = ph["eA"][pos[ma]] * (1 - ph["eA"][pos[ma]]); wf = ph["eF"][pos[mf]] * (1 - ph["eF"][pos[mf]])
                sd3 = {"overlap_weighted_clean_auc": wauc_f(sc[ma], sc[mf], wa, wf), "unweighted_clean_auc": sd1["clean_auc"]}
                a_by = dict(zip(pos[ma].tolist(), sc[ma])); f_by = dict(zip(pos[mf].tolist(), sc[mf]))
                both = sorted(set(a_by) & set(f_by))
                dis = [p for p in both if gap[p] >= 0]; con = [p for p in both if gap[p] < 0]
                acc = lambda L: (sum(f_by[p] > a_by[p] for p in L) / len(L)) if L else None
                sd5 = {"n_discordant": len(dis), "n_concordant": len(con), "all_pairs": acc(both), "discordant": acc(dis), "concordant": acc(con)}
                sd5["discordant_minus_concordant"] = None if sd5["discordant"] is None or sd5["concordant"] is None else sd5["discordant"] - sd5["concordant"]
                out.setdefault(v, {}).setdefault(m, {})[str(s)] = {"SD1": sd1, "SD2": sd2, "SD3": sd3,
                                                                   "SD4": {"threshold": 0.65, "measured": 0.8345, "status": "FAIL (unchanged by construction)"}, "SD5": sd5}
    return out


def flat(o, p="", out=None):
    out = {} if out is None else out
    if isinstance(o, dict):
        for k, v in o.items():
            flat(v, f"{p}/{k}" if p else str(k), out)
    elif isinstance(o, (list, tuple)):
        for i, v in enumerate(o):
            flat(v, f"{p}[{i}]", out)
    else:
        out[p] = o.item() if hasattr(o, "item") else o
    return out


def compare(exp_dir, tol=TOL):
    rep = replay(exp_dir)
    checks = rep.pop("_checks")
    Sr = json.loads((Path(exp_dir) / "S_results.json").read_text(encoding="utf-8"))
    a, b = flat(rep), flat(Sr)
    mism, missing = [], []
    for k, v in a.items():
        if k not in b:
            missing.append(k); continue
        w = b[k]
        if isinstance(v, bool) or isinstance(w, bool) or v is None or w is None or isinstance(v, str) or isinstance(w, str):
            if v != w:
                mism.append((k, v, w))
        elif not (abs(float(v) - float(w)) <= tol or (math.isnan(float(v)) and math.isnan(float(w)))):
            mism.append((k, v, w))
    skip = ("not_evaluable_scopes", "B", "label", "seeds", "gates", "gate_detail")
    numeric_in_S = {k for k, v in b.items() if isinstance(v, (int, float, bool)) and not k.split("/")[0].split("[")[0] in skip}
    exact_in_S = {k for k, v in b.items() if "/exact/" in f"/{k}/" and isinstance(v, str)}
    not_replayed = sorted(k for k in numeric_in_S | exact_in_S if k not in a)
    ok = not mism and not missing and checks["files_hash_ok"] and all(checks["records_consistent"].values()) and checks["g10_prob_consistent"]
    n_exact = sum(1 for k in a if "/exact/" in f"/{k}/")
    return {"ok": bool(ok and not not_replayed), "n_compared": len(a), "n_exact_decision_values_compared": n_exact, "mismatches": mism[:50],
            "n_mismatches": len(mism), "missing_in_S_results": missing[:50], "numeric_values_not_replayed": not_replayed[:50],
            "n_not_replayed": len(not_replayed), "checks": checks}


if __name__ == "__main__":
    r = compare(sys.argv[1])
    print(json.dumps(r, indent=1, default=str))
    sys.exit(0 if r["ok"] else 1)
