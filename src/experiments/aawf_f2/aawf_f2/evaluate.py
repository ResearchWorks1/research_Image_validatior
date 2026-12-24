"""AAWF-F2 evaluation: per-arm metrics (all 18 conditions separately), paired photo bootstrap, P1-P8, attribution, Holm, exact verdict."""
from __future__ import annotations

import numpy as np

from aawf_f1 import evaluate as EV1
from aawf_f2 import core as C, estim as ES
from aawf_r3d8 import mitigation as M8
from aawf_r3d9 import core as K9

R4 = EV1.R4
KEY_ARMS = ["RA|ROB10", "RF|ROB10", "F1M5|OP1", "R2|ROB10", "F1M5|ROB10", "F1M5|POOL10", "F1M5S|ROB10", "DROF|ROB10", "AN|ROB10",
            "RF|CELL10", "RA|CELL10", "F1M5|CELL10", "DROA|ROB10", "RAswap|ROB10"]


def arm_list(flat):
    return sorted(flat["dec"])


def _score_of(arm):
    return arm.split("|")[0]


def arm_metrics(flat, arm, n_photos, W=None):
    m = _score_of(arm); f = flat["scores"][m]; d = flat["dec"][arm]
    y, cond = flat["y"], flat["cond"]; one = np.ones(len(y))
    out = {}
    for sname, conds in (("K_train", C.K_TRAIN), ("K_unk", C.K_UNK)):
        sm = np.isin(cond, conds)
        if not sm.any():
            continue
        per = {}
        for c in conds:
            cm = cond == c
            if not cm.any():
                continue
            n_, p_ = cm & (y == 0), cm & (y == 1)
            fp, tp = int(d[n_].sum()), int(d[p_].sum())
            per[c] = {"auc": R4(K9.auc_pairs(f[n_], f[p_])), "fpr": R4(fp / n_.sum()), "tpr": R4(tp / p_.sum()), "FP": fp, "TN": int(n_.sum() - fp),
                      "TP": tp, "FN": int(p_.sum() - tp), "fpr_wilson95": K9.wilson(fp, n_.sum()), "tpr_wilson95": K9.wilson(tp, p_.sum())}
        clean = per.get("clean", {}).get("fpr") if sname == "K_train" else out.get("K_train", {}).get("per_condition", {}).get("clean", {}).get("fpr")
        for c in per:
            per[c]["fpr_increase"] = R4(per[c]["fpr"] - clean) if clean is not None else None
        neg, pos = sm & (y == 0), sm & (y == 1)
        TP, FP = int(d[pos].sum()), int(d[neg].sum())
        out[sname] = {"auc": R4(K9.auc_pairs(f[neg], f[pos])), "pr_auc": R4(K9.ap(f[neg], f[pos])), "TP": TP, "FN": int(pos.sum() - TP), "FP": FP,
                      "TN": int(neg.sum() - FP), "tpr": R4(TP / pos.sum()), "fpr": R4(FP / neg.sum()),
                      "balanced_accuracy": R4((TP / pos.sum() + 1 - FP / neg.sum()) / 2),
                      "wfpr": R4(max(v["fpr"] for v in per.values())), "dmax": R4(max(v["fpr_increase"] or 0 for v in per.values())),
                      "wauc": R4(min(v["auc"] for v in per.values())), "min_tpr": R4(min(v["tpr"] for v in per.values())), "per_condition": per}
    return out


def boot_stats(flat, arm, W):
    """paired bootstrap distributions on K_train: pooled TPR, wFPR, pooled AUC."""
    m = _score_of(arm); f = flat["scores"][m]; d = flat["dec"][arm]; y, cond = flat["y"], flat["cond"]
    kt = np.isin(cond, C.K_TRAIN); pos, neg = kt & (y == 1), kt & (y == 0)
    wa = EV1.WAUC(f[kt], y[kt])
    tpr = (W[:, pos] * d[pos]).sum(1) / W[:, pos].sum(1)
    num = np.stack([(W * ((cond == c) & (y == 0) & d)).sum(1) for c in C.K_TRAIN], 1)
    den = np.stack([(W * ((cond == c) & (y == 0))).sum(1) for c in C.K_TRAIN], 1)
    wfpr = np.max(num / np.where(den > 0, den, np.nan), 1)
    auc = np.array([wa(Wb[kt]) for Wb in W])
    return {"tpr": tpr, "wfpr": wfpr, "auc": auc}


def p1(r):
    k, c = r["K_train"], C.CRIT["P1"]
    return bool(k["wfpr"] <= c["max_wfpr"] and k["dmax"] <= c["max_dfpr"] and k["wauc"] >= c["min_wauc"] and k["min_tpr"] >= c["min_tpr"])


def p2(r):
    k, c = r.get("K_unk"), C.CRIT["P2"]
    return bool(k and k["wfpr"] <= c["max_wfpr"] and k["wauc"] >= c["min_wauc"] and k["min_tpr"] >= c["min_tpr"])


def _ci(v):
    return EV1._ci(v)


def _p(d):
    return EV1._p_gt0(d)


def ece_metrics(flat, which):
    U = flat["unc"][which]; y, cond = flat["y"], flat["cond"]; kt = np.isin(cond, C.K_TRAIN)
    pc = U["p_cell"]
    per = {c: R4(EV1._ece(pc[cond == c], y[cond == c])) for c in C.K_TRAIN if np.any(cond == c)}
    return {"ece_pooled": R4(EV1._ece(pc[kt], y[kt])), "ece_max_condition": R4(max(per.values())), "ece_per_condition": per,
            "brier": R4(np.mean((pc[kt] - y[kt]) ** 2))}


def selective_metrics(flat, which, n_photos, BI):
    U = flat["unc"][which]; y, cond, pos = flat["y"], flat["cond"], flat["pos"]; kt = np.isin(cond, C.K_TRAIN)
    dec = np.where(U["risk_decided"], U["risk_ai"].astype(int), -1)
    risk = EV1.uncertainty(U["set_auth"][kt], U["set_ai"][kt], dec[kt], y[kt], pos[kt], n_photos, BI)
    conf_dec = np.where(U["set_ai"] & ~U["set_auth"], 1, np.where(U["set_auth"] & ~U["set_ai"], 0, -1))
    conf = EV1.uncertainty(U["set_auth"][kt], U["set_ai"][kt], conf_dec[kt], y[kt], pos[kt], n_photos, None)
    return {"risk_controlling": {k: risk[k] for k in ("decision_coverage", "inconclusive", "selective_accuracy", "class_rejection", "decisions")},
            "mondrian_conformal": {k: conf[k] for k in ("conformal_coverage", "decision_coverage", "selective_accuracy", "class_rejection")}}


def estimator_eval(flat, n_photos, BI, adaptive_ok):
    y, cond, pos, fold = flat["y"], flat["cond"], flat["pos"], flat["fold"]
    if not adaptive_ok:
        return {"evaluable": False}
    fop = np.full(int(pos.max()) + 1, -1)
    for p_, f_ in zip(pos, fold):
        fop[p_] = f_
    leak = ES.leakage_auc(flat["post"], y, cond, pos, fop)
    acc = ES.cell_accuracy(flat["post"], y, cond)
    # bootstrap CI of leakage: resample photos, recompute AUC of the (fixed) out-of-fold leakage scores
    from sklearn.linear_model import LogisticRegression
    cm = cond == "clean"; X, yy, pp = flat["post"][cm], y[cm], pos[cm]; s = np.full(len(yy), np.nan)
    for o in np.unique(fop[pp]):
        tr, te = fop[pp] != o, fop[pp] == o
        s[te] = LogisticRegression(max_iter=2000).fit(X[tr], yy[tr]).decision_function(X[te])
    wa = EV1.WAUC(s, yy)
    Wc = np.array([np.bincount(b, minlength=n_photos)[pp] for b in BI], float)
    bl = np.array([wa(w) for w in Wc])
    truth = flat["cell_true"]; kt = np.isin(cond, C.K_TRAIN); pred = flat["cells"]
    conf = {lab: {t: {g: int(np.sum(kt & (y == i) & (truth == t) & (pred == g))) for g in C.CELLS} for t in C.CELLS}
            for i, lab in ((0, "authentic"), (1, "ai"))}
    return {"evaluable": True, "leakage_auc": R4(leak), "leakage_ci95": _ci(bl), "leakage_boot": bl, "cell_accuracy": {k: R4(v) for k, v in acc.items()},
            "confusion_by_class": conf}


def seed_eval(flat, n_photos, adaptive_ok, B=C.B):
    BI = EV1.boot_idx(n_photos, B)
    W = np.array([np.bincount(b, minlength=n_photos)[flat["pos"]] for b in BI], float)
    arms = arm_list(flat)
    M = {a: arm_metrics(flat, a, n_photos) for a in arms}
    bs = {a: boot_stats(flat, a, W) for a in KEY_ARMS if a in flat["dec"]}
    for a in bs:
        M[a]["K_train"]["tpr_ci95"] = _ci(bs[a]["tpr"]); M[a]["K_train"]["wfpr_ci95"] = _ci(bs[a]["wfpr"]); M[a]["K_train"]["auc_ci95"] = _ci(bs[a]["auc"])
    est = estimator_eval(flat, n_photos, BI, adaptive_ok)
    g = lambda a, k: M[a]["K_train"][k]
    cr = {}
    for a in ("RA|ROB10", "RF|ROB10", "DROF|ROB10", "AN|ROB10", "F1M5|ROB10", "DROA|ROB10", "RF|CELL10", "RA|CELL10", "F1M5|CELL10"):
        cr[f"P1|{a}"] = p1(M[a]); cr[f"P2|{a}"] = p2(M[a])
    for a in ("RF|ROB10", "DROF|ROB10", "AN|ROB10"):
        d4 = bs[a]["wfpr"] - bs["F1M5|OP1"]["wfpr"]
        cr[f"P4|{a}"] = bool(g(a, "wfpr") <= g("F1M5|OP1", "wfpr") - C.CRIT["P4"]["min_wfpr_reduction"] and _ci(d4)[1] is not None and _ci(d4)[1] < 0)
        cr[f"P5|{a}"] = bool(g(a, "tpr") - g("R2|ROB10", "tpr") >= C.CRIT["P5"]["min_tpr_gain"])
    dT = bs["RA|ROB10"]["tpr"] - bs["RF|ROB10"]["tpr"]; dF = bs["RA|ROB10"]["wfpr"] - bs["RF|ROB10"]["wfpr"]; dA = bs["RA|ROB10"]["auc"] - bs["RF|ROB10"]["auc"]
    cr["P3_parts"] = {"tpr_gain": R4(g("RA|ROB10", "tpr") - g("RF|ROB10", "tpr")), "tpr_gain_ci95": _ci(dT), "wfpr_diff_ci95": _ci(dF), "auc_diff_ci95": _ci(dA),
                      "point": bool(g("RA|ROB10", "tpr") - g("RF|ROB10", "tpr") >= C.CRIT["P3"]["min_tpr_gain"]),
                      "noninferior": bool(_ci(dF)[1] is not None and _ci(dF)[1] <= C.CRIT["P3"]["max_wfpr_excess_ci_upper"]
                                          and _ci(dA)[0] is not None and _ci(dA)[0] >= C.CRIT["P3"]["min_auc_diff_ci_lower"])}
    swap = R4(g("RA|ROB10", "tpr") - g("RAswap|ROB10", "tpr"))
    if est["evaluable"]:
        c6 = C.CRIT["P6"]
        cr["P6"] = bool(est["leakage_auc"] <= c6["max_leak"] and est["leakage_ci95"][1] <= c6["max_leak_ci_upper"]
                        and est["cell_accuracy"]["authentic"] >= c6["min_cell_acc"] and est["cell_accuracy"]["ai"] >= c6["min_cell_acc"]
                        and est["cell_accuracy"]["gap"] <= c6["max_class_gap"] and swap <= c6["max_swap_loss"])
        cr["P6_leakage_clause"] = bool(est["leakage_auc"] <= c6["max_leak"] and est["leakage_ci95"][1] <= c6["max_leak_ci_upper"])
    else:
        cr["P6"] = False; cr["P6_leakage_clause"] = False
    e7 = {m: ece_metrics(flat, m) for m in ("RA", "RF")}
    c7 = C.CRIT["P7"]
    cr["P7"] = bool(e7["RA"]["ece_pooled"] <= c7["max_ece_pooled"] and e7["RA"]["ece_max_condition"] <= c7["max_ece_condition"]
                    and e7["RA"]["brier"] <= e7["RF"]["brier"] + c7["max_brier_excess"])
    s8 = {m: selective_metrics(flat, m, n_photos, BI) for m in ("RA", "RF")}
    c8 = C.CRIT["P8"]

    def p8(sm):
        r, c = sm["risk_controlling"], sm["mondrian_conformal"]
        return bool(r["decision_coverage"]["rate"] >= c8["min_decision_coverage"] and (r["selective_accuracy"]["rate"] or 0) >= c8["min_selective_accuracy"]
                    and r["inconclusive"]["rate"] <= c8["max_inconclusive"] and max(v["rate"] for v in r["class_rejection"].values()) <= c8["max_class_rejection"]
                    and min(v["rate"] for v in c["conformal_coverage"].values()) >= c8["min_conformal_coverage"])
    cr["P8|RA"], cr["P8|RF"] = p8(s8["RA"]), p8(s8["RF"])
    leak_b = est.get("leakage_boot")
    p = {"H1": _p(dT) if adaptive_ok else 1.0, "H2": _p(bs["F1M5|OP1"]["wfpr"] - bs["RF|ROB10"]["wfpr"]),
         "H3": _p(bs["RF|ROB10"]["tpr"] - bs["R2|ROB10"]["tpr"]), "H4": _p(C.LEAK_EVAL - leak_b) if leak_b is not None else 1.0}
    attr = {}
    for name, (a, b) in {"alpha_rule": ("F1M5|POOL10", "F1M5|OP1"), "threshold_rule": ("F1M5|ROB10", "F1M5|POOL10"),
                         "normalisation_grid": ("F1M5S|ROB10", "F1M5|ROB10"), "objective": ("RF|ROB10", "F1M5S|ROB10"), "adaptivity": ("RA|ROB10", "RF|ROB10"),
                         "cell_thresholds_RF": ("RF|CELL10", "RF|ROB10"), "cell_thresholds_RA": ("RA|CELL10", "RA|ROB10")}.items():
        attr[name] = {k: (R4(g(a, k) - g(b, k)), _ci(bs[a][kk] - bs[b][kk]) if a in bs and b in bs else None)
                      for k, kk in (("tpr", "tpr"), ("wfpr", "wfpr"), ("auc", "auc"))}
    est_out = {k: v for k, v in est.items() if k != "leakage_boot"}
    return {"metrics": M, "criteria": cr, "p": p, "attribution": attr, "estimator": est_out, "calibration": e7, "selective": s8, "swap_loss": swap}


def combine(seed_res, adaptive_ok_all):
    seeds = sorted(seed_res)
    ev = lambda k: all(seed_res[s]["criteria"][k] for s in seeds)
    pmax = {h: max(seed_res[s]["p"][h] for s in seeds) for h in ("H1", "H2", "H3", "H4")}
    holm = M8.holm(pmax, 0.05)
    P3 = bool(adaptive_ok_all and all(seed_res[s]["criteria"]["P3_parts"]["point"] and seed_res[s]["criteria"]["P3_parts"]["noninferior"] for s in seeds)
              and holm["H1"]["reject"])
    crit = {k: ev(k) for k in seed_res[seeds[0]]["criteria"] if k != "P3_parts"}
    crit["P3"] = P3
    not_eval = (not adaptive_ok_all) or (not crit["P6_leakage_clause"])
    fixed = [a for a in ("RF|ROB10", "DROF|ROB10", "AN|ROB10") if crit[f"P1|{a}"] and crit[f"P2|{a}"] and (crit[f"P4|{a}"] or crit[f"P5|{a}"])]
    fused_p1 = [a for a in ("RA|ROB10", "RF|ROB10", "DROF|ROB10", "AN|ROB10", "F1M5|ROB10", "DROA|ROB10", "RF|CELL10", "RA|CELL10", "F1M5|CELL10")
                if crit[f"P1|{a}"] and (adaptive_ok_all or a.split("|")[0] not in ("RA", "DROA"))]
    if not not_eval and crit["P6"] and crit["P1|RA|ROB10"] and crit["P2|RA|ROB10"] and P3:
        v = "ROBUST ADAPTIVE SUPPORTED"
    elif crit["P1|F1M5|ROB10"] and crit["P2|F1M5|ROB10"]:
        v = "THRESHOLD-ONLY SUFFICIENT"
    elif fixed:
        v = "ROBUST FIXED SUFFICIENT (" + ", ".join(a.split("|")[0] for a in fixed) + ")"
    elif fused_p1 or P3:
        v = "PARTIAL"
    else:
        v = "NOT FEASIBLE (within the tested methods, detectors, grids and data; not a proof of impossibility)"
    if not_eval:
        v = "ADAPTIVE NOT EVALUABLE WITHOUT LEAKAGE; " + v
    notes = ["exploratory: development data (the 119 training photos influenced earlier design decisions)",
             "no verdict approves CP2, Phase 3, deployment or a change of the 0.65 F2 gate; global detection only",
             "failure to show superiority is not equivalence; the oracle is diagnostic only"]
    if not (crit["P7"] and crit["P8|RA"] and crit["P8|RF"]):
        notes.append("P7 and/or P8 failed: NO claim of reliable calibration or uncertainty handling")
    return {"verdict": v, "criteria": crit, "hypotheses": {"p_max_over_seeds": pmax, "holm": holm}, "fixed_sufficient_arms": fixed,
            "fused_arms_meeting_P1": fused_p1, "adaptive_evaluable": not not_eval, "notes": notes,
            "failed": sorted(k for k, ok in crit.items() if not ok)}


def pareto(seed_res):
    """mean over seeds of (pooled AUC, pooled TPR, min TPR, wFPR) per method and alpha (K_train)."""
    out = {}
    for arm_base in ("RF", "RA", "AN", "R2", "F1M5"):
        for a in C.ALPHAS:
            if arm_base in ("RF", "RA", "AN"):
                arm = f"{arm_base}|ROB10" if a == C.ALPHA else f"{arm_base}@{a}|OWN"
            else:
                arm = f"{arm_base}|ROB@{a}"
            vals = [seed_res[s]["metrics"][arm]["K_train"] for s in seed_res if arm in seed_res[s]["metrics"]]
            if vals:
                out[f"{arm_base}@{a}"] = {k: R4(np.mean([v[k] for v in vals])) for k in ("auc", "tpr", "min_tpr", "wfpr", "wauc")}
    return out
