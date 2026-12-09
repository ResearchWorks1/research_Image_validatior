"""AAWF-F1 evaluation: metrics at the training-only operating points, photo-bootstrap CIs (weights = resampled photo
counts, identical resamples for every method), uncertainty metrics, estimator / shortcut diagnostics, criteria A1-A8,
primary improvements PI1-PI3, hypotheses HF1-HF4 (Holm) and the pre-registered verdict."""
from __future__ import annotations

import numpy as np
from scipy.special import expit

from aawf_f1 import core as F
from aawf_f1.fusion import EVAL_METHODS, cell_of
from aawf_r3d8 import mitigation as M8
from aawf_r3d9 import core as K9

R4 = lambda x: None if x is None or not np.isfinite(x) else round(float(x), 4)


class WAUC:
    """Weighted Mann-Whitney AUC (mid-ranks) for fixed scores and labels; weights vary (bootstrap photo counts)."""
    def __init__(self, s, y):
        self.u, self.inv = np.unique(np.asarray(s, float), return_inverse=True)
        self.y = np.asarray(y, float); self.m = len(self.u)

    def __call__(self, w):
        neg = np.bincount(self.inv, w * (1 - self.y), self.m); pos = np.bincount(self.inv, w * self.y, self.m)
        below = np.cumsum(neg) - neg
        den = pos.sum() * neg.sum()
        return float(np.sum(pos * (below + 0.5 * neg)) / den) if den > 0 else np.nan


def wilson_ci(k, n):
    return K9.wilson(int(k), int(n))


def _ci(v):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    return [R4(np.percentile(v, 2.5)), R4(np.percentile(v, 97.5))] if len(v) else [None, None]


def _ece(p, y, bins=10):
    o = np.argsort(p, kind="mergesort"); parts = np.array_split(o, bins)
    return float(sum(len(b) / len(p) * abs(y[b].mean() - p[b].mean()) for b in parts if len(b)))


def _ll(f, y, w):
    p = np.clip(expit(f), 1e-12, 1 - 1e-12)
    return float(-np.sum(w * (y * np.log(p) + (1 - y) * np.log(1 - p))) / np.sum(w))


def boot_idx(n, B=F.B, seed=0):
    return np.random.default_rng(seed).integers(0, n, (B, n))


def evaluate_table(flat, n_photos, conds_train, conds_unk, B=F.B, methods=None, criteria_set=True):
    """Metrics for one seed / one photo set. flat = fusion.run_seed table (or predict_set equivalent)."""
    methods = methods or [m for m in EVAL_METHODS if m in flat["pred"]]
    part = flat.get("part", np.full(len(flat["rows"]["y"]), "AF"))
    af = part == "AF"
    pos, cond, y = flat["rows"]["pos"][af], flat["rows"]["cond"][af], flat["rows"]["y"][af]
    P = {m: flat["pred"][m][af] for m in methods}
    D = {k: v[af] for k, v in flat["dec"].items()}
    aux = {k: v[af] for k, v in flat["aux"].items()}
    BI = boot_idx(n_photos, B)
    W = np.array([np.bincount(b, minlength=n_photos)[pos] for b in BI], float)     # (B, rows)
    one = np.ones(len(y))
    sets = {"K_train": np.isin(cond, conds_train), "K_unk": np.isin(cond, conds_unk)}
    res = {"n_photos": int(n_photos), "rows": int(len(y)), "methods": {}}
    boots = {}
    for m in methods:
        f = P[m]; op1 = D[f"{m}|op1"]
        r = {}
        for sname, sm in sets.items():
            if not sm.any():
                continue
            wa = WAUC(f[sm], y[sm])
            neg, posm = sm & (y == 0), sm & (y == 1)
            TP, FN = int(np.sum(op1[posm])), int(np.sum(~op1[posm])); FP, TN = int(np.sum(op1[neg])), int(np.sum(~op1[neg]))
            per = {}
            for c in [c for c in (conds_train if sname == "K_train" else conds_unk) if (cond == c).any()]:
                cm = cond == c
                n_, p_ = cm & (y == 0), cm & (y == 1)
                fp, tp = int(np.sum(op1[n_])), int(np.sum(op1[p_]))
                per[c] = {"auc": R4(WAUC(f[cm], y[cm])(one[cm])), "pr_auc": R4(K9.ap(f[n_], f[p_])),
                          "FP": fp, "TN": int(n_.sum() - fp), "TP": tp, "FN": int(p_.sum() - tp),
                          "fpr": R4(fp / n_.sum()), "tpr": R4(tp / p_.sum()), "fpr_wilson95": wilson_ci(fp, n_.sum()),
                          "tpr_wilson95": wilson_ci(tp, p_.sum()), "ece": R4(_ece(expit(f[cm]), y[cm])),
                          "brier": R4(np.mean((expit(f[cm]) - y[cm]) ** 2))}
            clean_fpr = per.get("clean", {}).get("fpr") if sname == "K_train" else r.get("K_train", {}).get("per_condition", {}).get("clean", {}).get("fpr")
            if clean_fpr is not None:
                for c in per:
                    per[c]["fpr_increase"] = R4(per[c]["fpr"] - clean_fpr)
            pr = expit(f[sm])
            r[sname] = {"auc": R4(wa(one[sm])), "pr_auc": R4(K9.ap(f[neg], f[posm])), "TP": TP, "FN": FN, "FP": FP, "TN": TN,
                        "tpr": R4(TP / max(TP + FN, 1)), "fpr": R4(FP / max(FP + TN, 1)),
                        "tpr_wilson95": wilson_ci(TP, TP + FN), "fpr_wilson95": wilson_ci(FP, FP + TN),
                        "balanced_accuracy": R4((TP / max(TP + FN, 1) + TN / max(FP + TN, 1)) / 2),
                        "wfpr": R4(max(v["fpr"] for v in per.values())), "worst_auc": R4(min(v["auc"] for v in per.values())),
                        "min_tpr": R4(min(v["tpr"] for v in per.values())),
                        "max_fpr_increase": R4(max(v.get("fpr_increase", 0) for v in per.values())),
                        "log_loss": R4(_ll(f[sm], y[sm], one[sm])), "brier": R4(np.mean((pr - y[sm]) ** 2)), "ece": R4(_ece(pr, y[sm])),
                        "per_condition": per}
            # operating points 2 and 3 (thresholds/bands from training data only)
            op2 = D[f"{m}|op2"][sm]
            r[sname]["OP2_tpr80"] = {"tpr": R4(np.mean(op2[y[sm] == 1])), "fpr": R4(np.mean(op2[y[sm] == 0]))}
            ab = D[f"{m}|op3_abstain"][sm]; ai = D[f"{m}|op3_ai"][sm]
            dec = ~ab
            r[sname]["OP3_cov80"] = {"coverage": R4(dec.mean()), "selective_accuracy": R4(np.mean((ai == (y[sm] == 1))[dec])) if dec.any() else None}
            r[sname]["uncertainty"] = uncertainty(D[f"{m}|set_auth"][sm], D[f"{m}|set_ai"][sm], D[f"{m}|conf_dec"][sm], y[sm], pos[sm], n_photos, BI)
            r[sname]["uncertainty_disagreement_rule"] = uncertainty(D[f"{m}|set_auth"][sm], D[f"{m}|set_ai"][sm], D[f"{m}|conf_dec_dis"][sm], y[sm], pos[sm], n_photos, None)
            # bootstrap distributions needed for CIs and hypotheses
            bA = np.array([wa(Wb[sm]) for Wb in W])
            bF = _boot_wfpr(op1, cond, y, sm, W)
            bT = np.array([np.sum(Wb[posm] * op1[posm]) / np.sum(Wb[posm]) for Wb in W])
            boots[(m, sname)] = {"auc": bA, "wfpr": bF, "tpr": bT}
            if m in ("M6", "M7") and sname == "K_train":
                boots[(m, sname)]["ll"] = np.array([_ll(f[sm], y[sm], Wb[sm]) for Wb in W])
            r[sname]["auc_ci95"] = _ci(bA); r[sname]["wfpr_ci95"] = _ci(bF); r[sname]["tpr_ci95"] = _ci(bT)
        res["methods"][m] = r
    res["_boots"] = boots
    res["dlr"] = {m: dlr(res["methods"][m]) for m in methods}
    return res, (pos, cond, y, P, D, aux, W)


def _boot_wfpr(op1, cond, y, sm, W):
    cs = np.unique(cond[sm])
    num = np.stack([(W * ((cond == c) & (y == 0) & op1)).sum(1) for c in cs], 1)
    den = np.stack([(W * ((cond == c) & (y == 0))).sum(1) for c in cs], 1)
    return np.max(num / np.where(den > 0, den, np.nan), 1)


def uncertainty(set_auth, set_ai, dec, y, pos, n_photos, BI):
    """Empirical conformal coverage (true label in the prediction set) is distinct from decision coverage (fraction decided)."""
    y = y.astype(int)
    cover = np.where(y == 1, set_ai, set_auth)
    decided = dec >= 0
    correct = decided & (dec == y)
    out = {"conformal_coverage": {}, "class_rejection": {}}
    for lab, name in ((0, "authentic"), (1, "ai")):
        m = y == lab
        out["conformal_coverage"][name] = {"rate": R4(cover[m].mean()), "count": int(cover[m].sum()), "n": int(m.sum()), "wilson95": wilson_ci(cover[m].sum(), m.sum())}
        out["class_rejection"][name] = {"rate": R4((~decided[m]).mean()), "count": int((~decided[m]).sum()), "n": int(m.sum()),
                                        "wilson95": wilson_ci((~decided[m]).sum(), m.sum())}
    nd = int(decided.sum())
    out["decision_coverage"] = {"rate": R4(decided.mean()), "count": nd, "n": int(len(y)), "wilson95": wilson_ci(nd, len(y))}
    out["inconclusive"] = {"rate": R4(1 - decided.mean()), "count": int(len(y) - nd), "n": int(len(y)), "wilson95": wilson_ci(len(y) - nd, len(y))}
    out["selective_accuracy"] = {"rate": R4(correct.sum() / nd) if nd else None, "count": int(correct.sum()), "n": nd, "wilson95": wilson_ci(correct.sum(), nd) if nd else None}
    out["decisions"] = {"AI": int(np.sum(dec == 1)), "AUTHENTIC": int(np.sum(dec == 0)), "INCONCLUSIVE": int(np.sum(dec < 0)),
                        "empty_set": int(np.sum(~set_auth & ~set_ai)), "both": int(np.sum(set_auth & set_ai))}
    if BI is not None:
        np.seterr(invalid="ignore", divide="ignore")
        W = np.array([np.bincount(b, minlength=n_photos)[pos] for b in BI], float)
        out["decision_coverage"]["boot95"] = _ci((W * decided).sum(1) / W.sum(1))
        out["selective_accuracy"]["boot95"] = _ci((W * correct).sum(1) / np.maximum((W * decided).sum(1), 1e-12))
        for lab, name in ((0, "authentic"), (1, "ai")):
            m = (y == lab)
            out["conformal_coverage"][name]["boot95"] = _ci((W * (cover & m)).sum(1) / (W * m).sum(1))
            out["class_rejection"][name]["boot95"] = _ci((W * (~decided & m)).sum(1) / (W * m).sum(1))
    return out


def dlr(r):
    """Provisional exploratory detector-level robustness requirement (not a gate)."""
    k = r.get("K_train")
    if not k:
        return None
    return {"max_fpr_increase": k["max_fpr_increase"], "worst_auc": k["worst_auc"], "absolute_wfpr": k["wfpr"],
            "pass_provisional": bool(k["max_fpr_increase"] <= F.CRIT["DLR"]["max_fpr_increase"] and k["worst_auc"] >= F.CRIT["DLR"]["min_worst_auc"])}


# ------------------------------------------------------------------------------------------------ estimator, shortcut diagnostics
def estimator_report(pos, cond, y, P, aux, fold, conds_train):
    from sklearn.linear_model import LogisticRegression
    qh = aux["qhat"]; Q = np.array([F.family_vector(c) for c in cond])
    kt = np.isin(cond, conds_train)
    fam = {}
    for j, name in enumerate(F.FAMILIES):
        fam[name] = {}
        for lab, cname in ((0, "authentic"), (1, "ai")):
            m = kt & (y == lab)
            fam[name][cname] = R4(K9.auc_pairs(qh[m & (Q[:, j] == 0), j], qh[m & (Q[:, j] == 1), j]))
        a, b = fam[name]["authentic"], fam[name]["ai"]
        fam[name]["gap"] = R4(abs(a - b)) if a is not None and b is not None else None
    # class-specific estimation errors (single-family and clean conditions)
    cells = cell_of(qh)
    truth = np.array(["clean" if q.sum() == 0 else (F.FAMILIES[int(np.argmax(q))] if q.sum() == 1 else "combined") for q in Q])
    errs = {}
    for lab, cname in ((0, "authentic"), (1, "ai")):
        m = (y == lab) & (truth != "combined")
        errs[cname] = {"error_rate": R4(np.mean(cells[m] != truth[m])), "errors": int(np.sum(cells[m] != truth[m])), "n": int(m.sum()),
                       "clean_called_degraded": int(np.sum((truth[m] == "clean") & (cells[m] != "clean"))),
                       "by_true_cell": {t: {c: int(np.sum((truth[m] == t) & (cells[m] == c))) for c in ["clean"] + F.FAMILIES}
                                        for t in ["clean"] + F.FAMILIES}}
    # leakage: grouped out-of-fold logistic on q_hat alone, clean A vs clean F (outer folds)
    cm = cond == "clean"; s = np.full(cm.sum(), np.nan); fc = fold[cm]; Xq, yq = qh[cm], y[cm]
    for o in np.unique(fc):
        tr, te = fc != o, fc == o
        if len(np.unique(yq[tr])) == 2:
            s[te] = LogisticRegression(max_iter=2000).fit(Xq[tr], yq[tr]).decision_function(Xq[te])
    leak = K9.auc_pairs(s[yq == 0], s[yq == 1])
    # weight distributions of M6 per condition and class
    wd = {}
    for c in np.unique(cond):
        wd[c] = {cname: {"mean": [R4(v) for v in aux["w_M6"][(cond == c) & (y == lab)].mean(0)],
                         "p05": [R4(v) for v in np.percentile(aux["w_M6"][(cond == c) & (y == lab)], 5, 0)],
                         "p95": [R4(v) for v in np.percentile(aux["w_M6"][(cond == c) & (y == lab)], 95, 0)]}
                 for lab, cname in ((0, "authentic"), (1, "ai"))}
    swap = {}
    for name, m in (("clean", cm), ("K_train", kt)):
        a6 = K9.auc_pairs(P["M6"][m & (y == 0)], P["M6"][m & (y == 1)]); a6s = K9.auc_pairs(P["M6swap"][m & (y == 0)], P["M6swap"][m & (y == 1)])
        swap[name] = {"auc_M6": R4(a6), "auc_M6swap": R4(a6s), "loss": R4(a6 - a6s)}
    clean_delta = R4(K9.auc_pairs(P["M6"][cm & (y == 0)], P["M6"][cm & (y == 1)]) - K9.auc_pairs(P["M5"][cm & (y == 0)], P["M5"][cm & (y == 1)]))
    return {"family_auc_by_class": fam, "class_specific_errors": errs, "leakage_auc_qhat_clean": R4(leak),
            "weights_M6_by_condition_class": wd, "swap": swap, "M6clean_minus_M5_auc": clean_delta,
            "ood_rate": {c: R4(aux["ood"][cond == c].mean()) for c in np.unique(cond)}}


# ------------------------------------------------------------------------------------------------ criteria, hypotheses, verdict
def _p_gt0(d):
    d = np.asarray(d, float); d = d[np.isfinite(d)]
    return float((1 + np.sum(d <= 0)) / (len(d) + 1))


def seed_criteria(res, est):
    C = F.CRIT; Mt = res["methods"]; bo = res["_boots"]
    g = lambda m, s="K_train": Mt[m][s]
    out = {}
    for m in ("M5", "M6"):
        dA = bo[(m, "K_train")]["auc"] - bo[("BEST", "K_train")]["auc"]
        dF = bo[(m, "K_train")]["wfpr"] - bo[("BEST", "K_train")]["wfpr"]
        out[f"A1|{m}"] = {"delta_auc": R4(g(m)["auc"] - g("BEST")["auc"]), "ci95": _ci(dA),
                          "pass": bool(g(m)["auc"] - g("BEST")["auc"] >= C["A1"]["min_delta_auc"] and _ci(dA)[0] > C["A1"]["ci_lower_gt"])}
        a3 = (g(m)["wfpr"] <= C["A3"]["max_wfpr"] and g(m)["max_fpr_increase"] <= C["A3"]["max_fpr_increase"]
              and g(m)["wfpr"] <= g("BEST")["wfpr"] - C["A3"]["min_wfpr_reduction_vs_best"])
        out[f"A3|{m}"] = {"wfpr": g(m)["wfpr"], "max_fpr_increase": g(m)["max_fpr_increase"], "best_wfpr": g("BEST")["wfpr"], "pass": bool(a3)}
        a4 = g(m)["tpr"] >= g("BEST")["tpr"] - C["A4"]["max_tpr_drop"] and g(m)["min_tpr"] >= C["A4"]["min_condition_tpr"]
        if m == "M6":
            a4 = a4 and g("M6")["tpr"] >= g("M5")["tpr"] - C["A4"]["max_tpr_drop"]
        out[f"A4|{m}"] = {"tpr": g(m)["tpr"], "best_tpr": g("BEST")["tpr"], "m5_tpr": g("M5")["tpr"], "min_condition_tpr": g(m)["min_tpr"], "pass": bool(a4)}
        u = Mt[m].get("K_unk")
        a5 = bool(u and u["wfpr"] <= C["A5"]["max_wfpr_unk"] and u["worst_auc"] >= C["A5"]["min_worst_auc_unk"])
        if m == "M6" and u:
            a5 = a5 and u["auc"] >= Mt["M5"]["K_unk"]["auc"] + C["A5"]["auc_noninferiority_vs_M5"]
        out[f"A5|{m}"] = {"auc_unk": u and u["auc"], "wfpr_unk": u and u["wfpr"], "worst_auc_unk": u and u["worst_auc"], "pass": a5}
        out[f"PI2|{m}"] = {"wfpr_minus_best": R4(g(m)["wfpr"] - g("BEST")["wfpr"]), "ci95": _ci(dF),
                           "pass": bool(g(m)["wfpr"] <= g("BEST")["wfpr"] - C["PI2"]["min_wfpr_reduction_vs_best"] and _ci(dF)[1] is not None
                                        and _ci(dF)[1] < C["PI2"]["ci_upper_lt"] and out[f"A4|{m}"]["pass"])}
    dA = bo[("M6", "K_train")]["auc"] - bo[("M5", "K_train")]["auc"]
    dF = bo[("M5", "K_train")]["wfpr"] - bo[("M6", "K_train")]["wfpr"]
    out["A2_parts"] = {"delta_auc": R4(g("M6")["auc"] - g("M5")["auc"]), "delta_auc_ci95": _ci(dA),
                       "wfpr_reduction": R4(g("M5")["wfpr"] - g("M6")["wfpr"]), "wfpr_reduction_ci95": _ci(dF),
                       "path_a_point": bool(g("M6")["auc"] - g("M5")["auc"] >= C["A2"]["auc_superiority"]),
                       "path_a_noninferior": bool(_ci(-dF)[1] is not None and _ci(-dF)[1] <= C["A2"]["wfpr_noninferiority_ci_upper"]),
                       "path_b_point": bool(g("M5")["wfpr"] - g("M6")["wfpr"] >= C["A2"]["wfpr_superiority"]),
                       "path_b_noninferior": bool(_ci(dA)[0] is not None and _ci(dA)[0] >= C["A2"]["auc_noninferiority_ci_lower"])}
    e = C["A6"]; k6 = g("M6")
    out["A6"] = {"ece_pooled": k6["ece"], "max_ece_condition": R4(max(v["ece"] for v in k6["per_condition"].values())),
                 "brier_M6": k6["brier"], "brier_M5": g("M5")["brier"],
                 "pass": bool(k6["ece"] <= e["max_ece_pooled"] and max(v["ece"] for v in k6["per_condition"].values()) <= e["max_ece_condition"]
                              and k6["brier"] <= g("M5")["brier"] + e["max_brier_excess_vs_M5"])}
    a7 = F.CRIT["A7"]; fam = est["family_auc_by_class"]
    fam_ok = all(fam[f]["authentic"] is not None and fam[f]["ai"] is not None and fam[f]["authentic"] >= a7["min_family_auc_per_class"]
                 and fam[f]["ai"] >= a7["min_family_auc_per_class"] and fam[f]["gap"] <= a7["max_class_gap"] for f in F.FAMILIES)
    out["A7"] = {"family_ok": bool(fam_ok), "leakage_auc": est["leakage_auc_qhat_clean"], "swap": est["swap"],
                 "pass": bool(fam_ok and est["leakage_auc_qhat_clean"] <= a7["max_leakage_auc"]
                              and est["swap"]["clean"]["loss"] <= a7["max_swap_auc_loss"] and est["swap"]["K_train"]["loss"] <= a7["max_swap_auc_loss"]),
                 "note": "passing A7 is NOT proof that shortcut learning has been eliminated"}
    u = k6["uncertainty"]; a8 = F.CRIT["A8"]
    out["A8"] = {"conformal_coverage": {k: v["rate"] for k, v in u["conformal_coverage"].items()}, "decision_coverage": u["decision_coverage"]["rate"],
                 "inconclusive": u["inconclusive"]["rate"], "selective_accuracy": u["selective_accuracy"]["rate"],
                 "class_rejection": {k: v["rate"] for k, v in u["class_rejection"].items()},
                 "pass": bool(min(v["rate"] for v in u["conformal_coverage"].values()) >= a8["min_conformal_coverage"]
                              and u["decision_coverage"]["rate"] >= a8["min_decision_coverage"] and u["inconclusive"]["rate"] <= a8["max_inconclusive"]
                              and (u["selective_accuracy"]["rate"] or 0) >= a8["min_selective_accuracy"]
                              and max(v["rate"] for v in u["class_rejection"].values()) <= a8["max_class_rejection"])}
    hyp = {"HF1": dA, "HF2": dF, "HF3": bo[("M6", "K_train")]["auc"] - bo[("BEST", "K_train")]["auc"],
           "HF4": bo[("M6", "K_train")]["ll"] - bo[("M7", "K_train")]["ll"]}
    out["p"] = {h: _p_gt0(v) for h, v in hyp.items()}
    return out


def combine(seed_out):
    """All-seed criteria, Holm, A2 and the verdict."""
    seeds = sorted(seed_out)
    every = lambda key: all(seed_out[s][key]["pass"] for s in seeds)
    p = {h: max(seed_out[s]["p"][h] for s in seeds) for h in ("HF1", "HF2", "HF3", "HF4")}
    holm = M8.holm(p, F.ALPHA)
    a2a = all(seed_out[s]["A2_parts"]["path_a_point"] and seed_out[s]["A2_parts"]["path_a_noninferior"] for s in seeds) and holm["HF1"]["reject"]
    a2b = all(seed_out[s]["A2_parts"]["path_b_point"] and seed_out[s]["A2_parts"]["path_b_noninferior"] for s in seeds) and holm["HF2"]["reject"]
    crit = {"A2": bool(a2a or a2b), "A2_path_a": bool(a2a), "A2_path_b": bool(a2b), "A6": every("A6"), "A7": every("A7"), "A8": every("A8")}
    for m in ("M5", "M6"):
        for a in ("A1", "A3", "A4", "A5", "PI2"):
            crit[f"{a}|{m}"] = every(f"{a}|{m}")
    core = lambda m: crit[f"A1|{m}"] and crit[f"A3|{m}"] and crit[f"A4|{m}"] and crit[f"A5|{m}"]
    PI = {"PI1": crit["A1|M5"] or crit["A1|M6"], "PI2": crit["PI2|M5"] or crit["PI2|M6"], "PI3": crit["A2"]}
    if crit["A2"] and crit["A7"] and core("M6"):
        v = "ADAPTIVE FUSION SUPPORTED (pilot level)"
    elif core("M5") or core("M6"):
        v = "FUSION SUPPORTED, ADAPTIVITY NOT SHOWN"
    elif any(PI.values()):
        v = "PARTIAL"
    else:
        v = "NOT SUPPORTED"
    notes = ["no verdict approves CP2, Phase 3, deployment or a change to the 0.65 F2 gate",
             "global detection only: no partial AI-edit detection claim",
             "passing A7 is not proof that shortcut learning has been eliminated"]
    if v == "FUSION SUPPORTED, ADAPTIVITY NOT SHOWN":
        notes.append("fusion core passes for " + ", ".join(m for m in ("M5", "M6") if core(m)) + "; adaptivity failed on "
                     + ", ".join(k for k in ("A2", "A7") if not crit[k]))
    if not crit["A6"] or not crit["A8"]:
        notes.append("A6 and/or A8 failed: NO claim of reliable calibration or deployment readiness")
    failed = sorted(k for k, ok in crit.items() if not ok and k not in ("A2_path_a", "A2_path_b"))
    return {"verdict": v, "criteria": crit, "primary_improvements": PI, "hypotheses": {"p_max_over_seeds": p, "holm": holm},
            "failed": failed, "notes": notes, "core_pass": {m: bool(core(m)) for m in ("M5", "M6")}}


def strip(res):
    return {k: v for k, v in res.items() if k != "_boots"}
