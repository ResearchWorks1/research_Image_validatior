"""AAWF-F3 evaluation (design v5 §6.0-§6.6, §7.1). P1, 2026-11-30. PURE ARRAY COMPUTATIONS on stored unit records: no model is
fitted here (the G10 Platt parameters and the SD3 propensity were fitted, and recorded, in the approved experiment process).

Unit records: units[variant][seed] = {"flat": {pos, cond, y, fold, "scores|<m>", "dec|<m>|<rule>", ...}, "recs": [per fold]}
  variants: B, D, D_half, B_pool, D_pool, B-LOFO-<h>, D-LOFO-<h>, B-LOGO-<g>, D-LOGO-<g>
Result structure (also recomputed independently by replay.py):
  per_seed[variant][method][seed] = {"point": {...}, "ci": {...}}  ; tests[H1..H4] ; holm ; holm_adjusted ; G[G1..G10] ; lofo[h] ;
  logo[g] ; selection_sensitivity ; d_half ; shortcut[variant][method][seed] ; secondary ; provisional_outcome
Strictness (decision D8): a missing threshold or evaluation condition raises metrics.MissingCondition. For the primary scope this
makes the whole result NOT EVALUABLE (T3); for a secondary scope only that criterion is NOT EVALUABLE (pass None), never a pass.

P1 corrections (approved 2026-12-01): every DECISION statistic is exact (metrics.Prepared.quantities_exact, aawf_f3.exact):
point values, bootstrap replicates (integer weights), means over seeds, CI bounds, p-values and Holm (with adjusted p). Descriptive
per-seed CIs stay float percentiles. The §6.5 category is returned as 'provisional_outcome' (never 'verdict'); whether it becomes a
final verdict is decided only by verdict.status_record from the technical gates.
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np

from aawf_f3 import core as K, exact as X, metrics as MT, shortcut as SC, verdict as VD

PRIMARY_METHODS = {"B": ["RF@0.05", "RF", "R1", "R2"], "D": ["RF@0.05", "RF", "R1", "R2", "DAVG"]}
FAMILY_TOKENS = {"blur": ("blur",), "resize": ("down", "up"), "jpeg": ("jpeg",), "noise": ("noise",)}


def lofo_variants():
    return [f"{a}-LOFO-{h}" for h in K.FAMILIES for a in ("B", "D")]


def logo_variants():
    return [f"{a}-LOGO-{g}" for g in K.TRAIN_GENS for a in ("B", "D")]


def h_related_unseen(h):
    """K_unk conditions containing a component of family h (reported separately; not part of G6)."""
    return [c for c in K.K_UNK if any(part.startswith(tok) for part in c.split("+") for tok in FAMILY_TOKENS[h])]


def oof_of(r, method):
    if method in ("RF@0.05", "RF"):
        return r["level1_oof"][method]
    if method in ("R1", "R2"):
        return r["level1_oof_single"][method]
    if method == "DAVG":
        return r["davg"]["oof"]
    raise KeyError(method)


def arm_rec(unit, method):
    f = unit["flat"]
    test = {"pos": np.asarray(f["pos"], int), "cond": np.asarray(f["cond"]), "y": np.asarray(f["y"]), "score": np.asarray(f[f"scores|{method}"], float),
            "fold": np.asarray(f["fold"], int)}
    folds = {}
    for r in unit["recs"]:
        lr = r["level1_rows"]
        folds[int(r["fold"])] = {"pos": np.asarray(lr["pos"], int), "cond": np.asarray(lr["cond"]), "y": np.asarray(lr["y"]),
                                 "oof": np.asarray(oof_of(r, method), float)}
    return {"test": test, "folds": folds}


def scope_of(variant):
    """(tau_conds, eval_conds, auc_conds) of a variant."""
    if "-LOFO-" in variant:
        h = variant.split("-LOFO-")[1]
        return [c for c in K.K_TRAIN if c not in K.FAMILIES[h]], K.K_TRAIN + K.K_UNK, []
    if "-LOGO-" in variant:
        return list(K.K_TRAIN), list(K.K_TRAIN), ["clean"]
    return list(K.K_TRAIN), K.K_TRAIN + K.K_UNK, list(K.K_TRAIN)


def methods_of(variant):
    return PRIMARY_METHODS["D" if variant.startswith("D") else "B"]


def _summ(q, variant):
    """Derived quantities (exact Fractions when q is exact)."""
    if "-LOGO-" in variant:
        d = MT.derived(q, K.K_TRAIN)
    elif "-LOFO-" in variant:
        h = variant.split("-LOFO-")[1]
        d = {"fpr_h": max(q["fpr"][c] for c in K.FAMILIES[h]), "min_tpr_h": min(q["tpr"][c] for c in K.FAMILIES[h]),
             "h_related_unseen_wfpr": max(q["fpr"][c] for c in h_related_unseen(h)), "h_related_unseen_min_tpr": min(q["tpr"][c] for c in h_related_unseen(h))}
    else:
        d = MT.derived(q, K.K_TRAIN, K.K_UNK)
    return {**{k: v for k, v in d.items() if not isinstance(v, str)}, "fpr": q["fpr"], "tpr": q["tpr"], "auc": q["auc"]}


def _floatify(o):
    if isinstance(o, Fraction):
        return float(o)
    if isinstance(o, dict):
        return {k: _floatify(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_floatify(v) for v in o]
    return o


def _flat_numbers(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flat_numbers(v, key + "/"))
        elif isinstance(v, (int, float, Fraction)) and not isinstance(v, bool):
            out[key] = float(v)
    return out


def ece_exact(p, y, bins=10):
    """Equal-count 10-bin ECE (same bins as metrics.ece_equal_count) computed exactly from the exact binary values of p."""
    p = np.asarray(p, float); y = np.asarray(y, float)
    order = np.argsort(p, kind="stable")
    e = Fraction(0)
    for chunk in np.array_split(order, bins):
        if len(chunk):
            mp = sum((Fraction(float(v)) for v in p[chunk]), Fraction(0)) / len(chunk)
            my = Fraction(int(round(y[chunk].sum())), len(chunk))
            e += Fraction(len(chunk), len(p)) * abs(mp - my)
    return e


def g10_seed(unit, W=None):
    """ECE of the Platt-calibrated D-RF05 probability on held-out K_train rows (fold-specific Platt from the records). Decision values
    exact; per-seed photo-bootstrap CIs (§6.0, descriptive) from the bootstrap-expanded sample."""
    f = unit["flat"]; ab = {int(r["fold"]): r["g10_platt"] for r in unit["recs"]}
    cond, y, s, fold = np.asarray(f["cond"]), np.asarray(f["y"], float), np.asarray(f["scores|RF@0.05"], float), np.asarray(f["fold"], int)
    pos = np.asarray(f["pos"], int)
    a = np.array([ab[o]["a"] for o in fold]); b = np.array([ab[o]["b"] for o in fold])
    p = 1 / (1 + np.exp(-(a * s + b)))
    kt = np.isin(cond, K.K_TRAIN)
    per = {c: ece_exact(p[cond == c], y[cond == c]) for c in K.K_TRAIN}
    pooled, mx = ece_exact(p[kt], y[kt]), max(per.values())
    out = {"pooled_ece": float(pooled), "max_condition_ece": float(mx), "per_condition_ece": {c: float(v) for c, v in per.items()},
           "exact": {"pooled_ece": X.s(pooled), "max_condition_ece": X.s(mx)}, "_exact": (pooled, mx)}
    if W is not None:
        def one(w):
            wr = w[pos]
            pc = [MT.ece_weighted(p[cond == c], y[cond == c], wr[cond == c]) for c in K.K_TRAIN]
            return MT.ece_weighted(p[kt], y[kt], wr[kt]), max(pc)
        bs = [one(w) for w in W]
        out["ci_pooled_ece"] = MT.percentile_ci([x[0] for x in bs]); out["ci_max_condition_ece"] = MT.percentile_ci([x[1] for x in bs])
    return out


def _arg(dct, conds, fn):
    """Condition attaining max / min (first in the fixed condition order on ties)."""
    return fn(conds, key=lambda c: (dct[c] if fn is min else -dct[c], conds.index(c)))


def evaluate(units, meas, prop, label, B=K.B_BOOT, seeds=None):
    """-> result dict (see module doc). label: comparator label (verdict.comparator_label). B: bootstrap replicates (2000)."""
    seeds = seeds or K.SEEDS
    n = len(meas["A"])
    W = MT.boot_weights(n, B, 0)
    preps, not_eval = {}, {}
    for variant in units:
        tau_c, ev, auc_c = scope_of(variant)
        for m in methods_of(variant):
            for s in seeds:
                key = (variant, m, s)
                try:
                    if m not in ("RF@0.05",) and variant not in ("B", "D"):
                        continue                                   # other methods of non-primary variants: exported only
                    preps[key] = MT.Prepared(arm_rec(units[variant][s], m), tau_c, ev, auc_c if m == "RF@0.05" else [])
                except (MT.MissingCondition, KeyError) as e:
                    not_eval[key] = f"{type(e).__name__}: {e}"
    for v in ("B", "D"):
        for m in PRIMARY_METHODS[v]:
            for s in seeds:
                if (v, m, s) in not_eval or (v, m, s) not in preps:
                    raise MT.MissingCondition(f"primary scope not evaluable: {(v, m, s)} {not_eval.get((v, m, s))}")
    point_q = {k: P.quantities_exact(None) for k, P in preps.items()}
    summ_point = {k: _summ(q, k[0]) for k, q in point_q.items()}
    summ_boot = {k: [] for k in preps}
    for b in range(B):
        w = W[b]
        for k, P in preps.items():
            summ_boot[k].append(_summ(P.quantities_exact(w), k[0]))

    per_seed = {}
    for (variant, m, s), sp in summ_point.items():
        fl = _flat_numbers(sp)
        bl = [_flat_numbers(x) for x in summ_boot[(variant, m, s)]]
        ci = {kk: MT.percentile_ci([x[kk] for x in bl]) for kk in fl}
        per_seed.setdefault(variant, {}).setdefault(m, {})[str(s)] = {"point": _floatify(sp), "ci": ci}

    def val(variant, m, s, k, b=None):
        src = summ_point[(variant, m, s)] if b is None else summ_boot[(variant, m, s)][b]
        return src[k]

    def delta(vt, mt, vc, mc, k):
        seeds_d = [val(vt, mt, s, k) - val(vc, mc, s, k) for s in seeds]
        boot = [sum((val(vt, mt, s, k, b) - val(vc, mc, s, k, b) for s in seeds), Fraction(0)) / len(seeds) for b in range(B)]
        return seeds_d, boot

    def mean_boot(v, m, k):
        return [sum((val(v, m, s, k, b) for s in seeds), Fraction(0)) / len(seeds) for b in range(B)]

    tests, boots = {}, {}
    for H, (vt, mt, vc, mc) in {"H1": ("D", "RF@0.05", "B", "RF@0.05"), "H2": ("D", "R1", "B", "R1"), "H3": ("D", "R2", "B", "R2"),
                                "H4": ("D", "DAVG", "B", "RF@0.05")}.items():
        d, bt = delta(vt, mt, vc, mc, "min_tpr")
        p, (lo, hi), m = X.p_one_sided(bt), X.ci(bt), X.mean(d)
        tests[H] = {"comparison": f"{vt}:{mt} - {vc}:{mc} (min-TPR at ROB05, K_train)", "delta_seeds": [float(x) for x in d], "mean": float(m),
                    "p_one_sided": float(p), "ci": [float(lo), float(hi)], "exact": {"mean": X.s(m), "p_one_sided": X.s(p), "ci": [X.s(lo), X.s(hi)],
                                                                                    "delta_seeds": [X.s(x) for x in d]}}
        boots[H] = bt
    holm, adj = X.holm({H: Fraction(tests[H]["exact"]["p_one_sided"]) for H in tests})
    for H in tests:
        tests[H]["p_holm_adjusted"] = float(adj[H]); tests[H]["exact"]["p_holm_adjusted"] = X.s(adj[H])
    dseeds = {H: [Fraction(x) for x in tests[H]["exact"]["delta_seeds"]] for H in tests}
    G = {}
    G["G1"] = VD.g1(dseeds["H1"], boots["H1"], holm["H1"])
    G["G2"] = VD.g2([val("D", "RF@0.05", s, "wfpr") for s in seeds], [val("D", "RF@0.05", s, "increase") for s in seeds])
    dauc, bauc = delta("D", "RF@0.05", "B", "RF@0.05", "clean_auc")
    G["G3"] = VD.g3(bauc, dauc)
    wD, wB = [val("D", "RF@0.05", s, "worst_auc") for s in seeds], [val("B", "RF@0.05", s, "worst_auc") for s in seeds]
    G["G4"] = VD.g4(wD, wB)
    G["G4"]["worst_condition_per_seed"] = [MT.derived(point_q[("D", "RF@0.05", s)], K.K_TRAIN)["worst_auc_condition"] for s in seeds]
    lo4, hi4 = X.ci(mean_boot("D", "RF@0.05", "worst_auc"))
    G["G4"]["ci_mean_D"] = [float(lo4), float(hi4)]
    du, bu = delta("D", "RF@0.05", "B", "RF@0.05", "unk_min_tpr")
    G["G5"] = VD.g5([val("D", "RF@0.05", s, "unk_wfpr") for s in seeds], du, bu)
    lofo, lofo_exact = {}, {}
    for h in K.FAMILIES:
        vD, vB = f"D-LOFO-{h}", f"B-LOFO-{h}"
        if vD not in units or vB not in units:
            lofo[h] = lofo_exact[h] = {"not_evaluable": "unit missing"}; continue
        bad = [str(not_eval[k]) for k in not_eval if k[0] in (vD, vB) and k[1] == "RF@0.05"]
        if bad:
            lofo[h] = lofo_exact[h] = {"not_evaluable": "; ".join(bad)}; continue
        fD, tD, tB, fB = ([val(v, "RF@0.05", s, k) for s in seeds] for v, k in ((vD, "fpr_h"), (vD, "min_tpr_h"), (vB, "min_tpr_h"), (vB, "fpr_h")))
        dl = [a - b for a, b in zip(tD, tB)]
        lofo_exact[h] = {"fpr_h_D_seeds": fD, "min_tpr_h_D_seeds": tD, "min_tpr_h_B_seeds": tB}
        fam = K.FAMILIES[h]
        att = {"fpr_h_D": [_arg(point_q[(vD, "RF@0.05", s)]["fpr"], fam, max) for s in seeds],
               "min_tpr_h_D": [_arg(point_q[(vD, "RF@0.05", s)]["tpr"], fam, min) for s in seeds],
               "min_tpr_h_B": [_arg(point_q[(vB, "RF@0.05", s)]["tpr"], fam, min) for s in seeds],
               "fpr_h_B": [_arg(point_q[(vB, "RF@0.05", s)]["fpr"], fam, max) for s in seeds]}
        mbD, mbT, mbB = mean_boot(vD, "RF@0.05", "fpr_h"), mean_boot(vD, "RF@0.05", "min_tpr_h"), mean_boot(vB, "RF@0.05", "min_tpr_h")
        cis = {"mean_fpr_h_D": X.ci(mbD), "mean_min_tpr_h_D": X.ci(mbT), "mean_min_tpr_h_B": X.ci(mbB),
               "mean_delta": X.ci([a - b for a, b in zip(mbT, mbB)])}
        lofo[h] = {"family_conditions": fam, "fpr_h_D_seeds": [float(x) for x in fD], "min_tpr_h_D_seeds": [float(x) for x in tD],
                   "min_tpr_h_B_seeds": [float(x) for x in tB], "fpr_h_B_seeds": [float(x) for x in fB], "delta_seeds": [float(x) for x in dl],
                   "attaining_conditions": att, "ci": {k: [float(a), float(b)] for k, (a, b) in cis.items()},
                   "exact": {"fpr_h_D_seeds": [X.s(x) for x in fD], "min_tpr_h_D_seeds": [X.s(x) for x in tD], "min_tpr_h_B_seeds": [X.s(x) for x in tB],
                             "fpr_h_B_seeds": [X.s(x) for x in fB], "delta_seeds": [X.s(x) for x in dl]},
                   "h_related_unseen_conditions": h_related_unseen(h),
                   "h_related_unseen_wfpr_D_seeds": [float(val(vD, "RF@0.05", s, "h_related_unseen_wfpr")) for s in seeds],
                   "h_related_unseen_min_tpr_D_seeds": [float(val(vD, "RF@0.05", s, "h_related_unseen_min_tpr")) for s in seeds],
                   "h_related_unseen_note": "reported separately; not part of G6"}
    G["G6"] = VD.g6(lofo_exact)
    logo, logo_exact = {}, {}
    for g in K.TRAIN_GENS:
        vD, vB = f"D-LOGO-{g}", f"B-LOGO-{g}"
        if vD not in units or vB not in units:
            logo[g] = logo_exact[g] = {"not_evaluable": "unit missing"}; continue
        bad = [str(not_eval[k]) for k in not_eval if k[0] in (vD, vB) and k[1] == "RF@0.05"]
        if bad:
            logo[g] = logo_exact[g] = {"not_evaluable": "; ".join(bad)}; continue
        logo_exact[g] = {"clean_auc_D_seeds": [val(vD, "RF@0.05", s, "clean_auc") for s in seeds], "wfpr_D_seeds": [val(vD, "RF@0.05", s, "wfpr") for s in seeds]}
        logo[g] = {f"{k}_{a}_seeds": [float(val(f"{a}-LOGO-{g}", "RF@0.05", s, k)) for s in seeds] for a in ("D", "B") for k in ("clean_auc", "wfpr", "min_tpr")}
    G["G7"] = VD.g7(logo_exact)
    G["G8"] = VD.g8(dseeds["H2"], dseeds["H3"], holm)
    G["G9"] = VD.g9(dseeds["H4"], holm)
    try:
        e = [g10_seed(units["D"][s], W) for s in seeds]
        G["G10"] = VD.g10([x["_exact"][0] for x in e], [x["_exact"][1] for x in e])
        for x in e:
            x.pop("_exact")
        G["G10"]["per_seed"] = e
    except (KeyError, ValueError) as ex:
        G["G10"] = {"pass": None, "not_evaluable": f"{type(ex).__name__}: {ex}"}
    sel = {"not_evaluable": "pooled-selection units missing"}
    if all((v, "RF@0.05", s) in summ_point for v in ("B_pool", "D_pool") for s in seeds):
        dp = [val("D_pool", "RF@0.05", s, "min_tpr") - val("B_pool", "RF@0.05", s, "min_tpr") for s in seeds]
        mp, m1 = X.mean(dp), Fraction(tests["H1"]["exact"]["mean"])
        sel = {"delta_pool_seeds": [float(x) for x in dp], "delta_pool_mean": float(mp), "delta_primary_mean": float(m1),
               "selection_sensitive": VD.selection_sensitive(m1, mp), "exact": {"delta_pool_mean": X.s(mp), "delta_primary_mean": X.s(m1)},
               "note": "B-RF05-pool is a new clean-trained configuration, not the F2 method; never used for G1-G3"}
    dh = {"not_evaluable": "D_half units missing"}
    if all(("D_half", "RF@0.05", s) in summ_point for s in seeds):
        dh = {"delta_min_tpr_vs_B_seeds": [float(val("D_half", "RF@0.05", s, "min_tpr") - val("B", "RF@0.05", s, "min_tpr")) for s in seeds],
              "wfpr_seeds": [float(val("D_half", "RF@0.05", s, "wfpr")) for s in seeds], "note": "secondary clean-weighting sensitivity; never selected over D-RF05"}
    shortcut = {}
    for v in ("B", "D"):
        for m in SC.SD_METHODS:
            if m not in PRIMARY_METHODS[v]:
                continue
            for s in seeds:
                shortcut.setdefault(v, {}).setdefault(m, {})[str(s)] = SC.all_sd(arm_rec(units[v][s], m), meas, prop)
    secondary = {k: G[k]["pass"] for k in ("G4", "G5", "G6", "G7", "G8", "G9", "G10")}
    oc = VD.outcome(G, secondary, bool(sel.get("selection_sensitive", False)), G["G8"]["heads_failed"] if not G["G8"]["pass"] else None,
                    comparator_label=label, not_evaluable=[k for k, v in secondary.items() if v is None] + ([] if "not_evaluable" not in sel else ["SELECTION-SENSITIVITY"]))
    res = {"label": label, "B": B, "seeds": seeds, "per_seed": per_seed, "tests": tests, "holm": holm,
           "holm_adjusted": {H: float(v) for H, v in adj.items()}, "G": G, "lofo": lofo, "logo": logo,
           "selection_sensitivity": sel, "d_half": dh, "shortcut": shortcut, "secondary": secondary, "provisional_outcome": oc,
           "not_evaluable_scopes": {"|".join(map(str, k)): v for k, v in not_eval.items()}}
    res["wording"] = wording(G, tests, per_seed, seeds)
    res["g6_report"] = g6_report(res)
    return res


def wording(G, tests, per_seed, seeds):
    """§6.6 fixed texts, filled for every failed G4/G8/G9 (values only; text unchanged). 'Holm p' = the Holm-ADJUSTED p-value
    (P1 correction 2026-12-01; the raw one-sided p is reported separately in tests[H].p_one_sided)."""
    out = {}
    if G["G4"]["pass"] is False:
        vals = [per_seed["D"]["RF@0.05"][str(s)]["point"]["worst_auc"] for s in seeds]
        cs = G["G4"]["worst_condition_per_seed"]
        out["G4"] = VD.fill_wording("G4", x=round(G["G4"]["mean_D"], 4), a=round(min(vals), 4), b=round(max(vals), 4),
                                    c=max(set(cs), key=cs.count), y=round(G["G4"]["mean_B"], 4))
    if G["G8"]["pass"] is False:
        for h in G["G8"]["heads_failed"]:
            H = "H2" if h == "CLIP" else "H3"
            out[f"G8|{h}"] = VD.fill_wording("G8", head=h, x=round(tests[H]["mean"], 4), p=round(tests[H]["p_holm_adjusted"], 4))
    if G["G9"]["pass"] is False:
        out["G9"] = VD.fill_wording("G9", x=round(tests["H4"]["mean"], 4), p=round(tests["H4"]["p_holm_adjusted"], 4))
    out["ALL"] = VD.WORDING["ALL"]
    return out


def _cell(frac_str, cond=None):
    f = Fraction(frac_str)
    return f"{f.numerator}/{f.denominator} = {float(f):.4f}" + (f" [{cond}]" if cond else "")


def g6_report(res):
    """G6 reporting block in the approved format (decision review 2026-12-01 §3)."""
    G6, lofo = res["G"]["G6"], res["lofo"]
    L = ["G6 — unseen degradation type (LOFO), design v5 §5.5 / §6.3. Secondary criterion; qualifies but cannot change the outcome category.",
         "Rule per family h: mean over seeds FPR_h(D) <= 0.15  AND  mean minTPR_h(D) >= mean minTPR_h(B).",
         "FPR_h = worst FPR over the conditions of h; minTPR_h = lowest TPR over the conditions of h; thresholds fitted without h.",
         f"Comparator label: {res['label']}.", ""]
    for h in K.FAMILIES:
        L.append(f"Family: {h}  (conditions: {', '.join(K.FAMILIES[h])})")
        r, gr = lofo[h], G6[h]
        if "not_evaluable" in r:
            L += [f"Family result: NOT EVALUABLE ({r['not_evaluable']})", ""]; continue
        e, a, ci = r["exact"], r["attaining_conditions"], r["ci"]
        L += ["| Seed | D worst FPR_h [cond] | D min-TPR_h [cond] | B min-TPR_h [cond] | B worst FPR_h [cond] | Δ min-TPR (D − B) |",
              "|---|---|---|---|---|---|"]
        for i, s in enumerate(res["seeds"]):
            L.append(f"| {s} | {_cell(e['fpr_h_D_seeds'][i], a['fpr_h_D'][i])} | {_cell(e['min_tpr_h_D_seeds'][i], a['min_tpr_h_D'][i])} | "
                     f"{_cell(e['min_tpr_h_B_seeds'][i], a['min_tpr_h_B'][i])} | {_cell(e['fpr_h_B_seeds'][i], a['fpr_h_B'][i])} | {_cell(e['delta_seeds'][i])} |")
        ge = gr["exact"]
        fmt_ci = lambda k: f"(95% CI {ci[k][0]:.4f}–{ci[k][1]:.4f})"
        L.append(f"| Mean | {_cell(ge['mean_fpr_h_D'])} {fmt_ci('mean_fpr_h_D')} | {_cell(ge['mean_min_tpr_h_D'])} {fmt_ci('mean_min_tpr_h_D')} | "
                 f"{_cell(ge['mean_min_tpr_h_B'])} {fmt_ci('mean_min_tpr_h_B')} | — | {_cell(ge['mean_delta'])} {fmt_ci('mean_delta')} |")
        L.append(f"Clause FPR (mean <= 0.15): {'PASS' if gr['clause_fpr'] else 'FAIL'}   Clause TPR (mean D >= mean B): {'PASS' if gr['clause_tpr'] else 'FAIL'}")
        L.append(f"Family result: {'PASS' if gr['pass'] else 'FAIL'}")
        L.append("Flags (descriptive, not criteria): " + ("; ".join(gr["flags"]) if gr["flags"] else "none"))
        L.append(f"h-related unseen (K_unk; reported separately, not part of G6): {', '.join(r['h_related_unseen_conditions'])}; "
                 f"D wFPR per seed {[round(x, 4) for x in r['h_related_unseen_wfpr_D_seeds']]}, mean {np.mean(r['h_related_unseen_wfpr_D_seeds']):.4f}; "
                 f"D min-TPR per seed {[round(x, 4) for x in r['h_related_unseen_min_tpr_D_seeds']]}, mean {np.mean(r['h_related_unseen_min_tpr_D_seeds']):.4f}")
        L.append("")
    overall = "NOT EVALUABLE" if G6["pass"] is None else ("PASS" if G6["pass"] else "FAIL")
    L.append("Overall G6: PASS only if all four families PASS; NOT EVALUABLE if any family is NOT EVALUABLE; otherwise FAIL.")
    L.append(f"Overall G6 result: {overall} — families failing: {G6['families_failing'] or 'none'} — families not evaluable: {G6['families_not_evaluable'] or 'none'}")
    if overall != "PASS":
        L.append("Qualifier: LIMITED UNSEEN-DEGRADATION GENERALISATION")
    return "\n".join(L)


def flatten_result(res):
    """Every reported number / flag / string as {path: value} (lists indexed); used by replay comparisons and freeze hashing."""
    out = {}

    def walk(o, p):
        if isinstance(o, dict):
            for k, v in o.items():
                walk(v, f"{p}/{k}" if p else str(k))
        elif isinstance(o, (list, tuple)):
            for i, v in enumerate(o):
                walk(v, f"{p}[{i}]")
        elif isinstance(o, (np.floating, float, Fraction)):
            out[p] = float(o)
        elif isinstance(o, (np.integer, int)) and not isinstance(o, bool):
            out[p] = int(o)
        else:
            out[p] = o if o is None or isinstance(o, (bool, str)) else (bool(o) if isinstance(o, np.bool_) else str(o))
    walk(res, "")
    return out
