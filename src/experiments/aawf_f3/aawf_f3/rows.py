"""AAWF-F3 fit plan and leakage audit at the INDEX level (photo ids, conditions, types): enumerates every level-0 fit the
nested pipeline would perform, with its training photos and rows, and asserts isolation. No features, no fitting."""
from __future__ import annotations

import numpy as np

from aawf_f3 import core as K


def _det_conds(arm, det, exclude_family=None):
    a = K.ARMS[arm]
    conds = list(a["train_conds"]) if det in K.DA_DETECTORS else ["clean"]
    if exclude_family:
        conds = [c for c in conds if c not in K.FAMILIES[exclude_family]]
    return conds


def plan_arm(groups, arm, exclude_family=None, outer=None, salts=None):
    """Enumerate level-0 fits for one arm (one crop seed; identical for every seed because folds depend on photo ids only).
    outer: optional list of (train_idx, test_idx) (LOGO); default = F1 outer folds. salts: {"inner", "sel"} formats with {o}
    (P1: LOGO uses pipeline.logo_salts(g), as executed)."""
    M = K.load_frozen()
    F, FU = M["F1"], M["FU"]
    n = len(groups)
    fits, checks = [], []
    outer = outer or [(tr, te) for tr, te in F.folds(groups, 5, "outer")]
    sl = {"inner": "inner|{o}", "sel": "sel|{o}", **(salts or {})}
    for o, (tr, te) in enumerate(outer):
        trs, tes = set(map(int, tr)), set(map(int, te))
        checks.append(("outer train/test disjoint", not trs & tes))

        def select_and_fit(idx, salt, det, stage):
            idx = np.asarray(idx)
            sub = [groups[i] for i in idx]
            conds = _det_conds(arm, det, exclude_family)
            for c in conds:
                K.check_condition(c)
                checks.append((f"{stage}: training condition in K_train", c in K.K_TRAIN))
            types = M["FU"]._own(F.DETECTORS[det][0])
            for (itr, ite) in F.folds(sub, 4, salt):
                tp = set(map(int, idx[itr]))
                checks.append((f"{stage}: selection fit uses only outer-training photos", tp <= trs and not tp & tes))
                checks.append((f"{stage}: selection eval photos disjoint from selection fit photos", not tp & set(map(int, idx[ite]))))
                fits.append({"outer": o, "stage": stage, "det": det, "kind": "selection", "n_candidates": len(F.VIEWS) * len(F.C_GRID),
                             "train_photos": len(tp), "train_rows": len(tp) * len(conds) * 2, "conds": conds, "types": types})
            fits.append({"outer": o, "stage": stage, "det": det, "kind": "final", "n_candidates": 1, "train_photos": len(idx),
                         "train_rows": len(idx) * len(conds) * 2, "conds": conds, "types": types})
            checks.append((f"{stage}: final fit uses only outer-training photos", set(map(int, idx)) <= trs))

        tr = np.asarray(tr)
        inner = sl["inner"].format(o=o)
        for j, (itr, ite) in enumerate(F.folds([groups[i] for i in tr], 4, inner)):
            checks.append(("level-1 rows: inner held-out photos inside outer-training", set(map(int, tr[ite])) <= trs))
            for det in FU.DETS:
                select_and_fit(tr[itr], f"{inner}|sel{j}", det, "level0_cross")
        for det in FU.DETS:
            select_and_fit(tr, sl["sel"].format(o=o), det, "outer_head")
    n_lr = sum(f["n_candidates"] for f in fits)        # every candidate (view, C) of a selection fold is one logistic-regression fit
    return {"arm": arm, "exclude_family": exclude_family, "n_outer": len(outer), "n_fit_groups": len(fits), "n_logreg_fits_per_seed": n_lr,
            "checks_total": len(checks), "checks_failed": [c for c, ok in checks if not ok], "fits": fits}


def logo_outer(photos, gen):
    tr = np.array([i for i, p in enumerate(photos) if p["gen"] != gen]); te = np.array([i for i, p in enumerate(photos) if p["gen"] == gen])
    return [(tr, te)]


def plan_final(groups, arm):
    """Final models on all photos (P1 decision D4; F2 fit_final convention): per detector one recipe selection over 4 inner folds
    (salt 'sel|final') + one final fit = 3 x 33 level-0 fits. Level 1 is fitted on the outer out-of-fold scores (no level-0 fit)."""
    M = K.load_frozen()
    F, FU = M["F1"], M["FU"]
    n = len(groups); idx = np.arange(n)
    fits = []
    for det in FU.DETS:
        conds = _det_conds(arm, det)
        for (itr, ite) in F.folds(list(groups), 4, "sel|final"):
            fits.append({"outer": "final", "stage": "final_head", "det": det, "kind": "selection", "n_candidates": len(F.VIEWS) * len(F.C_GRID),
                         "train_photos": len(itr), "train_rows": len(itr) * len(conds) * 2, "conds": conds})
        fits.append({"outer": "final", "stage": "final_head", "det": det, "kind": "final", "n_candidates": 1, "train_photos": n,
                     "train_rows": n * len(conds) * 2, "conds": conds})
    return {"arm": arm, "n_fit_groups": len(fits), "n_logreg_fits_per_seed": sum(f["n_candidates"] for f in fits), "checks_total": 0,
            "checks_failed": [], "fits": fits}


def full_plan(photos):
    from aawf_f3 import pipeline as P3
    groups = [p["group"] for p in photos]
    out = {"primary_and_sensitivity": {a: plan_arm(groups, a) for a in K.ARMS},
           "lofo": {h: plan_arm(groups, "D", exclude_family=h) for h in K.FAMILIES},
           "logo": {}, "logo_B": {}, "final": {a: plan_final(groups, a) for a in K.ARMS}}
    for g in K.TRAIN_GENS:
        # P1: LOGO uses the design salt family 'aawf_f3|logo|<g>' (pipeline.logo_salts, decision D2), exactly as executed; B-LOGO
        # (clean comparator, decision D3) has its own level-0 fits. The audit also checks the generator split (no photo of g in any fit).
        (tr, te), = logo_outer(photos, g)
        gen_idx = {i for i, ph in enumerate(photos) if ph["gen"] == g}
        for grp, arm in (("logo", "D"), ("logo_B", "B")):
            p = plan_arm(groups, arm, outer=[(tr, te)], salts={k: v for k, v in P3.logo_salts(g).items() if k in ("inner", "sel")})
            p["heldout_generator_excluded_from_training"] = (not set(map(int, tr)) & gen_idx) and set(map(int, te)) == gen_idx
            if not p["heldout_generator_excluded_from_training"]:
                p["checks_failed"].append("LOGO split contains held-out generator photos in training")
            out[grp][g] = p
    summ = {"seeds": len(K.SEEDS)}
    for grp, d in out.items():
        for k, p in d.items():
            summ[f"{grp}:{k}"] = {"logreg_fits_per_seed": p["n_logreg_fits_per_seed"], "checks": p["checks_total"], "failed": len(p["checks_failed"])}
    summ["lofo_B:*"] = {"logreg_fits_per_seed": 0, "note": "B-LOFO reuses arm B's level-0 outputs; only level 1 is refitted"}
    summ["level0_fits_per_seed_total"] = sum(v["logreg_fits_per_seed"] for k, v in summ.items() if isinstance(v, dict))
    summ["level0_fits_total"] = summ["level0_fits_per_seed_total"] * len(K.SEEDS)
    out["summary"] = summ
    return out


def fit_breakdown(plan):
    """Rows (job, variant, fold, stage, detector, kind, fits_per_seed) for every level-0 fit group of the full plan. The plan is
    identical for every crop seed (folds depend on photo ids only), so the per-seed table applies to seeds 0, 1 and 2."""
    jobs = {"primary_and_sensitivity": lambda k: k, "lofo": lambda k: f"D-LOFO-{k}", "logo": lambda k: f"D-LOGO-{k}",
            "logo_B": lambda k: f"B-LOGO-{k}", "final": lambda k: k}
    rows = []
    for grp, name in jobs.items():
        for k, p in plan[grp].items():
            variant = name(k) if grp != "final" else f"{k} (final models)"
            for f in p["fits"]:
                rows.append({"job": name(k), "variant": variant, "fold": f["outer"], "stage": f["stage"], "detector": f["det"], "kind": f["kind"],
                             "fits_per_seed": f["n_candidates"], "train_photos": f["train_photos"], "train_rows": f["train_rows"]})
    return rows
