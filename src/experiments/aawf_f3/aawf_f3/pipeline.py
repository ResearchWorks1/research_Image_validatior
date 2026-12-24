"""AAWF-F3 nested pipeline: a line-by-line copy of aawf_f2.pipeline.run_seed with the level-0 calls routed through the F3
wrapper (arm-specific training rows). Level-1 (F1 references, F2 fit_level1, predict) is the frozen F2/F1 code, unchanged.
Additionally records, per outer fold, the numerical ROB05/ROB10 thresholds and the level-1 cross-fitted OOF fused scores of
RF@0.05 and RF (needed for T2 V1/V2 and for the bootstrap with threshold re-estimation), and the D-AVG arm.

NOTHING HERE MAY RUN WITHOUT AN APPROVED FitGuard (core.require_fit_approval).

P1 (2026-11-30): LOFO / LOGO / level-0 reuse / extra records / final models, all behind keyword-only options whose defaults keep
the T2 code path unchanged (golden test t_p1_default_paths_unchanged).
"""
from __future__ import annotations

import numpy as np

from aawf_f3 import core as K, level0 as L0

RECORD_METHODS = ("RF@0.05", "RF")
DEFAULT_SALTS = {"inner": "inner|{o}", "sel": "sel|{o}", "l1": "l1|{o}", "f2": "f2|{o}"}     # F1/F2 salts (unchanged)
FINAL_SALTS = {"sel": "sel|final", "f2": "f2|final"}                                       # F2 fit_final convention (decision D4)
SINGLE_METHODS = ("R1", "R2")                                                              # G8 single heads (decision D6)


def d_avg_level1(M, T, gpos, salt):
    """D-AVG: fixed weights (0.5, 0.5) on Platt-calibrated D1/D2 logits; ROB05 threshold from level-1 cross-fitted OOF scores
    over the same 4 data-independent level-1 folds that F2 fit_level1 uses (C.folds(., 4, salt))."""
    PL, C = M["PL"], M["C"]
    up = np.unique(T["pos"])
    fl = C.folds([gpos[p] for p in up], 4, salt)
    fold_of_pos = np.full(int(T["pos"].max()) + 1, -1)
    for j, (_, te) in enumerate(fl):
        fold_of_pos[up[te]] = j
    w = np.array([0.5, 0.5])
    y, cond = T["y"], T["cond"]
    oof = np.full(len(y), np.nan)
    for j in range(len(fl)):
        tr = fold_of_pos[T["pos"]] != j
        cal = PL.calibrators(T["R"][tr], y[tr])
        oof[~tr] = PL.apply_cal(cal, T["R"][~tr])[:, :2] @ w
    cal = PL.calibrators(T["R"], y)
    return {"cal": cal, "w": w, "oof": oof, "tau05": C.tau_rob(oof, y, cond, C.ALPHA_CONS), "tau10": C.tau_rob(oof, y, cond, C.ALPHA)}


def logo_salts(g):
    """Design v5 §5.5 inner salt 'aawf_f3|logo|<g>' and the approved naming pattern (decision D2, 2026-11-30). level0_cross appends
    '|sel<j>' to the inner salt, giving 'aawf_f3|logo|<g>|sel<j>' for the per-fold recipe selection."""
    base = f"aawf_f3|logo|{g}"
    return {"inner": base, "sel": f"{base}|sel", "l1": f"{base}|l1", "f2": f"{base}|f2"}


class MissingConditions(RuntimeError):
    """Required conditions are unavailable: the affected unit is NOT EVALUABLE (decision D8); nothing is skipped silently."""


def run_seed_f3(M, factory, FEAT, MEAS, MEASOP, groups, arm, log=print, fold_filter=None, *, exclude_family=None, outer=None,
                salts=None, level0_from=None, f1_refs=True, extra=False, capture=None, forbid_photos=None):
    """aawf_f2.pipeline.run_seed with F3 level-0 (arm). fold_filter: optional set of outer folds (dry runs / resumability).

    P1 keyword-only options (defaults = pre-P1 behaviour):
      exclude_family  LOFO family h: level-0 training rows, selection objective, level-1 rows (Platt, np_fix, thresholds) without h
      outer, salts    LOGO: explicit [(train_idx, test_idx)] and salt formats (logo_salts(g))
      level0_from     {fold: capture entry}: reuse level-0 outputs of an earlier run (B-LOFO reuses arm B; no level-0 fit)
      f1_refs         False skips the F1 reference level 1 (not used by any F3 criterion; LOFO/LOGO)
      extra           record R1/R2 level-1 OOF + thresholds (G8), the G10 fused-score Platt, the threshold condition set, photo sets
      capture         dict filled per fold with level-0 scores, recipes, fitted heads, level-1 objects (exports, B-LOFO reuse)
      forbid_photos   photo positions that must not be in any outer-training set (LOGO held-out generator)
    """
    K.assert_guarded_factory(factory)        # C4 (P6): also when level 0 is reused (level-1 fits follow)
    C, PL, FU, F1 = M["C"], M["PL"], M["FU"], M["F1"]
    n = len(groups); gpos = {i: groups[i] for i in range(n)}
    conds_all = [c for c in C.K_TRAIN + C.K_UNK if c in FEAT]
    ktr = [c for c in C.K_TRAIN if c in FEAT]
    excl = []
    if exclude_family is not None:
        excl = list(K.FAMILIES[exclude_family])
        missing = [c for c in K.K_TRAIN + K.K_UNK if c not in FEAT]
        if missing:
            raise MissingConditions(f"LOFO {exclude_family}: conditions unavailable {missing}")
        ktr = [c for c in ktr if c not in excl]
    if level0_from is not None and arm != "B":
        raise ValueError("level-0 reuse is only allowed for the clean-trained arm B (B-LOFO)")
    sl = dict(DEFAULT_SALTS, **(salts or {}))
    kw0 = {"exclude_conds": excl} if excl else {}
    rows, recs = [], []
    Z_out = {d: {} for d in FU.DETS}
    for o, (tr, te) in enumerate(F1.folds(groups, 5, "outer") if outer is None else outer):
        if fold_filter is not None and o not in fold_filter:
            continue
        assert not set(tr) & set(te), "outer train/test overlap"
        if forbid_photos is not None:
            assert not set(map(int, tr)) & set(map(int, forbid_photos)), "held-out photos in an outer-training set"
        if level0_from is None:
            Zin, choices_in = L0.level0_cross(M, factory, FEAT, tr, groups, sl["inner"].format(o=o), arm, **kw0)
            dets = {d: L0.fit_detector(M, factory, d, FEAT, tr, groups, sl["sel"].format(o=o), arm, **kw0) for d in FU.DETS}
            Zfull = {d: {} for d in FU.DETS}
            for d in FU.DETS:
                for key, s in FU.score_detector(dets[d], FEAT, te).items():
                    Zfull[d].setdefault(key, np.full(n, np.nan))[te] = s
                    Z_out[d].setdefault(key, np.full(n, np.nan))[te] = s
        else:
            src = level0_from[o]
            assert np.array_equal(np.asarray(src["train_idx"]), np.asarray(tr)) and np.array_equal(np.asarray(src["test_idx"]), np.asarray(te)), \
                "reused level-0 outputs belong to a different fold"
            Zin, choices_in, dets, Zfull = src["Zin"], src["choices_in"], src["dets"], src["Zfull"]
            for d in FU.DETS:
                for key, s in Zfull[d].items():
                    Z_out[d].setdefault(key, np.full(n, np.nan))[te] = s[te]
        T = PL.make_rows(Zin, MEAS, MEASOP, tr, ktr)
        assert set(np.unique(T["pos"])) <= set(tr), "level-1 rows contain outer-test photos"
        if excl:
            got = set(np.unique(T["cond"]).tolist())
            if got & set(excl):
                raise AssertionError(f"held-out family {exclude_family} in level-1 rows")
            if got != set(ktr):
                raise MissingConditions(f"fold {o}: level-1 conditions {sorted(got)} != expected {ktr}")
        L1 = FU.fit_level1(T, gpos, sl["l1"].format(o=o)) if f1_refs else None    # F1 references (kept for exact F2 parity)
        L = PL.fit_level1(T, gpos, sl["f2"].format(o=o))
        AVG = d_avg_level1(M, T, gpos, sl["f2"].format(o=o)) if arm.startswith("D") else None
        Tm = PL.make_rows(Zfull, MEAS, MEASOP, te, conds_all)
        assert set(np.unique(Tm["pos"])) <= set(te)
        pr = PL.predict(L, Tm)
        if f1_refs:
            S1, D1 = PL.f1_ref_arms(L1, T, L["cellsT"], Tm, pr["cells"])
            pr["scores"].update(S1); pr["dec"].update(D1)
        if AVG is not None:
            s_avg = PL.apply_cal(AVG["cal"], Tm["R"])[:, :2] @ AVG["w"]
            pr["scores"]["DAVG"] = s_avg
            pr["dec"]["DAVG|ROB05"] = s_avg >= AVG["tau05"]; pr["dec"]["DAVG|ROB10"] = s_avg >= AVG["tau10"]
        rows.append({"fold": o, "pos": Tm["pos"], "cond": Tm["cond"], "y": Tm["y"], "cell_true": Tm["cell_true"], **pr})
        recs.append({"fold": o, "arm": arm, "train_conds_DA": K.ARMS[arm]["train_conds"],
                     "recipes_outer": {d: {"view": dets[d]["view"], "C": dets[d]["C"]} for d in dets}, "recipes_inner": choices_in,
                     "weights": {m: np.asarray(L["params"][m]["w"]).tolist() for m in RECORD_METHODS},
                     "thr": {m: {r: float(L["thr"][m][r]) for r in ("ROB05", "ROB10")} for m in RECORD_METHODS},
                     "thr_ROB10": {m: L["thr"][m]["ROB10"] for m in L["names"]},
                     "level1_oof": {m: L["oof"][m].tolist() for m in RECORD_METHODS},
                     "level1_rows": {"pos": T["pos"].tolist(), "cond": T["cond"].tolist(), "y": T["y"].tolist()},
                     "davg": None if AVG is None else {"tau05": float(AVG["tau05"]), "tau10": float(AVG["tau10"]), "oof": AVG["oof"].tolist()}})
        if extra:
            a, b = FU.fit_platt(np.asarray(L["oof"]["RF@0.05"]), T["y"])          # G10 fused-score Platt (decision D5)
            recs[-1].update({"level1_oof_single": {m: L["oof"][m].tolist() for m in SINGLE_METHODS},
                             "thr_single": {m: {r: float(L["thr"][m][r]) for r in ("ROB05", "ROB10")} for m in SINGLE_METHODS},
                             "g10_platt": {"a": float(a), "b": float(b),
                                           "fitted_on": "level-1 cross-fitted OOF RF@0.05 scores, K_train rows of the outer-training photos"},
                             "tau_conds": [c for c in C.K_TRAIN if c in set(T["cond"].tolist())], "excluded_conds": excl,
                             "exclude_family": exclude_family, "salts": {k: v.format(o=o) for k, v in sl.items()},
                             "train_photos": sorted(map(int, tr)), "test_photos": sorted(map(int, te)),
                             "level0_reused": level0_from is not None, "f1_refs": f1_refs,
                             "davg_cal": None if AVG is None else [list(map(float, ab)) for ab in AVG["cal"]],
                             "level1_cal": [list(map(float, ab)) for ab in L["cal"]]})
        if capture is not None:
            capture[o] = {"train_idx": np.asarray(tr), "test_idx": np.asarray(te), "Zin": Zin, "Zfull": Zfull, "choices_in": choices_in,
                          "dets": dets, "level1": {k: v for k, v in L.items() if k != "oof"}, "davg": AVG}
        log(f"[F3 {arm}] fold {o}: RF@0.05 w {recs[-1]['weights']['RF@0.05']} tau05 {recs[-1]['thr']['RF@0.05']['ROB05']:.6f}")
    return rows, recs, Z_out


def fit_final_arm(M, factory, FEAT, MEAS, MEASOP, groups, arm, Z_out):
    """Final models on all 119 S photos (design v5 §5.3 'Final models (for C/X)'; decision D4), F2 convention:
    level-0 heads re-selected and fitted on all photos (salt 'sel|final'; 3 x 33 level-0 fits); level 1 = F2 fit_final on the
    outer out-of-fold level-0 scores Z_out (salt 'f2|final'); D-AVG (D arms); the G10 Platt on the final level-1 OOF fused scores.
    Written to the freeze only (C/X stay closed until a verified freeze and a separate approval)."""
    K.assert_guarded_factory(factory)        # C4 (P6)
    PL, FU = M["PL"], M["FU"]
    n = len(groups); gpos = {i: groups[i] for i in range(n)}
    heads = {d: L0.fit_detector(M, factory, d, FEAT, np.arange(n), groups, FINAL_SALTS["sel"], arm) for d in FU.DETS}
    Lf, T = PL.fit_final(Z_out, MEAS, MEASOP, groups)
    AVG = d_avg_level1(M, T, gpos, FINAL_SALTS["f2"]) if arm.startswith("D") else None
    a, b = FU.fit_platt(np.asarray(Lf["oof"]["RF@0.05"]), T["y"])
    return {"arm": arm, "heads": heads, "level1": {k: v for k, v in Lf.items() if k != "oof"},
            "davg": None if AVG is None else {k: v for k, v in AVG.items() if k != "oof"}, "g10_platt": {"a": float(a), "b": float(b)},
            "recipes": {d: {"view": heads[d]["view"], "C": heads[d]["C"]} for d in heads}, "salts": dict(FINAL_SALTS)}


# P6 correction C4 (approved 2026-12-01): the legacy helper run_arm(arm, seeds, operation) was REMOVED. It loaded the real S inputs and
# fitted a full nested arm through FitGuard under any operation name that had a record (e.g. t2_reproduction), outside every stage's
# own validation. No stage used it. Real fitting is reachable only through the stage children (probe / t2run / integration / f3run),
# each behind its operation's full validator and, for F3, an active orchestrated execution (core.require_fit_context).
