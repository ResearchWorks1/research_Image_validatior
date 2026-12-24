"""AAWF-F3 runner.

Stages:
  dryrun      NO model fitting. Config hash, environment report, S-scope input verification, photo partition and fold-map check,
              S feature loading (shapes/finiteness only), full index-level fit plan + leakage audit, T2 targets and stored
              decision intervals, guard self-tests, and the approval request for the first fitting operation.
  t2          T1/T2 reproduction (fits the B arm = F2 S stage; aawf_f3.t2run), laptop prepared env, configuration k-sky_t1.
              REQUIRES approvals/t2_reproduction.json naming the T2 spec sha256 and the T1 gate mode (exact_v5 | amendment_A1).
  experiment  F3 arms B, D, D_half, *_pool, LOFO, LOGO, final models, evaluation, exports, replay, freeze (aawf_f3.f3run; P1,
              2026-11-30). REQUIRES approvals/f3_experiment.json naming f3run.spec_sha256(), the package sha256 and k-sky_t1
              (prerequisite P7; no such record exists).
  integration Integration Option A (aawf_f3.integration; docs/AAWF_F3_INTEGRATION_A_PLAN.md): real F3 code on in-memory SYNTHETIC
              data, fold 0, k-sky_t1; software check only, not F3 evidence. REQUIRES approvals/f3_integration_check.json.
  cx          post-freeze exploratory C/X. REQUIRES a verified F3 freeze (freeze.assert_cx_allowed); the stage itself is not
              implemented (separate approval).
  probe       T1 environment probe (docs/AAWF_F3_T1_PROBE_PLAN.md): 495 level-0 fits x 6 kernel/thread configurations, seed 0,
              outer fold 0, fresh process each. REQUIRES approvals/t1_env_probe.json naming the plan sha256 (aawf_f3.probe).
              Not T2: no level-1 model, no T2 result, no freeze.

Usage (laptop):  .venv/Scripts/python.exe -m aawf_f3.runner dryrun      (run from experiments/aawf_f3)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from aawf_f3 import core as K          # numpy is imported inside dryrun() so that `probe` (orchestrator) stays stdlib-only

OUT = K.ROOT / "data" / "f3_dryrun"


def _w(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)), encoding="utf-8")


def guard_selftests():
    res = {}
    M = K.load_frozen()
    try:
        K.FitGuard(M["K9"].make_model, operation="t2_reproduction"); res["fitguard_blocks_real_factory"] = False
    except K.FittingNotApproved as e:
        res["fitguard_blocks_real_factory"] = True; res["fitguard_message"] = str(e)
    for name, p in (("duplicate_folder_refused", K.REFUSED_DIRS[0] / "config.json"),
                    ("C_features_refused_pre_freeze", K.F1_DIR / "features" / "C" / "clean__s0.npz"),
                    ("X_features_refused_pre_freeze", K.F1_DIR / "features" / "X" / "clean__s0.npz"),
                    ("C_results_refused_pre_freeze", K.F2_DIR / "C_results.json")):
        try:
            K.guard_path(p); res[name] = False
        except PermissionError:
            res[name] = True
    try:
        K.check_condition("webp"); res["reserved_condition_refused"] = False
    except ValueError:
        res["reserved_condition_refused"] = True
    res["all_pass"] = all(v for k, v in res.items() if isinstance(v, bool))
    return res


def approval_request(plan, photos):
    """The 'stop and report' content required before any fitting (user instruction 2026-11-30)."""
    prim = plan["primary_and_sensitivity"]
    return {
        "first_operation_requiring_approval": "t2_reproduction",
        "t2_reproduction": {
            "purpose": "T1/T2: re-execute the frozen F2 S stage for the clean-trained arm B so that B-RF05 equals the stored F2 RF@0.05|ROB05 "
                       "(and RF|ROB05, RF|ROB10); reconstruct the per-fold ROB05 thresholds; required before any F3 comparison",
            "is_part_of_F3_experiment": "No: reproduction gate for the comparator (it also yields the fold models S1 would later reuse)",
            "models_fitted": {"level0": f"StandardScaler + LogisticRegression(class_weight='balanced') heads D1 (CLIP-F2), D2 (DINOv2-F2), "
                                        f"D3 (aligned CLIP), clean rows only; {prim['B']['n_logreg_fits_per_seed']} fits per seed incl. recipe selection",
                              "level1": "F1 references (F1 fit_level1) and F2 fit_level1 per outer fold: per-detector Platt, condition estimator "
                                        "(E1-E4 logistic models on the 17 + E4 measurements), np_fix / RA / DRO / AN solvers, risk and conformal "
                                        "quantiles, exactly as in F2",
                              "seeds": K.SEEDS, "outer_folds": 5},
            "features_loaded": "data/incoming/aawf_fusion_p1/features/S/<18 conditions>__s{0,1,2}.npz (CLIP 512-d, DINOv2 768-d, views Vg/Vn, "
                               "types A/F; A1/V for K_train) and __meas.npz; data/incoming/aawf_fusion_p2/features_op/S/*__measop.npz",
            "training_rows": "per outer fold: outer-training S photos only (94-96 photos); level-0 heads: clean A/F rows (D3: clean A1/V); "
                             "level-1: inner OOF level-0 scores of those photos over the 10 K_train conditions. No outer-test photo, no C/X/E, "
                             "no reserved photo",
            "outputs": "data/f3_runs/t2/ (new directory): per-seed flat predictions, recs with numerical ROB05/ROB10 thresholds, level-1 OOF "
                       "vectors, fold-model pickles + JSON coefficients, T1/T2 report (V1-V4). Historical F2/F1 files are only read",
            "environment": "must match the pinned F2 environment (Python 3.13.18, numpy 2.4.6, scikit-learn 1.6.1, scipy 1.16.3); the laptop "
                           "venv does not (see environment report), so T2 should run in a pinned environment (e.g. Colab CPU) after approval",
            "estimated_runtime": "about 1.5-3 h CPU (the F2 S stage)"},
        "f3_experiment": {
            "purpose": "the F3 experiment proper (arms D, D_half, B_pool, D_pool, LOFO x4, LOGO x3); only after T2 passes",
            "is_part_of_F3_experiment": "Yes",
            "level0_fits_per_seed": {k: v["logreg_fits_per_seed"] for k, v in plan["summary"].items() if k != "seeds"},
            "features_loaded": "same S files as T2", "training_rows": "outer-training photos; D1/D2: clean + 9 degraded K_train conditions "
                               "(LOFO: minus one family; LOGO: two generators only); K_unk never in training",
            "outputs": "data/f3_runs/experiment/ (new), freeze before any C/X", "approval_file": "experiments/aawf_f3/approvals/f3_experiment.json"},
    }


def dryrun():
    import numpy as np
    t0 = time.time()
    from aawf_f3 import inputs as IN, rows as RW, t2 as T2
    rep = {"stage": "dryrun (no model fitting)", "config_sha256": K.config_sha256(), "config": K.config()}
    rep["environment"] = K.environment_report()
    rep["inputs"] = IN.verify_inputs()
    M = K.load_frozen()
    rep["frozen_code"] = {k: str(Path(m.__file__).relative_to(K.ROOT)) for k, m in M.items()}
    photos = IN.s_photos(); groups = [p["group"] for p in photos]
    rep["photos"] = {"n": len(photos), "by_generator": {g: sum(p["gen"] == g for p in photos) for g in K.TRAIN_GENS},
                     "splits": sorted({p["split"] for p in photos})}
    # fold map: F1 outer folds recomputed from photo ids == stored F2 per-row fold assignment, every seed
    fm = {}
    for s in K.SEEDS:
        z = np.load(K.guard_path(K.F2_DIR / "S" / f"flat_s{s}.npz"))
        stored = {int(p): int(f) for p, f in zip(z["pos"], z["fold"])}
        ours = {int(i): o for o, (_, te) in enumerate(M["F1"].folds(groups, 5, "outer")) for i in te}
        fm[s] = {"photos": len(ours), "identical_to_stored_F2": stored == ours}
    rep["fold_map"] = fm
    feats = {}
    for s in K.SEEDS:
        FEAT, MEAS, MEASOP = IN.load_s_inputs(s)
        d = IN.describe_inputs(FEAT, MEAS, MEASOP); d.pop("arrays")
        feats[s] = d
        del FEAT, MEAS, MEASOP
    rep["s_features"] = feats
    plan = RW.full_plan(photos)
    rep["fit_plan_summary"] = plan["summary"]
    rep["leakage_audit"] = {"total_checks": sum(v["checks"] for k, v in plan["summary"].items() if k != "seeds"),
                            "failed": {k: v["failed"] for k, v in plan["summary"].items() if k != "seeds" and v["failed"]},
                            "logo_heldout_generator_excluded": {g: p["heldout_generator_excluded_from_training"] for g, p in plan["logo"].items()}}
    tg = {}
    for s in K.SEEDS:
        t = T2.f2_targets(s)
        tg[s] = {"rows": int(len(t["flat"]["pos"])), "weights_per_fold": {o: v for o, v in t["weights"].items()},
                 "thr_ROB10_per_fold": t["thr_ROB10"], "metrics_keys": list(t["metrics"])}
    rep["t2_targets"] = tg
    iv = T2.stored_decision_intervals()
    w05 = [v["width"] for k, v in iv.items() if k.endswith("RF@0.05|ROB05")]
    rep["stored_decision_intervals"] = {"RF@0.05|ROB05_width": {"min": min(w05), "median": float(np.median(w05)), "max": max(w05)},
                                        "stored_tau10_inside_all": all(v.get("stored_inside", True) for v in iv.values()),
                                        "n": len(iv)}
    rep["guards"] = guard_selftests()
    rep["approval_request"] = approval_request(plan, photos)
    rep["runtime_s"] = round(time.time() - t0, 1)
    rep["ok"] = bool(rep["inputs"]["ok"] and all(v["identical_to_stored_F2"] for v in fm.values()) and not rep["leakage_audit"]["failed"]
                     and all(rep["leakage_audit"]["logo_heldout_generator_excluded"].values()) and rep["guards"]["all_pass"])
    _w(OUT / "dryrun_report.json", rep)
    _w(OUT / "fit_plan.json", {k: {kk: {x: y for x, y in vv.items() if x != "fits"} for kk, vv in v.items()} if k != "summary" else v
                               for k, v in plan.items()})
    print(json.dumps({k: rep[k] for k in ("config_sha256", "inputs", "fold_map", "fit_plan_summary", "leakage_audit", "stored_decision_intervals",
                                          "guards", "runtime_s", "ok")}, indent=1, default=str))
    return rep


def gated(stage):
    op = {"t2": "t2_reproduction", "experiment": "f3_experiment"}.get(stage)
    if op is None:
        raise SystemExit(f"stage {stage}: not available in this preparation delivery")
    K.require_fit_approval(op)            # raises FittingNotApproved
    raise SystemExit("approved stages are executed only after the user's separate go-ahead and a pinned environment check")


if __name__ == "__main__":
    st = sys.argv[1] if len(sys.argv) > 1 else "dryrun"
    if st == "dryrun":
        dryrun()
    elif st == "probe":
        from aawf_f3 import probe as PR
        PR.run()                          # raises FittingNotApproved without approvals/t1_env_probe.json
    elif st == "t2":
        from aawf_f3 import t2run as T2R
        T2R.run()                         # raises FittingNotApproved without a valid approvals/t2_reproduction.json (spec + t1_gate)
    elif st == "integration":
        from aawf_f3 import integration as INT
        INT.run()                         # Integration Option A (synthetic data); raises without approvals/f3_integration_check.json
    elif st == "experiment":
        from aawf_f3 import f3run as F3R
        F3R.run()                         # raises FittingNotApproved without a valid approvals/f3_experiment.json (spec, package, config)
    else:
        gated(st)
