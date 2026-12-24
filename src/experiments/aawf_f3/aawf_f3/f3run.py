"""AAWF-F3 experiment stage (design v5 §4-§8, amendment A1 rev. 2). P1 IMPLEMENTATION ONLY (approved 2026-11-30): not executed.

REQUIRES experiments/aawf_f3/approvals/f3_experiment.json naming this spec (spec_sha256), the package (package_sha256), the
configuration k-sky_t1, the output folder data/f3_runs/experiment and max_executions 1, written only after the user's separate approval
(prerequisite P7). No such record exists. P6 (2026-12-01): operation-specific validation and run-time context (C1), persistent one-time
consumption through the approval ledger (C2), output-folder binding (C3), guarded factories only (C4), no test hooks on the production
folder (C5), audited -I -B children and a protected-artefact snapshot (C6), explicit G6 family order (C7), T0(b) checker (aawf_f3.t0b).

Jobs (one fresh child process each, configuration k-sky_t1 = OpenBLAS SkylakeX, 1 thread, prepared env envs/f3_t2_py313):
  propensity                SD3 propensity (5 fits; seed-independent; decision D1)
  B, D, D_half, B_pool, D_pool   per seed: nested arm (5 outer folds) + final models on all 119 photos (decision D4);
                            job B also produces B-LOFO-<h> (level 1 refitted without h on arm B's level-0 outputs; no level-0 fit)
  D-LOFO-<h>                per seed: D trained / selected / calibrated / thresholded without family h
  D-LOGO-<g>, B-LOGO-<g>    per seed: generator outer split, salts aawf_f3|logo|<g>... (decisions D2, D3)
Stages: run (stdlib orchestrator, resumable) -> verify -> child <job> <seed> ... -> evaluate -> freeze.
Outputs: data/f3_runs/experiment/ only. C/X (validation, FLUX) are never opened by this stage.
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import subprocess
import sys
import time
import zipfile
from pathlib import Path

from aawf_f3 import core as K
from aawf_f3 import probe as PR         # stdlib-level helpers only

OPERATION = "f3_experiment"
OUT_REL = "data/f3_runs/experiment"
OUT = K.ROOT / "data" / "f3_runs" / "experiment"
P2_RECORD_PATH, P2_RECORD_SHA256 = "docs/AAWF_F3_P2_PREREGISTRATION_RECORD.md", "38530bd29ce8379cff92bf1051be450cc6c25c0819eeed4b1bf10829ff3cc5ab"
# permitted inputs (C1): the S-scope files listed by these review records (T0(a)), the frozen F2 package and the run-3 manifest archive
PERMITTED_INPUTS = {"F1_review_record": ("data/colab_runs/aawf_f1_review/review_record.json", "bd84e704c5c230e60d412832a7f9ea904f5c4ed9d3d407c6b4591af6a67c4705"),
                    "F2_review_record": ("data/colab_runs/aawf_f2_review/review_record.json", "e094099d437dcbc8e2f23ac83d1d6de6e97dd526f6aee85eeff29ce385dd8f9a"),
                    "F2_package": ("experiments/aawf_f2/dist/aawf_f2_package.zip", K.F2_PACKAGE_SHA256)}
DESIGN_V5_PATH, DESIGN_V5_SHA256 = "docs/AAWF_F3_DEGRADATION_AWARE_DESIGN.md", "d37a044b7634982879d8e4fd77192004b9f2f03cea3cf71bd76a431be50133ba"
AMENDMENT_A1_PATH, AMENDMENT_A1_SHA256 = "docs/AAWF_F3_DESIGN_V5_AMENDMENT_A1_v2.md", "c007c99dab127681933bc309527d8ab7c66127a87ba6eb96b1f8def9bdd4ea74"
T2_RESULT_PATH, T2_RESULT_SHA256 = "data/f3_runs/t2/T2_RESULT.json", "cbd5ca55105f3ddb09342d0e2b7e037beb9b81dc6652c59ac65618de8a5d6573"
T2_APPROVAL_PATH, T2_APPROVAL_SHA256 = "experiments/aawf_f3/approvals/t2_reproduction.json", "abf50412d1dbfaa37e59432a4588f8a954409bb86220ba2ae0c08241aae3b1fe"
T2_DIR = K.ROOT / "data" / "f3_runs" / "t2"
PACKAGE = K.ROOT / "experiments" / "aawf_f3" / "dist" / "aawf_f3_package.zip"
CONFIG = {"id": "k-sky_t1", "OPENBLAS_CORETYPE": "SkylakeX", "threads": 1}
SEEDS = list(K.SEEDS)
ARM_JOBS = list(K.ARMS)                                                    # B, D, D_half, B_pool, D_pool
LOFO_JOBS = [f"D-LOFO-{h}" for h in K.FAMILIES]
LOGO_JOBS = [f"{a}-LOGO-{g}" for g in K.TRAIN_GENS for a in ("D", "B")]
SEED_JOBS = ARM_JOBS + LOFO_JOBS + LOGO_JOBS
FITS_PER_OUTER_FOLD = 495                                                  # 4 inner folds x 3 heads x 33 + 3 outer heads x 33
FITS_FINAL = 99                                                            # 3 heads x (4 x 8 selection + 1 final)
EXPECTED_LEVEL0 = {**{j: 5 * FITS_PER_OUTER_FOLD + FITS_FINAL for j in ARM_JOBS}, **{j: 5 * FITS_PER_OUTER_FOLD for j in LOFO_JOBS},
                   **{j: FITS_PER_OUTER_FOLD for j in LOGO_JOBS}}
EXPECTED_PROPENSITY_FITS = 5
UNITS_OF_JOB = {**{j: [j] for j in SEED_JOBS}, "B": ["B"] + [f"B-LOFO-{h}" for h in K.FAMILIES]}
STAGING_ORDER = (["propensity"] + [f"{j}|{s}" for j in ("B", "D") for s in SEEDS] + [f"{j}|{s}" for j in ("D_half", "B_pool", "D_pool") for s in SEEDS]
                 + [f"{j}|{s}" for j in LOFO_JOBS for s in SEEDS] + [f"{j}|{s}" for j in LOGO_JOBS for s in SEEDS])
SALTS = {"primary_and_LOFO": {"outer": "outer (F1)", "inner": "inner|<o>", "inner_selection": "inner|<o>|sel<j>", "outer_head": "sel|<o>",
                              "level1_F1_refs": "l1|<o>", "level1_F2": "f2|<o>", "D-AVG": "f2|<o>"},
         "LOGO": {"inner": "aawf_f3|logo|<g>", "inner_selection": "aawf_f3|logo|<g>|sel<j>", "outer_head": "aawf_f3|logo|<g>|sel",
                  "level1_F1_refs": "aawf_f3|logo|<g>|l1 (not run: f1_refs=False)", "level1_F2": "aawf_f3|logo|<g>|f2", "D-AVG": "aawf_f3|logo|<g>|f2"},
         "final": {"head_selection": "sel|final", "level1_F2": "f2|final", "D-AVG": "f2|final"},
         "bootstrap": "numpy default_rng(0); replicate b = bincount(rng.integers(0, 119, 119)); one shared B x 119 matrix"}


def spec():
    return {"operation": OPERATION, "design": {"path": DESIGN_V5_PATH, "sha256": DESIGN_V5_SHA256},
            "amendment_A1": {"revision": 2, "path": AMENDMENT_A1_PATH, "sha256": AMENDMENT_A1_SHA256},
            "t2_result": {"path": T2_RESULT_PATH, "sha256": T2_RESULT_SHA256, "required_final": "PASS (reproduced at decision level; numerical exactness not established)"},
            "t2_approval": {"path": T2_APPROVAL_PATH, "sha256": T2_APPROVAL_SHA256},
            "config_sha256": K.config_sha256(), "criteria": K.CRITERIA, "configuration": CONFIG, "seeds": SEEDS, "bootstrap_B": K.B_BOOT,
            "interpreter": "envs/f3_t2_py313/Scripts/python.exe", "lock_versions": PR.LOCK_VERSIONS,
            "jobs": {"seed_jobs": SEED_JOBS, "units_of_job": UNITS_OF_JOB, "seed_independent": ["propensity"]},
            "expected_level0_fits_per_job_and_seed": EXPECTED_LEVEL0, "expected_propensity_fits": EXPECTED_PROPENSITY_FITS,
            "expected_level0_fits_per_seed": sum(EXPECTED_LEVEL0.values()), "expected_level0_fits_total": sum(EXPECTED_LEVEL0.values()) * len(SEEDS),
            "salts": SALTS,
            "decisions_2026_11_30": {
                "D1": "SD3 propensity: 17 clean measurements, StandardScaler + LogisticRegression(C=1, max_iter=2000), out-of-fold over the F1 outer photo folds",
                "D2": "LOGO salts as listed under 'salts'", "D3": "B-LOGO comparator fitted (own level-0 fits)",
                "D4": "final models on all 119 photos for B, D, D_half, B_pool, D_pool (F2 fit_final convention), hashed into the freeze",
                "D5": "G10 Platt fitted in the experiment process on level-1 cross-fitted OOF RF@0.05 scores (K_train), parameters recorded",
                "D6": "G8 = F2 single-detector methods R1 (CLIP) / R2 (DINOv2), each at its own cross-fitted ROB05",
                "D7": "T0(b) test-candidate id check deferred to P6; the reserved id list is not read",
                "D8": "missing required conditions -> NOT EVALUABLE (unit or criterion); never skipped, never a success",
                "D9": "B-vs-T2 comparison: superseded by P2-D7 (2026-12-01) -> technical gate T2c (P3)"},
            "p2_record": {"path": "docs/AAWF_F3_P2_PREREGISTRATION_RECORD.md", "sha256": "38530bd29ce8379cff92bf1051be450cc6c25c0819eeed4b1bf10829ff3cc5ab"},
            "t2c_gate": {"decision": "P2-D7", "rule": "identical recipes; identical decisions on REFERENCE_KEYS; max |score difference| <= 1e-9 (exact) on the "
                                                   "scores of RF@0.05 and RF; any mismatch, missing input or changed T2 file -> NOT EVALUABLE",
                         "tolerance": T2C_TOLERANCE, "reference_keys": T2C_REFERENCE_KEYS, "t2_output_sha256": T2_OUTPUT_SHA256,
                         "output": "t2c_consistency.json; gate T2c in status.json / S_results.json / freeze.json"},
            "execution_environment": {"decision": "P2-D10 (confirmed in P3)", "interpreter": "envs/f3_t2_py313/Scripts/python.exe",
                                      "lock_file": "experiments/aawf_f3/env/requirements_t2_win_cp313.lock", "configuration": "k-sky_t1"},
            "corrections_2026_12_01": {
                "source": "reports/AAWF_F3_P1_DECISION_REVIEW.md (approved 2026-12-01)",
                "decision_arithmetic": "exact rationals (aawf_f3.exact): design decimal thresholds exact; counts, AUC (U with 1/2 ties), means, "
                                       "numpy-linear percentile CI bounds, p = (1 + #{delta* <= 0})/(B + 1), Holm and Holm-adjusted p exact; "
                                       "<= and >= pass at equality, < and > fail at equality; no tolerance",
                "thresholds_decimal": "aawf_f3.exact.THRESHOLDS (verbatim core.CRITERIA values)",
                "holm_wording": "§6.6 'Holm p' = Holm-adjusted p; raw one-sided p reported separately",
                "G6": "registered mean-over-seeds rule and >= tie behaviour unchanged; descriptive flags NO DETECTION IN FAMILY (both arms), "
                      "SEED-INCONSISTENT; reporting format of the decision review §3",
                "gate_status": "NOT EVALUABLE / PROVISIONAL / FINAL (verdict.status_record); T0(b) must PASS before execution; pending never "
                               "treated as passed; T4 + T5(C/X) pending -> PROVISIONAL only, no verdict"},
            "staging_order": STAGING_ORDER, "stop_rule": "stop at the first job whose status is not DONE; no automatic retry or overwrite (P5 may refine)",
            "outputs": "data/f3_runs/experiment/ only", "label_rule": "every result carries verdict.comparator_label(T2 final)",
            "p6_2026_12_01": {
                "source": "user approval of C1-C7 and P6 (2026-12-01); reports/AAWF_F3_P6_COMPLETION_REPORT.md",
                "approval_record_fields": ["operation", "approved_by", "date", "scope", "spec_sha256", "package_sha256", "configuration",
                                           "output_folder", "max_executions"],
                "output_folder": OUT_REL, "max_executions": 1,
                "permitted_inputs": {k: {"path": a, "sha256": h} for k, (a, h) in PERMITTED_INPUTS.items()},
                "C1": "core.require_fit_approval dispatches to this module's validate_approval; every real factory and S feature loading also "
                      "require the run-time context (ledger entry RUNNING with this binding + orchestrator lock held by another process)",
                "C2": "used records refused by sha256 (core.CONSUMED_APPROVALS); this approval consumed through the persistent ledger "
                      "data/f3_runs/_approval_ledger/ (atomic O_EXCL creation; RUNNING -> STOPPED | COMPLETED; STOPPED/COMPLETED = consumed)",
                "C3": "stages accept only data/f3_runs/experiment/; an existing folder without a ledger entry is refused; a resume must match "
                      "folder, spec and package; one execution",
                "C4": "pipeline.run_arm removed; level-0 / pipeline / propensity entry points refuse unguarded factories",
                "C5": "evaluate_dir / write_job / freeze_dir on the production folder: test-only arguments refused, gates recomputed, active "
                      "execution required; finalize refused on the production folder (separate C/X stage)",
                "C6": "children: python -I -B, file-access audit (aawf_f3.safety.F3Audit) installed first, termination on the first refused "
                      "access; protected-artefact snapshot before the first child of every session and before evaluation (difference -> stop)",
                "C7": "meta.json carries family_order (core.FAMILIES order); replay uses it",
                "T0b": "aawf_f3.t0b: B1-B6 structural checks on the real inputs + B7 = the registered id-list comparison (design v5 §3), "
                       "performed ONLY by an authorised data custodian (option C, user decision 2026-12-01; pinned script "
                       "custodian/b7_custodian_check.py; approved record experiments/aawf_f3/t0b_b7/b7_verification_record.json with aggregates "
                       "only, bound to the experiment-id hash); no record -> PENDING; PASS only with B1-B6 PASS and a valid PASS record",
                "stop_and_resume": "controlled stop (verification failure, stop rule, snapshot difference, orchestrator error, evaluate or freeze "
                                   "failure) -> ledger STOPPED (approval consumed); uncontrolled interruption -> ledger RUNNING, resume of the "
                                   "same execution under the P5 resume rule; freeze -> COMPLETED"}}


def spec_bytes():
    return json.dumps(spec(), sort_keys=True, indent=1).encode()


def spec_sha256():
    return hashlib.sha256(spec_bytes()).hexdigest()


def _w(p, obj):
    PR._w(p, obj)


def _sha(p):
    return K.sha_file(p)


# ------------------------------------------------------------------------------------------------ approval
def package_matches_tree(package=PACKAGE):
    """Every module packaged in dist/aawf_f3_package.zip equals the working-tree file (F3_PACKAGE_INFO hashes)."""
    with zipfile.ZipFile(package) as z:
        info = json.loads(z.read("F3_PACKAGE_INFO.json"))
    pkg_root = K.ROOT / "experiments" / "aawf_f3"
    bad = [rel for rel, h in info["files"].items() if not rel.startswith("frozen/") and (not (pkg_root / rel).is_file() or _sha(pkg_root / rel) != h)]
    return {"ok": not bad, "mismatches": bad}


def validate_approval(rec):
    """F3 validator (C1): operation, spec, configuration, package (= working tree), output folder (C3), execution limit, permitted inputs,
    design / A1 / T2 result / T2 approval hashes, T2 final PASS, T0(b) PASS. Consumption is checked by core.require_fit_approval."""
    if rec.get("operation") != OPERATION:
        raise K.FittingNotApproved(f"approval operation must be {OPERATION!r}")
    if rec.get("output_folder") != OUT_REL:
        raise K.FittingNotApproved(f"approval output_folder must be {OUT_REL!r} (got {rec.get('output_folder')!r})")
    if rec.get("max_executions") != 1 or isinstance(rec.get("max_executions"), bool):
        raise K.FittingNotApproved("approval max_executions must be 1")
    if rec.get("spec_sha256") != spec_sha256():
        raise K.FittingNotApproved(f"approval spec_sha256 {rec.get('spec_sha256')} != {spec_sha256()}")
    if rec.get("configuration") != CONFIG["id"]:
        raise K.FittingNotApproved(f"approval configuration must be {CONFIG['id']!r}")
    if not PACKAGE.is_file() or rec.get("package_sha256") != _sha(PACKAGE):
        raise K.FittingNotApproved("approval package_sha256 does not match dist/aawf_f3_package.zip")
    if not package_matches_tree()["ok"]:
        raise K.FittingNotApproved("working tree differs from the approved package")
    for path, h, what in ((DESIGN_V5_PATH, DESIGN_V5_SHA256, "design v5"), (AMENDMENT_A1_PATH, AMENDMENT_A1_SHA256, "amendment A1 rev. 2"),
                          (T2_RESULT_PATH, T2_RESULT_SHA256, "T2 result"), (T2_APPROVAL_PATH, T2_APPROVAL_SHA256, "T2 approval record"),
                          (P2_RECORD_PATH, P2_RECORD_SHA256, "P2 record"),
                          *((a, h2, f"permitted input {k}") for k, (a, h2) in PERMITTED_INPUTS.items())):
        p = K.ROOT / path
        if not p.is_file() or _sha(p) != h:
            raise K.FittingNotApproved(f"{what} ({path}) missing or changed")
    t2 = json.loads((K.ROOT / T2_RESULT_PATH).read_text(encoding="utf-8"))
    if t2["overall"]["final"] != spec()["t2_result"]["required_final"]:
        raise K.FittingNotApproved(f"T2 final status {t2['overall']['final']!r} does not permit F3")
    require_t0b_pass()                                      # T0(b) is a hard precondition for execution (decision review 2026-12-01 §4)
    return rec


def t0b_status():
    """T0(b) (test-candidate ids absent / refused; design v5 §6.1): the P6 checker aawf_f3.t0b. PENDING while its check B7 (the registered
    id-list comparison, which needs the restricted test-split list) is undecided; PENDING is never treated as passed."""
    from aawf_f3 import t0b as T0B
    st, why, _ = T0B.status()
    return st, why


def require_t0b_pass():
    st, why = t0b_status()
    if st != "PASS":
        raise K.FittingNotApproved(f"T0(b) must PASS before F3 execution (status {st}: {why})")


def require_f3_approval():
    return validate_approval(K.require_fit_approval(OPERATION))


# ------------------------------------------------------------------------------------------------ execution context (P6: C1-C3, C5, C6)
def execution_binding():
    return {"output_folder": OUT_REL, "spec_sha256": spec_sha256(), "package_sha256": _sha(PACKAGE)}


def require_execution_context(rec=None):
    """An ACTIVE orchestrated execution of THIS approval: the ledger entry of the current record is RUNNING with the current binding
    (folder, spec, package) and the orchestrator lock is held by another process. Required by every real factory (core.FitGuard,
    shortcut.propensity_factory_real), real S feature loading, the children and every writer on the production folder."""
    from aawf_f3 import safety as SF
    rsha = K.approval_record_sha256(OPERATION)
    if rsha is None:
        raise K.FittingNotApproved("no F3 approval record")
    e = SF.ledger_read(OPERATION, rsha)
    if e is None or e["state"] != "RUNNING":
        raise K.FittingNotApproved(f"no active orchestrated F3 execution (ledger {None if e is None else e['state']}); direct calls are refused")
    diff = {k: (e.get(k), v) for k, v in execution_binding().items() if e.get(k) != v}
    if diff:
        raise K.FittingNotApproved(f"active execution bound to a different folder / spec / package: {diff}")
    if not SF.lock_held_elsewhere(OPERATION):
        raise K.FittingNotApproved("the F3 orchestrator is not running (lock not held); direct calls are refused")
    return e


def is_production(out):
    return Path(out).resolve() == OUT.resolve()


def _require_production_out(out):
    """C3: the F3 stages accept ONLY the approved output folder (None = the approved folder)."""
    if out is None:
        return OUT
    if not is_production(out):
        raise K.FittingNotApproved(f"F3 stages write only to {OUT_REL}; refused output folder {out}")
    return OUT


def _guard_production_write(out):
    """C5: any write to the production folder needs the approval AND an active orchestrated execution."""
    if is_production(out):
        require_f3_approval()
        require_execution_context()


_AUDIT = None


def _install_audit(out, stage, record_path):
    """C6: installed by main() at the very start of an F3 child process, before anything else is read or imported."""
    global _AUDIT
    from aawf_f3 import safety as SF
    _AUDIT = SF.F3Audit(out, record_path, stage).install()
    return _AUDIT


def _require_audit():
    if _AUDIT is None:
        raise K.FittingNotApproved("F3 stage code runs only in an audited child process (aawf_f3.safety.F3Audit)")


def comparator_label_from_t2():
    from aawf_f3 import verdict as VD
    p = K.ROOT / T2_RESULT_PATH
    if _sha(p) != T2_RESULT_SHA256:
        raise RuntimeError("T2_RESULT.json changed")
    return VD.comparator_label(json.loads(p.read_text(encoding="utf-8"))["overall"]["final"])


def read_spec_file(out=OUT):
    b = (Path(out) / "f3_spec.json").read_bytes()
    if hashlib.sha256(b).hexdigest() != spec_sha256() or (Path(out) / "f3_spec.sha256").read_text().strip() != spec_sha256():
        raise RuntimeError("f3_spec.json differs from the approved specification")
    return json.loads(b)


# ------------------------------------------------------------------------------------------------ jobs (pure; fits only via factory)
def execute_job(M, factory, job, FEAT, MEAS, MEASOP, photos, log=lambda *a: None):
    """Run one seed job. -> {"units": {variant: {"rows", "recs", "Z_out", "capture"}}, "final": final models or None}."""
    from aawf_f3 import pipeline as P3, rows as RW
    groups = [p["group"] for p in photos]
    units, final = {}, None
    if job in K.ARMS:
        cap = {}
        rows, recs, Z = P3.run_seed_f3(M, factory, FEAT, MEAS, MEASOP, groups, job, log=log, extra=True, capture=cap)
        units[job] = {"rows": rows, "recs": recs, "Z_out": Z, "capture": cap}
        if job == "B":
            for h in K.FAMILIES:
                c2 = {}
                r2, rc2, Z2 = P3.run_seed_f3(M, factory, FEAT, MEAS, MEASOP, groups, "B", log=log, exclude_family=h, level0_from=cap,
                                            f1_refs=False, extra=True, capture=c2)
                units[f"B-LOFO-{h}"] = {"rows": r2, "recs": rc2, "Z_out": Z2, "capture": c2}
        final = P3.fit_final_arm(M, factory, FEAT, MEAS, MEASOP, groups, job, Z)
    elif job in LOFO_JOBS:
        h = job.split("-LOFO-")[1]; cap = {}
        rows, recs, Z = P3.run_seed_f3(M, factory, FEAT, MEAS, MEASOP, groups, "D", log=log, exclude_family=h, f1_refs=False, extra=True, capture=cap)
        units[job] = {"rows": rows, "recs": recs, "Z_out": Z, "capture": cap}
    elif job in LOGO_JOBS:
        arm, g = job.split("-LOGO-"); cap = {}
        (tr, te), = RW.logo_outer(photos, g)
        gen_idx = [i for i, p in enumerate(photos) if p["gen"] == g]
        rows, recs, Z = P3.run_seed_f3(M, factory, FEAT, MEAS, MEASOP, groups, arm, log=log, outer=[(tr, te)], salts=P3.logo_salts(g),
                                       f1_refs=False, extra=True, capture=cap, forbid_photos=gen_idx)
        units[job] = {"rows": rows, "recs": recs, "Z_out": Z, "capture": cap}
    else:
        raise ValueError(f"unknown job {job}")
    return {"units": units, "final": final}


def write_job(out, job, seed, result, M):
    """Atomic unit files under out/units/<variant>/s<seed>/ and final models under out/models/. -> {relative path: sha256}."""
    import numpy as np
    from aawf_f3 import export as EX, t2run as T2R
    _guard_production_write(out)                            # C5
    out = Path(out); files = {}
    for variant, u in result["units"].items():
        d = out / "units" / variant / f"s{seed}"; d.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(d / "flat.npz", **T2R.keyed_flat(M["PL"].flatten(u["rows"])))
        np.savez_compressed(d / "zout.npz", **{f"{dd}|{c}|{t}": v for dd in u["Z_out"] for (c, t), v in u["Z_out"][dd].items()})
        _w(d / "recs.json", u["recs"])
        heads = {str(o): {"recipes": {dd: {"view": c["dets"][dd]["view"], "C": c["dets"][dd]["C"]} for dd in c["dets"]},
                          "heads": {dd: EX.model_json(c["dets"][dd]["model"]) for dd in c["dets"]},
                          "level1": {k: EX.model_json(c["level1"].get(k)) for k in ("cal", "params", "thr", "est_variant", "names")},
                          "davg": None if c["davg"] is None else {"cal": EX.model_json(c["davg"]["cal"]), "w": c["davg"]["w"].tolist(),
                                                                   "tau05": float(c["davg"]["tau05"]), "tau10": float(c["davg"]["tau10"])}}
                 for o, c in u["capture"].items()}
        _w(d / "heads.json", heads)
        for n in ("flat.npz", "zout.npz", "recs.json", "heads.json"):
            files[(d / n).relative_to(out).as_posix()] = _sha(d / n)
    if result["final"] is not None:
        md = out / "models"; md.mkdir(parents=True, exist_ok=True)
        pk = md / f"final_{job}_s{seed}.pkl"
        with open(str(pk) + ".tmp", "wb") as f:
            pickle.dump(result["final"], f, protocol=4)
        os.replace(str(pk) + ".tmp", pk)
        _w(md / f"final_{job}_s{seed}.json", EX.model_json(result["final"]))
        for p in (pk, md / f"final_{job}_s{seed}.json"):
            files[p.relative_to(out).as_posix()] = _sha(p)
    return files


def load_units(out, seeds=None):
    import numpy as np
    out = Path(out); units = {}
    for vd in sorted((out / "units").iterdir()):
        for s in seeds or SEEDS:
            d = vd / f"s{s}"
            if not d.is_dir():
                continue
            units.setdefault(vd.name, {})[s] = {"flat": dict(np.load(d / "flat.npz", allow_pickle=False)),
                                                "zout": dict(np.load(d / "zout.npz", allow_pickle=False)),
                                                "recs": json.loads((d / "recs.json").read_text(encoding="utf-8"))}
    return units


def job_record_ok(out, name):
    """A finished job is accepted on resume only if its record says DONE and every listed file still has its hash."""
    p = Path(out) / "jobs" / f"{name}.json"
    if not p.exists():
        return None
    r = json.loads(p.read_text(encoding="utf-8"))
    ok = r.get("status") == "DONE" and all((Path(out) / rel).is_file() and _sha(Path(out) / rel) == h for rel, h in r.get("files", {}).items())
    return bool(ok)


# ------------------------------------------------------------------------------------------------ D9: non-gating B-vs-T2 comparison
# ------------------------------------------------------------------------------------------------ T2c: comparator consistency gate (P2-D7; P3)
# Pre-registered (docs/AAWF_F3_P2_PREREGISTRATION_RECORD.md, P2-D7): F3's arm B must match the T2 outputs with
#   (1) identical comparator recipes (every outer and inner recipe, every fold, every seed),
#   (2) identical decisions on the three registered reference keys (core.REFERENCE_KEYS),
#   (3) maximum score difference <= 1e-9 (the registered T2 / A1 tolerance, t2run.FALLBACK_TOL) on the fused scores of the
#       reference methods (RF@0.05, RF; the same score scope as the T2 check), compared EXACTLY against the decimal 1e-9.
# Any mismatch, missing input or changed T2 file -> FAIL -> NOT EVALUABLE. Nothing is relaxed or inferred.
T2C_TOLERANCE = "1e-9"
T2C_REFERENCE_KEYS = list(K.REFERENCE_KEYS)                         # ["RF@0.05|ROB05", "RF|ROB05", "RF|ROB10"]
T2_OUTPUT_SHA256 = {                                                # T2 outputs as produced on 2026-11-30 (unchanged since; protected)
    "flat_new_s0.npz": "d97112b004b422782c62a23bfb5c7f242ea40cb677a53398bab218971b09a9a8",
    "flat_new_s1.npz": "16673073fd348741c20606311e433b889e838500ffbc5b757f5e56b8e681129e",
    "flat_new_s2.npz": "e0b7246e2bc73f3d75651d5da069e072736d79a50187f30ec31f7136175aa4be",
    "recs_new_s0.json": "dbde43e088f144583edb6e688628f5718f7258dc8ea6bd9da887a89a7218bbfb",
    "recs_new_s1.json": "e6c916e7768cd76cb579d3ba4c961a7d77df0f3cf02943cae20645554553d4de",
    "recs_new_s2.json": "0c640d0a44cb2d967d91556fccd110db89451cce488283bb68d7a6208d1ace6e",
    "zout_new_s0.npz": "878989220bfa1dca69f30f9ba8067f048c5197e966add9b0846715f02e98047c",
    "zout_new_s1.npz": "94d400ac030900b25783a4b99fd0c01c44ed655cb90bd48355a7b6babcceecdf",
    "zout_new_s2.npz": "c5c1067ee451fadd3436cd537acef50efe40858525aedb519060542c0f0c8154"}


def _exact_max_abs_diff(a, b):
    """Exact max |a - b| over two float arrays (each float at its exact binary value)."""
    from fractions import Fraction
    import numpy as np
    a, b = np.asarray(a, float), np.asarray(b, float)
    return max((abs(Fraction(float(x)) - Fraction(float(y))) for x, y in zip(a, b)), default=Fraction(0))


def t2c_within(dmax):
    """Exact comparison of a score difference with the registered tolerance: |d| <= 1e-9 (decimal), equality passes."""
    from fractions import Fraction
    return Fraction(dmax) <= Fraction(T2C_TOLERANCE)


def t2c_gate(units, t2_dir=T2_DIR, seeds=None, expected_hashes=T2_OUTPUT_SHA256):
    """The T2c gate. -> {"status": "PASS" | "FAIL", "per_seed": evidence, "failures": [...], ...}. expected_hashes=None skips the T2-file
    hash check and is used ONLY by fit-free tests with synthetic T2-format files (recorded in the result)."""
    from fractions import Fraction
    import numpy as np
    score_methods = sorted({k.split("|")[0] for k in T2C_REFERENCE_KEYS})
    dec_keys = [f"dec|{k}" for k in T2C_REFERENCE_KEYS]
    res = {"gate": "T2c", "rule": "P2-D7: identical recipes; identical decisions on " + ", ".join(T2C_REFERENCE_KEYS)
           + f"; max |score difference| <= {T2C_TOLERANCE} (exact) on scores of " + ", ".join(score_methods),
           "tolerance": T2C_TOLERANCE, "reference_keys": T2C_REFERENCE_KEYS, "t2_dir": str(t2_dir) if t2_dir else None,
           "t2_hash_check": "skipped (test only)" if expected_hashes is None else "performed", "per_seed": {}, "failures": []}
    fail = res["failures"]
    if t2_dir is None or not Path(t2_dir).is_dir():
        fail.append("T2 output folder missing")
    elif expected_hashes is not None:
        bad = [n for n, h in expected_hashes.items() if not (Path(t2_dir) / n).is_file() or _sha(Path(t2_dir) / n) != h]
        if bad:
            fail.append(f"T2 output files missing or changed: {bad}")
    if fail:
        res["status"] = "FAIL"; return res
    for s in seeds or SEEDS:
        ev = {}; res["per_seed"][str(s)] = ev
        if "B" not in units or s not in units["B"]:
            fail.append(f"seed {s}: F3 arm-B unit missing"); continue
        u = units["B"][s]; f = u["flat"]
        try:
            tf = dict(np.load(Path(t2_dir) / f"flat_new_s{s}.npz", allow_pickle=False))
            tr = json.loads((Path(t2_dir) / f"recs_new_s{s}.json").read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            fail.append(f"seed {s}: T2 outputs unreadable ({e})"); continue
        # (1) recipes
        n_rec, mism = 0, []
        if len(u["recs"]) != len(tr):
            mism.append(f"fold count {len(u['recs'])} vs {len(tr)}")
        for a, b in zip(u["recs"], tr):
            o = a.get("fold")
            for d in sorted(set(a["recipes_outer"]) | set(b["recipes_outer"])):
                n_rec += 1
                if a["recipes_outer"].get(d) != b["recipes_outer"].get(d):
                    mism.append(f"fold {o} outer {d}")
            if len(a["recipes_inner"]) != len(b["recipes_inner"]):
                mism.append(f"fold {o} inner count")
            for x, y in zip(a["recipes_inner"], b["recipes_inner"]):
                n_rec += 1
                if x != y:
                    mism.append(f"fold {o} inner {x.get('fold')}|{x.get('det')}")
        ev["recipes_compared"] = n_rec; ev["recipe_mismatches"] = mism[:20]; ev["recipes_identical"] = not mism
        if mism:
            fail.append(f"seed {s}: {len(mism)} recipe mismatch(es)")
        # row identity is a precondition for row-wise comparisons
        rows_same = all(k in f and k in tf and np.array_equal(np.asarray(f[k]), np.asarray(tf[k])) for k in ("pos", "cond", "y", "fold"))
        ev["row_order_identical"] = bool(rows_same)
        if not rows_same:
            fail.append(f"seed {s}: row order / identity differs from T2"); continue
        # (2) decisions
        ev["decision_mismatches"] = {}
        for k in dec_keys:
            if k not in f or k not in tf:
                ev["decision_mismatches"][k] = "missing"; fail.append(f"seed {s}: {k} missing"); continue
            nm = int(np.sum(np.asarray(f[k]).astype(bool) != np.asarray(tf[k]).astype(bool)))
            ev["decision_mismatches"][k] = nm
            if nm:
                fail.append(f"seed {s}: {nm} decision mismatch(es) in {k}")
        # (3) scores
        ev["max_abs_score_diff"] = {}
        for m in score_methods:
            k = f"scores|{m}"
            if k not in f or k not in tf:
                fail.append(f"seed {s}: {k} missing"); continue
            a, b = np.asarray(f[k], float), np.asarray(tf[k], float)
            if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
                fail.append(f"seed {s}: non-finite {k}"); continue
            dmax = _exact_max_abs_diff(a, b)
            ok = t2c_within(dmax)
            ev["max_abs_score_diff"][m] = {"float": float(dmax), "exact": f"{dmax.numerator}/{dmax.denominator}", "within": bool(ok)}
            if not ok:
                fail.append(f"seed {s}: max |score difference| of {m} = {float(dmax)!r} > {T2C_TOLERANCE}")
        # descriptive evidence (not part of the gate rule)
        ev["weights_identical"] = all(a.get("weights") == b.get("weights") for a, b in zip(u["recs"], tr))
        ev["tau_max_abs_diff"] = float(max((abs(a["thr"][m][q] - b["thr"][m][q]) for a, b in zip(u["recs"], tr) for m in score_methods
                                            for q in ("ROB05", "ROB10")), default=0.0))
    res["status"] = "PASS" if not fail else "FAIL"
    return res


# ------------------------------------------------------------------------------------------------ evaluation and freeze (fit-free)
def evaluate_dir(out, photos, label, M, B=K.B_BOOT, seeds=None, t0_ok=True, job_ok=True, spec_sha=None, t2_dir=T2_DIR, t0b=None,
                 t2_hashes=T2_OUTPUT_SHA256):
    """T3, evaluation, exports, replay (T5 for S) and the gate STATUS (decision review 2026-12-01 §4). Writes S_results.json,
    status.json and per_image/. Never writes a final verdict: with T4 / T5(C/X) pending the best possible status is PROVISIONAL.
    t0b: T0(b) status override for fit-free tests only (default: t0b_status(), PENDING until P6).
    t2_dir / t2_hashes: T2 outputs for the T2c gate (P2-D7); t2_hashes=None is used only by fit-free tests with synthetic T2-format files."""
    import numpy as np
    from aawf_f3 import evaluate as EV, export as EX, freeze as FZ, replay as RP, verdict as VD
    if is_production(out):                                   # C5 (P6): no test-only argument can change the production evaluation
        bad = [k for k, ok in (("t0b", t0b is None), ("t2_dir", t2_dir is not None and Path(t2_dir).resolve() == T2_DIR.resolve()),
                               ("t2_hashes", t2_hashes == T2_OUTPUT_SHA256), ("B", B == K.B_BOOT), ("seeds", seeds is None or list(seeds) == SEEDS),
                               ("spec_sha", spec_sha == spec_sha256())) if not ok]
        if bad:
            raise K.FittingNotApproved(f"test-only or overriding arguments refused on the production folder: {bad}")
        _guard_production_write(out)
        iv = json.loads((Path(out) / "inputs_verification.json").read_text(encoding="utf-8"))
        names = ["propensity"] + [f"{j}_s{s_}" for j in SEED_JOBS for s_ in SEEDS]
        t0_real, job_real = bool(iv["ok"]), all(job_record_ok(out, n) for n in names)
        if (t0_ok, job_ok) != (t0_real, job_real):
            raise K.FittingNotApproved(f"t0_ok / job_ok must equal the recomputed values ({t0_real}, {job_real}) on the production folder")
        if label != comparator_label_from_t2():
            raise K.FittingNotApproved("comparator label must be derived from T2_RESULT.json on the production folder")
    out = Path(out); seeds = seeds or SEEDS
    t0b = t0b or t0b_status()[0]
    units = load_units(out, seeds)
    pz = dict(np.load(out / "propensity" / "propensity.npz", allow_pickle=False))
    meas = {"A": pz["meas_A"], "F": pz["meas_F"]}; prop = {"eA": pz["eA"], "eF": pz["eF"]}
    t3 = FZ.completeness(units, photos, M, seeds)
    pf = lambda ok: "PASS" if ok else "FAIL"
    try:
        t2c = t2c_gate(units, t2_dir, seeds, t2_hashes)
    except Exception as e:  # noqa: BLE001  (any error in the consistency check fails the gate; nothing is inferred)
        t2c = {"gate": "T2c", "status": "FAIL", "failures": [f"{type(e).__name__}: {e}"]}
    _w(out / "t2c_consistency.json", t2c)
    gates = {"T0a": pf(t0_ok), "T0b": t0b, "T0c": pf(t3["pass"]), "T0d": "PASS", "T1_T2": "PASS", "T2c": t2c["status"], "T3": pf(t3["pass"]),
             "JOBS": pf(job_ok), "T5_S": "PENDING", "T4": "PENDING", "T5_CX": "PENDING"}
    detail = {"T0b": t0b_status()[1] if t0b != "PASS" else "passed (P6 mechanism)", "T0c": "condition-set checks of T3 and the code guards",
              "T0d": "no C/X access path before a verified freeze (core.guard_path, freeze.assert_cx_allowed)", "T1_T2": label, "T3": t3,
              "T2c": {k: t2c.get(k) for k in ("status", "rule", "tolerance", "failures", "t2_hash_check")},
              "T4": "set by the freeze stage", "T5_CX": "post-freeze C/X stage (separate approval; not part of P1)"}
    res = None
    if all(gates[k] == "PASS" for k in ("T0a", "T0b", "T0c", "T0d", "T1_T2", "T2c", "T3", "JOBS")):
        try:
            res = EV.evaluate(units, meas, prop, label, B=B, seeds=seeds)
        except Exception as e:  # noqa: BLE001  (a primary MissingCondition makes the result NOT EVALUABLE)
            res, detail["evaluation_error"] = None, f"{type(e).__name__}: {e}"
            gates["T3"] = "FAIL"
    if res is not None:
        S = dict(res); S["gates"] = gates; S["gate_detail"] = detail
        _w(out / "S_results.json", S)
        EX.export_all(units, photos, meas, prop, label, out, spec_sha or "unspecified", seeds, B)
        rp = RP.compare(out)
        gates["T5_S"] = pf(rp["ok"]); detail["replay"] = rp
        (out / "G6_REPORT.md").write_text(res["g6_report"] + "\n", encoding="utf-8")
    st = VD.status_record(gates, res["provisional_outcome"] if res is not None else None, label)
    if st["verdict_status"] != "PROVISIONAL" and res is not None:
        # a failed or pending mandatory gate must not leave a scientific outcome category in any output (decision review §4)
        S = {k: v for k, v in res.items() if k not in ("provisional_outcome", "wording")}
        S.update({"gates": gates, "gate_detail": detail, "verdict_status": st["verdict_status"]})
        _w(out / "S_results.json", S)
    elif res is not None:
        S = json.loads((out / "S_results.json").read_text(encoding="utf-8"))
    if res is None:
        _w(out / "S_results.json", {"label": label, "gates": gates, "gate_detail": detail, "verdict_status": st["verdict_status"]})
    st["S_results_sha256"] = _sha(out / "S_results.json"); st["gate_detail"] = {k: v for k, v in detail.items() if k != "T3"}
    _w(out / "status.json", st)
    return {"status": st, "gates": gates, "detail": detail, "result": res}


def freeze_dir(out, extra):
    """T4: write-once freeze of the S results and the (PROVISIONAL or NOT EVALUABLE) status. A FINAL verdict cannot exist yet."""
    from aawf_f3 import freeze as FZ
    if is_production(out):                                   # C5
        _guard_production_write(out)
        if extra.get("spec_sha256") != spec_sha256() or extra.get("package_sha256") != _sha(PACKAGE):
            raise K.FittingNotApproved("freeze of the production folder must name the current spec and package")
    out = Path(out)
    st = json.loads((out / "status.json").read_text(encoding="utf-8"))
    if st["verdict_status"] not in ("PROVISIONAL", "NOT EVALUABLE"):
        raise RuntimeError(f"unexpected status before the freeze: {st['verdict_status']}")
    content = {"spec_sha256": extra.get("spec_sha256"), "config_sha256": K.config_sha256(), "package_sha256": extra.get("package_sha256"),
               "approval": extra.get("approval"), "design_v5_sha256": DESIGN_V5_SHA256, "amendment_A1_sha256": AMENDMENT_A1_SHA256,
               "t2_result_sha256": T2_RESULT_SHA256, "comparator_label": st["comparator_label"], "verdict_status": st["verdict_status"],
               "provisional_outcome": st.get("provisional_outcome"), "gates_at_freeze": st["gates"], "T4": "PASS when this freeze verifies",
               "S_results_sha256": _sha(out / "S_results.json"), "status_sha256": _sha(out / "status.json"),
               "note": "written BEFORE any validation (C) or FLUX (X) data were loaded; never retuned afterwards. Not a final verdict.",
               "locked_utc": extra.get("locked_utc")}
    h = FZ.write_freeze(out, content)
    FZ.require_freeze(out)
    return h


def finalize(out, t5cx):
    """After the (separately approved) C/X stage: T4 = freeze verifies; T5(C/X) = 'PASS' | 'FAIL' | 'PENDING'. Writes
    final_status.json (and verdict.json only if FINAL). Frozen files are never modified. Not called by any P1 stage."""
    from aawf_f3 import freeze as FZ, verdict as VD
    if is_production(out):                                   # C5: the post-freeze C/X stage is separate and not implemented
        raise K.FittingNotApproved("finalize on the production folder needs the separately approved C/X stage (not implemented)")
    out = Path(out)
    if t5cx not in VD.GATE_VALUES:
        raise ValueError("T5(C/X) must be PASS, FAIL or PENDING")
    FZ.require_freeze(out)                                   # T4
    st = json.loads((out / "status.json").read_text(encoding="utf-8"))
    gates = dict(st["gates"]); gates["T4"] = "PASS"; gates["T5_CX"] = t5cx
    rec = VD.status_record(gates, st.get("provisional_outcome") if st["verdict_status"] == "PROVISIONAL" else None, st["comparator_label"])
    if rec["verdict_status"] != "PROVISIONAL":
        _w(out / "final_status.json", rec)
        if rec["verdict_status"] == "FINAL":
            _w(out / "verdict.json", rec)
    FZ.require_freeze(out)
    return rec


# ------------------------------------------------------------------------------------------------ processes
def verify(out=None):
    from aawf_f3 import inputs as IN, t0b as T0B
    out = _require_production_out(out); _require_audit()
    read_spec_file(out)
    require_f3_approval(); require_execution_context()
    t0b_st, t0b_why, t0b_res = T0B.status()
    _w(Path(out) / "t0b_check.json", {"status": t0b_st, "reason": t0b_why, "result": t0b_res})
    r = {"inputs": IN.verify_inputs(), "t2_result_ok": _sha(K.ROOT / T2_RESULT_PATH) == T2_RESULT_SHA256, "package": package_matches_tree(),
         "t0b": t0b_st}
    r["ok"] = bool(r["inputs"]["ok"] and r["t2_result_ok"] and r["package"]["ok"] and t0b_st == "PASS")
    _w(Path(out) / "inputs_verification.json", r)
    return r


def _env_check(res):
    import threadpoolctl
    kernel, threads = CONFIG["OPENBLAS_CORETYPE"], CONFIG["threads"]
    res["versions"] = PR._versions()
    res["threadpools_before"] = PR.verify_threadpools(threadpoolctl.threadpool_info(), kernel, threads)
    bad_env = {v: os.environ.get(v) for v in PR.THREAD_VARS if os.environ.get(v) != str(threads)}
    if os.environ.get("OPENBLAS_CORETYPE") != kernel:
        bad_env["OPENBLAS_CORETYPE"] = os.environ.get("OPENBLAS_CORETYPE")
    ver_bad = {k: v for k, v in PR.LOCK_VERSIONS.items() if res["versions"].get(k) != v}
    return res["threadpools_before"]["ok"] and not bad_env and not ver_bad, {"threadpools": res["threadpools_before"]["problems"], "env": bad_env, "versions": ver_bad}


def child(job, seed, out=None):
    """One job in a fresh process under k-sky_t1 (approval and environment verified before anything numerical)."""
    t0 = time.time(); out = _require_production_out(out)          # C3
    _require_audit()                                                # C6
    name = job if job == "propensity" else f"{job}_s{seed}"
    res = {"job": job, "seed": seed, "config": CONFIG, "executable": sys.executable}
    read_spec_file(out)
    rec = require_f3_approval()
    require_execution_context()                                     # C1-C3: only inside the active orchestrated execution
    res["approval_spec"] = rec["spec_sha256"]
    import numpy as np  # noqa: F401
    import scipy.linalg  # noqa: F401
    import sklearn.linear_model  # noqa: F401
    import threadpoolctl
    ok, why = _env_check(res)
    p = out / "jobs" / f"{name}.json"
    if not ok:
        res.update({"status": "INVALID", "reason": why}); _w(p, res); return res
    from aawf_f3 import inputs as IN, level0 as L0, t2run as T2R, shortcut as SC
    M = K.load_frozen()
    photos = IN.s_photos()
    try:
        if job == "propensity":
            _, MEAS, _ = IN.load_s_inputs(0)
            meas = {"A": np.asarray(MEAS["clean"]["A"], float), "F": np.asarray(MEAS["clean"]["F"], float)}
            folds = [(tr, te) for tr, te in M["F1"].folds([q["group"] for q in photos], 5, "outer")]
            n_fit = {"n": 0}
            real = SC.propensity_factory_real(OPERATION)

            def fac(X, y):
                n_fit["n"] += 1
                return real(X, y)
            fac.guarded = real                                     # C4: counting wrapper around the guarded factory
            pr = SC.fit_propensity(meas, [q["group"] for q in photos], fac, folds)
            d = out / "propensity"; d.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(d / "propensity.npz", meas_A=meas["A"], meas_F=meas["F"], **pr)
            files = {"propensity/propensity.npz": _sha(d / "propensity.npz")}
            res.update({"fits": n_fit["n"], "fits_as_expected": n_fit["n"] == EXPECTED_PROPENSITY_FITS})
        else:
            FEAT, MEAS, MEASOP = IN.load_s_inputs(int(seed))
            cnt = PR.CountingFactory(K.FitGuard(M["K9"].make_model, operation=OPERATION))
            with T2R.SelectionRecorder(M, L0) as sel:
                result = execute_job(M, cnt, job, FEAT, MEAS, MEASOP, photos)
            files = write_job(out, job, int(seed), result, M)
            _w(out / "units" / f"selection_{name}.json", sel.tables)
            files[f"units/selection_{name}.json"] = _sha(out / "units" / f"selection_{name}.json")
            res.update({"level0_fits": cnt.n, "fits_as_expected": cnt.n == EXPECTED_LEVEL0[job]})
    except Exception as e:  # noqa: BLE001
        from aawf_f3 import pipeline as P3
        res.update({"status": "NOT EVALUABLE" if isinstance(e, P3.MissingConditions) else "ERROR", "error": repr(e)}); _w(p, res); return res
    res["threadpools_after"] = PR.verify_threadpools(threadpoolctl.threadpool_info(), CONFIG["OPENBLAS_CORETYPE"], CONFIG["threads"])
    res.update({"status": "DONE" if (res["threadpools_after"]["ok"] and res["fits_as_expected"]) else "INVALID", "files": files,
                "runtime_s": round(time.time() - t0, 1), "audit": _AUDIT.summary()})
    _w(p, res)
    return res


def evaluate_stage(out=None):
    from aawf_f3 import inputs as IN
    out = _require_production_out(out); _require_audit()
    read_spec_file(out); require_f3_approval(); require_execution_context()
    M = K.load_frozen()
    names = ["propensity"] + [f"{j}_s{s}" for j in SEED_JOBS for s in SEEDS]
    job_ok = all(job_record_ok(out, n) for n in names)
    iv = json.loads((out / "inputs_verification.json").read_text(encoding="utf-8"))
    return evaluate_dir(out, IN.s_photos(), comparator_label_from_t2(), M, t0_ok=iv["ok"], job_ok=job_ok, spec_sha=spec_sha256())


def freeze_stage(out=None):
    out = _require_production_out(out); _require_audit()
    rec = require_f3_approval(); require_execution_context()
    return freeze_dir(out, {"spec_sha256": spec_sha256(), "package_sha256": _sha(PACKAGE), "approval": rec,
                            "locked_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())})


def child_command(py, stage, args, out):
    """C6: every child runs isolated (-I) with no bytecode writes (-B)."""
    boot = "import sys; sys.path.insert(0, sys.argv[1]); from aawf_f3 import f3run as F; F.main(sys.argv[2:])"
    return [str(py), "-I", "-B", "-c", boot, str(PR.PKG_DIR), stage, *args, "--out", str(out)]


def run(py=PR.PREPARED_PY, out=None):
    """Orchestrate the F3 experiment (resumable after an uncontrolled interruption only). Stdlib only; never imports a numerical library.
    Order: approval (C1) -> folder (C3) -> orchestrator lock -> conflicting-output check -> ledger (C2: create = consume, or resume the
    same RUNNING execution) -> spec file -> snapshot -> verify -> jobs (stop rule) -> snapshot comparison -> evaluate -> freeze -> COMPLETED.
    Any controlled stop marks the ledger STOPPED (approval consumed; a new approval is needed)."""
    from aawf_f3 import integration as INT, safety as SF
    rec = require_f3_approval()
    out = _require_production_out(out)
    if not Path(py).is_file():
        raise RuntimeError(f"prepared interpreter not found: {py}")
    rsha = K.approval_record_sha256(OPERATION)
    lock = SF.OrchestratorLock(OPERATION).acquire()                # refuses a concurrent orchestrator
    try:
        if SF.ledger_read(OPERATION, rsha) is None and out.exists():
            raise K.FittingNotApproved(f"{OUT_REL} exists without a ledger entry for this approval: conflicting output, explicit decision required")
        if (out / "freeze.json").exists():
            raise RuntimeError("F3 results are frozen; nothing to run")
        entry, how = SF.ledger_open(OPERATION, rsha, execution_binding())
        out.mkdir(parents=True, exist_ok=True)
        if (out / "f3_spec.json").exists():
            read_spec_file(out)                                   # resume only under the identical specification
        else:
            (out / "f3_spec.json").write_bytes(spec_bytes()); (out / "f3_spec.sha256").write_text(spec_sha256())
        env = PR.child_env(CONFIG["OPENBLAS_CORETYPE"], CONFIG["threads"])
        lp = out / "run_log.json"
        log = json.loads(lp.read_text(encoding="utf-8")) if lp.exists() else {"spec_sha256": spec_sha256(), "sessions": []}
        sess = {"approval": rec, "approval_record_sha256": rsha, "ledger": how, "orchestrator_python": sys.version,
                "started_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "children": []}
        log["sessions"].append(sess)
        n_sess = len(log["sessions"])

        def stop(reason):
            sess["aborted"] = reason; _w(lp, log)
            SF.ledger_set_state(OPERATION, rsha, "STOPPED", reason)
            return log

        def spawn(stage, args):
            t0 = time.time()
            p = subprocess.run(child_command(py, stage, args, out), env=env, capture_output=True, text=True)
            sess["children"].append({"stage": stage, "args": args, "returncode": p.returncode, "seconds": round(time.time() - t0, 1),
                                     "stdout_tail": p.stdout[-2000:], "stderr_tail": p.stderr[-4000:]})
            _w(lp, log)
            return p.returncode
        try:
            before = INT.protected_snapshot(); _w(out / "safety" / f"snapshot_before_session{n_sess}.json", before)
            rc = spawn("verify", [])
            iv = out / "inputs_verification.json"
            if rc != 0 or not (iv.exists() and json.loads(iv.read_text(encoding="utf-8"))["ok"]):
                return stop("input / package / T2 / T0(b) verification failed")
            for item in STAGING_ORDER:
                job, seed = (item, "0") if item == "propensity" else item.split("|")
                name = job if job == "propensity" else f"{job}_s{seed}"
                st = job_record_ok(out, name)
                if st is True:
                    sess["children"].append({"stage": "skip (verified DONE)", "args": [job, seed]}); continue
                if st is False:
                    return stop(f"job {name} has a record that is not DONE or whose files changed: explicit decision required (no silent re-run)")
                spawn("child", [job, seed])
                if job_record_ok(out, name) is not True:
                    return stop(f"stop rule: job {name} did not finish DONE")
            mid = INT.protected_snapshot(); diff = INT.snapshot_diff(before, mid)
            _w(out / "safety" / f"snapshot_diff_session{n_sess}.json", diff)
            if not diff["identical"]:
                return stop(f"protected artefacts changed during the run: {diff['changed'][:5]} {diff['removed'][:5]} {diff['added'][:5]}")
            if spawn("evaluate", []) != 0:
                return stop("evaluate stage failed")
            if spawn("freeze", []) != 0 or not (out / "freeze.json").exists():
                return stop("freeze stage failed")
            after = INT.protected_snapshot(); sess["snapshot_after_freeze"] = INT.snapshot_diff(before, after)     # run_log only (not frozen)
        except Exception as e:  # noqa: BLE001  (a controlled failure of the orchestrator consumes the approval; KeyboardInterrupt does not)
            stop(f"orchestrator error: {e!r}")
            raise
        sess["numerical_libs_in_orchestrator"] = sorted(m for m in ("numpy", "scipy", "sklearn") if m in sys.modules)
        _w(lp, log)
        SF.ledger_set_state(OPERATION, rsha, "COMPLETED", "freeze written")
        return log
    finally:
        lock.release()


def main(argv):
    out = OUT
    if "--out" in argv:
        i = argv.index("--out"); out = Path(argv[i + 1]); argv = argv[:i] + argv[i + 2:]
    stage = argv[0] if argv else "spec"
    if stage in ("verify", "child", "evaluate", "freeze"):          # C6: audit first, before any other read or import
        rp = (out / "jobs" / (argv[1] if argv[1] == "propensity" else f"{argv[1]}_s{argv[2]}")).with_suffix(".json") if stage == "child" \
            else out / "safety" / f"stage_{stage}_refused.json"
        _install_audit(out, stage, rp)
    if stage == "spec":
        print(json.dumps({"spec_sha256": spec_sha256(), "expected_level0_fits_total": spec()["expected_level0_fits_total"]}, indent=1))
    elif stage == "run":
        run(out=out)
    elif stage == "verify":
        sys.exit(0 if verify(out)["ok"] else 2)
    elif stage == "child":
        child(argv[1], argv[2], out)
    elif stage == "evaluate":
        evaluate_stage(out)
    elif stage == "freeze":
        freeze_stage(out)
    else:
        raise SystemExit(f"unknown f3 stage {stage}")


if __name__ == "__main__":
    main(sys.argv[1:])
