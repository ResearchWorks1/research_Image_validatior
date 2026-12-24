"""AAWF-F3 T2 reproduction stage (design v5 §6.1 T1/T2, §6.1a V1-V4; optional amendment A1 for the T1 gate).
IMPLEMENTATION ONLY (approved 2026-11-30): not executed.

Re-executes the frozen F2 S stage for the clean-trained arm B (aawf_f3.pipeline.run_seed_f3 = F2 run_seed with F3 level-0 routing)
for seeds 0, 1, 2 x 5 outer folds, in the prepared laptop environment under the T1-selected configuration k-sky_t1 (OpenBLAS
SkylakeX, 1 thread), and evaluates:
  T1  level-0 outer scores vs stored F1 S/zout_s*.npz (+ recipe choices vs F1 S/folds_s*.json): exact rule of v5; decision-level
      fallback ONLY if the approval record selects t1_gate = "amendment_A1" and names amendment A1 REVISION 2 by its exact path and
      sha256 (docs/AAWF_F3_DESIGN_V5_AMENDMENT_A1_v2.md, approved 2026-11-30). Revision 1 is preserved but not accepted.
  T2  unchanged aawf_f3.t2.check_T2 (weights, V1, V2, V3, scores, V4 decisions and counts; pass rule and 1e-9 fallback of §6.1a).
No model object is saved. No F3 experiment arm is run. Historical F1/F2 files are only read.

Processes (each fresh): orchestrator `run` (stdlib only) -> `verify` -> `child <seed>` x 3 (k-sky_t1) -> `report`.
Usage (after written approval only):  <any python> -m aawf_f3.runner t2     (from experiments/aawf_f3)
Outputs: data/f3_runs/t2/ only.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from aawf_f3 import core as K
from aawf_f3 import probe as PR        # stdlib-level helpers only (threadpool verification, child env, fingerprint helpers)

OPERATION = "t2_reproduction"
OUT = K.ROOT / "data" / "f3_runs" / "t2"
# 2026-11-30: amendment A1 revision 2 approved as the selected amendment (revision 1 preserved, not accepted by this stage)
AMENDMENT_A1_PATH = "docs/AAWF_F3_DESIGN_V5_AMENDMENT_A1_v2.md"
AMENDMENT_A1_SHA256 = "c007c99dab127681933bc309527d8ab7c66127a87ba6eb96b1f8def9bdd4ea74"
AMENDMENT_A1 = K.ROOT / AMENDMENT_A1_PATH
AMENDMENT_A1_REV1 = ("docs/AAWF_F3_DESIGN_V5_AMENDMENT_A1.md", "eefd778f34fc671383bee94fcd9f2dd90217963262d27c4db5d657e8fdfd90c6")   # preserved only
DESIGN_V5_PATH = "docs/AAWF_F3_DEGRADATION_AWARE_DESIGN.md"
DESIGN_V5_SHA256 = "d37a044b7634982879d8e4fd77192004b9f2f03cea3cf71bd76a431be50133ba"
DESIGN_V5 = K.ROOT / DESIGN_V5_PATH
GATE_MODES = ("exact_v5", "amendment_A1")
CONFIG = {"id": "k-sky_t1", "OPENBLAS_CORETYPE": "SkylakeX", "threads": 1}
SEEDS = [0, 1, 2]
N_OUTER = 5
ARM = "B"
FALLBACK_TOL = 1e-9                     # design v5 §6.1a item 7 (T2) = amendment A1 §2 (T1); not a new number
EXPECTED_LEVEL0_FITS_PER_SEED = N_OUTER * PR.EXPECTED["fits_per_config"]          # 5 x 495 = 2,475
REFERENCES = {
    **{f"F1_zout_s{s}": (f"data/incoming/aawf_fusion_p1/S/zout_s{s}.npz", h) for s, h in
       zip(SEEDS, ("b99a0ac653466ce342ef5c8c4a923bf0c53b77274d2f3f452eea4626f55fd7c8", "1c4c612d451f7028a214330c166e29940184795e5c88a521989197211d82416d",
                   "bf287367e4e46669a81d2010c111ec9ecbc3d0c280e4b3f72c169320299e4c28"))},
    **{f"F1_folds_s{s}": (f"data/incoming/aawf_fusion_p1/S/folds_s{s}.json", h) for s, h in
       zip(SEEDS, ("2daaa12bc6f2677254b95948991a6262653e66ad712775cf961911a2ec52b861", "b0275306ef9ba1fd59d4b2786062e12737b44b74a9304ab4b1cdb7e3b0e67fd8",
                   "9e5c22d3259590657b2b69885f2427575b9a77fe025867b4b5124e16e1e3aa23"))},
    **{f"F2_recs_s{s}": (f"data/incoming/aawf_fusion_p2/S/recs_s{s}.json", h) for s, h in
       zip(SEEDS, ("4f16033d6795b7166b14417a08b6f24838fcdbc28368cf7165a99c62e2799863", "d42fe1c6ada36850e51e7f3d8aefe8ee4eb297a435ea6ceca68364cb0f04481e",
                   "2ba4e2d15705bc839bde26cbc66f7f30bac7a2794caa60aac27a5cd2cf69fdf5"))},
    **{f"F2_flat_s{s}": (f"data/incoming/aawf_fusion_p2/S/flat_s{s}.npz", h) for s, h in
       zip(SEEDS, ("b049c6cd55dd69fb453b1427de2f2212e494119bc6cfb50e3dd6f76cee8e9d49", "77ff1193573a893d02baa0ebbe9cb8ffcaf4a1a015d3452359d60a65a4bec969",
                   "f2236230d54dc2d924cfaa7875cdbeaeea09ff29a494633955efa70b9fe1c6d9"))},
    "F2_S_results": ("data/incoming/aawf_fusion_p2/S_results.json", "59d872d8444213e5d1b621d1872a0fc3f4cae3a17c8b3bab524076e7865ad794"),
}
T1_EVIDENCE = {"plan_sha256": PR.plan_sha256(), "comparison_sha256": "4fafb753c2565a08f51ae988a72a5c295e96f64b45393a3d522118d4a81e5542",
               "approval_sha256": "21bcbb19d30668cbfe909ebb42829e9dda245609cdf123f7ddf167f75c27e9b8", "selected": CONFIG["id"]}
FINAL_LABELS = {"exact": "PASS (bit-exact)",
                "decision": "PASS (reproduced at decision level; numerical exactness not established)",
                "fail": "NOT EVALUABLE"}


def spec():
    return {"operation": OPERATION, "design": "docs/AAWF_F3_DEGRADATION_AWARE_DESIGN.md v5 §6.1 (T1, T2), §6.1a (V1-V4, pass rule, fallback)",
            "design_path": DESIGN_V5_PATH, "design_sha256": DESIGN_V5_SHA256,
            "gate_modes": {"exact_v5": "T1 exact only (v5 as written)",
                           "amendment_A1": f"T1 exact, or decision level: all recipes identical to F1 in every seed and fold and max |dzout| <= 1e-9 "
                                           f"({AMENDMENT_A1_PATH}, revision 2)"},
            "amendment_A1": {"revision": 2, "path": AMENDMENT_A1_PATH, "sha256": AMENDMENT_A1_SHA256,
                             "revision_1_preserved_not_accepted": {"path": AMENDMENT_A1_REV1[0], "sha256": AMENDMENT_A1_REV1[1]}},
            "config": CONFIG, "seeds": SEEDS, "outer_folds": N_OUTER, "arm": ARM, "fallback_tol": FALLBACK_TOL,
            "expected_level0_fits_per_seed": EXPECTED_LEVEL0_FITS_PER_SEED, "reference_keys": K.REFERENCE_KEYS,
            "references": {k: {"path": p, "sha256": h} for k, (p, h) in REFERENCES.items()}, "lock_versions": PR.LOCK_VERSIONS,
            "interpreter": "envs/f3_t2_py313/Scripts/python.exe", "t1_evidence": T1_EVIDENCE, "final_labels": FINAL_LABELS,
            "t2_checks": "aawf_f3.t2.check_T2 unchanged (weights exact; V1 tau10; V2 independent tau; V3 decision interval; scores; V4 decisions+counts)",
            "counts": "aawf_f2.evaluate.arm_metrics (frozen) on the new flat rows for RF@0.05|ROB05, RF|ROB05, RF|ROB10",
            "saved": "level-0 outer scores, flat rows, per-fold records (weights, ROB05/ROB10 thresholds, level-1 OOF), selection tables; no model objects",
            "f2_package_sha256": K.F2_PACKAGE_SHA256}


def spec_bytes():
    return json.dumps(spec(), sort_keys=True, indent=1).encode()


def spec_sha256():
    return hashlib.sha256(spec_bytes()).hexdigest()


def _w(p, obj):
    PR._w(p, obj)


def validate_approval(rec):
    """The T2 approval record must name this spec and a gate mode. Design v5 must be unchanged (both modes). Mode amendment_A1
    additionally needs amendment A1 revision 2 named by its exact path and sha256, and the file on disk must still have that sha256."""
    if rec.get("spec_sha256") != spec_sha256():
        raise K.FittingNotApproved(f"approval spec_sha256 {rec.get('spec_sha256')} != {spec_sha256()}")
    if not DESIGN_V5.exists() or K.sha_file(DESIGN_V5) != DESIGN_V5_SHA256:
        raise K.FittingNotApproved(f"design v5 ({DESIGN_V5_PATH}) is missing or changed; its sha256 must stay {DESIGN_V5_SHA256}")
    mode = rec.get("t1_gate")
    if mode not in GATE_MODES:
        raise K.FittingNotApproved(f"approval t1_gate must be one of {GATE_MODES}, got {mode!r}")
    if mode == "amendment_A1":
        if rec.get("amendment_path") != AMENDMENT_A1_PATH:
            raise K.FittingNotApproved(f"amendment_A1 requires amendment_path {AMENDMENT_A1_PATH!r} (revision 2), got {rec.get('amendment_path')!r}")
        if rec.get("amendment_sha256") != AMENDMENT_A1_SHA256:
            raise K.FittingNotApproved(f"amendment_A1 requires amendment_sha256 {AMENDMENT_A1_SHA256} (revision 2), got {rec.get('amendment_sha256')}")
        if not AMENDMENT_A1.exists() or K.sha_file(AMENDMENT_A1) != AMENDMENT_A1_SHA256:
            raise K.FittingNotApproved(f"{AMENDMENT_A1_PATH} is missing or no longer has the approved sha256")
    return rec


def require_t2_approval():
    return validate_approval(K.require_fit_approval(OPERATION))


def read_spec_file(out=OUT):
    b = (Path(out) / "t2_spec.json").read_bytes()
    if hashlib.sha256(b).hexdigest() != spec_sha256() or (Path(out) / "t2_spec.sha256").read_text().strip() != spec_sha256():
        raise RuntimeError("t2_spec.json differs from the approved specification")
    return json.loads(b)


# ------------------------------------------------------------------------------------------------ pure helpers (tested)
class SelectionRecorder:
    """Records, for every call of aawf_f3.level0.select_recipe, its 8 full-precision pooled inner AUCs, labelled by salt and
    detector. Wraps the module attribute (fit_detector resolves it at call time) and restores it on exit. Values unchanged."""

    def __init__(self, M, L0):
        self.M, self.L0, self.orig, self.tables = M, L0, L0.select_recipe, {}
        self.inv = {v: k for k, v in M["F1"].DETECTORS.items()}

    def __enter__(self):
        F = self.M["F1"]
        cand = [f"{v}|{C}" for v in F.VIEWS for C in F.C_GRID]

        def wrapped(M, factory, contrast, backbone, FEAT, idx, groups, salt, *a, **k):
            with PR.AucRecorder(M["FU"]) as rec:
                out = self.orig(M, factory, contrast, backbone, FEAT, idx, groups, salt, *a, **k)
            if len(rec.values) != len(cand):
                raise RuntimeError(f"selection {salt}: {len(rec.values)} AUCs recorded, expected {len(cand)}")
            margin, flag = PR.near_tie(rec.values)
            self.tables[f"{salt}|{self.inv[(contrast, backbone)]}"] = {"auc": dict(zip(cand, rec.values)), "chosen": f"{out[0]}|{out[1]}",
                                                                       "margin_best_runner_up": margin, "near_tie": flag}
            return out
        self.L0.select_recipe = wrapped
        return self

    def __exit__(self, *exc):
        self.L0.select_recipe = self.orig
        return False


def keyed_flat(flat):
    """F2 flatten() output -> the stored flat_s*.npz key layout (aawf_f2.runner.save_flat)."""
    arr = {k: flat[k] for k in ("pos", "cond", "y", "cell_true", "cells", "fold", "post", "z")}
    arr.update({f"scores|{m}": v for m, v in flat["scores"].items()})
    arr.update({f"dec|{a}": v for a, v in flat["dec"].items()})
    arr.update({f"unc|{m}|{k}": v for m, d in flat["unc"].items() for k, v in d.items()})
    return arr


def row_order_check(new, stored):
    """Row identity in stored order: pos, cond, y, fold identical (required before any per-row comparison)."""
    import numpy as np
    res = {k: bool(len(new[k]) == len(stored[k]) and np.array_equal(np.asarray(new[k]), np.asarray(stored[k]))) for k in ("pos", "cond", "y", "fold")}
    res["ok"] = all(res.values()); res["n_rows_new"], res["n_rows_stored"] = int(len(new["y"])), int(len(stored["y"]))
    return res


def t1_eval(zout_new, zout_ref, recipes_new, recipes_ref, tol=FALLBACK_TOL):
    """One seed. zout_*: {key: (n,) float64}; recipes_*: list over folds of {"recipes_outer": {...}, "recipes_inner": [...]}.
    -> exact (max |d| = 0 and byte-identical), decision-level fallback (recipes identical and max |d| <= tol) or fail."""
    import numpy as np
    keys = sorted(zout_ref)
    out = {"keys_match": sorted(zout_new) == keys}
    folds = []
    for o, (rn, rr) in enumerate(zip(recipes_new, recipes_ref)):
        mo = [d for d in rr["recipes_outer"] if rr["recipes_outer"][d] != rn["recipes_outer"].get(d)]
        mi = [f"inner{x['fold']}|{x['det']}" for x, y in zip(rr["recipes_inner"], rn["recipes_inner"]) if x != y]
        mi += ["inner length differs"] if len(rr["recipes_inner"]) != len(rn["recipes_inner"]) else []
        folds.append({"fold": o, "outer_equal": not mo, "inner_equal": not mi, "outer_mismatches": mo, "inner_mismatches": mi})
    out["recipes"] = folds
    out["recipes_identical"] = len(recipes_new) == len(recipes_ref) and all(f["outer_equal"] and f["inner_equal"] for f in folds)
    if not out["keys_match"]:
        out.update({"exact": False, "decision_level": False, "status": "fail", "why": "zout keys differ"}); return out
    a = np.stack([np.asarray(zout_ref[k], np.float64) for k in keys]); b = np.stack([np.asarray(zout_new[k], np.float64) for k in keys])
    fin = np.isfinite(a)
    nonfinite = int((fin & ~np.isfinite(b)).sum())
    d = np.abs(np.where(fin, a, 0.0) - np.where(fin, b, 0.0))
    mx = float(d.max()) if nonfinite == 0 else float("inf")
    bits = a.tobytes() == b.tobytes()
    out.update({"n_values": int(fin.sum()), "n_values_differing": int((fin & (a != b)).sum()), "max_abs_diff": mx,
                "byte_identical": bool(bits), "nonfinite_where_F1_finite": nonfinite,
                "max_abs_diff_per_detector": {dd: float(d[[i for i, k in enumerate(keys) if k.startswith(dd + "|")]].max()) for dd in sorted({k.split("|")[0] for k in keys})}})
    out["exact"] = bool(bits and mx == 0.0 and out["recipes_identical"])
    out["decision_level"] = bool(not out["exact"] and out["recipes_identical"] and nonfinite == 0 and mx <= tol)
    out["status"] = "exact" if out["exact"] else "decision" if out["decision_level"] else "fail"
    return out


def fold_detail(recs_new, targets, flat_new):
    """Per fold and method: weights, tau10 new vs stored (V1), tau05/tau10 independent recomputation (V2), tau05 in the stored
    decision-implied interval (V3), per-fold max |dscore| and decision mismatches (V4). Descriptive; the verdict is check_T2."""
    import numpy as np
    from aawf_f3 import t2 as T2
    f = targets["flat"]; rows = []
    for r in recs_new:
        o = r["fold"]; mk = f["fold"] == o; lr = r["level1_rows"]
        for m, k05 in (("RF@0.05", "dec|RF@0.05|ROB05"), ("RF", "dec|RF|ROB05")):
            lo, hi = T2.decision_interval(f[f"scores|{m}"][mk], f[k05][mk])
            t05, t10 = r["thr"][m]["ROB05"], r["thr"][m]["ROB10"]
            i05 = T2.tau_independent(r["level1_oof"][m], lr["y"], lr["cond"], 0.05); i10 = T2.tau_independent(r["level1_oof"][m], lr["y"], lr["cond"], 0.10)
            dk = [k for k in ("dec|RF@0.05|ROB05", "dec|RF|ROB05", "dec|RF|ROB10") if k.split("|")[1] == m]
            rows.append({"fold": o, "method": m,
                         "weights_new": list(r["weights"][m]), "weights_stored": list(targets["weights"][o][m]),
                         "weights_exact": bool(np.array_equal(np.asarray(r["weights"][m]), np.asarray(targets["weights"][o][m]))),
                         "tau10_new": t10, "tau10_stored": targets["thr_ROB10"][o][m], "tau10_abs_diff": abs(t10 - targets["thr_ROB10"][o][m]),
                         "tau10_exact": t10 == targets["thr_ROB10"][o][m],
                         "tau05_new": t05, "tau05_independent": i05, "tau10_independent": i10, "V2_equal": bool(i05 == t05 and i10 == t10),
                         "interval05_lo": lo, "interval05_hi": hi, "V3_inside": bool(lo < t05 <= hi),
                         "scores_max_abs_diff": float(np.max(np.abs(flat_new[f"scores|{m}"][mk] - f[f"scores|{m}"][mk]))),
                         "decision_mismatches": {k: int((np.asarray(flat_new[k])[mk] != np.asarray(f[k])[mk]).sum()) for k in dk}})
    return rows


def overall(seed_results, gate_mode):
    """seed_results: {seed: {"status": DONE|INVALID|ERROR|MISSING, "T1": t1_eval or None, "T2": check_T2 or None}}."""
    bad = {s: r["status"] for s, r in seed_results.items() if r["status"] != "DONE"}
    t1s = {s: r["T1"]["status"] for s, r in seed_results.items() if r.get("T1")}
    t2s = {s: r["T2"]["status"] for s, r in seed_results.items() if r.get("T2")}
    if bad or len(t1s) != len(SEEDS) or len(t2s) != len(SEEDS):
        return {"T1": "not evaluated", "T2": "not evaluated", "final": FINAL_LABELS["fail"],
                "why": f"seed status {bad}" if bad else "incomplete results", "invalid": any(v == "INVALID" for v in bad.values())}
    if all(v == "exact" for v in t1s.values()):
        t1 = "exact"
    elif gate_mode == "amendment_A1" and all(v in ("exact", "decision") for v in t1s.values()):
        t1 = "decision"
    else:
        t1 = "fail"
    if all(v.startswith("PASS (bit-exact)") for v in t2s.values()):
        t2 = "exact"
    elif all(v.startswith("PASS") for v in t2s.values()):
        t2 = "decision"
    else:
        t2 = "fail"
    if t1 == "fail" or t2 == "fail":
        final = FINAL_LABELS["fail"]
    elif t1 == "exact" and t2 == "exact":
        final = FINAL_LABELS["exact"]
    else:
        final = FINAL_LABELS["decision"]
    why = [] if final != FINAL_LABELS["fail"] else (["T1 gate failed (" + ("exact rule of v5" if gate_mode == "exact_v5" else "amendment A1") + ")"] if t1 == "fail" else []) \
        + (["T2 failed in at least one seed"] if t2 == "fail" else [])
    return {"T1": t1, "T2": t2, "final": final, "gate_mode": gate_mode, "why": why, "invalid": False}


# ------------------------------------------------------------------------------------------------ processes
def verify(out=OUT):
    from aawf_f3 import inputs as IN
    read_spec_file(out)
    r = {"inputs": IN.verify_inputs(), "references": {}}
    for k, (p, h) in REFERENCES.items():
        got = K.sha_file(K.guard_path(K.ROOT / p))
        r["references"][k] = {"path": p, "sha256": got, "ok": got == h}
    r["ok"] = bool(r["inputs"]["ok"] and all(v["ok"] for v in r["references"].values()))
    _w(Path(out) / "inputs_verification.json", r)
    return r


def child(seed, out=OUT):
    """One seed: arm B nested F2 S stage under k-sky_t1, in a fresh process started by the orchestrator."""
    t0 = time.time(); seed = int(seed)
    kernel, threads = CONFIG["OPENBLAS_CORETYPE"], CONFIG["threads"]
    res = {"seed": seed, "config": CONFIG, "executable": sys.executable, "env": {v: os.environ.get(v) for v in PR.THREAD_VARS + ("OPENBLAS_CORETYPE",)}}
    read_spec_file(out)
    rec = require_t2_approval()                                  # before anything numerical
    res["t1_gate"] = rec["t1_gate"]
    import numpy
    import scipy.linalg  # noqa: F401
    import sklearn.linear_model  # noqa: F401
    import threadpoolctl
    import platform
    res["versions"] = PR._versions()
    res["fingerprint"] = {"platform": platform.platform(), "processor": platform.processor(), "logical_cpus": os.cpu_count(), "python": sys.version,
                          "numpy_config": numpy.show_config(mode="dicts"), "scipy_config": scipy.show_config(mode="dicts")}
    res["threadpools_before"] = PR.verify_threadpools(threadpoolctl.threadpool_info(), kernel, threads)
    bad_env = {v: os.environ.get(v) for v in PR.THREAD_VARS if os.environ.get(v) != str(threads)}
    if os.environ.get("OPENBLAS_CORETYPE") != kernel:
        bad_env["OPENBLAS_CORETYPE"] = os.environ.get("OPENBLAS_CORETYPE")
    ver_bad = {k: v for k, v in PR.LOCK_VERSIONS.items() if res["versions"].get(k) != v}
    p = Path(out) / f"child_s{seed}.json"
    if not res["threadpools_before"]["ok"] or bad_env or ver_bad:
        res.update({"status": "INVALID", "reason": {"threadpools": res["threadpools_before"]["problems"], "env": bad_env, "versions": ver_bad}})
        _w(p, res); return res
    import numpy as np
    from aawf_f3 import inputs as IN, level0 as L0, pipeline as PL3
    res["blas_microcheck"] = PR.blas_microcheck()
    M = K.load_frozen()
    for k, (rp, h) in REFERENCES.items():
        if K.sha_file(K.guard_path(K.ROOT / rp)) != h:
            res.update({"status": "INVALID", "reason": {"reference_hash": k}}); _w(p, res); return res
    groups = [q["group"] for q in IN.s_photos()]
    FEAT, MEAS, MEASOP = IN.load_s_inputs(seed)
    cnt = PR.CountingFactory(K.FitGuard(M["K9"].make_model, operation=OPERATION))
    try:
        with SelectionRecorder(M, L0) as sel:
            rows, recs, Z_out = PL3.run_seed_f3(M, cnt, FEAT, MEAS, MEASOP, groups, ARM, log=lambda *a: None)
    except Exception as e:  # noqa: BLE001
        res.update({"status": "ERROR", "error": repr(e), "level0_fits": cnt.n,
                    "threadpools_after": PR.verify_threadpools(threadpoolctl.threadpool_info(), kernel, threads)})
        _w(p, res); return res
    res["threadpools_after"] = PR.verify_threadpools(threadpoolctl.threadpool_info(), kernel, threads)
    flat = M["PL"].flatten(rows)
    np.savez_compressed(Path(out) / f"flat_new_s{seed}.npz", **keyed_flat(flat))
    np.savez_compressed(Path(out) / f"zout_new_s{seed}.npz", **{f"{d}|{c}|{t}": v for d in Z_out for (c, t), v in Z_out[d].items()})
    _w(Path(out) / f"recs_new_s{seed}.json", recs)
    res.update({"status": "DONE" if res["threadpools_after"]["ok"] else "INVALID", "level0_fits": cnt.n,
                "level0_fits_as_expected": cnt.n == EXPECTED_LEVEL0_FITS_PER_SEED, "selection_tables": sel.tables,
                "near_ties": [k for k, t in sel.tables.items() if t["near_tie"]],
                "files": {n: hashlib.sha256((Path(out) / n).read_bytes()).hexdigest() for n in (f"flat_new_s{seed}.npz", f"zout_new_s{seed}.npz", f"recs_new_s{seed}.json")},
                "runtime_s": round(time.time() - t0, 1)})
    if res["status"] == "INVALID":
        res["reason"] = {"threadpools_after": res["threadpools_after"]["problems"]}
    _w(p, res)
    return res


def report(out=OUT):
    import numpy as np
    from aawf_f3 import t2 as T2
    S = read_spec_file(out)
    rec = require_t2_approval(); mode = rec["t1_gate"]
    for k, v in S["references"].items():
        if K.sha_file(K.ROOT / v["path"]) != v["sha256"]:
            raise RuntimeError(f"reference hash mismatch: {k}")
    M = K.load_frozen()
    import importlib
    EV = importlib.import_module("aawf_f2.evaluate")
    seeds = {}
    for s in SEEDS:
        cp = Path(out) / f"child_s{s}.json"
        if not cp.exists():
            seeds[s] = {"status": "MISSING", "T1": None, "T2": None}; continue
        c = json.loads(cp.read_text(encoding="utf-8"))
        r = {"status": c["status"], "T1": None, "T2": None, "reason": c.get("reason") or c.get("error"),
             "threadpools_before": c.get("threadpools_before"), "threadpools_after": c.get("threadpools_after"),
             "versions": c.get("versions"), "level0_fits": c.get("level0_fits"), "level0_fits_as_expected": c.get("level0_fits_as_expected"),
             "near_ties": c.get("near_ties", [])}
        if c["status"] == "DONE":
            z = np.load(Path(out) / f"zout_new_s{s}.npz"); zn = {k: z[k] for k in z.files}
            recs = json.loads((Path(out) / f"recs_new_s{s}.json").read_text(encoding="utf-8"))
            f1rec = json.loads((K.ROOT / S["references"][f"F1_folds_s{s}"]["path"]).read_text(encoding="utf-8"))
            r["T1"] = t1_eval(zn, T2.f1_zout(s), recs, f1rec, FALLBACK_TOL)
            fz = np.load(Path(out) / f"flat_new_s{s}.npz"); fnew = {k: fz[k] for k in fz.files}
            tg = T2.f2_targets(s)
            r["row_order"] = row_order_check(fnew, tg["flat"])
            if not r["row_order"]["ok"]:
                r["T2"] = {"status": "FAIL -> NOT EVALUABLE", "why": "row order differs from stored F2 flat"}
            else:
                lf = {"y": fnew["y"], "cond": fnew["cond"], "scores": {k[7:]: v for k, v in fnew.items() if k.startswith("scores|")},
                      "dec": {k[4:]: v for k, v in fnew.items() if k.startswith("dec|")}}
                metrics_new = {k: EV.arm_metrics(lf, k, len(np.unique(fnew["pos"]))) for k in K.REFERENCE_KEYS}
                r["counts_equal"] = {k: T2._counts(metrics_new[k]) == T2._counts(tg["metrics"][k]) for k in K.REFERENCE_KEYS}
                r["T2"] = T2.check_T2(s, recs, fnew, metrics_new, tg, fallback_tol=FALLBACK_TOL)
                r["fold_detail"] = fold_detail(recs, tg, fnew)
            r["recipes_by_fold"] = [{"fold": x["fold"], "recipes_outer": x["recipes_outer"], "recipes_inner": x["recipes_inner"]} for x in recs]
        seeds[s] = r
    ov = overall(seeds, mode)
    R = {"spec_sha256": spec_sha256(), "t1_gate_mode": mode, "approval": rec, "seeds": seeds, "overall": ov,
         "note": "T2 reproduction only: no F3 experiment arm, no freeze, historical F1/F2 outputs read-only"}
    _w(Path(out) / "T2_RESULT.json", R)
    md = ["# AAWF-F3 T2 reproduction: result", "", f"spec `{spec_sha256()}` | T1 gate mode `{mode}` | configuration {CONFIG['id']}", "",
          f"**Final: {ov['final']}** (T1: {ov['T1']}, T2: {ov['T2']})" + (f"; why: {ov['why']}" if ov.get("why") else ""), "",
          "| Seed | Status | T1 | T1 max abs diff | recipes identical | weights | V1 max abs dtau10 | V2 | V3 | scores max abs diff | V4 decisions | V4 counts | T2 status | near-ties |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s, r in seeds.items():
        t1, t2 = r.get("T1") or {}, r.get("T2") or {}
        md.append(f"| {s} | {r['status']} | {t1.get('status', '')} | {t1.get('max_abs_diff', '')} | {t1.get('recipes_identical', '')} | "
                  f"{t2.get('weights_exact', '')} | {t2.get('V1_max_abs_diff_tau10', '')} | {t2.get('V2_independent_tau_equal', '')} | "
                  f"{t2.get('V3_tau05_in_decision_interval', '')} | {t2.get('scores_max_abs_diff', '')} | {t2.get('V4_decisions_identical', '')} | "
                  f"{t2.get('V4_counts_identical', '')} | {t2.get('status', '')} | {len(r.get('near_ties', []))} |")
    md += ["", "Per-fold thresholds, intervals, recipes and selection tables: T2_RESULT.json and child_s*.json.",
           "Bit-exactness is claimed only if T1 and T2 are both exact. No F3 experiment was run; nothing was frozen."]
    (Path(out) / "T2_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return R


def run(py=PR.PREPARED_PY, out=OUT):
    """Orchestrate T2. Requires approvals/t2_reproduction.json; never imports a numerical library."""
    rec = require_t2_approval()
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise RuntimeError(f"{out} already contains outputs; a re-run needs an explicit decision (no silent re-runs)")
    if not Path(py).is_file():
        raise RuntimeError(f"prepared interpreter not found: {py}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "t2_spec.json").write_bytes(spec_bytes()); (out / "t2_spec.sha256").write_text(spec_sha256())
    env = PR.child_env(CONFIG["OPENBLAS_CORETYPE"], CONFIG["threads"])
    log = {"approval": rec, "spec_sha256": spec_sha256(), "orchestrator_python": sys.version, "children": []}

    def spawn(stage, args):
        boot = "import sys; sys.path.insert(0, sys.argv[1]); from aawf_f3 import t2run as T; T.main(sys.argv[2:])"
        t0 = time.time()
        p = subprocess.run([str(py), "-I", "-c", boot, str(PR.PKG_DIR), stage, *args, "--out", str(out)], env=env, capture_output=True, text=True)
        log["children"].append({"stage": stage, "args": args, "returncode": p.returncode, "seconds": round(time.time() - t0, 1),
                                "stdout_tail": p.stdout[-2000:], "stderr_tail": p.stderr[-4000:],
                                "env": {k: env.get(k) for k in PR.THREAD_VARS + ("OPENBLAS_CORETYPE",)}})
        _w(out / "run_log.json", log)
        return p.returncode
    spawn("verify", [])
    iv = out / "inputs_verification.json"
    if not (iv.exists() and json.loads(iv.read_text(encoding="utf-8"))["ok"]):
        log["aborted"] = "input/reference verification failed: T2 INVALID, no seed run"; _w(out / "run_log.json", log); return log
    for s in SEEDS:
        spawn("child", [str(s)])
    spawn("report", [])
    log["numerical_libs_in_orchestrator"] = sorted(m for m in ("numpy", "scipy", "sklearn") if m in sys.modules)
    _w(out / "run_log.json", log)
    return log


def main(argv):
    out = OUT
    if "--out" in argv:
        i = argv.index("--out"); out = Path(argv[i + 1]); argv = argv[:i] + argv[i + 2:]
    stage = argv[0] if argv else "spec"
    if stage == "spec":
        print(json.dumps({"spec_sha256": spec_sha256(), "config": CONFIG, "seeds": SEEDS, "gate_modes": GATE_MODES}, indent=1))
    elif stage == "run":
        run(out=out)
    elif stage == "verify":
        sys.exit(0 if verify(out)["ok"] else 2)
    elif stage == "child":
        child(argv[1], out)
    elif stage == "report":
        report(out)
    else:
        raise SystemExit(f"unknown t2 stage {stage}")


if __name__ == "__main__":
    main(sys.argv[1:])
