"""AAWF-F3 T1 environment probe (docs/AAWF_F3_T1_PROBE_PLAN.md, 2026-11-30). IMPLEMENTATION ONLY: not executed.

Learns whether, and in which pre-declared OpenBLAS kernel x thread setting, the prepared environment envs/f3_t2_py313 reproduces
the stored AAWF-F1 level-0 scores of seed 0 / outer fold 0. It is NOT T2: no level-1, calibration, condition-estimator, threshold
or fusion model is fitted, no T2 result is produced and nothing is frozen.

Processes (each one fresh):
  orchestrator  `run`      stdlib only (never imports numpy/scipy/sklearn). Requires approvals/t1_env_probe.json whose plan_sha256
                           equals the canonical plan below; writes probe_plan.json BEFORE any child starts; launches the children
                           in the fixed order; refuses to overwrite an existing probe directory (no silent re-runs).
  `verify`                 S-scope input hashes (inputs.verify_inputs) + reference hashes. A mismatch aborts the probe (INVALID).
  `child <ID>`             one configuration. Thread / kernel variables are set by the orchestrator in the child's environment
                           BEFORE Python starts. Checks fit approval, then the active kernel and threads (threadpoolctl) BEFORE any
                           data is loaded, then fits the 495 level-0 models through FitGuard("t1_env_probe"), re-checks threadpools.
  `compare`                applies the pre-declared decision rule, reading every threshold from probe_plan.json only.

Usage (after written approval only):  <any python> -m aawf_f3.runner probe      (from experiments/aawf_f3)
Outputs: data/f3_runs/env_probe/ only. Fitted model objects are never saved.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from aawf_f3 import core as K          # core imports no numerical library

OPERATION = "t1_env_probe"
OUT = K.ROOT / "data" / "f3_runs" / "env_probe"
PKG_DIR = Path(__file__).resolve().parents[1]                     # experiments/aawf_f3 (or the unpacked package root)
PREPARED_PY = K.ROOT / "envs" / "f3_t2_py313" / "Scripts" / "python.exe"

# ------------------------------------------------------------------------------------------------ pre-declared plan (plan §1-§6)
CONFIGS = [  # (ID, OPENBLAS_CORETYPE, threads) in the fixed run order = the fixed preference order (plan §3, §6)
    ("k-sky_t1", "SkylakeX", 1), ("k-has_t1", "Haswell", 1),
    ("k-sky_t2", "SkylakeX", 2), ("k-has_t2", "Haswell", 2),
    ("k-sky_t8", "SkylakeX", 8), ("k-has_t8", "Haswell", 8),
]
THREAD_VARS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
TOL_NUMERICAL = 1e-9          # tier B (design v5 §6.1a tolerance)
TOL_DECISION = 1e-6           # tier C upper bound (F2 stage-0 tolerance)
NEAR_TIE = 1e-8               # selection near-tie flag (descriptive)
SEED, OUTER_FOLD, ARM = 0, 0, "B"
FOLD0_TEST_POS = [5, 12, 17, 32, 33, 40, 46, 50, 53, 56, 58, 59, 62, 64, 70, 78, 81, 83, 85, 95, 99, 100, 115, 117]
N_TRAIN, N_TEST, N_PHOTOS = 95, 24, 119
EXPECTED = {"fits_inner": 396, "fits_outer": 99, "fits_per_config": 495, "fits_total": 2970, "zout_keys": 168, "zout_values": 4032,
            "recipes": 15, "auc_tables": 15, "candidates_per_table": 8}
REFERENCES = {
    "zout_F1": ("data/incoming/aawf_fusion_p1/S/zout_s0.npz", "b99a0ac653466ce342ef5c8c4a923bf0c53b77274d2f3f452eea4626f55fd7c8"),
    "zout_F2_crosscheck": ("data/incoming/aawf_fusion_p2/S/zout_s0.npz", "b99a0ac653466ce342ef5c8c4a923bf0c53b77274d2f3f452eea4626f55fd7c8"),
    "recipes_F1": ("data/incoming/aawf_fusion_p1/S/folds_s0.json", "2daaa12bc6f2677254b95948991a6262653e66ad712775cf961911a2ec52b861"),
}
LOCK_VERSIONS = {"numpy": "2.4.6", "scipy": "1.16.3", "scikit-learn": "1.6.1"}   # prepared env (Python 3.13.17: disclosed deviation)
TIERS = {
    "A": "bit-exact: all 15 recipes equal F1 and all 4,032 values byte-identical",
    "B": "numerical within tolerance: recipes equal, not byte-identical, max |diff| <= 1e-9",
    "C": "decision-level candidate only: recipes equal, 1e-9 < max |diff| <= 1e-6, stable-argsort order of the 24 test scores equal for "
         "all 168 keys (decisions exist only after level 1; confirmation only by T2 check V4)",
    "D": "failed: any recipe differs, or max |diff| > 1e-6, or any order change, or a non-finite value where F1 is finite, or a run error",
    "INVALID": "kernel/thread verification failed, package versions differ from the lock, or an input/reference hash mismatch",
}
TIER_RANK = {"A": 0, "B": 1, "C": 2}


def plan():
    """Canonical probe plan (deterministic, no timestamps). Its sha256 must be stored in the approval record."""
    return {"plan_doc": "docs/AAWF_F3_T1_PROBE_PLAN.md", "operation": OPERATION, "seed": SEED, "outer_fold": OUTER_FOLD, "arm": ARM,
            "salts": {"inner": f"inner|{OUTER_FOLD}", "outer": f"sel|{OUTER_FOLD}"},
            "fold0": {"n_photos": N_PHOTOS, "n_train": N_TRAIN, "n_test": N_TEST, "test_positions": FOLD0_TEST_POS},
            "configs": [{"id": i, "OPENBLAS_CORETYPE": k, "threads": t, "thread_vars": list(THREAD_VARS)} for i, k, t in CONFIGS],
            "run_order": [c[0] for c in CONFIGS], "preference_order": [c[0] for c in CONFIGS],
            "tolerances": {"numerical": TOL_NUMERICAL, "decision": TOL_DECISION, "near_tie": NEAR_TIE},
            "tiers": TIERS, "expected": EXPECTED, "references": {k: {"path": p, "sha256": h} for k, (p, h) in REFERENCES.items()},
            "lock_versions": LOCK_VERSIONS, "interpreter": "envs/f3_t2_py313/Scripts/python.exe",
            "selection_rule": "frozen F1: max pooled inner AUC rounded to 10 decimals; ties -> smaller C, then Vg (unchanged)",
            "preferred_rule": "highest tier (A>B>C; D and INVALID never preferred); within a tier the fixed preference order; |diff| not used",
            "f2_package_sha256": K.F2_PACKAGE_SHA256}


def plan_bytes():
    return json.dumps(plan(), sort_keys=True, indent=1).encode()


def plan_sha256():
    return hashlib.sha256(plan_bytes()).hexdigest()


def _w(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)), encoding="utf-8")
    os.replace(tmp, p)


def require_probe_approval():
    """Fit approval for t1_env_probe AND the approval must name this exact plan."""
    rec = K.require_fit_approval(OPERATION)
    if rec.get("plan_sha256") != plan_sha256():
        raise K.FittingNotApproved(f"approval record plan_sha256 {rec.get('plan_sha256')} != plan {plan_sha256()}")
    return rec


def read_plan_file(out=OUT):
    """Load probe_plan.json and confirm it is the canonical plan (children and comparison read thresholds from it)."""
    b = (Path(out) / "probe_plan.json").read_bytes()
    if hashlib.sha256(b).hexdigest() != plan_sha256() or (Path(out) / "probe_plan.sha256").read_text().strip() != plan_sha256():
        raise RuntimeError("probe_plan.json differs from the pre-registered plan")
    return json.loads(b)


# ------------------------------------------------------------------------------------------------ verification helpers (pure)
def verify_threadpools(info, kernel, threads):
    """info = threadpoolctl.threadpool_info(). Both OpenBLAS libraries must report kernel and thread count; OpenMP the thread count."""
    ob = [i for i in info if i.get("internal_api") == "openblas"]
    om = [i for i in info if i.get("internal_api") == "openmp"]
    problems = []
    if len(ob) < 2:
        problems.append(f"expected numpy's and scipy's OpenBLAS, found {len(ob)}")
    for i in ob:
        if i.get("architecture") != kernel:
            problems.append(f"{i.get('filepath')}: architecture {i.get('architecture')} != {kernel}")
        if i.get("num_threads") != threads:
            problems.append(f"{i.get('filepath')}: num_threads {i.get('num_threads')} != {threads}")
    if not om:
        problems.append("no OpenMP pool found")
    for i in om:
        if i.get("num_threads") != threads:
            problems.append(f"{i.get('filepath')}: OpenMP num_threads {i.get('num_threads')} != {threads}")
    return {"ok": not problems, "problems": problems,
            "pools": [{k: i.get(k) for k in ("internal_api", "prefix", "version", "architecture", "threading_layer", "num_threads", "filepath")}
                      for i in info]}


def child_env(kernel, threads, base=None):
    env = dict(os.environ if base is None else base)
    for v in THREAD_VARS:
        env[v] = str(threads)
    env["OPENBLAS_CORETYPE"] = kernel
    for v in ("OPENBLAS_VERBOSE", "GOTO_NUM_THREADS", "KMP_DETERMINISTIC_REDUCTION"):
        env.pop(v, None)
    return env


def near_tie(values):
    """values: the 8 full-precision candidate AUCs of one selection -> (margin between best and runner-up, flag)."""
    s = sorted(values, reverse=True)
    m = s[0] - s[1]
    return m, bool(m < NEAR_TIE)


class AucRecorder:
    """Records every pooled inner AUC computed by the (unchanged) F1 selection code, at full precision, in call order.
    Returns the original value, so selection is unaffected."""

    def __init__(self, FU):
        self.FU, self.orig, self.values = FU, FU._auc, []

    def __enter__(self):
        def rec(neg, pos):
            a = self.orig(neg, pos)
            self.values.append(float(a))
            return a
        self.FU._auc = rec
        return self

    def __exit__(self, *exc):
        self.FU._auc = self.orig
        return False


class CountingFactory:
    """Counts model constructions (each constructed model is fitted exactly once by aawf_f3.level0)."""

    def __init__(self, guarded):
        self.guarded, self.n = guarded, 0

    def __call__(self, C):
        self.n += 1
        return self.guarded(C)


# ------------------------------------------------------------------------------------------------ the fold-0 level-0 procedure
def run_fold0(M, factory, FEAT, groups, train, test):
    """F1 run_seed, outer fold 0, level 0 only, via aawf_f3.level0 arm B (= F1 code path, proven identical in tests):
    level0_cross(train, 'inner|0') then fit_detector(det, train, 'sel|0') + score_detector(test).
    factory must already be a FitGuard (or a stub). Returns scores, choices, full-precision AUC tables and the fit count."""
    import numpy as np
    from aawf_f3 import level0 as L0
    F, FU = M["F1"], M["FU"]
    cnt = CountingFactory(factory)
    train, test = np.asarray(train), np.asarray(test)
    with AucRecorder(FU) as rec:
        Zin, ch_in = L0.level0_cross(M, cnt, FEAT, train, groups, f"inner|{OUTER_FOLD}", ARM)
        n_inner = cnt.n
        dets = {d: L0.fit_detector(M, cnt, d, FEAT, train, groups, f"sel|{OUTER_FOLD}", ARM) for d in FU.DETS}
    zout = {}
    for d in FU.DETS:
        for (c, t), s in FU.score_detector(dets[d], FEAT, test).items():
            zout[f"{d}|{c}|{t}"] = np.asarray(s, dtype=np.float64)
    zin = {f"{d}|{c}|{t}": np.asarray(v[train], dtype=np.float64) for d in Zin for (c, t), v in Zin[d].items()}
    labels = [f"inner{c['fold']}|{c['det']}" for c in ch_in] + [f"outer|{d}" for d in FU.DETS]
    cand = [f"{v}|{C}" for v in F.VIEWS for C in F.C_GRID]
    nc = len(cand)
    if len(rec.values) != nc * len(labels):
        raise RuntimeError(f"AUC recorder captured {len(rec.values)} values, expected {nc * len(labels)}")
    tables = {}
    for i, lab in enumerate(labels):
        vals = rec.values[i * nc:(i + 1) * nc]
        m, flag = near_tie(vals)
        tables[lab] = {"auc": dict(zip(cand, vals)), "margin_best_runner_up": m, "near_tie": flag}
    return {"zout": zout, "zin": zin, "recipes_inner": ch_in,
            "recipes_outer": {d: {"view": dets[d]["view"], "C": dets[d]["C"]} for d in FU.DETS},
            "auc_tables": tables, "fits": {"inner": n_inner, "outer": cnt.n - n_inner, "total": cnt.n}}


def blas_microcheck():
    import numpy as np
    rng = np.random.default_rng(20261130)
    X = rng.standard_normal((1900, 768)); w = rng.standard_normal(768)
    a = X @ w; g = X.T @ X; v = X.T @ (X @ w)
    return {k: hashlib.sha256(x.tobytes()).hexdigest() for k, x in (("Xw", a), ("XtX", g), ("XtXw", v))}


def _versions():
    import importlib.metadata as md
    import platform
    return {"python": platform.python_version(), **{k: md.version(k) for k in LOCK_VERSIONS}}


def child(cid, out=OUT):
    """One configuration, in a fresh process started by the orchestrator."""
    t0 = time.time()
    _, kernel, threads = next(c for c in CONFIGS if c[0] == cid)
    res = {"id": cid, "kernel": kernel, "threads": threads, "executable": sys.executable,
           "env": {v: os.environ.get(v) for v in THREAD_VARS + ("OPENBLAS_CORETYPE",)}}
    read_plan_file(out)
    require_probe_approval()                                    # before anything numerical
    import numpy  # noqa: F401  (load numpy's OpenBLAS)
    import scipy.linalg  # noqa: F401  (load scipy's OpenBLAS)
    import sklearn.linear_model  # noqa: F401  (load OpenMP)
    import threadpoolctl
    res["versions"] = _versions()
    import platform
    res["fingerprint"] = {"platform": platform.platform(), "machine": platform.machine(), "processor": platform.processor(),
                          "logical_cpus": os.cpu_count(), "python": sys.version, "python_compiler": platform.python_compiler(),
                          "numpy_config": numpy.show_config(mode="dicts"), "scipy_config": scipy.show_config(mode="dicts")}
    res["threadpools_before"] = verify_threadpools(threadpoolctl.threadpool_info(), kernel, threads)
    bad_env = {v: os.environ.get(v) for v in THREAD_VARS if os.environ.get(v) != str(threads)}
    if os.environ.get("OPENBLAS_CORETYPE") != kernel:
        bad_env["OPENBLAS_CORETYPE"] = os.environ.get("OPENBLAS_CORETYPE")
    ver_bad = {k: v for k, v in LOCK_VERSIONS.items() if res["versions"].get(k) != v}
    if not res["threadpools_before"]["ok"] or bad_env or ver_bad:
        res.update({"status": "INVALID", "reason": {"threadpools": res["threadpools_before"]["problems"], "env": bad_env, "versions": ver_bad}})
        _w(Path(out) / f"config_{cid}.json", res)
        return res
    import numpy as np
    from aawf_f3 import inputs as IN
    res["blas_microcheck"] = blas_microcheck()
    M = K.load_frozen()
    for k, (p, h) in REFERENCES.items():
        if K.sha_file(K.guard_path(K.ROOT / p)) != h:
            res.update({"status": "INVALID", "reason": {"reference_hash": k}})
            _w(Path(out) / f"config_{cid}.json", res)
            return res
    photos = IN.s_photos(); groups = [p["group"] for p in photos]
    tr, te = list(M["F1"].folds(groups, 5, "outer"))[OUTER_FOLD]
    if len(groups) != N_PHOTOS or list(map(int, te)) != FOLD0_TEST_POS or len(tr) != N_TRAIN:
        res.update({"status": "INVALID", "reason": {"fold0": "fold-0 positions differ from the plan"}})
        _w(Path(out) / f"config_{cid}.json", res)
        return res
    FEAT, _, _ = IN.load_s_inputs(SEED)
    guarded = K.FitGuard(M["K9"].make_model, operation=OPERATION)
    try:
        r = run_fold0(M, guarded, FEAT, groups, tr, te)
    except Exception as e:  # noqa: BLE001  (a run error is tier D, recorded)
        res.update({"status": "ERROR", "error": repr(e), "threadpools_after": verify_threadpools(threadpoolctl.threadpool_info(), kernel, threads)})
        _w(Path(out) / f"config_{cid}.json", res)
        return res
    res["threadpools_after"] = verify_threadpools(threadpoolctl.threadpool_info(), kernel, threads)
    np.savez(Path(out) / f"zout_fold0_{cid}.npz", __test_pos=np.asarray(te), **r["zout"])
    np.savez(Path(out) / f"zin_fold0_{cid}.npz", __train_pos=np.asarray(tr), **r["zin"])
    res.update({"status": "DONE" if res["threadpools_after"]["ok"] else "INVALID", "fits": r["fits"],
                "fits_as_expected": r["fits"] == {"inner": EXPECTED["fits_inner"], "outer": EXPECTED["fits_outer"], "total": EXPECTED["fits_per_config"]},
                "recipes_inner": r["recipes_inner"], "recipes_outer": r["recipes_outer"], "auc_tables": r["auc_tables"],
                "zout_sha256": hashlib.sha256((Path(out) / f"zout_fold0_{cid}.npz").read_bytes()).hexdigest(),
                "zin_sha256": hashlib.sha256((Path(out) / f"zin_fold0_{cid}.npz").read_bytes()).hexdigest(),
                "runtime_s": round(time.time() - t0, 1)})
    if res["status"] == "INVALID":
        res["reason"] = {"threadpools_after": res["threadpools_after"]["problems"]}
    _w(Path(out) / f"config_{cid}.json", res)
    return res


def verify(out=OUT):
    """S-scope input hashes and reference hashes, in a fresh process (no fitting)."""
    from aawf_f3 import inputs as IN
    read_plan_file(out)
    r = {"inputs": IN.verify_inputs(), "references": {}}
    for k, (p, h) in REFERENCES.items():
        got = K.sha_file(K.guard_path(K.ROOT / p))
        r["references"][k] = {"path": p, "sha256": got, "ok": got == h}
    r["ok"] = bool(r["inputs"]["ok"] and all(v["ok"] for v in r["references"].values()))
    _w(Path(out) / "inputs_verification.json", r)
    return r


# ------------------------------------------------------------------------------------------------ decision rule (pure)
def classify(ref, probe, ref_recipes, probe_recipes, status="DONE", tol_num=TOL_NUMERICAL, tol_dec=TOL_DECISION):
    """ref, probe: {key: (24,) float64}. recipes: {"inner": [...], "outer": {...}}. -> per-configuration result with tier."""
    import numpy as np
    out = {"status": status}
    if status == "INVALID":
        out["tier"] = "INVALID"; return out
    if status != "DONE":
        out["tier"] = "D"; out["why"] = f"run status {status}"; return out
    keys = sorted(ref)
    out["keys_match"] = sorted(probe) == keys
    if not out["keys_match"]:
        out["tier"] = "D"; out["why"] = "score keys differ"; return out
    R = probe_recipes["inner"] == ref_recipes["inner"] and probe_recipes["outer"] == ref_recipes["outer"]
    a = np.stack([np.asarray(ref[k], dtype=np.float64) for k in keys]); b = np.stack([np.asarray(probe[k], dtype=np.float64) for k in keys])
    nonfinite = int((np.isfinite(a) & ~np.isfinite(b)).sum())
    bits = a.shape == b.shape and a.tobytes() == b.tobytes()
    diff = np.abs(a - b)
    d = float(np.nanmax(diff)) if nonfinite == 0 else float("inf")
    ordk = [bool(np.array_equal(np.argsort(a[i], kind="stable"), np.argsort(b[i], kind="stable"))) for i in range(len(keys))]
    rel = diff / np.maximum(np.abs(a), np.finfo(float).tiny)
    recipe_mism = ([{"which": f"inner{x['fold']}|{x['det']}", "F1": x, "probe": y} for x, y in zip(ref_recipes["inner"], probe_recipes["inner"]) if x != y]
                   + [{"which": f"outer|{dd}", "F1": ref_recipes["outer"][dd], "probe": probe_recipes["outer"].get(dd)}
                      for dd in ref_recipes["outer"] if ref_recipes["outer"][dd] != probe_recipes["outer"].get(dd)])
    out.update({"recipes_equal": bool(R), "recipe_mismatches": recipe_mism, "byte_identical": bool(bits), "max_abs_diff": d,
                "max_rel_diff": float(np.nanmax(rel)) if nonfinite == 0 else float("inf"), "n_values": int(a.size),
                "n_values_differing": int((a != b).sum()), "nonfinite_where_F1_finite": nonfinite, "order_equal_all_keys": all(ordk),
                "keys_with_order_change": [k for k, o in zip(keys, ordk) if not o],
                "max_abs_diff_per_detector": {dd: float(np.nanmax(diff[[i for i, k in enumerate(keys) if k.startswith(dd + "|")]]))
                                              for dd in sorted({k.split("|")[0] for k in keys})} if nonfinite == 0 else None})
    if nonfinite:
        out["tier"], out["why"] = "D", "non-finite value where F1 is finite"
    elif not R:
        out["tier"], out["why"] = "D", "recipe choice differs from F1"
    elif bits:
        out["tier"] = "A"
    elif d <= tol_num:
        out["tier"] = "B"
    elif d <= tol_dec and all(ordk):
        out["tier"] = "C"
    else:
        out["tier"], out["why"] = "D", ("order change" if d <= tol_dec else f"max |diff| {d:.3g} > {tol_dec}")
    return out


def preferred(results, order):
    """results: {id: {"tier": ...}}; order: the fixed preference order. -> (probe outcome tier, preferred id or None)."""
    valid = {i: r["tier"] for i, r in results.items() if r["tier"] in TIER_RANK}
    if not valid:
        tiers = {r["tier"] for r in results.values()}
        return ("D" if "D" in tiers else "INVALID"), None
    best = min(valid.values(), key=TIER_RANK.get)
    return best, next(i for i in order if valid.get(i) == best)


def compare(out=OUT):
    import numpy as np
    P = read_plan_file(out)
    tol = P["tolerances"]
    refs = {k: K.ROOT / v["path"] for k, v in P["references"].items()}
    for k, v in P["references"].items():
        if K.sha_file(refs[k]) != v["sha256"]:
            raise RuntimeError(f"reference hash mismatch: {k}")
    if Path(refs["zout_F1"]).read_bytes() != Path(refs["zout_F2_crosscheck"]).read_bytes():
        raise RuntimeError("F1 and F2 zout_s0 are not byte-identical")
    zf1 = np.load(refs["zout_F1"]); te = np.asarray(P["fold0"]["test_positions"])
    ref = {k: zf1[k][te] for k in zf1.files}
    f0 = [r for r in json.loads(Path(refs["recipes_F1"]).read_text(encoding="utf-8")) if r["fold"] == P["outer_fold"]][0]
    ref_rec = {"inner": f0["recipes_inner"], "outer": f0["recipes_outer"]}
    res, cfg, zo, zi = {}, {}, {}, {}
    for cid in P["run_order"]:
        p = Path(out) / f"config_{cid}.json"
        if not p.exists():
            res[cid] = {"status": "MISSING", "tier": "D", "why": "no output"}; continue
        c = json.loads(p.read_text(encoding="utf-8")); cfg[cid] = c
        if c["status"] == "DONE":
            z = np.load(Path(out) / f"zout_fold0_{cid}.npz")
            if list(z["__test_pos"]) != list(te):
                res[cid] = {"status": "DONE", "tier": "D", "why": "test positions differ"}; continue
            zo[cid] = {k: z[k] for k in z.files if not k.startswith("__")}
            y = np.load(Path(out) / f"zin_fold0_{cid}.npz"); zi[cid] = {k: y[k] for k in y.files if not k.startswith("__")}
            r = classify(ref, zo[cid], ref_rec, {"inner": c["recipes_inner"], "outer": c["recipes_outer"]}, "DONE", tol["numerical"], tol["decision"])
            r["fits_as_expected"] = c.get("fits_as_expected")
            r["near_ties"] = [lab for lab, t in c["auc_tables"].items() if t["near_tie"]]
            r["recipe_mismatch_at_near_tie"] = [m["which"] for m in r.get("recipe_mismatches", []) if m["which"] in r["near_ties"]]
            res[cid] = r
        else:
            res[cid] = classify(None, None, None, None, "INVALID" if c["status"] == "INVALID" else c["status"])
            res[cid]["reason"] = c.get("reason") or c.get("error")

    def same(A, B):
        return sorted(A) == sorted(B) and all(A[k].tobytes() == B[k].tobytes() for k in A)
    done = list(zo)
    agree = {a: {b: {"zout": same(zo[a], zo[b]), "zin": same(zi[a], zi[b]),
                     "auc_tables": cfg[a]["auc_tables"] == cfg[b]["auc_tables"]} for b in done} for a in done}
    outcome, pref = preferred(res, P["preference_order"])
    tied = [i for i in P["preference_order"] if res.get(i, {}).get("tier") == outcome] if pref else []
    immaterial = bool(pref) and all(agree[a][b]["zout"] and agree[a][b]["zin"] and agree[a][b]["auc_tables"] for a in tied for b in tied)
    C = {"plan_sha256": plan_sha256(), "references": P["references"], "per_config": res, "agreement": agree,
         "probe_outcome": outcome, "preferred_config": pref, "configs_in_best_tier": tied, "choice_immaterial": immaterial,
         "microcheck_digests": {i: cfg[i].get("blas_microcheck") for i in cfg},
         "note": "T1 environment probe only: no level-1 model, no T2 result, no freeze"}
    _w(Path(out) / "comparison.json", C)
    md = ["# T1 environment probe: result", "", f"plan sha256 `{plan_sha256()}`", "",
          f"**Probe outcome: tier {outcome}**; preferred configuration: {pref or 'none'}"
          + (" (choice immaterial: tied configurations are bit-identical)" if immaterial else ""), "",
          "| Config | Status | Tier | Recipes equal | Byte-identical | max abs diff | Order equal | Near-ties |", "|---|---|---|---|---|---|---|---|"]
    for cid in P["run_order"]:
        r = res[cid]
        md.append(f"| {cid} | {r.get('status')} | {r['tier']} | {r.get('recipes_equal', '')} | {r.get('byte_identical', '')} | "
                  f"{r.get('max_abs_diff', '')} | {r.get('order_equal_all_keys', '')} | {len(r.get('near_ties', []))} |")
    md += ["", "Tier definitions: " + "; ".join(f"{k}: {v}" for k, v in P["tiers"].items()), "",
           "This is not T2. No T2 result and no freeze were produced."]
    (Path(out) / "PROBE_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return C


# ------------------------------------------------------------------------------------------------ orchestrator (stdlib only)
def _spawn(py, stage, args, env, out):
    boot = ("import sys; sys.path.insert(0, sys.argv[1]); from aawf_f3 import probe as P; "
            "P.main(sys.argv[2:])")
    cmd = [str(py), "-I", "-c", boot, str(PKG_DIR), stage, *args, "--out", str(out)]
    t0 = time.time()
    p = subprocess.run(cmd, env=env, capture_output=True, text=True)
    return {"stage": stage, "args": args, "returncode": p.returncode, "seconds": round(time.time() - t0, 1),
            "stdout_tail": p.stdout[-2000:], "stderr_tail": p.stderr[-4000:],
            "env": {k: env.get(k) for k in THREAD_VARS + ("OPENBLAS_CORETYPE",)}}


def run(py=PREPARED_PY, out=OUT):
    """Orchestrate the whole probe. Requires the approval record; never imports a numerical library."""
    rec = require_probe_approval()
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise RuntimeError(f"{out} already contains outputs; a re-run needs an explicit decision (no silent re-runs)")
    if not Path(py).is_file():
        raise RuntimeError(f"prepared interpreter not found: {py}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "probe_plan.json").write_bytes(plan_bytes())
    (out / "probe_plan.sha256").write_text(plan_sha256())
    log = {"approval": rec, "plan_sha256": plan_sha256(), "orchestrator_python": sys.version, "children": []}
    base = child_env("SkylakeX", 1)
    v = _spawn(py, "verify", [], base, out); log["children"].append(v)
    iv = out / "inputs_verification.json"
    ok = v["returncode"] == 0 and iv.exists() and json.loads(iv.read_text(encoding="utf-8"))["ok"]
    if not ok:
        log["aborted"] = "input/reference verification failed: probe INVALID, no configuration run"
        _w(out / "run_log.json", log)
        return log
    for cid, kernel, threads in CONFIGS:
        log["children"].append(_spawn(py, "child", [cid], child_env(kernel, threads), out))
        _w(out / "run_log.json", log)
    log["children"].append(_spawn(py, "compare", [], child_env("SkylakeX", 1), out))
    log["numerical_libs_in_orchestrator"] = sorted(m for m in ("numpy", "scipy", "sklearn") if m in sys.modules)
    _w(out / "run_log.json", log)
    return log


def main(argv):
    out = OUT
    if "--out" in argv:
        i = argv.index("--out"); out = Path(argv[i + 1]); argv = argv[:i] + argv[i + 2:]
    stage = argv[0] if argv else "plan"
    if stage == "plan":
        print(json.dumps({"plan_sha256": plan_sha256(), "configs": [c[0] for c in CONFIGS], "expected": EXPECTED}, indent=1))
    elif stage == "run":
        run(out=out)
    elif stage == "verify":
        sys.exit(0 if verify(out)["ok"] else 2)
    elif stage == "child":
        child(argv[1], out)
    elif stage == "compare":
        compare(out)
    else:
        raise SystemExit(f"unknown probe stage {stage}")


if __name__ == "__main__":
    main(sys.argv[1:])
