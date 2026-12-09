"""AAWF-F3 Integration Option A (docs/AAWF_F3_INTEGRATION_A_PLAN.md). STEP 1 = IMPLEMENTATION ONLY (approved 2026-12-01): not run.

SOFTWARE INTEGRATION CHECK — SYNTHETIC DATA — NOT F3 EVIDENCE — NO SCIENTIFIC RESULT.

Runs the REAL F3 job code (aawf_f3.pipeline.run_seed_f3 / fit_final_arm, real aawf_r3d9.make_model behind core.FitGuard, the real
frozen F1/F2 level-1 code, the real SD3 propensity factory) on IN-MEMORY SYNTHETIC data, outer fold 0 only (LOGO: its single split),
crop seed 0, in the prepared environment envs/f3_t2_py313 under k-sky_t1. It never imports aawf_f3.inputs, never reads project data,
and never calls evaluate / verdict / status_record / export / replay / freeze: no G1-G10, outcome or verdict is produced.

REQUIRES experiments/aawf_f3/approvals/f3_integration_check.json naming this spec (spec_sha256), the package (package_sha256) and
"configuration": "k-sky_t1" (Step 2; no such record exists). Outputs: data/f3_runs/integration_check/ only (JSON/Markdown).
Every child process installs a file-access audit hook (sys.addaudithook, event 'open') BEFORE importing any numerical library:
opens outside the allow-list, or matching a restricted pattern, are refused.
Processes: run (stdlib orchestrator) -> child <job> ... (fresh -I processes) -> report.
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
from aawf_f3 import probe as PR          # stdlib-level helpers only

ATTEMPT = 2
# Attempt 1 (2026-12-01; record approvals/f3_integration_check.json; spec da3dd91d…) is preserved untouched in INT_ROOT (top-level
# files). Attempt 2 writes ONLY to INT_ROOT/attempt2/ and needs its own record approvals/f3_integration_check_attempt2.json.
OPERATION = "f3_integration_check_attempt2"
INT_ROOT = K.ROOT / "data" / "f3_runs" / "integration_check"
OUT = INT_ROOT / "attempt2"
ATTEMPT1 = {"dir": "data/f3_runs/integration_check", "record": "experiments/aawf_f3/approvals/f3_integration_check.json",
            "record_sha256": "7abec507db826a362d2de3fa1732da32326cf2fe7481f69202a998b4470e68f1",
            "spec_sha256": "da3dd91d5527c213c94c4e3c5e879618e50c787cc833af42d2d0862665528902",
            "result": "INTEGRATION FAIL (job B INVALID at the environment check; 0 fits)"}
BANNER = "SOFTWARE INTEGRATION CHECK — SYNTHETIC DATA — NOT F3 EVIDENCE — NO SCIENTIFIC RESULT"
CONFIG = {"id": "k-sky_t1", "OPENBLAS_CORETYPE": "SkylakeX", "threads": 1}
DATA_SEED = 20261201
N_PHOTOS = 119
GEN_COUNTS = {"pixart_sigma_512": 39, "sd35_medium": 34, "sdxl_base_1_0": 46}     # labels only (mirror the real S counts)
DIMS = {"clip": 512, "dino": 768}
N_MEAS = 17
LOGO_GEN = "sdxl_base_1_0"                                                          # smallest LOGO training set (73 photos)
CROP_SEED = 0
# job -> expected counts: level-0 fits; F2 fit_level1 calls (incl. fit_final); F1 fit_level1 calls; D-AVG calls; G10 Platt records
JOBS = {
    "B": {"kind": "arm", "arm": "B", "fold": 0, "level0": 495, "f2": 5, "f1": 1, "davg": 0, "g10": 5, "note": "B + B-LOFO x4 (level-0 reuse)"},
    "D": {"kind": "arm", "arm": "D", "fold": 0, "level0": 495, "f2": 1, "f1": 1, "davg": 1, "g10": 1},
    "D_half": {"kind": "arm", "arm": "D_half", "fold": 0, "level0": 495, "f2": 1, "f1": 1, "davg": 1, "g10": 1},
    "B_pool": {"kind": "arm", "arm": "B_pool", "fold": 0, "level0": 495, "f2": 1, "f1": 1, "davg": 0, "g10": 1},
    "D_pool": {"kind": "arm", "arm": "D_pool", "fold": 0, "level0": 495, "f2": 1, "f1": 1, "davg": 1, "g10": 1},
    **{f"D-LOFO-{h}": {"kind": "lofo", "family": h, "fold": 0, "level0": 495, "f2": 1, "f1": 0, "davg": 1, "g10": 1} for h in K.FAMILIES},
    f"D-LOGO-{LOGO_GEN}": {"kind": "logo", "arm": "D", "gen": LOGO_GEN, "level0": 495, "f2": 1, "f1": 0, "davg": 1, "g10": 1},
    f"B-LOGO-{LOGO_GEN}": {"kind": "logo", "arm": "B", "gen": LOGO_GEN, "level0": 495, "f2": 1, "f1": 0, "davg": 0, "g10": 1},
    "final_D": {"kind": "final", "arm": "D", "level0": 99, "f2": 1, "f1": 0, "davg": 1, "g10": 1,
                "note": "fit_final_arm on all 119 synthetic photos; its Z_out input is synthetic because only fold 0 is run"},
    "propensity": {"kind": "propensity", "level0": 0, "propensity_fits": 5, "f2": 0, "f1": 0, "davg": 0, "g10": 0},
    "B_repeat": {"kind": "arm", "arm": "B", "fold": 0, "level0": 495, "f2": 5, "f1": 1, "davg": 0, "g10": 5, "note": "determinism repeat of B"},
}
RUN_ORDER = list(JOBS)
TOTALS = {k: sum(j.get(k, 0) for n, j in JOBS.items() if n != "B_repeat") for k in ("level0", "f2", "f1", "davg", "g10", "propensity_fits")}
# what Step 2 actually executes, including the determinism repeat B_repeat (readiness review 2026-12-01)
EXECUTED = {k: sum(j.get(k, 0) for j in JOBS.values()) for k in ("level0", "f2", "f1", "davg", "g10", "propensity_fits")}
DENY_PATTERNS = ["/data/incoming", "aawf_fusion_p1(1)", "frozen_test_split", "/features/c/", "/features/x/", "/features/e/",
                 "/data/colab_runs", "run3_validation", "work_state", "/data/f3_runs/t2", "/data/f3_runs/env_probe", "/data/f3_runs/experiment",
                 "/data/f3_dryrun"]


def spec():
    return {"operation": OPERATION, "banner": BANNER, "plan": "docs/AAWF_F3_INTEGRATION_A_PLAN.md", "configuration": CONFIG,
            "interpreter": "envs/f3_t2_py313/Scripts/python.exe", "lock_versions": PR.LOCK_VERSIONS,
            "synthetic_data": {"seed": DATA_SEED, "n_photos": N_PHOTOS, "ids": "synth:000..synth:118", "generator_labels": GEN_COUNTS, "dims": DIMS,
                               "conditions": K.K_TRAIN + K.K_UNK, "types": {"K_train": ["A", "F", "A1", "V"], "K_unk": ["A", "F"]}, "n_meas": N_MEAS,
                               "stored": False},
            "crop_seed": CROP_SEED, "jobs": JOBS, "run_order": RUN_ORDER, "expected_totals": TOTALS, "executed_counts": EXECUTED,
            "deny_patterns": DENY_PATTERNS,
            "safety_2026_12_01": {
                "A_termination": "the first refused access ends the child immediately (os._exit 3) after writing job_<job>.json (INVALID, refused "
                                 "path, reason, event, job); the parent records INVALID; no retry; the allow-list never changes",
                "B_writes": "every write-mode open and every modifying file event (rename/replace, remove, rmdir, mkdir, truncate, chmod, chown, "
                            "utime, symlink, link, shutil copy/move/rmtree) allowed only inside data/f3_runs/integration_check/ (sole exception: the "
                            "null device, which stores nothing); children start with python -I -B",
                "C_snapshot": "sha256 snapshot of the protected artefacts before the first child and after the last; every difference reported; "
                              "any difference = INTEGRATION FAIL",
                "D_fail_fast": "the run stops after the first job whose status is not DONE (INVALID, ERROR or FAIL); remaining jobs NOT RUN"},
            "not_called": ["evaluate", "verdict", "status_record", "export", "replay", "freeze"],
            "pass_rule": "every job DONE; exact counts; structural checks pass; real-object round trip; B and B_repeat identical; 0 disallowed opens; "
                         "threadpools k-sky_t1 before/after; protected artefacts unchanged",
            "outputs": "data/f3_runs/integration_check/attempt2/ only (JSON / Markdown)",
            "attempt": ATTEMPT, "attempt1_preserved": ATTEMPT1,
            "prefit_sequence": "audit hook -> spec check -> approval -> import numpy, scipy.linalg, sklearn.linear_model -> thread-pool / "
                               "environment / version check -> synthetic data -> job"}


def spec_bytes():
    return json.dumps(spec(), sort_keys=True, indent=1).encode()


def spec_sha256():
    return hashlib.sha256(spec_bytes()).hexdigest()


def _w(p, obj):
    PR._w(p, obj)


# ------------------------------------------------------------------------------------------------ approval (Step 2 only)
def validate_approval(rec):
    from aawf_f3 import f3run as F3
    if rec.get("operation") != OPERATION:
        raise K.FittingNotApproved(f"approval operation must be {OPERATION!r}")
    if rec.get("spec_sha256") != spec_sha256():
        raise K.FittingNotApproved(f"approval spec_sha256 {rec.get('spec_sha256')} != {spec_sha256()}")
    if rec.get("configuration") != CONFIG["id"]:
        raise K.FittingNotApproved(f"approval configuration must be {CONFIG['id']!r}")
    if not F3.PACKAGE.is_file() or rec.get("package_sha256") != K.sha_file(F3.PACKAGE):
        raise K.FittingNotApproved("approval package_sha256 does not match dist/aawf_f3_package.zip")
    if not F3.package_matches_tree()["ok"]:
        raise K.FittingNotApproved("working tree differs from the approved package")
    return rec


def require_approval():
    return validate_approval(K.require_fit_approval(OPERATION))


# ------------------------------------------------------------------------------------------------ file-access audit
def _norm(p):
    return os.path.normcase(os.path.abspath(os.fsdecode(os.fspath(p)))).replace("\\", "/")


def allowed_roots(out=OUT, extra=()):
    roots = {sys.prefix, sys.base_prefix, sys.exec_prefix, os.path.dirname(os.__file__), str(PR.PKG_DIR), str(out),
             str(K.F2_PACKAGE), os.devnull} | set(map(str, extra))       # os.devnull: the null device (opened by some library imports)
    return sorted(_norm(r) for r in roots)


def classify(path, roots):
    """-> (allowed: bool, reason)."""
    p = _norm(path)
    for pat in DENY_PATTERNS:
        if pat.lower() in p.lower():
            return False, f"restricted pattern {pat}"
    for r in roots:
        if p == r or p.startswith(r.rstrip("/") + "/"):
            return True, r
    return False, "outside allow-list"


def classify_write(path, write_root):
    """Writes (and every other modifying file operation) are allowed ONLY inside the integration output folder."""
    p, r = _norm(path), _norm(write_root)
    for pat in DENY_PATTERNS:
        if pat.lower() in p.lower():
            return False, f"restricted pattern {pat}"
    if p == r or p.startswith(r.rstrip("/") + "/"):
        return True, r
    if p == _norm(os.devnull):                     # the null device stores nothing (opened for writing by a library import in the laptop venv)
        return True, "null device"
    return False, "write outside the integration output folder"


_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC
# audit events that modify the file system -> indices of their path arguments (correction B, 2026-12-01)
WRITE_EVENTS = {"os.rename": (0, 1), "os.remove": (0,), "os.rmdir": (0,), "os.mkdir": (0,), "os.truncate": (0,), "os.chmod": (0,),
                "os.chown": (0,), "os.utime": (0,), "os.symlink": (0, 1), "os.link": (0, 1), "shutil.rmtree": (0,), "shutil.copyfile": (1,),
                "shutil.copytree": (1,), "shutil.move": (0, 1), "os.chflags": (0,), "os.lchmod": (0,), "os.lchown": (0,)}
TERMINATE_EXIT_CODE = 3


def _is_write_open(args):
    mode = args[1] if len(args) > 1 else None
    flags = args[2] if len(args) > 2 else None
    if isinstance(mode, str) and any(c in mode for c in "wax+"):
        return True
    return isinstance(flags, int) and bool(flags & _WRITE_FLAGS)


class Audit:
    """sys.addaudithook in a dedicated child process (hooks cannot be removed; installed only in child processes and subprocess tests).
    * reads ('open' events, read mode): allowed only on the allow-list and never on a restricted pattern;
    * writes ('open' in a write / append / create mode, and every event in WRITE_EVENTS): allowed only inside the integration folder;
    * the FIRST refused access terminates the process IMMEDIATELY (correction A): the hook writes job_<job>.json with status INVALID,
      the refused path, reason, event and job, then calls os._exit(3). No library can catch it and continue; nothing is retried and
      the allow-list never changes."""

    def __init__(self, roots, write_root=None, job=None):
        self.roots, self.write_root, self.job = roots, (str(write_root) if write_root else None), job
        self.opens, self.denied, self.terminating = [], [], False

    def _terminate(self, rec):
        self.terminating = True
        self.denied.append(rec)
        if self.write_root and self.job:
            try:
                d = {"job": self.job, "banner": BANNER, "status": "INVALID", "terminated_by_audit": True, "denied": rec,
                     "n_allowed_opens_before": len(self.opens), "exit_code": TERMINATE_EXIT_CODE}
                with open(os.path.join(self.write_root, f"job_{self.job}.json"), "w", encoding="utf-8") as f:
                    f.write(json.dumps(d, indent=1))
                    f.flush()
            except Exception:  # noqa: BLE001  (termination must happen even if the evidence cannot be written)
                pass
        os._exit(TERMINATE_EXIT_CODE)

    def install(self):
        def hook(event, args):
            if self.terminating:
                return
            if event == "open":
                if not args or isinstance(args[0], int) or args[0] is None:
                    return
                if _is_write_open(args):
                    ok, why = classify_write(args[0], self.write_root) if self.write_root else (False, "no write root")
                    kind = "write"
                else:
                    ok, why = classify(args[0], self.roots); kind = "read"
                if ok:
                    self.opens.append(_norm(args[0]))
                else:
                    self._terminate({"event": event, "kind": kind, "path": _norm(args[0]), "mode": str(args[1]) if len(args) > 1 else None,
                                     "reason": why, "job": self.job})
            elif event in WRITE_EVENTS:
                for i in WRITE_EVENTS[event]:
                    if i < len(args) and isinstance(args[i], (str, bytes, os.PathLike)):
                        ok, why = classify_write(args[i], self.write_root) if self.write_root else (False, "no write root")
                        if not ok:
                            self._terminate({"event": event, "kind": "write", "path": _norm(args[i]), "mode": None, "reason": why, "job": self.job})
        sys.addaudithook(hook)
        return self

    def summary(self):
        return {"n_opens": len(self.opens), "distinct": sorted(set(self.opens)), "denied": self.denied, "n_denied": len(self.denied)}


# ------------------------------------------------------------------------------------------------ synthetic data (no fitting)
def synth_data(seed=DATA_SEED, n=N_PHOTOS, dims=None, gen_counts=None):
    """In-memory synthetic S-like inputs with the stored F1/F2 layout. Returns FEAT, MEAS, MEASOP, photos, manifest
    (shape + sha256 of every array). Classes separable but not perfectly; measurements carry a condition-cell signal that is
    independent of the class (so the condition estimator's leakage gate can be passed)."""
    import numpy as np
    dims = dims or DIMS
    gen_counts = gen_counts or GEN_COUNTS
    assert sum(gen_counts.values()) == n
    rng = np.random.default_rng(seed)
    gens = [g for g, c in gen_counts.items() for _ in range(c)]
    order = rng.permutation(n)
    photos = [{"group": f"synth:{i:03d}", "gen": gens[order[i]], "split": "synthetic"} for i in range(n)]
    conds = K.K_TRAIN + K.K_UNK
    cell = {c: (0 if c == "clean" else 1 if any(t in c for t in ("blur", "down", "up")) else 3 if "noise" in c else 2) for c in conds}
    FEAT, MEAS, MEASOP = {}, {}, {}
    for b, d in dims.items():
        base = rng.standard_normal((n, d))                        # photo identity, shared by conditions and types
        shift = rng.standard_normal(d) * (0.9 / np.sqrt(d)) * 3   # class direction (moderate separation)
        cdir = {c: rng.standard_normal(d) * (0.5 / np.sqrt(d)) * 3 for c in conds}
        for v in ("Vg", "Vn"):
            vnoise = 0.05 if v == "Vg" else 0.08
            for c in conds:
                A = base + cdir[c] + rng.standard_normal((n, d)) * (0.6 + vnoise)
                F = base + cdir[c] + shift + rng.standard_normal((n, d)) * (0.6 + vnoise)
                arrs = {"A": A, "F": F}
                if c in K.K_TRAIN:
                    arrs["A1"] = A + rng.standard_normal((n, d)) * 0.3
                    arrs["V"] = A + 0.7 * shift + rng.standard_normal((n, d)) * 0.3
                FEAT.setdefault(c, {}).setdefault(v, {})[b] = arrs
    cell_mu = rng.standard_normal((4, N_MEAS)) * 1.5
    for c in conds:
        MEAS[c] = {t: cell_mu[cell[c]] + rng.standard_normal((n, N_MEAS)) for t in ("A", "F")}       # class-independent
        MEASOP[c] = {t: 0.5 * cell_mu[cell[c]] + rng.standard_normal((n, N_MEAS)) for t in ("A", "F")}
    man = {}
    for c in FEAT:
        for v in FEAT[c]:
            for b in FEAT[c][v]:
                for t, x in FEAT[c][v][b].items():
                    man[f"FEAT|{c}|{v}|{b}|{t}"] = {"shape": list(x.shape), "sha256": hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()}
    for name, D in (("MEAS", MEAS), ("MEASOP", MEASOP)):
        for c in D:
            for t, x in D[c].items():
                man[f"{name}|{c}|{t}"] = {"shape": list(x.shape), "sha256": hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()}
    return FEAT, MEAS, MEASOP, photos, man


def synth_zout(FEAT, photos, seed=DATA_SEED + 1):
    """Synthetic outer out-of-fold level-0 scores for every photo (input of fit_final_arm, because only fold 0 is run)."""
    import numpy as np
    rng = np.random.default_rng(seed)
    n = len(photos); Z = {}
    for d in ("D1", "D2", "D3"):
        Z[d] = {}
        for c in FEAT:
            for t in FEAT[c]["Vg"]["clip"]:
                Z[d][(c, t)] = rng.standard_normal(n) + (1.0 if t in ("F", "V") else 0.0)
    return Z


# ------------------------------------------------------------------------------------------------ job wrappers (fit only via factory)
class Counters:
    """Counts (and times) real level-1 calls by temporarily wrapping module attributes; restores them on exit."""

    def __init__(self, M):
        from aawf_f3 import pipeline as P3
        self.targets = [(M["PL"], "fit_level1", "f2"), (M["FU"], "fit_level1", "f1"), (P3, "d_avg_level1", "davg")]
        self.n = {"f2": 0, "f1": 0, "davg": 0}; self.seconds = {"f2": 0.0, "f1": 0.0, "davg": 0.0}; self.saved = []

    def __enter__(self):
        for mod, name, key in self.targets:
            f0 = getattr(mod, name); self.saved.append((mod, name, f0))

            def wrap(*a, _f0=f0, _key=key, **k):
                t0 = time.perf_counter()
                try:
                    return _f0(*a, **k)
                finally:
                    self.n[_key] += 1; self.seconds[_key] += time.perf_counter() - t0
            setattr(mod, name, wrap)
        return self

    def __exit__(self, *exc):
        for mod, name, f0 in self.saved:
            setattr(mod, name, f0)
        return False


def run_job(M, factory, name, FEAT, MEAS, MEASOP, photos):
    """Run one integration job with the given level-0 factory. -> {"units": {variant: {"rows", "recs", "Z_out", "capture"}},
    "final": ..., "propensity": ...}. Real fitting happens only through `factory` and the frozen level-1 code."""
    from aawf_f3 import pipeline as P3, rows as RW, shortcut as SC
    j = JOBS[name]; groups = [p["group"] for p in photos]; out = {"units": {}, "final": None, "propensity": None}
    if j["kind"] == "arm":
        cap = {}
        r, rc, Z = P3.run_seed_f3(M, factory, FEAT, MEAS, MEASOP, groups, j["arm"], log=lambda *a: None, fold_filter={j["fold"]}, extra=True, capture=cap)
        out["units"][j["arm"]] = {"rows": r, "recs": rc, "Z_out": Z, "capture": cap}
        if j["arm"] == "B":
            for h in K.FAMILIES:
                c2 = {}
                r2, rc2, Z2 = P3.run_seed_f3(M, factory, FEAT, MEAS, MEASOP, groups, "B", log=lambda *a: None, fold_filter={j["fold"]}, exclude_family=h,
                                             level0_from=cap, f1_refs=False, extra=True, capture=c2)
                out["units"][f"B-LOFO-{h}"] = {"rows": r2, "recs": rc2, "Z_out": Z2, "capture": c2}
    elif j["kind"] == "lofo":
        cap = {}
        r, rc, Z = P3.run_seed_f3(M, factory, FEAT, MEAS, MEASOP, groups, "D", log=lambda *a: None, fold_filter={j["fold"]}, exclude_family=j["family"],
                                  f1_refs=False, extra=True, capture=cap)
        out["units"][name] = {"rows": r, "recs": rc, "Z_out": Z, "capture": cap}
    elif j["kind"] == "logo":
        cap = {}
        (tr, te), = RW.logo_outer(photos, j["gen"])
        r, rc, Z = P3.run_seed_f3(M, factory, FEAT, MEAS, MEASOP, groups, j["arm"], log=lambda *a: None, outer=[(tr, te)], salts=P3.logo_salts(j["gen"]),
                                  f1_refs=False, extra=True, capture=cap, forbid_photos=[i for i, p in enumerate(photos) if p["gen"] == j["gen"]])
        out["units"][name] = {"rows": r, "recs": rc, "Z_out": Z, "capture": cap}
    elif j["kind"] == "final":
        out["final"] = P3.fit_final_arm(M, factory, FEAT, MEAS, MEASOP, groups, j["arm"], synth_zout(FEAT, photos))
    elif j["kind"] == "propensity":
        import numpy as np
        meas = {"A": np.asarray(MEAS["clean"]["A"]), "F": np.asarray(MEAS["clean"]["F"])}
        out["propensity"] = SC.fit_propensity(meas, groups, factory, list(M["F1"].folds(groups, 5, "outer")))
    return out


# ------------------------------------------------------------------------------------------------ technical checks (no scientific metric)
def structural_checks(units, photos, M, fold):
    """T3 rules restricted to the produced fold(s): rows exactly once, folds, level-1 isolation and conditions, thresholds by the frozen
    rule, decisions, finiteness, record schema, LOGO isolation."""
    import numpy as np
    from aawf_f3 import evaluate as EVq  # helper functions only (scope_of, methods_of, oof_of); no evaluation is run
    C, groups = M["C"], [p["group"] for p in photos]
    fails, n = [], 0

    def chk(ok, msg):
        nonlocal n
        n += 1
        if not ok:
            fails.append(msg)
    for variant, u in units.items():
        tau_conds = EVq.scope_of(variant)[0]
        if "-LOGO-" in variant:
            g = variant.split("-LOGO-")[1]
            te = {i for i, p in enumerate(photos) if p["gen"] == g}; ef = {0: (set(range(len(photos))) - te, te)}
        else:
            folds = list(M["F1"].folds(groups, 5, "outer")); ef = {fold: (set(map(int, folds[fold][0])), set(map(int, folds[fold][1])))}
        chk(len(u["recs"]) == len(ef), f"{variant}: {len(u['recs'])} fold records, expected {len(ef)}")
        for row, r in zip(u["rows"], u["recs"]):
            o = int(r["fold"]); tr, te = ef[o]
            keys = list(zip(np.asarray(row["pos"]).astype(int).tolist(), np.asarray(row["cond"]).tolist(), np.asarray(row["y"]).astype(int).tolist()))
            chk(len(keys) == len(set(keys)), f"{variant}|f{o}: duplicate rows")
            chk(set(keys) == {(p, c, lab) for p in te for c in K.K_TRAIN + K.K_UNK for lab in (0, 1)}, f"{variant}|f{o}: scored rows differ")
            lr = r["level1_rows"]; lp = np.asarray(lr["pos"], int); lc = np.asarray(lr["cond"]); ly = np.asarray(lr["y"])
            chk(set(lp.tolist()) <= tr, f"{variant}|f{o}: level-1 rows outside training photos")
            chk(set(lc.tolist()) == set(tau_conds) and r.get("tau_conds") == tau_conds, f"{variant}|f{o}: level-1 conditions")
            chk(len(lp) == len(tr) * len(tau_conds) * 2, f"{variant}|f{o}: level-1 row count")
            chk(len(r["recipes_outer"]) == 3 and len(r["recipes_inner"]) == 12, f"{variant}|f{o}: recipes")
            chk(all(k in r for k in ("g10_platt", "level1_oof_single", "thr_single", "salts", "train_photos", "test_photos")), f"{variant}|f{o}: schema")
            if "-LOGO-" in variant:
                chk(not set(r["train_photos"]) & te, f"{variant}: held-out generator photo in training")
            for m in EVq.methods_of(variant):
                oof = np.asarray(EVq.oof_of(r, m), float)
                t05 = r["thr"][m]["ROB05"] if m in ("RF@0.05", "RF") else (r["thr_single"][m]["ROB05"] if m in ("R1", "R2") else r["davg"]["tau05"])
                chk(C.tau_rob(oof, ly, lc, 0.05) == t05, f"{variant}|f{o}: threshold of {m} != frozen rule")
                sc = np.asarray(row["scores"][m], float)
                chk(bool(np.all(np.isfinite(sc))), f"{variant}|f{o}: non-finite {m}")
                chk(bool(np.array_equal(np.asarray(row["dec"][f"{m}|ROB05"]).astype(bool), sc >= t05)), f"{variant}|f{o}: decisions of {m}")
    return {"pass": not fails, "n_checks": n, "failures": fails[:100]}


def real_object_checks(final, FEAT):
    """Pickle round trip of the final models (identical re-scores on the synthetic inputs) and JSON dump completeness."""
    import pickle
    import numpy as np
    from aawf_f3 import export as EX
    back = pickle.loads(pickle.dumps(final, protocol=4))
    same = {}
    for d, h in final["heads"].items():
        b = M_DET.get(d, "clip")
        X = FEAT["clean"][h["view"]][b]["A"]
        same[d] = bool(np.array_equal(h["model"].decision_function(X), back["heads"][d]["model"].decision_function(X)))
    js = json.dumps(EX.model_json(final), default=str)
    return {"pickle_rescore_identical": same, "all_identical": all(same.values()), "json_dump_bytes": len(js),
            "json_has_heads": all(d in json.loads(js)["heads"] for d in final["heads"])}


M_DET = {"D1": "clip", "D2": "dino", "D3": "clip"}


def counts_ok(name, n_level0, counters, units, final, prop_fits=None):
    j = JOBS[name]
    g10 = sum(1 for u in units.values() for r in u["recs"] if "g10_platt" in r) + (1 if final is not None else 0)
    got = {"level0": n_level0, "f2": counters.n["f2"], "f1": counters.n["f1"], "davg": counters.n["davg"], "g10": g10}
    want = {k: j[k] for k in got}
    if j["kind"] == "propensity":
        got["propensity_fits"] = prop_fits; want["propensity_fits"] = j["propensity_fits"]
    return {"got": got, "expected": want, "ok": got == want}


def outputs_digest(res):
    from aawf_f3 import testkit as TK               # canonical digest helper only
    strip = {v: {k: x for k, x in u.items() if k != "capture"} for v, u in res["units"].items()}
    return TK.digest({"units": strip, "propensity": res["propensity"]})


# ------------------------------------------------------------------------------------------------ processes (Step 2 only)
def prefit_environment(res):
    """The child's pre-fit environment sequence (correction of 2026-12-01, Step 2 attempt 1 finding): import numpy, scipy.linalg and
    sklearn.linear_model FIRST (threadpoolctl reports only libraries already loaded), then the k-sky_t1 check of f3run._env_check
    (threadpools: numpy's and SciPy's OpenBLAS SkylakeX / 1 thread, OpenMP 1 thread; environment variables; lock versions).
    Fits nothing and generates no data. Called by child() only after the audit hook is installed (also by the fit-free test)."""
    import numpy  # noqa: F401
    import scipy.linalg  # noqa: F401
    import sklearn.linear_model  # noqa: F401
    from aawf_f3 import f3run as F3
    return F3._env_check(res)


def child(name, out=OUT):
    out = Path(out)
    audit = Audit(allowed_roots(out), write_root=out, job=name).install()     # before any numerical import
    t0 = time.time()
    res = {"job": name, "banner": BANNER, "config": CONFIG, "executable": sys.executable}
    p = out / f"job_{name}.json"
    try:
        if hashlib.sha256((out / "integration_spec.json").read_bytes()).hexdigest() != spec_sha256():
            raise RuntimeError("integration_spec.json differs from the approved specification")
        require_approval()
        ok, why = prefit_environment(res)                  # imports numpy / SciPy / scikit-learn, THEN the thread-pool check
        if not ok:
            res.update({"status": "INVALID", "reason": why}); res["audit"] = audit.summary(); _w(p, res); return res
        import warnings
        import threadpoolctl
        M = K.load_frozen()
        FEAT, MEAS, MEASOP, photos, man = synth_data()
        res["synthetic_manifest_sha256"] = hashlib.sha256(json.dumps(man, sort_keys=True).encode()).hexdigest()
        if name == "B":
            _w(out / "synthetic_data_manifest.json", man)
        j = JOBS[name]
        with warnings.catch_warnings(record=True) as wl, Counters(M) as cn:
            warnings.simplefilter("always")
            if j["kind"] == "propensity":
                real = __import__("aawf_f3.shortcut", fromlist=["x"]).propensity_factory_real(OPERATION)
                nprop = {"n": 0}

                def fac(X, y):
                    nprop["n"] += 1
                    return real(X, y)
                t1 = time.time(); r = run_job(M, fac, name, FEAT, MEAS, MEASOP, photos); n0, npf = 0, nprop["n"]
            else:
                cnt = PR.CountingFactory(K.FitGuard(M["K9"].make_model, operation=OPERATION))
                t1 = time.time(); r = run_job(M, cnt, name, FEAT, MEAS, MEASOP, photos); n0, npf = cnt.n, None
            job_s = time.time() - t1
        res["warnings"] = sorted({f"{w.category.__name__}: {str(w.message)[:200]}" for w in wl})
        res["counts"] = counts_ok(name, n0, cn, r["units"], r["final"], npf)
        res["level1_seconds"] = {k: round(v, 2) for k, v in cn.seconds.items()}
        res["job_seconds"] = round(job_s, 2); res["level0_seconds_est"] = round(job_s - sum(cn.seconds.values()), 2)
        res["level0_seconds_per_fit_est"] = round(res["level0_seconds_est"] / n0, 4) if n0 else None
        res["estimator"] = [{"variant": v, "fold": rr["fold"], "level1_conds": sorted(set(rr["level1_rows"]["cond"]))} for v, u in r["units"].items()
                            for rr in u["recs"]]
        res["estimator_selection"] = {v: [c["level1"].get("est_variant") for c in u["capture"].values()] for v, u in r["units"].items()}
        res["adaptive_ok"] = {v: [bool(c["level1"].get("adaptive_ok")) for c in u["capture"].values()] for v, u in r["units"].items()}
        if r["units"]:
            res["structural"] = structural_checks(r["units"], photos, M, JOBS[name].get("fold", 0))
            res["recs_json_roundtrip"] = all(json.loads(json.dumps(u["recs"], default=float)) is not None for u in r["units"].values())
        if r["final"] is not None:
            res["real_objects"] = real_object_checks(r["final"], FEAT)
        res["outputs_digest"] = outputs_digest(r)
        res["threadpools_after"] = PR.verify_threadpools(threadpoolctl.threadpool_info(), CONFIG["OPENBLAS_CORETYPE"], CONFIG["threads"])
        good = (res["counts"]["ok"] and res["threadpools_after"]["ok"] and res.get("structural", {"pass": True})["pass"]
                and res.get("real_objects", {"all_identical": True})["all_identical"])
        res["status"] = "DONE" if good else "FAIL"
    except Exception as e:  # noqa: BLE001  (recorded as observed; never repaired here)
        res.update({"status": "INVALID" if isinstance(e, PermissionError) else "ERROR", "error": repr(e)})
    res["audit"] = audit.summary(); res["runtime_s"] = round(time.time() - t0, 1)
    if res["audit"]["n_denied"]:
        res["status"] = "INVALID"
    _w(p, res)
    return res


# ------------------------------------------------------------------------------------------------ protected-artefact snapshot (correction C)
SNAPSHOT_GLOBS = ["experiments/aawf_f3/dist/*", "experiments/aawf_f2/dist/*", "experiments/aawf_f3/approvals/*",
                  "experiments/aawf_f3/aawf_f3/*.py", "experiments/aawf_f3/build_f3.py", "experiments/aawf_f3/requirements_pinned.txt",
                  "experiments/aawf_f3/_frozen_cache/**/*", "experiments/review_p2/*.py", "data/f3_runs/t2/*", "data/f3_runs/env_probe/*",
                  "data/f3_dryrun/*", "reports/**/*", "docs/**/*",
                  "data/f3_runs/integration_check/*"]          # attempt-1 evidence (top-level files only; attempt2/ is the new output)
SNAPSHOT_EXCLUDED = ("__pycache__",)
SNAPSHOT_NOTE = ("data/incoming and data/colab_runs are not hashed here (they may hold C/X/E files, which this check never opens); "
                 "their development-scope files are hashed by the integrity checker")


def protected_snapshot(root=K.ROOT, globs=None):
    """sha256 of every protected artefact (packages, approvals, package source, frozen code, T1/T2 outputs, dry run, reports, docs)."""
    root = Path(root); out = {}
    for g in (globs or SNAPSHOT_GLOBS):
        for q in sorted(root.glob(g)):
            if q.is_file() and not any(x in q.parts for x in SNAPSHOT_EXCLUDED):
                out[q.relative_to(root).as_posix()] = K.sha_file(q)
    return out


def snapshot_diff(before, after):
    changed = sorted(k for k in before if k in after and before[k] != after[k])
    return {"changed": changed, "removed": sorted(set(before) - set(after)), "added": sorted(set(after) - set(before)),
            "n_before": len(before), "n_after": len(after), "identical": before == after}


# ------------------------------------------------------------------------------------------------ report and orchestration (corrections A, C, D)
def _job_status(out, name, rc):
    p = Path(out) / f"job_{name}.json"
    if not p.exists():
        return {"status": "ERROR", "error": f"child exited with code {rc} without a job record"}
    j = json.loads(p.read_text(encoding="utf-8"))
    if rc == TERMINATE_EXIT_CODE and j.get("status") != "INVALID":
        j["status"] = "INVALID"
    if rc not in (0, TERMINATE_EXIT_CODE) and j.get("status") == "DONE":
        j["status"] = "ERROR"; j["error"] = f"child exited with code {rc}"
    return j


def report(out=OUT, run_info=None):
    """Technical report. Jobs not run because of fail-fast are listed as NOT RUN; failure evidence (refused path, reason, job, error)
    and the protected-artefact snapshot comparison are included. PASS needs every job DONE, B == B_repeat, zero refusals and an
    identical snapshot."""
    out = Path(out); run_info = run_info or {}
    statuses = run_info.get("statuses", {})
    jobs = {}
    for n in RUN_ORDER:
        p = out / f"job_{n}.json"
        if n in statuses:
            jobs[n] = statuses[n]
        elif p.exists():
            jobs[n] = json.loads(p.read_text(encoding="utf-8"))
        else:
            jobs[n] = {"status": "NOT RUN (fail-fast)" if run_info.get("stopped_after") else "MISSING"}
    det = {"B_digest": jobs["B"].get("outputs_digest"), "B_repeat_digest": jobs["B_repeat"].get("outputs_digest")}
    det["identical"] = bool(det["B_digest"]) and det["B_digest"] == det["B_repeat_digest"]
    _w(out / "determinism_check.json", det)
    _w(out / "real_objects_check.json", jobs["final_D"].get("real_objects", {"missing": True}))
    denials = [{"job": n, **(j.get("denied") or {})} for n, j in jobs.items() if j.get("terminated_by_audit")]
    denials += [{"job": n, **d} for n, j in jobs.items() for d in ((j.get("audit") or {}).get("denied") or [])]
    _w(out / "audit_opens.json", {"per_job": {n: j.get("audit") for n, j in jobs.items()}, "refused": denials})
    snap = run_info.get("snapshot_diff")
    passed = (all(j.get("status") == "DONE" for j in jobs.values()) and det["identical"] and not denials
              and bool(snap) and snap.get("identical", False))
    failed = [n for n, j in jobs.items() if j.get("status") != "DONE" and not str(j.get("status")).startswith(("NOT RUN", "MISSING"))]
    lines = [f"# {BANNER}", "", f"spec `{spec_sha256()}` | configuration {CONFIG['id']} | synthetic seed {DATA_SEED}", "",
             f"**Integration result (technical only): {'INTEGRATION PASS' if passed else 'INTEGRATION FAIL'}**", ""]
    if run_info.get("stopped_after"):
        lines += [f"**Fail-fast: the run stopped after job `{run_info['stopped_after']}` (status {jobs[run_info['stopped_after']].get('status')}); "
                  "the remaining jobs were not run.**", ""]
    lines += ["| Job | Status | level-0 got/exp | F2 / F1 / D-AVG / G10 got | structural | warnings | seconds |", "|---|---|---|---|---|---|---|"]
    for n, j in jobs.items():
        c = (j.get("counts") or {}).get("got", {}); e = (j.get("counts") or {}).get("expected", {})
        lines.append(f"| {n} | {j.get('status')} | {c.get('level0')}/{e.get('level0')} | {c.get('f2')} / {c.get('f1')} / {c.get('davg')} / {c.get('g10')} | "
                     f"{(j.get('structural') or {}).get('pass', '—')} | {len(j.get('warnings', []))} | {j.get('job_seconds')} |")
    lines += ["", "## Failure evidence", ""]
    if not failed and not denials:
        lines.append("none")
    for d in denials:
        lines.append(f"- REFUSED ACCESS — job `{d.get('job')}`: {d.get('kind')} `{d.get('path')}` (event {d.get('event')}, mode {d.get('mode')}): {d.get('reason')}")
    for n in failed:
        j = jobs[n]
        lines.append(f"- job `{n}`: status {j.get('status')}" + (f"; error {j.get('error')}" if j.get("error") else "")
                     + (f"; reason {j.get('reason')}" if j.get("reason") else ""))
    lines += ["", "## Protected-artefact snapshot (before vs after)", ""]
    if snap:
        lines.append(f"{snap['n_before']} files before, {snap['n_after']} after; identical: {snap['identical']}")
        for k in ("changed", "removed", "added"):
            lines += [f"- {k.upper()}: {f}" for f in snap[k]]
        lines.append(SNAPSHOT_NOTE)
    else:
        lines.append("snapshot comparison missing")
    lines += ["", f"Determinism (B vs B_repeat): {det['identical']}", "No G1-G10, outcome or verdict was computed. Nothing here is F3 evidence."]
    (out / "INTEGRATION_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"pass": passed, "jobs": {n: j.get("status") for n, j in jobs.items()}, "determinism": det, "denials": denials,
            "stopped_after": run_info.get("stopped_after"), "snapshot_identical": bool(snap) and snap.get("identical", False)}


def orchestrate(out, spawn, order=None, snapshot=protected_snapshot):
    """Fail-fast orchestration (correction D): snapshot before -> one child per job (spawn(name) -> return code) -> stop after the
    FIRST job whose status is not DONE (INVALID, ERROR or FAIL) -> snapshot after -> comparison -> report. Nothing is retried."""
    out = Path(out); order = order or RUN_ORDER
    log = {"banner": BANNER, "spec_sha256": spec_sha256(), "children": [], "stopped_after": None}
    before = snapshot(); _w(out / "snapshot_before.json", before)
    statuses = {}
    for name in order:
        t0 = time.time()
        rc = spawn(name)
        j = _job_status(out, name, rc)
        statuses[name] = j
        log["children"].append({"job": name, "returncode": rc, "status": j.get("status"), "seconds": round(time.time() - t0, 1)})
        _w(out / "run_log.json", log)
        if j.get("status") != "DONE":
            log["stopped_after"] = name
            break
    after = snapshot(); _w(out / "snapshot_after.json", after)
    diff = snapshot_diff(before, after); _w(out / "snapshot_diff.json", diff)
    log["summary"] = report(out, {"statuses": statuses, "stopped_after": log["stopped_after"], "snapshot_diff": diff})
    _w(out / "run_log.json", log)
    return log


def child_command(py, name, out):
    """Every child: isolated mode (-I) and NO bytecode writes (-B; correction B)."""
    boot = "import sys; sys.path.insert(0, sys.argv[1]); from aawf_f3 import integration as I; I.main(sys.argv[2:])"
    return [str(py), "-I", "-B", "-c", boot, str(PR.PKG_DIR), "child", name, "--out", str(out)]


def run(py=PR.PREPARED_PY, out=OUT):
    """Orchestrate the integration check (Step 2 only). Requires approvals/f3_integration_check.json; stdlib only."""
    rec = require_approval()
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise RuntimeError(f"{out} already contains outputs; a re-run needs an explicit decision")
    if not Path(py).is_file():
        raise RuntimeError(f"prepared interpreter not found: {py}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "integration_spec.json").write_bytes(spec_bytes()); (out / "integration_spec.sha256").write_text(spec_sha256())
    env = PR.child_env(CONFIG["OPENBLAS_CORETYPE"], CONFIG["threads"])
    stderr = {}

    def spawn(name):
        pr = subprocess.run(child_command(py, name, out), env=env, capture_output=True, text=True)
        stderr[name] = pr.stderr[-3000:]
        return pr.returncode
    log = orchestrate(out, spawn)
    log["approval"] = rec; log["orchestrator_python"] = sys.version; log["stderr_tails"] = stderr
    log["numerical_libs_in_orchestrator"] = sorted(m for m in ("numpy", "scipy", "sklearn") if m in sys.modules)
    _w(out / "run_log.json", log)
    return log


def main(argv):
    out = OUT
    if "--out" in argv:
        i = argv.index("--out"); out = Path(argv[i + 1]); argv = argv[:i] + argv[i + 2:]
    stage = argv[0] if argv else "spec"
    if stage == "spec":
        print(json.dumps({"spec_sha256": spec_sha256(), "expected_totals": TOTALS}, indent=1))
    elif stage == "run":
        run(out=out)
    elif stage == "child":
        child(argv[1], out)
    elif stage == "report":
        report(out)
    else:
        raise SystemExit(f"unknown integration stage {stage}")


if __name__ == "__main__":
    main(sys.argv[1:])
