"""AAWF-F3 automated tests. NO model is fitted and NO project feature is loaded:
  * level-0 code paths run with a FIT-FREE stub model whose decision function is a deterministic hash of its training rows
    (it learns nothing; it only makes the output sensitive to exactly which rows, in which order, were used);
  * all data are small synthetic arrays;
  * tests that would call level-1 code (Platt / condition-estimator logistic fits, even on synthetic data) are NOT run here;
    they are listed as skipped and need separate approval.
Run:  .venv/Scripts/python.exe -m aawf_f3.tests_f3   (from experiments/aawf_f3)
"""
from __future__ import annotations

import hashlib
import sys
import traceback
from pathlib import Path

import numpy as np

from aawf_f3 import core as K


# ------------------------------------------------------------------------------------------------ fit-free stub
class StubModel:
    def __init__(self, C):
        self.C = C

    def fit(self, X, y, **kw):
        h = hashlib.sha256(np.ascontiguousarray(X).tobytes() + np.ascontiguousarray(y).tobytes() + repr(self.C).encode()
                           + (np.ascontiguousarray(kw.get("logisticregression__sample_weight", np.zeros(0))).tobytes())).digest()
        self.w = np.frombuffer((h * (X.shape[1] // 32 + 1))[:X.shape[1]], dtype=np.uint8).astype(float) - 127.5
        return self

    def decision_function(self, X):
        return np.asarray(X) @ self.w


def stub_factory(C):
    return StubModel(C)


stub_factory.is_stub = True


def synth(n=24, d=8, seed=0):
    rng = np.random.default_rng(seed)
    groups = [f"coco:{1000 + i}" for i in range(n)]
    FEAT = {}
    for c in K.K_TRAIN + K.K_UNK:
        for v in ("Vg", "Vn"):
            for b in ("clip", "dino"):
                types = ("A", "F", "A1", "V") if c in K.K_TRAIN else ("A", "F")
                FEAT.setdefault(c, {}).setdefault(v, {})[b] = {t: rng.standard_normal((n, d)) + (0.5 if t in ("F", "V") else 0) for t in types}
    return FEAT, groups


# ------------------------------------------------------------------------------------------------ tests
def t_frozen_code_loaded():
    M = K.load_frozen()
    assert all(K.F2_PACKAGE_SHA256[:12] in m.__file__ for m in M.values())


def t_config_and_criteria():
    c = K.CRITERIA
    assert c["G1"]["min_mean_delta_min_tpr"] == 0.10 and c["G1"]["every_seed_min_delta"] == 0.05 and c["G1"]["holm_H1"]
    assert c["G2"] == {"max_mean_wfpr": 0.10, "max_seed_wfpr": 0.125, "max_mean_increase": 0.08}
    assert c["G3"]["clean_auc_ni_margin"] == -0.02
    assert K.COMPARATOR == "RF@0.05" and K.OPERATING_POINT == "ROB05"
    assert K.config_sha256() == K.config_sha256()
    assert set(K.K_TRAIN).isdisjoint(K.K_UNK)


def t_guards():
    M = K.load_frozen()
    # P1 fix (2026-11-30): approvals/t2_reproduction.json exists since the approved T2 run, so the block is shown for an operation
    # without a record (f3_experiment: none exists) and, for t2_reproduction, with the record simulated as absent.
    try:
        K.FitGuard(M["K9"].make_model, operation="f3_experiment"); raise AssertionError("real factory not blocked (f3_experiment)")
    except K.FittingNotApproved:
        pass
    saved = K.require_fit_approval
    K.require_fit_approval = _deny_approval
    try:
        K.FitGuard(M["K9"].make_model, operation="t2_reproduction"); raise AssertionError("real factory not blocked")
    except K.FittingNotApproved:
        pass
    finally:
        K.require_fit_approval = saved
    K.FitGuard(stub_factory)                                   # stubs allowed
    for p in (K.REFUSED_DIRS[0] / "x.json", K.F1_DIR / "features" / "C" / "a.npz", K.F1_DIR / "features" / "X" / "a.npz", K.F2_DIR / "X_results.json"):
        try:
            K.guard_path(p); raise AssertionError(f"not refused: {p}")
        except PermissionError:
            pass
    K.guard_path(K.F1_DIR / "features" / "S" / "clean__s0.npz")
    for bad in ("webp", "blur1.0", "social_x"):
        try:
            K.check_condition(bad); raise AssertionError(bad)
        except ValueError:
            pass


def t_level0_clean_equals_F1():
    """T1 logic on synthetic data: F3 arm B (clean rows, F1 objective) reproduces the frozen F1 level-0 code exactly (stub)."""
    from aawf_f3 import level0 as L0
    M = K.load_frozen()
    FEAT, groups = synth()
    orig = M["K9"].make_model
    M["K9"].make_model = stub_factory
    try:
        idx = np.arange(len(groups))[:20]
        Zf1, ch1 = M["FU"].level0_cross(FEAT, idx, groups, "inner|0")
        Zf3, ch3 = L0.level0_cross(M, stub_factory, FEAT, idx, groups, "inner|0", "B")
        assert ch1 == ch3, "recipe choices differ"
        for d in Zf1:
            for key in Zf1[d]:
                assert np.array_equal(Zf1[d][key], Zf3[d][key], equal_nan=True), (d, key)
        d1 = M["FU"].fit_detector("D1", FEAT, idx, groups, "sel|0"); d3 = L0.fit_detector(M, stub_factory, "D1", FEAT, idx, groups, "sel|0", "B")
        assert (d1["view"], d1["C"]) == (d3["view"], d3["C"]) and np.array_equal(d1["model"].w, d3["model"].w)
    finally:
        M["K9"].make_model = orig


def t_level0_D_rows():
    from aawf_f3 import level0 as L0
    M = K.load_frozen()
    FEAT, groups = synth()
    idx = np.arange(10)
    X, y, w = L0.training_rows(M, "TF", FEAT, "Vg", "clip", idx, groups, K.ARMS["D"]["train_conds"])
    assert X.shape[0] == 10 * 10 * 2 and w is None and (y == 1).sum() == (y == 0).sum()
    Xc, yc, _ = L0.training_rows(M, "TF", FEAT, "Vg", "clip", idx, groups, ["clean"])
    assert np.array_equal(X[:len(Xc)], Xc)                      # clean block first, identical to F1 rows
    _, _, wh = L0.training_rows(M, "TF", FEAT, "Vg", "clip", idx, groups, K.ARMS["D_half"]["train_conds"], 0.5)
    assert abs(wh[:20].sum() - 0.5 * 20) < 1e-12 and abs(wh[20:].sum() - 0.5 * 20) < 1e-9
    for bad in (["blur0.6"], ["webp"]):
        try:
            L0.training_rows(M, "TF", FEAT, "Vg", "clip", idx, groups, bad); raise AssertionError(bad)
        except ValueError:
            pass
    d3 = L0.fit_detector(M, stub_factory, "D3", FEAT, idx, groups, "sel|0", "D")
    assert d3["train_conds"] == ["clean"]                       # aligned CLIP stays clean-trained in every arm
    d1 = L0.fit_detector(M, stub_factory, "D1", FEAT, idx, groups, "sel|0", "D")
    assert d1["train_conds"] == K.K_TRAIN


def t_fit_plan_isolation():
    from aawf_f3 import rows as RW
    _, groups = synth(n=40)
    for arm in K.ARMS:
        p = RW.plan_arm(groups, arm)
        assert not p["checks_failed"], p["checks_failed"][:3]
    p = RW.plan_arm(groups, "D", exclude_family="blur")
    assert all(not set(f["conds"]) & set(K.FAMILIES["blur"]) for f in p["fits"] if f["det"] in K.DA_DETECTORS)
    photos = [{"group": g, "gen": K.TRAIN_GENS[i % 3]} for i, g in enumerate(groups)]
    (tr, te), = RW.logo_outer(photos, K.TRAIN_GENS[0])
    assert not set(tr) & set(te) and all(photos[i]["gen"] == K.TRAIN_GENS[0] for i in te)


def t_tau_rules():
    from aawf_f3 import t2 as T2, metrics as MT
    M = K.load_frozen()
    rng = np.random.default_rng(3)
    for _ in range(50):
        n = int(rng.integers(30, 200))
        s = np.round(rng.standard_normal(n), int(rng.integers(1, 4)))          # include ties
        y = rng.integers(0, 2, n); cond = rng.choice(K.K_TRAIN, n)
        for a in (0.05, 0.10):
            if not ((y == 0) & np.isin(cond, K.K_TRAIN)).any():
                continue
            ref = M["C"].tau_rob(s, y, cond, a)
            assert T2.tau_independent(s, y, cond, a) == ref
            assert MT.rob_tau({"pos": np.arange(n), "cond": cond, "y": y, "oof": s}, None, a) == ref
    sc = rng.standard_normal(500); tau = 0.7
    lo, hi = T2.decision_interval(sc, sc >= tau)
    assert lo < tau <= hi and hi - lo > 0          # decisions bound tau; any value in (lo, hi] gives the same decisions


def t_check_T2_logic():
    from aawf_f3 import t2 as T2
    rng = np.random.default_rng(5)
    rows, recs, flat = [], [], {}
    n = 60
    pos = np.repeat(np.arange(n), 4); cond = np.tile(["clean", "blur0.8", "clean", "blur0.8"], n); y = np.tile([0, 0, 1, 1], n)
    fold = pos % 5
    s05, s10 = rng.standard_normal(len(pos)), rng.standard_normal(len(pos))
    targets = {"flat": {"pos": pos, "cond": cond, "y": y, "fold": fold, "scores|RF@0.05": s05, "scores|RF": s10},
               "weights": {}, "thr_ROB10": {}, "metrics": {k: {"K_train": {"TP": 1, "FP": 1, "TN": 1, "FN": 1, "per_condition": {}},
                                                                "K_unk": {"TP": 0, "FP": 0, "TN": 0, "FN": 0}} for k in K.REFERENCE_KEYS}}
    for o in range(5):
        lp = rng.integers(0, n, 80); lc = rng.choice(["clean", "blur0.8"], 80); ly = rng.integers(0, 2, 80)
        oof = {m: rng.standard_normal(80) for m in ("RF@0.05", "RF")}
        thr = {m: {"ROB05": T2.tau_independent(oof[m], ly, lc, 0.05, ["clean", "blur0.8"]),
                   "ROB10": T2.tau_independent(oof[m], ly, lc, 0.10, ["clean", "blur0.8"])} for m in oof}
        # monkeypatch K_TRAIN-free independent rule: use the same condition list in the check below
        recs.append({"fold": o, "weights": {"RF@0.05": [0.05, 0.95], "RF": [0.15, 0.85]}, "thr": thr,
                     "level1_oof": {m: oof[m].tolist() for m in oof}, "level1_rows": {"pos": lp.tolist(), "cond": lc.tolist(), "y": ly.tolist()}})
        targets["weights"][o] = {"RF@0.05": [0.05, 0.95], "RF": [0.15, 0.85]}
        targets["thr_ROB10"][o] = {m: thr[m]["ROB10"] for m in thr}
    for m, key in (("RF@0.05", "dec|RF@0.05|ROB05"), ("RF", "dec|RF|ROB05")):
        tau_row = np.array([recs[f]["thr"][m]["ROB05"] for f in fold])
        targets["flat"][key] = targets["flat"][f"scores|{m}"] >= tau_row
    tau10 = np.array([recs[f]["thr"]["RF"]["ROB10"] for f in fold]); targets["flat"]["dec|RF|ROB10"] = s10 >= tau10
    flat_new = {k: v.copy() for k, v in targets["flat"].items()}
    saved = K.K_TRAIN
    try:
        K.K_TRAIN = ["clean", "blur0.8"]
        r = T2.check_T2(0, recs, flat_new, targets["metrics"], targets)
        assert r["status"].startswith("PASS (bit-exact)"), r
        flat_new["scores|RF"] = flat_new["scores|RF"] + 1e-12
        r = T2.check_T2(0, recs, flat_new, targets["metrics"], targets)
        assert "decision level" in r["status"], r
        flat_new["dec|RF|ROB10"] = ~flat_new["dec|RF|ROB10"]
        assert T2.check_T2(0, recs, flat_new, targets["metrics"], targets)["status"].startswith("FAIL")
    finally:
        K.K_TRAIN = saved


def t_metrics_and_verdict():
    from aawf_f3 import metrics as MT, verdict as VD
    rng = np.random.default_rng(7)
    n = 60

    def rec(shift_auth, sep):
        pos = np.repeat(np.arange(n), len(K.K_TRAIN) * 2); cond = np.tile(np.repeat(K.K_TRAIN, 2), n); y = np.tile([0, 1], n * len(K.K_TRAIN))
        sh = np.array([shift_auth if c == "blur0.8" else 0 for c in cond])
        s = rng.standard_normal(len(pos)) + np.where(y == 1, sep, sh)
        fold = pos % 5
        folds = {}
        for o in range(5):
            m = fold != o
            folds[o] = {"pos": pos[m], "cond": cond[m], "y": y[m], "oof": s[m] + rng.normal(0, 0.1, m.sum())}
        return {"test": {"pos": pos, "cond": cond, "y": y, "score": s, "fold": fold}, "folds": folds}
    rb, rd = rec(1.0, 2.5), rec(0.3, 2.5)
    sb, sd = MT.summary(rb), MT.summary(rd)
    assert sb["increase"] >= 0 and abs(sb["increase"] - max(sb["fpr"][c] - sb["fpr"]["clean"] for c in K.K_TRAIN)) < 1e-12
    assert sb["wfpr"] == max(sb["fpr"].values()) and sb["min_tpr"] == min(sb["tpr"].values())
    boot = MT.boot_delta_min_tpr({0: rb}, {0: rd}, n, B=30)
    assert boot.shape == (30,)
    assert MT.holm({"H1": 0.001, "H2": 0.04, "H3": 0.03, "H4": 0.5}) == {"H1": True, "H3": False, "H2": False, "H4": False}
    assert abs(MT.weighted_tau(np.arange(100.0), np.ones(100), 0.05) - np.nextafter(94.0, np.inf)) == 0
    G = {"G1": VD.g1([0.2, 0.15, 0.12], np.full(100, 0.1), True), "G2": VD.g2([0.05, 0.06, 0.07], [0.03, 0.04, 0.05]),
         "G3": VD.g3(np.full(100, -0.01), [-0.01, 0, 0.01])}
    lab = VD.comparator_label(VD.T2_FINAL_DECISION)                     # P1: the comparator label is now a required argument
    assert VD.verdict(True, G, comparator_label=lab)["verdict"] == "DEGRADATION-AWARE TRAINING SUPPORTED"
    G["G2"] = VD.g2([0.05, 0.06, 0.07], [0.09, 0.09, 0.09])          # increase clause fails
    assert VD.verdict(True, G, comparator_label=lab)["verdict"].startswith("PARTIAL")
    G["G1"] = VD.g1([0.2, 0.15, 0.04], np.full(100, 0.1), True)        # every-seed clause fails
    assert VD.verdict(True, G, comparator_label=lab)["verdict"] == "NOT SUPPORTED"
    assert VD.verdict(False, G, comparator_label=lab)["verdict"] == "NOT EVALUABLE"
    v = VD.verdict(True, {"G1": VD.g1([0.2] * 3, np.full(9, 0.1), True), "G2": VD.g2([0.05] * 3, [0.03] * 3), "G3": VD.g3(np.zeros(9), [0] * 3)},
                   {"G8": False, "G9": False}, True, ["DINOv2"], comparator_label=lab)
    assert "GAIN NOT SHOWN FOR DINOv2" in v["qualifiers"] and "SELECTION-SENSITIVE" in v["qualifiers"]


def _deny_approval(operation):
    raise K.FittingNotApproved(f"(test) approval for '{operation}' simulated as absent")


# ------------------------------------------------------------------------------------------------ T1 probe tests (no fitting)
import contextlib


@contextlib.contextmanager
def no_real_fit():
    """Any real scikit-learn fit inside this block raises: proves that the probe tests fit nothing."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    saved = (LogisticRegression.fit, StandardScaler.fit)

    def boom(*a, **k):
        raise AssertionError("a real scikit-learn model was fitted during the probe tests")
    LogisticRegression.fit = boom; StandardScaler.fit = boom
    try:
        yield
    finally:
        LogisticRegression.fit, StandardScaler.fit = saved


def t_probe_plan_matches_doc():
    from aawf_f3 import probe as P
    assert P.CONFIGS == [("k-sky_t1", "SkylakeX", 1), ("k-has_t1", "Haswell", 1), ("k-sky_t2", "SkylakeX", 2),
                         ("k-has_t2", "Haswell", 2), ("k-sky_t8", "SkylakeX", 8), ("k-has_t8", "Haswell", 8)]
    pl = P.plan()
    assert pl["run_order"] == pl["preference_order"] == [c[0] for c in P.CONFIGS]
    assert pl["tolerances"] == {"numerical": 1e-9, "decision": 1e-6, "near_tie": 1e-8}
    assert P.EXPECTED["fits_inner"] == 4 * 3 * (4 * 8 + 1) == 396 and P.EXPECTED["fits_outer"] == 3 * 33 == 99
    assert P.EXPECTED["fits_per_config"] == 495 and P.EXPECTED["fits_total"] == 6 * 495
    assert P.EXPECTED["zout_values"] == 168 * 24 and len(P.FOLD0_TEST_POS) == 24 and P.N_TRAIN + P.N_TEST == 119
    assert P.SEED == 0 and P.OUTER_FOLD == 0 and P.ARM == "B"
    assert set(P.THREAD_VARS) == {"OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"}
    assert P.REFERENCES["zout_F1"][1] == P.REFERENCES["zout_F2_crosscheck"][1]
    assert P.plan_sha256() == P.plan_sha256() and len(P.plan_sha256()) == 64
    assert P.OUT == K.ROOT / "data" / "f3_runs" / "env_probe"


def t_probe_orchestrator_stdlib_only():
    import subprocess
    from aawf_f3 import probe as P
    code = ("import sys; sys.path.insert(0, sys.argv[1]); from aawf_f3 import probe as P, runner as R; P.plan_sha256(); "
            "print(sorted(m for m in ('numpy', 'scipy', 'sklearn') if m in sys.modules))")
    r = subprocess.run([sys.executable, "-I", "-c", code, str(P.PKG_DIR)], capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.strip() == "[]", (r.stdout, r.stderr[-500:])


def t_probe_blocked_without_approval():
    import tempfile
    from aawf_f3 import probe as P
    M = K.load_frozen()
    real_require = K.require_fit_approval              # simulate 'no approval record' regardless of repository state
    K.require_fit_approval = _deny_approval
    try:
        existed = P.OUT.exists()
        for call in (P.run, P.require_probe_approval, lambda: K.FitGuard(M["K9"].make_model, operation="t1_env_probe")):
            try:
                call(); raise AssertionError("probe not blocked")
            except K.FittingNotApproved:
                pass
        assert P.OUT.exists() == existed                     # run() created nothing
        with tempfile.TemporaryDirectory() as d:             # a child with a valid plan file still refuses before any data/fit
            (Path(d) / "probe_plan.json").write_bytes(P.plan_bytes()); (Path(d) / "probe_plan.sha256").write_text(P.plan_sha256())
            try:
                P.child("k-sky_t1", d); raise AssertionError("child not blocked")
            except K.FittingNotApproved:
                pass
            assert sorted(x.name for x in Path(d).iterdir()) == ["probe_plan.json", "probe_plan.sha256"]
            (Path(d) / "probe_plan.json").write_bytes(P.plan_bytes() + b" ")
            try:
                P.read_plan_file(d); raise AssertionError("altered plan accepted")
            except RuntimeError:
                pass
        saved = K.require_fit_approval                       # an approval naming a different plan is refused
        try:
            K.require_fit_approval = lambda op: {"operation": op, "approved_by": "x", "date": "x", "plan_sha256": "0" * 64}
            try:
                P.require_probe_approval(); raise AssertionError("wrong plan hash accepted")
            except K.FittingNotApproved:
                pass
            K.require_fit_approval = lambda op: {"operation": op, "approved_by": "x", "date": "x", "plan_sha256": P.plan_sha256()}
            assert P.require_probe_approval()["plan_sha256"] == P.plan_sha256()
        finally:
            K.require_fit_approval = saved
    finally:
        K.require_fit_approval = real_require


def t_probe_fold0_procedure_stub():
    """The probe's fold-0 procedure on synthetic data with the fit-free stub: exact fit counts, 15 recipes, 15 x 8 full-precision AUC
    tables, and identity with the frozen F1 code path (level0_cross + fit_detector + score_detector)."""
    from aawf_f3 import probe as P
    M = K.load_frozen(); F, FU = M["F1"], M["FU"]
    FEAT, groups = synth(n=40)
    tr, te = list(F.folds(groups, 5, "outer"))[0]
    with no_real_fit():
        try:                                             # the guard itself works: a real fit attempt is stopped before fitting
            M["K9"].make_model(1.0).fit(np.zeros((4, 2)), np.array([0, 1, 0, 1])); raise RuntimeError("guard inactive")
        except AssertionError:
            pass
        r = P.run_fold0(M, K.FitGuard(stub_factory), FEAT, groups, tr, te)
        assert r["fits"] == {"inner": 396, "outer": 99, "total": 495}, r["fits"]
        assert len(r["recipes_inner"]) == 12 and len(r["recipes_outer"]) == 3 and len(r["auc_tables"]) == 15
        assert all(len(t["auc"]) == 8 for t in r["auc_tables"].values())
        orig = M["K9"].make_model
        M["K9"].make_model = stub_factory
        try:
            Zin, ch = FU.level0_cross(FEAT, tr, groups, "inner|0")
            dets = {d: FU.fit_detector(d, FEAT, tr, groups, "sel|0") for d in FU.DETS}
        finally:
            M["K9"].make_model = orig
    assert ch == r["recipes_inner"]
    assert {d: {"view": dets[d]["view"], "C": dets[d]["C"]} for d in FU.DETS} == r["recipes_outer"]
    for d in FU.DETS:
        assert {k: round(v, 4) for k, v in r["auc_tables"][f"outer|{d}"]["auc"].items()} == dets[d]["table"]
        for (c, t), s in FU.score_detector(dets[d], FEAT, te).items():
            assert np.array_equal(s, r["zout"][f"{d}|{c}|{t}"])
        for key, v in Zin[d].items():
            assert np.array_equal(v[np.asarray(tr)], r["zin"][f"{d}|{key[0]}|{key[1]}"])
    assert FU._auc.__name__ != "rec"                     # recorder removed after use


def t_probe_decision_rule():
    from aawf_f3 import probe as P
    rng = np.random.default_rng(11)
    keys = [f"D{i % 3 + 1}|c{i}|A" for i in range(168)]
    ref = {k: rng.standard_normal(24) for k in keys}
    rec = {"inner": [{"fold": j, "det": d, "view": "Vg", "C": 0.1} for j in range(4) for d in ("D1", "D2", "D3")],
           "outer": {d: {"view": "Vn", "C": 1.0} for d in ("D1", "D2", "D3")}}

    def cp(f=None):
        p = {k: v.copy() for k, v in ref.items()}
        if f:
            f(p)
        return p

    def small(p):
        p[keys[0]][0] += 1e-12

    def mid(p):
        p[keys[1]][int(np.argmax(ref[keys[1]]))] += 5e-8          # the maximum moves up: order unchanged

    def big(p):
        p[keys[3]][4] += 1e-5

    def nan(p):
        p[keys[4]][2] = np.nan
    with no_real_fit():
        assert P.classify(ref, cp(), rec, rec)["tier"] == "A"
        r = P.classify(ref, cp(small), rec, rec); assert r["tier"] == "B" and not r["byte_identical"], r
        r = P.classify(ref, cp(mid), rec, rec); assert r["tier"] == "C" and r["order_equal_all_keys"], r
        ref2 = {k: v.copy() for k, v in ref.items()}; ref2[keys[2]][0], ref2[keys[2]][1] = 0.5, 0.5 + 1e-7
        p = {k: v.copy() for k, v in ref2.items()}; p[keys[2]][0] = 0.5 + 2e-7                 # |diff| 2e-7 but order swapped
        r = P.classify(ref2, p, rec, rec); assert r["tier"] == "D" and r["keys_with_order_change"] == [keys[2]], r
        assert P.classify(ref, cp(big), rec, rec)["tier"] == "D"
        assert P.classify(ref, cp(nan), rec, rec)["tier"] == "D"
        rec2 = {"inner": [dict(x) for x in rec["inner"]], "outer": dict(rec["outer"])}; rec2["inner"][5]["C"] = 10.0
        r = P.classify(ref, cp(), rec, rec2); assert r["tier"] == "D" and r["recipe_mismatches"][0]["which"] == "inner1|D3", r
        assert P.classify(None, None, None, None, "INVALID")["tier"] == "INVALID"
        assert P.classify(None, None, None, None, "ERROR")["tier"] == "D"
        assert P.classify(ref, dict(list(cp().items())[1:]), rec, rec)["tier"] == "D"


def t_probe_compare_end_to_end():
    """compare() on synthetic configuration outputs in a temporary folder, against the real stored F1 reference (development file,
    read only; nothing fitted). k-sky_t1 = exact copy (A), k-has_t1 = +1e-12 (B), k-sky_t2 = recipe changed (D), k-has_t2 INVALID,
    k-sky_t8 missing (D), k-has_t8 = exact copy (A) -> outcome A, preferred k-sky_t1, choice immaterial (identical outputs)."""
    import json as _j
    import tempfile
    from aawf_f3 import probe as P
    ref = np.load(K.ROOT / P.REFERENCES["zout_F1"][0]); te = np.asarray(P.FOLD0_TEST_POS)
    f0 = [r for r in _j.loads((K.ROOT / P.REFERENCES["recipes_F1"][0]).read_text(encoding="utf-8")) if r["fold"] == 0][0]
    tables = {f"t{i}": {"auc": {"Vg|0.01": 0.9}, "margin_best_runner_up": 0.1, "near_tie": False} for i in range(15)}
    with no_real_fit(), tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "probe_plan.json").write_bytes(P.plan_bytes()); (d / "probe_plan.sha256").write_text(P.plan_sha256())

        def put(cid, delta=0.0, recipes_inner=None, status="DONE"):
            c = {"id": cid, "status": status, "recipes_inner": recipes_inner or f0["recipes_inner"], "recipes_outer": f0["recipes_outer"],
                 "auc_tables": tables, "fits_as_expected": True, "blas_microcheck": {"Xw": "x"}}
            (d / f"config_{cid}.json").write_text(_j.dumps(c), encoding="utf-8")
            if status == "DONE":
                z = {k: ref[k][te] + (delta if i == 0 else 0.0) for i, k in enumerate(ref.files)}
                np.savez(d / f"zout_fold0_{cid}.npz", __test_pos=te, **z)
                np.savez(d / f"zin_fold0_{cid}.npz", __train_pos=np.arange(3), a=np.zeros(3))
        put("k-sky_t1"); put("k-has_t1", 1e-12)
        ri = [dict(x) for x in f0["recipes_inner"]]; ri[0]["C"] = 999.0; put("k-sky_t2", recipes_inner=ri)
        put("k-has_t2", status="INVALID"); put("k-has_t8")
        C = P.compare(d)
        tiers = {k: v["tier"] for k, v in C["per_config"].items()}
        assert tiers == {"k-sky_t1": "A", "k-has_t1": "B", "k-sky_t2": "D", "k-has_t2": "INVALID", "k-sky_t8": "D", "k-has_t8": "A"}, tiers
        assert C["probe_outcome"] == "A" and C["preferred_config"] == "k-sky_t1" and C["configs_in_best_tier"] == ["k-sky_t1", "k-has_t8"]
        assert C["choice_immaterial"] and C["per_config"]["k-sky_t1"]["n_values"] == 4032
        assert (d / "PROBE_REPORT.md").exists() and (d / "comparison.json").exists()


def t_probe_preferred_rule():
    from aawf_f3 import probe as P
    order = [c[0] for c in P.CONFIGS]

    def T(**kw):
        return {i: {"tier": kw.get(i.replace("-", "_"), "D")} for i in order}
    assert P.preferred(T(k_sky_t1="A", k_has_t1="A", k_sky_t8="A"), order) == ("A", "k-sky_t1")
    assert P.preferred(T(k_has_t2="A", k_sky_t1="B"), order) == ("A", "k-has_t2")          # tier before order
    assert P.preferred(T(k_sky_t2="B", k_has_t1="B"), order) == ("B", "k-has_t1")          # fixed order within a tier
    assert P.preferred(T(k_has_t8="C"), order) == ("C", "k-has_t8")
    assert P.preferred(T(), order) == ("D", None)
    assert P.preferred({i: {"tier": "INVALID"} for i in order}, order) == ("INVALID", None)


def t_probe_threadpool_and_env():
    from aawf_f3 import probe as P
    good = [{"internal_api": "openblas", "architecture": "Haswell", "num_threads": 2, "filepath": "np"},
            {"internal_api": "openblas", "architecture": "Haswell", "num_threads": 2, "filepath": "sp"},
            {"internal_api": "openmp", "num_threads": 2, "filepath": "vcomp"}]
    assert P.verify_threadpools(good, "Haswell", 2)["ok"]
    assert not P.verify_threadpools(good, "SkylakeX", 2)["ok"]
    assert not P.verify_threadpools(good, "Haswell", 1)["ok"]
    assert not P.verify_threadpools(good[:1] + good[2:], "Haswell", 2)["ok"]                 # scipy's OpenBLAS missing
    bad = [dict(x) for x in good]; bad[2]["num_threads"] = 8
    assert not P.verify_threadpools(bad, "Haswell", 2)["ok"]
    e = P.child_env("Haswell", 8, base={"OPENBLAS_VERBOSE": "2", "PATH": "x"})
    assert e["OPENBLAS_CORETYPE"] == "Haswell" and all(e[v] == "8" for v in P.THREAD_VARS) and "OPENBLAS_VERBOSE" not in e and e["PATH"] == "x"
    assert P.near_tie([0.9, 0.9 + 5e-9, 0.5] + [0.1] * 5)[1] and not P.near_tie([0.9, 0.8] + [0.1] * 6)[1]


# ------------------------------------------------------------------------------------------------ T2 stage tests (no fitting)
def t_t2_spec():
    from aawf_f3 import t2run as T, t2 as T2, probe as P
    import inspect
    sp = T.spec()
    assert T.CONFIG == {"id": "k-sky_t1", "OPENBLAS_CORETYPE": "SkylakeX", "threads": 1} and sp["config"] == T.CONFIG
    assert T.SEEDS == [0, 1, 2] and T.N_OUTER == 5 and T.ARM == "B" and T.GATE_MODES == ("exact_v5", "amendment_A1")
    assert T.FALLBACK_TOL == 1e-9 == inspect.signature(T2.check_T2).parameters["fallback_tol"].default    # §6.1a value, unchanged
    assert T.EXPECTED_LEVEL0_FITS_PER_SEED == 5 * 495
    assert len(T.REFERENCES) == 13 and all(len(h) == 64 for _, h in T.REFERENCES.values())
    assert T.REFERENCES["F1_zout_s0"][1] == P.REFERENCES["zout_F1"][1] and T.T1_EVIDENCE["plan_sha256"] == P.plan_sha256()
    assert T.spec_sha256() == T.spec_sha256() and T.OUT == K.ROOT / "data" / "f3_runs" / "t2"
    assert T.FINAL_LABELS["decision"] == "PASS (reproduced at decision level; numerical exactness not established)"


def t_t2_orchestrator_stdlib_only():
    import subprocess
    from aawf_f3 import probe as P
    code = ("import sys; sys.path.insert(0, sys.argv[1]); from aawf_f3 import t2run as T, runner as R; T.spec_sha256(); "
            "print(sorted(m for m in ('numpy', 'scipy', 'sklearn') if m in sys.modules))")
    r = subprocess.run([sys.executable, "-I", "-c", code, str(P.PKG_DIR)], capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.strip() == "[]", (r.stdout, r.stderr[-500:])


def t_t2_blocked_and_approval_rules():
    import tempfile
    from aawf_f3 import t2run as T
    M = K.load_frozen()
    real_require = K.require_fit_approval              # simulate 'no approval record' regardless of repository state
    K.require_fit_approval = _deny_approval
    try:
        existed = T.OUT.exists()
        for call in (T.run, T.require_t2_approval, lambda: K.FitGuard(M["K9"].make_model, operation="t2_reproduction")):
            try:
                call(); raise AssertionError("T2 not blocked")
            except K.FittingNotApproved:
                pass
        assert T.OUT.exists() == existed
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "t2_spec.json").write_bytes(T.spec_bytes()); (Path(d) / "t2_spec.sha256").write_text(T.spec_sha256())
            for call in (lambda: T.child(0, d), lambda: T.report(d)):
                try:
                    call(); raise AssertionError("child/report not blocked")
                except K.FittingNotApproved:
                    pass
            assert sorted(x.name for x in Path(d).iterdir()) == ["t2_spec.json", "t2_spec.sha256"]
            (Path(d) / "t2_spec.json").write_bytes(T.spec_bytes() + b" ")
            try:
                T.read_spec_file(d); raise AssertionError("altered spec accepted")
            except RuntimeError:
                pass
        base = {"operation": "t2_reproduction", "approved_by": "x", "date": "x", "spec_sha256": T.spec_sha256()}
        assert T.validate_approval({**base, "t1_gate": "exact_v5"})["t1_gate"] == "exact_v5"
        a1 = {"amendment_path": T.AMENDMENT_A1_PATH, "amendment_sha256": T.AMENDMENT_A1_SHA256}
        assert T.validate_approval({**base, "t1_gate": "amendment_A1", **a1})["t1_gate"] == "amendment_A1"
        for bad in ({**base, "t1_gate": "exact_v5", "spec_sha256": "0" * 64}, {**base, "t1_gate": "lenient"}, {**base},
                    {**base, "t1_gate": "amendment_A1", "amendment_sha256": "0" * 64}, {**base, "t1_gate": "amendment_A1"}):
            try:
                T.validate_approval(bad); raise AssertionError(f"accepted {bad}")
            except K.FittingNotApproved:
                pass
    finally:
        K.require_fit_approval = real_require


def t_t2_selection_recorder_stub():
    """SelectionRecorder on the real F3 level-0 code with the fit-free stub: 15 labelled 8-candidate tables per outer fold,
    chosen recipe consistent with the returned recipe, module attribute restored, outputs unchanged."""
    from aawf_f3 import t2run as T, level0 as L0
    M = K.load_frozen(); F = M["F1"]
    FEAT, groups = synth(n=40)
    tr, te = list(F.folds(groups, 5, "outer"))[0]
    with no_real_fit():
        Z0, ch0 = L0.level0_cross(M, stub_factory, FEAT, tr, groups, "inner|0", "B")
        with T.SelectionRecorder(M, L0) as sel:
            Z1, ch1 = L0.level0_cross(M, stub_factory, FEAT, tr, groups, "inner|0", "B")
            dets = {d: L0.fit_detector(M, stub_factory, d, FEAT, tr, groups, "sel|0", "B") for d in M["FU"].DETS}
    assert L0.select_recipe is sel.orig and ch0 == ch1
    assert all(np.array_equal(Z0[d][k], Z1[d][k], equal_nan=True) for d in Z0 for k in Z0[d])
    assert len(sel.tables) == 15 and all(len(t["auc"]) == 8 for t in sel.tables.values())
    assert sorted(sel.tables) == sorted([f"inner|0|sel{j}|{d}" for j in range(4) for d in ("D1", "D2", "D3")] + [f"sel|0|{d}" for d in ("D1", "D2", "D3")])
    for d in ("D1", "D2", "D3"):
        assert sel.tables[f"sel|0|{d}"]["chosen"] == f"{dets[d]['view']}|{dets[d]['C']}"
    for c in ch1:
        assert sel.tables[f"inner|0|sel{c['fold']}|{c['det']}"]["chosen"] == f"{c['view']}|{c['C']}"


def t_t2_counts_and_row_order_on_stored_F2():
    """V4 count path (frozen aawf_f2.evaluate.arm_metrics) and the stored-row-order check, on the real stored F2 outputs (read
    only, no fitting): counts recomputed from stored flat rows equal the stored S_results counts for all 3 seeds x 3 keys;
    keyed_flat reproduces the stored key layout; a permuted copy fails the row-order check."""
    import importlib
    from aawf_f3 import t2run as T, t2 as T2
    M = K.load_frozen(); EV = importlib.import_module("aawf_f2.evaluate")
    with no_real_fit():
        for s in (0, 1, 2):
            tg = T2.f2_targets(s)
            fl = M["RN2"].load_flat(str(K.F2_DIR / "S" / f"flat_s{s}.npz"))
            for k in K.REFERENCE_KEYS:
                assert T2._counts(EV.arm_metrics(fl, k, 119)) == T2._counts(tg["metrics"][k]), (s, k)
            fl["unc"] = {}
            kf = T.keyed_flat(fl)
            stored = np.load(K.F2_DIR / "S" / f"flat_s{s}.npz")
            assert {k for k in stored.files if not k.startswith("unc|")} == set(kf)
            assert all(np.array_equal(kf[k], stored[k]) for k in kf)
            assert T.row_order_check(kf, tg["flat"])["ok"]
            perm = dict(kf); perm["pos"] = kf["pos"][::-1]
            assert not T.row_order_check(perm, tg["flat"])["ok"]


def t_t2_t1_eval_rules():
    from aawf_f3 import t2run as T
    rng = np.random.default_rng(21)
    keys = [f"D{i % 3 + 1}|c{i}|A" for i in range(30)]
    ref = {k: rng.standard_normal(119) for k in keys}
    rr = [{"recipes_outer": {d: {"view": "Vg", "C": 0.1} for d in ("D1", "D2", "D3")},
           "recipes_inner": [{"fold": j, "det": d, "view": "Vn", "C": 1.0} for j in range(4) for d in ("D1", "D2", "D3")]} for _ in range(5)]
    cp = lambda: {k: v.copy() for k, v in ref.items()}
    with no_real_fit():
        r = T.t1_eval(cp(), ref, rr, rr); assert r["status"] == "exact" and r["byte_identical"], r
        z = cp(); z[keys[0]][3] += 4.56e-14
        r = T.t1_eval(z, ref, rr, rr); assert r["status"] == "decision" and r["n_values_differing"] == 1, r
        z = cp(); z[keys[1]][0] += 2e-9
        assert T.t1_eval(z, ref, rr, rr)["status"] == "fail"
        z = cp(); z[keys[2]][5] = np.nan
        assert T.t1_eval(z, ref, rr, rr)["status"] == "fail"
        rn = [dict(x, recipes_inner=[dict(y) for y in x["recipes_inner"]]) for x in rr]; rn[3]["recipes_inner"][4]["C"] = 10.0
        r = T.t1_eval(cp(), ref, rn, rr); assert r["status"] == "fail" and r["recipes"][3]["inner_mismatches"] == ["inner1|D2"], r
        z = cp(); z[keys[0]][3] += 1e-14
        assert T.t1_eval(z, ref, rn, rr)["status"] == "fail"                       # recipe identity cannot be waived
        assert T.t1_eval(dict(list(cp().items())[1:]), ref, rr, rr)["status"] == "fail"


def t_t2_overall_rules():
    from aawf_f3 import t2run as T
    ex = "PASS (bit-exact)"; dl = "PASS (reproduced at decision level; numerical exactness not established)"; fl = "FAIL -> NOT EVALUABLE"

    def S(t1, t2, st="DONE"):
        return {s: {"status": st, "T1": {"status": t1[s]} if st == "DONE" else None, "T2": {"status": t2[s]} if st == "DONE" else None} for s in (0, 1, 2)}
    E, D, F = ["exact"] * 3, ["decision"] * 3, ["fail"] * 3
    assert T.overall(S(E, [ex] * 3), "exact_v5")["final"] == T.FINAL_LABELS["exact"]
    assert T.overall(S(E, [ex, dl, ex]), "exact_v5")["final"] == T.FINAL_LABELS["decision"]
    assert T.overall(S(D, [ex] * 3), "exact_v5")["final"] == "NOT EVALUABLE"                 # v5 as written: decision-level T1 fails
    o = T.overall(S(D, [ex] * 3), "amendment_A1"); assert o["final"] == T.FINAL_LABELS["decision"] and o["T1"] == "decision"   # never exact
    assert T.overall(S(["exact", "decision", "exact"], [dl] * 3), "amendment_A1")["final"] == T.FINAL_LABELS["decision"]
    assert T.overall(S(["exact", "fail", "exact"], [ex] * 3), "amendment_A1")["final"] == "NOT EVALUABLE"
    assert T.overall(S(D, [dl, fl, dl]), "amendment_A1")["final"] == "NOT EVALUABLE"
    o = T.overall(S(E, [ex] * 3, st="INVALID"), "amendment_A1"); assert o["final"] == "NOT EVALUABLE" and o["invalid"]


def t_t2_fold_detail_synthetic():
    from aawf_f3 import t2run as T, t2 as T2
    rng = np.random.default_rng(9)
    n = 40; pos = np.repeat(np.arange(n), 4); cond = np.tile(["clean", "blur0.8", "clean", "blur0.8"], n); y = np.tile([0, 0, 1, 1], n); fold = pos % 5
    s05, s10 = rng.standard_normal(len(pos)), rng.standard_normal(len(pos))
    saved = K.K_TRAIN
    try:
        K.K_TRAIN = ["clean", "blur0.8"]
        recs, tg = [], {"flat": {"pos": pos, "cond": cond, "y": y, "fold": fold, "scores|RF@0.05": s05, "scores|RF": s10}, "weights": {}, "thr_ROB10": {}}
        for o in range(5):
            lc = rng.choice(["clean", "blur0.8"], 60); ly = rng.integers(0, 2, 60); oof = {m: rng.standard_normal(60) for m in ("RF@0.05", "RF")}
            thr = {m: {"ROB05": T2.tau_independent(oof[m], ly, lc, 0.05), "ROB10": T2.tau_independent(oof[m], ly, lc, 0.10)} for m in oof}
            recs.append({"fold": o, "weights": {"RF@0.05": [0.05, 0.95], "RF": [0.1, 0.9]}, "thr": thr,
                         "level1_oof": {m: oof[m].tolist() for m in oof}, "level1_rows": {"pos": list(range(60)), "cond": lc.tolist(), "y": ly.tolist()}})
            tg["weights"][o] = {"RF@0.05": [0.05, 0.95], "RF": [0.1, 0.9]}; tg["thr_ROB10"][o] = {m: thr[m]["ROB10"] for m in thr}
        for m, sc in (("RF@0.05", s05), ("RF", s10)):
            t05 = np.array([recs[f]["thr"][m]["ROB05"] for f in fold]); tg["flat"][f"dec|{m}|ROB05"] = sc >= t05
        tg["flat"]["dec|RF|ROB10"] = s10 >= np.array([recs[f]["thr"]["RF"]["ROB10"] for f in fold])
        new = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in tg["flat"].items()}
        with no_real_fit():
            rows = T.fold_detail(recs, tg, new)
        assert len(rows) == 10 and all(r["weights_exact"] and r["tau10_exact"] and r["V2_equal"] and r["V3_inside"] for r in rows)
        assert all(r["scores_max_abs_diff"] == 0 and not any(r["decision_mismatches"].values()) for r in rows)
        new["dec|RF|ROB10"] = ~new["dec|RF|ROB10"]
        with no_real_fit():
            rows = T.fold_detail(recs, tg, new)
        assert sum(r["decision_mismatches"].get("dec|RF|ROB10", 0) for r in rows) == len(pos)
    finally:
        K.K_TRAIN = saved


def t_t2_amendment_rev2_and_design_preserved():
    """Amendment A1 revision 2 wiring: valid rev-2 approval accepted; wrong amendment hash (incl. the rev-1 hash) refused; wrong
    amendment path (incl. the rev-1 path) refused; a changed rev-2 file on disk refused; design v5 unchanged and a changed design
    refused in both gate modes; rev 1, rev 2 and design v5 preserved with their recorded hashes; spec names rev 2."""
    import tempfile
    from aawf_f3 import t2run as T
    # preservation (files on disk equal their recorded hashes)
    assert K.sha_file(K.ROOT / T.DESIGN_V5_PATH) == T.DESIGN_V5_SHA256 == "d37a044b7634982879d8e4fd77192004b9f2f03cea3cf71bd76a431be50133ba"
    assert K.sha_file(K.ROOT / T.AMENDMENT_A1_PATH) == T.AMENDMENT_A1_SHA256 == "c007c99dab127681933bc309527d8ab7c66127a87ba6eb96b1f8def9bdd4ea74"
    assert K.sha_file(K.ROOT / T.AMENDMENT_A1_REV1[0]) == T.AMENDMENT_A1_REV1[1] == "eefd778f34fc671383bee94fcd9f2dd90217963262d27c4db5d657e8fdfd90c6"
    sp = T.spec()
    assert sp["amendment_A1"]["path"] == "docs/AAWF_F3_DESIGN_V5_AMENDMENT_A1_v2.md" and sp["amendment_A1"]["sha256"] == T.AMENDMENT_A1_SHA256
    assert sp["amendment_A1"]["revision"] == 2 and sp["design_sha256"] == T.DESIGN_V5_SHA256 and "revision 2" in sp["gate_modes"]["amendment_A1"]
    base = {"operation": "t2_reproduction", "approved_by": "x", "date": "x", "spec_sha256": T.spec_sha256(), "t1_gate": "amendment_A1"}
    good = {**base, "amendment_path": T.AMENDMENT_A1_PATH, "amendment_sha256": T.AMENDMENT_A1_SHA256}
    assert T.validate_approval(good)["amendment_path"] == "docs/AAWF_F3_DESIGN_V5_AMENDMENT_A1_v2.md"           # valid revision-2 approval

    def refused(rec, why):
        try:
            T.validate_approval(rec); raise AssertionError(f"accepted: {why}")
        except K.FittingNotApproved:
            pass
    refused({**good, "amendment_sha256": "0" * 64}, "wrong amendment hash")
    refused({**good, "amendment_sha256": T.AMENDMENT_A1_REV1[1]}, "revision-1 hash")
    refused({k: v for k, v in good.items() if k != "amendment_sha256"}, "missing amendment hash")
    refused({**good, "amendment_path": T.AMENDMENT_A1_REV1[0]}, "revision-1 path")
    refused({**good, "amendment_path": "docs/elsewhere.md"}, "wrong amendment path")
    refused({k: v for k, v in good.items() if k != "amendment_path"}, "missing amendment path")
    saved = (T.AMENDMENT_A1, T.DESIGN_V5)
    try:
        with tempfile.TemporaryDirectory() as d:
            alt = Path(d) / "a1v2.md"; alt.write_bytes((K.ROOT / T.AMENDMENT_A1_PATH).read_bytes() + b"\nedited")
            T.AMENDMENT_A1 = alt
            refused(good, "revision-2 file changed on disk")
            T.AMENDMENT_A1 = saved[0]
            dz = Path(d) / "design.md"; dz.write_bytes((K.ROOT / T.DESIGN_V5_PATH).read_bytes() + b"\nedited")
            T.DESIGN_V5 = dz
            refused(good, "design v5 changed (amendment_A1)")
            refused({k: v for k, v in base.items()} | {"t1_gate": "exact_v5"}, "design v5 changed (exact_v5)")
            T.DESIGN_V5 = Path(d) / "missing.md"
            refused({**base, "t1_gate": "exact_v5"}, "design v5 missing")
    finally:
        T.AMENDMENT_A1, T.DESIGN_V5 = saved
    assert T.validate_approval({**base, "t1_gate": "exact_v5"})["t1_gate"] == "exact_v5"                       # restored


# ================================================================================================ P1 tests (2026-11-30; fit-free)
# Level 0: hash stub; level 1: testkit.fake_level1 (deterministic, no fit); every block also runs under no_real_fit().
# Nothing reads project features; nothing is written inside the repository (temporary directories only).
import json as _json
import tempfile as _tempfile

P1_BASELINE = {   # captured BEFORE any P1 edit (testkit.default_path_digests on the pre-P1 code, 2026-11-30)
    "level0_cross|B": "e7aef1d9728a8d79bcc1bc7309d8a9b2d8c3b490246148de1771940ef15a4de0",
    "fit_detector|B": "592e6275107450ee860405b335323403a754032a19f70c960eb3c8b999141785",
    "level0_cross|D": "d4fd71bee6527339117817ef069f31e38873ea45835cdc5760542dd78591d3b1",
    "fit_detector|D": "d1e5d08926d6e176e3871828931916bc57b1bd4fd3c3c0c0b04fe4b6df84aaf6",
    "level0_cross|D_half": "af8d1aff3ea661e1b787dc9b31563231200cb40e2b2f614718890304f87aa4af",
    "fit_detector|D_half": "3e5c3ffd875dc87260af17158b50ad04c9730d862ffbd1af71dd9d9cd72ecfd3",
    "level0_cross|B_pool": "2dfdc174f8675fd49bf911f0ce974408e090b83e1821aed10d44801ed4f41173",
    "fit_detector|B_pool": "253ccf845f6e317a65d34b5449d51f9da3b1d2663165e4c811bc585fe3ce9f13",
    "run_seed_f3|B": "4e150c28213c3e2081b55b33aac23a9317319d9be7713377b6a327fc4d89764c",
    "run_seed_f3|D": "5e358522c0f19918a304acf4c51a06bd32f8ce5283e45a94d28c7f85c0821761",
    "run_seed_f3|D_half": "37512278ccc5a937ed63a461fc4082046bd1627fd00a5068aad9302aac8a0087",
    "run_seed_f3|B_pool": "2b881d5b54150e5b9e694323ebe8259f6877bd6750781ab75bdce249515a8b84"}
_E2E = {}


def _make_t2_like(out, t2d):
    """Write T2-format files (flat_new / zout_new / recs_new) from the synthetic arm-B units (fit-free tests of the T2c gate)."""
    for s in K.SEEDS:
        d = Path(out) / "units" / "B" / f"s{s}"
        (Path(t2d) / f"flat_new_s{s}.npz").write_bytes((d / "flat.npz").read_bytes())
        (Path(t2d) / f"zout_new_s{s}.npz").write_bytes((d / "zout.npz").read_bytes())
        (Path(t2d) / f"recs_new_s{s}.json").write_bytes((d / "recs.json").read_bytes())


def _e2e():
    """One synthetic end-to-end experiment (all 15 seed jobs x 3 seeds, propensity stub, evaluation B=30, export, replay), cached."""
    if _E2E:
        return _E2E
    from aawf_f3 import testkit as TK, f3run as F3, shortcut as SC
    M = K.load_frozen()
    _, MEAS, _, photos = TK.synth_inputs(n=30)
    groups = [p["group"] for p in photos]
    tmp = _tempfile.TemporaryDirectory()
    out = Path(tmp.name)
    counts, results = {}, {}
    with TK.no_real_fit(), TK.fake_level1(M):
        for s in K.SEEDS:
            F, Me, Mo, _ = TK.synth_inputs(n=30, seed=s)
            for job in F3.SEED_JOBS:
                cnt = TK.CountingStub()
                r = F3.execute_job(M, cnt, job, F, Me, Mo, photos)
                counts[(job, s)] = cnt.n; results[(job, s)] = r
                F3.write_job(out, job, s, r, M)
        meas = {"A": MEAS["clean"]["A"], "F": MEAS["clean"]["F"]}
        wv = np.linspace(-1, 1, 17)

        class Lin:
            def decision_function(self, X):
                return np.asarray(X) @ wv / 5
        nprop = {"n": 0}

        def fac(X, y):
            nprop["n"] += 1
            return Lin()
        fac.is_stub = True                                   # P6 C4: registered fit-free test stub
        pr = SC.fit_propensity(meas, groups, fac, list(M["F1"].folds(groups, 5, "outer")))
        (out / "propensity").mkdir()
        np.savez_compressed(out / "propensity" / "propensity.npz", meas_A=meas["A"], meas_F=meas["F"], **pr)
        label = F3.comparator_label_from_t2()
        t2d = Path(tmp.name + "_t2"); t2d.mkdir()
        _make_t2_like(out, t2d)
        ev = F3.evaluate_dir(out, photos, label, M, B=30, spec_sha="test-spec", t2_dir=t2d, t0b="PASS", t2_hashes=None)   # test only
    _E2E.update({"tmp": tmp, "out": out, "counts": counts, "results": results, "photos": photos, "M": M, "label": label, "eval": ev,
                 "meas": meas, "prop": pr, "n_prop_fits": nprop["n"], "t2": t2d})
    return _E2E


def t_p1_default_paths_unchanged():
    """Condition 1/2 of the P1 approval: the default (T2) level-0 and pipeline paths are byte-identical to the pre-P1 baseline."""
    from aawf_f3 import testkit as TK
    M = K.load_frozen()
    with TK.no_real_fit():
        d = TK.default_path_digests(M)
    diff = [k for k in P1_BASELINE if d.get(k) != P1_BASELINE[k]]
    assert not diff, f"default paths changed: {diff}"


def t_p1_fit_counts():
    """Level-0 fits per job counted on the real execution path (stub) = the spec = the index-level plan."""
    from aawf_f3 import f3run as F3, rows as RW, testkit as TK
    E = _e2e()
    for (job, s), n in E["counts"].items():
        assert n == F3.EXPECTED_LEVEL0[job], (job, s, n, F3.EXPECTED_LEVEL0[job])
    assert E["n_prop_fits"] == F3.EXPECTED_PROPENSITY_FITS
    sp = F3.spec()
    assert sp["expected_level0_fits_per_seed"] == 25740 and sp["expected_level0_fits_total"] == 77220
    plan = RW.full_plan(E["photos"])
    sm = plan["summary"]
    assert sm["level0_fits_per_seed_total"] == 25740, sm["level0_fits_per_seed_total"]
    assert all(v.get("failed", 0) == 0 for v in sm.values() if isinstance(v, dict)), "index-level leakage audit failed"
    for g in K.TRAIN_GENS:
        assert sm[f"logo_B:{g}"]["logreg_fits_per_seed"] == 495 and plan["logo_B"][g]["heldout_generator_excluded_from_training"]
    br = RW.fit_breakdown(plan)
    assert sum(r["fits_per_seed"] for r in br) == 25740


def t_p1_lofo_isolation():
    from aawf_f3 import level0 as L0, testkit as TK, f3run as F3
    M = K.load_frozen()
    FEAT, MEAS, MEASOP, photos = TK.synth_inputs(n=30)
    seen = []
    orig = L0.training_rows

    def rec(M_, contrast, FEAT_, v, b, idx, groups, train_conds, clean_weight=None, forbid=()):
        seen.append((tuple(train_conds), tuple(forbid)))
        return orig(M_, contrast, FEAT_, v, b, idx, groups, train_conds, clean_weight, forbid)
    with TK.no_real_fit(), TK.fake_level1(M):
        for h in K.FAMILIES:
            seen.clear(); L0.training_rows = rec
            try:
                r = F3.execute_job(M, TK.stub_factory, f"D-LOFO-{h}", FEAT, MEAS, MEASOP, photos)
            finally:
                L0.training_rows = orig
            assert seen and all(not set(tc) & set(K.FAMILIES[h]) for tc, _ in seen), f"family {h} in level-0 training rows"
            for x in r["units"][f"D-LOFO-{h}"]["recs"]:
                assert not set(x["level1_rows"]["cond"]) & set(K.FAMILIES[h]) and x["tau_conds"] == [c for c in K.K_TRAIN if c not in K.FAMILIES[h]]
                assert x["excluded_conds"] == K.FAMILIES[h] and x["f1_refs"] is False
        cnt = TK.CountingStub()
        rb = F3.execute_job(M, cnt, "B", FEAT, MEAS, MEASOP, photos)
    assert cnt.n == F3.EXPECTED_LEVEL0["B"], "B-LOFO must not add level-0 fits"
    for h in K.FAMILIES:
        u = rb["units"][f"B-LOFO-{h}"]
        assert all(x["level0_reused"] and not set(x["level1_rows"]["cond"]) & set(K.FAMILIES[h]) for x in u["recs"])
        for d in u["Z_out"]:
            for key in u["Z_out"][d]:
                assert np.array_equal(u["Z_out"][d][key], rb["units"]["B"]["Z_out"][d][key], equal_nan=True), "B-LOFO level 0 differs from B"
    try:
        L0.fit_detector(M, TK.stub_factory, "D1", FEAT, np.arange(10), [p["group"] for p in photos], "x", "D", exclude_conds=["clean"])
        raise AssertionError("clean held out")
    except ValueError:
        pass


def t_p1_logo_isolation_and_salts():
    from aawf_f3 import level0 as L0, testkit as TK, f3run as F3, pipeline as P3, t2run as T2R
    M = K.load_frozen()
    FEAT, MEAS, MEASOP, photos = TK.synth_inputs(n=30)
    with TK.no_real_fit(), TK.fake_level1(M):
        for g in K.TRAIN_GENS:
            gi = {i for i, p in enumerate(photos) if p["gen"] == g}
            for a in ("D", "B"):
                with T2R.SelectionRecorder(M, L0) as sel:
                    r = F3.execute_job(M, TK.stub_factory, f"{a}-LOGO-{g}", FEAT, MEAS, MEASOP, photos)
                x, = r["units"][f"{a}-LOGO-{g}"]["recs"]
                assert not set(x["train_photos"]) & gi and set(x["test_photos"]) == gi
                assert not set(x["level1_rows"]["pos"]) & gi, "held-out generator photo in level-1 rows"
                assert set(r["units"][f"{a}-LOGO-{g}"]["rows"][0]["pos"].tolist()) == gi
                assert x["salts"] == {k: v.format(o=0) for k, v in P3.logo_salts(g).items()}
                want = {f"aawf_f3|logo|{g}|sel{j}|{d}" for j in range(4) for d in ("D1", "D2", "D3")} | {f"aawf_f3|logo|{g}|sel|{d}" for d in ("D1", "D2", "D3")}
                assert set(sel.tables) == want, sorted(set(sel.tables) ^ want)[:4]
        # determinism: the same job twice gives identical outputs; forbid_photos enforced
        r1 = F3.execute_job(M, TK.stub_factory, f"D-LOGO-{K.TRAIN_GENS[0]}", FEAT, MEAS, MEASOP, photos)
        r2 = F3.execute_job(M, TK.stub_factory, f"D-LOGO-{K.TRAIN_GENS[0]}", FEAT, MEAS, MEASOP, photos)
        from aawf_f3 import testkit
        strip = lambda r: {k: {kk: vv for kk, vv in u.items() if kk != "capture"} for k, u in r["units"].items()}
        assert testkit.digest(strip(r1)) == testkit.digest(strip(r2))
        (tr, te), = __import__("aawf_f3.rows", fromlist=["x"]).logo_outer(photos, K.TRAIN_GENS[0])
        try:
            P3.run_seed_f3(M, TK.stub_factory, FEAT, MEAS, MEASOP, [p["group"] for p in photos], "D", outer=[(tr, te)], forbid_photos=[int(tr[0])],
                           f1_refs=False)
            raise AssertionError("forbid_photos not enforced")
        except AssertionError as e:
            assert "held-out photos" in str(e)
    assert P3.logo_salts("g") == {"inner": "aawf_f3|logo|g", "sel": "aawf_f3|logo|g|sel", "l1": "aawf_f3|logo|g|l1", "f2": "aawf_f3|logo|g|f2"}


def t_p1_missing_conditions_not_evaluable():
    """Decision D8: missing required conditions -> NOT EVALUABLE; never skipped silently, never a success."""
    from aawf_f3 import testkit as TK, pipeline as P3, metrics as MT, verdict as VD, evaluate as EV, level0 as L0
    M = K.load_frozen()
    FEAT, MEAS, MEASOP, photos = TK.synth_inputs(n=30)
    groups = [p["group"] for p in photos]
    F2 = {c: v for c, v in FEAT.items() if c != "noise4"}
    with TK.no_real_fit(), TK.fake_level1(M):
        try:
            P3.run_seed_f3(M, TK.stub_factory, F2, MEAS, MEASOP, groups, "D", exclude_family="blur", f1_refs=False)
            raise AssertionError("missing condition not refused")
        except P3.MissingConditions:
            pass
    for bad in (["blur0.6"], ["webp"]):
        try:
            L0.training_rows(M, "TF", FEAT, "Vg", "clip", np.arange(5), groups, bad); raise AssertionError(bad)
        except ValueError:
            pass
    try:
        L0.training_rows(M, "TF", FEAT, "Vg", "clip", np.arange(5), groups, ["clean", "blur0.4"], forbid=("blur0.4",)); raise AssertionError("forbid")
    except ValueError:
        pass
    rec = {"test": {"pos": np.arange(4), "cond": np.array(["clean"] * 4), "y": np.array([0, 1, 0, 1]), "score": np.arange(4.0), "fold": np.zeros(4, int)},
           "folds": {0: {"pos": np.arange(4), "cond": np.array(["clean"] * 4), "y": np.array([0, 1, 0, 1]), "oof": np.arange(4.0)}}}
    for tau_c, ev_c in ((["clean", "blur0.4"], ["clean"]), (["clean"], ["clean", "blur0.4"])):
        try:
            MT.Prepared(rec, tau_c, ev_c); raise AssertionError("missing condition accepted")
        except MT.MissingCondition:
            pass
    g6 = VD.g6({"blur": {"not_evaluable": "x"}, **{h: {"fpr_h_D_seeds": [0.0] * 3, "min_tpr_h_D_seeds": [1.0] * 3, "min_tpr_h_B_seeds": [0.0] * 3}
                                                  for h in K.FAMILIES if h != "blur"}})
    assert g6["pass"] is None and g6["blur"]["pass"] is None
    lab = VD.comparator_label(VD.T2_FINAL_DECISION)
    ok = {"G1": {"pass": True}, "G2": {"pass": True}, "G3": {"pass": True}}
    v = VD.verdict(True, ok, {"G6": g6["pass"]}, comparator_label=lab)
    assert "G6" in v["not_evaluable"] and "LIMITED UNSEEN-DEGRADATION GENERALISATION" in v["qualifiers"]
    assert EV.h_related_unseen("blur") == ["blur0.6", "blur0.4+jpeg70", "blur0.8+down0.75"]
    assert EV.h_related_unseen("noise") == ["noise3", "noise2+jpeg80"]


def t_p1_metrics_prepared():
    from aawf_f3 import metrics as MT
    M = K.load_frozen()
    rng = np.random.default_rng(11)
    n = 40
    pos = np.repeat(np.arange(n), len(K.K_TRAIN) * 2); cond = np.tile(np.repeat(K.K_TRAIN, 2), n); y = np.tile([0, 1], n * len(K.K_TRAIN))
    fold = pos % 5
    s = np.round(rng.standard_normal(len(pos)) + y, 2)                    # ties included
    folds = {o: {"pos": pos[fold != o], "cond": cond[fold != o], "y": y[fold != o], "oof": np.round(s[fold != o] + rng.normal(0, .3, (fold != o).sum()), 2)} for o in range(5)}
    rec = {"test": {"pos": pos, "cond": cond, "y": y, "score": s, "fold": fold}, "folds": folds}
    P = MT.Prepared(rec, K.K_TRAIN, K.K_TRAIN, K.K_TRAIN)
    q = P.quantities(None)
    for i, o in enumerate(P.folds):
        assert q["tau"][i] == M["C"].tau_rob(folds[o]["oof"], folds[o]["y"], folds[o]["cond"], 0.05) == MT.rob_tau(folds[o])
    fpr, tpr, _ = MT.condition_rates(rec)
    assert fpr == q["fpr"] and tpr == q["tpr"]
    for c in K.K_TRAIN:
        a, b = s[(cond == c) & (y == 0)], s[(cond == c) & (y == 1)]
        assert abs(q["auc"][c] - MT.auc(a, b)) < 1e-14 and abs(MT.weighted_auc(a, b) - MT.auc(a, b)) < 1e-14
    W = MT.boot_weights(n, 20, 0)
    rng0 = np.random.default_rng(0)
    assert np.array_equal(W[0], np.bincount(rng0.integers(0, n, n), minlength=n))      # same draw order as boot_delta_min_tpr
    for b in range(5):
        qb = P.quantities(W[b])
        f2, t2, _ = MT.condition_rates(rec, W[b])
        assert all(abs(qb["fpr"][c] - f2[c]) < 1e-15 and abs(qb["tpr"][c] - t2[c]) < 1e-15 for c in K.K_TRAIN)
        for c in ("clean", "noise4"):
            a = (cond == c) & (y == 0); bb = (cond == c) & (y == 1)
            exp = MT.auc(np.repeat(s[a], W[b][pos[a]].astype(int)), np.repeat(s[bb], W[b][pos[bb]].astype(int)))
            assert abs(qb["auc"][c] - exp) < 1e-12
    p = rng.uniform(size=50); yy = rng.integers(0, 2, 50); w = rng.integers(0, 3, 50)
    assert MT.ece_weighted(p, yy, w) == MT.ece_equal_count(np.repeat(p, w), np.repeat(yy, w)) and MT.ece_weighted(p, yy) == MT.ece_equal_count(p, yy)
    assert MT.one_sided_p(np.array([-1, 0, 1, 2])) == 3 / 5
    assert MT.holm({"H1": 0.01, "H2": 0.0125, "H3": 0.02, "H4": 0.03}) == {"H1": True, "H2": True, "H3": True, "H4": True}
    assert MT.holm({"H1": 0.02, "H2": 0.001, "H3": 0.5, "H4": 0.04}) == {"H2": True, "H1": False, "H4": False, "H3": False}   # 0.02 > 0.05/3: stop
    assert MT.holm({"H1": 0.016, "H2": 0.001, "H3": 0.5, "H4": 0.024}) == {"H2": True, "H1": True, "H4": True, "H3": False}


def t_p1_criteria_boundaries():
    """G4-G10 and SELECTION-SENSITIVE exactly at and on either side of the thresholds (P1 corrections 2026-12-01: exact policy;
    the at-threshold cases are built from exact fractions equal to the design's decimal thresholds)."""
    from aawf_f3 import verdict as VD, exact as X
    from fractions import Fraction as Fr
    T = {k: Fr(v) for k, v in X.THRESHOLDS.items()}
    e = Fr(1, 10**12)
    t = T["G4.min_mean_worst_auc"]
    assert VD.g4([t] * 3, [t] * 3)["pass"] and not VD.g4([t - e] * 3, [t - 1] * 3)["pass"] and VD.g4([t + e] * 3, [t] * 3)["pass"]
    d = T["G4.max_drop_vs_B"]
    assert VD.g4([Fr(9, 10)] * 3, [Fr(9, 10) + d] * 3)["pass"] and not VD.g4([Fr(9, 10)] * 3, [Fr(9, 10) + d + e] * 3)["pass"]
    ok5 = lambda w, dl, lo: VD.g5([w] * 3, dl, [lo] * 50)["pass"]
    w5, m5, s5 = T["G5.max_mean_unk_wfpr"], T["G5.min_mean_delta_unk_min_tpr"], T["G5.every_seed_min_delta"]
    assert ok5(w5, [m5] * 3, Fr(1, 100)) and ok5(w5 - e, [m5] * 3, Fr(1, 100)) and not ok5(w5 + e, [m5] * 3, Fr(1, 100))
    assert not ok5(w5, [m5 - e] * 3, Fr(1, 100)) and not ok5(w5, [m5, m5 + e + (m5 - s5) * 2, s5 - e], Fr(1, 100)) and not ok5(w5, [m5] * 3, Fr(0))
    assert ok5(w5, [Fr(3, 20), Fr(1, 10), s5], Fr(1, 100))
    fam = lambda f, tD, tB: {h: {"fpr_h_D_seeds": [f] * 3, "min_tpr_h_D_seeds": [tD] * 3, "min_tpr_h_B_seeds": [tB] * 3} for h in K.FAMILIES}
    f6 = T["G6.max_family_fpr"]
    assert VD.g6(fam(f6, Fr(1, 2), Fr(1, 2)))["pass"] and VD.g6(fam(f6 - e, Fr(1, 2), Fr(1, 2)))["pass"] and not VD.g6(fam(f6 + e, Fr(1, 2), Fr(1, 2)))["pass"]
    assert not VD.g6(fam(Fr(1, 10), Fr(1, 2) - e, Fr(1, 2)))["pass"] and VD.g6(fam(Fr(1, 10), Fr(1, 2) + e, Fr(1, 2)))["pass"]
    gen = lambda a_, w_: {g: {"clean_auc_D_seeds": [a_] * 3, "wfpr_D_seeds": [w_] * 3} for g in K.TRAIN_GENS}
    a7, w7 = T["G7.min_auc"], T["G7.max_wfpr"]
    assert VD.g7(gen(a7, w7))["pass"] and not VD.g7(gen(a7 - e, w7))["pass"] and not VD.g7(gen(a7, w7 + e))["pass"] and VD.g7(gen(a7 + e, w7 - e))["pass"]
    allrej = {"H1": True, "H2": True, "H3": True, "H4": True}
    assert VD.g8([e] * 3, [e] * 3, allrej)["pass"] and VD.g8([e] * 3, [0] * 3, allrej)["heads_failed"] == ["DINOv2"]
    assert VD.g8([Fr(1, 10)] * 3, [Fr(1, 10)] * 3, {**allrej, "H2": False})["heads_failed"] == ["CLIP"]
    assert VD.g8([-e] * 3, [e] * 3, allrej)["heads_failed"] == ["CLIP"]
    assert VD.g9([e] * 3, allrej)["pass"] and not VD.g9([Fr(1, 10)] * 3, {**allrej, "H4": False})["pass"] and not VD.g9([0] * 3, allrej)["pass"]
    p10, c10 = T["G10.max_pooled_ece"], T["G10.max_condition_ece"]
    assert VD.g10([p10] * 3, [c10] * 3)["pass"] and VD.g10([p10 - e] * 3, [c10 - e] * 3)["pass"]
    assert not VD.g10([p10 + e] * 3, [0] * 3)["pass"] and not VD.g10([0] * 3, [c10 + e] * 3)["pass"]
    sm = T["SEL.min_delta_pool"]
    assert VD.selection_sensitive(Fr(1, 5), sm - e) and not VD.selection_sensitive(Fr(1, 5), sm) and VD.selection_sensitive(Fr(-1, 10), Fr(6, 100))
    assert K.CRITERIA == {"G1": {"min_mean_delta_min_tpr": 0.10, "ci_lower_gt": 0.0, "every_seed_min_delta": 0.05, "holm_H1": True, "alpha_fw": 0.05},
                          "G2": {"max_mean_wfpr": 0.10, "max_seed_wfpr": 0.125, "max_mean_increase": 0.08}, "G3": {"clean_auc_ni_margin": -0.02},
                          "G4": {"min_mean_worst_auc": 0.85, "max_drop_vs_B": 0.01},
                          "G5": {"max_mean_unk_wfpr": 0.12, "min_mean_delta_unk_min_tpr": 0.10, "ci_lower_gt": 0.0, "every_seed_min_delta": 0.05},
                          "G6": {"max_family_fpr": 0.15, "min_tpr_not_below_B": True}, "G7": {"min_auc": 0.85, "max_wfpr": 0.15},
                          "G8": {"holm": True}, "G9": {"holm": True}, "G10": {"max_pooled_ece": 0.05, "max_condition_ece": 0.10}}, "criteria changed"


def t_p1_verdict_label_and_wording():
    from aawf_f3 import verdict as VD
    ok = {"G1": {"pass": True}, "G2": {"pass": True}, "G3": {"pass": True}}
    for bad in (None, "", "comparator reproduced", "PASS (bit-exact)"):
        try:
            VD.verdict(True, ok, comparator_label=bad); raise AssertionError(f"label {bad!r} accepted")
        except ValueError:
            pass
    try:
        VD.verdict(True, ok); raise AssertionError("missing label accepted")
    except TypeError:
        pass
    for bad in ("NOT EVALUABLE", "FAIL -> NOT EVALUABLE", None):
        try:
            VD.comparator_label(bad); raise AssertionError(bad)
        except ValueError:
            pass
    lab = VD.comparator_label("PASS (reproduced at decision level; numerical exactness not established)")
    assert lab == "comparator B-RF05 reproduced at decision level; numerical exactness not established"
    v = VD.verdict(True, ok, comparator_label=lab)
    assert v["comparator_label"] == lab and "0.8345" in v["gate_statement"] and "FAIL" in v["gate_statement"] and v["shortcut_statement"] == VD.WORDING["SHORTCUT"]
    assert VD.verdict(False, ok, comparator_label=lab)["comparator_label"] == lab
    txt = VD.fill_wording("G9", x=0.01, p=0.3)
    assert txt.startswith("Training-alone advantage not shown") and "(delta 0.01, Holm p 0.3)" in txt
    assert "does not show that the head is unaffected" in VD.fill_wording("G8", head="CLIP", x=-0.02, p=0.6)
    for k in ("verdict", "qualifiers"):
        assert all(w not in str(v[k]).lower() for w in ("no effect", "equivalent", "harmful", "shortcut eliminated", "gate passed"))


def _s0_functions():
    """S0's own smoothness_index and paired_acc, taken from experiments/s0_smoothness/s0_analysis.py by source (not imported:
    importing that module changes sys.path)."""
    import ast
    src = (K.ROOT / "experiments" / "s0_smoothness" / "s0_analysis.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    keep = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name in ("smoothness_index", "paired_acc"))
            or (isinstance(n, ast.Assign) and any(getattr(t, "id", "") in ("MEAS", "MATCH", "SEEDS") for t in n.targets))]
    ns = {"np": np}
    exec(compile(ast.Module(body=keep, type_ignores=[]), "s0_extract", "exec"), ns)
    return ns


def t_p1_shortcut_diagnostics():
    from aawf_f3 import shortcut as SC
    from scipy.stats import spearmanr
    M = K.load_frozen()
    assert SC.MEAS_NAMES == list(M["F1"].MEAS_NAMES)
    S0 = _s0_functions()
    assert S0["MEAS"] == SC.MEAS_NAMES and S0["MATCH"] == SC.S0_MATCH
    rng = np.random.default_rng(4)
    n = 25
    meas = {"A": rng.standard_normal((n, 17)), "F": rng.standard_normal((n, 17)) - 0.3}
    conds = ["clean", "blur0.8", "down0.5"]
    pos = np.repeat(np.arange(n), 6); cond = np.tile(np.repeat(conds, 2), n); y = np.tile([0, 1], 3 * n)
    s = rng.standard_normal(len(pos)) + y
    rec = {"test": {"pos": pos, "cond": cond, "y": y, "score": s, "fold": pos % 5}}
    sA0, sF0 = S0["smoothness_index"](meas); sA1, sF1 = SC.smoothness_index(meas)
    assert np.array_equal(sA0, sA1) and np.array_equal(sF0, sF1)
    A = np.array([s[(pos == i) & (cond == "clean") & (y == 0)][0] for i in range(n)]); F = np.array([s[(pos == i) & (cond == "clean") & (y == 1)][0] for i in range(n)])
    gap = sF1 - sA1; disc = np.where(gap >= 0)[0]; conc = np.where(gap < 0)[0]
    r5 = SC.sd5(rec, meas)
    assert r5["discordant"] == S0["paired_acc"]([A] * 3, [F] * 3, disc) and r5["concordant"] == S0["paired_acc"]([A] * 3, [F] * 3, conc)
    r2 = SC.sd2(rec, meas)
    assert abs(r2["authentic|hf_ratio"] - spearmanr(A, meas["A"][:, 2])[0]) < 1e-12 and abs(r2["ai|log_lap_var"] - spearmanr(F, meas["F"][:, 0])[0]) < 1e-12
    r1 = SC.sd1(rec)
    auth_blur = np.array([s[(pos == i) & (cond == "blur0.8") & (y == 0)][0] for i in range(n)])
    assert abs(r1["stress_auc_blur0.8"] - np.mean(F[None, :] > auth_blur[:, None]) - 0.5 * np.mean(F[None, :] == auth_blur[:, None])) < 1e-14
    prop = {"eA": np.full(n, 0.5), "eF": np.full(n, 0.5)}                    # constant propensity -> overlap weighting changes nothing
    r3 = SC.sd3(rec, prop)
    assert abs(r3["overlap_weighted_clean_auc"] - r3["unweighted_clean_auc"]) < 1e-14
    assert SC.sd4() == {"threshold": 0.65, "measured": 0.8345, "status": "FAIL (unchanged by construction)"}
    folds = list(M["F1"].folds([f"coco:{i}" for i in range(n)], 5, "outer"))
    seen_train = []

    class Lin:
        def decision_function(self, X):
            return np.asarray(X).sum(1)

    def fac(X, yy):
        seen_train.append(len(X)); return Lin()
    fac.is_stub = True                                       # P6 C4
    pr = SC.fit_propensity(meas, [f"coco:{i}" for i in range(n)], fac, folds)
    assert len(seen_train) == 5 and all(np.isfinite(pr["eA"])) and set(pr["fold_of_pos"].tolist()) == set(range(5))
    for o, (tr, te) in enumerate(folds):
        assert seen_train[o] == 2 * len(tr)                                   # A and F of training photos only (out-of-fold)


def t_p1_t3_and_freeze():
    from aawf_f3 import freeze as FZ, f3run as F3
    import copy
    E = _e2e()
    M, photos, out = E["M"], E["photos"], E["out"]
    units = F3.load_units(out)
    assert FZ.completeness(units, photos, M)["pass"]
    bad = copy.deepcopy(units)
    f = bad["D"][0]["flat"]; f["fold"] = f["fold"].copy(); f["fold"][0] = (f["fold"][0] + 1) % 5
    assert not FZ.completeness(bad, photos, M)["pass"]
    bad = copy.deepcopy(units); bad["B"][1]["recs"][2]["thr"]["RF@0.05"]["ROB05"] += 1e-12
    assert not FZ.completeness(bad, photos, M)["pass"]
    bad = copy.deepcopy(units); r = bad["D-LOFO-noise"][2]["recs"][0]; r["level1_rows"]["cond"][0] = "noise2"
    assert not FZ.completeness(bad, photos, M)["pass"]
    bad = copy.deepcopy(units); del bad["D-LOGO-sd35_medium"][0]
    assert not FZ.completeness(bad, photos, M)["pass"]
    bad = copy.deepcopy(units); ff = bad["B"][0]["flat"]; nrow = len(ff["pos"])
    for k in list(ff):
        if ff[k].ndim and len(ff[k]) == nrow:
            ff[k] = np.concatenate([ff[k], ff[k][:1]])
    r = FZ.completeness(bad, photos, M)
    assert not r["pass"] and any("duplicate" in x for x in r["failures"])       # duplicate (photo, condition, class)
    bad = copy.deepcopy(units); bad["B"][0]["flat"]["pos"] = bad["B"][0]["flat"]["pos"][:-1]
    r = FZ.completeness(bad, photos, M)
    assert not r["pass"] and any("different lengths" in x for x in r["failures"])
    with _tempfile.TemporaryDirectory() as d:
        d = Path(d)
        try:
            FZ.assert_cx_allowed(d); raise AssertionError("C/X allowed without freeze")
        except PermissionError:
            pass
        (d / "S_results.json").write_text("{}"); (d / "a.npz").write_bytes(b"x")
        h = FZ.write_freeze(d, {"verdict": "v"})
        assert FZ.write_freeze(d, {"verdict": "v"}) == h                         # identical rewrite: no-op
        try:
            FZ.write_freeze(d, {"verdict": "other"}); raise AssertionError("different freeze accepted")
        except RuntimeError:
            pass
        FZ.assert_cx_allowed(d)
        (d / "a.npz").write_bytes(b"y")
        try:
            FZ.require_freeze(d); raise AssertionError("tampered file accepted")
        except PermissionError:
            pass


def t_p1_end_to_end_replay_and_reproducibility():
    from aawf_f3 import f3run as F3, replay as RP, evaluate as EV
    import ast
    E = _e2e()
    ev = E["eval"]
    g = ev["gates"]
    assert g["T3"] == "PASS" and g["T5_S"] == "PASS", (ev["detail"]["T3"]["failures"][:3], ev["detail"].get("replay"))
    rp = ev["detail"]["replay"]
    assert rp["ok"] and rp["n_mismatches"] == 0 and rp["n_compared"] > 5000 and not rp["numeric_values_not_replayed"]
    assert rp["n_exact_decision_values_compared"] > 50                     # exact decision strings replayed independently
    assert ev["status"]["comparator_label"] == E["label"] and "decision level" in E["label"]
    assert ev["status"]["verdict_status"] == "PROVISIONAL" and "verdict" not in ev["status"]
    S = _json.loads((E["out"] / "S_results.json").read_text(encoding="utf-8"))
    assert S["label"] == E["label"] and _json.loads((E["out"] / "per_image" / "meta.json").read_text(encoding="utf-8"))["comparator_label"] == E["label"]
    tree = ast.parse(Path(RP.__file__).read_text(encoding="utf-8"))
    imported = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names} | {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    assert not {m for m in imported if m and m.startswith("aawf_f3")} and imported <= {"json", "math", "sys", "pathlib", "numpy", "hashlib", "fractions", "__future__"}, imported
    # reproducibility: evaluating the same unit files twice gives identical results
    units = F3.load_units(E["out"])
    pz = dict(np.load(E["out"] / "propensity" / "propensity.npz"))
    a = EV.evaluate(units, {"A": pz["meas_A"], "F": pz["meas_F"]}, {"eA": pz["eA"], "eF": pz["eF"]}, E["label"], B=30)
    b = EV.evaluate(units, {"A": pz["meas_A"], "F": pz["meas_F"]}, {"eA": pz["eA"], "eF": pz["eF"]}, E["label"], B=30)
    assert _json.dumps(EV.flatten_result(a), sort_keys=True, default=str) == _json.dumps(EV.flatten_result(b), sort_keys=True, default=str)
    # per-image files complete: every unit variant x seed, test rows = 18 conditions x 2 classes x held-out photos
    meta = _json.loads((E["out"] / "per_image" / "meta.json").read_text(encoding="utf-8"))
    assert set(meta["variants"]) == set(units) and len(meta["variants"]) == 5 + 4 + 4 + 6
    t = np.load(E["out"] / "per_image" / "test_D_s0.npz")
    assert len(t["pos"]) == 30 * 18 * 2 and {"group", "gen", "cond", "seed", "y", "fold", "raw_D1", "cal_D2", "score|RF@0.05", "tau05|RF@0.05", "dec05|RF@0.05",
                                           "prob|RF@0.05"} <= set(t.files)
    # a corrupted per-image file is detected by replay
    p = E["out"] / "per_image" / "test_B_s1.npz"; keep = p.read_bytes()
    try:
        tt = dict(np.load(p)); tt["score|RF@0.05"] = tt["score|RF@0.05"] + 1.0; np.savez_compressed(p, **tt)
        assert not RP.compare(E["out"])["ok"]
    finally:
        p.write_bytes(keep)
    assert RP.compare(E["out"])["ok"]


def t_p1_final_models_and_exports():
    from aawf_f3 import f3run as F3
    E = _e2e()
    out = E["out"]
    for arm in K.ARMS:
        for s in K.SEEDS:
            j = _json.loads((out / "models" / f"final_{arm}_s{s}.json").read_text(encoding="utf-8"))
            assert set(j["heads"]) == {"D1", "D2", "D3"} and j["salts"] == {"sel": "sel|final", "f2": "f2|final"} and "g10_platt" in j
            assert (out / "models" / f"final_{arm}_s{s}.pkl").is_file()
    assert not list((out / "models").glob("final_*LO*"))                   # no final models for LOFO / LOGO
    for v in ("B", "D-LOFO-jpeg", "B-LOGO-sdxl_base_1_0"):
        h = _json.loads((out / "units" / v / "s0" / "heads.json").read_text(encoding="utf-8"))
        assert all(set(x["heads"]) == {"D1", "D2", "D3"} for x in h.values())
    r = E["results"][("D", 0)]["units"]["D"]["recs"][0]
    assert {"g10_platt", "level1_oof_single", "thr_single", "tau_conds", "salts", "davg_cal"} <= set(r)
    g10 = E["eval"]["result"]["G"]["G10"]
    assert all(len(x["ci_pooled_ece"]) == 2 and len(x["ci_max_condition_ece"]) == 2 for x in g10["per_seed"])    # §6.0: calibration CIs


def t_p3_t2c_gate():
    """P2-D7 / P3: the T2c comparator consistency gate. Identical recipes, identical decisions on the 3 reference keys, max |score
    difference| <= 1e-9 (exact). Every mismatch -> FAIL -> NOT EVALUABLE. Fit-free (synthetic units and synthetic T2-format files)."""
    import copy, shutil
    from fractions import Fraction as Fr
    from aawf_f3 import f3run as F3, verdict as VD
    E = _e2e()
    units = F3.load_units(E["out"])
    assert F3.T2C_TOLERANCE == "1e-9" and F3.T2C_REFERENCE_KEYS == ["RF@0.05|ROB05", "RF|ROB05", "RF|ROB10"] and K.REFERENCE_KEYS == F3.T2C_REFERENCE_KEYS
    from aawf_f3 import t2run as T2R
    assert Fr(F3.T2C_TOLERANCE) == Fr(repr(T2R.FALLBACK_TOL))                     # the registered T2 / A1 tolerance, not a new number
    r = F3.t2c_gate(units, E["t2"], expected_hashes=None)
    assert r["status"] == "PASS" and not r["failures"], r["failures"]
    for s_ in K.SEEDS:
        ev = r["per_seed"][str(s_)]
        assert ev["recipes_compared"] == 75 and ev["recipes_identical"] and ev["row_order_identical"]
        assert all(v == 0 for v in ev["decision_mismatches"].values()) and all(x["exact"] == "0/1" for x in ev["max_abs_score_diff"].values())
    # boundary of the exact comparison (at / just below / just above)
    assert F3.t2c_within(Fr(1, 10**9)) and F3.t2c_within(Fr(1, 10**9) - Fr(1, 10**30)) and not F3.t2c_within(Fr(1, 10**9) + Fr(1, 10**30))
    assert not F3.t2c_within(1e-9)            # the binary float nearest 1e-9 is 1.0000000000000000622e-9 > 1e-9 (exact policy)
    assert F3.t2c_within(2 ** -30) and not F3.t2c_within(1.5e-9) and F3.t2c_within(0.0)

    def with_t2(mutate_t2=None, mutate_units=None, hashes=None):
        with _tempfile.TemporaryDirectory() as d:
            d = Path(d); _make_t2_like(E["out"], d)
            u2 = copy.deepcopy(units)
            if mutate_t2:
                mutate_t2(d)
            if mutate_units:
                mutate_units(u2)
            return F3.t2c_gate(u2, d, expected_hashes=hashes)

    def set_score(d, s_, m, i, v):
        f = dict(np.load(d / f"flat_new_s{s_}.npz")); a = f[f"scores|{m}"].copy(); a[i] = v; f[f"scores|{m}"] = a
        np.savez_compressed(d / f"flat_new_s{s_}.npz", **f)

    def set_unit_score(u2, s_, m, i, v):
        a = u2["B"][s_]["flat"][f"scores|{m}"].copy(); a[i] = v; u2["B"][s_]["flat"][f"scores|{m}"] = a
    # score differences on real float data: below, float(1e-9), above
    r = with_t2(lambda d: set_score(d, 1, "RF@0.05", 5, 2 ** -30), lambda u2: set_unit_score(u2, 1, "RF@0.05", 5, 0.0))
    assert r["status"] == "PASS" and r["per_seed"]["1"]["max_abs_score_diff"]["RF@0.05"]["float"] == 2 ** -30, r["failures"]
    r = with_t2(lambda d: set_score(d, 1, "RF", 7, 1e-9), lambda u2: set_unit_score(u2, 1, "RF", 7, 0.0))
    assert r["status"] == "FAIL" and any("RF" in f and "> 1e-9" in f for f in r["failures"]), r
    r = with_t2(lambda d: set_score(d, 2, "RF@0.05", 0, 1.5e-9), lambda u2: set_unit_score(u2, 2, "RF@0.05", 0, 0.0))
    assert r["status"] == "FAIL"
    # decision mismatch in each reference key
    for k in F3.T2C_REFERENCE_KEYS:
        def flip(d, k=k):
            f = dict(np.load(d / "flat_new_s0.npz")); a = f[f"dec|{k}"].copy(); a[3] = ~a[3]; f[f"dec|{k}"] = a
            np.savez_compressed(d / "flat_new_s0.npz", **f)
        r = with_t2(flip)
        assert r["status"] == "FAIL" and r["per_seed"]["0"]["decision_mismatches"][f"dec|{k}"] == 1, (k, r["failures"])
    # recipe mismatch (outer and inner)
    def outer(d):
        rc = _json.loads((d / "recs_new_s2.json").read_text()); rc[1]["recipes_outer"]["D1"]["C"] = 99.0
        (d / "recs_new_s2.json").write_text(_json.dumps(rc))
    def inner(d):
        rc = _json.loads((d / "recs_new_s0.json").read_text()); rc[4]["recipes_inner"][0]["view"] = "Vx"
        (d / "recs_new_s0.json").write_text(_json.dumps(rc))
    for mut in (outer, inner):
        r = with_t2(mut)
        assert r["status"] == "FAIL" and any("recipe mismatch" in f for f in r["failures"]), r["failures"]
    # row identity, missing files, hash check, missing unit, missing folder
    def rows(d):
        f = dict(np.load(d / "flat_new_s1.npz")); f["pos"] = f["pos"][::-1].copy(); np.savez_compressed(d / "flat_new_s1.npz", **f)
    assert with_t2(rows)["status"] == "FAIL"
    assert with_t2(lambda d: (d / "recs_new_s1.json").unlink())["status"] == "FAIL"
    with _tempfile.TemporaryDirectory() as d:
        d = Path(d); _make_t2_like(E["out"], d)
        good = {q.name: K.sha_file(q) for q in d.iterdir()}
        assert F3.t2c_gate(units, d, expected_hashes=good)["status"] == "PASS"
        bad = dict(good); bad["flat_new_s0.npz"] = "0" * 64
        r = F3.t2c_gate(units, d, expected_hashes=bad)
        assert r["status"] == "FAIL" and "missing or changed" in r["failures"][0]
    u2 = copy.deepcopy(units); del u2["B"][1]
    assert with_t2(mutate_units=lambda x: x["B"].pop(1))["status"] == "FAIL"
    assert F3.t2c_gate(units, None)["status"] == "FAIL"
    # FAIL -> NOT EVALUABLE, recorded in the outputs, no category anywhere
    with _tempfile.TemporaryDirectory() as d:
        d = Path(d)
        o = d / "exp"; shutil.copytree(E["out"], o, ignore=shutil.ignore_patterns("S_results.json", "status.json", "per_image", "G6_REPORT.md",
                                                                                   "freeze.*", "verdict*.json", "t2c_consistency.json"))
        t2 = d / "t2"; t2.mkdir(); _make_t2_like(E["out"], t2); outer(t2)
        rr = F3.evaluate_dir(o, E["photos"], E["label"], E["M"], B=10, spec_sha="t", t2_dir=t2, t0b="PASS", t2_hashes=None)
        assert rr["gates"]["T2c"] == "FAIL" and rr["status"]["verdict_status"] == "NOT EVALUABLE" and "T2c" in rr["status"]["failed_gates"]
        txt = (o / "S_results.json").read_text() + (o / "status.json").read_text()
        assert not any(c in txt for c in ("DEGRADATION-AWARE TRAINING SUPPORTED", "PARTIAL: ROBUSTNESS AT A COST", "NOT SUPPORTED"))
        t2cj = _json.loads((o / "t2c_consistency.json").read_text())
        assert t2cj["status"] == "FAIL" and t2cj["failures"]
    # the passing end-to-end run records the gate
    assert E["eval"]["gates"]["T2c"] == "PASS" and (E["out"] / "t2c_consistency.json").exists() and "T2c" in VD.PRE_FREEZE_GATES
    # the pinned T2 output hashes equal the real (unchanged) T2 files (read-only hashing)
    assert all(K.sha_file(K.ROOT / "data" / "f3_runs" / "t2" / n) == h for n, h in F3.T2_OUTPUT_SHA256.items())
    sp = F3.spec()
    assert sp["t2c_gate"]["tolerance"] == "1e-9" and sp["p2_record"]["sha256"] == "38530bd29ce8379cff92bf1051be450cc6c25c0819eeed4b1bf10829ff3cc5ab"
    assert K.sha_file(K.ROOT / sp["p2_record"]["path"]) == sp["p2_record"]["sha256"], "P2 record changed"


def t_p3_environment():
    """P2-D10 / P3: the prepared environment, checked with the F3 child's real pre-fit sequence (fit-free): lock versions, OpenBLAS
    SkylakeX x2 at 1 thread, OpenMP at 1 thread, thread variables, and the order of imports before the check in f3run.child."""
    import ast, subprocess
    from aawf_f3 import f3run as F3, probe as PR
    assert PR.PREPARED_PY.is_file()
    code = ("import sys, json; sys.path.insert(0, sys.argv[1]); from aawf_f3 import f3run as F3\n"
            "pre = sorted(m for m in ('numpy', 'scipy', 'sklearn') if m in sys.modules)\n"
            "import numpy, scipy.linalg, sklearn.linear_model\nres = {}\nok, why = F3._env_check(res)\n"
            "import importlib.metadata as md, os\n"
            "lock = {}\nfor line in open(sys.argv[2], encoding='utf-8'):\n"
            "    line = line.strip()\n    if line and not line.startswith('#') and '==' in line:\n"
            "        n, v = line.split(';')[0].split('==')[0].strip(), line.split('==')[1].split()[0].strip(' \\\\')\n        lock[n] = v\n"
            "inst = {n: md.version(n) for n in lock}\n"
            "print(json.dumps({'pre': pre, 'ok': ok, 'why': why, 'tp': res['threadpools_before'], 'versions': res['versions'], 'lock': lock, 'inst': inst,\n"
            " 'env': {v: os.environ.get(v) for v in ('OPENBLAS_CORETYPE', 'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')}}))")
    lockf = K.ROOT / "experiments" / "aawf_f3" / "env" / "requirements_t2_win_cp313.lock"
    pr = subprocess.run([str(PR.PREPARED_PY), "-I", "-B", "-c", code, str(Path(__file__).resolve().parents[1]), str(lockf)],
                        env=PR.child_env(F3.CONFIG["OPENBLAS_CORETYPE"], F3.CONFIG["threads"]), capture_output=True, text=True)
    assert pr.returncode == 0, pr.stderr[-1500:]
    r = _json.loads(pr.stdout.strip().splitlines()[-1])
    assert r["pre"] == [] and r["ok"] and r["tp"]["ok"], r
    ob = [q for q in r["tp"]["pools"] if q["internal_api"] == "openblas"]; om = [q for q in r["tp"]["pools"] if q["internal_api"] == "openmp"]
    assert len(ob) == 2 and all(q["architecture"] == "SkylakeX" and q["num_threads"] == 1 for q in ob) and om and all(q["num_threads"] == 1 for q in om)
    assert r["versions"] == {"python": "3.13.17", "numpy": "2.4.6", "scipy": "1.16.3", "scikit-learn": "1.6.1"}
    assert r["lock"] and all(r["inst"][n] == v for n, v in r["lock"].items()), {n: (v, r["inst"][n]) for n, v in r["lock"].items() if r["inst"][n] != v}
    assert r["env"] == {"OPENBLAS_CORETYPE": "SkylakeX", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    tree = ast.parse(Path(F3.__file__).read_text(encoding="utf-8"))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "child")
    imp = min(n.lineno for n in ast.walk(fn) if isinstance(n, ast.Import) and any(a.name == "numpy" for a in n.names))
    chk = min(c.lineno for c in ast.walk(fn) if isinstance(c, ast.Call) and getattr(c.func, "id", None) == "_env_check")
    assert imp < chk, "f3run.child must import numpy / SciPy / scikit-learn before the environment check"


def t_p1_f3run_approval_rules():
    from aawf_f3 import f3run as F3
    import importlib
    assert not (K.APPROVALS_DIR / "f3_experiment.json").exists(), "an F3 approval record exists"
    try:
        F3.require_f3_approval(); raise AssertionError("F3 not blocked without an approval record")
    except K.FittingNotApproved:
        pass
    try:
        F3.run(); raise AssertionError("run not blocked")
    except K.FittingNotApproved:
        pass
    base = {"operation": "f3_experiment", "approved_by": "x", "date": "2026-11-30", "spec_sha256": F3.spec_sha256(), "configuration": "k-sky_t1",
            "package_sha256": K.sha_file(F3.PACKAGE), "output_folder": "data/f3_runs/experiment", "max_executions": 1}     # P6 fields

    def refused(rec, why):
        try:
            F3.validate_approval(rec); raise AssertionError(f"accepted: {why}")
        except K.FittingNotApproved:
            pass
    refused({**base, "spec_sha256": "0" * 64}, "wrong spec")
    refused({**base, "configuration": "k-has_t1"}, "wrong configuration")
    refused({**base, "package_sha256": "0" * 64}, "wrong package")
    saved = (F3.T2_RESULT_PATH, F3.T2_RESULT_SHA256, F3.PACKAGE)
    with _tempfile.TemporaryDirectory() as d:
        try:
            F3.T2_RESULT_SHA256 = "0" * 64
            refused(base, "T2 result hash")
            F3.T2_RESULT_SHA256 = saved[1]
            F3.PACKAGE = Path(d) / "missing.zip"
            refused(base, "package missing")
        finally:
            F3.T2_RESULT_PATH, F3.T2_RESULT_SHA256, F3.PACKAGE = saved
    sp = F3.spec()
    assert sp["t2_result"]["required_final"] == "PASS (reproduced at decision level; numerical exactness not established)"
    assert sp["criteria"] == K.CRITERIA and sp["config_sha256"] == K.config_sha256() and sp["configuration"]["id"] == "k-sky_t1"
    assert "D7" in sp["decisions_2026_11_30"] and "deferred to P6" in sp["decisions_2026_11_30"]["D7"]


def t_p1_orchestrator_stdlib_and_resume():
    import subprocess
    code = ("import sys; sys.path.insert(0, sys.argv[1]); from aawf_f3 import f3run as F; F.spec_sha256(); "
            "print(sorted(m for m in ('numpy','scipy','sklearn') if m in sys.modules))")
    p = subprocess.run([sys.executable, "-I", "-c", code, str(Path(__file__).resolve().parents[1])], capture_output=True, text=True)
    assert p.returncode == 0 and p.stdout.strip() == "[]", (p.stdout, p.stderr[-500:])
    from aawf_f3 import f3run as F3
    with _tempfile.TemporaryDirectory() as d:
        d = Path(d); (d / "jobs").mkdir(); (d / "u.bin").write_bytes(b"abc")
        assert F3.job_record_ok(d, "B_s0") is None
        (d / "jobs" / "B_s0.json").write_text(_json.dumps({"status": "DONE", "files": {"u.bin": K.sha_file(d / "u.bin")}}))
        assert F3.job_record_ok(d, "B_s0") is True
        (d / "u.bin").write_bytes(b"abd")
        assert F3.job_record_ok(d, "B_s0") is False                            # changed file -> explicit decision, no silent re-run
        (d / "jobs" / "D_s0.json").write_text(_json.dumps({"status": "ERROR", "files": {}}))
        assert F3.job_record_ok(d, "D_s0") is False
    assert F3.STAGING_ORDER[0] == "propensity" and len(F3.STAGING_ORDER) == 1 + len(F3.SEED_JOBS) * 3
    assert not (K.ROOT / "data" / "f3_runs" / "experiment").exists(), "F3 experiment outputs exist"


# ================================================================================================ P1 corrections (approved 2026-12-01)
from fractions import Fraction as _Fr


def t_c_thresholds_unchanged():
    """Every registered threshold is unchanged: the exact decimal table equals core.CRITERIA value by value; config hash unchanged."""
    from aawf_f3 import exact as X
    r = X.criteria_decimal_check()
    assert r["ok"], r
    assert K.config_sha256() == "9d24004f191c023883bc66fe51b31531557d7b0be036aba455c57d8a399ac296"
    assert X.THRESHOLDS["SEL.min_delta_pool"] == "0.05"                      # design v5 §6.5 SELECTION-SENSITIVE number
    assert X.thr("G2.max_seed_wfpr") == _Fr(1, 8) and X.thr("G3.clean_auc_ni_margin") == _Fr(-1, 50) and X.thr("G10.max_pooled_ece") == _Fr(1, 20)


def t_c_exact_boundaries_G1_G2_G3():
    """At / just below / just above each threshold of G1-G3 (G4-G10: t_p1_criteria_boundaries), from exact fractions and counts."""
    from aawf_f3 import verdict as VD, exact as X
    T = {k: _Fr(v) for k, v in X.THRESHOLDS.items()}; e = _Fr(1, 10**12)
    m1, s1 = T["G1.min_mean_delta_min_tpr"], T["G1.every_seed_min_delta"]
    boot_pos = [_Fr(1, 100)] * 50
    assert VD.g1([m1] * 3, boot_pos, True)["pass"] and VD.g1([m1 + e] * 3, boot_pos, True)["pass"] and not VD.g1([m1 - e] * 3, boot_pos, True)["pass"]
    assert VD.g1([_Fr(3, 20), _Fr(1, 10), s1], boot_pos, True)["pass"] and not VD.g1([_Fr(3, 20), _Fr(1, 10) + e, s1 - e], boot_pos, True)["pass"]
    assert not VD.g1([m1] * 3, [_Fr(0)] * 50, True)["pass"]                   # CI lower exactly 0 fails '> 0'
    assert not VD.g1([m1] * 3, boot_pos, False)["pass"]                       # Holm not rejected
    w, sw, inc = T["G2.max_mean_wfpr"], T["G2.max_seed_wfpr"], T["G2.max_mean_increase"]
    assert VD.g2([w] * 3, [inc] * 3)["pass"] and not VD.g2([w + e] * 3, [inc] * 3)["pass"] and not VD.g2([w] * 3, [inc + e] * 3)["pass"]
    assert VD.g2([sw, w, w - (sw - w)], [0] * 3)["pass"] and not VD.g2([sw + e, w, w - (sw - w) - e], [0] * 3)["pass"]
    nm = T["G3.clean_auc_ni_margin"]
    assert VD.g3([nm] * 50, [0] * 3)["pass"] and VD.g3([nm + e] * 50, [0] * 3)["pass"] and not VD.g3([nm - e] * 50, [0] * 3)["pass"]
    # integer counts at n = 119: 5/119 passes and 6/119 fails 'every seed <= 0.125'? (14/119 = 0.1176 passes, 15/119 = 0.1261 fails)
    assert VD.g2([(14, 119)] * 3, [0] * 3)["max_seed_wfpr"] < 0.125 and VD.g2([_Fr(14, 119), _Fr(1, 119), _Fr(1, 119)], [0] * 3)["pass"]
    assert not VD.g2([_Fr(15, 119), _Fr(1, 119), _Fr(1, 119)], [0] * 3)["pass"]
    # documented consequence of exact thresholds: a MEASURED float 0.05 (binary value above 1/20) fails '<= 0.05'
    assert not X.cmp(0.05, "<=", "G10.max_pooled_ece") and X.cmp(_Fr(1, 20), "<=", "G10.max_pooled_ece")


def t_c_ties_zeros_ci_pvalues():
    from aawf_f3 import verdict as VD, exact as X, metrics as MT
    # G6 exact tie decided by '>=' (float means differ for these counts): passes
    r = VD.g6_family([_Fr(1, 119)] * 3, [_Fr(0, 119), _Fr(0, 119), _Fr(9, 119)], [_Fr(0, 119), _Fr(3, 119), _Fr(6, 119)])
    assert r["clause_tpr"] and r["pass"] and r["exact"]["mean_delta"] == "0/1"
    assert float(np.mean([k / 119 for k in (0, 0, 9)])) < float(np.mean([k / 119 for k in (0, 3, 6)]))   # the float artefact avoided
    # exact-zero replicate (-6, 5, 1)/119: float mean is +5.8e-19, exact is 0 -> counted '<= 0'
    z = X.mean([_Fr(-6, 119), _Fr(5, 119), _Fr(1, 119)])
    assert z == 0 and float(np.mean([-6 / 119, 5 / 119, 1 / 119])) > 0
    assert X.p_one_sided([z, _Fr(1, 10), _Fr(1, 10)]) == _Fr(2, 4) and MT.one_sided_p(np.array([float(np.mean([-6 / 119, 5 / 119, 1 / 119])), .1, .1])) == 0.25
    # exact percentile = numpy 'linear' definition
    rng = np.random.default_rng(3)
    for n in (7, 50, 2000):
        v = [_Fr(int(k), 119) for k in rng.integers(-20, 21, n)]
        for q in (_Fr(1, 40), _Fr(39, 40), _Fr(1, 2)):
            assert abs(float(X.percentile(v, q)) - float(np.percentile([float(x) for x in v], float(q) * 100))) < 1e-12
    assert X.ci([_Fr(k) for k in range(2000)]) == (_Fr(49975, 1000), _Fr(1949025, 1000))


def t_c_holm_exact_and_adjusted():
    from aawf_f3 import exact as X, metrics as MT
    rej, adj = X.holm({"H1": _Fr("0.004"), "H3": _Fr("0.012"), "H2": _Fr("0.03"), "H4": _Fr("0.2")})
    assert adj == {"H1": _Fr("0.016"), "H3": _Fr("0.036"), "H2": _Fr("0.06"), "H4": _Fr("0.2")}
    assert rej == {"H1": True, "H3": True, "H2": False, "H4": False}
    rng = np.random.default_rng(5)
    for _ in range(300):
        p = {f"H{i}": _Fr(int(k), 2001) for i, k in zip(range(1, 5), rng.integers(1, 200, 4))}
        r, a = X.holm(p)
        assert all(r[k] == (a[k] <= _Fr(1, 20)) for k in p), (p, r, a)                 # rejection <=> adjusted p <= alpha
        assert r == MT.holm({k: float(v) for k, v in p.items()}) or any(abs(float(v) - 0.05 / j) < 1e-12 for v in p.values() for j in range(1, 5))
    from aawf_f3 import evaluate as EV
    E = _e2e()
    res = E["eval"]["result"]
    for H, t in res["tests"].items():
        assert abs(t["p_holm_adjusted"] - float(_Fr(t["exact"]["p_holm_adjusted"]))) < 1e-15 and t["p_holm_adjusted"] >= t["p_one_sided"]
    for k, txt in res["wording"].items():                                              # §6.6 'Holm p' = adjusted p
        if k.startswith("G8|"):
            H = "H2" if k.endswith("CLIP") else "H3"
            assert f"Holm p {round(res['tests'][H]['p_holm_adjusted'], 4)})" in txt
        if k == "G9":
            assert f"Holm p {round(res['tests']['H4']['p_holm_adjusted'], 4)})" in txt


def t_c_bootstrap_procedure():
    """Approved bootstrap tests (prototyped in the clarification report; 5/5) + exactness."""
    from aawf_f3 import metrics as MT
    conds = ["clean", "blur0.8"]
    rng = np.random.default_rng(7)

    def make(shift):
        pos = np.repeat(np.arange(8), 4); cond = np.tile(np.repeat(conds, 2), 8); y = np.tile([0, 1], 16)
        s = np.round(rng.normal(0, 1, len(pos)) + 1.2 * y + shift * y * (cond == "blur0.8"), 3)
        fold = (pos >= 4).astype(int)
        folds = {o: {"pos": pos[fold != o], "cond": cond[fold != o], "y": y[fold != o], "oof": np.round(s[fold != o] + rng.normal(0, .2, (fold != o).sum()), 3)} for o in (0, 1)}
        return {"test": {"pos": pos, "cond": cond, "y": y, "score": s, "fold": fold}, "folds": folds}
    rB, rD = make(0.0), make(0.8)
    PB, PD = MT.Prepared(rB, conds, conds, conds), MT.Prepared(rD, conds, conds, conds)
    W = MT.boot_weights(8, 50, 0)
    # (1) zero-weight photo vanishes from the fold-1 threshold
    w = np.ones(8); w[2] = 0
    f1 = rB["folds"][1]; m = lambda c: (f1["y"] == 0) & (f1["cond"] == c) & (f1["pos"] != 2)
    assert PB.quantities(w)["tau"][1] == max(MT.weighted_tau(f1["oof"][m(c)], np.ones(int(m(c).sum()))) for c in conds)
    # (2) integer weights == physically duplicated photos (new ids)
    w = W[1].astype(int)

    def expand(r):
        ids = {}; nid = 0
        for i in range(8):
            ids[i] = list(range(nid, nid + int(w[i]))); nid += int(w[i])
        def ex(src):
            out = {k: [] for k in src}
            for j in range(len(src["pos"])):
                for new in ids[int(src["pos"][j])]:
                    for k in src:
                        out[k].append(new if k == "pos" else src[k][j])
            return {k: np.asarray(v) for k, v in out.items()}
        return {"test": ex(r["test"]), "folds": {o: ex(f) for o, f in r["folds"].items()}}
    qa, qb = PB.quantities(W[1]), MT.Prepared(expand(rB), conds, conds, conds).quantities(None)
    assert qa["tau"] == qb["tau"] and qa["fpr"] == qb["fpr"] and qa["tpr"] == qb["tpr"]
    xa, xb = PB.quantities_exact(W[1]), MT.Prepared(expand(rB), conds, conds, conds).quantities_exact(None)
    assert xa["fpr"] == xb["fpr"] and xa["tpr"] == xb["tpr"] and xa["auc"] == xb["auc"]
    # (3) identical arms -> every replicate delta exactly 0 -> p = 1
    PB2 = MT.Prepared(rB, conds, conds, conds)
    from aawf_f3 import exact as X
    d = [min(PB.quantities_exact(x)["tpr"].values()) - min(PB2.quantities_exact(x)["tpr"].values()) for x in W]
    assert all(v == 0 for v in d) and X.p_one_sided(d) == 1
    # (4) identical seed records -> identical replicate values (shared weights across seeds)
    PD2 = MT.Prepared(rD, conds, conds, conds)
    assert all(PD.quantities_exact(x) == PD2.quantities_exact(x) for x in W)
    # (5) the matrix is the default_rng(0) draw order
    r0 = np.random.default_rng(0)
    assert all(np.array_equal(W[b], np.bincount(r0.integers(0, 8, 8), minlength=8)) for b in range(50))
    # exact vs float agree; exact AUC equals the float AUC
    for x in W[:10]:
        qf, qe = PD.quantities(x), PD.quantities_exact(x)
        assert all(abs(qf["fpr"][c] - float(qe["fpr"][c])) < 1e-15 and abs(qf["tpr"][c] - float(qe["tpr"][c])) < 1e-15 for c in conds)
        assert all(abs(qf["auc"][c] - float(qe["auc"][c])) < 1e-12 for c in conds)
    try:
        PB.quantities_exact(np.full(8, 0.5)); raise AssertionError("non-integer weights accepted for exact quantities")
    except ValueError:
        pass


def t_c_g6_flags_and_report():
    from aawf_f3 import verdict as VD
    F = lambda *k: [_Fr(x, 119) for x in k]
    # decision-review example (blur): the mean passes, seed 2 is much worse -> PASS + SEED-INCONSISTENT (seed 2)
    r = VD.g6_family(F(10, 11, 26), F(54, 50, 12), F(30, 30, 30))
    assert r["pass"] and r["exact"]["mean_fpr_h_D"] == "47/357" and r["exact"]["mean_min_tpr_h_D"] == "116/357" and r["exact"]["mean_min_tpr_h_B"] == "30/119"
    assert r["flags"] == ["SEED-INCONSISTENT: seed 2"]
    z = VD.g6_family(F(2, 3, 4), F(0, 0, 0), F(0, 0, 0))                    # both arms zero: passes as registered, flagged
    assert z["pass"] and z["flags"] == ["NO DETECTION IN FAMILY (both arms)"]
    g = VD.g6({"blur": {"fpr_h_D_seeds": F(10, 11, 26), "min_tpr_h_D_seeds": F(54, 50, 12), "min_tpr_h_B_seeds": F(30, 30, 30)},
               "resize": {"fpr_h_D_seeds": F(5, 5, 5), "min_tpr_h_D_seeds": F(40, 40, 40), "min_tpr_h_B_seeds": F(20, 20, 20)},
               "jpeg": {"fpr_h_D_seeds": F(5, 5, 5), "min_tpr_h_D_seeds": F(20, 20, 20), "min_tpr_h_B_seeds": F(21, 20, 20)},
               "noise": {"fpr_h_D_seeds": F(2, 3, 4), "min_tpr_h_D_seeds": F(0, 0, 0), "min_tpr_h_B_seeds": F(0, 0, 0)}})
    assert g["pass"] is False and g["families_failing"] == ["jpeg"]          # one family cannot be compensated by the others
    rep = _e2e()["eval"]["result"]["g6_report"]
    for h in K.FAMILIES:
        assert f"Family: {h}  (conditions: {', '.join(K.FAMILIES[h])})" in rep
    for part in ("| Seed | D worst FPR_h [cond] | D min-TPR_h [cond] | B min-TPR_h [cond] | B worst FPR_h [cond] | Δ min-TPR (D − B) |", "| Mean |",
                 "Clause FPR (mean <= 0.15)", "Family result:", "Flags (descriptive, not criteria):", "h-related unseen", "Overall G6 result:", "95% CI"):
        assert part in rep, part
    assert rep.count("| 0 |") == 4 and rep.count("| 2 |") == 4
    import re
    assert len(re.findall(r"\d+/\d+ = \d\.\d{4}", rep)) >= 4 * (3 * 5 + 4)       # exact fractions next to decimals


def t_c_gate_status_enforcement():
    """NOT EVALUABLE / PROVISIONAL / FINAL (decision review §4)."""
    import shutil
    from aawf_f3 import verdict as VD, f3run as F3, freeze as FZ
    lab = VD.comparator_label(VD.T2_FINAL_DECISION)
    oc = {"category": "NOT SUPPORTED", "qualifiers": ["X"]}
    allpre = {k: "PASS" for k in VD.PRE_FREEZE_GATES}
    r = VD.status_record({**allpre, "T0b": "PENDING"}, oc, lab)
    assert r["verdict_status"] == "NOT EVALUABLE" and "provisional_outcome" not in r and "verdict" not in r and "NOT SUPPORTED" not in _json.dumps(r)
    r = VD.status_record({**allpre, "T3": "FAIL"}, oc, lab)
    assert r["verdict_status"] == "NOT EVALUABLE" and r["failed_gates"] == ["T3"] and "NOT SUPPORTED" not in _json.dumps(r)
    r = VD.status_record(allpre, oc, lab)                                     # T4 / T5_CX absent = PENDING
    assert r["verdict_status"] == "PROVISIONAL" and "verdict" not in r and r["statement"].startswith("F3 provisional outcome (not a verdict): NOT SUPPORTED")
    assert set(r["pending_gates"]) == {"T4", "T5_CX"}
    r = VD.status_record({**allpre, "T4": "PASS", "T5_CX": "PASS"}, oc, lab)
    assert r["verdict_status"] == "FINAL" and r["verdict"] == "NOT SUPPORTED" and r["statement"].startswith("F3 verdict: NOT SUPPORTED")
    r = VD.status_record({**allpre, "T4": "PASS", "T5_CX": "FAIL"}, oc, lab)
    assert r["verdict_status"] == "NOT EVALUABLE" and "NOT SUPPORTED" not in _json.dumps(r)
    for bad in ("passed", True, "deferred"):
        try:
            VD.status_record({**allpre, "T0b": bad}, oc, lab); raise AssertionError(bad)
        except ValueError:
            pass
    # T0(b) pending blocks execution even with an otherwise valid approval record
    saved = (F3.package_matches_tree,)
    try:
        F3.package_matches_tree = lambda package=F3.PACKAGE: {"ok": True, "mismatches": []}
        rec = {"operation": "f3_experiment", "approved_by": "x", "date": "2026-12-01", "spec_sha256": F3.spec_sha256(), "configuration": "k-sky_t1",
               "package_sha256": K.sha_file(F3.PACKAGE), "output_folder": "data/f3_runs/experiment", "max_executions": 1}      # P6 fields
        try:
            F3.validate_approval(rec); raise AssertionError("executed with T0(b) pending")
        except K.FittingNotApproved as e:
            assert "T0(b)" in str(e)
    finally:
        F3.package_matches_tree, = saved
    assert F3.t0b_status()[0] == "PENDING"
    # evaluation-level behaviour on copies of the synthetic experiment directory
    E = _e2e()
    with _tempfile.TemporaryDirectory() as d:
        def fresh(name):
            dst = Path(d) / name
            shutil.copytree(E["out"], dst, ignore=shutil.ignore_patterns("S_results.json", "status.json", "per_image", "G6_REPORT.md", "freeze.*", "verdict*.json", "t2c_consistency.json"))
            return dst
        from aawf_f3 import testkit as TK
        M = E["M"]
        cats = ("DEGRADATION-AWARE TRAINING SUPPORTED", "PARTIAL: ROBUSTNESS AT A COST", "NOT SUPPORTED")
        o1 = fresh("t0b_pending")
        r1 = F3.evaluate_dir(o1, E["photos"], E["label"], M, B=10, spec_sha="t", t2_dir=None)          # default T0(b): PENDING
        txt = (o1 / "S_results.json").read_text(encoding="utf-8") + (o1 / "status.json").read_text(encoding="utf-8")
        assert r1["status"]["verdict_status"] == "NOT EVALUABLE" and r1["gates"]["T0b"] == "PENDING" and r1["result"] is None
        assert not any(c in txt for c in cats) and not (o1 / "verdict.json").exists()
        o2 = fresh("provisional")
        r2 = F3.evaluate_dir(o2, E["photos"], E["label"], M, B=10, spec_sha="t", t2_dir=E["t2"], t0b="PASS", t2_hashes=None)
        st = _json.loads((o2 / "status.json").read_text(encoding="utf-8"))
        assert st["verdict_status"] == "PROVISIONAL" and "verdict" not in st and not (o2 / "verdict.json").exists()
        assert st["provisional_outcome"]["category"] in cats and _json.loads((o2 / "S_results.json").read_text(encoding="utf-8")).get("verdict") is None
        F3.freeze_dir(o2, {"spec_sha256": "t", "package_sha256": "t", "approval": None, "locked_utc": "x"})
        frozen = FZ.tree_hashes(o2)
        o3 = Path(d) / "failcx"; shutil.copytree(o2, o3)
        rf = F3.finalize(o2, "PENDING")
        assert rf["verdict_status"] == "PROVISIONAL" and not (o2 / "final_status.json").exists()
        rf = F3.finalize(o2, "PASS")
        assert rf["verdict_status"] == "FINAL" and rf["verdict"] == st["provisional_outcome"]["category"] and (o2 / "verdict.json").exists()
        assert {k: v for k, v in FZ.tree_hashes(o2).items() if k in frozen} == frozen        # frozen files unchanged
        FZ.require_freeze(o2)
        rx = F3.finalize(o3, "FAIL")
        assert rx["verdict_status"] == "NOT EVALUABLE" and not (o3 / "verdict.json").exists() and not any(c in _json.dumps(rx) for c in cats)
        o4 = fresh("t3fail")
        rr = _json.loads((o4 / "units" / "D" / "s0" / "recs.json").read_text(encoding="utf-8")); rr[0]["thr"]["RF@0.05"]["ROB05"] += 1.0
        (o4 / "units" / "D" / "s0" / "recs.json").write_text(_json.dumps(rr), encoding="utf-8")
        r4 = F3.evaluate_dir(o4, E["photos"], E["label"], M, B=10, spec_sha="t", t2_dir=E["t2"], t0b="PASS", t2_hashes=None)
        txt = (o4 / "S_results.json").read_text(encoding="utf-8") + (o4 / "status.json").read_text(encoding="utf-8")
        assert r4["status"]["verdict_status"] == "NOT EVALUABLE" and r4["gates"]["T3"] == "FAIL" and not any(c in txt for c in cats)


# ================================================================================================ Integration Option A, Step 1 (2026-12-01)
# Fit-free: no real scikit-learn fit (no_real_fit), stub level 0, fake level 1, small synthetic dimensions; audit hooks only in
# fresh subprocesses (they cannot be removed); nothing is written inside the repository.
_SMALL = {"clip": 8, "dino": 12}


def t_i_spec_jobs_counts():
    from aawf_f3 import integration as I
    assert I.OPERATION == "f3_integration_check_attempt2" and I.OPERATION != "f3_experiment" and I.ATTEMPT == 2
    assert I.OUT == K.ROOT / "data" / "f3_runs" / "integration_check" / "attempt2" and I.INT_ROOT == I.OUT.parent
    assert I.spec()["outputs"].startswith("data/f3_runs/integration_check/attempt2/") and I.spec()["attempt1_preserved"]["spec_sha256"].startswith("da3dd91d")
    assert I.TOTALS == {"level0": 5544, "f2": 16, "f1": 5, "davg": 9, "g10": 16, "propensity_fits": 5}, I.TOTALS
    assert I.EXECUTED == {"level0": 6039, "f2": 21, "f1": 6, "davg": 9, "g10": 21, "propensity_fits": 5}, I.EXECUTED   # incl. B_repeat
    assert set(I.spec()["safety_2026_12_01"]) == {"A_termination", "B_writes", "C_snapshot", "D_fail_fast"}
    assert set(I.JOBS) == {"B", "D", "D_half", "B_pool", "D_pool", "D-LOFO-blur", "D-LOFO-resize", "D-LOFO-jpeg", "D-LOFO-noise",
                           "D-LOGO-sdxl_base_1_0", "B-LOGO-sdxl_base_1_0", "final_D", "propensity", "B_repeat"}
    assert I.RUN_ORDER[-1] == "B_repeat" and I.JOBS["B_repeat"]["level0"] == I.JOBS["B"]["level0"]
    sp = I.spec()
    assert sp["banner"] == "SOFTWARE INTEGRATION CHECK — SYNTHETIC DATA — NOT F3 EVIDENCE — NO SCIENTIFIC RESULT"
    assert set(sp["not_called"]) == {"evaluate", "verdict", "status_record", "export", "replay", "freeze"} and sp["synthetic_data"]["stored"] is False
    assert I.spec_sha256() == I.spec_sha256() and len(I.spec_sha256()) == 64
    assert sum(I.GEN_COUNTS.values()) == I.N_PHOTOS == 119 and I.DIMS == {"clip": 512, "dino": 768}


def t_i_synthetic_data():
    from aawf_f3 import integration as I
    F1_, M1, O1, P1, m1 = I.synth_data(dims=_SMALL)
    F2_, M2, O2, P2, m2 = I.synth_data(dims=_SMALL)
    assert m1 == m2 and P1 == P2                                                        # deterministic from the seed
    assert I.synth_data(seed=1, dims=_SMALL)[4] != m1
    assert [p["group"] for p in P1] == [f"synth:{i:03d}" for i in range(119)]
    assert {g: sum(p["gen"] == g for p in P1) for g in I.GEN_COUNTS} == I.GEN_COUNTS
    assert sorted(F1_) == sorted(K.K_TRAIN + K.K_UNK)
    for c in F1_:
        for v in ("Vg", "Vn"):
            for b, d in _SMALL.items():
                types = set(F1_[c][v][b])
                assert types == ({"A", "F", "A1", "V"} if c in K.K_TRAIN else {"A", "F"}), (c, types)
                assert all(x.shape == (119, d) and np.isfinite(x).all() for x in F1_[c][v][b].values())
        assert M1[c]["A"].shape == (119, 17) and O1[c]["F"].shape == (119, 17)
    # measurements: condition-cell signal, class-independent (A and F drawn from the same distribution)
    cell_gap = np.abs(M1["clean"]["A"].mean(0) - M1["noise4"]["A"].mean(0)).mean()
    class_gap = np.abs(M1["clean"]["A"].mean(0) - M1["clean"]["F"].mean(0)).mean()
    assert cell_gap > 3 * class_gap, (cell_gap, class_gap)
    # classes separable but not identical in features
    a, f = F1_["clean"]["Vg"]["clip"]["A"], F1_["clean"]["Vg"]["clip"]["F"]
    assert np.abs(a.mean(0) - f.mean(0)).mean() > 0.05
    Z = I.synth_zout(F1_, P1)
    assert set(Z) == {"D1", "D2", "D3"} and all(np.isfinite(v).all() for d in Z.values() for v in d.values())


def t_i_no_project_inputs():
    import ast
    from aawf_f3 import integration as I
    src = Path(I.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    mods = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names} | {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    names = {a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for a in n.names}
    assert "inputs" not in names and not any(m and m.endswith(".inputs") for m in mods), (mods, names)
    for bad in ("s_photos", "load_s_inputs", "verify_inputs", "RUN3_GPU_TAR", "F1_DIR", "F2_DIR", "guard_path("):
        assert bad not in src, bad
    calls = {n.func.attr for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
    assert not calls & {"evaluate", "evaluate_dir", "status_record", "export_all", "compare", "write_freeze", "verdict", "outcome"}, calls
    # restricted paths classified correctly (pure function; no hook installed here)
    roots = I.allowed_roots()
    for p in (K.ROOT / "data" / "incoming" / "aawf_fusion_p1" / "x.npz", K.ROOT / "data" / "incoming" / "aawf_fusion_p1(1)" / "a",
              K.ROOT / "data" / "f3_runs" / "t2" / "T2_RESULT.json", K.ROOT / "experiments" / "aawf_f3" / "frozen_test_split.json",
              K.ROOT / "data" / "colab_runs" / "x.json", K.ROOT / "docs" / "AAWF_F3_DEGRADATION_AWARE_DESIGN.md", K.ROOT / "reports" / "x.md"):
        assert not I.classify(p, roots)[0], p
    for p in (I.OUT / "job_B.json", K.ROOT / "experiments" / "aawf_f3" / "aawf_f3" / "core.py", K.F2_PACKAGE,
              K.ROOT / "experiments" / "aawf_f3" / "_frozen_cache" / "x.py"):
        assert I.classify(p, roots)[0], p


def _audit_proc(body, d, job="X"):
    """Run `body` in a fresh `python -I -B` process after installing the integration audit (allow-list + write root d/out, job `job`).
    -> (returncode, stdout, stderr, job record or None). Temporary files only."""
    import subprocess
    code = ("import sys, os, json, shutil; sys.path.insert(0, sys.argv[1]); from aawf_f3 import integration as I\n"
            "d = sys.argv[2]; a = I.Audit(I.allowed_roots(out=d + '/out'), write_root=d + '/out', job=sys.argv[3]).install()\n" + body +
            "\nprint('REACHED_END')")
    p = subprocess.run([sys.executable, "-I", "-B", "-c", code, str(Path(__file__).resolve().parents[1]), str(d), job], capture_output=True, text=True)
    jr = Path(d) / "out" / f"job_{job}.json"
    return p.returncode, p.stdout, p.stderr, (_json.loads(jr.read_text(encoding="utf-8")) if jr.exists() else None)


def _audit_tree(d):
    d = Path(d)
    for rel in ("out/ok.txt", "out/frozen_test_split.json", "data/incoming/x.txt", "other/y.txt", "other/z.txt"):
        (d / rel).parent.mkdir(parents=True, exist_ok=True); (d / rel).write_text("x")
    return d


def t_i_audit_hook_subprocess():
    """Reads: allowed path opened; restricted pattern (even inside the allowed folder), data/incoming and anything outside the allow-list
    are refused, each refusal ENDING the process with exit code 3 and an INVALID job record."""
    with _tempfile.TemporaryDirectory() as d:
        d = _audit_tree(d)
        rc, so, se, jr = _audit_proc("open(d + '/out/ok.txt').read(); print('OK_READ')", d)
        assert rc == 0 and "OK_READ" in so and "REACHED_END" in so and jr is None, (rc, se[-400:])
        for rel, why in (("out/frozen_test_split.json", "restricted pattern"), ("data/incoming/x.txt", "restricted pattern"), ("other/y.txt", "outside allow-list")):
            rc, so, se, jr = _audit_proc(f"open(d + '/{rel}').read()", d, job="R")
            assert rc == 3 and "REACHED_END" not in so and jr["status"] == "INVALID" and jr["terminated_by_audit"], (rel, rc, so, se[-300:])
            assert jr["denied"]["path"].endswith(rel) and why in jr["denied"]["reason"] and jr["denied"]["kind"] == "read" and jr["job"] == "R"
            (d / "out" / "job_R.json").unlink()


def t_i_terminate_on_refusal():
    """Correction A: a library that CATCHES the refusal cannot continue: the process ends at the refused access (exit 3), nothing after
    it runs, and the job record (INVALID, path, reason, event, job) is written."""
    with _tempfile.TemporaryDirectory() as d:
        d = _audit_tree(d)
        body = ("try:\n    open(d + '/data/incoming/x.txt').read()\nexcept Exception:\n    pass\n"
                "open(d + '/out/continued.txt', 'w').write('library continued')")
        rc, so, se, jr = _audit_proc(body, d, job="T")
        assert rc == 3 and not (d / "out" / "continued.txt").exists() and "REACHED_END" not in so
        assert jr == {"job": "T", "banner": jr["banner"], "status": "INVALID", "terminated_by_audit": True, "denied": jr["denied"],
                      "n_allowed_opens_before": jr["n_allowed_opens_before"], "exit_code": 3}
        assert jr["denied"]["event"] == "open" and jr["denied"]["path"].endswith("data/incoming/x.txt") and jr["denied"]["job"] == "T"


def t_i_write_restrictions():
    """Correction B: writes and modifying file operations are allowed only inside the integration folder; every prohibited write ends
    the process (exit 3) without modifying the target."""
    with _tempfile.TemporaryDirectory() as d:
        d = _audit_tree(d)
        ok_body = ("open(d + '/out/w.txt', 'w').write('a'); open(d + '/out/w.txt', 'a').write('b'); os.replace(d + '/out/w.txt', d + '/out/w2.txt')\n"
                   "os.mkdir(d + '/out/sub'); open(d + '/out/sub/x.bin', 'wb').write(b'1'); os.remove(d + '/out/sub/x.bin'); os.rmdir(d + '/out/sub')\n"
                   "fd = os.open(d + '/out/fd.txt', os.O_WRONLY | os.O_CREAT); os.write(fd, b'1'); os.close(fd); shutil.copyfile(d + '/out/w2.txt', d + '/out/w3.txt')\n"
                   "print('WRITES_OK')")
        rc, so, se, jr = _audit_proc(ok_body, d)
        assert rc == 0 and "WRITES_OK" in so and jr is None and (d / "out" / "w3.txt").read_text() == "ab", (rc, se[-500:])
        cases = {"open w": ("open(d + '/other/new.txt', 'w').write('x')", "other/new.txt", lambda: not (d / "other" / "new.txt").exists()),
                 "open a": ("open(d + '/other/y.txt', 'a').write('x')", "other/y.txt", lambda: (d / "other" / "y.txt").read_text() == "x"),
                 "open r+": ("open(d + '/other/y.txt', 'r+').write('z')", "other/y.txt", lambda: (d / "other" / "y.txt").read_text() == "x"),
                 "os.open": ("os.open(d + '/other/fd.txt', os.O_WRONLY | os.O_CREAT)", "other/fd.txt", lambda: not (d / "other" / "fd.txt").exists()),
                 "Path.write_text": ("from pathlib import Path; Path(d + '/other/p.txt').write_text('x')", "other/p.txt", lambda: not (d / "other" / "p.txt").exists()),
                 "os.replace out->in": ("os.replace(d + '/out/ok.txt', d + '/other/moved.txt')", "other/moved.txt",
                                        lambda: (d / "out" / "ok.txt").exists() and not (d / "other" / "moved.txt").exists()),
                 "os.rename in->out": ("os.rename(d + '/other/z.txt', d + '/out/z.txt')", "other/z.txt", lambda: (d / "other" / "z.txt").exists()),
                 "os.remove": ("os.remove(d + '/other/z.txt')", "other/z.txt", lambda: (d / "other" / "z.txt").exists()),
                 "os.mkdir": ("os.mkdir(d + '/other/newdir')", "other/newdir", lambda: not (d / "other" / "newdir").exists()),
                 "shutil.copyfile": ("shutil.copyfile(d + '/out/ok.txt', d + '/other/copy.txt')", "other/copy.txt", lambda: not (d / "other" / "copy.txt").exists()),
                 "shutil.rmtree": ("shutil.rmtree(d + '/other')", "other", lambda: (d / "other" / "z.txt").exists()),
                 "os.utime": ("os.utime(d + '/other/z.txt')", "other/z.txt", lambda: True),
                 "os.chmod": ("os.chmod(d + '/other/z.txt', 0o444)", "other/z.txt", lambda: True),
                 "write into package": ("open(sys.argv[1] + '/aawf_f3/_tamper.txt', 'w').write('x')", "aawf_f3/_tamper.txt",
                                        lambda: not (Path(__file__).resolve().parent / "_tamper.txt").exists())}
        for name, (body, target, unchanged) in cases.items():
            rc, so, se, jr = _audit_proc(body, d, job="W")
            assert rc == 3 and "REACHED_END" not in so and jr and jr["status"] == "INVALID", (name, rc, so, se[-400:])
            assert jr["denied"]["kind"] == "write" and jr["denied"]["path"].endswith(target) and "outside the integration output folder" in jr["denied"]["reason"], (name, jr)
            assert unchanged(), name
            (d / "out" / "job_W.json").unlink()
    from aawf_f3 import integration as I
    cmd = I.child_command("py", "B", "out")
    assert cmd[1:3] == ["-I", "-B"], cmd


def t_i_snapshot_and_fail_fast():
    """Correction C (snapshot comparison) and D (fail-fast) on the real orchestration logic with a fake spawn (no child process, no fit)."""
    from aawf_f3 import integration as I
    with _tempfile.TemporaryDirectory() as d:
        d = Path(d)
        root = d / "repo"; (root / "reports").mkdir(parents=True); (root / "reports" / "a.md").write_text("a"); (root / "reports" / "b.md").write_text("b")
        snap = lambda: I.protected_snapshot(root, ["reports/*"])
        out = d / "out"; out.mkdir()
        spawned = []

        def spawn_ok(n):
            spawned.append(n); (out / f"job_{n}.json").write_text(_json.dumps({"job": n, "status": "DONE", "outputs_digest": "same"})); return 0
        log = I.orchestrate(out, spawn_ok, snapshot=snap)
        assert spawned == I.RUN_ORDER and log["stopped_after"] is None and log["summary"]["snapshot_identical"]
        # D: the third job is INVALID (terminated by the audit) -> the run stops; remaining jobs NOT RUN; evidence in the report
        for f in out.iterdir():
            f.unlink()
        spawned.clear()

        def spawn_bad(n):
            if len(spawned) == 2:                                            # the third job is refused by the audit
                spawned.append(n)
                (out / f"job_{n}.json").write_text(_json.dumps({"job": n, "status": "INVALID", "terminated_by_audit": True,
                                                                "denied": {"event": "open", "kind": "read", "path": "/x/data/incoming/f.npz",
                                                                           "reason": "restricted pattern /data/incoming", "job": n}}))
                return 3
            return spawn_ok(n)
        log = I.orchestrate(out, spawn_bad, snapshot=snap)
        third = I.RUN_ORDER[2]
        assert log["stopped_after"] == third and [c["job"] for c in log["children"]] == I.RUN_ORDER[:3], log["children"]
        rep = (out / "INTEGRATION_REPORT.md").read_text(encoding="utf-8")
        assert "INTEGRATION FAIL" in rep and f"stopped after job `{third}`" in rep and "REFUSED ACCESS" in rep and "/x/data/incoming/f.npz" in rep
        assert all(log["summary"]["jobs"][n] == "NOT RUN (fail-fast)" for n in I.RUN_ORDER[3:]) and log["summary"]["jobs"][third] == "INVALID"
        # D: a child that exits without a record is ERROR and stops the run
        for f in out.iterdir():
            f.unlink()
        log = I.orchestrate(out, lambda n: 1, snapshot=snap)
        assert log["stopped_after"] == I.RUN_ORDER[0] and log["summary"]["jobs"][I.RUN_ORDER[0]] == "ERROR"
        # C: a protected file changed during the run -> reported, run FAILS
        for f in out.iterdir():
            f.unlink()

        def spawn_tamper(n):
            if n == "D":
                (root / "reports" / "a.md").write_text("changed"); (root / "reports" / "c.md").write_text("new"); (root / "reports" / "b.md").unlink()
            return spawn_ok(n)
        log = I.orchestrate(out, spawn_tamper, snapshot=snap)
        diff = _json.loads((out / "snapshot_diff.json").read_text(encoding="utf-8"))
        assert diff == {"changed": ["reports/a.md"], "removed": ["reports/b.md"], "added": ["reports/c.md"], "n_before": 2, "n_after": 2, "identical": False}
        rep = (out / "INTEGRATION_REPORT.md").read_text(encoding="utf-8")
        assert "INTEGRATION FAIL" in rep and "CHANGED: reports/a.md" in rep and "REMOVED: reports/b.md" in rep and "ADDED: reports/c.md" in rep
    s = I.protected_snapshot()
    assert len(s) > 100 and any(k.startswith("experiments/aawf_f3/dist/") for k in s) and any(k.startswith("experiments/aawf_f3/approvals/") for k in s)
    assert not any(k.startswith(("data/incoming", "data/colab_runs")) or "__pycache__" in k for k in s)
    assert sum(k.startswith("data/f3_runs/integration_check/") for k in s) == 11                                       # attempt-1 evidence protected
    assert not any(k.startswith("data/f3_runs/integration_check/attempt2") for k in s)                                  # the active output folder is not snapshotted


def t_i_audit_allowlist_imports():
    """Under the audit hook, the imports and set-up a real child performs (numpy, SciPy, scikit-learn, threadpoolctl, version read,
    frozen-code load, model construction WITHOUT fitting, synthetic data) open nothing outside the allow-list and write nothing outside
    the output folder (fresh -I -B process)."""
    import subprocess
    with _tempfile.TemporaryDirectory() as d:
        code = ("import sys, json; sys.path.insert(0, sys.argv[1]); from aawf_f3 import integration as I, core as K, probe as PR\n"
                "a = I.Audit(I.allowed_roots(out=sys.argv[2]), write_root=sys.argv[2], job='imports').install()\n"
                "import numpy, scipy.linalg, sklearn.linear_model, sklearn.preprocessing, sklearn.pipeline, threadpoolctl\n"
                "threadpoolctl.threadpool_info(); PR._versions(); M = K.load_frozen(); m = M['K9'].make_model(1.0)\n"
                "I.synth_data(dims={'clip': 8, 'dino': 12}); s = a.summary()\n"
                "print(json.dumps({'n_denied': s['n_denied'], 'denied': s['denied'][:5], 'n_opens': s['n_opens']}))")
        p = subprocess.run([sys.executable, "-I", "-B", "-c", code, str(Path(__file__).resolve().parents[1]), d], capture_output=True, text=True)
        assert p.returncode == 0, (p.returncode, p.stdout[-500:], p.stderr[-1500:])
        out = _json.loads(p.stdout.strip().splitlines()[-1])
        assert out["n_denied"] == 0 and out["n_opens"] > 0, out


def t_i_child_prefit_sequence():
    """Step-2 attempt-1 finding: the child's real pre-fit sequence, in a fresh `python -I -B` process of the PREPARED environment with the
    k-sky_t1 child environment: audit hook installed first (no scientific library loaded yet), then integration.prefit_environment (the
    same function child() calls): numpy's and SciPy's OpenBLAS (SkylakeX, 1 thread) and OpenMP (1 thread) detected, environment check
    passes, 0 refusals, numpy files opened UNDER the hook; synthetic data, frozen-code loading and FitGuard are booby-trapped to prove
    that no data is generated and nothing is fitted. Plus a static check that child() keeps this order."""
    import ast, subprocess
    from aawf_f3 import integration as I, probe as PR
    assert PR.PREPARED_PY.is_file(), "prepared environment missing"
    code = ("import sys, json; sys.path.insert(0, sys.argv[1]); from aawf_f3 import integration as I, core as K\n"
            "def trap(*a, **k):\n    raise AssertionError('data generation / fitting path called during the pre-fit sequence')\n"
            "I.synth_data = trap; I.run_job = trap; K.load_frozen = trap; K.FitGuard = trap\n"
            "pre = sorted(m for m in ('numpy', 'scipy', 'sklearn', 'threadpoolctl') if m in sys.modules)\n"
            "a = I.Audit(I.allowed_roots(out=sys.argv[2]), write_root=sys.argv[2], job='prefit').install()\n"
            "res = {}\nok, why = I.prefit_environment(res)\n"
            "tp = res['threadpools_before']; pools = tp['pools']\n"
            "print(json.dumps({'pre': pre, 'ok': ok, 'why': why, 'tp_ok': tp['ok'], 'problems': tp['problems'],\n"
            " 'openblas': [(q['architecture'], q['num_threads']) for q in pools if q['internal_api'] == 'openblas'],\n"
            " 'openmp': [q['num_threads'] for q in pools if q['internal_api'] == 'openmp'], 'versions': res['versions'],\n"
            " 'n_denied': a.summary()['n_denied'], 'numpy_opened_under_hook': any('/numpy/' in o for o in a.opens),\n"
            " 'post': sorted(m for m in ('numpy', 'scipy', 'sklearn', 'threadpoolctl') if m in sys.modules)}))")
    env = PR.child_env(I.CONFIG["OPENBLAS_CORETYPE"], I.CONFIG["threads"])
    with _tempfile.TemporaryDirectory() as d:
        pr = subprocess.run([str(PR.PREPARED_PY), "-I", "-B", "-c", code, str(Path(__file__).resolve().parents[1]), d], env=env, capture_output=True, text=True)
        assert pr.returncode == 0, (pr.returncode, pr.stdout[-600:], pr.stderr[-1500:])
        r = _json.loads(pr.stdout.strip().splitlines()[-1])
        assert not list(Path(d).iterdir()), "the pre-fit sequence wrote output"
    assert r["pre"] == [], r["pre"]                                                  # hook installed before any scientific library
    assert r["ok"] and r["tp_ok"] and not r["problems"], r
    assert len(r["openblas"]) >= 2 and all(x == ["SkylakeX", 1] for x in r["openblas"]), r["openblas"]
    assert r["openmp"] and all(t == 1 for t in r["openmp"]), r["openmp"]
    assert r["n_denied"] == 0 and r["numpy_opened_under_hook"] and {"numpy", "scipy", "sklearn", "threadpoolctl"} <= set(r["post"]), r
    assert r["versions"] == {"python": "3.13.17", "numpy": "2.4.6", "scipy": "1.16.3", "scikit-learn": "1.6.1"}, r["versions"]
    # static order inside child(): audit install < prefit_environment < synthetic data / frozen code / job
    tree = ast.parse(Path(I.__file__).read_text(encoding="utf-8"))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "child")
    line = lambda name: min(c.lineno for c in ast.walk(fn) if isinstance(c, ast.Call) and getattr(c.func, "attr", getattr(c.func, "id", None)) == name)
    assert line("install") < line("require_approval") < line("prefit_environment") < line("load_frozen") < line("synth_data") < line("run_job")
    assert "_env_check" not in ast.unparse(fn), "child() must use prefit_environment, not call the environment check directly"


def t_i_execution_guards():
    import subprocess
    from aawf_f3 import integration as I
    M = K.load_frozen()
    # state after attempt 2 (executed once, 2026-12-01): both records unchanged; attempt-2 outputs present; a re-run is refused
    assert K.sha_file(K.APPROVALS_DIR / "f3_integration_check.json") == I.ATTEMPT1["record_sha256"], "attempt-1 record changed"
    a2 = K.APPROVALS_DIR / "f3_integration_check_attempt2.json"
    assert not a2.exists() or K.sha_file(a2) == "0788722e55a6e25be3cfd593e2994bcfaa1300952094a6808fa5354ada7e2f13", "attempt-2 record changed"
    n_out = len(list(I.OUT.iterdir())) if I.OUT.exists() else 0
    for f in (I.require_approval, I.run):            # the used attempt-2 record names the previous package: any re-run is refused
        try:
            f(); raise AssertionError(f"{f.__name__} not blocked")
        except K.FittingNotApproved as e:
            assert not a2.exists() or "cannot be reused" in str(e) or "package_sha256" in str(e), str(e)     # P6 C2: consumed record
    try:
        K.FitGuard(M["K9"].make_model, operation="f3_experiment"); raise AssertionError("real factory not blocked")
    except K.FittingNotApproved:
        pass
    if not a2.exists():
        try:
            K.FitGuard(M["K9"].make_model, operation=I.OPERATION); raise AssertionError("real factory not blocked")
        except K.FittingNotApproved:
            pass
    base = {"operation": I.OPERATION, "approved_by": "x", "date": "2026-12-01", "spec_sha256": I.spec_sha256(), "configuration": "k-sky_t1",
            "package_sha256": "0" * 64}
    for rec in ({**base, "operation": "f3_experiment"}, {**base, "spec_sha256": "0" * 64}, {**base, "configuration": "k-has_t1"}, base):
        try:
            I.validate_approval(rec); raise AssertionError(rec)
        except K.FittingNotApproved:
            pass
    code = ("import sys; sys.path.insert(0, sys.argv[1]); from aawf_f3 import integration as I; I.spec_sha256(); "
            "print(sorted(m for m in ('numpy','scipy','sklearn') if m in sys.modules))")
    p = subprocess.run([sys.executable, "-I", "-c", code, str(Path(__file__).resolve().parents[1])], capture_output=True, text=True)
    assert p.returncode == 0 and p.stdout.strip() == "[]", (p.stdout, p.stderr[-400:])
    with _tempfile.TemporaryDirectory() as d:               # a child without spec / approval stops before any numerical work
        code = "import sys; sys.path.insert(0, sys.argv[1]); from aawf_f3 import integration as I; I.main(['child', 'D', '--out', sys.argv[2]])"
        p = subprocess.run([sys.executable, "-I", "-B", "-c", code, str(Path(__file__).resolve().parents[1]), d], capture_output=True, text=True)
        rec = _json.loads((Path(d) / "job_D.json").read_text(encoding="utf-8"))
        assert rec["status"] in ("ERROR", "INVALID") and "counts" not in rec, rec
    assert (len(list(I.OUT.iterdir())) if I.OUT.exists() else 0) == n_out, "integration outputs changed by the tests"


def t_i_job_wrappers_stub():
    """Every integration job wrapper with the stub level-0 model and the fake level 1: exact counts, structural checks, LOGO isolation,
    real-object checks on the (stub) final models, determinism of B. No real fitting."""
    from aawf_f3 import integration as I, testkit as TK
    M = K.load_frozen()
    FEAT, MEAS, MEASOP, photos, _ = I.synth_data(dims=_SMALL)
    wv = np.linspace(-1, 1, 17)

    class Lin:
        def decision_function(self, X):
            return np.asarray(X) @ wv / 5
    digests = {}
    with TK.no_real_fit(), TK.fake_level1(M):
        for name in I.RUN_ORDER:
            j = I.JOBS[name]
            with I.Counters(M) as cn:
                if j["kind"] == "propensity":
                    np_ = {"n": 0}

                    def fac(X, y):
                        np_["n"] += 1
                        return Lin()
                    fac.is_stub = True                           # P6 C4
                    r = I.run_job(M, fac, name, FEAT, MEAS, MEASOP, photos); n0, npf = 0, np_["n"]
                else:
                    cnt = TK.CountingStub()
                    r = I.run_job(M, cnt, name, FEAT, MEAS, MEASOP, photos); n0, npf = cnt.n, None
            c = I.counts_ok(name, n0, cn, r["units"], r["final"], npf)
            assert c["ok"], (name, c)
            if r["units"]:
                st = I.structural_checks(r["units"], photos, M, j.get("fold", 0))
                assert st["pass"] and st["n_checks"] > 10, (name, st["failures"][:3])
            if r["final"] is not None:
                ro = I.real_object_checks(r["final"], FEAT)
                assert ro["all_identical"] and ro["json_has_heads"], ro
            digests[name] = I.outputs_digest(r)
            if j["kind"] == "propensity":
                pr = r["propensity"]
                assert {"eA", "eF", "fold_of_pos"} <= set(pr) and np.isfinite(pr["eA"]).all() and set(pr["fold_of_pos"].tolist()) == set(range(5))
            if j["kind"] == "logo":
                gi = {i for i, p in enumerate(photos) if p["gen"] == j["gen"]}
                x, = r["units"][name]["recs"]
                assert len(gi) == 46 and not set(x["train_photos"]) & gi and len(x["train_photos"]) == 73
    assert digests["B"] == digests["B_repeat"], "B not deterministic"


# ================================================================================================ P6 (C1-C7, T0(b)); approved 2026-12-01
import json as _pj, os as _po, subprocess as _psp, tempfile as _ptf, time as _pt
_PKG = str(Path(__file__).resolve().parents[1])


class _Patch:
    """Temporarily set module attributes; always restored."""

    def __init__(self, *triples):
        self.t, self.saved = triples, []

    def __enter__(self):
        for mod, name, val in self.t:
            self.saved.append((mod, name, getattr(mod, name))); setattr(mod, name, val)
        return self

    def __exit__(self, *e):
        for mod, name, val in reversed(self.saved):
            setattr(mod, name, val)
        return False


def _refused(fn, contains=None):
    try:
        fn()
    except K.FittingNotApproved as e:
        assert contains is None or contains in str(e), (contains, str(e))
        return str(e)
    raise AssertionError(f"not refused: {fn}")


def _lock_holder(ledger_dir):
    code = ("import sys; from pathlib import Path; sys.path.insert(0, sys.argv[1]); from aawf_f3 import safety as SF; "
            "SF.LEDGER_DIR = Path(sys.argv[2]); L = SF.OrchestratorLock('f3_experiment').acquire(); print('locked', flush=True); sys.stdin.readline()")
    p = _psp.Popen([sys.executable, "-I", "-B", "-c", code, _PKG, str(ledger_dir)], stdin=_psp.PIPE, stdout=_psp.PIPE, text=True)
    assert p.stdout.readline().strip() == "locked"
    return p


def _release(p):
    p.stdin.close(); p.wait(timeout=30)


def t_p6_c1_operation_validators():
    """C1: every operation has its own complete validator; an existing record alone never suffices; unknown / superseded operations are
    refused; every historical record is refused; real factories need the operation's full validator AND its run-time context."""
    from aawf_f3 import f3run as F3, shortcut as SC, t2run as T2R, probe as P, integration as I
    M = K.load_frozen()
    assert set(K.OPERATIONS) == {"t1_env_probe", "t2_reproduction", "f3_integration_check", "f3_integration_check_attempt2", "f3_experiment"}
    assert K._resolve(K.OPERATIONS["t2_reproduction"]["validator"]) is T2R.validate_approval
    assert K._resolve(K.OPERATIONS["f3_experiment"]["validator"]) is F3.validate_approval
    assert K._resolve(K.OPERATIONS["f3_experiment"]["context"]) is F3.require_execution_context
    assert K._resolve(K.OPERATIONS["f3_integration_check_attempt2"]["validator"]) is I.validate_approval
    _refused(lambda: K.require_fit_approval("made_up_operation"), "not a registered operation")
    _refused(lambda: K.require_fit_approval("f3_integration_check"), "superseded")
    for op in ("t1_env_probe", "t2_reproduction", "f3_integration_check_attempt2"):          # used records: consumed (C2)
        _refused(lambda op=op: K.require_fit_approval(op), "cannot be reused")
    for op in K.OPERATIONS:                                    # the real factory is refused for every operation, by every route
        _refused(lambda op=op: K.FitGuard(M["K9"].make_model, operation=op))
        _refused(lambda op=op: SC.propensity_factory_real(op))
    _refused(lambda: K.FitGuard(M["K9"].make_model))
    # existence is not enough: in a temporary approvals folder, well-formed records are refused by each operation's own validator
    with _ptf.TemporaryDirectory() as d, _Patch((K, "APPROVALS_DIR", Path(d))):
        def put(op, **kw):
            (Path(d) / f"{op}.json").write_text(_pj.dumps({"operation": op, "approved_by": "x", "date": "2026-12-01", **kw}), encoding="utf-8")
        put("t2_reproduction", spec_sha256="0" * 64, t1_gate="exact_v5")
        _refused(lambda: K.require_fit_approval("t2_reproduction"), "spec_sha256")
        put("t1_env_probe", plan_sha256="0" * 64)
        _refused(lambda: K.require_fit_approval("t1_env_probe"), "plan_sha256")
        put("t1_env_probe", plan_sha256=P.plan_sha256())
        assert K.require_fit_approval("t1_env_probe")["plan_sha256"] == P.plan_sha256()       # the probe validator itself accepts
        put("f3_integration_check_attempt2", spec_sha256=I.spec_sha256(), configuration="k-sky_t1", package_sha256="0" * 64)
        _refused(lambda: K.require_fit_approval("f3_integration_check_attempt2"), "package_sha256")
        good = {"spec_sha256": F3.spec_sha256(), "configuration": "k-sky_t1", "package_sha256": K.sha_file(F3.PACKAGE),
                "output_folder": "data/f3_runs/experiment", "max_executions": 1}
        put("f3_experiment", **{k: v for k, v in good.items() if k != "output_folder"})
        _refused(lambda: K.require_fit_approval("f3_experiment"), "output_folder")
        put("f3_experiment", **good)
        with _Patch((F3, "package_matches_tree", lambda package=F3.PACKAGE: {"ok": True, "mismatches": []})):
            _refused(lambda: K.require_fit_approval("f3_experiment"), "T0(b)")                # T0(b) PENDING blocks
            with _Patch((F3, "require_t0b_pass", lambda: None)):                               # software test only: T0(b) simulated
                assert K.require_fit_approval("f3_experiment")["output_folder"] == "data/f3_runs/experiment"
                with _ptf.TemporaryDirectory() as ld:
                    from aawf_f3 import safety as SF
                    with _Patch((SF, "LEDGER_DIR", Path(ld))):
                        # a fully valid record is STILL refused for fitting without an active orchestrated execution
                        _refused(lambda: K.FitGuard(M["K9"].make_model, operation="f3_experiment"), "no active orchestrated F3 execution")
                        _refused(lambda: SC.propensity_factory_real("f3_experiment"), "no active orchestrated F3 execution")
    assert not (K.APPROVALS_DIR / "f3_experiment.json").exists()


def t_p6_c2_consumed_registry_and_ledger():
    """C2: used records are refused by sha256 (in code, survives restarts); the F3 approval is consumed through the persistent ledger
    (atomic creation; STOPPED / COMPLETED = consumed, also in a new process); records are never modified."""
    from aawf_f3 import safety as SF
    for rsha, (op, _) in K.CONSUMED_APPROVALS.items():
        assert K.sha_file(K.APPROVALS_DIR / f"{op}.json") == rsha, f"record {op} changed"
    b = {"output_folder": "data/f3_runs/experiment", "spec_sha256": "a" * 64, "package_sha256": "b" * 64}
    with _ptf.TemporaryDirectory() as ld:
        ld = Path(ld); r = "c" * 64
        assert SF.refuse_if_consumed("f3_experiment", r, ld) is None
        e, how = SF.ledger_open("f3_experiment", r, b, ld); assert how == "created" and e["state"] == "RUNNING"
        e, how = SF.ledger_open("f3_experiment", r, b, ld); assert how == "resumed"                # interrupted execution resumes
        _refused(lambda: SF.ledger_open("f3_experiment", r, {**b, "output_folder": "data/f3_runs/other"}, ld), "different execution")
        _refused(lambda: SF.ledger_open("f3_experiment", r, {**b, "spec_sha256": "d" * 64}, ld), "different execution")
        SF.ledger_set_state("f3_experiment", r, "STOPPED", "test stop", ld)
        # consumption is persistent: a NEW process refuses the record
        code = ("import sys; from pathlib import Path; sys.path.insert(0, sys.argv[1]); from aawf_f3 import safety as SF, core as K\n"
                "try:\n SF.refuse_if_consumed('f3_experiment', sys.argv[3], Path(sys.argv[2])); print('ACCEPTED')\n"
                "except K.FittingNotApproved as e:\n print('REFUSED', e)")
        pr = _psp.run([sys.executable, "-I", "-B", "-c", code, _PKG, str(ld), r], capture_output=True, text=True)
        assert pr.stdout.startswith("REFUSED") and "consumed" in pr.stdout, (pr.stdout, pr.stderr[-300:])
        _refused(lambda: SF.ledger_open("f3_experiment", r, b, ld), "already consumed")
        _refused(lambda: SF.ledger_set_state("f3_experiment", r, "COMPLETED", "x", ld))           # no transition out of STOPPED
        # core.require_fit_approval refuses a record whose ledger entry is STOPPED, before its validator runs
        with _ptf.TemporaryDirectory() as d:
            raw = _pj.dumps({"operation": "f3_experiment", "approved_by": "x", "date": "2026-12-01"}).encode()
            (Path(d) / "f3_experiment.json").write_bytes(raw)
            rsha = __import__("hashlib").sha256(raw).hexdigest()
            SF.ledger_open("f3_experiment", rsha, b, ld); SF.ledger_set_state("f3_experiment", rsha, "COMPLETED", "freeze written", ld)
            with _Patch((K, "APPROVALS_DIR", Path(d)), (SF, "LEDGER_DIR", ld)):
                _refused(lambda: K.require_fit_approval("f3_experiment"), "consumed")
        # atomic first consumption: 6 processes race to consume the SAME approval for 6 DIFFERENT executions (folders); exactly one
        # creates the entry; the others read a COMPLETE entry bound to another execution and are refused (no partial read, no write)
        r2 = "e" * 64; go = ld / "go"
        code = ("import sys, time; from pathlib import Path; sys.path.insert(0, sys.argv[1]); from aawf_f3 import safety as SF, core as K\n"
                "go = Path(sys.argv[2]) / 'go'\nwhile not go.exists(): time.sleep(0.002)\n"
                "try:\n e, how = SF.ledger_open('f3_experiment', sys.argv[3], {'output_folder': 'o' + sys.argv[4], 'spec_sha256': 's', "
                "'package_sha256': 'p'}, Path(sys.argv[2])); print(how)\n"
                "except K.FittingNotApproved as e:\n print('refused' if 'different execution' in str(e) else 'other ' + str(e))")
        procs = [_psp.Popen([sys.executable, "-I", "-B", "-c", code, _PKG, str(ld), r2, str(i)], stdout=_psp.PIPE, stderr=_psp.PIPE, text=True)
                 for i in range(6)]
        _pt.sleep(1.0); go.write_text("1")
        outs = [q.communicate(timeout=60) for q in procs]
        hows = [o[0].strip() for o in outs]
        assert hows.count("created") == 1 and hows.count("refused") == 5, (hows, [o[1][-300:] for o in outs])
        assert not [q for q in ld.iterdir() if q.name.endswith((".new", ".tmp"))], "temporary ledger files left behind"


def t_p6_orchestrator_lock():
    """The orchestrator lock: held by another process -> a second orchestrator is refused and the execution context is visible; released
    by the OS when the holder ends."""
    from aawf_f3 import safety as SF
    with _ptf.TemporaryDirectory() as ld:
        ld = Path(ld)
        assert SF.lock_held_elsewhere("f3_experiment", ld) is False
        p = _lock_holder(ld)
        try:
            assert SF.lock_held_elsewhere("f3_experiment", ld) is True
            _refused(lambda: SF.OrchestratorLock("f3_experiment", ld).acquire(), "another orchestrator")
        finally:
            _release(p)
        assert SF.lock_held_elsewhere("f3_experiment", ld) is False
        L = SF.OrchestratorLock("f3_experiment", ld).acquire(); L.release()


def t_p6_execution_context():
    """require_execution_context: accepted ONLY with a RUNNING ledger entry of the current record, the current binding and an orchestrator
    lock held by another process."""
    from aawf_f3 import f3run as F3, safety as SF
    _refused(F3.require_execution_context, "no F3 approval record")
    with _ptf.TemporaryDirectory() as d, _ptf.TemporaryDirectory() as ld:
        raw = _pj.dumps({"operation": "f3_experiment", "approved_by": "x", "date": "2026-12-01"}).encode()
        (Path(d) / "f3_experiment.json").write_bytes(raw); rsha = K.sha_file(Path(d) / "f3_experiment.json")
        with _Patch((K, "APPROVALS_DIR", Path(d)), (SF, "LEDGER_DIR", Path(ld))):
            _refused(F3.require_execution_context, "no active orchestrated F3 execution")
            SF.ledger_open("f3_experiment", rsha, F3.execution_binding())
            _refused(F3.require_execution_context, "not running")
            p = _lock_holder(ld)
            try:
                assert F3.require_execution_context()["state"] == "RUNNING"
                with _Patch((F3, "spec_sha256", lambda: "0" * 64)):
                    _refused(F3.require_execution_context, "different folder / spec / package")
            finally:
                _release(p)
            SF.ledger_set_state("f3_experiment", rsha, "STOPPED", "x")
            _refused(F3.require_execution_context, "STOPPED")


_FAKE_CHILD = ("import sys, json, pathlib\nstage, beh, out = sys.argv[1], json.loads(sys.argv[2]), pathlib.Path(sys.argv[3])\n"
               "if stage == 'verify':\n (out / 'inputs_verification.json').write_text(json.dumps({'ok': beh.get('verify_ok', True)})); sys.exit(0)\n"
               "if stage == 'evaluate':\n sys.exit(beh.get('evaluate_rc', 0))\n"
               "if stage == 'freeze':\n rc = beh.get('freeze_rc', 0)\n if rc == 0: (out / 'freeze.json').write_text('{}')\n sys.exit(rc)\n"
               "sys.exit(9)\n")


def _orchestrate(tmp, beh, snapshots=None, staging=()):
    """F3.run with FAKE stdlib children (no package code, no data, no fitting), a temporary output folder, approvals folder and ledger."""
    from aawf_f3 import f3run as F3, safety as SF, integration as INT
    snaps = iter(snapshots or [{"a": "1"}] * 3)
    rec = {"operation": "f3_experiment", "approved_by": "x", "date": "2026-12-01"}
    return _Patch((F3, "OUT", tmp / "experiment"), (K, "APPROVALS_DIR", tmp / "approvals"), (SF, "LEDGER_DIR", tmp / "ledger"),
                  (F3, "require_f3_approval", lambda: rec), (F3, "STAGING_ORDER", list(staging)),
                  (F3, "child_command", lambda py, stage, args, out: [sys.executable, "-I", "-B", "-c", _FAKE_CHILD, stage, _pj.dumps(beh), str(out)]),
                  (INT, "protected_snapshot", lambda *a, **k: dict(next(snaps))))


def _ledger_state(tmp):
    from aawf_f3 import safety as SF
    rsha = K.sha_file(tmp / "approvals" / "f3_experiment.json")
    e = SF.ledger_read("f3_experiment", rsha, tmp / "ledger")
    return None if e is None else e["state"]


def t_p6_c3_output_binding_stop_and_resume():
    """C3 + C2 through the orchestrator (fake children; nothing fitted): only the approved folder; existing conflicting output refused;
    concurrent orchestrator refused; controlled stops consume the approval (STOPPED); an interrupted (RUNNING) execution resumes; a
    completed execution is COMPLETED and cannot run again."""
    from aawf_f3 import f3run as F3, safety as SF
    base = {"operation": "f3_experiment", "approved_by": "x", "date": "2026-12-01", "spec_sha256": F3.spec_sha256(), "configuration": "k-sky_t1",
            "package_sha256": K.sha_file(F3.PACKAGE), "output_folder": "data/f3_runs/experiment", "max_executions": 1}
    for bad, why in (({**base, "output_folder": "data/f3_runs/experiment2"}, "output_folder"), ({**base, "max_executions": 2}, "max_executions"),
                     ({**base, "max_executions": True}, "max_executions"), ({k: v for k, v in base.items() if k != "max_executions"}, "max_executions"),
                     ({**base, "operation": "t2_reproduction"}, "operation")):
        _refused(lambda bad=bad: F3.validate_approval(bad), why)
    for scenario, beh, snaps, expect in (("verify_fails", {"verify_ok": False}, None, "STOPPED"),
                                         ("snapshot_changed", {}, [{"a": "1"}, {"a": "2"}, {"a": "2"}], "STOPPED"),
                                         ("evaluate_fails", {"evaluate_rc": 1}, None, "STOPPED"),
                                         ("freeze_fails", {"freeze_rc": 1}, None, "STOPPED"),
                                         ("completes", {}, None, "COMPLETED")):
        with _ptf.TemporaryDirectory() as t:
            t = Path(t); (t / "approvals").mkdir()
            (t / "approvals" / "f3_experiment.json").write_text(_pj.dumps({"operation": "f3_experiment", "scenario": scenario}))
            with _orchestrate(t, beh, snaps):
                _refused(lambda: F3.run(py=sys.executable, out=t / "elsewhere"), "refused output folder")
                assert _ledger_state(t) is None                                # refused before the ledger: nothing consumed
                log = F3.run(py=sys.executable)
                assert _ledger_state(t) == expect, (scenario, _ledger_state(t), log["sessions"][-1].get("aborted"))
                if expect == "STOPPED":
                    _refused(lambda: F3.run(py=sys.executable), "consumed")           # a second execution needs a new approval
                else:
                    assert (t / "experiment" / "freeze.json").exists() and (t / "experiment" / "safety" / "snapshot_diff_session1.json").exists()
                    try:
                        F3.run(py=sys.executable); raise AssertionError("re-run after completion")
                    except (K.FittingNotApproved, RuntimeError):
                        pass
                with _Patch((K, "APPROVALS_DIR", t / "approvals")):
                    from aawf_f3 import safety as SF2
                    _refused(lambda: SF2.refuse_if_consumed("f3_experiment", K.sha_file(t / "approvals" / "f3_experiment.json"), t / "ledger"), "consumed")
    with _ptf.TemporaryDirectory() as t:                     # conflicting output: existing folder without a ledger entry
        t = Path(t); (t / "approvals").mkdir(); (t / "approvals" / "f3_experiment.json").write_text("{}")
        (t / "experiment").mkdir(); (t / "experiment" / "old.json").write_text("{}")
        with _orchestrate(t, {}):
            _refused(lambda: F3.run(py=sys.executable), "conflicting output")
            assert _ledger_state(t) is None and sorted(q.name for q in (t / "experiment").iterdir()) == ["old.json"]
    with _ptf.TemporaryDirectory() as t:                     # concurrent orchestrator refused; nothing consumed
        t = Path(t); (t / "approvals").mkdir(); (t / "approvals" / "f3_experiment.json").write_text("{}")
        with _orchestrate(t, {}):
            p = _lock_holder(t / "ledger")
            try:
                _refused(lambda: F3.run(py=sys.executable), "another orchestrator")
            finally:
                _release(p)
            assert _ledger_state(t) is None and not (t / "experiment").exists()
    with _ptf.TemporaryDirectory() as t:                     # uncontrolled interruption: RUNNING entry, lock released -> resume
        t = Path(t); (t / "approvals").mkdir(); (t / "approvals" / "f3_experiment.json").write_text("{}")
        with _orchestrate(t, {}):
            SF.ledger_open("f3_experiment", K.sha_file(t / "approvals" / "f3_experiment.json"), F3.execution_binding())
            (t / "experiment").mkdir()
            log = F3.run(py=sys.executable)
            assert log["sessions"][-1]["ledger"] == "resumed" and _ledger_state(t) == "COMPLETED"
    assert not F3.OUT.exists() and not SF.LEDGER_DIR.exists()


def t_p6_c4_direct_calls():
    """C4: no direct route reaches a real fit: run_arm removed; raw / relabelled factories refused by level 0, the pipeline, the final models
    and the propensity; S feature loading and every F3 stage function refused outside an audited, approved, active execution."""
    from aawf_f3 import level0 as L0, pipeline as P3, shortcut as SC, inputs as IN, f3run as F3, probe as P
    from aawf_f3 import testkit as TK
    M = K.load_frozen()
    assert not hasattr(P3, "run_arm")
    n = {"c": 0}

    def raw(C):                                           # a raw factory (would be real); counts constructions
        n["c"] += 1; return M["K9"].make_model(C)
    raw.__module__ = "user_code"
    ns = {"__name__": "user_code"}; exec("def relabelled(C):\n    raise AssertionError('constructed')\n", ns)
    relabelled = ns["relabelled"]; relabelled.is_stub = True        # a non-test factory relabelled as a stub
    FEAT, MEAS, MEASOP, photos = TK.synth_inputs(n=30)
    groups = [p["group"] for p in photos]; idx = list(range(24))
    for fac in (raw, relabelled, P.CountingFactory(raw), lambda C: None):
        _refused(lambda f=fac: L0.select_recipe(M, f, "TF", "clip", FEAT, idx, groups, "s", ["clean"]), "unguarded")
        _refused(lambda f=fac: L0.fit_detector(M, f, "D1", FEAT, idx, groups, "s", "B"), "unguarded")
        _refused(lambda f=fac: L0.level0_cross(M, f, FEAT, idx, groups, "s", "B"), "unguarded")
        _refused(lambda f=fac: P3.run_seed_f3(M, f, FEAT, MEAS, MEASOP, groups, "B", log=lambda *a: None), "unguarded")
        _refused(lambda f=fac: P3.fit_final_arm(M, f, FEAT, MEAS, MEASOP, groups, "B", {}), "unguarded")
    assert n["c"] == 0, "a raw factory was constructed"
    assert K.assert_guarded_factory(P.CountingFactory(K.FitGuard(TK.stub_factory))) and K.assert_guarded_factory(TK.CountingStub())
    meas = {"A": np.zeros((30, 17)), "F": np.ones((30, 17))}
    folds = list(M["F1"].folds(groups, 5, "outer"))
    for fac in (lambda X, y: None, relabelled):
        _refused(lambda f=fac: SC.fit_propensity(meas, groups, f, folds), "unguarded propensity")
    try:
        SC.GuardedPropensityFactory("f3_experiment"); raise AssertionError("constructed without the guard")
    except PermissionError:
        pass
    _refused(lambda: IN.load_s_inputs(0))                    # real S features: refused before any file is opened
    _refused(lambda: IN.load_s_inputs(0, operation="t2_reproduction"), "cannot be reused")
    with _ptf.TemporaryDirectory() as d:
        for call, why in ((lambda: F3.child("B", "0", out=Path(d)), "refused output folder"), (lambda: F3.child("B", "0"), "audited child"),
                          (lambda: F3.verify(Path(d)), "refused output folder"), (lambda: F3.verify(), "audited child"),
                          (lambda: F3.evaluate_stage(Path(d)), "refused output folder"), (lambda: F3.evaluate_stage(), "audited child"),
                          (lambda: F3.freeze_stage(Path(d)), "refused output folder"), (lambda: F3.freeze_stage(), "audited child")):
            _refused(call, why)
    assert not F3.OUT.exists()


def t_p6_c5_production_evaluation_locked():
    """C5: on the production folder, test-only / overriding arguments are refused, and every writer needs the approval and an active
    execution. Demonstrated on a copy of the synthetic experiment directory made to BE the production folder (nothing is written)."""
    import shutil
    from aawf_f3 import f3run as F3
    E = _e2e(); M = E["M"]
    for kw, why in (({"t0b": "PASS"}, "t0b"), ({"t2_hashes": None}, "t2_hashes"), ({"t2_dir": E["t2"]}, "t2_dir"), ({"B": 10}, "'B'"),
                    ({"seeds": [0]}, "seeds"), ({"spec_sha": "test"}, "spec_sha")):
        args = {"spec_sha": F3.spec_sha256(), **kw}
        _refused(lambda a=args: F3.evaluate_dir(F3.OUT, E["photos"], E["label"], M, **a), why)
    _refused(lambda: F3.evaluate_dir(F3.OUT, E["photos"], E["label"], M, spec_sha=F3.spec_sha256()))      # defaults: approval required
    _refused(lambda: F3.write_job(F3.OUT, "B", 0, E["results"][("B", 0)], M))
    _refused(lambda: F3.freeze_dir(F3.OUT, {"spec_sha256": F3.spec_sha256(), "package_sha256": K.sha_file(F3.PACKAGE)}))
    _refused(lambda: F3.finalize(F3.OUT, "PASS"), "C/X stage")
    assert not F3.OUT.exists()
    with _ptf.TemporaryDirectory() as d:
        prod = Path(d) / "experiment"
        shutil.copytree(E["out"], prod)
        before = {q.relative_to(prod).as_posix(): K.sha_file(q) for q in prod.rglob("*") if q.is_file()}
        with _Patch((F3, "OUT", prod)):
            _refused(lambda: F3.evaluate_dir(prod, E["photos"], E["label"], M, B=10, spec_sha="t", t2_dir=E["t2"], t0b="PASS", t2_hashes=None), "test-only")
            _refused(lambda: F3.evaluate_dir(prod, E["photos"], E["label"], M, spec_sha=F3.spec_sha256()))
            _refused(lambda: F3.freeze_dir(prod, {"spec_sha256": "t", "package_sha256": "t"}))
        after = {q.relative_to(prod).as_posix(): K.sha_file(q) for q in prod.rglob("*") if q.is_file()}
        assert before == after, "production-folder copy modified"


def t_p6_c6_child_protections():
    """C6: children start -I -B; the audit is installed first; reads of C/X/E features, the duplicate folder and the test-split file, and
    writes outside the output folder, end the child at once (exit 3, INVALID record) BEFORE the file is opened. Probe paths are
    non-existent files, so nothing restricted exists to be read even if a check failed."""
    from aawf_f3 import f3run as F3, safety as SF
    cmd = F3.child_command("py", "child", ["B", "0"], F3.OUT)
    assert cmd[1:3] == ["-I", "-B"]
    import ast
    tree = ast.parse(Path(F3.__file__).read_text(encoding="utf-8"))
    fn = next(x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == "main")
    src = ast.unparse(fn)
    assert src.index("_install_audit") < src.index("child(") and src.index("_install_audit") < src.index("verify(")
    probes = {"C features": K.F1_DIR / "features" / "C" / "__p6_probe_nonexistent.npz",
              "X features (F2)": K.F2_DIR / "features_op" / "X" / "__p6_probe_nonexistent.npz",
              "C results": K.F2_DIR / "C___p6_probe_nonexistent.json",
              "duplicate folder": K.ROOT / "data" / "incoming" / "aawf_fusion_p1(1)" / "__p6_probe_nonexistent.json",
              "test-split list": K.ROOT / "data" / "__p6_probe_frozen_test_split.json",
              "outside allow-list": K.ROOT / "reports" / "__p6_probe_nonexistent.md"}
    for what, path in probes.items():
        assert not path.exists()
    with _ptf.TemporaryDirectory() as d:
        d = Path(d)
        code = ("import sys, json; from pathlib import Path; sys.path.insert(0, sys.argv[1]); from aawf_f3 import safety as SF\n"
                "out = Path(sys.argv[2]); A = SF.F3Audit(out, out / 'jobs' / 'x.json', 'test').install()\n"
                "import numpy\n(out / 'ok.json').write_text('{}'); (out / 'ok.json').read_text()\n"
                "mode = sys.argv[4]\nopen(sys.argv[3], mode)\nprint('NOT TERMINATED')")
        for what, path in [*probes.items(), ("write outside output", d.parent / "__p6_probe_write.txt")]:
            mode = "w" if what == "write outside output" else "rb"
            (d / "jobs" / "x.json").unlink(missing_ok=True)
            pr = _psp.run([sys.executable, "-I", "-B", "-c", code, _PKG, str(d), str(path), mode], capture_output=True, text=True)
            assert pr.returncode == SF.TERMINATE_EXIT_CODE and "NOT TERMINATED" not in pr.stdout, (what, pr.returncode, pr.stderr[-300:])
            rec = _pj.loads((d / "jobs" / "x.json").read_text(encoding="utf-8"))
            assert rec["status"] == "INVALID" and rec["terminated_by_audit"] and rec["denied"]["kind"] == ("write" if mode == "w" else "read"), (what, rec)
            assert not path.exists(), what
        # allowed reads: interpreter, package, an S-scope review record, the T2 outputs (classification only)
        roots = SF.f3_read_roots(F3.OUT)
        for ok_path in (K.F1_REVIEW_RECORD, K.F1_DIR / "features" / "S" / "clean__s0.npz", F3.T2_DIR / "T2_RESULT.json", K.F2_PACKAGE):
            assert SF.classify_read(ok_path, roots)[0], ok_path
        for bad_path in probes.values():
            assert not SF.classify_read(bad_path, roots)[0], bad_path
        assert not SF.classify_write(K.ROOT / "data" / "f3_runs" / "t2" / "x.json", F3.OUT)[0]
        # a real F3 child entry point (via main) with a non-production folder: audit first, then refused; no record, no fit
        pr = _psp.run(F3.child_command(sys.executable, "child", ["B", "0"], d / "exp"), capture_output=True, text=True)
        assert pr.returncode != 0 and "refused output folder" in pr.stderr and not (d / "exp").exists(), pr.stderr[-400:]


def t_p6_c6_real_import_path_under_audit():
    """C6 false-positive check (fit-free, no project data): the real F3 child import / environment sequence (numpy, scipy.linalg,
    sklearn.linear_model, threadpoolctl, the frozen F2 code, every F3 module, f3run._env_check) runs UNDER the F3 audit in the prepared
    interpreter with the k-sky_t1 child environment, without a single refusal; a write to the output folder is allowed."""
    from aawf_f3 import probe as P
    py = P.PREPARED_PY if Path(P.PREPARED_PY).is_file() else Path(sys.executable)
    code = ("import sys, json; from pathlib import Path; sys.path.insert(0, sys.argv[1]); from aawf_f3 import safety as SF\n"
            "out = Path(sys.argv[2]); A = SF.F3Audit(out, out / 'jobs' / 'x.json', 'import-path').install()\n"
            "import numpy, scipy.linalg, sklearn.linear_model, threadpoolctl\n"
            "from aawf_f3 import core as K, f3run as F3, evaluate, export, replay, freeze, t2run, shortcut, pipeline, level0, verdict, exact, t0b\n"
            "M = K.load_frozen(); res = {}; ok, why = F3._env_check(res)\n"
            "F3._w(out / 'probe.json', {'env_ok': ok, 'why': why})\n"
            "print(json.dumps({'env_ok': ok, 'audit': A.summary()}))")
    with _ptf.TemporaryDirectory() as d:
        pr = _psp.run([str(py), "-I", "-B", "-c", code, _PKG, d], capture_output=True, text=True, env=P.child_env("SkylakeX", 1))
        assert pr.returncode == 0, (pr.returncode, pr.stderr[-600:], (Path(d) / "jobs" / "x.json").read_text() if (Path(d) / "jobs" / "x.json").exists() else "")
        r = _pj.loads(pr.stdout.strip().splitlines()[-1])
        assert r["audit"]["denied"] == [] and r["audit"]["n_allowed_opens"] > 50, r["audit"]
        if Path(py) == Path(P.PREPARED_PY):
            assert r["env_ok"], r


def t_p6_c7_family_order_regression():
    """C7 (defect D-R1): with >= 2 failing G6 families, evaluation and replay list them in the SAME (canonical) order and every replayed
    number agrees. n = 119 synthetic photos, stub level 0, fake level 1 (fit-free), B = 10; temporary folder."""
    from aawf_f3 import testkit as TK, f3run as F3, shortcut as SC, evaluate as EV, export as EX, replay as RP
    M = K.load_frozen()
    _, MEAS, _, photos = TK.synth_inputs(n=119)
    groups = [p["group"] for p in photos]
    with _ptf.TemporaryDirectory() as d, TK.no_real_fit(), TK.fake_level1(M):
        out = Path(d)
        for s in K.SEEDS:
            Fx, Me, Mo, _ = TK.synth_inputs(n=119, seed=s)
            for job in F3.SEED_JOBS:
                F3.write_job(out, job, s, F3.execute_job(M, TK.stub_factory, job, Fx, Me, Mo, photos), M)
        meas = {"A": MEAS["clean"]["A"], "F": MEAS["clean"]["F"]}
        wv = np.linspace(-1, 1, 17)

        class Lin:
            def decision_function(self, X):
                return np.asarray(X) @ wv / 5

        def fac(X, y):
            return Lin()
        fac.is_stub = True
        pr = SC.fit_propensity(meas, groups, fac, list(M["F1"].folds(groups, 5, "outer")))
        units = F3.load_units(out); label = F3.comparator_label_from_t2()
        res = EV.evaluate(units, meas, pr, label, B=10)
        failing = res["G"]["G6"]["families_failing"]
        assert len(failing) >= 2, f"fixture must have >= 2 failing families: {failing}"
        assert failing == [h for h in K.FAMILIES if h in failing]
        F3._w(out / "S_results.json", res)
        EX.export_all(units, photos, meas, pr, label, out, "t", K.SEEDS, 10)
        meta = _pj.loads((out / "per_image" / "meta.json").read_text(encoding="utf-8"))
        assert meta["family_order"] == list(K.FAMILIES) and list(meta["families"]) != list(K.FAMILIES)   # sorted keys: alphabetical
        r = RP.compare(out)
        assert r["ok"] and r["n_mismatches"] == 0, r["mismatches"][:5]
        # without the explicit order the replay must not silently pass
        mp = out / "per_image" / "meta.json"
        bad = dict(meta); bad.pop("family_order"); mp.write_text(_pj.dumps(bad, indent=1, sort_keys=True), encoding="utf-8")
        try:
            r2 = RP.compare(out); assert not r2["ok"]
        except (KeyError, ValueError):
            pass


def _t0b_fixture():
    gens = K.TRAIN_GENS
    photos, man, vae = [], [], []
    for i in range(119):
        g = f"coco:{100000 + i}"
        photos.append({"group": g, "gen": gens[i % 3], "split": "training", "sid": {"A": f"A{i}", "F": f"F{i}", "V": f"V{i}"}})
        man += [{"sample_id": f"A{i}", "image_class": "A", "group_id": g, "split": "training"},
                {"sample_id": f"F{i}", "image_class": "F", "group_id": g, "split": "training", "generator": gens[i % 3], "paired_with": f"A{i}"}]
        vae.append({"sample_id": f"V{i}", "group_id": g, "vae_of": gens[i % 3]})
    for i in range(28):                                       # synthetic non-training rows (stand-ins; no real id)
        g = f"coco:{900000 + i}"
        man += [{"sample_id": f"tA{i}", "image_class": "A", "group_id": g, "split": "test"},
                {"sample_id": f"tF{i}", "image_class": "F", "group_id": g, "split": "test", "generator": gens[0], "paired_with": f"tA{i}"}]
    rec = lambda sets: {"files": {**{f"features/{s}/clean__s0.npz": "0" * 64 for s in sets}, "S/folds_s0.json": "0" * 64, "config.json": "0" * 64}}
    return {"photos": photos, "man_rows": man, "vae_rows": vae, "f1_review": rec("SCXE"), "f2_review": {"files": {"features_op/S/a.npz": "0" * 64}},
            "feature_dirs": {"F1/features": ["C", "E", "S", "X"], "F2/features_op": ["C", "E", "S", "X"]}}


def t_p6_t0b_checker():
    """T0(b) checker, SOFTWARE TEST on synthetic fixtures (not an actual T0(b) pass): success, each failure, missing inputs, inconsistent
    metadata; without a custodian B7 record -> PENDING (never PASS); status() reads nothing without a record; execution stays blocked."""
    import copy
    from aawf_f3 import t0b as T0B, f3run as F3
    good = _t0b_fixture()
    r = T0B.run_checks(good)
    assert r["structural_pass"] and r["status"] == "PENDING" and r["kind"].startswith("software test") and r["checks"]["B7"]["pass"] is None, r
    assert T0B.ID_LIST_RULE == "CUSTODIAN_RECORD" and not (K.ROOT / T0B.B7_RECORD_PATH).exists()

    def case(mut, check):
        x = copy.deepcopy(good); mut(x)
        rr = T0B.run_checks(x)
        assert rr["status"] == "FAIL" and check in rr["failed"], (check, rr["failed"], rr["checks"][check])
    case(lambda x: x["photos"].pop(), "B1")                                                  # 118 photos
    case(lambda x: x["photos"][3].update(split="test"), "B1")                                # a test-split photo in S
    case(lambda x: x["photos"][4].update(group=x["photos"][5]["group"]), "B1")               # duplicate group
    case(lambda x: x["photos"][6]["sid"].pop("V"), "B1")
    case(lambda x: x["man_rows"].__setitem__(0, {**x["man_rows"][0], "split": "test"}), "B2")   # A row contradicts
    case(lambda x: x["man_rows"].pop(0), "B2")                                               # A row missing
    case(lambda x: x["vae_rows"].pop(0), "B2")
    case(lambda x: x["man_rows"].append({"sample_id": "z", "image_class": "F", "group_id": x["photos"][0]["group"], "split": "test"}), "B3")
    case(lambda x: x["man_rows"].append({"sample_id": "z", "image_class": "F", "group_id": "coco:1"}), "B3")   # inconsistent metadata
    case(lambda x: x["f1_review"]["files"].update({"features/T/clean__s0.npz": "0"}), "B4")
    case(lambda x: x["f2_review"]["files"].update({"meta/frozen_test_split.json": "0"}), "B4")
    case(lambda x: x["f1_review"]["files"].update({"test/a.json": "0"}), "B4")
    case(lambda x: x.update(f2_review={"no_files": 1}), "B4")
    case(lambda x: x["feature_dirs"]["F1/features"].append("TEST"), "B5")
    for k in ("photos", "man_rows", "vae_rows", "f1_review", "f2_review", "feature_dirs"):  # missing inputs
        x = copy.deepcopy(good); x[k] = None
        assert T0B.run_checks(x)["status"] == "FAIL", k
    assert T0B.check_guards()["pass"]
    try:
        K.guard_path(K.ROOT / "data" / "frozen_test_split.json"); raise AssertionError("test-split path not refused")
    except PermissionError:
        pass

    def boom():
        raise AssertionError("collect_real_inputs called")
    with _Patch((T0B, "collect_real_inputs", boom)):
        st, why, res = T0B.status()
        assert st == "PENDING" and res is None and "custodian" in why
        assert F3.t0b_status()[0] == "PENDING"
        rec = {"operation": "f3_experiment", "approved_by": "x", "date": "2026-12-01", "spec_sha256": F3.spec_sha256(), "configuration": "k-sky_t1",
               "package_sha256": K.sha_file(F3.PACKAGE), "output_folder": "data/f3_runs/experiment", "max_executions": 1}
        with _Patch((F3, "package_matches_tree", lambda package=F3.PACKAGE: {"ok": True, "mismatches": []})):
            _refused(lambda: F3.validate_approval(rec), "T0(b)")


def t_p6_spec_and_preservation():
    """The P6 spec section; criteria, thresholds, configuration and the P2 record unchanged; no approval / experiment / ledger created."""
    from aawf_f3 import f3run as F3, safety as SF
    sp = F3.spec()
    assert sp["criteria"] == K.CRITERIA and K.config_sha256() == "9d24004f191c023883bc66fe51b31531557d7b0be036aba455c57d8a399ac296"
    assert sp["p6_2026_12_01"]["output_folder"] == "data/f3_runs/experiment" and sp["p6_2026_12_01"]["max_executions"] == 1
    assert all(K.sha_file(K.ROOT / v["path"]) == v["sha256"] for v in sp["p6_2026_12_01"]["permitted_inputs"].values())
    assert K.sha_file(K.ROOT / F3.P2_RECORD_PATH) == F3.P2_RECORD_SHA256
    assert not (K.APPROVALS_DIR / "f3_experiment.json").exists() and not F3.OUT.exists() and not SF.LEDGER_DIR.exists()


_SYN_MARK = "SYNTH-RESTRICTED-MARKER-7f3a"          # a synthetic stand-in value; must never appear in any output


def _custodian_module():
    import importlib.util
    path = K.ROOT / "experiments" / "aawf_f3" / "custodian" / "b7_custodian_check.py"
    spec = importlib.util.spec_from_file_location("b7_custodian_check", path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def _complete(draft, **kw):
    r = dict(draft)
    r.update({"verification_date": "2026-12-02", "approval_date": "2026-12-02", "verifier_role": "synthetic test role",
              "no_restricted_disclosure_confirmed": True, "custodian_approved": True}, **kw)
    return r


def t_p6_b7_custodian_procedure():
    """B7 option C, SOFTWARE TEST ONLY: synthetic stand-in lists in temporary folders (the restricted list is never located, opened or
    read). Comparison rule, aggregate-only output and error suppression of the custodian script, the record template and the B7 record
    validator (positive case on a synthetic temporary record = validator logic only; the repository has no record and real B7 stays
    PENDING)."""
    import contextlib, copy, io
    from aawf_f3 import t0b as T0B, f3run as F3
    C = _custodian_module()
    assert K.sha_file(K.ROOT / T0B.B7_SCRIPT_PATH) == T0B.B7_SCRIPT_SHA256, "custodian script differs from the pinned hash"
    tpl = _pj.loads((K.ROOT / "experiments" / "aawf_f3" / "t0b_b7" / "B7_VERIFICATION_RECORD_TEMPLATE.json").read_text(encoding="utf-8"))
    assert tpl == _pj.loads(_pj.dumps(T0B.RECORD_TEMPLATE)) and set(tpl) == T0B.RECORD_KEYS
    assert T0B.REGISTERED_RULE["design_sha256"] == F3.DESIGN_V5_SHA256 and "refuses any id from frozen_test_split.json" in T0B.REGISTERED_RULE["text"]
    fx = _t0b_fixture(); ids = T0B.experiment_ids(fx["photos"])
    assert len(ids) == 4 * 119 and ids == sorted(set(ids))
    # comparison rule on synthetic structures: exact, file-name stem, coco:<n> <-> n; keys and nested values; booleans / floats ignored
    R = T0B.restricted_ids({"split": {"test": [{"id": _SYN_MARK}, "coco:900001", 100003, "x/y/F7.jpg"]}, "A5": True, "f": 1.5})
    assert {_SYN_MARK, "coco:900001", "100003", "x/y/F7.jpg", "A5", "split", "test", "id"} <= R and "True" not in R and "1.5" not in R
    assert T0B.overlap_count(ids, {_SYN_MARK}) == 0
    assert T0B.overlap_count(ids, {"coco:100000"}) == 1 and T0B.overlap_count(ids, {"100001"}) == 1 and T0B.overlap_count(ids, {"a/F7.png"}) == 1
    assert T0B.overlap_count(ids, {"A5", "V6", "coco:100002"}) == 3
    with _ptf.TemporaryDirectory() as d:
        d = Path(d)
        clean = d / "synthetic_list.json"; clean.write_text(_pj.dumps({"ids": [_SYN_MARK, "coco:900005", "tF3"]}), encoding="utf-8")
        hit = d / "synthetic_hit.json"; hit.write_text(_pj.dumps([_SYN_MARK, "coco:100010", "F11"]), encoding="utf-8")
        empty = d / "synthetic_empty.json"; empty.write_text("[]", encoding="utf-8")
        bad = d / "synthetic_bad.json"; bad.write_text("{" + _SYN_MARK, encoding="utf-8")
        assert C.run_check(ids, clean) == {"n_ids_checked": 476, "overlap_count": 0, "result": "PASS"}
        assert C.run_check(ids, hit) == {"n_ids_checked": 476, "overlap_count": 2, "result": "FAIL"}
        for f in (empty, bad):
            try:
                C.run_check(ids, f); raise AssertionError("no error on an empty / unreadable list")
            except (ValueError, UnicodeDecodeError):
                pass

        def run_main(restricted, draft):
            buf = io.StringIO()
            with _Patch((C, "real_experiment_ids", lambda: ids)), contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                rc = C.main(["--restricted", str(restricted), "--draft", str(draft)])
            return rc, buf.getvalue()
        rc, out = run_main(clean, d / "draft.json")
        assert rc == 0 and _SYN_MARK not in out and str(clean) not in out and "synthetic_list" not in out, out
        assert [x for x in out.splitlines() if x.startswith("B7 ")] == ["B7 experiment ids checked: 476", "B7 aggregate overlap count: 0", "B7 result: PASS"]
        draft = _pj.loads((d / "draft.json").read_text(encoding="utf-8"))
        assert set(draft) == T0B.RECORD_KEYS and _SYN_MARK not in _pj.dumps(draft) and "synthetic_list" not in _pj.dumps(draft)
        assert draft["procedure_script_sha256"] == T0B.B7_SCRIPT_SHA256 and draft["custodian_approved"] is False
        for f, stage in ((empty, "comparison"), (bad, "comparison")):
            rc, out = run_main(f, d / "draft_err.json")
            assert rc == 2 and out.strip().startswith(f"B7 ERROR ({stage})") and _SYN_MARK not in out and not (d / "draft_err.json").exists(), out
        rc, out = run_main(clean, d / "draft.json")                                   # never overwrites an existing draft
        assert rc == 2 and "B7 ERROR" in out
        # the record validator (logic only)
        V = lambda r, i=ids: T0B.validate_b7_record(r, i)
        assert V(None)["pass"] is None
        assert V(draft)["pass"] is False and "record not approved by the custodian" in V(draft)["detail"]          # unapproved draft
        good = _complete(draft)
        assert V(good)["pass"] is True, V(good)                                       # synthetic temporary record: validator logic only
        hitd = _complete(T0B.RECORD_TEMPLATE, **{k: draft[k] for k in ("procedure_script_sha256", "experiment_ids_sha256", "check_performed_utc")},
                         n_ids_checked=476, overlap_count=2, result="FAIL")
        assert V(hitd)["pass"] is False and V(hitd)["detail"] == {"verification_date": "2026-12-02", "verifier_role": "synthetic test role",
                                                                 "n_ids_checked": 476, "overlap_count": 2, "result": "FAIL"}
        for mut, why in ((dict(result="FAIL"), "result inconsistent"), (dict(overlap_count=1), "result inconsistent"),
                         (dict(n_ids_checked=475), "not bound"), (dict(experiment_ids_sha256="0" * 64), "not bound"),
                         (dict(procedure_script_sha256="0" * 64), "pinned custodian script"), (dict(no_restricted_disclosure_confirmed=False), "no-disclosure"),
                         (dict(disclosure_statement="ok"), "no-disclosure"), (dict(verifier_role=""), "verifier_role"),
                         (dict(verification_date="2 Dec"), "verification_date"), (dict(registered_rule={"text": "x"}), "registered_rule"),
                         (dict(restricted_ids=["x"]), "fields differ"), (dict(overlap_count=True), "invalid")):
            r = V(_complete(good, **mut))
            assert r["pass"] is False and any(why in x for x in r["detail"]), (mut, r)
        assert V(good, i=ids[:-1])["pass"] is False                                   # bound to the real ids
        # status(): no record -> PENDING and nothing read; with a record -> the actual check path (collector called)
        calls = {"n": 0}

        def collector():
            calls["n"] += 1
            return {**copy.deepcopy(fx), "b7_record": T0B.read_b7_record(d / "rec.json")}
        with _Patch((T0B, "collect_real_inputs", collector)):
            assert T0B.status(d / "rec.json")[0] == "PENDING" and calls["n"] == 0
            (d / "rec.json").write_text(_pj.dumps(_complete(draft, verifier_role="")), encoding="utf-8")
            st, why, res = T0B.status(d / "rec.json")
            assert calls["n"] == 1 and st == "FAIL" and res["checks"]["B7"]["pass"] is False      # invalid evidence never passes
            (d / "rec.json").write_text("{not json", encoding="utf-8")
            assert T0B.status(d / "rec.json")[0] == "FAIL"
    assert T0B.status()[0] == "PENDING" and not (K.ROOT / T0B.B7_RECORD_PATH).exists()
    import ast                                               # no package module imports or executes the custodian script
    for q in (K.ROOT / "experiments" / "aawf_f3" / "aawf_f3").glob("*.py"):
        if q.name == "tests_f3.py":
            continue
        txt = q.read_text(encoding="utf-8")
        for n in ast.walk(ast.parse(txt)):
            if isinstance(n, (ast.Import, ast.ImportFrom)):
                names = [x.name for x in n.names] + [getattr(n, "module", None) or ""]
                assert not any("custodian" in x or "b7_custodian_check" in x for x in names), (q.name, names)
        assert "spec_from_file_location" not in txt and "runpy" not in txt, q.name


SKIPPED = {"real level-1 code (F2 fit_level1 / condition estimator / Platt, F1 references) inside the F3 driver":
           "would fit logistic models (even on synthetic data); replaced by the deterministic fit-free testkit.fake_level1 (decision D8: "
           "the LOFO level-1 path is covered by static review of the frozen code; a run-time failure makes the unit NOT EVALUABLE)"}

TESTS = [t_frozen_code_loaded, t_config_and_criteria, t_guards, t_level0_clean_equals_F1, t_level0_D_rows, t_fit_plan_isolation,
         t_tau_rules, t_check_T2_logic, t_metrics_and_verdict,
         t_probe_plan_matches_doc, t_probe_orchestrator_stdlib_only, t_probe_blocked_without_approval,
         t_probe_fold0_procedure_stub, t_probe_decision_rule, t_probe_compare_end_to_end, t_probe_preferred_rule, t_probe_threadpool_and_env,
         t_t2_spec, t_t2_orchestrator_stdlib_only, t_t2_blocked_and_approval_rules, t_t2_selection_recorder_stub,
         t_t2_counts_and_row_order_on_stored_F2, t_t2_t1_eval_rules, t_t2_overall_rules, t_t2_fold_detail_synthetic,
         t_t2_amendment_rev2_and_design_preserved,
         t_p1_default_paths_unchanged, t_p1_fit_counts, t_p1_lofo_isolation, t_p1_logo_isolation_and_salts, t_p1_missing_conditions_not_evaluable,
         t_p1_metrics_prepared, t_p1_criteria_boundaries, t_p1_verdict_label_and_wording, t_p1_shortcut_diagnostics, t_p1_t3_and_freeze,
         t_p1_end_to_end_replay_and_reproducibility, t_p1_final_models_and_exports, t_p3_t2c_gate, t_p3_environment, t_p1_f3run_approval_rules,
         t_p1_orchestrator_stdlib_and_resume,
         t_c_thresholds_unchanged, t_c_exact_boundaries_G1_G2_G3, t_c_ties_zeros_ci_pvalues, t_c_holm_exact_and_adjusted, t_c_bootstrap_procedure,
         t_c_g6_flags_and_report, t_c_gate_status_enforcement,
         t_i_spec_jobs_counts, t_i_synthetic_data, t_i_no_project_inputs, t_i_audit_hook_subprocess, t_i_terminate_on_refusal, t_i_write_restrictions, t_i_snapshot_and_fail_fast, t_i_audit_allowlist_imports, t_i_child_prefit_sequence, t_i_execution_guards, t_i_job_wrappers_stub,
         t_p6_c1_operation_validators, t_p6_c2_consumed_registry_and_ledger, t_p6_orchestrator_lock, t_p6_execution_context,
         t_p6_c3_output_binding_stop_and_resume, t_p6_c4_direct_calls, t_p6_c5_production_evaluation_locked, t_p6_c6_child_protections, t_p6_c6_real_import_path_under_audit,
         t_p6_c7_family_order_regression, t_p6_t0b_checker, t_p6_b7_custodian_procedure, t_p6_spec_and_preservation]


def main():
    res = {}
    for t in TESTS:
        try:
            t(); res[t.__name__] = "PASS"
        except Exception as e:  # noqa: BLE001
            res[t.__name__] = f"FAIL: {e!r}"; traceback.print_exc()
    for k, v in res.items():
        print(f"{v:6s} {k}" if v == "PASS" else f"{k}: {v}")
    for k, v in SKIPPED.items():
        print(f"SKIPPED {k}: {v}")
    n_pass = sum(v == "PASS" for v in res.values())
    print(f"{n_pass}/{len(res)} tests PASS; {len(SKIPPED)} skipped by design")
    return res


if __name__ == "__main__":
    r = main()
    sys.exit(0 if all(v == "PASS" for v in r.values()) else 1)
