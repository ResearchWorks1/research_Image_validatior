"""Tests for AAWF-F2 (no data, no network).   python -m aawf_f2.tests_f2"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import traceback

import numpy as np

from aawf_f1 import core as F1, fusion as FU, runner as RN1
from aawf_f2 import core as C, solvers as SV, estim as ES, pipeline as PL, evaluate as EV, runner as RN
from aawf_r3d8 import mitigation as M8

RESULTS, NOTES = [], {}


def test(fn):
    try:
        fn(); RESULTS.append((fn.__name__, "PASS", ""))
    except Exception:
        RESULTS.append((fn.__name__, "FAIL", traceback.format_exc()))
    return fn


SYN_TRAIN = ["clean", "blur0.8", "jpeg60", "noise4"]
SYN_UNK = ["blur0.6", "noise2+jpeg80"]
_ORIG = (list(F1.K_TRAIN), list(F1.K_UNK), list(C.K_TRAIN), list(C.K_UNK), dict(FU.PROTO))


def _patch():
    F1.K_TRAIN[:] = SYN_TRAIN; F1.K_UNK[:] = SYN_UNK; C.K_TRAIN[:] = SYN_TRAIN; C.K_UNK[:] = SYN_UNK
    FU.PROTO.clear(); FU.PROTO.update({c: F1.family_vector(c) for c in SYN_TRAIN})


def _restore():
    F1.K_TRAIN[:] = _ORIG[0]; F1.K_UNK[:] = _ORIG[1]; C.K_TRAIN[:] = _ORIG[2]; C.K_UNK[:] = _ORIG[3]; FU.PROTO.clear(); FU.PROTO.update(_ORIG[4])


def synthetic(n=30, seed=0):
    """CLIP-like features shift authentic towards AI under blur; DINO-like robust; measurements carry the condition (and E4 differences)."""
    r = np.random.default_rng(seed)
    groups = [f"coco:{3000 + i}" for i in range(n)]
    content = r.normal(0, 1, (n, 6))
    FEAT, MEAS, MEASOP = {}, {}, {}
    for c in SYN_TRAIN + SYN_UNK:
        fam = F1.family_vector(c); FEAT[c] = {v: {} for v in F1.VIEWS}
        types = ["A", "F", "A1", "V"] if c in SYN_TRAIN else ["A", "F"]
        for b, d in (("clip", 10), ("dino", 12)):
            Wc = np.random.default_rng(11 if b == "clip" else 12).normal(0, 1, (6, d))
            sig = np.random.default_rng(21 if b == "clip" else 22).normal(0, 1, d); sig /= np.linalg.norm(sig)
            for v in F1.VIEWS:
                FEAT[c][v][b] = {}
                for t in types:
                    lab = 1.0 if t in ("F", "V") else 0.0
                    shift = 1.8 * fam[0] if (b == "clip" and lab == 0) else 0.0
                    FEAT[c][v][b][t] = content @ Wc + np.outer(np.full(n, lab * (2.2 if b == "clip" else 1.2) + shift), sig) + r.normal(0, 1, (n, d))
        MEAS[c], MEASOP[c] = {}, {}
        for t in types:
            M = r.normal(0, 1, (n, 17)); M[:, 0] -= 2.5 * fam[0]; M[:, 4] += 2.5 * fam[1]; M[:, 7] += 2.5 * fam[2]; M[:, 3] += 2.5 * fam[3]
            MEAS[c][t] = M; MEASOP[c][t] = M - 0.5 + r.normal(0, 0.1, M.shape)
    return FEAT, MEAS, MEASOP, groups


@test
def config_frozen_numbers_and_verdicts():
    P = C.CRIT
    assert P["P1"] == {"max_wfpr": 0.10, "max_dfpr": 0.10, "min_wauc": 0.75, "min_tpr": 0.50} and P["P2"]["max_wfpr"] == 0.15
    assert P["P3"]["min_tpr_gain"] == 0.03 and P["P3"]["max_wfpr_excess_ci_upper"] == 0.02 and P["P3"]["min_auc_diff_ci_lower"] == -0.010
    assert P["P4"]["min_wfpr_reduction"] == 0.05 and P["P5"]["min_tpr_gain"] == 0.05
    assert P["P6"]["max_leak"] == 0.70 and C.LEAK_SELECT == 0.65 and P["P6"]["max_leak_ci_upper"] == 0.75
    assert P["P7"] == {"max_ece_pooled": 0.05, "max_ece_condition": 0.10, "max_brier_excess": 0.005}
    assert P["P8"]["min_decision_coverage"] == 0.70 and P["P8"]["min_selective_accuracy"] == 0.95 and P["P8"]["min_conformal_coverage"] == 0.87
    assert C.ALPHA == 0.10 and C.ALPHA_CONS == 0.05 and C.ALPHAS == [0.05, 0.075, 0.10, 0.125, 0.15] and C.GRID_STEP == {2: 0.01, 3: 0.02}
    assert "not a proof of impossibility" in C.CONFIG["verdict"]["5"] and "ADAPTIVE NOT EVALUABLE" in C.CONFIG["verdict"]["0"]


@test
def finite_sample_threshold_alpha_and_ties():
    r = np.random.default_rng(0)
    for n in (9, 10, 95, 119, 120):
        s = np.round(r.normal(0, 1, n), 1)                       # many ties
        for a in (0.05, 0.10, 0.15):
            t = C.tau_rule(s, a)
            assert np.sum(s >= t) <= np.floor(a * n + 1e-12), (n, a)
    s = np.arange(100.0)
    assert np.sum(s >= C.tau_rule(s, 0.10)) == 10 and C.tau_rule(s, 0.10) > 89 and C.tau_rule(s, 0.10) <= 90 + 1e-9    # 90th percentile
    assert np.sum(s >= C.tau_rule(s, 0.05)) == 5
    s2 = np.array([1, 1, 1, 1, 1, 2, 2, 2, 2, 2.0])
    assert np.sum(s2 >= C.tau_rule(s2, 0.20)) == 0, "ties at the cut are never flagged"


@test
def robust_and_cell_thresholds_meet_alpha_per_condition():
    _patch()
    try:
        r = np.random.default_rng(1); n = 400
        cond = np.array(SYN_TRAIN * 100); y = np.repeat([0, 1], 200)
        f = r.normal(0, 1, n) + (cond == "blur0.8") * 1.5 + y
        t = C.tau_rob(f, y, cond, 0.10)
        assert all(np.mean(f[(y == 0) & (cond == c)] >= t) <= 0.10 for c in SYN_TRAIN)
        cells = np.where(np.isin(cond, ["blur0.8"]), "smoothing", "clean")
        tc = C.tau_cells(f, y, cond, cells, 0.10)
        for c in SYN_TRAIN:
            g = "smoothing" if c == "blur0.8" else "clean"
            assert np.mean(f[(y == 0) & (cond == c)] >= tc[g]) <= 0.10
        Fm = np.column_stack([f, f * 2]); tm = C.tau_rob_matrix(Fm, y, cond, 0.10)
        assert np.isclose(tm[0], t) and np.isclose(tm[1], C.tau_rob(f * 2, y, cond, 0.10))
    finally:
        _restore()


@test
def np_grid_matches_bruteforce_and_tiebreak():
    _patch()
    try:
        r = np.random.default_rng(2); n = 400
        cond = np.array(SYN_TRAIN * 100); y = np.repeat([0, 1], 200)
        Z = np.column_stack([y * 2 + r.normal(0, 1, n) + (cond == "blur0.8") * (1 - y) * 3, y * 1 + r.normal(0, 1, n)])
        res = SV.np_fix(Z, y, cond, 0.10, dino_col=1)
        best = -1
        for w in C.simplex_grid(2):
            f = Z @ w; t = C.tau_rob(f, y, cond, 0.10); best = max(best, np.mean(f[y == 1] >= t))
        assert np.isclose(res["tpr"], best), (res, best)
        f = Z @ res["w"]; t = C.tau_rob(f, y, cond, 0.10)
        assert all(np.mean(f[(y == 0) & (cond == c)] >= t) <= 0.10 for c in SYN_TRAIN)
        Zt = np.column_stack([Z[:, 0], Z[:, 0]])                 # identical detectors -> every point ties -> largest DINO weight
        assert np.allclose(SV.np_fix(Zt, y, cond, 0.10, dino_col=1)["w"], [0, 1])
    finally:
        _restore()


@test
def adaptive_guard_and_planted_gain():
    _patch()
    try:
        r = np.random.default_rng(3); n = 800
        cond = np.array(SYN_TRAIN * 200); y = np.repeat([0, 1], 400)
        cells = np.array([C.true_cell(c) for c in cond])
        z1 = y * 2.5 + r.normal(0, 1, n) + (cond == "blur0.8") * (1 - y) * 3.0       # useless (shifted) under smoothing
        z2 = y * 1.2 + r.normal(0, 1, n)
        Z = np.column_stack([z1, z2])
        rf = SV.np_fix(Z, y, cond, 0.10, 1); ra = SV.np_ada(Z, y, cond, cells, 0.10, rf["w"], 1)
        f = SV.ada_scores(Z, cells, {g: np.asarray(w) for g, w in ra["W"].items()}); t = C.tau_rob(f, y, cond, 0.10)
        tpr_ra = np.mean(f[y == 1] >= t)
        assert tpr_ra >= rf["tpr"] + C.GUARD, (tpr_ra, rf["tpr"])
        assert ra["W"]["smoothing"][1] > ra["W"]["clean"][1], ra["W"]
        noise = np.column_stack([y * 1.0 + r.normal(0, 1, n), y * 1.0 + r.normal(0, 1, n)])
        rf2 = SV.np_fix(noise, y, cond, 0.10, 1); ra2 = SV.np_ada(noise, y, cond, np.full(n, "clean"), 0.10, rf2["w"], 1)
        # one cell covering all rows: the best cell candidate IS the RF optimum, so the guard must keep the RF weights exactly
        assert np.allclose(ra2["W"]["clean"], rf2["w"]), (ra2["W"]["clean"], rf2["w"])
        NOTES["planted_adaptive"] = {"RF": rf["tpr"], "RA": round(float(tpr_ra), 4), "W": ra["W"]}
    finally:
        _restore()


@test
def anchor_reduces_to_fixed_and_caps_clip():
    _patch()
    try:
        r = np.random.default_rng(4); n = 400; cond = np.array(SYN_TRAIN * 100); y = np.repeat([0, 1], 200)
        Z = np.column_stack([y * 2 + r.normal(0, 1, n), y + r.normal(0, 1, n)])
        old = list(C.KAPPAS); C.KAPPAS[:] = [1e9]
        try:
            an = SV.an_fit(Z, y, cond, 0.10); rf = SV.np_fix(Z, y, cond, 0.10, 1)
            assert np.isclose(an["tpr"], rf["tpr"]) and np.allclose(an["w"], rf["w"])
        finally:
            C.KAPPAS[:] = old
        T = SV.an_transform(Z, 1.0)
        assert np.all(T[:, 0] <= Z[:, 1] + 1.0 + 1e-12) and np.all(T[:, 0] <= Z[:, 0] + 1e-12)
    finally:
        _restore()


@test
def dro_minimax_and_ll_simplex():
    _patch()
    try:
        r = np.random.default_rng(5); n = 400; cond = np.array(SYN_TRAIN * 100); y = np.repeat([0, 1], 200)
        Z = np.column_stack([y * 2 + r.normal(0, 1, n) + (cond == "blur0.8") * (1 - y) * 2.5, y + r.normal(0, 1, n)])
        ll = SV.ll_simplex(Z, y, cond); dro = SV.dro_fix(Z, y, cond)
        ll_max = np.max(SV.cond_losses(ll["s"] * (Z @ ll["w"]) + ll["b"], y, cond))
        assert dro["max_loss"] <= ll_max + 1e-9, (dro["max_loss"], ll_max)
        from sklearn.linear_model import LogisticRegression
        w = SV.balanced_weights(y, cond); lr = LogisticRegression(C=1e6, max_iter=3000).fit(Z, y, sample_weight=w * len(w))
        d = lr.coef_[0] / lr.coef_[0].sum()
        assert np.allclose(ll["w"], d, atol=0.03), (ll["w"], d)
        NOTES["dro_vs_ll_max_loss"] = (round(dro["max_loss"], 4), round(float(ll_max), 4))
    finally:
        _restore()


@test
def estimator_variants_gate_and_not_evaluable():
    _patch()
    try:
        FEAT, MEAS, MEASOP, groups = synthetic(40, 1)
        Z, _ = FU.level0_cross(FEAT, np.arange(40), groups, "t")
        T = PL.make_rows(Z, MEAS, MEASOP, np.arange(40), SYN_TRAIN)
        gp = {i: g for i, g in enumerate(groups)}
        v, P, table, fop = ES.select(T, gp, "t")
        assert v in C.EST_VARIANTS and all(table[k]["leakage"] <= 1 for k in table)
        e2 = ES.CellEstimator().fit("E2", T["M"], T["Mop"], T["y"], T["cond"], T["cell_true"])
        assert e2.lr is not None
        T2 = dict(T); T2["M"] = T["M"].copy(); T2["M"][:, 9] += 6.0 * T["y"]; T2["Mop"] = T["Mop"].copy(); T2["Mop"][:, 9] -= 6.0 * T["y"]
        T2["M"][:, 10] += 6.0 * T["y"]
        v2, P2, table2, _ = ES.select(T2, gp, "t")
        NOTES["leaky_table"] = table2
        assert v2 is None or table2[v2]["leakage"] <= C.LEAK_SELECT
        old = C.LEAK_SELECT; C.LEAK_SELECT = -1.0                  # force: no variant can pass the gate
        try:
            assert ES.select(T, gp, "t")[0] is None
            L = PL.fit_level1(T, gp, "t2", names=["R1", "R2", "R3", "RF", "RA", "DROF", "DROA", "AN", "OR", "F1M5S"])
            assert not L["adaptive_ok"] and L["params"]["RA"].get("not_evaluable") and L["est"] is None
            assert all(np.allclose(w, L["params"]["RF"]["w"]) for w in L["params"]["RA"]["W"].values())
        finally:
            C.LEAK_SELECT = old
    finally:
        _restore()


@test
def risk_band_and_conformal():
    r = np.random.default_rng(6); n = 2000
    y = (r.random(n) < 0.5).astype(int); p = np.clip(0.5 + (y - 0.5) * r.uniform(0, 1, n) + r.normal(0, 0.1, n), 0.001, 0.999)
    cells = np.full(n, "clean")
    b = PL.risk_band(p, y, cells)
    d = np.abs(p - 0.5) >= b["clean"]
    from scipy.stats import beta
    err, m = int(np.sum(d & ((p >= 0.5) != (y == 1)))), int(d.sum())
    assert beta.ppf(0.95, err + 1, m - err) <= 0.05 + 1e-12
    if b["clean"] > 0:
        d2 = np.abs(p - 0.5) >= b["clean"] - 0.01; e2, m2 = int(np.sum(d2 & ((p >= 0.5) != (y == 1)))), int(d2.sum())
        assert beta.ppf(0.95, e2 + 1, m2 - e2) > 0.05, "smallest qualifying band"
    q = PL.conformal_q(p, y, cells, np.arange(n))
    assert q[(0, "clean")] == q[(0, "clean")] and 0 < q[(1, "clean")] <= 1


@test
def end_to_end_nested_stage0_and_verdict_inputs():
    _patch()
    try:
        FEAT, MEAS, MEASOP, groups = synthetic(25, 2)
        f1_flat, _, f1_z = FU.run_seed(FEAT, MEAS, groups, log=lambda *a: None)
        rows, recs, Z_out = PL.run_seed(FEAT, MEAS, MEASOP, groups, log=lambda *a: None)
        for d in Z_out:
            for k in Z_out[d]:
                assert np.allclose(Z_out[d][k], f1_z[d][k], atol=0, rtol=0, equal_nan=True), "level-0 reproduction"
        af = f1_flat["part"] == "AF"
        for m in ("M4", "M5", "M6"):
            assert np.array_equal(np.concatenate([r["scores"][f"F1{m}"] for r in rows]), f1_flat["pred"][m][af]), f"F1 {m} reproduction"
        for o, (tr, te) in enumerate(F1.folds(groups, 5, "outer")):
            assert set(rows[o]["pos"]) == set(te)
        flat = PL.flatten(rows)
        assert {"RF|ROB10", "RA|ROB10", "F1M5|OP1", "R2|ROB10", "OR|CELL10", "RAswap|ROB10", "RF@0.05|OWN", "RA_all3|ROB10", "AN|ROB10"} <= set(flat["dec"])
        res = EV.seed_eval(flat, 25, all(r["adaptive_ok"] for r in recs), B=100)
        assert "P3_parts" in res["criteria"] and set(res["p"]) == {"H1", "H2", "H3", "H4"}
        for a in ("RF|ROB10", "RA|ROB10"):
            assert res["metrics"][a]["K_train"]["wfpr"] is not None
        NOTES["synthetic_arms"] = {a: (res["metrics"][a]["K_train"]["tpr"], res["metrics"][a]["K_train"]["wfpr"]) for a in ("F1M5|OP1", "F1M5|ROB10", "RF|ROB10", "RA|ROB10", "R2|ROB10")}
    finally:
        _restore()


@test
def verdict_rules_exact():
    def seed(**kw):
        cr = {f"P{i}|{a}": True for i in (1, 2) for a in ("RA|ROB10", "RF|ROB10", "DROF|ROB10", "AN|ROB10", "F1M5|ROB10", "DROA|ROB10", "RF|CELL10", "RA|CELL10", "F1M5|CELL10")}
        cr.update({f"P{i}|{a}": True for i in (4, 5) for a in ("RF|ROB10", "DROF|ROB10", "AN|ROB10")})
        cr.update({"P6": True, "P6_leakage_clause": True, "P7": True, "P8|RA": True, "P8|RF": True, "P3_parts": {"point": True, "noninferior": True}})
        cr.update(kw)
        return {"criteria": cr, "p": {"H1": 0.001, "H2": 0.001, "H3": 0.001, "H4": 0.001}}
    V = EV.combine({s: seed() for s in range(3)}, True)
    assert V["verdict"] == "ROBUST ADAPTIVE SUPPORTED", V["verdict"]
    V = EV.combine({s: seed(P3_parts={"point": False, "noninferior": True}) for s in range(3)}, True)
    assert V["verdict"] == "THRESHOLD-ONLY SUFFICIENT"
    off = {f"P1|F1M5|ROB10": False}
    V = EV.combine({s: seed(P3_parts={"point": False, "noninferior": True}, **off) for s in range(3)}, True)
    assert V["verdict"].startswith("ROBUST FIXED SUFFICIENT (RF")
    allp1 = {k: False for k in seed()["criteria"] if k.startswith("P1|")}
    V = EV.combine({s: seed(P3_parts={"point": False, "noninferior": True}, **allp1) for s in range(3)}, True)
    assert V["verdict"].startswith("NOT FEASIBLE") and "not a proof" in V["verdict"]
    some = dict(allp1); some["P1|RF|CELL10"] = True
    V = EV.combine({s: seed(P3_parts={"point": False, "noninferior": True}, **some) for s in range(3)}, True)
    assert V["verdict"] == "PARTIAL"
    V = EV.combine({s: seed(P6_leakage_clause=False) for s in range(3)}, True)
    assert V["verdict"].startswith("ADAPTIVE NOT EVALUABLE WITHOUT LEAKAGE; THRESHOLD-ONLY SUFFICIENT"), V["verdict"]
    V = EV.combine({s: seed() for s in range(3)}, False)
    assert V["verdict"].startswith("ADAPTIVE NOT EVALUABLE WITHOUT LEAKAGE"), V["verdict"]
    V = EV.combine({0: seed(P7=False), 1: seed(), 2: seed()}, True)
    assert any("calibration" in n for n in V["notes"])


@test
def selection_stage0_freeze_resume_tamper_and_stage0_stop():
    _patch()
    try:
        FEAT, MEAS, MEASOP, groups = synthetic(25, 3)
        photos = [{"group": g, "gen": "sdxl_base_1_0", "split": "training"} for g in groups]
        with tempfile.TemporaryDirectory() as root:
            f1dir, out = os.path.join(root, "f1"), os.path.join(root, "f2")
            d = os.path.join(f1dir, "features", "S"); os.makedirs(d); os.makedirs(os.path.join(f1dir, "S"))
            for c in FEAT:
                np.savez_compressed(os.path.join(d, f"{c}__s0.npz"), **{f"{b}|{v}|{t}": FEAT[c][v][b][t].astype(np.float16) for v in FEAT[c] for b in FEAT[c][v] for t in FEAT[c][v][b]})
                np.savez_compressed(os.path.join(d, f"{c}__meas.npz"), **{t: MEAS[c][t].astype(np.float32) for t in MEAS[c]})
            FE, ME = RN1.load_features(f1dir, "S", 0)
            flat1, _, Z1 = FU.run_seed(FE, ME, groups, log=lambda *a: None)
            RN1._save_flat(os.path.join(f1dir, "S", "pred_s0.npz"), flat1)
            np.savez_compressed(os.path.join(f1dir, "S", "zout_s0.npz"), **{f"{dd}|{c}|{t}": v for dd in Z1 for (c, t), v in Z1[dd].items()})
            od = os.path.join(out, "features_op", "S"); os.makedirs(od)
            for c in MEASOP:
                np.savez_compressed(os.path.join(od, f"{c}__measop.npz"), **{t: MEASOP[c][t].astype(np.float32) for t in ("A", "F")})
            RN.write_config(out)
            fz, R = RN.selection(out, f1dir, photos, seeds=[0], log=lambda *a: None, B=50)
            assert R["stage0"][0]["ok"] and R["stage0"][0]["max_abs_diff_level0_zout"] == 0.0
            fz2, _ = RN.selection(out, f1dir, photos, seeds=[0], log=lambda *a: None, B=50)
            assert fz2 == fz
            p = os.path.join(out, "verdict.json"); j = json.load(open(p)); j["verdict"] = "ROBUST ADAPTIVE SUPPORTED"; json.dump(j, open(p, "w"))
            try:
                RN.require_freeze(out); raise AssertionError("tamper accepted")
            except AssertionError as e:
                assert "changed after the freeze" in str(e)
            zz = dict(np.load(os.path.join(f1dir, "S", "zout_s0.npz"))); k0 = sorted(zz)[0]; zz[k0] = zz[k0] + 1e-3
            np.savez_compressed(os.path.join(f1dir, "S", "zout_s0.npz"), **zz)
            rows, recs, Z_out = PL.run_seed(FE, ME, MEASOP, groups, log=lambda *a: None)
            try:
                RN.stage0(rows, Z_out, f1dir, 0); raise AssertionError("stage 0 mismatch not detected")
            except RN.StageZeroError:
                pass
            try:
                M8.write_lock(os.path.join(out, "freeze.json"), {"x": 1}); raise AssertionError("freeze rewritten")
            except RuntimeError:
                pass
    finally:
        _restore()


@test
def e4_identical_processing_both_classes():
    import cv2
    img = np.random.default_rng(7).integers(0, 255, (96, 128, 3)).astype(np.uint8)
    with tempfile.TemporaryDirectory() as out:
        photos = [{"group": "coco:1"}]
        RN.compute_measop(out, "Z", photos, None, conds=["clean", "blur0.8"], image_loader=lambda p, r: {"A": img, "F": img.copy()}, log=lambda *a: None)
        with np.load(os.path.join(out, "features_op", "Z", "blur0.8__measop.npz")) as z:
            a, f = z["A"], z["F"]
        assert np.array_equal(a, f), "the operator path must not depend on the class"
        ref = F1.measure(cv2.GaussianBlur(F1.degrade(img, "blur0.8", "coco:1"), (0, 0), 0.6))
        assert np.allclose(a[0], ref, atol=1e-4)


def main():
    for name, st, msg in RESULTS:
        print(f"[{st}] {name}" + (f"\n{msg}" if msg else ""))
    for k, v in NOTES.items():
        print(f"[note] {k}: {json.dumps(v, default=str)[:600]}")
    n_fail = sum(1 for _, s, _ in RESULTS if s == "FAIL")
    print(f"\n{len(RESULTS) - n_fail}/{len(RESULTS)} passed")
    return n_fail


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
