"""Tests for AAWF-F1 (no data, no network, no model downloads).   python -m aawf_f1.tests_f1"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import traceback

import numpy as np

from aawf_f1 import core as F, fusion as FU, evaluate as EV, runner as RN
from aawf_r3d8 import mitigation as M8

RESULTS, NOTES = [], {}


def test(fn):
    try:
        fn(); RESULTS.append((fn.__name__, "PASS", ""))
    except Exception:
        RESULTS.append((fn.__name__, "FAIL", traceback.format_exc()))
    return fn


def img(seed, h=96, w=128):
    import cv2
    r = np.random.default_rng(seed)
    x = cv2.resize(r.integers(0, 255, (12, 16, 3)).astype(np.uint8), (w, h), interpolation=cv2.INTER_CUBIC).astype(float)
    return np.clip(x + r.normal(0, 6, x.shape), 0, 255).astype(np.uint8)


# ------------------------------------------------------------------------------------------------ synthetic data
SYN_TRAIN = ["clean", "blur0.8", "jpeg60", "noise4"]
SYN_UNK = ["blur0.6", "noise2+jpeg80"]


def synthetic(n=30, seed=0, dims=(10, 12)):
    """FEAT/MEAS with a planted structure: CLIP-like features are strong when clean but blur pushes AUTHENTIC images
    towards the AI direction (smoothness shortcut); DINO-like features are weaker but condition-robust.
    Measurements carry the condition family (+ a small class effect)."""
    r = np.random.default_rng(seed)
    groups = [f"coco:{1000 + i}" for i in range(n)]
    content = r.normal(0, 1, (n, 6))
    FEAT, MEAS = {}, {}
    for c in SYN_TRAIN + SYN_UNK:
        fam = F.family_vector(c)
        FEAT[c] = {v: {} for v in F.VIEWS}
        types = ["A", "F", "A1", "V"] if c in SYN_TRAIN else ["A", "F"]
        for b, d in zip(("clip", "dino"), dims):
            Wc = np.random.default_rng(11 if b == "clip" else 12).normal(0, 1, (6, d))
            sig = np.random.default_rng(21 if b == "clip" else 22).normal(0, 1, d); sig /= np.linalg.norm(sig)
            for v in F.VIEWS:
                FEAT[c][v][b] = {}
                for t in types:
                    lab = 1.0 if t in ("F", "V") else 0.0
                    strength = (2.2 if b == "clip" else 1.2) * (0.6 if t in ("A1", "V") else 1.0)
                    shift = (1.8 * fam[0] if (b == "clip" and lab == 0) else 0.0)      # blur -> authentic looks AI for clip
                    X = content @ Wc + np.outer(np.full(n, lab * strength + shift), sig) + r.normal(0, 1.0, (n, d))
                    FEAT[c][v][b][t] = X
        MEAS[c] = {}
        for t in types:
            lab = 1.0 if t in ("F", "V") else 0.0
            M = r.normal(0, 1, (n, 17))
            M[:, 0] -= 2.5 * fam[0]; M[:, 4] += 2.5 * fam[1]; M[:, 7] += 2.5 * fam[2]; M[:, 3] += 2.5 * fam[3]; M[:, 9] += 0.2 * lab
            MEAS[c][t] = M
    return FEAT, MEAS, groups


def _patch_conditions():
    F.K_TRAIN[:] = SYN_TRAIN; F.K_UNK[:] = SYN_UNK
    FU.PROTO.clear(); FU.PROTO.update({c: F.family_vector(c) for c in SYN_TRAIN})


_ORIG = (list(F.K_TRAIN), list(F.K_UNK), dict(FU.PROTO))


def _restore():
    F.K_TRAIN[:] = _ORIG[0]; F.K_UNK[:] = _ORIG[1]; FU.PROTO.clear(); FU.PROTO.update(_ORIG[2])


# ------------------------------------------------------------------------------------------------ tests
@test
def config_frozen_numbers_and_rules():
    C = F.CRIT
    assert C["A1"]["min_delta_auc"] == 0.020 and C["A2"]["auc_superiority"] == 0.010 and C["A2"]["wfpr_superiority"] == 0.050
    assert C["A2"]["auc_noninferiority_ci_lower"] == -0.010 and C["A2"]["wfpr_noninferiority_ci_upper"] == 0.020 and C["A2"]["holm_required"]
    assert C["A3"] == {"max_wfpr": 0.10, "max_fpr_increase": 0.10, "min_wfpr_reduction_vs_best": 0.05}
    assert C["A5"]["max_wfpr_unk"] == 0.15 and C["A5"]["min_worst_auc_unk"] == 0.75
    assert C["A8"] == {"min_conformal_coverage": 0.87, "min_decision_coverage": 0.70, "max_inconclusive": 0.30,
                       "min_selective_accuracy": 0.95, "max_class_rejection": 0.40}
    assert C["DLR"] == {"max_fpr_increase": 0.10, "min_worst_auc": 0.75}
    assert len(F.METHODS) == 9 and F.ABLATIONS == ["M6noq", "M6swap"] and F.SEEDS == [0, 1, 2]
    assert len(F.K_TRAIN) == 10 and len(F.K_UNK) == 8 and not set(F.K_TRAIN) & set(F.K_UNK)
    for c in F.K_TRAIN + F.K_UNK:
        F.parse_condition(c)
    assert "NOT proof" in F.CONFIG["criteria_text"]["A7"] and "retrospective" in F.CONFIG["operating_points"]["rule"]


@test
def reserved_and_unapproved_conditions_refused():
    for bad in ("blur1.0", "blur1.5", "webp80", "social_chain", "noise5", "noise1", "up2.0", "blur0.4+blur0.8", "sharpen1"):
        try:
            F.parse_condition(bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad}")


@test
def condition_order_noise_field_and_class_independence():
    a, b = img(1), img(2)
    x = F.degrade(a, "noise2+jpeg80", "coco:1")
    import io
    from PIL import Image
    r = F.rng_of("aawf_f1_noise", "coco:1", "noise2+jpeg80")
    nz = np.clip(np.rint(a.astype(float) + r.normal(0, 2.0, a.shape)), 0, 255).astype(np.uint8)
    buf = io.BytesIO(); Image.fromarray(nz).save(buf, "JPEG", quality=80, subsampling=2)
    assert np.array_equal(x, np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))), "order must be noise -> jpeg"
    a2, b2 = F.degrade(a, "noise4", "coco:7"), F.degrade(b, "noise4", "coco:7")
    mid = (a > 20) & (a < 235) & (b > 20) & (b < 235)
    assert np.array_equal((a2.astype(int) - a)[mid], (b2.astype(int) - b)[mid]), "same noise field for every type of a photo"
    assert not np.array_equal(F.degrade(a, "noise4", "coco:8"), a2), "different photos get different noise"
    assert np.array_equal(F.degrade(a, "blur0.8+down0.75", "g"), F.degrade(a, "down0.75+blur0.8", "g")), "canonical order"
    assert np.array_equal(F.degrade(a, "clean", "g"), a)


@test
def measurements_respond_to_conditions():
    a = img(3, 160, 200)
    m0, mb, mj, mn = (F.measure(F.degrade(a, c, "g")) for c in ("clean", "blur0.8", "jpeg60", "noise4"))
    assert m0.shape == (17,) and np.all(np.isfinite(m0)) and len(F.MEAS_NAMES) == 17
    assert mb[0] < m0[0], "blur lowers Laplacian variance"
    assert mn[3] > m0[3], "noise raises the Immerkaer sigma"
    assert mj[4] > m0[4] or mj[5] > m0[5], "JPEG raises blockiness or AC zero fraction"


@test
def grouped_folds_deterministic_disjoint_covering():
    g = [f"coco:{i}" for i in range(37)]
    f1, f2 = F.folds(g, 5, "outer"), F.folds(g, 5, "outer")
    assert all(np.array_equal(a[1], b[1]) for a, b in zip(f1, f2))
    allte = np.concatenate([te for _, te in f1])
    assert sorted(allte.tolist()) == list(range(37)) and all(not set(tr) & set(te) for tr, te in f1)
    assert not all(np.array_equal(a[1], b[1]) for a, b in zip(f1, F.folds(g, 5, "other")))
    chk = RN.leakage_checks(g)
    assert chk["assertions_passed"] == 5 + 5 * 4


@test
def weighted_auc_equals_duplication():
    from sklearn.metrics import roc_auc_score
    r = np.random.default_rng(0)
    s = np.round(r.normal(0, 1, 60), 1); y = (r.random(60) < 0.5).astype(float); w = r.integers(0, 4, 60).astype(float)
    dup = np.repeat(np.arange(60), w.astype(int))
    assert abs(EV.WAUC(s, y)(w) - roc_auc_score(y[dup], s[dup])) < 1e-12


@test
def platt_calibration_and_ece():
    r = np.random.default_rng(1)
    y = (r.random(4000) < 0.5).astype(float)
    true_logit = np.where(y == 1, 1.0, -1.0) + r.normal(0, 1, 4000)
    raw = 3.0 * true_logit + 2.0
    a, b = FU.fit_platt(raw, y)
    z = a * raw + b
    from scipy.special import expit
    assert EV._ece(expit(z), y) < 0.03 and EV._ece(expit(raw), y) > 0.1


@test
def gated_model_gradient_nonneg_and_adaptivity():
    r = np.random.default_rng(2)
    n = 3000
    q = (r.random(n) < 0.5).astype(float)[:, None]
    y = (r.random(n) < 0.5).astype(float)
    good = np.where(y == 1, 1.5, -1.5) + r.normal(0, 1, n)
    z1 = np.where(q[:, 0] == 0, good, r.normal(0, 1, n) + 1.0)                 # detector 1 useless when q = 1
    z2 = np.where(y == 1, 0.8, -0.8) + r.normal(0, 1, n)
    Z = np.column_stack([z1, z2]); w = np.full(n, 1 / n); E = np.zeros((n, 0))
    th = FU.fit_gated(Z, q, E, y, w, 0.1, 100)
    from scipy.optimize import check_grad

    def fval(t):
        from scipy.special import expit
        f, _ = FU.gated_logit(t, Z, q, E); p = np.clip(expit(f), 1e-12, 1 - 1e-12)
        pv = np.r_[0.0, np.full(2, 1e-3), np.full(2, 0.1)] / 100
        return -np.sum(w * (y * np.log(p) + (1 - y) * np.log(1 - p))) + np.sum(pv * t ** 2)

    def gval(t):
        f, U = FU.gated_logit(t, Z, q, E)
        from scipy.special import expit
        rr = w * (expit(f) - y); sig = expit(U); ga = rr[:, None] * sig * Z
        g = np.concatenate([[rr.sum()], ga.sum(0), (ga.T @ q).ravel()]); g += 2 * np.r_[0.0, np.full(2, 1e-3), np.full(2, 0.1)] / 100 * t
        return g
    assert check_grad(fval, gval, th + 0.1) < 1e-4
    _, U = FU.gated_logit(th, Z, q, E)
    wts = FU.softplus(U)
    assert np.all(wts >= 0)
    assert wts[q[:, 0] == 0, 0].mean() > 2 * wts[q[:, 0] == 1, 0].mean(), "detector-1 weight must drop where it is useless"


@test
def estimator_families_and_ood():
    r = np.random.default_rng(3)
    n = 400; fam = (r.random((n, 4)) < 0.3).astype(float)
    M = r.normal(0, 1, (n, 17)); M[:, :4] += 3 * fam
    pos = np.arange(n); gp = {i: f"g{i}" for i in range(n)}
    est = FU.Estimator().fit(M, fam, pos, gp, "t")
    qh = est.qhat(M)
    from sklearn.metrics import roc_auc_score
    assert all(roc_auc_score(fam[:, j], qh[:, j]) > 0.95 for j in range(4))
    far = M[:20] + 25.0
    assert est.ood(far).all() and est.ood(M).mean() < 0.05


@test
def ood_fallback_and_m6r_reliability():
    _patch_conditions()
    try:
        FEAT, MEAS, groups = synthetic(24, 1)
        Z, _ = FU.level0_cross(FEAT, np.arange(24), groups, "t")
        T = FU.make_rows(Z, MEAS, np.arange(24), SYN_TRAIN)
        gp = {i: g for i, g in enumerate(groups)}
        core = FU.Level1Core().fit(T, gp, "t", [1.0])
        T2 = FU.subset(T, np.ones(len(T["y"]), bool)); T2["M"] = T2["M"].copy(); T2["M"][:10] += 40.0
        out, aux = core.predict(T2, {m: 1.0 for m in F.GATED})
        assert aux["ood"][:10].all()
        for m in ("M6", "M6r", "M7"):
            assert np.allclose(out[m][:10], out["M5"][:10]), f"{m} must fall back to M5 on OOD inputs"
        zc = aux["z"]; qb = np.tile(F.family_vector("blur0.8"), (len(zc), 1))
        _, wk = FU.m6r_logit(zc, qb, core.rel)
        rel_b = np.array([max(0, a - 0.5) for a in core.rel["blur0.8"]])
        assert np.allclose(wk[0], rel_b / rel_b.sum(), atol=0.05), (wk[0], rel_b)
        assert set(out) >= set(F.METHODS + ["BEST", "M6noq", "M6swap"])
    finally:
        _restore()


@test
def conformal_quantile_coverage_and_decisions():
    assert FU._conf_q(np.arange(1, 9) / 10, 0.10) == np.inf                      # n = 8: ceil(9 * 0.9) = 9 > 8 -> infinite
    assert FU._conf_q(np.arange(1, 10) / 10, 0.10) == 0.9                       # n = 9: ceil(10 * 0.9) = 9 -> 9th of 9
    assert FU._conf_q(np.arange(1, 20) / 20, 0.10) == 18 / 20                    # n = 19: ceil(20 * 0.9) = 18
    r = np.random.default_rng(4)
    s = r.random(2000)
    q = FU._conf_q(s[:1000], 0.10)
    assert 0.88 <= np.mean(s[1000:] <= q) <= 0.92
    thr = {"X": {"conformal": {f"{l}|{c}|{a}": (0.6 if l == 0 else 0.7) for l in (0, 1) for c in ["*", "clean"] + F.FAMILIES for a in (0.1, 0.02)},
                 "tau": 0.0, "tau_tpr80": 0.0, "delta_cov80": 0.1}, "disagree_p90": 1.0}
    aux = {"qhat": np.zeros((3, 4)), "ood": np.zeros(3), "z": np.array([[2, 2, 2], [-3, -3, -3], [0, 0, 0.0]])}
    d = FU.decide("X", np.array([3.0, -3.0, 0.0]), aux, thr)
    assert d["conf_dec"].tolist() == [1, 0, -1], d                               # p=.95 -> {AI}; p=.05 -> {auth}; p=.5 -> both


@test
def uncertainty_conformal_vs_decision_coverage():
    sa = np.array([1, 1, 0, 1, 0, 0], bool); si = np.array([0, 1, 1, 0, 1, 0], bool)
    dec = np.where(si & ~sa, 1, np.where(sa & ~si, 0, -1)); y = np.array([0, 0, 1, 1, 1, 0.0])
    u = EV.uncertainty(sa, si, dec, y, np.arange(6), 6, EV.boot_idx(6, 50))
    assert u["conformal_coverage"]["authentic"]["count"] == 2 and u["conformal_coverage"]["ai"]["count"] == 2
    assert u["decision_coverage"]["count"] == 4 and u["inconclusive"]["count"] == 2 and u["decisions"]["empty_set"] == 1
    assert u["selective_accuracy"]["count"] == 3 and u["class_rejection"]["authentic"]["count"] == 2


@test
def verdict_rules_and_primary_improvements():
    def seed(a1=True, a3=True, a4=True, a5=True, pa=True, pn=True, a7=True, pi2=False, p=0.001):
        d = {f"{k}|{m}": {"pass": v} for m in ("M5", "M6") for k, v in (("A1", a1), ("A3", a3), ("A4", a4), ("A5", a5), ("PI2", pi2))}
        d.update({"A2_parts": {"path_a_point": pa, "path_a_noninferior": pn, "path_b_point": False, "path_b_noninferior": True},
                  "A6": {"pass": True}, "A7": {"pass": a7}, "A8": {"pass": False}, "p": {"HF1": p, "HF2": 0.5, "HF3": 0.001, "HF4": 0.5}})
        return d
    v = EV.combine({0: seed(), 1: seed(), 2: seed()})
    assert v["verdict"].startswith("ADAPTIVE FUSION SUPPORTED") and any("deployment readiness" in n for n in v["notes"])
    assert EV.combine({0: seed(a7=False), 1: seed(), 2: seed()})["verdict"] == "FUSION SUPPORTED, ADAPTIVITY NOT SHOWN"
    assert EV.combine({0: seed(p=0.04), 1: seed(), 2: seed()})["criteria"]["A2"] is False      # Holm: 0.04*4 > 0.05 -> not rejected
    v3 = EV.combine({s: seed(a3=False, a5=False, pa=False) for s in range(3)})
    assert v3["verdict"] == "PARTIAL" and v3["primary_improvements"]["PI1"]
    v4 = EV.combine({s: seed(a1=False, a3=False, pa=False) for s in range(3)})
    assert v4["verdict"] == "NOT SUPPORTED"


@test
def end_to_end_nested_synthetic_and_leakage_canary():
    _patch_conditions()
    try:
        FEAT, MEAS, groups = synthetic(30, 5)
        flat, records, Z_out = FU.run_seed(FEAT, MEAS, groups, log=lambda *a: None)
        n = len(groups)
        af = flat["part"] == "AF"
        assert set(flat["pred"]) >= set(FU.EVAL_METHODS)
        for o, (tr, te) in enumerate(F.folds(groups, 5, "outer")):
            assert set(flat["rows"]["pos"][flat["fold"] == o]) == set(te)
        assert all(np.all(np.isfinite(v)) for v in flat["pred"].values())
        res, (pos, cond, y, P, D, aux, W) = EV.evaluate_table(flat, n, SYN_TRAIN, SYN_UNK, B=200)
        est = EV.estimator_report(pos, cond, y, P, aux, flat["fold"][af], SYN_TRAIN)
        cr = EV.seed_criteria(res, est)
        NOTES["synthetic_auc"] = {m: res["methods"][m]["K_train"]["auc"] for m in ("M1", "M2", "M3", "M5", "M6", "M8", "BEST")}
        NOTES["synthetic_wfpr"] = {m: res["methods"][m]["K_train"]["wfpr"] for m in ("M1", "M2", "M5", "M6", "BEST")}
        assert res["methods"]["M1"]["K_train"]["per_condition"]["blur0.8"]["fpr"] > res["methods"]["M1"]["K_train"]["per_condition"]["clean"]["fpr"]
        assert res["methods"]["M6"]["K_train"]["auc"] >= res["methods"]["M5"]["K_train"]["auc"] - 0.02
        assert set(cr) >= {"A1|M6", "A3|M6", "A4|M6", "A5|M6", "A6", "A7", "A8", "A2_parts", "p"}
        # canary: replace every feature/measurement of the held-out photos of outer fold 0 with garbage -> fold-0 fits unchanged
        tr, te = F.folds(groups, 5, "outer")[0]
        G = {c: {v: {b: {t: X.copy() for t, X in d3.items()} for b, d3 in d2.items()} for v, d2 in d1.items()} for c, d1 in FEAT.items()}
        Gm = {c: {t: X.copy() for t, X in d.items()} for c, d in MEAS.items()}
        for c in G:
            for v in G[c]:
                for b in G[c][v]:
                    for t in G[c][v][b]:
                        G[c][v][b][t][te] = 1e3 * np.random.default_rng(9).normal(size=G[c][v][b][t][te].shape)
            for t in Gm[c]:
                Gm[c][t][te] = -1e3
        for FE, ME, tag in ((FEAT, MEAS, "a"), (G, Gm, "b")):
            Zin, _ = FU.level0_cross(FE, tr, groups, "inner|0")
            d1 = FU.fit_detector("D1", FE, tr, groups, "sel|0")
            L1 = FU.fit_level1(FU.make_rows(Zin, ME, tr, SYN_TRAIN), {i: g for i, g in enumerate(groups)}, "l1|0")
            NOTES[f"canary_{tag}"] = (d1["model"][-1].coef_.ravel()[:3].round(8).tolist(), L1["core"].theta["M6"][L1["lam"]["M6"]][:4].round(8).tolist(),
                                      L1["thr"]["M6"]["tau"])
        assert NOTES["canary_a"] == NOTES["canary_b"], "held-out photos influenced a fold fit (leakage)"
    finally:
        _restore()


@test
def selection_freeze_resume_and_tamper():
    _patch_conditions()
    try:
        FEAT, MEAS, groups = synthetic(25, 7)
        with tempfile.TemporaryDirectory() as out:
            d = os.path.join(out, "features", "S"); os.makedirs(d)
            for c in FEAT:
                arr = {f"{b}|{v}|{t}": FEAT[c][v][b][t].astype(np.float16) for v in FEAT[c] for b in FEAT[c][v] for t in FEAT[c][v][b]}
                np.savez_compressed(os.path.join(d, f"{c}__s0.npz"), **arr)
                np.savez_compressed(os.path.join(d, f"{c}__meas.npz"), **{t: MEAS[c][t].astype(np.float32) for t in MEAS[c]})
            photos = [{"group": g, "gen": "sdxl_base_1_0", "split": "training"} for g in groups]
            RN.write_config(out)
            fz, R = RN.selection(out, photos, None, seeds=[0], log=lambda *a: None)
            assert fz["verdict"] == R["combined"]["verdict"]
            fz2, _ = RN.selection(out, photos, None, seeds=[0], log=lambda *a: None)
            assert fz2 == fz, "resume must return the identical freeze"
            p = os.path.join(out, "S_results.json"); j = json.load(open(p)); j["n_photos"] = 999; json.dump(j, open(p, "w"))
            try:
                RN.require_freeze(out)
                raise AssertionError("tampered S_results accepted")
            except AssertionError as e:
                assert "changed after the freeze" in str(e)
            try:
                M8.write_lock(os.path.join(out, "freeze.json"), {"x": 1})
                raise AssertionError("freeze rewritten")
            except RuntimeError:
                pass
    finally:
        _restore()


def main():
    for name, st, msg in RESULTS:
        print(f"[{st}] {name}" + (f"\n{msg}" if msg else ""))
    for k, v in NOTES.items():
        print(f"[note] {k}: {json.dumps(v, default=str)}")
    n_fail = sum(1 for _, s, _ in RESULTS if s == "FAIL")
    print(f"\n{len(RESULTS) - n_fail}/{len(RESULTS)} passed")
    return n_fail


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
