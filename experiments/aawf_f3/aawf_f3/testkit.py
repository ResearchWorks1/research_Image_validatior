"""AAWF-F3 fit-free test kit (P1, 2026-11-30). Used ONLY by tests_f3.py.

* synthetic S-like inputs (FEAT, MEAS, MEASOP, photos with generators);
* the hash stub level-0 model (learns nothing; output depends on exactly which rows were used);
* `fake_level1(M)`: a context manager that temporarily replaces the frozen level-1 functions that would fit models
  (F2 fit_level1 / predict / calibrators, F1 fit_level1 / f1_ref_arms / fit_platt) by deterministic, fit-free stand-ins with the
  same output structure, and restores them on exit. Pure frozen helpers (make_rows, apply_cal, tau_rob, folds) stay real;
* `no_real_fit()`: any real scikit-learn fit inside the block raises;
* `digest(obj)`: canonical sha256 of nested dict/list/array outputs (golden baselines).
Nothing here reads project features or writes files.
"""
from __future__ import annotations

import contextlib
import hashlib
import json

import numpy as np

from aawf_f3 import core as K

N_MEAS = 17


# ------------------------------------------------------------------------------------------------ stub level-0 model
class StubModel:
    def __init__(self, C):
        self.C = C

    def fit(self, X, y, **kw):
        h = hashlib.sha256(np.ascontiguousarray(X).tobytes() + np.ascontiguousarray(y).tobytes() + repr(self.C).encode()
                           + (np.ascontiguousarray(kw.get("logisticregression__sample_weight", np.zeros(0))).tobytes())).digest()
        self.w = np.frombuffer((h * (X.shape[1] // 32 + 1))[:X.shape[1]], dtype=np.uint8).astype(float) - 127.5
        self.n_rows = int(X.shape[0]); self.rows_digest = hashlib.sha256(np.ascontiguousarray(X).tobytes()).hexdigest()[:16]
        return self

    def decision_function(self, X):
        return np.asarray(X) @ self.w / 100.0

    # JSON coefficient dump interface used by export.model_json (mirrors a sklearn Pipeline's scaler + logistic regression)
    def coef_dump(self):
        return {"stub": True, "C": self.C, "w": self.w.tolist()}


def stub_factory(C):
    return StubModel(C)


stub_factory.is_stub = True


class CountedStubModel(StubModel):
    def __init__(self, C, counter):
        super().__init__(C); self.counter = counter

    def fit(self, X, y, **kw):
        self.counter.n += 1
        return super().fit(X, y, **kw)


class CountingStub:
    """Stub factory that counts fits (for fit-count tests). Module-level classes so that final models can be pickled."""
    is_stub = True

    def __init__(self):
        self.n = 0

    def __call__(self, C):
        return CountedStubModel(C, self)


# ------------------------------------------------------------------------------------------------ synthetic inputs
def synth_inputs(n=30, d=6, seed=0):
    """FEAT[c][view][backbone][type] (n, d); MEAS[c][t] (n, 17); MEASOP[c][t] (n, 17); photos [{group, gen}]."""
    rng = np.random.default_rng(seed)
    groups = [f"coco:{2000 + i}" for i in range(n)]
    photos = [{"group": g, "gen": K.TRAIN_GENS[i % 3], "split": "training"} for i, g in enumerate(groups)]
    FEAT, MEAS, MEASOP = {}, {}, {}
    for c in K.K_TRAIN + K.K_UNK:
        for v in ("Vg", "Vn"):
            for b in ("clip", "dino"):
                types = ("A", "F", "A1", "V") if c in K.K_TRAIN else ("A", "F")
                FEAT.setdefault(c, {}).setdefault(v, {})[b] = {t: np.round(rng.standard_normal((n, d)) + (0.6 if t in ("F", "V") else 0), 6)
                                                               for t in types}
        MEAS[c] = {t: np.round(rng.standard_normal((n, N_MEAS)) + (0.4 if t == "F" else 0), 6) for t in ("A", "F")}
        MEASOP[c] = {t: np.round(rng.standard_normal((n, N_MEAS)), 6) for t in ("A", "F")}
    return FEAT, MEAS, MEASOP, photos


# ------------------------------------------------------------------------------------------------ fake level 1 (fit-free)
def _h(*arrs, salt=""):
    m = hashlib.sha256(salt.encode())
    for a in arrs:
        m.update(np.ascontiguousarray(a).tobytes())
    return int.from_bytes(m.digest()[:4], "little")


def fake_calibrators(R, y):
    """Deterministic affine maps per column (NOT a fit): slope from a hash of the rows, intercept centres the authentic rows."""
    out = []
    for k in range(R.shape[1]):
        a = 1.0 + (_h(R[:, k], y, salt=str(k)) % 50) / 100.0
        b = -a * float(np.mean(R[y == 0, k])) if np.any(y == 0) else 0.0
        out.append((a, b))
    return out


FAKE_NAMES = ["R1", "R2", "R3", "RF", "RF@0.05", "RA"]


def _fake_params(Zc, y, salt):
    h = _h(Zc, y, salt=salt)
    w05 = round(0.05 + (h % 90) / 100.0, 2)
    w10 = round(0.10 + ((h // 97) % 80) / 100.0, 2)
    return {"R1": {}, "R2": {}, "R3": {}, "RF@0.05": {"w": np.array([w05, round(1 - w05, 2)])}, "RF": {"w": np.array([w10, round(1 - w10, 2)])},
            "RA": {"W": {g: [0.5, 0.5] for g in ("clean", "smoothing", "jpeg", "noise")}}}


def _fake_score(m, p, Zc):
    if m in ("R1", "R2", "R3"):
        return Zc[:, int(m[1]) - 1]
    if m in ("RF", "RF@0.05"):
        return Zc[:, :2] @ np.asarray(p["w"])
    return Zc[:, :2].mean(1)


def make_fake_fit_level1(M):
    C, PL = M["C"], M["PL"]

    def fake_fit_level1(T, gpos, salt, names=None):
        names = FAKE_NAMES
        up = np.unique(T["pos"])
        fl = C.folds([gpos[p] for p in up], 4, salt)
        fold_of_pos = np.full(int(T["pos"].max()) + 1, -1)
        for j, (_, te) in enumerate(fl):
            fold_of_pos[up[te]] = j
        y, cond = T["y"], T["cond"]
        oof = {m: np.full(len(y), np.nan) for m in names}
        for j in np.unique(fold_of_pos[T["pos"]]):
            tr = fold_of_pos[T["pos"]] != j; te = ~tr
            cal = fake_calibrators(T["R"][tr], y[tr]); Zc = PL.apply_cal(cal, T["R"])
            P = _fake_params(Zc[tr], y[tr], f"{salt}|{j}")
            for m in names:
                oof[m][te] = _fake_score(m, P[m], Zc[te])
        cal = fake_calibrators(T["R"], y); Zc = PL.apply_cal(cal, T["R"])
        P = _fake_params(Zc, y, salt)
        thr = {}
        for m in names:
            thr[m] = {"ROB10": C.tau_rob(oof[m], y, cond, C.ALPHA), "ROB05": C.tau_rob(oof[m], y, cond, C.ALPHA_CONS)}
        return {"names": names, "params": P, "thr": thr, "oof": oof, "cal": cal, "cellsT": np.full(len(y), "clean"), "adaptive_ok": False,
                "est_variant": None, "fake": True, "rows_conds": sorted(set(cond.tolist()))}
    return fake_fit_level1


def fake_predict(L, Tm):
    from scipy.special import expit
    y = Tm["y"]
    Zc = np.column_stack([a * Tm["R"][:, k] + b for k, (a, b) in enumerate(L["cal"])])
    S = {m: _fake_score(m, L["params"][m], Zc) for m in L["names"]}
    D = {}
    for m in L["names"]:
        for rule in ("ROB10", "ROB05"):
            D[f"{m}|{rule}"] = S[m] >= L["thr"][m][rule]
    cells = np.full(len(y), "clean"); post = np.zeros((len(y), 4)); post[:, 0] = 1
    U = {"RF": {"p_pooled": expit(S["RF"])}}
    return {"scores": S, "dec": D, "cells": cells, "post": post, "unc": U, "z": Zc}


def fake_fu_fit_level1(T, gpos, salt, lams=None):
    return {"fake_f1": True, "salt": salt, "h": _h(T["R"], T["y"], salt=salt)}


def fake_f1_ref_arms(L1, T, cellsT, Tm, cells_test):
    s = Tm["R"].mean(1) + (L1["h"] % 7) / 100.0
    return {"F1M5": s}, {"F1M5|OP1": s >= 0}


def fake_fit_platt(r, y):
    r, y = np.asarray(r, float), np.asarray(y, float)
    a = 1.0 + (_h(r, y, salt="platt") % 30) / 100.0
    return float(a), float(-a * np.median(r))


@contextlib.contextmanager
def fake_level1(M):
    PL, FU = M["PL"], M["FU"]
    saved = {(PL, "fit_level1"): PL.fit_level1, (PL, "predict"): PL.predict, (PL, "calibrators"): PL.calibrators,
             (PL, "f1_ref_arms"): PL.f1_ref_arms, (FU, "fit_level1"): FU.fit_level1, (FU, "fit_platt"): FU.fit_platt}
    PL.fit_level1 = make_fake_fit_level1(M); PL.predict = fake_predict; PL.calibrators = fake_calibrators
    PL.f1_ref_arms = fake_f1_ref_arms; FU.fit_level1 = fake_fu_fit_level1; FU.fit_platt = fake_fit_platt
    try:
        yield
    finally:
        for (mod, name), f in saved.items():
            setattr(mod, name, f)


@contextlib.contextmanager
def no_real_fit():
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    saved = (LogisticRegression.fit, StandardScaler.fit)

    def boom(*a, **k):
        raise AssertionError("a real scikit-learn model was fitted during a fit-free test")
    LogisticRegression.fit = boom; StandardScaler.fit = boom
    try:
        yield
    finally:
        LogisticRegression.fit, StandardScaler.fit = saved


# ------------------------------------------------------------------------------------------------ canonical digest
def _canon(o):
    if isinstance(o, np.ndarray):
        return {"__nd__": str(o.dtype), "shape": list(o.shape), "sha": hashlib.sha256(np.ascontiguousarray(o).tobytes()).hexdigest()}
    if isinstance(o, dict):
        return {str(k): _canon(v) for k, v in sorted(o.items(), key=lambda kv: str(kv[0]))}
    if isinstance(o, (list, tuple)):
        return [_canon(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return repr(float(o))
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if hasattr(o, "w") and hasattr(o, "C"):                 # stub model objects
        return {"stub_C": o.C, "w": _canon(o.w)}
    return o


def digest(obj):
    return hashlib.sha256(json.dumps(_canon(obj), sort_keys=True).encode()).hexdigest()


def default_path_digests(M):
    """Golden digests of the DEFAULT (T2) code paths: level0.select_recipe / fit_detector / level0_cross and
    pipeline.run_seed_f3 for arms B, D, D_half, B_pool (stub level 0, fake level 1, synthetic inputs, all 5 outer folds)."""
    from aawf_f3 import level0 as L0, pipeline as P3
    FEAT, MEAS, MEASOP, photos = synth_inputs()
    groups = [p["group"] for p in photos]
    out = {}
    idx = np.arange(len(groups))[:24]
    for arm in ("B", "D", "D_half", "B_pool"):
        out[f"level0_cross|{arm}"] = digest(L0.level0_cross(M, stub_factory, FEAT, idx, groups, "inner|0", arm))
        out[f"fit_detector|{arm}"] = digest({d: {k: v for k, v in L0.fit_detector(M, stub_factory, d, FEAT, idx, groups, "sel|0", arm).items()}
                                             for d in ("D1", "D2", "D3")})
    with fake_level1(M):
        for arm in ("B", "D", "D_half", "B_pool"):
            rows, recs, Z = P3.run_seed_f3(M, stub_factory, FEAT, MEAS, MEASOP, groups, arm, log=lambda *a: None)
            out[f"run_seed_f3|{arm}"] = digest({"rows": rows, "recs": recs, "Z": {d: {f"{c}|{t}": v for (c, t), v in z.items()} for d, z in Z.items()}})
    return out
