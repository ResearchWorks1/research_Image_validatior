"""AAWF-F3 reproducibility exports (design v5 §8; T5). P1, 2026-11-30. Writes files only into the directory it is given.

per_image/test_<variant>_s<seed>.npz/.csv   one row per held-out (photo, condition, class): photo id, generator, condition, crop seed,
                                            class, fold, raw logit per head, calibrated head scores, fused score / threshold / decision
                                            per method, calibrated probability (G10 Platt, fold-specific)
per_image/level1_<variant>_s<seed>.npz      the level-1 cross-fitted OOF rows every per-fold ROB threshold is computed from
per_image/photos.npz/.csv                   photo positions, ids, generators, 17 clean measurements (A, F), SD3 propensities
per_image/meta.json                         comparator label, spec sha256, criteria (core.CRITERIA), condition sets, G10 Platt
                                            parameters, threshold condition sets, file hashes
replay.py recomputes every reported metric from these files alone.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from aawf_f3 import core as K, evaluate as EV, exact as X, shortcut as SC, verdict as VD

DETS = ["D1", "D2", "D3"]


def tau05_of(r, method):
    if method in ("RF@0.05", "RF"):
        return float(r["thr"][method]["ROB05"])
    if method in ("R1", "R2"):
        return float(r["thr_single"][method]["ROB05"])
    if method == "DAVG":
        return float(r["davg"]["tau05"])
    raise KeyError(method)


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _csv(path, cols):
    keys = list(cols)
    n = len(cols[keys[0]])
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(keys)
        for i in range(n):
            w.writerow([repr(float(cols[k][i])) if np.asarray(cols[k]).dtype.kind == "f" else
                        (int(cols[k][i]) if np.asarray(cols[k]).dtype.kind in "iub" else str(cols[k][i])) for k in keys])


def test_table(unit, variant, seed, photos):
    f = unit["flat"]
    pos, cond, y, fold = (np.asarray(f[k]) for k in ("pos", "cond", "y", "fold"))
    pos = pos.astype(int); fold = fold.astype(int)
    by_fold = {int(r["fold"]): r for r in unit["recs"]}
    cols = {"group": np.array([photos[p]["group"] for p in pos]), "gen": np.array([photos[p]["gen"] for p in pos]), "pos": pos, "cond": cond.astype(str),
            "seed": np.full(len(pos), int(seed)), "y": y.astype(int), "fold": fold}
    typ = np.where(y.astype(int) == 0, "A", "F")
    for d in DETS:
        cols[f"raw_{d}"] = np.array([unit["zout"][f"{d}|{c}|{t}"][p] for c, t, p in zip(cond, typ, pos)], float)
    z = np.asarray(f["z"], float)
    for j, d in enumerate(DETS):
        cols[f"cal_{d}"] = z[:, j]
    for m in EV.methods_of(variant):
        if f"scores|{m}" not in f:
            continue
        cols[f"score|{m}"] = np.asarray(f[f"scores|{m}"], float)
        cols[f"tau05|{m}"] = np.array([tau05_of(by_fold[o], m) for o in fold], float)
        cols[f"dec05|{m}"] = np.asarray(f[f"dec|{m}|ROB05"]).astype(int)
    if all("g10_platt" in r for r in unit["recs"]):
        a = np.array([by_fold[o]["g10_platt"]["a"] for o in fold]); b = np.array([by_fold[o]["g10_platt"]["b"] for o in fold])
        cols["prob|RF@0.05"] = 1 / (1 + np.exp(-(a * cols["score|RF@0.05"] + b)))
    return cols


def level1_table(unit, variant):
    cols = {"fold": [], "pos": [], "cond": [], "y": []}
    ms = [m for m in EV.methods_of(variant)]
    for m in ms:
        cols[f"oof|{m}"] = []
    for r in unit["recs"]:
        lr = r["level1_rows"]; k = len(lr["pos"])
        cols["fold"] += [int(r["fold"])] * k; cols["pos"] += list(lr["pos"]); cols["cond"] += list(lr["cond"]); cols["y"] += list(lr["y"])
        for m in ms:
            cols[f"oof|{m}"] += list(EV.oof_of(r, m))
    out = {k: np.asarray(v) for k, v in cols.items()}
    out["cond"] = out["cond"].astype(str); out["y"] = out["y"].astype(int); out["pos"] = out["pos"].astype(int); out["fold"] = out["fold"].astype(int)
    return out


def export_all(units, photos, meas, prop, label, out_dir, spec_sha256, seeds=None, B=K.B_BOOT):
    seeds = seeds or K.SEEDS
    d = Path(out_dir) / "per_image"
    d.mkdir(parents=True, exist_ok=True)
    meta = {"comparator_label": label, "spec_sha256": spec_sha256, "criteria": K.CRITERIA, "K_train": K.K_TRAIN, "K_unk": K.K_UNK,
            "families": K.FAMILIES, "family_order": list(K.FAMILIES), "train_gens": K.TRAIN_GENS, "seeds": seeds, "bootstrap_B": B, "bootstrap_seed": 0, "alpha": 0.05,
            "meas_names": SC.MEAS_NAMES, "qualifiers": VD.QUALIFIERS, "thresholds_decimal": X.THRESHOLDS, "g6_flags": VD.G6_FLAGS,
            "variants": {}, "files": {}}
    for variant in sorted(units):
        meta["variants"][variant] = {"methods": EV.methods_of(variant), "scope": dict(zip(("tau_conds", "eval_conds", "auc_conds"), EV.scope_of(variant))),
                                     "g10_platt": {}, "tau_conds_recorded": {}}
        for s in seeds:
            u = units[variant][s]
            t = test_table(u, variant, s, photos)
            np.savez_compressed(d / f"test_{variant}_s{s}.npz", **t); _csv(d / f"test_{variant}_s{s}.csv", t)
            l1 = level1_table(u, variant)
            np.savez_compressed(d / f"level1_{variant}_s{s}.npz", **l1)
            meta["variants"][variant]["g10_platt"][str(s)] = {str(r["fold"]): r.get("g10_platt") for r in u["recs"]}
            meta["variants"][variant]["tau_conds_recorded"][str(s)] = {str(r["fold"]): r.get("tau_conds") for r in u["recs"]}
    n = len(photos)
    ph = {"pos": np.arange(n), "group": np.array([p["group"] for p in photos]), "gen": np.array([p["gen"] for p in photos]),
          "eA": np.asarray(prop["eA"], float), "eF": np.asarray(prop["eF"], float)}
    for j, m in enumerate(SC.MEAS_NAMES):
        ph[f"A|{m}"] = np.asarray(meas["A"], float)[:, j]; ph[f"F|{m}"] = np.asarray(meas["F"], float)[:, j]
    np.savez_compressed(d / "photos.npz", **ph); _csv(d / "photos.csv", ph)
    meta["files"] = {p.name: _sha(p) for p in sorted(d.iterdir()) if p.name != "meta.json"}
    (d / "meta.json").write_text(json.dumps(meta, indent=1, sort_keys=True, default=str), encoding="utf-8")
    return meta


def model_json(obj):
    """JSON coefficient dump that does not depend on pickle compatibility (design v5 §8): scikit-learn Pipeline (StandardScaler +
    LogisticRegression), bare estimators, the test stub, and nested dicts / lists of these."""
    if hasattr(obj, "coef_dump"):
        return obj.coef_dump()
    if hasattr(obj, "steps"):
        return {"pipeline": [[name, model_json(step)] for name, step in obj.steps]}
    out = {"class": type(obj).__name__}
    for a in ("mean_", "scale_", "var_", "coef_", "intercept_", "classes_", "n_iter_", "C"):
        if hasattr(obj, a):
            v = getattr(obj, a)
            out[a] = np.asarray(v).tolist() if not isinstance(v, (int, float, str)) else v
    if isinstance(obj, dict):
        return {str(k): model_json(v) for k, v in obj.items() if k not in ("oof",)}
    if isinstance(obj, (list, tuple)):
        return [model_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if hasattr(obj, "__dict__") and out == {"class": type(obj).__name__}:
        return {"class": type(obj).__name__, **{k: model_json(v) for k, v in vars(obj).items() if not k.startswith("_")}}
    return out
