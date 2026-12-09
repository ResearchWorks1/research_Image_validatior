"""AAWF-F2 stages (writes only under `out`, synced to Drive phase2_store/aawf_fusion_p2/).

  config.json / config.sha256                   pre-registered criteria, hypotheses, verdict rules
  features_op/<set>/<cond>__measop.npz          E4 operator measurements M(blur(x, 0.6)) (computed in memory from existing images)
  S/flat_s<seed>.npz, S/recs_s<seed>.json, S/zout_s<seed>.npz, S/stage0_s<seed>.json   nested results per seed (resumable)
  models/final_s<seed>.pkl                      final level-1 fitted on S only (for C, X, E)
  S_results.json, verdict.json                  metrics, criteria, Holm, attribution, Pareto, verdict (S only)
  freeze.json / freeze.sha256                   WRITE-ONCE lock before C, X, E
  C_results.json, X_results.json, E_results.json (or E_failed.json)   exploratory second looks
  f2_report.json, AAWF_F2_REPORT.md
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import time

import cv2
import numpy as np

from aawf_f1 import core as F1, fusion as FU, runner as RN1
from aawf_f2 import core as C, pipeline as PL, evaluate as EV
from aawf_r3d8 import mitigation as M8
from aawf_r3d9 import core as K9

_w, _sha = RN1._w, RN1._sha


class StageZeroError(AssertionError):
    pass


def write_config(out):
    p = os.path.join(out, "config.json"); txt = C.config_json()
    if os.path.exists(p) and open(p).read() != txt:
        raise RuntimeError("a DIFFERENT config.json is already stored for AAWF-F2: refusing to continue")
    os.makedirs(out, exist_ok=True)
    if not os.path.exists(p):
        open(p, "w").write(txt)
    open(os.path.join(out, "config.sha256"), "w").write(C.config_sha256())
    return C.config_sha256()


# ------------------------------------------------------------------------------------------------ E4 operator measurements
def compute_measop(out, set_name, photos, raw, conds=None, image_loader=None, log=print):
    """M(blur(degrade(x), 0.6)) for image types A and F; identical processing for both classes; nothing is written as an image."""
    conds = conds or RN1.conds_for(set_name)
    d = os.path.join(out, "features_op", set_name); os.makedirs(d, exist_ok=True)
    todo = [c for c in conds if not os.path.exists(os.path.join(d, f"{c}__measop.npz"))]
    if not todo:
        return
    base = [(image_loader or (lambda p, r: K9.images_of(p, r, types=("A", "F"))))(p, raw) for p in photos]
    for c in todo:
        t0 = time.time(); arr = {}
        for t in ("A", "F"):
            arr[t] = np.array([F1.measure(cv2.GaussianBlur(F1.degrade(b[t], c, p["group"]), (0, 0), C.OP_SIGMA)) for b, p in zip(base, photos)], np.float32)
        fp = os.path.join(d, f"{c}__measop.npz")
        np.savez_compressed(fp + ".tmp.npz", **arr); os.replace(fp + ".tmp.npz", fp)
        log(f"[E4] {set_name} {c}: {len(photos)} photos ({round(time.time() - t0, 1)} s)")


def load_measop(out, set_name, conds=None):
    conds = conds or RN1.conds_for(set_name)
    R = {}
    for c in conds:
        z = np.load(os.path.join(out, "features_op", set_name, f"{c}__measop.npz"))
        R[c] = {t: z[t].astype(np.float64) for t in z.files}
    return R


def load_inputs(f1dir, out, set_name, s):
    FEAT, MEAS = RN1.load_features(f1dir, set_name, s)
    for c in FEAT:                                   # F2 uses image types A and F only
        for v in FEAT[c]:
            for b in FEAT[c][v]:
                FEAT[c][v][b] = {t: x for t, x in FEAT[c][v][b].items() if t in ("A", "F")} if set_name != "S" or c not in C.K_TRAIN else FEAT[c][v][b]
    return FEAT, MEAS, load_measop(out, set_name)


# ------------------------------------------------------------------------------------------------ persistence of per-seed results
def save_flat(path, flat):
    arr = {k: flat[k] for k in ("pos", "cond", "y", "cell_true", "cells", "fold", "post", "z")}
    arr.update({f"scores|{m}": v for m, v in flat["scores"].items()})
    arr.update({f"dec|{a}": v for a, v in flat["dec"].items()})
    arr.update({f"unc|{m}|{k}": v for m, d in flat["unc"].items() for k, v in d.items()})
    np.savez_compressed(path + ".tmp.npz", **arr); os.replace(path + ".tmp.npz", path)


def load_flat(path):
    z = np.load(path, allow_pickle=False)
    flat = {k: z[k] for k in ("pos", "cond", "y", "cell_true", "cells", "fold", "post", "z")}
    flat["scores"], flat["dec"], flat["unc"] = {}, {}, {}
    for k in z.files:
        if k.startswith("scores|"):
            flat["scores"][k[7:]] = z[k]
        elif k.startswith("dec|"):
            flat["dec"][k[4:]] = z[k]
        elif k.startswith("unc|"):
            _, m, kk = k.split("|", 2); flat["unc"].setdefault(m, {})[kk] = z[k]
    return flat


def stage0(rows, Z_out, f1dir, s, tol=1e-6):
    """Exact reproduction of AAWF-F1: outer level-0 raw scores (zout) and the F1 reference fused scores (M4, M5, M6)."""
    z = np.load(os.path.join(f1dir, "S", f"zout_s{s}.npz"))
    dz = 0.0
    for k in z.files:
        d, c, t = k.split("|")
        if (c, t) in Z_out[d]:
            dz = max(dz, float(np.nanmax(np.abs(Z_out[d][(c, t)] - z[k]))))
    p = np.load(os.path.join(f1dir, "S", f"pred_s{s}.npz")); af = p["part"] == "AF"
    flat_pos = np.concatenate([r["pos"] for r in rows]); flat_cond = np.concatenate([r["cond"] for r in rows])
    assert np.array_equal(flat_pos, p["pos"][af]) and np.array_equal(flat_cond, p["cond"][af]), "row order differs from F1"
    dm = {m: float(np.max(np.abs(np.concatenate([r["scores"][f"F1{m}"] for r in rows]) - p[f"pred|{m}"][af]))) for m in ("M4", "M5", "M6")}
    rec = {"seed": s, "max_abs_diff_level0_zout": dz, "max_abs_diff_F1_fused": dm, "tolerance": tol,
           "ok": bool(dz <= tol and all(v <= tol for v in dm.values()))}
    if not rec["ok"]:
        raise StageZeroError(f"STOP: AAWF-F1 not reproduced exactly (seed {s}): {rec} - send me this output")
    return rec


def selection(out, f1dir, S_photos, seeds=None, log=print, B=C.B):
    seeds = seeds or C.SEEDS
    K9.guard(S_photos, "training", K9.TRAIN_GENS)
    if os.path.exists(os.path.join(out, "freeze.json")):
        return require_freeze(out), json.load(open(os.path.join(out, "S_results.json")))
    groups = [p["group"] for p in S_photos]; n = len(groups)
    sd = os.path.join(out, "S"); md = os.path.join(out, "models"); os.makedirs(sd, exist_ok=True); os.makedirs(md, exist_ok=True)
    R = {"n_photos": n, "seeds": {}, "stage0": {}, "folds": {}, "pareto": None}
    res, ok_all = {}, True
    for s in seeds:
        fp, rp, zp, s0p, mp = (os.path.join(sd, f"flat_s{s}.npz"), os.path.join(sd, f"recs_s{s}.json"), os.path.join(sd, f"zout_s{s}.npz"),
                              os.path.join(sd, f"stage0_s{s}.json"), os.path.join(md, f"final_s{s}.pkl"))
        if not all(os.path.exists(p) for p in (fp, rp, zp, s0p, mp)):
            t0 = time.time()
            FEAT, MEAS, MEASOP = load_inputs(f1dir, out, "S", s)
            rows, recs, Z_out = PL.run_seed(FEAT, MEAS, MEASOP, groups, log=log)
            s0 = stage0(rows, Z_out, f1dir, s)
            save_flat(fp, PL.flatten(rows)); _w(rp, recs); _w(s0p, s0)
            np.savez_compressed(zp + ".tmp.npz", **{f"{d}|{c}|{t}": v for d in Z_out for (c, t), v in Z_out[d].items()}); os.replace(zp + ".tmp.npz", zp)
            Lf, _ = PL.fit_final(Z_out, MEAS, MEASOP, groups)
            Lf = {k: v for k, v in Lf.items() if k not in ("oof",)}
            with open(mp + ".tmp", "wb") as f:
                pickle.dump(Lf, f, protocol=4)
            os.replace(mp + ".tmp", mp)
            log(f"[S] seed {s}: nested F2 done ({round((time.time() - t0) / 60, 1)} min); stage 0 {s0}")
        flat = load_flat(fp); recs = json.load(open(rp)); s0 = json.load(open(s0p))
        ok = all(r["adaptive_ok"] for r in recs); ok_all = ok_all and ok
        res[s] = EV.seed_eval(flat, n, ok, B=B)
        R["seeds"][s] = res[s]; R["stage0"][s] = s0; R["folds"][s] = recs
        mm = res[s]["metrics"]
        log(f"[S] seed {s}: RF TPR {mm['RF|ROB10']['K_train']['tpr']} wFPR {mm['RF|ROB10']['K_train']['wfpr']} | RA TPR {mm['RA|ROB10']['K_train']['tpr']} "
            f"wFPR {mm['RA|ROB10']['K_train']['wfpr']} | RT wFPR {mm['F1M5|ROB10']['K_train']['wfpr']} | F1-M5 OP1 wFPR {mm['F1M5|OP1']['K_train']['wfpr']}")
    R["pareto"] = EV.pareto(res)
    V = EV.combine(res, ok_all); R["combined"] = V
    _w(os.path.join(out, "S_results.json"), R); _w(os.path.join(out, "verdict.json"), V)
    freeze = {"config_sha256": C.config_sha256(), "seeds": seeds, "S_results_sha256": _sha(os.path.join(out, "S_results.json")),
              "verdict_sha256": _sha(os.path.join(out, "verdict.json")), "verdict": V["verdict"],
              "S_files": {f: _sha(os.path.join(sd, f)) for f in sorted(os.listdir(sd))},
              "final_models": {f: _sha(os.path.join(md, f)) for f in sorted(os.listdir(md))},
              "note": "written BEFORE any validation, FLUX or TGIF data were loaded; never retuned afterwards",
              "locked_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())}
    h = M8.write_lock(os.path.join(out, "freeze.json"), freeze)
    sp = os.path.join(out, "freeze.sha256")
    if not os.path.exists(sp):
        open(sp, "w").write(h)
    return require_freeze(out), R


def require_freeze(out):
    fz = M8.require_lock(os.path.join(out, "freeze.json"), os.path.join(out, "freeze.sha256"))
    assert fz["config_sha256"] == C.config_sha256(), "AAWF-F2 config changed after the freeze"
    assert _sha(os.path.join(out, "S_results.json")) == fz["S_results_sha256"], "S_results.json changed after the freeze"
    assert _sha(os.path.join(out, "verdict.json")) == fz["verdict_sha256"], "verdict.json changed after the freeze"
    for f, h in fz["S_files"].items():
        assert _sha(os.path.join(out, "S", f)) == h, f"frozen S file changed: {f}"
    for f, h in fz["final_models"].items():
        assert _sha(os.path.join(out, "models", f)) == h, f"frozen final model changed: {f}"
    return fz


# ------------------------------------------------------------------------------------------------ exploratory second looks
SECOND_ARMS = ["R1|ROB10", "R2|ROB10", "R3|ROB10", "RF|ROB10", "RA|ROB10", "DROF|ROB10", "AN|ROB10", "RF|CELL10", "RA|CELL10", "F1M5S|ROB10", "OR|ROB10"]


def evaluate_set(out, f1dir, set_name, photos, r3d9_dir, r3d9_fz, label, models_fn=None, log=print):
    fz = require_freeze(out)
    if set_name == "C":
        K9.guard(photos, "validation", K9.TRAIN_GENS)
    else:
        assert all(p["gen"] == K9.HELDOUT for p in photos)
    n = len(photos); R = {"label": label, "n_photos": n, "seeds": {}}
    for s in fz["seeds"]:
        FEAT, MEAS, MEASOP = load_inputs(f1dir, out, set_name, s)
        mods, rec = (models_fn or (lambda s_: RN1.frozen_models(r3d9_dir, r3d9_fz, s_)))(s)
        L = pickle.load(open(os.path.join(out, "models", f"final_s{s}.pkl"), "rb"))
        flat = PL.predict_set(L, FU.frozen_raw(mods, FEAT, rec), MEAS, MEASOP, n, C.K_TRAIN + C.K_UNK)
        R["seeds"][s] = {a: EV.arm_metrics(flat, a, n) for a in SECOND_ARMS}
        log(f"[{set_name}] seed {s}: " + " | ".join(f"{a} TPR {R['seeds'][s][a]['K_train']['tpr']} wFPR {R['seeds'][s][a]['K_train']['wfpr']}" for a in ("RF|ROB10", "RA|ROB10", "R2|ROB10")))
    _w(os.path.join(out, f"{set_name}_results.json"), R)
    return R


def evaluate_E(out, f1dir, E_photos, r3d9_dir, r3d9_fz, models_fn=None):
    fz = require_freeze(out)
    n = len(E_photos); var = np.array([p["variant"] for p in E_photos])
    R = {"label": "EXPLORATORY illustration: global fused scores on TGIF sd2 (no partial AI-edit detection claim)", "n_photos": n,
         "by_variant": {v: int(np.sum(var == v)) for v in sorted(set(var))}, "seeds": {}}
    for s in fz["seeds"]:
        FEAT, MEAS, MEASOP = load_inputs(f1dir, out, "E", s)
        mods, rec = (models_fn or (lambda s_: RN1.frozen_models(r3d9_dir, r3d9_fz, s_)))(s)
        L = pickle.load(open(os.path.join(out, "models", f"final_s{s}.pkl"), "rb"))
        flat = PL.predict_set(L, FU.frozen_raw(mods, FEAT, rec), MEAS, MEASOP, n, ["clean"])
        r = {}
        for v in sorted(set(var)):
            m = var[flat["pos"]] == v
            r[v] = {meth: {"auc": EV.R4(K9.auc_pairs(flat["scores"][meth][m & (flat["y"] == 0)], flat["scores"][meth][m & (flat["y"] == 1)])),
                           "tpr_rob10": EV.R4(np.mean(flat["dec"][f"{meth}|ROB10"][m & (flat["y"] == 1)])),
                           "fpr_rob10": EV.R4(np.mean(flat["dec"][f"{meth}|ROB10"][m & (flat["y"] == 0)]))} for meth in ("R1", "R2", "RF", "RA", "AN")}
        R["seeds"][s] = r
    _w(os.path.join(out, "E_results.json"), R)
    return R


# ------------------------------------------------------------------------------------------------ report
def report(out, extra=None):
    fz = require_freeze(out)
    L = lambda f: json.load(open(os.path.join(out, f))) if os.path.exists(os.path.join(out, f)) else None
    S, V = L("S_results.json"), L("verdict.json")
    rep = {"config_sha256": C.config_sha256(), "status": C.CONFIG["status"], "freeze": fz, "verdict": V, "S": S, "C": L("C_results.json"),
           "X": L("X_results.json"), "E": L("E_results.json"), "E_failed": L("E_failed.json"), **(extra or {})}
    _w(os.path.join(out, "f2_report.json"), rep)
    md = ["# AAWF-F2 robustness-constrained fusion: results (EXPLORATORY, development data)", "", f"config `{rep['config_sha256']}`", "",
          f"**VERDICT: {V['verdict']}** | failed: {V['failed']}", ""] + [f"- {x}" for x in V["notes"]]
    md += ["", f"Holm: {V['hypotheses']['holm']}", f"fixed arms sufficient: {V['fixed_sufficient_arms']} | fused arms meeting P1: {V['fused_arms_meeting_P1']}", "",
           "| seed | arm | TPR [CI] | wFPR [CI] | dmax | wAUC | minTPR | AUC | K_unk wFPR | K_unk minTPR |", "|---|---|---|---|---|---|---|---|---|---|"]
    for s, r in S["seeds"].items():
        for a in ("R2|ROB10", "F1M5|OP1", "F1M5|ROB10", "F1M5S|ROB10", "RF|ROB10", "RA|ROB10", "DROF|ROB10", "AN|ROB10", "RF|CELL10", "RA|CELL10"):
            k, u = r["metrics"][a]["K_train"], r["metrics"][a].get("K_unk", {})
            md.append(f"| {s} | {a} | {k['tpr']} {k.get('tpr_ci95')} | {k['wfpr']} {k.get('wfpr_ci95')} | {k['dmax']} | {k['wauc']} | {k['min_tpr']} | {k['auc']} | {u.get('wfpr')} | {u.get('min_tpr')} |")
        md.append(f"- seed {s} attribution: {r['attribution']}")
        md.append(f"- seed {s} estimator: {r['estimator']}")
    md += ["", f"Pareto (K_train, mean over seeds): {S['pareto']}"]
    for k in ("C", "X", "E"):
        if rep.get(k):
            md += ["", f"## {k}: {rep[k]['label']}", "", json.dumps({s: {a: (v['K_train']['tpr'], v['K_train']['wfpr']) for a, v in r.items()} if k != 'E' else r
                                                                    for s, r in rep[k]['seeds'].items()})[:3000]]
    open(os.path.join(out, "AAWF_F2_REPORT.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    return rep
