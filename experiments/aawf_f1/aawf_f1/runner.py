"""AAWF-F1 stages. Everything is written under `out` (synced to Drive phase2_store/aawf_fusion_p1/ by the notebook).

  config.json / config.sha256              pre-registered settings, criteria, hypotheses and verdict rules (written first)
  r3d9_check.json                          verification of the frozen R3-D9 inputs (read-only)
  features/<set>/<cond>__s<seed>.npz        CLIP / DINOv2 features (float16), both views, per condition (resumable)
  features/<set>/<cond>__meas.npz           17 label-free condition measurements of the received image
  S/pred_s<seed>.npz, S/zout_s<seed>.npz    nested out-of-fold predictions on the 119 training photos
  models/level1_final_s<seed>.pkl          final level-1 (fitted on S only) used for C, X, E
  S_results.json, verdict.json             metrics, criteria A1-A8, PI1-PI3, Holm, verdict (S only)
  freeze.json / freeze.sha256              WRITE-ONCE lock, written before any validation, FLUX or TGIF data are loaded
  C_results.json, X_results.json, E_results.json   exploratory second look / exploratory
  f1_report.json, AAWF_F1_REPORT.md
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import time

import numpy as np

from aawf_f1 import core as F, fusion as FU, evaluate as EV
from aawf_r3d8 import mitigation as M8
from aawf_r3d9 import core as K9, runner as RN9

R3D9_FREEZE_SHA = "042d144c066e8c47d25736d2e1cc33436e6664f2972113deb131d21eaf17a714"
R3D9_CONFIG_SHA = "26953091486619de8440e72939d70313b8b2d266fd05ee9ac3a19a52c299f1d1"


def _w(path, obj):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True, default=_default)
    os.replace(path + ".tmp", path)


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def _sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def write_config(out):
    p = os.path.join(out, "config.json")
    txt = F.config_json()
    if os.path.exists(p) and open(p).read() != txt:
        raise RuntimeError("a DIFFERENT config.json is already stored for AAWF-F1: refusing to continue")
    os.makedirs(out, exist_ok=True)
    if not os.path.exists(p):
        open(p, "w").write(txt)
    open(os.path.join(out, "config.sha256"), "w").write(F.config_sha256())
    return F.config_sha256()


# ------------------------------------------------------------------------------------------------ frozen R3-D9 inputs
def verify_r3d9(r3d9_dir, out=None):
    fz = RN9.require_freeze(r3d9_dir)
    assert _sha(os.path.join(r3d9_dir, "freeze.json")) == R3D9_FREEZE_SHA, "R3-D9 freeze.json is not the reviewed freeze 042d144c..."
    assert fz["config_sha256"] == R3D9_CONFIG_SHA, "R3-D9 config differs"
    rec = {"freeze_sha256": R3D9_FREEZE_SHA, "config_sha256": fz["config_sha256"], "models_verified": len(fz["frozen"]),
           "recipes": {f"{d}|{s}": {k: fz["frozen"][f"{c}|{b}|{s}"][k] for k in ("view", "C", "tau")}
                       for d, (c, b) in F.DETECTORS.items() for s in F.SEEDS}}
    if out:
        _w(os.path.join(out, "r3d9_check.json"), rec)
    return fz, rec


def frozen_models(r3d9_dir, fz, s):
    mods, rec = {}, {}
    for d, (c, b) in F.DETECTORS.items():
        mods[d] = RN9.load_model(os.path.join(r3d9_dir, "models", f"{c}__{b}__s{s}.npz"))
        rec[d] = {"view": fz["frozen"][f"{c}|{b}|{s}"]["view"], "C": fz["frozen"][f"{c}|{b}|{s}"]["C"]}
    return mods, rec


# ------------------------------------------------------------------------------------------------ features
def types_for(set_name, cond):
    if set_name == "S" and cond in F.K_TRAIN:
        return ["A", "F", "A1", "V"]
    return ["A", "F"]


def conds_for(set_name):
    return ["clean"] if set_name == "E" else F.K_TRAIN + F.K_UNK


def compute_features(out, set_name, photos, raw, models, seeds=None, conds=None, image_loader=None, log=print):
    """Streams one condition at a time (memory bounded): degrade -> measurements -> 3 seeds x 2 views -> CLIP + DINOv2."""
    seeds = seeds or F.SEEDS
    conds = conds or conds_for(set_name)
    d = os.path.join(out, "features", set_name); os.makedirs(d, exist_ok=True)
    todo = [c for c in conds if not (os.path.exists(os.path.join(d, f"{c}__meas.npz"))
                                     and all(os.path.exists(os.path.join(d, f"{c}__s{s}.npz")) for s in seeds))]
    if not todo:
        return
    need = sorted({t for c in conds for t in types_for(set_name, c)})
    base = [(image_loader or (lambda p, r: K9.images_of(p, r, types=tuple(need))))(p, raw) for p in photos]
    for c in todo:
        t0 = time.time()
        types = types_for(set_name, c)
        deg = {t: [F.degrade(b[t], c, p["group"]) for b, p in zip(base, photos)] for t in types}
        np.savez_compressed(os.path.join(d, f"{c}__meas.npz") + ".tmp.npz", **{t: np.array([F.measure(x) for x in deg[t]], np.float32) for t in types})
        os.replace(os.path.join(d, f"{c}__meas.npz") + ".tmp.npz", os.path.join(d, f"{c}__meas.npz"))
        for s in seeds:
            fp = os.path.join(d, f"{c}__s{s}.npz")
            if os.path.exists(fp):
                continue
            arrays = {}
            for v in F.VIEWS:
                for t in types:
                    vimgs = [K9.view(x, v, p["group"], s) for x, p in zip(deg[t], photos)]
                    for b, a in K9.embed(models, vimgs, v).items():
                        arrays[f"{b}|{v}|{t}"] = a.astype(np.float16)
            np.savez_compressed(fp + ".tmp.npz", **arrays); os.replace(fp + ".tmp.npz", fp)
        del deg
        log(f"[features] {set_name} {c}: {len(photos)} photos x {len(types)} types x {len(seeds)} seeds ({round(time.time() - t0, 1)} s)")


def load_features(out, set_name, s, conds=None):
    conds = conds or conds_for(set_name)
    FEAT, MEAS = {}, {}
    for c in conds:
        z = np.load(os.path.join(out, "features", set_name, f"{c}__s{s}.npz"))
        for k in z.files:
            b, v, t = k.split("|")
            FEAT.setdefault(c, {}).setdefault(v, {}).setdefault(b, {})[t] = z[k].astype(np.float64)
        m = np.load(os.path.join(out, "features", set_name, f"{c}__meas.npz"))
        MEAS[c] = {t: m[t].astype(np.float64) for t in m.files}
    return FEAT, MEAS


# ------------------------------------------------------------------------------------------------ S: nested, criteria, freeze
def _save_flat(path, flat):
    arr = {"pos": flat["rows"]["pos"], "cond": flat["rows"]["cond"], "type": flat["rows"]["type"], "y": flat["rows"]["y"],
           "part": flat["part"], "fold": flat["fold"]}
    arr.update({f"pred|{m}": v for m, v in flat["pred"].items()})
    arr.update({f"dec|{m}": v for m, v in flat["dec"].items()})
    arr.update({f"aux|{k}": v for k, v in flat["aux"].items()})
    np.savez_compressed(path + ".tmp.npz", **arr); os.replace(path + ".tmp.npz", path)


def _load_flat(path):
    z = np.load(path, allow_pickle=False)
    flat = {"rows": {k: z[k] for k in ("pos", "cond", "type", "y")}, "part": z["part"], "fold": z["fold"], "pred": {}, "dec": {}, "aux": {}}
    for k in z.files:
        if "|" in k:
            a, b = k.split("|", 1)
            flat[a][b] = z[k]
    return flat


def leakage_checks(groups):
    """Runtime assertions on the fold structure (the full canary test runs in tests_f1)."""
    n = len(groups); checks = 0
    outer = F.folds(groups, 5, "outer")
    assert sorted(np.concatenate([te for _, te in outer]).tolist()) == list(range(n))
    for o, (tr, te) in enumerate(outer):
        assert not set(tr) & set(te); checks += 1
        for j, (a, b) in enumerate(F.folds([groups[i] for i in tr], 4, f"inner|{o}")):
            assert not set(tr[a]) & set(te) and not set(tr[b]) & set(te); checks += 1
    return {"outer_folds": len(outer), "assertions_passed": checks, "unit": "photo (all images, conditions and views of a photo share its fold)"}


def selection(out, S_photos, r3d9_fz, seeds=None, log=print):
    """Every learned component, criterion and the verdict on S only; then the write-once freeze."""
    seeds = seeds or F.SEEDS
    K9.guard(S_photos, "training", K9.TRAIN_GENS)
    if os.path.exists(os.path.join(out, "freeze.json")):          # resume: a verified freeze is never recomputed
        fz = require_freeze(out)
        return fz, json.load(open(os.path.join(out, "S_results.json")))
    groups = [p["group"] for p in S_photos]; n = len(groups)
    R = {"n_photos": n, "by_generator": {g: sum(p["gen"] == g for p in S_photos) for g in K9.TRAIN_GENS}, "leakage": leakage_checks(groups),
         "seeds": {}, "estimator": {}, "folds": {}, "recipe_agreement_with_frozen_r3d9": {}}
    os.makedirs(os.path.join(out, "S"), exist_ok=True); os.makedirs(os.path.join(out, "models"), exist_ok=True)
    seed_crit = {}
    for s in seeds:
        pp = os.path.join(out, "S", f"pred_s{s}.npz"); zp = os.path.join(out, "S", f"zout_s{s}.npz"); lp = os.path.join(out, "models", f"level1_final_s{s}.pkl")
        recp = os.path.join(out, "S", f"folds_s{s}.json")
        FEAT, MEAS = load_features(out, "S", s)
        if not (os.path.exists(pp) and os.path.exists(zp) and os.path.exists(lp) and os.path.exists(recp)):
            t0 = time.time()
            flat, records, Z_out = FU.run_seed(FEAT, MEAS, groups, log=log)
            _save_flat(pp, flat)
            np.savez_compressed(zp + ".tmp.npz", **{f"{d}|{c}|{t}": v for d in Z_out for (c, t), v in Z_out[d].items()}); os.replace(zp + ".tmp.npz", zp)
            L1 = FU.fit_final(Z_out, MEAS, groups)
            with open(lp + ".tmp", "wb") as f:
                pickle.dump(L1, f, protocol=4)
            os.replace(lp + ".tmp", lp)
            _w(recp, records)
            log(f"[S] seed {s}: nested procedure done ({round((time.time() - t0) / 60, 1)} min)")
        flat = _load_flat(pp); records = json.load(open(recp))
        res, (pos, cond, y, P, D, aux, W) = EV.evaluate_table(flat, n, F.K_TRAIN, F.K_UNK)
        af = flat["part"] == "AF"
        est = EV.estimator_report(pos, cond, y, P, aux, flat["fold"][af], F.K_TRAIN)
        seed_crit[s] = EV.seed_criteria(res, est)
        sec, _ = EV.evaluate_table({**flat, "part": np.where(flat["part"] == "AV", "AF", "XX")}, n, F.K_TRAIN, [], B=200,
                                   methods=["M1", "M2", "M3", "M4", "M5", "M6", "M6r", "M7", "M8", "BEST"])
        R["seeds"][s] = {"metrics": EV.strip(res), "criteria": seed_crit[s], "aligned_proxy_A1_vs_V_secondary": {m: v.get("K_train", {}).get("auc") for m, v in sec["methods"].items()}}
        R["estimator"][s] = est
        R["folds"][s] = records
        fr = {d: (r["view"], r["C"]) for d, r in json.load(open(os.path.join(out, "r3d9_check.json")))["recipes"].items()} if os.path.exists(os.path.join(out, "r3d9_check.json")) else {}
        agree = [records[o]["recipes_outer"][d]["view"] == fr.get(f"{d}|{s}", (None,))[0] and records[o]["recipes_outer"][d]["C"] == fr.get(f"{d}|{s}", (None, None))[1]
                 for o in range(len(records)) for d in FU.DETS]
        R["recipe_agreement_with_frozen_r3d9"][s] = {"agree": int(sum(agree)), "of": len(agree)}
        log(f"[S] seed {s}: AUC M5 {res['methods']['M5']['K_train']['auc']} M6 {res['methods']['M6']['K_train']['auc']} BEST {res['methods']['BEST']['K_train']['auc']} "
            f"| wFPR M5 {res['methods']['M5']['K_train']['wfpr']} M6 {res['methods']['M6']['K_train']['wfpr']} BEST {res['methods']['BEST']['K_train']['wfpr']}")
    V = EV.combine(seed_crit)
    R["combined"] = V
    _w(os.path.join(out, "S_results.json"), R)
    _w(os.path.join(out, "verdict.json"), V)
    files = sorted(f for f in os.listdir(os.path.join(out, "S")))
    freeze = {"config_sha256": F.config_sha256(), "r3d9_freeze_sha256": R3D9_FREEZE_SHA, "seeds": seeds,
              "S_results_sha256": _sha(os.path.join(out, "S_results.json")), "verdict_sha256": _sha(os.path.join(out, "verdict.json")),
              "S_files": {f: _sha(os.path.join(out, "S", f)) for f in files},
              "final_level1": {s: _sha(os.path.join(out, "models", f"level1_final_s{s}.pkl")) for s in seeds},
              "verdict": V["verdict"],
              "note": "written BEFORE any validation, FLUX or TGIF data were loaded; never retuned afterwards",
              "locked_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())}
    h = M8.write_lock(os.path.join(out, "freeze.json"), freeze)
    sp = os.path.join(out, "freeze.sha256")
    if not os.path.exists(sp):
        open(sp, "w").write(h)
    return require_freeze(out), R


def require_freeze(out):
    fz = M8.require_lock(os.path.join(out, "freeze.json"), os.path.join(out, "freeze.sha256"))
    assert fz["config_sha256"] == F.config_sha256(), "AAWF-F1 config changed after the freeze"
    assert _sha(os.path.join(out, "S_results.json")) == fz["S_results_sha256"], "S_results.json changed after the freeze"
    assert _sha(os.path.join(out, "verdict.json")) == fz["verdict_sha256"], "verdict.json changed after the freeze"
    for f, h in fz["S_files"].items():
        assert _sha(os.path.join(out, "S", f)) == h, f"frozen S file changed: {f}"
    for s, h in fz["final_level1"].items():
        assert _sha(os.path.join(out, "models", f"level1_final_s{s}.pkl")) == h, f"frozen level-1 model changed: seed {s}"
    return fz


# ------------------------------------------------------------------------------------------------ after the freeze
def _flat_from(T, out_, aux, dec):
    return {"rows": {k: T[k] for k in ("pos", "cond", "type", "y")}, "part": np.full(len(T["y"]), "AF"), "fold": np.zeros(len(T["y"]), int),
            "pred": out_, "dec": {f"{m}|{k}": v for m, dd in dec.items() for k, v in dd.items()}, "aux": aux}


def evaluate_set(out, set_name, photos, r3d9_dir, r3d9_fz, label, log=print, models_fn=None):
    """Frozen R3-D9 level-0 + frozen F1 level-1 on C or X (after the freeze). Exploratory; never changes the verdict."""
    fz = require_freeze(out)
    if set_name == "C":
        K9.guard(photos, "validation", K9.TRAIN_GENS)
    else:
        assert all(p["gen"] == K9.HELDOUT for p in photos)
    n = len(photos); R = {"label": label, "n_photos": n, "seeds": {}}
    Sres = json.load(open(os.path.join(out, "S_results.json")))
    for s in fz["seeds"]:
        FEAT, MEAS = load_features(out, set_name, s)
        mods, rec = (models_fn or (lambda s_: frozen_models(r3d9_dir, r3d9_fz, s_)))(s)
        Z = FU.frozen_raw(mods, FEAT, rec)
        L1 = pickle.load(open(os.path.join(out, "models", f"level1_final_s{s}.pkl"), "rb"))
        T, o, aux, dec = FU.predict_set(L1, Z, MEAS, n, F.K_TRAIN + F.K_UNK)
        res, _ = EV.evaluate_table(_flat_from(T, o, aux, dec), n, F.K_TRAIN, F.K_UNK)
        r = EV.strip(res)
        Sm = Sres["seeds"][str(s)]["metrics"]["methods"]
        d = lambda M, a, b, k: (M[a]["K_train"][k] - M[b]["K_train"][k])
        r["direction_vs_S"] = {"HF1_auc_M6_minus_M5": {"S": R4(d(Sm, "M6", "M5", "auc")), label: R4(d(r["methods"], "M6", "M5", "auc"))},
                               "HF2_wfpr_M5_minus_M6": {"S": R4(d(Sm, "M5", "M6", "wfpr")), label: R4(d(r["methods"], "M5", "M6", "wfpr"))},
                               "HF3_auc_M6_minus_BEST": {"S": R4(d(Sm, "M6", "BEST", "auc")), label: R4(d(r["methods"], "M6", "BEST", "auc"))}}
        for k, v in r["direction_vs_S"].items():
            v["same_direction"] = bool(np.sign(v["S"] or 0) == np.sign(v[label] or 0))
        R["seeds"][s] = r
        log(f"[{set_name}] seed {s}: AUC M5 {r['methods']['M5']['K_train']['auc']} M6 {r['methods']['M6']['K_train']['auc']} | "
            f"wFPR M5 {r['methods']['M5']['K_train']['wfpr']} M6 {r['methods']['M6']['K_train']['wfpr']} ({label})")
    _w(os.path.join(out, f"{set_name}_results.json"), R)
    return R


R4 = EV.R4


def evaluate_E(out, E_photos, r3d9_dir, r3d9_fz, log=print, models_fn=None):
    """TGIF sd2 global-score illustration (clean). NO partial-edit detection claim."""
    fz = require_freeze(out)
    n = len(E_photos); var = np.array([p["variant"] for p in E_photos])
    R = {"label": "EXPLORATORY illustration: global fused scores on TGIF sd2 (no partial AI-edit detection claim)", "n_photos": n,
         "by_variant": {v: int(np.sum(var == v)) for v in sorted(set(var))}, "seeds": {}}
    for s in fz["seeds"]:
        FEAT, MEAS = load_features(out, "E", s)
        mods, rec = (models_fn or (lambda s_: frozen_models(r3d9_dir, r3d9_fz, s_)))(s)
        L1 = pickle.load(open(os.path.join(out, "models", f"level1_final_s{s}.pkl"), "rb"))
        T, o, aux, dec = FU.predict_set(L1, FU.frozen_raw(mods, FEAT, rec), MEAS, n, ["clean"])
        r = {}
        for v in sorted(set(var)):
            m = var[T["pos"]] == v
            r[v] = {meth: {"auc": R4(K9.auc_pairs(o[meth][m & (T["y"] == 0)], o[meth][m & (T["y"] == 1)])),
                           "tpr_at_tau": R4(np.mean(dec[meth]["op1"][m & (T["y"] == 1)])), "fpr_at_tau": R4(np.mean(dec[meth]["op1"][m & (T["y"] == 0)]))}
                    for meth in FU.EVAL_METHODS}
        R["seeds"][s] = r
    _w(os.path.join(out, "E_results.json"), R)
    return R


# ------------------------------------------------------------------------------------------------ report
def report(out, extra=None):
    fz = require_freeze(out)
    S = json.load(open(os.path.join(out, "S_results.json"))); V = json.load(open(os.path.join(out, "verdict.json")))
    L = lambda f: json.load(open(os.path.join(out, f))) if os.path.exists(os.path.join(out, f)) else None
    rep = {"config_sha256": F.config_sha256(), "status": F.CONFIG["status"], "freeze": fz, "verdict": V, "S": S,
           "C": L("C_results.json"), "X": L("X_results.json"), "E": L("E_results.json"), "E_failed": L("E_failed.json"), **(extra or {})}
    _w(os.path.join(out, "f1_report.json"), rep)
    open(os.path.join(out, "AAWF_F1_REPORT.md"), "w", encoding="utf-8").write(markdown(rep))
    return rep


def markdown(rep):
    V, S = rep["verdict"], rep["S"]
    L = ["# AAWF-F1 adaptive fusion pilot: results (EXPLORATORY PILOT, global detection only)", "",
         f"config sha256 `{rep['config_sha256']}` | freeze verdict sha `{rep['freeze']['verdict_sha256']}`", "",
         f"**VERDICT (S, nested out-of-fold): {V['verdict']}** | failed: {V['failed']}", ""]
    L += [f"- {n}" for n in V["notes"]]
    L += ["", f"Primary improvements: {V['primary_improvements']} | core pass: {V['core_pass']}", "",
          f"Holm: {V['hypotheses']['holm']}", "", "## S (119 photos, nested out-of-fold; OP1 = 5 % pooled authentic FPR from training data)", "",
          "| seed | method | AUC K_train [CI] | wFPR [CI] | TPR | max FPR increase | worst AUC | AUC K_unk | wFPR K_unk | ECE | decision cov. | sel. acc. |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s, sr in S["seeds"].items():
        for m, r in sr["metrics"]["methods"].items():
            k, u = r["K_train"], r.get("K_unk", {})
            un = k["uncertainty"]
            L.append(f"| {s} | {m} | {k['auc']} {k['auc_ci95']} | {k['wfpr']} {k['wfpr_ci95']} | {k['tpr']} | {k['max_fpr_increase']} | {k['worst_auc']} | "
                     f"{u.get('auc')} | {u.get('wfpr')} | {k['ece']} | {un['decision_coverage']['rate']} | {un['selective_accuracy']['rate']} |")
    L += ["", "## Criteria by seed", ""]
    for s, sr in S["seeds"].items():
        L.append(f"- seed {s}: " + ", ".join(f"{k}={v['pass']}" for k, v in sr["criteria"].items() if isinstance(v, dict) and "pass" in v))
        L.append(f"  - A2 parts: {sr['criteria']['A2_parts']}")
    for name in ("C", "X"):
        R = rep.get(name)
        if R:
            L += ["", f"## {name}: {R['label']}", ""]
            for s, r in R["seeds"].items():
                L.append(f"- seed {s}: " + "; ".join(f"{m} AUC {r['methods'][m]['K_train']['auc']} wFPR {r['methods'][m]['K_train']['wfpr']}"
                                                   for m in ("BEST", "M5", "M6") if m in r["methods"]) + f" | direction vs S: {r['direction_vs_S']}")
    if rep.get("E"):
        L += ["", f"## TGIF: {rep['E']['label']}", "", str({s: {v: {m: x['auc'] for m, x in r[v].items() if m in ('M5', 'M6')} for v in r} for s, r in rep['E']['seeds'].items()})]
    return "\n".join(L) + "\n"
