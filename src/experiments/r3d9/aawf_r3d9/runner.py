"""R3-D9 stages. Everything is written under `out` (synced to Drive phase2_store/r3d9_aligned/ by the notebook).

  config.json / config.sha256                 pre-registered settings (written first)
  stage0.json                                 reproduction checks (0.8345 and the run-3 VAE-control probe values)
  features/<set>__<view>__s<seed>.npz          cached features (resumable)
  S_results.json, models/*.npz                 selection-set results, frozen models
  freeze.json / freeze.sha256                  WRITE-ONCE lock: configurations, thresholds, model hashes (before any C/X/E data)
  C_results.json, verdict.json                validation (opened once, after the lock)
  X_results.json                              FLUX exploratory;   E_results.json  TGIF SD2 exploratory
  r3d9_report.json, R3D9_REPORT.md            report
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import time

import numpy as np

from aawf_r3d9 import core as K
from aawf_r3d8 import mitigation as M8


def _w(path, obj):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True, default=str)
    os.replace(path + ".tmp", path)


def _sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def write_config(out):
    p = os.path.join(out, "config.json")
    txt = K.config_json()
    if os.path.exists(p) and open(p).read() != txt:
        raise RuntimeError("a DIFFERENT config.json is already stored for R3-D9: refusing to continue")
    os.makedirs(out, exist_ok=True)
    if not os.path.exists(p):
        open(p, "w").write(txt)
    open(os.path.join(out, "config.sha256"), "w").write(K.config_sha256())
    return K.config_sha256()


# ------------------------------------------------------------------------------------------------ stage 0
def stage0(out, man, vae_rows, raw):
    p = os.path.join(out, "stage0.json")
    if os.path.exists(p):
        return json.load(open(p))
    from ai_detection_module.data import probe
    rep = M8.reproduce_h3(man, raw)
    Ar = {r["sample_id"]: r for r in man if r["image_class"] == "A"}
    vae = {}
    for g in K.TRAIN_GENS:
        vs = [v for v in vae_rows if v["vae_of"] == g and v["paired_with"] in Ar]
        neg = [Ar[v["paired_with"]] for v in vs]
        rows = neg + vs
        y = np.r_[np.zeros(len(neg)), np.ones(len(vs))]
        vae[g] = probe.probe_report(probe.feature_table(rows, raw, "matched", seed=0), y, [r["group_id"] for r in rows], seed=0)["probe_auc"]
    t = K.CONFIG["stage0"]
    diffs = {"h3_pooled": abs(rep["pooled"]["probe_auc"] - t["h3_pooled"]), **{f"vae_{g}": abs(vae[g] - v) for g, v in t["vae_control_matched"].items()}}
    res = {"h3_pooled": rep["pooled"]["probe_auc"], "h3_ci95": rep["pooled"]["ci95"], "vae_control_matched": vae,
           "diffs": {k: round(v, 4) for k, v in diffs.items()}, "ok": all(v <= t["tolerance"] for v in diffs.values()),
           "note": "reproducibility checks only", "versions": M8.versions()}
    _w(p, res)
    return res


# ------------------------------------------------------------------------------------------------ features
def items_for(set_name):
    if set_name == "E":                                   # TGIF: A = TGIF original, F = edited (exploratory)
        return [("A", None), ("F", None)]
    base = ["A", "A1", "V", "Vp", "F"]
    if set_name == "C":
        extra = [("A", "blur0.8"), ("A", "down0.5"), ("A", "jpeg60"), ("A", "down0.75"), ("A1", "blur0.8"), ("A1", "jpeg60"),
                 ("A1", "down0.75"), ("V", "blur0.8"), ("V", "jpeg60"), ("V", "down0.75"), ("F", "blur0.8"), ("F", "jpeg60"),
                 ("F", "down0.75"), ("F", "noise2")]
        return [(t, None) for t in base] + extra
    return [(t, None) for t in base]


def key(t, pert):
    return t if pert is None else f"{t}~{pert}"


def compute_features(out, set_name, photos, raw, models, seeds=None, log=print, image_loader=None):
    """Cache: features/<set>__<view>__s<seed>.npz with arrays '<backbone>|<item>' and 'P10|<item>', 'PR|<item>'."""
    seeds = seeds or K.SEEDS
    d = os.path.join(out, "features"); os.makedirs(d, exist_ok=True)
    todo = [(v, s) for v in K.VIEWS for s in seeds if not os.path.exists(os.path.join(d, f"{set_name}__{v}__s{s}.npz"))]
    if not todo:
        return
    items = items_for(set_name)
    imgs = []                                              # per photo: dict item-key -> full-size image
    for p in photos:
        base = (image_loader or K.images_of)(p, raw)
        imgs.append({key(t, pe): K.perturb(base[t], pe, f"{p['group']}|{t}", 0) for t, pe in items})
    for v, s in todo:
        t0 = time.time()
        arrays = {}
        for t, pe in items:
            k = key(t, pe)
            vimgs = [K.view(im[k], v, p["group"], s) for im, p in zip(imgs, photos)]
            for b, a in K.embed(models, vimgs, v).items():
                arrays[f"{b}|{k}"] = a.astype(np.float32)
            for b, a in K.probe_feats(vimgs).items():
                arrays[f"{b}|{k}"] = a.astype(np.float32)
        np.savez_compressed(os.path.join(d, f"{set_name}__{v}__s{s}.npz"), **arrays)
        log(f"[features] {set_name} {v} s{s}: {len(photos)} photos x {len(items)} items ({round(time.time() - t0, 1)} s)")


def load_features(out, set_name, v, s):
    z = np.load(os.path.join(out, "features", f"{set_name}__{v}__s{s}.npz"))
    F = {}
    for k in z.files:
        b, item = k.split("|", 1)
        F.setdefault(b, {})[item] = z[k].astype(np.float64)
    return F


def FV_of(out, set_name, backbone, s):
    return {v: load_features(out, set_name, v, s)[backbone] for v in K.VIEWS}


# ------------------------------------------------------------------------------------------------ frozen model I/O
def save_model(path, m):
    sc, lr = m.steps[0][1], m.steps[1][1]
    np.savez(path, mean=sc.mean_, scale=sc.scale_, coef=lr.coef_.ravel(), intercept=lr.intercept_)
    return _sha(path)


def load_model(path):
    z = np.load(path)
    return {k: z[k] for k in z.files}


def predict(mod, X):
    s = ((X - mod["mean"]) / mod["scale"]) @ mod["coef"] + mod["intercept"][0]
    return 1.0 / (1.0 + np.exp(-s))


# ------------------------------------------------------------------------------------------------ selection (S only) + freeze
def probe_oof_auc(Xn, Xp):
    from ai_detection_module.data import probe
    n = len(Xn)
    X = np.r_[Xn, Xp]; y = np.r_[np.zeros(n), np.ones(n)]; g = np.r_[np.arange(n), np.arange(n)]
    return round(K.M8._auc(y, probe.oof_scores(X, y, g)), 4)


def selection(out, S_photos, backbones=None, seeds=None, log=print):
    """All model and configuration selection, thresholds, LODO, JPEG-history and C1 on S only; then the write-once freeze."""
    backbones = backbones or K.BACKBONES; seeds = seeds or K.SEEDS
    K.guard(S_photos, "training", K.TRAIN_GENS)
    if os.path.exists(os.path.join(out, "freeze.json")):  # resume: a verified freeze is NEVER recomputed (timings would differ)
        fz = require_freeze(out)
        return fz, json.load(open(os.path.join(out, "S_results.json")))
    groups = [p["group"] for p in S_photos]; dec = np.array([p["decoder"] for p in S_photos]); arch = np.array([K.ARCH[d] for d in dec])
    n = len(groups); boot = K.PhotoBoot(n)
    R = {"n_photos": n, "by_decoder": {d: int(np.sum(dec == d)) for d in sorted(set(dec))}, "C1": {}, "models": {}, "lodo": {}, "jpeg_history": {}, "feat_rho": {}}
    for s in seeds:
        P = load_features(out, "S", "Vg", s)
        R["C1"][s] = {h: {"P10": probe_oof_auc(P["P10"][a], P["P10"][b]), "PR": probe_oof_auc(P["PR"][a], P["PR"][b])}
                      for h, (a, b) in {"H1": ("A1", "V"), "H0": ("A", "V"), "H2": ("A", "Vp"), "TF_A_vs_F": ("A", "F")}.items()}
    os.makedirs(os.path.join(out, "models"), exist_ok=True)
    for b in backbones:
        for s in seeds:
            FV = FV_of(out, "S", b, s)
            for c in K.CONTRASTS + ["TV_H0"]:
                t0 = time.time()
                oof, chosen = K.nested_oof(c, FV, groups)
                v, C, table = K.select_config(c, FV, np.arange(n), groups, 5)
                X, y, _ = K.training_set(c, FV[v], np.arange(n), groups)
                m = K.make_model(C).fit(X, y)
                mp = os.path.join(out, "models", f"{c}__{b}__s{s}.npz")
                tau = K.tau_from_oof(oof["A"])
                rec = {"view": v, "C": C, "select_table": table, "nested_choices": chosen, "tau": tau, "model_sha256": save_model(mp, m),
                       "oof": {"own_task_auc": round(K.own_task_auc(c, oof, np.arange(n)), 4),
                               "E-AV_H1": K.binary_metrics(oof["A1"], oof["V"], tau, boot), "E-AV_H0": K.binary_metrics(oof["A"], oof["V"], tau, boot),
                               "E-AV_H2": K.binary_metrics(oof["A"], oof["Vp"], tau, boot), "E-AF": K.binary_metrics(oof["A"], oof["F"], tau, boot),
                               "fpr_on_S_authentic_by_construction": round(float(np.mean(oof["A"] >= tau)), 4)},
                       "seconds": round(time.time() - t0, 1)}
                P = load_features(out, "S", "Vg", s)["P10"]
                rec["oof"]["rho_within_authentic"] = {f: K.spearman(oof["A"], P["A"][:, i]) for i, f in enumerate(K.probe.FEATURES) if f in ("hf_ratio", "lap_var_log", "sat_mean", "val_mean")}
                rec["oof"]["rho_within_F"] = {f: K.spearman(oof["F"], P["F"][:, i]) for i, f in enumerate(K.probe.FEATURES) if f in ("hf_ratio", "lap_var_log", "sat_mean", "val_mean")}
                np.savez(os.path.join(out, "models", f"{c}__{b}__s{s}__oof.npz"), **oof)
                R["models"][f"{c}|{b}|{s}"] = rec
                log(f"[S] {c:6s} {b} s{s}: view {v} C {C} own-task OOF AUC {rec['oof']['own_task_auc']} | E-AF {rec['oof']['E-AF']['roc_auc']} "
                    f"| E-AV(H1) {rec['oof']['E-AV_H1']['roc_auc']} | tau {round(tau, 4)} ({rec['seconds']} s)")
    prim = max(backbones, key=lambda b: np.mean([R["models"][f"TV|{b}|{s}"]["oof"]["own_task_auc"] for s in seeds]))
    R["primary_TV_backbone"] = prim
    for s in seeds:                                        # C6 inputs and the TV_H0 diagnostic (OOF, S only)
        tv, h0 = R["models"][f"TV|{prim}|{s}"]["oof"], R["models"][f"TV_H0|{prim}|{s}"]["oof"]
        R["jpeg_history"][s] = {"TV_H1": tv["E-AV_H1"]["roc_auc"], "TV_H0": tv["E-AV_H0"]["roc_auc"], "TV_H2": tv["E-AV_H2"]["roc_auc"],
                                "TVH0trained_on_H0": h0["E-AV_H0"]["roc_auc"], "TVH0trained_on_H1": h0["E-AV_H1"]["roc_auc"],
                                "TVH0trained_on_H2": h0["E-AV_H2"]["roc_auc"]}
    for c in ("TV", "TF"):                                 # LODO with the frozen (view, C) of each seed's final model
        for s in seeds:
            rec = R["models"][f"{c}|{prim}|{s}"]; F = load_features(out, "S", rec["view"], s)[prim]
            res = {}
            for name, test_mask in [(f"holdout_{d}", dec == d) for d in ("vae_sdxl", "vae_pixart", "vae_sd35")] + \
                                   [(f"holdout_arch_{a}", arch == a) for a in ("4ch", "16ch")]:
                tr, te = np.where(~test_mask)[0], np.where(test_mask)[0]
                if len(tr) == 0 or len(te) == 0:
                    res[name] = {"train_photos": len(tr), "test_photos": len(te), "E-AV_H1": None, "E-AF": None, "note": "not available (empty fold)"}
                    continue
                X, y, _ = K.training_set(c, F, tr, groups)
                m = K.make_model(rec["C"]).fit(X, y)
                res[name] = {"train_photos": len(tr), "test_photos": len(te),
                             "E-AV_H1": round(K.auc_pairs(m.predict_proba(F["A1"][te])[:, 1], m.predict_proba(F["V"][te])[:, 1]), 4),
                             "E-AF": round(K.auc_pairs(m.predict_proba(F["A"][te])[:, 1], m.predict_proba(F["F"][te])[:, 1]), 4)}
            R["lodo"][f"{c}|{s}"] = res
    R["C1_pass_by_seed"] = {s: R["C1"][s]["H1"]["P10"] <= K.GATE_REF and R["C1"][s]["H1"]["PR"] <= K.GATE_REF for s in seeds}
    R["C5_pass_by_seed"] = {s: all((R["lodo"][f"TV|{s}"][f"holdout_{d}"]["E-AV_H1"] or 0) >= 0.70 for d in ("vae_sdxl", "vae_pixart", "vae_sd35")) for s in seeds}
    R["C6_pass_by_seed"] = {s: (R["jpeg_history"][s]["TV_H0"] >= R["jpeg_history"][s]["TV_H1"] - 0.10 and
                                R["jpeg_history"][s]["TV_H2"] >= R["jpeg_history"][s]["TV_H1"] - 0.10) for s in seeds}
    _w(os.path.join(out, "S_results.json"), R)
    freeze = {"config_sha256": K.config_sha256(), "primary_TV_backbone": prim, "backbones": backbones, "seeds": seeds,
              "frozen": {k: {f: v[f] for f in ("view", "C", "tau", "model_sha256")} for k, v in R["models"].items()},
              "S_results_sha256": _sha(os.path.join(out, "S_results.json")),
              "note": "written BEFORE any validation, FLUX or TGIF data were loaded; never retuned afterwards",
              "locked_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())}
    h = M8.write_lock(os.path.join(out, "freeze.json"), freeze)
    sp = os.path.join(out, "freeze.sha256")
    if not os.path.exists(sp):
        open(sp, "w").write(h)
    return require_freeze(out), R


def require_freeze(out):
    fz = M8.require_lock(os.path.join(out, "freeze.json"), os.path.join(out, "freeze.sha256"))
    assert _sha(os.path.join(out, "S_results.json")) == fz["S_results_sha256"], "S_results.json changed after the freeze"
    for k, v in fz["frozen"].items():
        c, b, s = k.split("|")
        assert _sha(os.path.join(out, "models", f"{c}__{b}__s{s}.npz")) == v["model_sha256"], f"frozen model changed: {k}"
    return fz


# ------------------------------------------------------------------------------------------------ evaluation (after the freeze)
def _scores(out, fz, set_name, c, b, s):
    rec = fz["frozen"][f"{c}|{b}|{s}"]
    mod = load_model(os.path.join(out, "models", f"{c}__{b}__s{s}.npz"))
    F = load_features(out, set_name, rec["view"], s)[b]
    return {k: predict(mod, X) for k, X in F.items()}, rec["tau"]


def evaluate_C(out, C_photos):
    fz = require_freeze(out)
    K.guard(C_photos, "validation", K.TRAIN_GENS)
    n = len(C_photos); boot = K.PhotoBoot(n); gens = np.array([p["gen"] for p in C_photos])
    prim, seeds = fz["primary_TV_backbone"], fz["seeds"]
    R = {"n_photos": n, "by_generator": {g: int(np.sum(gens == g)) for g in K.TRAIN_GENS}, "models": {},
         "caveat": "28 validation photos cannot establish a population FPR of 5 % (resolution 1/28 = 3.6 %)"}
    for b in fz["backbones"]:
        for s in seeds:
            for c in K.CONTRASTS + ["TV_H0"]:
                sc, tau = _scores(out, fz, "C", c, b, s)
                r = {"E-AV_H1": K.binary_metrics(sc["A1"], sc["V"], tau, boot), "E-AV_H0": K.binary_metrics(sc["A"], sc["V"], tau, boot),
                     "E-AV_H2": K.binary_metrics(sc["A"], sc["Vp"], tau, boot), "E-AF": K.binary_metrics(sc["A"], sc["F"], tau, boot),
                     "E-AF_A1": K.binary_metrics(sc["A1"], sc["F"], tau, boot),
                     "per_generator": {g: {"E-AF": round(K.auc_pairs(sc["A"][gens == g], sc["F"][gens == g]), 4),
                                           "E-AV_H1": round(K.auc_pairs(sc["A1"][gens == g], sc["V"][gens == g]), 4)} for g in K.TRAIN_GENS},
                     "ST-A": {pe: {"fpr": round(float(np.mean(sc[f"A~{pe}"] >= tau)), 4), "fpr_clean": round(float(np.mean(sc["A"] >= tau)), 4),
                                   "fpr_increase": round(float(np.mean(sc[f"A~{pe}"] >= tau) - np.mean(sc["A"] >= tau)), 4),
                                   "FP": int(np.sum(sc[f"A~{pe}"] >= tau))} for pe in ("blur0.8", "down0.5")},
                     "ST-F": {"tpr_noise2": round(float(np.mean(sc["F~noise2"] >= tau)), 4), "tpr_clean": round(float(np.mean(sc["F"] >= tau)), 4)},
                     "ROB": {pe: {"E-AF": round(K.auc_pairs(sc[f"A~{pe}"], sc[f"F~{pe}"]), 4),
                                  "E-AV_H1": round(K.auc_pairs(sc[f"A1~{pe}"], sc[f"V~{pe}"]), 4)} for pe in ("blur0.8", "jpeg60", "down0.75")}}
                R["models"][f"{c}|{b}|{s}"] = r
                R.setdefault("_scores", {})[f"{c}|{b}|{s}"] = {k: v.tolist() for k, v in sc.items()}
    # paired differences vs the F2-trained baseline (same backbone, seed, photos)
    R["paired_vs_TF"] = {}
    for b in fz["backbones"]:
        for s in seeds:
            tf = {k: np.array(v) for k, v in R["_scores"][f"TF|{b}|{s}"].items()}
            for c in ("TV", "TFV", "TFVm"):
                x = {k: np.array(v) for k, v in R["_scores"][f"{c}|{b}|{s}"].items()}
                R["paired_vs_TF"][f"{c}|{b}|{s}"] = {
                    task: {"delta_auc": round(K.auc_pairs(x[n_], x[p_]) - K.auc_pairs(tf[n_], tf[p_]), 4),
                           "delta_ci95": boot.ci(boot.stat(lambda t, n_=n_, p_=p_: K.auc_pairs(x[n_][t], x[p_][t]) - K.auc_pairs(tf[n_][t], tf[p_][t])))}
                    for task, (n_, p_) in {"E-AF": ("A", "F"), "E-AV_H1": ("A1", "V")}.items()}
    # hypotheses (primary TV backbone), Holm
    P = {"H2": [], "H3": [], "H4": []}; d4 = {}
    for s in seeds:
        tv = {k: np.array(v) for k, v in R["_scores"][f"TV|{prim}|{s}"].items()}; tf = {k: np.array(v) for k, v in R["_scores"][f"TF|{prim}|{s}"].items()}
        P["H2"].append(K.p_auc_gt_half(tv["A1"], tv["V"], boot)); P["H3"].append(K.p_auc_gt_half(tv["A"], tv["F"], boot))
        p4, ci4 = K.p_fpr_increase_less(tv["A"], tv["A~blur0.8"], fz["frozen"][f"TV|{prim}|{s}"]["tau"],
                                        tf["A"], tf["A~blur0.8"], fz["frozen"][f"TF|{prim}|{s}"]["tau"], boot)
        P["H4"].append(p4); d4[s] = ci4
    R["hypotheses"] = {"p_by_seed": P, "H4_delta_ci95_by_seed": d4, "holm": M8.holm({h: max(v) for h, v in P.items()}, 0.05)}
    # criteria C2-C4 (primary TV)
    c2, c3, c4 = {}, {}, {}
    for s in seeds:
        r = R["models"][f"TV|{prim}|{s}"]; rf = R["models"][f"TF|{prim}|{s}"]
        c2[s] = r["E-AV_H1"]["roc_auc"] >= 0.75 and r["E-AV_H1"]["roc_auc_ci95"][0] > 0.55
        c3[s] = (r["E-AF"]["roc_auc"] >= 0.75 and r["E-AF"]["roc_auc_ci95"][0] > 0.60 and r["E-AF"]["tpr"] >= 0.40 and r["E-AF"]["fpr"] <= 0.10)
        c4[s] = r["ST-A"]["blur0.8"]["fpr_increase"] <= 0.10 and r["ST-A"]["blur0.8"]["fpr_increase"] <= rf["ST-A"]["blur0.8"]["fpr_increase"]
    SR = json.load(open(os.path.join(out, "S_results.json")))
    sk = lambda d: [d[str(s)] if str(s) in d else d[s] for s in seeds]
    V = K.criteria(sk(SR["C1_pass_by_seed"]), [c2[s] for s in seeds], [c3[s] for s in seeds], [c4[s] for s in seeds],
                   sk(SR["C5_pass_by_seed"]), sk(SR["C6_pass_by_seed"]))
    V["by_seed"] = {"C2": c2, "C3": c3, "C4": c4}
    V["primary_TV_backbone"] = prim
    _w(os.path.join(out, "C_results.json"), R)
    _w(os.path.join(out, "verdict.json"), V)
    return R, V


def evaluate_X(out, X_photos):
    fz = require_freeze(out)
    assert all(p["gen"] == K.HELDOUT for p in X_photos)
    R = {"use": "EXPLORATORY ONLY - never in any rule", "n_photos": len(X_photos), "models": {}}
    boot = K.PhotoBoot(len(X_photos))
    for k in fz["frozen"]:
        c, b, s = k.split("|")
        sc, tau = _scores(out, fz, "X", c, b, int(s))
        R["models"][k] = {"E-AF": K.binary_metrics(sc["A"], sc["F"], tau, boot), "E-AV_H1": K.binary_metrics(sc["A1"], sc["V"], tau, boot),
                          "E-AV_H2": K.binary_metrics(sc["A"], sc["Vp"], tau, boot)}
    _w(os.path.join(out, "X_results.json"), R)
    return R


def evaluate_E(out, E_photos):
    """TGIF SD2 exploratory: items 'A' = TGIF original, 'F' = edited; mask-area bins."""
    fz = require_freeze(out)
    area = np.array([p["mask_area"] for p in E_photos]); var = np.array([p["variant"] for p in E_photos])
    bins = {"<0.10": area < 0.10, "0.10-0.30": (area >= 0.10) & (area <= 0.30), ">0.30": area > 0.30}
    R = {"use": "EXPLORATORY ONLY - domain-confounded (TGIF processing); global detection only", "n_photos": len(E_photos),
         "by_variant": {str(v): int(np.sum(var == v)) for v in sorted(set(var))}, "models": {}}
    for k in fz["frozen"]:
        c, b, s = k.split("|")
        sc, tau = _scores(out, fz, "E", c, b, int(s))
        r = {}
        for v in sorted(set(var)):
            m = var == v
            r[str(v)] = {"auc": round(K.auc_pairs(sc["A"][m], sc["F"][m]), 4), "tpr_at_tau": round(float(np.mean(sc["F"][m] >= tau)), 4),
                    "fpr_at_tau": round(float(np.mean(sc["A"][m] >= tau)), 4),
                    "by_area": {bn: (round(K.auc_pairs(sc["A"][m & bm], sc["F"][m & bm]), 4) if (m & bm).sum() >= 3 else None) for bn, bm in bins.items()}}
        R["models"][k] = r
    _w(os.path.join(out, "E_results.json"), R)
    return R


# ------------------------------------------------------------------------------------------------ report
def report(out, extra=None):
    S = json.load(open(os.path.join(out, "S_results.json"))); C = json.load(open(os.path.join(out, "C_results.json")))
    V = json.load(open(os.path.join(out, "verdict.json"))); fz = require_freeze(out)
    X = json.load(open(os.path.join(out, "X_results.json"))) if os.path.exists(os.path.join(out, "X_results.json")) else None
    E = json.load(open(os.path.join(out, "E_results.json"))) if os.path.exists(os.path.join(out, "E_results.json")) else None
    st0 = json.load(open(os.path.join(out, "stage0.json"))) if os.path.exists(os.path.join(out, "stage0.json")) else None
    C.pop("_scores", None)
    rep = {"config_sha256": K.config_sha256(), "status": K.CONFIG["status"], "safeguards": K.CONFIG["safeguards"], "stage0": st0,
           "freeze": fz, "verdict": V, "S": S, "C": C, "X": X, "E": E, **(extra or {})}
    _w(os.path.join(out, "r3d9_report.json"), rep)
    open(os.path.join(out, "R3D9_REPORT.md"), "w", encoding="utf-8").write(markdown(rep))
    return rep


def markdown(rep):
    V, S, C = rep["verdict"], rep["S"], rep["C"]; prim = V["primary_TV_backbone"]
    L = ["# R3-D9 aligned-pair pilot: results (EXPLORATORY PILOT)", "", f"config sha256 `{rep['config_sha256']}`", "",
         f"**VERDICT: {V['verdict']}** | failed: {V['failed'] or 'none'} | primary TV backbone: {prim}", ""]
    L += [f"- {n}" for n in V["notes"] + rep["safeguards"]] + [""]
    if rep.get("stage0"):
        L += [f"Stage 0: H3 {rep['stage0']['h3_pooled']} (target 0.8345), VAE controls {rep['stage0']['vae_control_matched']}, ok {rep['stage0']['ok']}", ""]
    L += ["## Validation (28 photos; frozen models; tau = 5 % FPR on S out-of-fold authentic)", "",
          "| contrast | backbone | seed | view | E-AF AUC [CI] | TPR/FPR at tau (TP/FN/FP/TN) | E-AV(H1) AUC [CI] | ST-A blur FPR increase | ROB E-AF blur/jpeg60/down |",
          "|---|---|---|---|---|---|---|---|---|"]
    for k, r in C["models"].items():
        c, b, s = k.split("|"); fr = rep["freeze"]["frozen"][k]; af = r["E-AF"]; av = r["E-AV_H1"]
        L.append(f"| {c} | {b} | {s} | {fr['view']} | {af['roc_auc']} {af.get('roc_auc_ci95')} | {af['tpr']}/{af['fpr']} ({af['TP']}/{af['FN']}/{af['FP']}/{af['TN']}) | "
                 f"{av['roc_auc']} {av.get('roc_auc_ci95')} | {r['ST-A']['blur0.8']['fpr_increase']} | "
                 f"{r['ROB']['blur0.8']['E-AF']}/{r['ROB']['jpeg60']['E-AF']}/{r['ROB']['down0.75']['E-AF']} |")
    L += ["", "## Selection set (S): C1 probes (H1), LODO, JPEG history", "", f"C1: {S['C1']}", "", f"LODO: {S['lodo']}", "", f"JPEG history: {S['jpeg_history']}", "",
          f"Hypotheses (Holm): {C['hypotheses']['holm']}"]
    return "\n".join(L) + "\n"
