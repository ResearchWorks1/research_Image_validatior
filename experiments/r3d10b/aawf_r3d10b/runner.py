"""R3-D10-b v2 (erratum R3-D10b-E1) stages (writes only under `out`, synced to Drive phase2_store/r3d10b_aeroblade_v2/).
  Thresholds: primary alpha 0.05, diagnostic alpha 0.10; S = grouped cross-fit within S; C / X = thresholds fixed from ALL S training scores
  (stored in S_results.json["thresholds_for_C_X"] before the freeze).
  config.json (= frozen resources copy), models.json (AE revisions + weight hashes)
  scores/<set>/<group>__<ae>.npz        per photo and decoder: scalar distance per variant + 32x32 patch-mean maps (resumable)
  S_results.json, verdict.json, freeze.json / freeze.sha256 (write-once before C, X, E)
  C_results.json, X_results.json, E_results.json (or E_failed.json), r3d10b_report.json, R3D10B_REPORT.md
"""
from __future__ import annotations

import json
import os
import time

import numpy as np

from aawf_r3d10b import core as D, recon as RC
from aawf_r3d8 import mitigation as M8
from aawf_r3d9 import core as K9
from aawf_f1 import evaluate as EV1, runner as RN1

_w, _sha = RN1._w, RN1._sha
R4 = EV1.R4


def write_config(out):
    D.verify_config()
    os.makedirs(out, exist_ok=True)
    p = os.path.join(out, "config.json")
    if os.path.exists(p) and open(p, encoding="utf-8").read() != D.config_text():
        raise RuntimeError("a DIFFERENT config.json is already stored for R3-D10-b: refusing to continue")
    if not os.path.exists(p):
        open(p, "w", encoding="utf-8").write(D.config_text())
    open(os.path.join(out, "config.sha256"), "w").write(D.config_sha256())
    return D.config_sha256()


# ------------------------------------------------------------------------------------------------ scoring (decoder-major, resumable)
def score_set(out, set_name, photos, raw, ae_names, get_ae, distance_fn, log=print, with_f1_matched=True):
    """get_ae(name) -> model handle (or stand-in); distance_fn(handle, img) -> (scalar, map). One decoder in memory at a time."""
    d = os.path.join(out, "scores", set_name); os.makedirs(d, exist_ok=True)
    for ae in ae_names:
        todo = [p for p in photos if not os.path.exists(os.path.join(d, f"{p['group'].replace(':', '_')}__{ae}.npz"))]
        if not todo:
            continue
        t0 = time.time(); h = get_ae(ae)
        for i, p in enumerate(todo):
            V = D.variants(p, raw, set_name, with_f1_matched)
            arr = {}
            for k, img in V.items():
                s, m = distance_fn(h, img)
                arr[f"d|{k}"] = np.float64(s); arr[f"map|{k}"] = m
            fp = os.path.join(d, f"{p['group'].replace(':', '_')}__{ae}.npz")
            np.savez_compressed(fp + ".tmp.npz", **arr); os.replace(fp + ".tmp.npz", fp)
            if (i + 1) % 20 == 0:
                log(f"[score] {set_name} {ae}: {i + 1}/{len(todo)} ({round(time.time() - t0)} s)")
        RC.release(h)
        log(f"[score] {set_name} {ae}: done ({len(todo)} photos, {round(time.time() - t0)} s)")


def load_scores(out, set_name, photos, ae_names):
    """-> Dm[ae][variant] = (n,) distances (nan if missing)."""
    Dm = {}
    for ae in ae_names:
        per = [dict(np.load(os.path.join(out, "scores", set_name, f"{p['group'].replace(':', '_')}__{ae}.npz"))) for p in photos]
        keys = sorted({k[2:] for z in per for k in z if k.startswith("d|")})
        Dm[ae] = {k: np.array([float(z.get(f"d|{k}", np.nan)) for z in per]) for k in keys}
    return Dm


def scores(Dm, photos, kind, variant):
    """s = -min over the bank; kind: 'cross' (bank minus own decoder, identical for both classes of a photo), 'deploy' (full bank),
    or an AE name (individual decoder)."""
    out = np.full(len(photos), np.nan)
    for i, p in enumerate(photos):
        bank = D.bank_cross(p["gen"]) if kind == "cross" else D.bank_deploy() if kind == "deploy" else [kind]
        vals = [Dm[a][variant][i] for a in bank if a in Dm and variant in Dm[a]]
        out[i] = -np.nanmin(vals) if vals and np.any(np.isfinite(vals)) else np.nan
    return out


# ------------------------------------------------------------------------------------------------ metrics
def cross_fit_tau(s_clean_auth, groups, alpha=D.ALPHA):
    """per photo: tau from the OTHER folds' clean authentic scores (finite-sample rule; primary alpha 0.05, diagnostic 0.10)."""
    f = D.folds(groups); tau = np.full(len(groups), np.nan)
    for j in range(5):
        tr = (f != j) & np.isfinite(s_clean_auth)
        tau[f == j] = D.tau_rule(s_clean_auth[tr], alpha)
    return tau


def fixed_tau(s_clean_auth, alpha):
    """one threshold from ALL training (S) clean authentic scores; used for C and X (never fitted on C or X)."""
    return D.tau_rule(s_clean_auth, alpha)


def pair_metrics(neg, pos, tau, mask, boot=True):
    m = mask & np.isfinite(neg) & np.isfinite(pos)
    n_, p_, t = neg[m], pos[m], tau[m]
    if m.sum() < 3:
        return {"n_photos": int(m.sum())}
    FP, TP = int(np.sum(n_ >= t)), int(np.sum(p_ >= t))
    r = {"n_photos": int(m.sum()), "auc": R4(K9.auc_pairs(n_, p_)), "pr_auc": R4(K9.ap(n_, p_)), "TP": TP, "FN": int(len(p_) - TP), "FP": FP,
         "TN": int(len(n_) - FP), "tpr": R4(TP / len(p_)), "fpr": R4(FP / len(n_)), "tpr_wilson95": K9.wilson(TP, len(p_)), "fpr_wilson95": K9.wilson(FP, len(n_))}
    if boot:
        bt = K9.PhotoBoot(int(m.sum()), D.B, 0)
        r["auc_ci95"] = bt.ci(bt.stat(lambda i: K9.auc_pairs(n_[i], p_[i])))
        r["p_gt_half"] = K9.p_auc_gt_half(n_, p_, bt)
    return r


def analyse_S(Dm, photos, f1_pred=None, tau_fixed=None):
    """tau_fixed=None: S (cross-fit within S). tau_fixed={"primary": {kind: tau}, "diagnostic": {kind: tau}} from S: C (second look)."""
    gens = np.array([p["gen"] for p in photos]); groups = [p["group"] for p in photos]
    prim = np.isin(gens, D.PRIMARY_GENS); sdxl = gens == "sdxl_base_1_0"
    R = {"n_photos": len(photos), "by_generator": {g: int(np.sum(gens == g)) for g in K9.TRAIN_GENS}}
    S = {kind: {v: scores(Dm, photos, kind, v) for v in next(iter(Dm.values())).keys()} for kind in ["cross", "deploy"] + D.BANK}
    if tau_fixed is None:
        tau = {kind: cross_fit_tau(S[kind]["A1"], groups, D.ALPHA) for kind in S}
        tau_d = {kind: cross_fit_tau(S[kind]["A1"], groups, D.ALPHA_DIAG) for kind in S}
        src = "grouped 5-fold cross-fit within S (training photos only)"
        R["thresholds_for_C_X"] = {"primary": {kind: fixed_tau(S[kind]["A1"], D.ALPHA) for kind in S},
                                   "diagnostic": {kind: fixed_tau(S[kind]["A1"], D.ALPHA_DIAG) for kind in S},
                                   "alpha": {"primary": D.ALPHA, "diagnostic": D.ALPHA_DIAG}, "fitted_on": "all S clean A1 authentic scores"}
    else:
        tau = {kind: np.full(len(photos), float(tau_fixed["primary"][kind])) for kind in S}
        tau_d = {kind: np.full(len(photos), float(tau_fixed["diagnostic"][kind])) for kind in S}
        src = "fixed from all S (training) clean authentic scores, stored before the freeze"
    R["threshold_rule"] = {"primary_alpha": D.ALPHA, "diagnostic_alpha": D.ALPHA_DIAG, "source": src,
                           "rule": "k = floor(alpha n); tau = nextafter(s_(k+1), +inf); flagged iff score >= tau; ties never flagged"}
    pm = lambda kind, a, b, mask, boot=True: dict(pair_metrics(S[kind][a], S[kind][b], tau[kind], mask, boot), alpha=D.ALPHA)
    pmd = lambda kind, a, b, mask: dict(pair_metrics(S[kind][a], S[kind][b], tau_d[kind], mask, False), alpha=D.ALPHA_DIAG)
    R["B1_primary_cross"] = pm("cross", "A1", "F_e1", prim)
    R["B1_primary_deploy_knowndecoder"] = pm("deploy", "A1", "F_e1", prim)
    R["sdxl_separate"] = {"cross": pm("cross", "A1", "F_e1", sdxl, False), "deploy": pm("deploy", "A1", "F_e1", sdxl, False),
                          "F_native_cross_DIAGNOSTIC": pm("cross", "A1", "F_native", sdxl, False) if "F_native" in S["cross"] else None,
                          "note": "SDXL F2 was downscaled (x0.49-0.63): reported separately, never part of B1-B3"}
    R["per_generator_cross"] = {g: pm("cross", "A1", "F_e1", gens == g, False) for g in K9.TRAIN_GENS}
    R["individual_ae"] = {a: {g: pm(a, "A1", "F_e1", gens == g, False).get("auc") for g in K9.TRAIN_GENS} for a in D.BANK}
    clean_fpr = R["B1_primary_cross"].get("fpr")
    R["B2_equal_blur"] = {}
    for s in D.EQUAL_BLUR:
        r = pm("cross", f"A1b{s}", f"Fb{s}", prim)
        r["fpr_increase"] = R4(r["fpr"] - clean_fpr) if r.get("fpr") is not None and clean_fpr is not None else None
        R["B2_equal_blur"][str(s)] = r
    R["B3_robustness"] = {}
    for c in D.ROBUST:
        r = pm("cross", f"A1~{c}", f"F~{c}", prim)
        r["fpr_increase"] = R4(r["fpr"] - clean_fpr) if r.get("fpr") is not None and clean_fpr is not None else None
        R["B3_robustness"][c] = r
    dg = {"B1_primary_cross": pmd("cross", "A1", "F_e1", prim), "B1_primary_deploy_knowndecoder": pmd("deploy", "A1", "F_e1", prim),
          "B2_equal_blur": {}, "B3_robustness": {}, "note": "original v1 operating point (alpha 0.10): DIAGNOSTIC comparison only, never used by a criterion"}
    for name, pairs in (("B2_equal_blur", [(str(s), f"A1b{s}", f"Fb{s}") for s in D.EQUAL_BLUR]), ("B3_robustness", [(c, f"A1~{c}", f"F~{c}") for c in D.ROBUST])):
        for key, a_, b_ in pairs:
            r = pmd("cross", a_, b_, prim); c0 = dg["B1_primary_cross"].get("fpr")
            r["fpr_increase"] = R4(r["fpr"] - c0) if r.get("fpr") is not None and c0 is not None else None
            dg[name][key] = r
    R["alpha10_DIAGNOSTIC"] = dg
    own = np.array([np.nan] * len(photos))
    for i, p in enumerate(photos):
        a = D.OWN[p["gen"]]
        own[i] = -Dm[a]["V"][i] if a in Dm and "V" in Dm[a] else np.nan
    ownA1 = np.array([-Dm[D.OWN[p["gen"]]]["A1"][i] for i, p in enumerate(photos)])
    R["circularity_DIAGNOSTIC"] = {"own_decoder_A1_vs_V_sanity_auc": R4(K9.auc_pairs(ownA1, own)),
                                   "cross_decoder_A1_vs_V_auc": R4(K9.auc_pairs(S["cross"]["A1"], S["cross"]["V"])) if "V" in S["cross"] else None,
                                   "note": "V_j vs A1 with AE j is trivially separable; sanity bound only, never evidence"}
    att = [D.BANK[int(np.nanargmin([Dm[a]["F_e1"][i] for a in D.BANK]))] == D.OWN[p["gen"]] for i, p in enumerate(photos)]
    R["attribution_accuracy_F_e1"] = R4(np.mean(att))
    if f1_pred is not None:
        R["vs_clip_dino"], R["B5_spearman"], R["complementarity_EXPLORATORY"] = compare_f1(S, photos, f1_pred)
    R["_S"], R["_tau"] = S, tau
    return R


def compare_f1(S, photos, f1):
    """AUC per AAWF-F1 condition on matching images (A and F under the F1 conditions) for s_cross, CLIP-F2 (M1) and DINOv2-F2 (M2) out-of-fold
    scores; within-class Spearman; exploratory grouped-CV complementarity."""
    from scipy.stats import spearmanr
    from sklearn.linear_model import LogisticRegression
    pos, cond, y = f1["pos"], f1["cond"], f1["y"]
    comp, rows = {}, []
    for c in D.F1_MATCHED:
        sel = cond == c
        sA, sF = S["cross"][f"A@{c}"], S["cross"][f"F@{c}"]
        r = {"s_cross": R4(K9.auc_pairs(sA[np.isfinite(sA) & np.isfinite(sF)], sF[np.isfinite(sA) & np.isfinite(sF)]))}
        for m, name in (("M1", "clip_f2"), ("M2", "dino_f2")):
            r[name] = R4(K9.auc_pairs(f1[m][sel & (y == 0)], f1[m][sel & (y == 1)]))
        comp[c] = r
        for i in np.where(sel)[0]:
            v = (sA if y[i] == 0 else sF)[pos[i]]
            rows.append((pos[i], c, y[i], f1["M1"][i], f1["M2"][i], v))
    a = np.array([r[3:] for r in rows], float); yy = np.array([r[2] for r in rows]); pp = np.array([r[0] for r in rows])
    ok = np.all(np.isfinite(a), 1)
    rho = {}
    for lab, name in ((0, "authentic"), (1, "ai")):
        m = ok & (yy == lab)
        rho[name] = {"clip_f2": R4(spearmanr(a[m, 2], a[m, 0]).statistic), "dino_f2": R4(spearmanr(a[m, 2], a[m, 1]).statistic)}
    fold = D.folds([photos[p]["group"] for p in range(len(photos))], 5, "complement")[pp]
    res = {}
    for name, cols in (("clip+dino", [0, 1]), ("clip+dino+s_cross", [0, 1, 2])):
        sc = np.full(len(yy), np.nan)
        for j in range(5):
            tr, te = ok & (fold != j), ok & (fold == j)
            sc[te] = LogisticRegression(max_iter=2000).fit(a[tr][:, cols], yy[tr]).decision_function(a[te][:, cols])
        res[name] = R4(K9.auc_pairs(sc[ok & (yy == 0)], sc[ok & (yy == 1)]))
    res["note"] = "POST-HOC EXPLORATORY; no integration into AAWF until complementary usefulness is shown in a separate approved design"
    return comp, rho, res


def criteria(R):
    C = D.CRIT
    b1 = R["B1_primary_cross"]
    B1 = bool(b1.get("auc", 0) >= C["B1"]["min_auc"] and (b1.get("auc_ci95") or [0])[0] >= C["B1"]["min_ci_lower"]
              and b1.get("tpr", 0) >= C["B1"]["min_tpr"] and b1.get("fpr", 1) <= C["B1"]["max_fpr"])
    B2 = all(r.get("auc", 0) >= C["B2"]["min_auc"] and (r.get("auc_ci95") or [0])[0] >= C["B2"]["min_ci_lower"]
             and (r.get("fpr_increase") if r.get("fpr_increase") is not None else 1) <= C["B2"]["max_fpr_increase"] for r in R["B2_equal_blur"].values())
    B3 = all(r.get("auc", 0) >= C["B3"]["min_auc"] and (r.get("auc_ci95") or [0])[0] >= C["B3"]["min_ci_lower"]
             and (r.get("fpr_increase") if r.get("fpr_increase") is not None else 1) <= C["B3"]["max_fpr_increase"] for r in R["B3_robustness"].values())
    kd = R["B1_primary_deploy_knowndecoder"]
    KD = bool(kd.get("auc", 0) >= C["B1"]["min_auc"] and (kd.get("auc_ci95") or [0])[0] >= C["B1"]["min_ci_lower"]
              and kd.get("tpr", 0) >= C["B1"]["min_tpr"] and kd.get("fpr", 1) <= C["B1"]["max_fpr"])
    B5 = None
    if "B5_spearman" in R:
        B5 = all(abs(v) <= C["B5"]["max_abs_spearman"] for d in R["B5_spearman"].values() for v in d.values() if v is not None)
    if B1 and B2 and B3:
        v = "AEROBLADE-STYLE SUPPORTED (exploratory)"
    elif B1 and B2:
        v = "PARTIAL (JPEG/RESIZE-SENSITIVE)"
    elif (not B1) and KD:
        v = "KNOWN-DECODER ONLY"
    else:
        v = "NOT SUPPORTED"
    p = {"Q1": b1.get("p_gt_half", 1.0), "Q2": R["B2_equal_blur"]["0.8"].get("p_gt_half", 1.0), "Q3": R["B3_robustness"]["jpeg60"].get("p_gt_half", 1.0)}
    return {"verdict": v, "criteria": {"B1": B1, "B2": B2, "B3": B3, "known_decoder_B1": KD, "B5_qualifying": B5},
            "p_S": p, "notes": ["equal blur is a processing control, NOT proof of smoothness independence",
                                "operating point: primary alpha 0.05 (erratum E1); alpha 0.10 reported as a diagnostic only. The conservative threshold may reduce recall and does NOT guarantee an evaluation FPR <= 0.10; a perfect AUC does not guarantee threshold-level performance",
                                "no integration into AAWF until complementary usefulness is demonstrated in a separate, approved design",
                                "own-decoder reconstruction is diagnostic only; s_deploy on S is known-decoder-family evidence, not general capability",
                                "B4 (FLUX) and Holm over Q1-Q4 are added after the freeze (FLUX is evaluated only after the lock)",
                                "exploratory: the 119 training photos are development data"]}


def selection(out, S_photos, f1_pred=None, log=print):
    K9.guard(S_photos, "training", K9.TRAIN_GENS)
    if os.path.exists(os.path.join(out, "freeze.json")):
        return require_freeze(out), json.load(open(os.path.join(out, "S_results.json")))
    Dm = load_scores(out, "S", S_photos, D.BANK)
    R = analyse_S(Dm, S_photos, f1_pred); R.pop("_S"); R.pop("_tau")
    V = criteria(R); R["combined"] = V
    _w(os.path.join(out, "S_results.json"), R); _w(os.path.join(out, "verdict.json"), V)
    sd = os.path.join(out, "scores", "S")
    freeze = {"config_sha256": D.config_sha256(), "S_results_sha256": _sha(os.path.join(out, "S_results.json")),
              "verdict_sha256": _sha(os.path.join(out, "verdict.json")), "verdict": V["verdict"],
              "S_scores": {f: _sha(os.path.join(sd, f)) for f in sorted(os.listdir(sd))},
              "note": "written BEFORE any validation, FLUX or TGIF scores were computed; never retuned afterwards",
              "locked_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())}
    h = M8.write_lock(os.path.join(out, "freeze.json"), freeze)
    sp = os.path.join(out, "freeze.sha256")
    if not os.path.exists(sp):
        open(sp, "w").write(h)
    return require_freeze(out), R


def require_freeze(out):
    fz = M8.require_lock(os.path.join(out, "freeze.json"), os.path.join(out, "freeze.sha256"))
    assert fz["config_sha256"] == D.config_sha256() == D.CONFIG_SHA256, "R3-D10-b config changed after the freeze"
    for f, k in (("S_results.json", "S_results_sha256"), ("verdict.json", "verdict_sha256")):
        assert _sha(os.path.join(out, f)) == fz[k], f"{f} changed after the freeze"
    for f, h in fz["S_scores"].items():
        assert _sha(os.path.join(out, "scores", "S", f)) == h, f"frozen S score file changed: {f}"
    return fz


def second_look(out, set_name, photos, label):
    """C: same comparisons as S (exploratory). X (FLUX): s_deploy WITHOUT the FLUX AE (genuine unknown generator), + FLUX-AE diagnostic."""
    require_freeze(out)
    aes = D.BANK + ([D.HELD_OUT_AE] if set_name == "X" else [])
    Dm = load_scores(out, set_name, photos, aes); groups = [p["group"] for p in photos]
    R = {"label": label, "n_photos": len(photos)}
    T = json.load(open(os.path.join(out, "S_results.json")))["thresholds_for_C_X"]       # verified by require_freeze above
    if set_name == "X":
        s = {v: scores(Dm, photos, "deploy", v) for v in ("A1", "F_e1")}
        al = np.ones(len(photos), bool)
        R["B4_flux_deploy_no_flux_ae"] = dict(pair_metrics(s["A1"], s["F_e1"], np.full(len(photos), float(T["primary"]["deploy"])), al), alpha=D.ALPHA)
        R["B4_alpha10_DIAGNOSTIC"] = dict(pair_metrics(s["A1"], s["F_e1"], np.full(len(photos), float(T["diagnostic"]["deploy"])), al, False), alpha=D.ALPHA_DIAG)
        fa = {v: scores(Dm, photos, D.HELD_OUT_AE, v) for v in ("A1", "F_e1")}
        m = np.isfinite(fa["A1"]) & np.isfinite(fa["F_e1"])
        R["flux_ae_DIAGNOSTIC"] = {"n_photos": int(m.sum()), "auc": R4(K9.auc_pairs(fa["A1"][m], fa["F_e1"][m])) if m.sum() >= 3 else None,
                                   "note": "held-out AE has no training (S) scores: AUC only, no threshold metrics"}
        R["threshold_rule"] = {"primary_alpha": D.ALPHA, "diagnostic_alpha": D.ALPHA_DIAG, "source": "fixed from all S (training) clean authentic s_deploy scores, stored before the freeze"}
    else:
        S_ = analyse_S(Dm, photos, tau_fixed=T); S_.pop("_S"); S_.pop("_tau")
        R.update({k: S_[k] for k in ("B1_primary_cross", "B2_equal_blur", "B3_robustness", "per_generator_cross", "sdxl_separate", "attribution_accuracy_F_e1",
                                      "alpha10_DIAGNOSTIC", "threshold_rule")})
    _w(os.path.join(out, f"{set_name}_results.json"), R)
    return R


def report(out, extra=None):
    fz = require_freeze(out)
    L = lambda f: json.load(open(os.path.join(out, f))) if os.path.exists(os.path.join(out, f)) else None
    S, V, X = L("S_results.json"), L("verdict.json"), L("X_results.json")
    p = dict(V["p_S"]); p["Q4"] = (X or {}).get("B4_flux_deploy_no_flux_ae", {}).get("p_gt_half", 1.0)
    holm = M8.holm(p, 0.05)
    B4 = bool(X and (X["B4_flux_deploy_no_flux_ae"].get("auc") or 0) >= D.CRIT["B4"]["min_auc"]) if X else None
    rep = {"config_sha256": D.config_sha256(), "freeze": fz, "verdict": V, "B4_qualifying": B4, "holm_Q1_Q4": holm, "S": S, "C": L("C_results.json"), "X": X,
           "E": L("E_results.json"), "E_failed": L("E_failed.json"), **(extra or {})}
    _w(os.path.join(out, "r3d10b_report.json"), rep)
    md = ["# R3-D10-b AEROBLADE-style reconstruction distance: results (EXPLORATORY, supporting)", "", f"config `{rep['config_sha256']}`", "",
          f"**VERDICT (S): {V['verdict']}** | criteria {V['criteria']} | B4 (FLUX, qualifying) {B4}", "",
          f"Erratum R3-D10b-E1: primary operating point alpha {D.ALPHA}; alpha {D.ALPHA_DIAG} = diagnostic only. Threshold rule: {S.get('threshold_rule')}", ""] + [f"- {n}" for n in V["notes"]]
    md += ["", f"Holm Q1-Q4: {holm}", "", f"B1 cross: {S['B1_primary_cross']}", f"B1 deploy (known-decoder family): {S['B1_primary_deploy_knowndecoder']}",
           f"B2 equal blur: {S['B2_equal_blur']}", f"B3 robustness: {S['B3_robustness']}", f"per generator: {S['per_generator_cross']}",
           f"individual AEs: {S['individual_ae']}", f"SDXL separate: {S['sdxl_separate']}", f"circularity: {S['circularity_DIAGNOSTIC']}",
           f"attribution: {S['attribution_accuracy_F_e1']}", f"alpha 0.10 DIAGNOSTIC (not a criterion): {S.get('alpha10_DIAGNOSTIC')}", f"vs CLIP/DINOv2: {S.get('vs_clip_dino')}", f"Spearman (B5): {S.get('B5_spearman')}",
           f"complementarity (exploratory): {S.get('complementarity_EXPLORATORY')}", "", f"C: {json.dumps(rep['C'])[:2000]}", f"X: {json.dumps(X)[:2000]}"]
    open(os.path.join(out, "R3D10B_REPORT.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    return rep
