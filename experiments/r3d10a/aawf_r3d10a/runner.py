"""R3-D10-a stages (writes only under `out`, synced to Drive phase2_store/r3d10a_lowlevel/ by the notebook).

  config.json / config.sha256                 pre-registered criteria L1-L8, T1-T4, verdict rules
  features/<set>/<group>.npz                   per-photo crop features for every level/seed/type (resumable per photo)
  features/<set>/<group>.match.json            symmetric smoothness-matching record
  S_results.json, verdict.json                every model, criterion, Holm and the verdict on S only
  models/final.pkl                             final M1 (L1) and M4 (Vn) models + thresholds, fitted on S only
  freeze.json / freeze.sha256                  WRITE-ONCE lock before C, X, TGIF
  C_results.json, X_results.json, E_results.json (or E_failed.json)   exploratory
  r3d10a_report.json, R3D10A_REPORT.md
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import time

import numpy as np

from aawf_r3d10a import core as D
from aawf_r3d8 import mitigation as M8
from aawf_r3d9 import core as K9

LL = D.FAMILIES


def _w(path, obj):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else (o.item() if hasattr(o, "item") else str(o)))
    os.replace(path + ".tmp", path)


def _sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def write_config(out):
    p = os.path.join(out, "config.json"); txt = D.config_json()
    if os.path.exists(p) and open(p).read() != txt:
        raise RuntimeError("a DIFFERENT config.json is already stored for R3-D10-a: refusing to continue")
    os.makedirs(out, exist_ok=True)
    if not os.path.exists(p):
        open(p, "w").write(txt)
    open(os.path.join(out, "config.sha256"), "w").write(D.config_sha256())
    return D.config_sha256()


# ------------------------------------------------------------------------------------------------ features (per photo)
def paths_of(p):
    base = p["F"][: -len("__e1.jpg")]
    return {"F_master": base + ".png", "F_native": base + "__native.png"}


def _vec(crop):
    f = D.features(crop)
    return np.concatenate([f[k] for k in D.FAMILIES + D.DIAG]).astype(np.float32)


def photo_features(p, raw, seeds, with_l0=True, with_match=True, with_l3=True, native_for=("sdxl_base_1_0",)):
    """All levels for one photo. -> (arrays dict 'level|seed|type' -> (n_crops, d)), matching record."""
    decA = K9.load(raw, p["A"]); src = os.path.join(raw, p["A"])
    e1 = lambda x: K9.reencode_e1(x, src)
    img = {"A1": e1(decA), "V": K9.load(raw, p["V"]), "F_e1": K9.load(raw, p["F"]), "A1b": e1(D.degrade(decA, "blur0.8", p["group"]))}
    if with_l0:
        img.update({"A": decA, "Vp": K9.load(raw, p["Vp"]), "F_master": K9.load(raw, paths_of(p)["F_master"])})
    rec = None
    if with_match:
        rec, mimg = D.match_sigmas(decA, K9.load(raw, p["Vp"]), e1)
        img.update(mimg)
    shapes = {t: x.shape[:2] for t, x in img.items()}
    assert len({shapes[t] for t in ("A1", "V", "F_e1")}) == 1, f"geometry differs for {p['group']}: {shapes}"
    out = {}
    h, w = shapes["A1"]
    for s in seeds:
        pos = D.crop_positions(h, w, p["group"], s)
        for t, x in img.items():
            out[f"L1|{s}|{t}"] = np.stack([_vec(c) for c in D.crops(x, pos)])
        if with_l0 and p["gen"] in native_for:
            nat = K9.load(raw, paths_of(p)["F_native"])
            out[f"L1|{s}|F_native"] = np.stack([_vec(c) for c in D.crops(nat, D.crop_positions(*nat.shape[:2], p["group"], s, salt="r3d10a_native"))])
        for t in ("A1", "V", "F_e1"):
            vn = K9.view(img[t], "Vn", p["group"], s)
            out[f"L2|{s}|{t}"] = _vec(vn)[None]
            vg = K9.view(img[t], "Vg", p["group"], s)
            out[f"L2g|{s}|{t}"] = np.stack([_vec(vg[y:y + 256, x:x + 256]) for y in (0, 256) for x in (0, 256)])
            if with_l3:
                for c in D.L3_CONDS:
                    out[f"L3_{c}|{s}|{t}"] = _vec(K9.view(D.degrade(img[t], c, p["group"]), "Vn", p["group"], s))[None]
    return out, rec


def compute_features(out, set_name, photos, raw, seeds=None, log=print, **kw):
    seeds = seeds or D.SEEDS
    d = os.path.join(out, "features", set_name); os.makedirs(d, exist_ok=True)
    t0 = time.time(); done = 0
    for i, p in enumerate(photos):
        fp = os.path.join(d, p["group"].replace(":", "_") + ".npz")
        if os.path.exists(fp):
            continue
        arr, rec = photo_features(p, raw, seeds, **kw)
        np.savez_compressed(fp + ".tmp.npz", **arr); os.replace(fp + ".tmp.npz", fp)
        _w(fp.replace(".npz", ".match.json"), rec)
        done += 1
        if done % 10 == 0:
            log(f"[features] {set_name}: {i + 1}/{len(photos)} photos ({round(time.time() - t0)} s)")
    log(f"[features] {set_name}: complete ({len(photos)} photos)")


def load_set(out, set_name, photos):
    """-> X[key] = (n_photos, n_crops, d) with NaN rows where a type is absent; match records list."""
    d = os.path.join(out, "features", set_name)
    per = [np.load(os.path.join(d, p["group"].replace(":", "_") + ".npz")) for p in photos]
    keys = sorted({k for z in per for k in z.files})
    X = {}
    for k in keys:
        shp = next(z[k].shape for z in per if k in z.files)
        X[k] = np.stack([z[k] if k in z.files else np.full(shp, np.nan, np.float32) for z in per]).astype(np.float64)
    recs = [json.load(open(os.path.join(d, p["group"].replace(":", "_") + ".match.json"))) for p in photos]
    return X, recs


def fam_slice(fams):
    dims = D.family_dims(); order = D.FAMILIES + D.DIAG; off = {}
    o = 0
    for k in order:
        off[k] = (o, o + dims[k]); o += dims[k]
    return np.concatenate([np.arange(*off[f]) for f in fams])


# ------------------------------------------------------------------------------------------------ models
def _fit(Xn, Xp, C):
    """Xn, Xp: (m, c, d) crop features of negatives/positives (photos x crops)."""
    X = np.concatenate([Xn.reshape(-1, Xn.shape[-1]), Xp.reshape(-1, Xp.shape[-1])])
    y = np.r_[np.zeros(Xn.shape[0] * Xn.shape[1]), np.ones(Xp.shape[0] * Xp.shape[1])]
    return K9.make_model(C).fit(X, y)


def score(m, X):
    """image score = mean crop logit. X: (m, c, d)."""
    return m.decision_function(X.reshape(-1, X.shape[-1])).reshape(X.shape[0], X.shape[1]).mean(1)


def _auc(n, p):
    return K9.auc_pairs(np.asarray(n), np.asarray(p))


def select_C(Xn, Xp, idx, groups, salt):
    best, table, oofn = None, {}, {}
    sub = [groups[i] for i in idx]
    for C in D.C_GRID:
        sn, sp = np.full(len(idx), np.nan), np.full(len(idx), np.nan)
        for tr, te in D.folds(sub, 4, salt):
            m = _fit(Xn[idx[tr]], Xp[idx[tr]], C)
            sn[te], sp[te] = score(m, Xn[idx[te]]), score(m, Xp[idx[te]])
        table[C] = _auc(sn, sp); oofn[C] = sn
    best = sorted(table, key=lambda c: (-round(table[c], 10), c))[0]
    return best, table, oofn[best]


def nested(Xn, Xp, idx, groups, salt, k=5):
    """Grouped nested CV over photos idx. -> OOF scores (nan outside idx), fold models, per-fold tau (inner OOF negatives)."""
    idx = np.asarray(idx); n = Xn.shape[0]
    on, op = np.full(n, np.nan), np.full(n, np.nan)
    fm = []
    for j, (tr, te) in enumerate(D.folds([groups[i] for i in idx], k, salt)):
        C, table, inner_n = select_C(Xn, Xp, idx[tr], groups, f"{salt}|in{j}")
        m = _fit(Xn[idx[tr]], Xp[idx[tr]], C)
        on[idx[te]], op[idx[te]] = score(m, Xn[idx[te]]), score(m, Xp[idx[te]])
        fm.append({"test": idx[te], "model": m, "C": C, "tau": float(np.quantile(inner_n, 0.95))})
    return {"oof_n": on, "oof_p": op, "folds": fm}


def apply_folds(res, X):
    """Score photos with the fold model for which they were held out (keeps every score out-of-fold)."""
    s = np.full(X.shape[0], np.nan); tau = np.full(X.shape[0], np.nan)
    for f in res["folds"]:
        ok = f["test"][~np.isnan(X[f["test"]]).any((1, 2))]
        if len(ok):
            s[ok] = score(f["model"], X[ok])
        tau[f["test"]] = f["tau"]
    return s, tau


def metrics(n, p, boot, tau_n=None, tau_p=None):
    ok = ~(np.isnan(n) | np.isnan(p))
    n, p = n[ok], p[ok]
    r = {"n_photos": int(ok.sum()), "auc": round(_auc(n, p), 4)}
    if boot is not None and ok.all():
        r["auc_ci95"] = boot.ci(boot.stat(lambda t: _auc(n[t], p[t])))
        r["p_gt_half"] = K9.p_auc_gt_half(n, p, boot)
    if tau_n is not None:
        tn, tp_ = tau_n[ok], tau_p[ok]
        FP, TP = int(np.sum(n >= tn)), int(np.sum(p >= tp_))
        r.update({"FP": FP, "TN": int(len(n) - FP), "TP": TP, "FN": int(len(p) - TP), "fpr": round(FP / len(n), 4), "tpr": round(TP / len(p), 4),
                  "fpr_wilson95": K9.wilson(FP, len(n)), "tpr_wilson95": K9.wilson(TP, len(p))})
    return r


def permutation_null(Xn, Xp, groups, C, n_perm, salt):
    """Grouped permutation: swap A1/V roles WITHIN a photo independently (p = 0.5); folds unchanged; fixed C.
    -> observed statistic, null distribution, finite-sample p = (1 + #{null >= obs}) / (n_perm + 1)."""
    n = Xn.shape[0]; fl = D.folds(groups, 5, "perm")

    def stat(A, B_):
        sn, sp = np.full(n, np.nan), np.full(n, np.nan)
        for tr, te in fl:
            m = _fit(A[tr], B_[tr], C); sn[te], sp[te] = score(m, A[te]), score(m, B_[te])
        return _auc(sn, sp)
    obs = stat(Xn, Xp)
    r = D.rng_of("r3d10a_perm", salt); null = np.empty(n_perm)
    for b in range(n_perm):
        sw = r.random(n) < 0.5
        A = np.where(sw[:, None, None], Xp, Xn); B_ = np.where(sw[:, None, None], Xn, Xp)
        null[b] = stat(A, B_)
    return {"observed": round(obs, 4), "p": float((1 + np.sum(null >= obs)) / (n_perm + 1)), "n_perm": n_perm,
            "resolution": 1.0 / (n_perm + 1), "null_p99": round(float(np.quantile(null, 0.99)), 4), "null_mean": round(float(null.mean()), 4)}


# ------------------------------------------------------------------------------------------------ S analysis
def analyse_seed(X, recs, photos, s, n_perm=D.N_PERM, log=print):
    groups = [p["group"] for p in photos]; n = len(groups)
    gens = np.array([p["gen"] for p in photos]); dec = np.array([p["decoder"] for p in photos]); arch = np.array([K9.ARCH[d] for d in dec])
    ll, d8 = fam_slice(LL), fam_slice(D.DIAG)
    g = lambda lvl, t, cols=ll: X[f"{lvl}|{s}|{t}"][..., cols]
    boot = K9.PhotoBoot(n)
    allidx = np.arange(n)
    R = {}
    m1 = nested(g("L1", "A1"), g("L1", "V"), allidx, groups, f"M1|{s}")
    t1 = np.full(n, np.nan)
    for f in m1["folds"]:
        t1[f["test"]] = f["tau"]
    R["M1"] = metrics(m1["oof_n"], m1["oof_p"], boot, t1, t1)
    R["M1"]["C_by_fold"] = [f["C"] for f in m1["folds"]]
    # L1-S symmetric matching
    matched = np.array([bool(r and r["matched"]) for r in recs])
    mi = np.where(matched)[0]
    sA, sV = apply_folds(m1, g("L1", "S_A"))[0], apply_folds(m1, g("L1", "S_V"))[0]
    R["M2a"] = metrics(sA[mi], sV[mi], K9.PhotoBoot(len(mi)) if len(mi) > 1 else None)
    if len(mi) >= 10:
        mb = nested(g("L1", "S_A"), g("L1", "S_V"), mi, groups, f"M2b|{s}")
        R["M2b"] = metrics(mb["oof_n"][mi], mb["oof_p"][mi], K9.PhotoBoot(len(mi)))
        mc = nested(g("L1", "S_A"), g("L1", "K_A2"), mi, groups, f"M2c|{s}")
        R["M2c"] = metrics(mc["oof_n"][mi], mc["oof_p"][mi], None)
    sb, _ = apply_folds(m1, g("L1", "A1b"))
    R["M3"] = {"fpr_A1": round(float(np.mean(m1["oof_n"] >= t1)), 4), "fpr_A1b": round(float(np.mean(sb >= t1)), 4),
               "FP_A1b": int(np.sum(sb >= t1)), "n": n}
    R["M3"]["fpr_increase"] = round(R["M3"]["fpr_A1b"] - R["M3"]["fpr_A1"], 4)
    # survival
    for lvl in ("L2", "L2g"):
        mm = nested(g(lvl, "A1"), g(lvl, "V"), allidx, groups, f"M4{lvl}|{s}")
        tt = np.full(n, np.nan)
        for f in mm["folds"]:
            tt[f["test"]] = f["tau"]
        R[f"M4_{lvl}"] = metrics(mm["oof_n"], mm["oof_p"], boot, tt, tt)
        if lvl == "L2":
            m4, t4 = mm, tt
    # transfer to fully generated images
    fe1, _ = apply_folds(m1, g("L1", "F_e1"))
    R["M5"] = {}
    prim = np.isin(gens, D.PRIMARY_TRANSFER_GENS)
    R["M5"]["primary_pixart_sd35"] = metrics(m1["oof_n"][prim], fe1[prim], K9.PhotoBoot(int(prim.sum())), t1[prim], t1[prim])
    for gname in K9.TRAIN_GENS:
        mk = gens == gname
        R["M5"][gname] = metrics(m1["oof_n"][mk], fe1[mk], None, t1[mk], t1[mk])
    R["M5"]["sdxl_base_1_0"]["note"] = "RESAMPLED F2 (downscaled x0.49-0.63): reported separately, not part of L4"
    if f"L1|{s}|F_native" in X:
        fn_, _ = apply_folds(m1, g("L1", "F_native")); mk = gens == "sdxl_base_1_0"
        R["M5"]["sdxl_F_native_DIAGNOSTIC"] = metrics(m1["oof_n"][mk], fn_[mk], None)
    f2, _ = apply_folds(m4, g("L2", "F_e1"))
    R["M5"]["L2_vn_primary"] = metrics(m4["oof_n"][prim], f2[prim], None, t4[prim], t4[prim])
    # decoder and family generalisation
    R["M6"] = {}
    for dname in ("vae_sdxl", "vae_pixart", "vae_sd35"):
        tr, te = np.where(dec != dname)[0], np.where(dec == dname)[0]
        C, _, _ = select_C(g("L1", "A1"), g("L1", "V"), tr, groups, f"M6|{dname}|{s}")
        m = _fit(g("L1", "A1")[tr], g("L1", "V")[tr], C)
        R["M6"][f"holdout_{dname}"] = {"train_photos": len(tr), "test_photos": len(te), "A1_vs_V": round(_auc(score(m, g("L1", "A1")[te]), score(m, g("L1", "V")[te])), 4),
                                       "A1_vs_F_e1": round(_auc(score(m, g("L1", "A1")[te]), score(m, g("L1", "F_e1")[te])), 4)}
    R["M6"]["matrix_train_to_test"] = {}
    for di in ("vae_sdxl", "vae_pixart", "vae_sd35"):
        tr = np.where(dec == di)[0]
        C, _, _ = select_C(g("L1", "A1"), g("L1", "V"), tr, groups, f"M6m|{di}|{s}")
        m = _fit(g("L1", "A1")[tr], g("L1", "V")[tr], C)
        for dj in ("vae_sdxl", "vae_pixart", "vae_sd35"):
            te = np.where(dec == dj)[0]
            R["M6"]["matrix_train_to_test"][f"{di}->{dj}"] = None if di == dj else round(_auc(score(m, g("L1", "A1")[te]), score(m, g("L1", "V")[te])), 4)
    R["M6f"] = {}
    for a, b in (("4ch", "16ch"), ("16ch", "4ch")):
        tr, te = np.where(arch == a)[0], np.where(arch == b)[0]
        C, _, _ = select_C(g("L1", "A1"), g("L1", "V"), tr, groups, f"M6f|{a}|{s}")
        m = _fit(g("L1", "A1")[tr], g("L1", "V")[tr], C)
        R["M6f"][f"{a}->{b}"] = {"train_photos": len(tr), "test_photos": len(te), "A1_vs_V": round(_auc(score(m, g("L1", "A1")[te]), score(m, g("L1", "V")[te])), 4)}
    # robustness (Vn model, approved conditions)
    R["M7"] = {}
    fpr_clean = float(np.mean(m4["oof_n"] >= t4))
    for c in D.L3_CONDS:
        an, _ = apply_folds(m4, g(f"L3_{c}", "A1")); vp, _ = apply_folds(m4, g(f"L3_{c}", "V"))
        fpr = float(np.mean(an >= t4))
        R["M7"][c] = {"auc": round(_auc(an, vp), 4), "fpr": round(fpr, 4), "fpr_increase": round(fpr - fpr_clean, 4), "FP": int(np.sum(an >= t4)), "n": n}
    # descriptive families, diagnostics, F2-trained low-level model
    R["M9"] = {}
    for fam in D.FAMILIES:
        mm = nested(g("L1", "A1", fam_slice([fam])), g("L1", "V", fam_slice([fam])), allidx, groups, f"M9|{fam}|{s}")
        R["M9"][fam] = round(_auc(mm["oof_n"], mm["oof_p"]), 4)
        if len(mi) >= 10:
            mm = nested(g("L1", "S_A", fam_slice([fam])), g("L1", "S_V", fam_slice([fam])), mi, groups, f"M9s|{fam}|{s}")
            R["M9"][fam + "_matched"] = round(_auc(mm["oof_n"][mi], mm["oof_p"][mi]), 4)
    md8 = nested(g("L1", "A1", d8), g("L1", "V", d8), allidx, groups, f"D8|{s}")
    R["D8_only"] = round(_auc(md8["oof_n"], md8["oof_p"]), 4)
    R["M10_L0_DIAGNOSTIC"] = {}
    for nm, (a, b) in {"A_vs_Vp": ("A", "Vp"), "A_vs_F_master": ("A", "F_master"), "A1_vs_Vp": ("A1", "Vp")}.items():
        mm = nested(g("L1", a), g("L1", b), allidx, groups, f"M10|{nm}|{s}")
        R["M10_L0_DIAGNOSTIC"][nm] = round(_auc(mm["oof_n"], mm["oof_p"]), 4)
    m11 = nested(g("L1", "A1"), g("L1", "F_e1"), allidx, groups, f"M11|{s}")
    t11 = np.full(n, np.nan)
    for f in m11["folds"]:
        t11[f["test"]] = f["tau"]
    v11, _ = apply_folds(m11, g("L1", "V")); b11, _ = apply_folds(m11, g("L1", "A1b"))
    sa11, sv11 = apply_folds(m11, g("L1", "S_A"))[0], apply_folds(m11, g("L1", "S_V"))[0]
    R["M11_F2_lowlevel"] = {"A1_vs_F_e1": round(_auc(m11["oof_n"], m11["oof_p"]), 4), "A1_vs_V": round(_auc(m11["oof_n"], v11), 4),
                            "matched_S_A_vs_S_V": round(_auc(sa11[mi], sv11[mi]), 4) if len(mi) else None,
                            "blur_fpr_increase": round(float(np.mean(b11 >= t11) - np.mean(m11["oof_n"] >= t11)), 4)}
    # M12: where the trace lives (crop-level OOF logits by crop texture tercile)
    R["M12"] = crop_texture_profile(m1, g("L1", "A1"), g("L1", "V"), X[f"L1|{s}|A1"][..., fam_slice(["T1"])])
    # permutation null (fixed modal C)
    Cmod = max(set(R["M1"]["C_by_fold"]), key=R["M1"]["C_by_fold"].count)
    R["M8_permutation"] = permutation_null(g("L1", "A1"), g("L1", "V"), groups, Cmod, n_perm, f"{s}")
    R["M8_permutation"]["C_fixed"] = Cmod
    R["_m1"], R["_m4"] = m1, m4
    log(f"[S] seed {s}: M1 {R['M1']['auc']} | M2a {R['M2a']['auc']} M2b {R.get('M2b', {}).get('auc')} M2c {R.get('M2c', {}).get('auc')} | "
        f"M4 Vn {R['M4_L2']['auc']} | M5 {R['M5']['primary_pixart_sd35']['auc']} | perm p {R['M8_permutation']['p']}")
    return R


def crop_texture_profile(m1, XA, XV, T1):
    """Crop-level out-of-fold logits of M1 by crop texture tercile (mean-of-patch gradient energy from T1, index 14 = mean residual,
    6/7 = tercile means). Descriptive only."""
    sa, sv = [], []
    for f in m1["folds"]:
        for X_, lst in ((XA, sa), (XV, sv)):
            te = f["test"]
            lst.append((te, f["model"].decision_function(X_[te].reshape(-1, X_.shape[-1])).reshape(len(te), -1)))
    n, c = XA.shape[0], XA.shape[1]
    A = np.full((n, c), np.nan); Vv = np.full((n, c), np.nan)
    for (te, v) in sa:
        A[te] = v
    for (te, v) in sv:
        Vv[te] = v
    tex = T1[..., 14]
    q = np.nanquantile(tex, [1 / 3, 2 / 3])
    out = {}
    for name, sel in (("low", tex <= q[0]), ("mid", (tex > q[0]) & (tex <= q[1])), ("high", tex > q[1])):
        out[name] = round(_auc(A[sel], Vv[sel]), 4)
    out["note"] = "crop-level AUC of M1 out-of-fold crop logits (A1 vs V) by residual-energy tercile: where the trace lives (descriptive)"
    return out


# ------------------------------------------------------------------------------------------------ criteria and verdict
def seed_criteria(R, n_matched):
    C = D.CRIT; out = {}
    out["L1"] = bool(R["M1"]["auc"] >= C["L1"]["min_auc"] and R["M1"]["auc_ci95"][0] >= C["L1"]["min_ci_lower"])
    if n_matched < C["L2"]["min_matchable_photos"] or "M2b" not in R:
        out["L2"] = "INCONCLUSIVE"
    elif R["M2c"]["auc"] > C["L2"]["max_kernel_control_auc"]:
        out["L2"] = "INCONCLUSIVE"
    else:
        out["L2"] = bool(R["M2b"]["auc"] >= C["L2"]["min_auc_matched"] and R["M2b"]["auc_ci95"][0] >= C["L2"]["min_ci_lower_matched"]
                         and R["M2a"]["auc"] >= C["L2"]["min_auc_original_on_matched"] and R["M3"]["fpr_increase"] <= C["L2"]["max_blur_fpr_increase"])
    out["L3"] = bool(R["M4_L2"]["auc"] >= C["L3"]["min_auc"] and R["M4_L2"]["auc_ci95"][0] >= C["L3"]["min_ci_lower"])
    p = R["M5"]["primary_pixart_sd35"]
    out["L4"] = bool(p["auc"] >= C["L4"]["min_auc"] and p["auc_ci95"][0] >= C["L4"]["min_ci_lower"] and p["tpr"] >= C["L4"]["min_tpr"] and p["fpr"] <= C["L4"]["max_fpr"])
    out["L5"] = bool(all(R["M6"][f"holdout_{d}"]["A1_vs_V"] >= C["L5"]["min_decoder_auc"] for d in ("vae_sdxl", "vae_pixart", "vae_sd35"))
                     and all(v["A1_vs_V"] >= C["L5"]["min_family_auc"] for v in R["M6f"].values()))
    out["L6"] = bool(all(v["auc"] >= C["L6"]["min_auc"] and v["fpr_increase"] <= C["L6"]["max_fpr_increase"] and v["fpr"] <= C["L6"]["max_abs_fpr"]
                         for v in R["M7"].values()))
    out["L7"] = bool(R["M8_permutation"]["p"] <= C["L7"]["alpha"])
    out["L8"] = bool(R["D8_only"] - R["M1"]["auc"] <= C["L8"]["max_d8_excess"])
    out["p"] = {"T1": R["M1"]["p_gt_half"], "T2": R.get("M2b", {}).get("p_gt_half", 1.0), "T3": R["M5"]["primary_pixart_sd35"]["p_gt_half"],
                "T4": R["M4_L2"]["p_gt_half"]}
    return out


def combine(sc):
    seeds = sorted(sc)
    crit = {}
    for k in ("L1", "L3", "L4", "L5", "L6", "L7", "L8"):
        crit[k] = all(sc[s][k] is True for s in seeds)
    l2 = [sc[s]["L2"] for s in seeds]
    crit["L2"] = "INCONCLUSIVE" if any(v == "INCONCLUSIVE" for v in l2) else all(v is True for v in l2)
    p = {h: max(sc[s]["p"][h] for s in seeds) for h in ("T1", "T2", "T3", "T4")}
    holm = M8.holm(p, 0.05)
    l2ok = crit["L2"] is True
    q = []
    if not crit["L5"]:
        q.append("DECODER-DEPENDENT")
    if not crit["L6"]:
        q.append("DEGRADATION-SENSITIVE")
    if crit["L1"] and l2ok and crit["L3"] and crit["L4"] and crit["L7"] and crit["L8"]:
        v = "TRACE SUPPORTED (pilot level)"
    elif crit["L1"] and l2ok and crit["L7"] and crit["L8"]:
        v = "TRACE PARTIAL"
    else:
        v = "TRACE NOT SUPPORTED"
        if crit["L1"] and crit["L2"] is False:
            q.append("SMOOTHNESS-CONFOUNDED")
        if not crit["L8"]:
            q.append("JPEG-CONFOUNDED")
        if crit["L2"] == "INCONCLUSIVE":
            q.append("INCONCLUSIVE CONTROL")
    failed = [k for k, x in crit.items() if x is not True]
    return {"verdict": v, "qualifiers": q, "criteria": crit, "failed": failed, "hypotheses": {"p_max_over_seeds": p, "holm": holm},
            "notes": ["a detected low-level trace does NOT automatically justify a production CNN", "no verdict states that a trace is generally useful",
                      "period-8 (D8) results are diagnostic evidence only, not proof of JPEG independence",
                      "no verdict approves a CNN, AEROBLADE, CP2 or Phase 3, or changes the 0.65 F2 gate"]}


def matching_report(recs, photos):
    m = np.array([bool(r and r["matched"]) for r in recs]); gens = np.array([p["gen"] for p in photos])
    hfA = np.array([r["hf_A1"] for r in recs]); hfV = np.array([r["hf_V"] for r in recs])
    sA = [r["sigma_A"] for r in recs if r["matched"]]; sV = [r["sigma_V"] for r in recs if r["matched"]]
    return {"matched": int(m.sum()), "unmatched": int((~m).sum()), "rate": round(float(m.mean()), 4),
            "by_generator": {g: {"matched": int(np.sum(m & (gens == g))), "of": int(np.sum(gens == g))} for g in K9.TRAIN_GENS},
            "unmatched_groups": [p["group"] for p, ok in zip(photos, m) if not ok],
            "selection_bias": {"hf_A1_matched_mean": round(float(hfA[m].mean()), 5) if m.any() else None,
                               "hf_A1_unmatched_mean": round(float(hfA[~m].mean()), 5) if (~m).any() else None,
                               "hf_V_matched_mean": round(float(hfV[m].mean()), 5) if m.any() else None,
                               "hf_V_unmatched_mean": round(float(hfV[~m].mean()), 5) if (~m).any() else None},
            "sigma_A": {"mean": round(float(np.mean(sA)), 3) if sA else None, "dist": {str(x): sA.count(x) for x in sorted(set(sA))}},
            "sigma_V": {"mean": round(float(np.mean(sV)), 3) if sV else None, "dist": {str(x): sV.count(x) for x in sorted(set(sV))}},
            "sigma_A_minus_sigma_V_mean": round(float(np.mean(np.array(sA) - np.array(sV))), 3) if sA else None}


def selection(out, S_photos, seeds=None, n_perm=D.N_PERM, log=print):
    seeds = seeds or D.SEEDS
    K9.guard(S_photos, "training", K9.TRAIN_GENS)
    if os.path.exists(os.path.join(out, "freeze.json")):
        fz = require_freeze(out)
        return fz, json.load(open(os.path.join(out, "S_results.json")))
    X, recs = load_set(out, "S", S_photos)
    groups = [p["group"] for p in S_photos]
    mr = matching_report(recs, S_photos)
    R = {"n_photos": len(S_photos), "matching": mr, "seeds": {}, "family_dims": D.family_dims()}
    sc, finals = {}, {}
    for s in seeds:
        Rs = analyse_seed(X, recs, S_photos, s, n_perm=n_perm, log=log)
        m1, m4 = Rs.pop("_m1"), Rs.pop("_m4")
        sc[s] = seed_criteria(Rs, mr["matched"])
        R["seeds"][s] = {"results": Rs, "criteria": sc[s]}
        ll = fam_slice(LL); allidx = np.arange(len(groups))
        fin = {}
        for name, lvl, mm in (("M1", "L1", m1), ("M4", "L2", m4)):
            C, _, _ = select_C(X[f"{lvl}|{s}|A1"][..., ll], X[f"{lvl}|{s}|V"][..., ll], allidx, groups, f"final|{name}|{s}")
            fin[name] = {"model": _fit(X[f"{lvl}|{s}|A1"][..., ll], X[f"{lvl}|{s}|V"][..., ll], C), "C": C, "level": lvl,
                         "tau": float(np.quantile(mm["oof_n"], 0.95))}
        finals[s] = fin
    V = combine(sc)
    R["combined"] = V
    _w(os.path.join(out, "S_results.json"), R); _w(os.path.join(out, "verdict.json"), V)
    os.makedirs(os.path.join(out, "models"), exist_ok=True)
    mp = os.path.join(out, "models", "final.pkl")
    with open(mp + ".tmp", "wb") as f:
        pickle.dump(finals, f, protocol=4)
    os.replace(mp + ".tmp", mp)
    freeze = {"config_sha256": D.config_sha256(), "S_results_sha256": _sha(os.path.join(out, "S_results.json")),
              "verdict_sha256": _sha(os.path.join(out, "verdict.json")), "final_models_sha256": _sha(mp), "seeds": seeds, "verdict": V["verdict"],
              "note": "written BEFORE any validation, FLUX or TGIF data were loaded; never retuned afterwards",
              "locked_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())}
    h = M8.write_lock(os.path.join(out, "freeze.json"), freeze)
    sp = os.path.join(out, "freeze.sha256")
    if not os.path.exists(sp):
        open(sp, "w").write(h)
    return require_freeze(out), R


def require_freeze(out):
    fz = M8.require_lock(os.path.join(out, "freeze.json"), os.path.join(out, "freeze.sha256"))
    assert fz["config_sha256"] == D.config_sha256(), "R3-D10-a config changed after the freeze"
    assert _sha(os.path.join(out, "S_results.json")) == fz["S_results_sha256"], "S_results.json changed after the freeze"
    assert _sha(os.path.join(out, "verdict.json")) == fz["verdict_sha256"], "verdict.json changed after the freeze"
    assert _sha(os.path.join(out, "models", "final.pkl")) == fz["final_models_sha256"], "frozen final models changed"
    return fz


# ------------------------------------------------------------------------------------------------ after the freeze
def evaluate_set(out, set_name, photos, label, log=print):
    fz = require_freeze(out)
    if set_name == "C":
        K9.guard(photos, "validation", K9.TRAIN_GENS)
    else:
        assert all(p["gen"] == K9.HELDOUT for p in photos)
    finals = pickle.load(open(os.path.join(out, "models", "final.pkl"), "rb"))
    X, recs = load_set(out, set_name, photos); ll = fam_slice(LL); n = len(photos)
    gens = np.array([p["gen"] for p in photos])
    R = {"label": label, "n_photos": n, "seeds": {}}
    for s in fz["seeds"]:
        fin = finals[s] if s in finals else finals[str(s)]
        m1, m4 = fin["M1"], fin["M4"]
        g = lambda lvl, t: X[f"{lvl}|{s}|{t}"][..., ll] if f"{lvl}|{s}|{t}" in X else None
        a1, v = score(m1["model"], g("L1", "A1")), score(m1["model"], g("L1", "V"))
        tau = np.full(n, m1["tau"])
        r = {"M1": metrics(a1, v, K9.PhotoBoot(n), tau, tau)}
        f = score(m1["model"], g("L1", "F_e1"))
        r["M5"] = {gn: metrics(a1[gens == gn], f[gens == gn], None, tau[gens == gn], tau[gens == gn]) for gn in sorted(set(gens))}
        if g("L1", "S_A") is not None:
            mi = np.where(~np.isnan(g("L1", "S_A")).any((1, 2)))[0]
            if len(mi):
                r["M2a"] = metrics(score(m1["model"], g("L1", "S_A")[mi]), score(m1["model"], g("L1", "S_V")[mi]), None)
        a4, v4 = score(m4["model"], g("L2", "A1")), score(m4["model"], g("L2", "V"))
        t4 = np.full(n, m4["tau"])
        r["M4_L2"] = metrics(a4, v4, None, t4, t4)
        if g("L3_blur0.8", "A1") is not None:
            r["M7"] = {}
            for c in D.L3_CONDS:
                an, vp = score(m4["model"], g(f"L3_{c}", "A1")), score(m4["model"], g(f"L3_{c}", "V"))
                r["M7"][c] = {"auc": round(_auc(an, vp), 4), "fpr": round(float(np.mean(an >= m4["tau"])), 4),
                              "fpr_increase": round(float(np.mean(an >= m4["tau"]) - np.mean(a4 >= m4["tau"])), 4)}
        R["seeds"][s] = r
        log(f"[{set_name}] seed {s}: M1 AUC {r['M1']['auc']} | M4 Vn {r['M4_L2']['auc']} ({label})")
    _w(os.path.join(out, f"{set_name}_results.json"), R)
    return R


def evaluate_E(out, E_photos, raw, log=print):
    """TGIF sd2 (exploratory, isolated): global A vs edited score with the frozen M1, and LOCAL inconsistency = crop logits inside vs
    outside the edit mask of the edited image (when the mask file is available)."""
    fz = require_freeze(out)
    finals = pickle.load(open(os.path.join(out, "models", "final.pkl"), "rb")); ll = fam_slice(LL)
    R = {"label": "EXPLORATORY: TGIF sd2 global and local (mask) analysis; sdxl-fr and ps-sp never used", "n_photos": len(E_photos), "seeds": {}}
    for s in fz["seeds"]:
        m1 = (finals[s] if s in finals else finals[str(s)])["M1"]
        by = {}
        for v in sorted({p["variant"] for p in E_photos}):
            ga, gf, inside, outside = [], [], [], []
            for p in [q for q in E_photos if q["variant"] == v]:
                A, Fi = K9.load(raw, p["A"]), K9.load(raw, p["F"])
                if A.shape != Fi.shape:
                    continue
                pos = D.crop_positions(*A.shape[:2], p["group"], s, n=16)
                ca = np.stack([_vec(c) for c in D.crops(A, pos)])[..., ll]; cf = np.stack([_vec(c) for c in D.crops(Fi, pos)])[..., ll]
                la, lf = m1["model"].decision_function(ca), m1["model"].decision_function(cf)
                ga.append(la.mean()); gf.append(lf.mean())
                mp = p.get("mask") and os.path.join(raw, p["mask"])
                if mp and os.path.exists(mp):
                    M = K9.load(raw, p["mask"])[..., 0] > 127
                    for (y, x), l in zip(pos, lf):
                        fr = M[y:y + 256, x:x + 256].mean()
                        (inside if fr > 0.5 else outside if fr < 0.05 else []).append(l)
            by[v] = {"global_auc": round(_auc(np.array(ga), np.array(gf)), 4) if ga else None, "n": len(ga),
                     "local_inside_vs_outside_auc": round(_auc(np.array(outside), np.array(inside)), 4) if inside and outside else None,
                     "crops_inside": len(inside), "crops_outside": len(outside)}
        R["seeds"][s] = by
    _w(os.path.join(out, "E_results.json"), R)
    return R


def report(out, extra=None):
    fz = require_freeze(out)
    L = lambda f: json.load(open(os.path.join(out, f))) if os.path.exists(os.path.join(out, f)) else None
    rep = {"config_sha256": D.config_sha256(), "status": D.CONFIG["status"], "freeze": fz, "verdict": L("verdict.json"), "S": L("S_results.json"),
           "C": L("C_results.json"), "X": L("X_results.json"), "E": L("E_results.json"), "E_failed": L("E_failed.json"), **(extra or {})}
    _w(os.path.join(out, "r3d10a_report.json"), rep)
    V, S = rep["verdict"], rep["S"]
    md = ["# R3-D10-a low-level trace investigation: results (EXPLORATORY, supporting)", "", f"config `{rep['config_sha256']}`", "",
          f"**VERDICT (S, nested): {V['verdict']}** {V['qualifiers']} | failed: {V['failed']}", ""] + [f"- {n}" for n in V["notes"]]
    md += ["", f"Holm: {V['hypotheses']['holm']}", "", f"Matching: {S['matching']}", ""]
    for s, r in S["seeds"].items():
        x = r["results"]
        md.append(f"- seed {s}: criteria {{{', '.join(f'{k}: {v}' for k, v in r['criteria'].items() if k != 'p')}}}")
        md.append(f"  - M1 {x['M1']} | M2a {x['M2a']} | M2b {x.get('M2b')} | M2c {x.get('M2c')} | M3 {x['M3']}")
        md.append(f"  - M4 Vn {x['M4_L2']} | M4 Vg {x['M4_L2g']['auc']} | M5 {x['M5']} | M6 {x['M6']} | M6f {x['M6f']}")
        md.append(f"  - M7 {x['M7']} | M8 {x['M8_permutation']} | D8 {x['D8_only']} | M9 {x['M9']} | M10 {x['M10_L0_DIAGNOSTIC']} | M11 {x['M11_F2_lowlevel']} | M12 {x['M12']}")
    for k in ("C", "X", "E"):
        if rep.get(k):
            md += ["", f"## {k}: {rep[k]['label']}", "", json.dumps(rep[k]["seeds"])[:3000]]
    open(os.path.join(out, "R3D10A_REPORT.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    return rep
