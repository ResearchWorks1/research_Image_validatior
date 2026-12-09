"""Smoothness-matched pilot, STAGE S0 (approved 2026-11-30): CPU investigation on EXISTING STORED DATA ONLY.

Scope (user decision 2):
  * S photos only (119 training-split pairs: SDXL 46, PixArt 39, SD3.5 34). The 28 reserved test candidates are never loaded:
    every image is read by exact member name from the S manifest rows, and a guard asserts split == "training".
    Validation (C) and FLUX (X) are not used.
  * No new images, no detector training, no change to any stored file (everything under data/incoming is read-only).
  * Inputs: run-3 manifests and stored images (for gate-policy statistics), the stored AAWF-F1 17 condition measurements,
    the stored CLIP features (semantic proxy), and the stored AAWF-F2 out-of-fold detector scores.
  * The only models fitted are the diagnostic probes/propensity models of the shortcut-probe method (logistic regression on
    image statistics, photo-grouped out-of-fold); no detector is (re)trained.

Outputs: data/s0_smoothness/s0_results.json, s0_results.txt, s0_per_photo.csv; figures in reports/figures/s0_smoothness/.
"""
import csv, hashlib, io, json, sys, tarfile, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "r3d9"))
sys.path.insert(0, str(ROOT / "experiments" / "r3d8"))
from ai_detection_module.data import probe as PR  # noqa: E402  (statistics + matched policy of the gate method)

INC = ROOT / "data" / "incoming"
RUN3 = INC / "run3_validation"
F1 = INC / "aawf_fusion_p1"
F2 = INC / "aawf_fusion_p2"
OUT = ROOT / "data" / "s0_smoothness"
FIG = ROOT / "reports" / "figures" / "s0_smoothness"
TRAIN_GENS = ["pixart_sigma_512", "sd35_medium", "sdxl_base_1_0"]
GEN_LABEL = {"pixart_sigma_512": "PixArt-Σ", "sd35_medium": "SD3.5-medium", "sdxl_base_1_0": "SDXL"}
MEAS = ["log_lap_var", "log_tenengrad", "hf_ratio", "immerkaer_sigma", "log_blockiness", "dct_ac_zero_frac", "log_dct_hf_mean",
        "resample_peak_rows", "resample_peak_cols", "mscn_std", "mscn_kurt", "mscn_h_mean", "mscn_h_std", "mscn_v_mean", "mscn_v_std",
        "mscn_d_mean", "mscn_d_std"]
MATCH = ["log_lap_var", "log_tenengrad", "hf_ratio"]                      # pre-registered matching family (proposal §2)
HELD = [m for m in MEAS if m not in MATCH]                               # held-out families, never used for matching
GATE_STATS = PR.FEATURES
SEEDS = [0, 1, 2]
B = 2000
DETS = {"R1": "CLIP-F2", "R2": "DINOv2-F2", "RF": "F2 robust fixed fusion", "F1M5": "F1 fixed fusion"}


# ------------------------------------------------------------------------------------------------ helpers
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def auc(neg, pos, w_neg=None, w_pos=None):
    neg, pos = np.asarray(neg, float), np.asarray(pos, float)
    w_neg = np.ones(len(neg)) if w_neg is None else np.asarray(w_neg, float)
    w_pos = np.ones(len(pos)) if w_pos is None else np.asarray(w_pos, float)
    M = (pos[None, :] > neg[:, None]) + 0.5 * (pos[None, :] == neg[:, None])
    return float(w_neg @ M @ w_pos / (w_neg.sum() * w_pos.sum()))


def boot_ci(fn, n, B=B, seed=0):
    rng = np.random.default_rng(seed)
    v = np.array([fn(rng.integers(0, n, n)) for _ in range(B)])
    v = v[np.isfinite(v)]
    return [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)] if len(v) else [None, None]


def r4(x):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), 4)


def grouped_oof_logit(X, y, groups, seed=0, C=1.0):
    """Shortcut-probe method: StandardScaler + LogisticRegression, GroupKFold(5) by source photo, out-of-fold scores."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    s = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, groups):
        m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000)).fit(X[tr], y[tr])
        s[te] = m.decision_function(X[te])
    return s


def probe(X, y, groups):
    s = grouped_oof_logit(X, y, groups)
    a = auc(s[y == 0], s[y == 1])
    # photo bootstrap: both images of a photo move together
    ug = np.unique(groups); idx = {g: np.where(groups == g)[0] for g in ug}

    def f(b):
        take = np.concatenate([idx[ug[i]] for i in b])
        return auc(s[take][y[take] == 0], s[take][y[take] == 1])
    return {"auc": r4(a), "ci95": boot_ci(f, len(ug), B=1000)}


# ------------------------------------------------------------------------------------------------ data
def s_photos():
    import aawf_r3d9.core as K9
    with tarfile.open(RUN3 / "work_state_gpu.tar") as t:
        G = {m.name: t.extractfile(m).read() for m in t if m.isfile() and m.name.startswith("manifests/")}
    man = [json.loads(l) for l in G["manifests/f2_pilot_manifest.jsonl"].decode().splitlines() if l.strip()]
    vae = [json.loads(l) for l in G["manifests/f2_vae_control.jsonl"].decode().splitlines() if l.strip()]
    S, _, _ = K9.partition(K9.photos_from_manifests(man, vae))
    K9.guard(S, "training", TRAIN_GENS)
    assert len(S) == 119
    fr = {r["sample_id"]: r for r in man}
    for p in S:
        r = fr[p["sid"]["F"]]
        p.update({"coco_id": r["coco_id"], "clip_qc_s_own": r.get("clip_qc_s_own"), "resize_factor": r.get("resize_factor"),
                  "steps": r["params"].get("num_inference_steps"), "guidance": r["params"].get("guidance_scale"),
                  "gen_w": r.get("gen_width"), "gen_h": r.get("gen_height")})
        assert r["split"] == "training" and fr[p["sid"]["A"]]["split"] == "training"
    return S


def read_images(S):
    """Exact-member reads of the S images only (A from the sources tar, F from the generator tar)."""
    want = {}
    for i, p in enumerate(S):
        want.setdefault("f2_pilot_sources", {})[Path(p["A"]).name] = (i, "A")
        rel = p["F"].split("/", 2)[2]                                    # f2/<gen>/<split>/<file> -> <split>/<file>
        want.setdefault(f"f2_pilot_{p['gen']}", {})[rel] = (i, "F")
    imgs = {}
    from PIL import Image
    for tname, members in want.items():
        with tarfile.open(RUN3 / "datasets" / f"{tname}.tar") as t:
            names = set(t.getnames())
            for mname, key in members.items():
                cand = mname if mname in names else next(n for n in names if n.endswith("/" + mname) or n == mname)
                assert "testing_candidate" not in cand and "validation" not in cand, cand
                with Image.open(io.BytesIO(t.extractfile(cand).read())) as im:
                    imgs[key] = np.asarray(im.convert("RGB"))
    return imgs


def gate_policy_stats(S, imgs, seed=0):
    """The gate's 10 statistics under its `matched` policy, recomputed on S images only (fixed rng; S-only, NOT the gate)."""
    rng = np.random.default_rng(seed)
    A = np.zeros((len(S), len(GATE_STATS))); F = np.zeros_like(A)
    for i in range(len(S)):
        A[i] = PR.features(PR.matched(imgs[(i, "A")], rng))
        F[i] = PR.features(PR.matched(imgs[(i, "F")], rng))
    return A, F


def stored():
    m = np.load(F1 / "features" / "S" / "clean__meas.npz")
    meas = {"A": m["A"].astype(float), "F": m["F"].astype(float)}
    clip_cos = []
    for s in SEEDS:
        z = np.load(F1 / "features" / "S" / f"clean__s{s}.npz")
        a = z["clip|Vg|A"].astype(float); f = z["clip|Vg|F"].astype(float)
        clip_cos.append((a * f).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(f, axis=1))
    det = {d: {"A": [], "F": []} for d in DETS}
    for s in SEEDS:
        z = np.load(F2 / "S" / f"flat_s{s}.npz")
        cl = z["cond"] == "clean"
        pos, y = z["pos"][cl], z["y"][cl]
        for d in DETS:
            sc = z[f"scores|{d}"][cl]
            a = np.full(119, np.nan); f = np.full(119, np.nan)
            a[pos[y == 0]] = sc[y == 0]; f[pos[y == 1]] = sc[y == 1]
            assert np.isfinite(a).all() and np.isfinite(f).all()
            det[d]["A"].append(a); det[d]["F"].append(f)
    return meas, np.mean(clip_cos, 0), {d: {k: np.array(v) for k, v in dd.items()} for d, dd in det.items()}


# ------------------------------------------------------------------------------------------------ analyses
def smoothness_index(meas):
    """Composite smoothness index on the matching family: mean of features standardised on the AUTHENTIC distribution.
    Higher = more fine detail (sharper)."""
    mu = meas["A"][:, [MEAS.index(m) for m in MATCH]].mean(0)
    sd = meas["A"][:, [MEAS.index(m) for m in MATCH]].std(0)
    zz = lambda X: ((X[:, [MEAS.index(m) for m in MATCH]] - mu) / sd).mean(1)
    return zz(meas["A"]), zz(meas["F"])


def distributions(S, meas, gA, gF):
    gens = np.array([p["gen"] for p in S])
    out = {}
    for src, A, F, names in (("measures_full_image", meas["A"], meas["F"], MEAS), ("gate_policy_S_only", gA, gF, GATE_STATS)):
        rows = {}
        for j, nm in enumerate(names):
            if src == "gate_policy_S_only" and nm in ("width", "height", "log_pixels", "aspect"):
                continue
            r = {"A_median": r4(np.median(A[:, j])), "F_median": r4(np.median(F[:, j])),
                 "single_feature_auc": r4(max(auc(A[:, j], F[:, j]), 1 - auc(A[:, j], F[:, j]))),
                 "direction": "F lower" if np.median(F[:, j]) < np.median(A[:, j]) else "F higher",
                 "frac_pairs_F_gt_A": r4(np.mean(F[:, j] > A[:, j]))}
            for g in TRAIN_GENS:
                k = gens == g
                r[GEN_LABEL[g]] = {"A_median": r4(np.median(A[k, j])), "F_median": r4(np.median(F[k, j])),
                                   "auc": r4(max(auc(A[k, j], F[k, j]), 1 - auc(A[k, j], F[k, j]))), "frac_F_gt_A": r4(np.mean(F[k, j] > A[k, j]))}
            rows[nm] = r
        out[src] = rows
    return out


def probes(S, meas, gA, gF):
    gens = np.array([p["gen"] for p in S])
    n = len(S)
    y = np.r_[np.zeros(n), np.ones(n)]; grp = np.r_[np.arange(n), np.arange(n)]
    sel = lambda names: [MEAS.index(m) for m in names]
    X_all = np.r_[meas["A"], meas["F"]]
    res = {"gate_10_stats_matched_policy_S_only": probe(np.r_[gA, gF], y, grp),
           "matching_family_3": probe(X_all[:, sel(MATCH)], y, grp),
           "held_out_14_measures": probe(X_all[:, sel(HELD)], y, grp),
           "held_out_14_plus_gate_colour": probe(np.c_[X_all[:, sel(HELD)], np.r_[gA, gF][:, 7:10]], y, grp),
           "all_17_measures": probe(X_all, y, grp)}
    per = {}
    for g in TRAIN_GENS:
        k = np.r_[gens == g, gens == g]
        per[GEN_LABEL[g]] = {"gate_10_stats_S_only": probe(np.r_[gA, gF][k], y[k], grp[k]),
                             "held_out_14": probe(X_all[k][:, sel(HELD)], y[k], grp[k])}
    res["per_generator"] = per
    # entanglement: how well the held-out families predict the matching index (authentic + AI pooled)
    sA, sF = smoothness_index(meas)
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import GroupKFold, cross_val_predict
    pred = cross_val_predict(RidgeCV(alphas=np.logspace(-2, 3, 12)), (X_all[:, sel(HELD)] - X_all[:, sel(HELD)].mean(0)) / X_all[:, sel(HELD)].std(0),
                             np.r_[sA, sF], groups=grp, cv=GroupKFold(5))
    res["held_out_predicts_smoothness_R2_oof"] = r4(1 - np.sum((np.r_[sA, sF] - pred) ** 2) / np.sum((np.r_[sA, sF] - np.r_[sA, sF].mean()) ** 2))
    corr = {m: r4(np.corrcoef(np.r_[sA, sF], X_all[:, MEAS.index(m)])[0, 1]) for m in HELD}
    res["held_out_corr_with_smoothness_index"] = corr
    return res


def paired_acc(det_A, det_F, idx):
    """P(score_F > score_A) within pairs idx, mean over seeds."""
    return float(np.mean([(det_F[s][idx] > det_A[s][idx]).mean() for s in range(len(SEEDS))]))


def pooled_auc(det_A, det_F, ia, iF, wa=None, wf=None):
    return float(np.mean([auc(det_A[s][ia], det_F[s][iF], wa, wf) for s in range(len(SEEDS))]))


def matching(S, meas, det, clip_cos):
    gens = np.array([p["gen"] for p in S]); n = len(S)
    sA, sF = smoothness_index(meas)
    gap = sF - sA                                   # > 0: AI image sharper than its own source (discordant with the shortcut)
    disc = np.where(gap >= 0)[0]; conc = np.where(gap < 0)[0]
    res = {"smoothness_index": "mean of authentic-standardised log_lap_var, log_tenengrad, hf_ratio (higher = sharper)",
           "gap_F_minus_A": {"median": r4(np.median(gap)), "q10": r4(np.percentile(gap, 10)), "q90": r4(np.percentile(gap, 90))},
           "n_discordant_pairs (F as sharp or sharper than A)": int(len(disc)), "n_concordant": int(len(conc)),
           "discordant_by_generator": {GEN_LABEL[g]: f"{int((gens[disc] == g).sum())}/{int((gens == g).sum())}" for g in TRAIN_GENS}}
    # (1) within-pair accuracy of the stored detectors on discordant vs concordant pairs
    wp = {}
    for d, nm in DETS.items():
        a, f = det[d]["A"], det[d]["F"]
        r = {"all_pairs": r4(paired_acc(a, f, np.arange(n))), "concordant": r4(paired_acc(a, f, conc)),
             "discordant": r4(paired_acc(a, f, disc)) if len(disc) else None}
        if len(disc) >= 3:
            rng = np.random.default_rng(0); vals = []
            for _ in range(B):
                bd = rng.choice(disc, len(disc)); bc = rng.choice(conc, len(conc))
                vals.append(paired_acc(a, f, bd) - paired_acc(a, f, bc))
            r["discordant_minus_concordant"] = r4(r["discordant"] - r["concordant"])
            r["diff_ci95"] = [r4(np.percentile(vals, 2.5)), r4(np.percentile(vals, 97.5))]
        wp[nm] = r
    res["within_pair_accuracy"] = wp
    # (2) correlation of detector margin with the smoothness gap (within pair)
    res["spearman_detector_margin_vs_gap"] = {}
    from scipy.stats import spearmanr
    for d, nm in DETS.items():
        marg = np.mean([det[d]["F"][s] - det[d]["A"][s] for s in range(3)], 0)
        rho, p = spearmanr(marg, gap)
        res["spearman_detector_margin_vs_gap"][nm] = {"rho": r4(rho), "p": r4(p)}
    # (3) propensity overlap on the matching family (cross-photo)
    X = np.r_[meas["A"], meas["F"]][:, [MEAS.index(m) for m in MATCH]]
    y = np.r_[np.zeros(n), np.ones(n)]; grp = np.r_[np.arange(n), np.arange(n)]
    lg = grouped_oof_logit(X, y, grp)
    e = 1 / (1 + np.exp(-lg))
    eA, eF = e[:n], e[n:]
    w = e * (1 - e); wA, wF = w[:n], w[n:]
    ess = lambda ww: float(ww.sum() ** 2 / (ww ** 2).sum())
    res["propensity"] = {"auc_matching_family_oof": r4(auc(lg[:n], lg[n:])),
                         "eA_median": r4(np.median(eA)), "eF_median": r4(np.median(eF)),
                         "frac_A_in_common_support": r4(np.mean((eA >= eF.min()) & (eA <= eF.max()))),
                         "frac_F_in_common_support": r4(np.mean((eF >= eA.min()) & (eF <= eA.max()))),
                         "overlap_weight_ESS_A": r4(ess(wA)), "overlap_weight_ESS_F": r4(ess(wF))}
    ow = {}
    for d, nm in DETS.items():
        a, f = det[d]["A"], det[d]["F"]
        ow[nm] = {"unweighted_auc": r4(pooled_auc(a, f, np.arange(n), np.arange(n))),
                  "overlap_weighted_auc": r4(pooled_auc(a, f, np.arange(n), np.arange(n), wA, wF))}
    res["overlap_weighted_auc"] = ow
    # (4) caliper 1:1 nearest-neighbour matching on logit propensity, without replacement, cross-photo allowed
    cal = 0.2 * np.std(lg)
    order = np.argsort(-np.abs(lg[n:] - np.median(lg[:n])))      # hardest AI images first
    usedA, pairs = set(), []
    for j in order:
        dists = np.abs(lg[:n] - lg[n + j]); dists[list(usedA)] = np.inf
        i = int(np.argmin(dists))
        if dists[i] <= cal:
            usedA.add(i); pairs.append((i, j))
    ia = np.array([p[0] for p in pairs], int); iF = np.array([p[1] for p in pairs], int)
    m = {"caliper_logit": r4(cal), "n_matched_pairs": len(pairs), "same_photo_pairs": int(np.sum(ia == iF)),
         "matched_by_generator_of_F": {GEN_LABEL[g]: int((gens[iF] == g).sum()) for g in TRAIN_GENS}}
    if len(pairs) >= 10:
        Xm = np.r_[meas["A"][ia], meas["F"][iF]]; ym = np.r_[np.zeros(len(ia)), np.ones(len(iF))]
        gm = np.r_[ia, iF]          # groups by source photo (a photo's A and F share a group even when not paired)
        m["matching_family_probe_on_matched (circular)"] = probe(Xm[:, [MEAS.index(k) for k in MATCH]], ym, gm)
        m["held_out_probe_on_matched"] = probe(Xm[:, [MEAS.index(k) for k in HELD]], ym, gm)
        m["detector_auc_on_matched"] = {nm: r4(pooled_auc(det[d]["A"], det[d]["F"], ia, iF)) for d, nm in DETS.items()}
        m["detector_auc_on_matched_ci95"] = {}
        for d, nm in DETS.items():
            m["detector_auc_on_matched_ci95"][nm] = boot_ci(lambda b: pooled_auc(det[d]["A"], det[d]["F"], ia[b], iF[b]), len(ia), B=1000)
    res["caliper_matching"] = m
    # (5) new-shortcut and semantic checks: are sharp (discordant) AI images different in other respects?
    if len(disc) >= 5:
        Fh = meas["F"][:, [MEAS.index(k) for k in HELD]]
        res["discordant_vs_concordant_F"] = {
            "held_out_measures_single_auc": {k: r4(max(auc(Fh[conc, i], Fh[disc, i]), 1 - auc(Fh[conc, i], Fh[disc, i]))) for i, k in enumerate(HELD)},
            "clip_A_F_cosine_median": {"discordant": r4(np.median(clip_cos[disc])), "concordant": r4(np.median(clip_cos[conc]))},
            "clip_caption_score_median (clip_qc_s_own)": {
                "discordant": r4(np.median([S[i]["clip_qc_s_own"] for i in disc])),
                "concordant": r4(np.median([S[i]["clip_qc_s_own"] for i in conc]))}}
    from scipy.stats import spearmanr as sp
    res["semantic"] = {"clip_A_F_cosine_median": r4(np.median(clip_cos)),
                       "spearman_gap_vs_clip_A_F_cosine": r4(sp(gap, clip_cos)[0]),
                       "spearman_gap_vs_caption_score": r4(sp(gap, [p["clip_qc_s_own"] for p in S])[0])}
    rf = np.array([p["resize_factor"] or 1.0 for p in S])
    res["generator_settings"] = {GEN_LABEL[g]: {"steps": sorted({p["steps"] for p in S if p["gen"] == g}),
                                                "guidance": sorted({p["guidance"] for p in S if p["gen"] == g}),
                                                "resize_factor_median": r4(np.median(rf[gens == g])),
                                                "median_gap": r4(np.median(gap[gens == g]))} for g in TRAIN_GENS}
    return res, sA, sF, gap, eA, eF


EXT = ["log_lap_var", "log_tenengrad", "hf_ratio", "immerkaer_sigma", "mscn_std", "log_dct_hf_mean"]   # sensitivity: + noise level / MSCN
WEAK = ["log_blockiness", "resample_peak_rows", "resample_peak_cols", "mscn_kurt", "mscn_h_mean", "mscn_v_mean", "mscn_d_mean"]


def matching_extended(S, meas, det, gA, gF):
    """Sensitivity (added after the first S0 pass showed the 14 'held-out' measures are themselves smoothness proxies, R2 0.91):
    caliper matching on an EXTENDED family that also contains noise level and MSCN spread; evaluated with the weakly
    smoothness-correlated measures + the gate colour statistics (sat_mean, val_mean, val_std)."""
    gens = np.array([p["gen"] for p in S]); n = len(S)
    X = np.r_[meas["A"], meas["F"]][:, [MEAS.index(m) for m in EXT]]
    y = np.r_[np.zeros(n), np.ones(n)]; grp = np.r_[np.arange(n), np.arange(n)]
    lg = grouped_oof_logit(X, y, grp)
    cal = 0.2 * np.std(lg)
    order = np.argsort(-np.abs(lg[n:] - np.median(lg[:n])))
    usedA, pairs = set(), []
    for j in order:
        d = np.abs(lg[:n] - lg[n + j]); d[list(usedA)] = np.inf
        i = int(np.argmin(d))
        if d[i] <= cal:
            usedA.add(i); pairs.append((i, j))
    ia = np.array([q[0] for q in pairs], int); iF = np.array([q[1] for q in pairs], int)
    res = {"family": EXT, "evaluation_family": WEAK + ["gate sat_mean", "gate val_mean", "gate val_std"],
           "propensity_auc_oof": r4(auc(lg[:n], lg[n:])), "caliper_logit": r4(cal), "n_matched_pairs": len(pairs),
           "matched_by_generator_of_F": {GEN_LABEL[g]: int((gens[iF] == g).sum()) for g in TRAIN_GENS}}
    if len(pairs) >= 10:
        Xm = np.r_[meas["A"][ia], meas["F"][iF]]; ym = np.r_[np.zeros(len(ia)), np.ones(len(iF))]; gm = np.r_[ia, iF]
        Gm = np.r_[gA[ia], gF[iF]]
        res["extended_family_probe_on_matched (circular)"] = probe(Xm[:, [MEAS.index(k) for k in EXT]], ym, gm)
        res["all_17_measures_probe_on_matched"] = probe(Xm, ym, gm)
        res["weak_plus_colour_probe_on_matched"] = probe(np.c_[Xm[:, [MEAS.index(k) for k in WEAK]], Gm[:, 7:10]], ym, gm)
        res["gate_10_stats_probe_on_matched"] = probe(Gm, ym, gm)
        res["detector_auc_on_matched"] = {nm: r4(pooled_auc(det[d]["A"], det[d]["F"], ia, iF)) for d, nm in DETS.items()}
        res["detector_auc_on_matched_ci95"] = {nm: boot_ci(lambda b: pooled_auc(det[d]["A"], det[d]["F"], ia[b], iF[b]), len(ia), B=1000)
                                               for d, nm in DETS.items()}
    # unmatched reference for the weak family
    res["weak_plus_colour_probe_unmatched"] = probe(np.c_[np.r_[meas["A"], meas["F"]][:, [MEAS.index(k) for k in WEAK]], np.r_[gA, gF][:, 7:10]], y, grp)
    return res


def candidate_model(S, sA, sF):
    """Rough S1 sizing: candidate smoothness ~ N(mu_i, sd_res^2), mu_i = per-generator regression of F index on A index
    (content-driven part), sd_res = residual SD (an UPPER bound for seed-to-seed spread: it also contains prompt variation).
    P(best of K within caliper |s_cand - s_A| <= c). Sensitivity with sd_seed = 0.5 sd_res and 0.25 sd_res."""
    from scipy.stats import norm
    gens = np.array([p["gen"] for p in S])
    out = {}
    for g in TRAIN_GENS:
        k = gens == g
        b = np.polyfit(sA[k], sF[k], 1); mu = np.polyval(b, sA[k]); sd = float(np.std(sF[k] - mu, ddof=2))
        rows = {"slope": r4(b[0]), "intercept": r4(b[1]), "sd_res": r4(sd), "median_needed_shift": r4(np.median(sA[k] - mu))}
        for frac in (1.0, 0.5, 0.25):
            s = sd * frac
            for c in (0.25, 0.5):
                for K in (4, 8, 16):
                    p1 = norm.cdf((sA[k] + c - mu) / s) - norm.cdf((sA[k] - c - mu) / s)
                    rows[f"sdseed={frac}sd_res|caliper={c}|K={K}"] = r4(np.mean(1 - (1 - p1) ** K))
        out[GEN_LABEL[g]] = rows
    return out


def figures(S, meas, gA, gF, sA, sF, gap, eA, eF, det):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#888",
                         "axes.grid": True, "grid.color": "#e6e6e6", "savefig.dpi": 160, "savefig.bbox": "tight"})
    BLUE, ORANGE, GREEN, INK = "#257de0", "#f47230", "#00b894", "#222"
    FIG.mkdir(parents=True, exist_ok=True)
    gens = np.array([p["gen"] for p in S])
    # 1 distributions of the three matching statistics + index, A vs F per generator
    fig, axs = plt.subplots(1, 4, figsize=(11, 3.0))
    items = [(meas["A"][:, MEAS.index(m)], meas["F"][:, MEAS.index(m)], m) for m in MATCH] + [(sA, sF, "smoothness index (higher = sharper)")]
    for ax, (a, f, nm) in zip(axs, items):
        pos = []
        for gi, g in enumerate(TRAIN_GENS):
            k = gens == g
            bp = ax.boxplot([a[k], f[k]], positions=[gi * 3, gi * 3 + 1], widths=0.7, patch_artist=True, showfliers=False)
            for patch, col in zip(bp["boxes"], (BLUE, ORANGE)):
                patch.set_facecolor(col); patch.set_alpha(0.75); patch.set_edgecolor("white")
            for med in bp["medians"]:
                med.set_color(INK)
            pos.append(gi * 3 + 0.5)
        ax.set_xticks(pos, [GEN_LABEL[g] for g in TRAIN_GENS], fontsize=7)
        ax.set_title(nm, loc="left", fontsize=8, color=INK)
    axs[0].legend([plt.Rectangle((0, 0), 1, 1, fc=BLUE), plt.Rectangle((0, 0), 1, 1, fc=ORANGE)], ["authentic (A)", "AI (F2)"], fontsize=7, loc="lower left")
    fig.suptitle("S0: matching-family smoothness statistics, 119 development pairs (stored AAWF-F1 measurements, clean)", x=0.01, ha="left", fontsize=9)
    fig.savefig(FIG / "s0_smoothness_distributions.png"); plt.close(fig)
    # 2 within-pair gap vs CLIP margin
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    marg = np.mean([det["R1"]["F"][s] - det["R1"]["A"][s] for s in range(3)], 0)
    for gi, (g, col, mk) in enumerate(zip(TRAIN_GENS, (BLUE, GREEN, ORANGE), ("o", "s", "D"))):
        k = gens == g
        ax.scatter(gap[k], marg[k], s=22, color=col, marker=mk, edgecolor="white", linewidth=1, label=GEN_LABEL[g], zorder=3)
    ax.axvline(0, color=INK, lw=1, ls="--"); ax.axhline(0, color=INK, lw=1, ls=":")
    ax.set_xlabel("smoothness gap, AI − its source photo (≥ 0: AI as sharp or sharper)")
    ax.set_ylabel("CLIP-F2 margin, score(AI) − score(source)\n(out-of-fold, mean of 3 seeds)")
    ax.set_title("Within-pair: does CLIP's margin depend on the smoothness gap?", loc="left", fontsize=9, color=INK)
    ax.legend(fontsize=7, loc="upper right")
    fig.savefig(FIG / "s0_gap_vs_clip_margin.png"); plt.close(fig)
    # 3 propensity overlap
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    bins = np.linspace(0, 1, 26)
    ax.hist(eA, bins=bins, color=BLUE, alpha=0.75, label="authentic", edgecolor="white")
    ax.hist(eF, bins=bins, color=ORANGE, alpha=0.6, label="AI (F2)", edgecolor="white")
    ax.set_xlabel("out-of-fold propensity P(AI | log_lap_var, log_tenengrad, hf_ratio)"); ax.set_ylabel("images")
    ax.set_title("Overlap of smoothness propensity (cross-photo matching feasibility)", loc="left", fontsize=9, color=INK)
    ax.legend(fontsize=7)
    fig.savefig(FIG / "s0_propensity_overlap.png"); plt.close(fig)


def main():
    t0 = time.time()
    S = s_photos()
    inputs = {"work_state_gpu.tar": sha(RUN3 / "work_state_gpu.tar"),
              "f1_clean__meas.npz": sha(F1 / "features" / "S" / "clean__meas.npz"),
              **{f"f2_flat_s{s}.npz": sha(F2 / "S" / f"flat_s{s}.npz") for s in SEEDS},
              **{f"f1_clean__s{s}.npz": sha(F1 / "features" / "S" / f"clean__s{s}.npz") for s in SEEDS},
              **{f"{t}.tar": sha(RUN3 / "datasets" / f"{t}.tar") for t in ["f2_pilot_sources"] + [f"f2_pilot_{g}" for g in TRAIN_GENS]}}
    imgs = read_images(S)
    gA, gF = gate_policy_stats(S, imgs)
    meas, clip_cos, det = stored()
    R = {"stage": "S0 (approved 2026-11-30): stored data only, CPU; no images generated, no detector trained",
         "photos": {"n": len(S), "by_generator": {GEN_LABEL[g]: sum(p["gen"] == g for p in S) for g in TRAIN_GENS},
                    "splits_loaded": sorted({p["split"] for p in S}), "test_candidates_loaded": 0, "validation_loaded": 0, "flux_loaded": 0},
         "inputs_sha256": inputs, "matching_family": MATCH, "held_out_families": HELD}
    R["distributions"] = distributions(S, meas, gA, gF)
    R["probes"] = probes(S, meas, gA, gF)
    R["matching"], sA, sF, gap, eA, eF = matching(S, meas, det, clip_cos)
    R["matching_extended_sensitivity"] = matching_extended(S, meas, det, gA, gF)
    R["s1_candidate_sizing_model"] = candidate_model(S, sA, sF)
    figures(S, meas, gA, gF, sA, sF, gap, eA, eF, det)
    R["runtime_s"] = round(time.time() - t0, 1)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "s0_results.json").write_text(json.dumps(R, indent=1, default=str), encoding="utf-8")
    with open(OUT / "s0_per_photo.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["pos", "group", "generator", "smooth_idx_A", "smooth_idx_F", "gap_F_minus_A", "propensity_A", "propensity_F",
                    "clip_cos_A_F", "caption_score_F", "resize_factor"] + [f"{d}_margin_mean3" for d in DETS])
        for i, p in enumerate(S):
            w.writerow([i, p["group"], p["gen"], r4(sA[i]), r4(sF[i]), r4(gap[i]), r4(eA[i]), r4(eF[i]), r4(clip_cos[i]),
                        p["clip_qc_s_own"], p["resize_factor"]] + [r4(np.mean([det[d]["F"][s][i] - det[d]["A"][s][i] for s in range(3)])) for d in DETS])
    (OUT / "s0_results.txt").write_text(json.dumps({k: R[k] for k in ("photos", "probes", "matching", "matching_extended_sensitivity", "s1_candidate_sizing_model")}, indent=1, default=str), encoding="utf-8")
    print(json.dumps(R["matching_extended_sensitivity"], indent=1, default=str))
    print("runtime", R["runtime_s"])


if __name__ == "__main__":
    main()
