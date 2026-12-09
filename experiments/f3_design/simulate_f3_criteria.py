"""AAWF-F3 DESIGN TOOL: synthetic power / operating-characteristic simulation of the PROPOSED F3 acceptance criteria.

Synthetic Gaussian scores only. Reads NO project data, features or images, fits no model, and is NOT an F3 run.
The baseline parameters are calibrated so that the synthetic clean-trained robust fixed fusion (C-RF) roughly matches
the already-published AAWF-F2 RF summary numbers (mean of 3 seeds, development set S):
    ROB05: wFPR 0.062, min-condition TPR 0.403;  ROB10: wFPR 0.123, min-condition TPR 0.538;  pooled AUC 0.945.

Model (per photo i, condition c, crop seed s, class y in {A, F}):
    score = mu_y,c(i) + sqrt(rho) * u_i,y + sqrt(1 - rho) * e_i,c,s,y
    authentic mean shift under degradation c: sA * a_c * (1 + h * z_i)      (photo-heterogeneous smoothing shift)
    AI mean: d0 - L * l_c                                                   (noise hides AI evidence)
    treatment (degradation-aware D-RF): sA, L multiplied by (1 - r); d0 + dd; photo effects correlated kappa with C-RF.
Operating point: frozen F2 ROB rule, tau = max_c nextafter(s_(k+1)) over K_train conditions, k = floor(alpha n_train),
5 photo-grouped outer folds (fixed thresholds inside the bootstrap, as in F2).

Usage:  .venv/Scripts/python.exe experiments/f3_design/simulate_f3_criteria.py   (about 5-15 min on a laptop CPU)
Output: data/design_sims/aawf_f3_criteria_sim.json and .txt
"""
import json, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "design_sims"
N, SEEDS, FOLDS, B = 119, 3, 5, 400
RHO, KAPPA = 0.8, 0.8
KTRAIN = ["clean", "blur0.4", "blur0.8", "jpeg60", "jpeg80", "down0.5", "down0.75", "up1.5", "noise2", "noise4"]
A_TR = np.array([0, .25, 1.0, .15, .10, .85, .40, .10, 0, 0])          # authentic shift profile
L_TR = np.array([0, 0, 0, .20, .10, .10, 0, 0, .45, 1.0])               # AI loss profile
KUNK = ["blur0.6", "jpeg70", "down0.6", "noise3", "blur0.4+jpeg70", "down0.75+jpeg60", "noise2+jpeg80", "blur0.8+down0.75"]
A_UN = np.array([.60, .12, .70, 0, .35, .50, .10, 1.05])
L_UN = np.array([0, .15, .05, .70, .15, .20, .55, .05])
FOLD = np.arange(N) % FOLDS


def gen(rng, d0, sA, L, h, u=None, g=0.0):
    """Scores for one arm: A (seeds, N, C), F (seeds, N, C) for K_train and K_unk concatenated.
    g = SD of a fold-level, condition-specific offset shared by the photos of one outer fold (content clustering:
    the only non-exchangeable component; it is what lets held-out worst-condition FPR exceed alpha)."""
    a = np.concatenate([A_TR, A_UN]); l = np.concatenate([L_TR, L_UN]); C = a.size
    if u is None:
        u = {"A": rng.standard_normal(N), "F": rng.standard_normal(N), "z": rng.standard_normal(N),
             "fo": rng.standard_normal((FOLDS, C))}
    shiftA = sA * a[None, :] * (1 + h * u["z"][:, None]) + g * u["fo"][FOLD]
    A = np.sqrt(RHO) * u["A"][None, :, None] + np.sqrt(1 - RHO) * rng.standard_normal((SEEDS, N, C)) + shiftA[None]
    F = d0 - L * l[None, None, :] + np.sqrt(RHO) * u["F"][None, :, None] + np.sqrt(1 - RHO) * rng.standard_normal((SEEDS, N, C))
    return A, F, u


def corr_u(rng, u):
    v = lambda x: KAPPA * x + np.sqrt(1 - KAPPA ** 2) * rng.standard_normal(N)
    return {"A": v(u["A"]), "F": v(u["F"]), "z": u["z"], "fo": u["fo"]}   # same photos, same folds, same clustering


def rob_tau(A_s, alpha):
    """per-photo threshold (from its held-out fold) for one seed: A_s (N, C_all) -> tau (N,)"""
    nk = len(KTRAIN)
    tau = np.empty(N)
    for j in range(FOLDS):
        tr = FOLD != j
        st = np.sort(A_s[tr, :nk], 0)[::-1]
        k = int(np.floor(alpha * tr.sum() + 1e-12))
        tau[FOLD == j] = np.nextafter(st[k], np.inf).max()
    return tau


def metrics(A, F, alpha):
    """per seed: hits/fps (N, C) and clean scores, for bootstrap"""
    H, P = [], []
    for s in range(SEEDS):
        t = rob_tau(A[s], alpha)[:, None]
        P.append(A[s] >= t); H.append(F[s] >= t)
    return np.array(H, float), np.array(P, float)


def auc_w(a, f, W):
    """photo-bootstrap AUC: a, f (N,), W (B, N) photo weights (both images of a photo move together)"""
    M = (f[None, :] > a[:, None]).astype(float) + 0.5 * (f[None, :] == a[:, None])
    num = np.einsum("bi,ij,bj->b", W, M, W)
    return num / W.sum(1) ** 2


def one_rep(rng, base, trt, W, alpha=0.05):
    d0, sA, L, h, g = base
    Ac, Fc, u = gen(rng, d0, sA, L, h, g=g)
    Ad, Fd, _ = gen(rng, d0 + trt["dd"], sA * (1 - trt["r"]), L * (1 - trt["r"]), h, corr_u(rng, u), g=g)
    nk = len(KTRAIN)
    res = {}
    Hc, Pc = metrics(Ac, Fc, alpha); Hd, Pd = metrics(Ad, Fd, alpha)
    tpr = lambda H, sl: H[:, :, sl].mean(1)                     # (seeds, C)
    fpr = lambda P, sl: P[:, :, sl].mean(1)
    tr, un = slice(0, nk), slice(nk, None)
    # point estimates (mean over seeds of per-seed worst-case quantities)
    res["minTPR_C"] = tpr(Hc, tr).min(1).mean(); res["minTPR_D"] = tpr(Hd, tr).min(1).mean()
    res["dmin_seeds"] = tpr(Hd, tr).min(1) - tpr(Hc, tr).min(1)
    res["wFPR_D_seeds"] = fpr(Pd, tr).max(1); res["wFPR_C"] = fpr(Pc, tr).max(1).mean()
    res["wFPR_D_unk"] = fpr(Pd, un).max(1).mean(); res["minTPR_D_unk"] = tpr(Hd, un).min(1).mean()
    res["minTPR_C_unk"] = tpr(Hc, un).min(1).mean()
    # bootstrap of delta min-TPR (mean over seeds), thresholds fixed
    sw = W.sum(1)[:, None]
    dmin = np.zeros(W.shape[0]); dmin_u = np.zeros(W.shape[0])
    for s in range(SEEDS):
        dmin += ((W @ Hd[s][:, tr]) / sw).min(1) - ((W @ Hc[s][:, tr]) / sw).min(1)
        dmin_u += ((W @ Hd[s][:, un]) / sw).min(1) - ((W @ Hc[s][:, un]) / sw).min(1)
    dmin /= SEEDS; dmin_u /= SEEDS
    res["dmin_lo"] = np.percentile(dmin, 2.5); res["dmin_u_lo"] = np.percentile(dmin_u, 2.5)
    # clean AUC non-inferiority (seed 0 clean column = index 0; mean over seeds)
    dauc = np.zeros(W.shape[0]); pa = 0.0
    for s in range(SEEDS):
        bc = auc_w(Ac[s, :, 0], Fc[s, :, 0], W); bd = auc_w(Ad[s, :, 0], Fd[s, :, 0], W)
        dauc += bd - bc
        one = np.ones((1, N))
        pa += (auc_w(Ad[s, :, 0], Fd[s, :, 0], one) - auc_w(Ac[s, :, 0], Fc[s, :, 0], one))[0]
    dauc /= SEEDS
    res["dAUC"] = pa / SEEDS; res["dAUC_lo"] = np.percentile(dauc, 2.5)
    # worst-condition AUC of D (K_train), mean over seeds
    wa = []
    for s in range(SEEDS):
        one = np.ones((1, N))
        wa.append(min(auc_w(Ad[s, :, c], Fd[s, :, c], one)[0] for c in range(nk)))
    res["worstAUC_D"] = float(np.mean(wa))
    return res


def decide(r):
    G1 = (r["minTPR_D"] - r["minTPR_C"] >= 0.10) and (r["dmin_lo"] > 0)
    G1_every = G1 and bool((r["dmin_seeds"] >= 0.05).all())       # variant: every seed must show >= 0.05
    G1_m12 = (r["minTPR_D"] - r["minTPR_C"] >= 0.12) and (r["dmin_lo"] > 0)   # variant: larger margin
    G2 = (r["wFPR_D_seeds"].mean() <= 0.10) and (r["wFPR_D_seeds"].max() <= 0.125)
    G3 = r["dAUC_lo"] >= -0.02
    G4 = r["worstAUC_D"] >= 0.85
    G5 = (r["wFPR_D_unk"] <= 0.12) and (r["minTPR_D_unk"] - r["minTPR_C_unk"] >= 0.05) and (r["dmin_u_lo"] > 0)
    # F2-style alternative for comparison: FPR clause required in EVERY seed at the evaluation limit 0.10
    G2_allseeds = bool((r["wFPR_D_seeds"] <= 0.10).all())
    return {"G1": G1, "G1_variant_every_seed>=0.05": G1_every, "G1_variant_margin0.12": G1_m12, "G2": G2, "G3": G3, "G4": G4, "G5": G5, "PRIMARY(G1&G2&G3)": G1 and G2 and G3, "PRIMARY_with_G1_every_seed": G1_every and G2 and G3,
            "G2_if_every_seed<=0.10": G2_allseeds}


def calibrate(rng, reps=150):
    """choose (d0, sA, L, h) so the synthetic C-RF matches the F2 RF summary; returns table"""
    rows = []
    grid = [(sA, L, h, g, dl) for sA, L in [(0.6, 0.9), (0.5, 1.0)] for h in (0.0, 0.5) for g in (0.0, 0.15, 0.25, 0.35)
            for dl in (0.0, 0.15)]
    for sA, L, h, g, dl in grid:
        d0 = 1.392 + sA + L + dl
        acc = {k: [] for k in ("wfpr05", "mintpr05", "wfpr10", "mintpr10", "auc")}
        for _ in range(reps):
            A, F, _ = gen(rng, d0, sA, L, h, g=g)
            for alpha, tag in ((0.05, "05"), (0.10, "10")):
                Hh, Pp = metrics(A, F, alpha)
                acc["wfpr" + tag].append(Pp[:, :, :10].mean(1).max(1).mean())
                acc["mintpr" + tag].append(Hh[:, :, :10].mean(1).min(1).mean())
            a = A[0, :, :10].ravel(); f = F[0, :, :10].ravel()
            acc["auc"].append((np.searchsorted(np.sort(a), f, "left").sum()) / (a.size * f.size))
        rows.append({"d0": round(d0, 3), "sA": sA, "L": L, "h": h, "g": g, **{k: round(float(np.mean(v)), 3) for k, v in acc.items()}})
    target = {"wfpr05": 0.062, "mintpr05": 0.403, "wfpr10": 0.123, "mintpr10": 0.538, "auc": 0.945}
    for r in rows:
        r["loss"] = round(sum((r[k] - v) ** 2 for k, v in target.items()), 5)
    return rows, target


def main(reps=600):
    t0 = time.time()
    rng = np.random.default_rng(20261129)
    cal, target = calibrate(rng)
    best = min(cal, key=lambda r: r["loss"])
    base = (best["d0"], best["sA"], best["L"], best["h"], best["g"])
    W = rng.multinomial(N, np.ones(N) / N, size=B).astype(float)        # photo bootstrap weights
    scen = [("null: no robustness gain, no clean cost", 0.0, 0.0), ("null + clean cost (AUC about -0.02)", 0.0, -0.25),
            ("small gain r=0.25", 0.25, 0.0), ("moderate gain r=0.50", 0.50, 0.0), ("large gain r=0.75", 0.75, 0.0),
            ("moderate gain + small clean cost", 0.50, -0.15), ("moderate gain + clean cost (AUC about -0.02)", 0.50, -0.25),
            ("large gain + large clean cost (AUC about -0.04)", 0.75, -0.50)]
    regimes = {"exchangeable (calibrated to F2 RF TPR/AUC)": base,
               "stressed (fold clustering g=1.1; reproduces F2 RF wFPR 0.12 at alpha 0.10 and min-TPR 0.40 at alpha 0.05; AUC too high, 0.98)":
                   (4.25, 0.6, 0.9, 0.0, 1.1)}
    out = {"what": "synthetic operating characteristics of the PROPOSED AAWF-F3 criteria (no project data used)",
           "settings": {"N_photos": N, "seeds": SEEDS, "folds": FOLDS, "bootstrap_B": B, "reps": reps, "rho": RHO, "kappa": KAPPA,
                        "calibration_reps_per_grid_point": 150, "alpha_target": 0.05, "evaluation_limit_wFPR": 0.10, "rng_seed": 20261129},
           "calibration_target_F2_RF": target, "calibration_grid": cal, "chosen_baseline": best,
           "regimes": {k: dict(zip(("d0", "sA", "L", "h", "g"), v)) for k, v in regimes.items()}, "scenarios": []}
    for reg, bpar in regimes.items():
        print("==", reg, flush=True)
        for name, r, dd in scen:
            acc, ests = [], {"dminTPR": [], "dAUC": [], "wFPR_D": [], "wFPR_D_unk": [], "worstAUC_D": []}
            for _ in range(reps):
                x = one_rep(rng, bpar, {"r": r, "dd": dd}, W)
                acc.append(decide(x))
                ests["dminTPR"].append(x["minTPR_D"] - x["minTPR_C"]); ests["dAUC"].append(x["dAUC"])
                ests["wFPR_D"].append(x["wFPR_D_seeds"].mean()); ests["wFPR_D_unk"].append(x["wFPR_D_unk"]); ests["worstAUC_D"].append(x["worstAUC_D"])
            pr = {k: round(float(np.mean([a[k] for a in acc])), 3) for k in acc[0]}
            out["scenarios"].append({"regime": reg, "scenario": name, "r": r, "dd": dd, "P(pass)": pr,
                                     "mean_estimates": {k: round(float(np.mean(v)), 4) for k, v in ests.items()}})
            print(f"{name:52s} " + " ".join(f"{k}={v:.2f}" for k, v in pr.items()), flush=True)
    out["runtime_s"] = round(time.time() - t0, 1)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "aawf_f3_criteria_sim.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    L = [out["what"], f"baseline (calibrated): {best}", f"target F2 RF: {target}", ""]
    for s in out["scenarios"]:
        L.append(f"[{s['regime'][:11]}] {s['scenario']}: " + json.dumps(s["P(pass)"]) + " | " + json.dumps(s["mean_estimates"]))
    (OUT / "aawf_f3_criteria_sim.txt").write_text("\n".join(L), encoding="utf-8")
    print("runtime", out["runtime_s"], "s")


if __name__ == "__main__":
    main()
