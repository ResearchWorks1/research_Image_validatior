"""AAWF-F3 DESIGN TOOL v5: synthetic operating characteristics of the F3 v4/v5 PRIMARY criteria G1-G3.

SYNTHETIC GAUSSIAN SCORES ONLY. Reads no project data, features, images or models; fits no detector; is NOT an F3 run.
Differences from simulate_f3_criteria.py (v1, kept unchanged):
  * baseline calibrated to the corrected comparator RF@0.05|ROB05 (F2 S, mean of 3 seeds: wFPR 0.056, min-TPR 0.375,
    AUC 0.940, FPR increase 0.045) instead of RF|ROB05;
  * G2 includes the FPR-increase clause: mean over seeds of max_c(FPR_c - FPR_clean) <= 0.08;
  * G1 includes the multiple-testing requirement. H2-H4 are not modelled, so Holm is bracketed:
      lower bound: H1 rejected only if p1 <= 0.05/4 (H1 tested first in Holm with all others unhelpful),
      upper bound: H1 rejected if p1 <= 0.05 (all other hypotheses rejected first);
    the true Holm decision for H1 lies between these bounds;
  * bootstrap with ROB05 thresholds RE-ESTIMATED in every replicate (as specified in the F3 design), photo resampling.
Score model, condition profiles and regimes are imported unchanged from v1.
Output: data/design_sims/aawf_f3_criteria_sim_v5.{json,txt,log}
"""
import json, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import simulate_f3_criteria as V1  # noqa: E402  (gen, corr_u, constants; model unchanged)

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "design_sims"
N, SEEDS, FOLDS, NK = V1.N, V1.SEEDS, V1.FOLDS, len(V1.KTRAIN)
FOLD = V1.FOLD
ALPHA = 0.05
B = 400
TARGET = {"wfpr": 0.056, "mintpr": 0.375, "auc": 0.940, "inc": 0.045}


def point(A_s, F_s):
    """per seed: per-condition held-out FPR/TPR with unweighted fold thresholds; returns fpr (NK,), tpr (NK,)"""
    fp = np.zeros(NK); tp = np.zeros(NK)
    for j in range(FOLDS):
        tr, te = FOLD != j, FOLD == j
        st = np.sort(A_s[tr, :NK], 0)[::-1]
        k = int(np.floor(ALPHA * tr.sum() + 1e-12))
        tau = np.nextafter(st[k], np.inf).max()
        fp += (A_s[te, :NK] >= tau).sum(0); tp += (F_s[te, :NK] >= tau).sum(0)
    return fp / N, tp / N


def boot_mintpr(A_s, F_s, W):
    """photo bootstrap with ROB05 thresholds re-estimated from the resampled training photos of each fold.
    W: (B, N) integer resampling counts. Returns min over K_train conditions of weighted held-out TPR, shape (B,)."""
    hits = np.zeros((W.shape[0], NK)); tot = W.sum(1)
    for j in range(FOLDS):
        tr, te = np.where(FOLD != j)[0], np.where(FOLD == j)[0]
        Wtr = W[:, tr]
        k = np.floor(ALPHA * Wtr.sum(1) + 1e-12).astype(int)                     # (B,)
        taus = np.full((W.shape[0], NK), -np.inf)
        for c in range(NK):
            order = np.argsort(-A_s[tr, c], kind="stable")
            cum = np.cumsum(Wtr[:, order], 1)                                      # (B, ntr)
            pos = (cum > k[:, None]).argmax(1)                                     # first index with cumulative count > k
            taus[:, c] = np.nextafter(A_s[tr, c][order][pos], np.inf)
        tau = taus.max(1)                                                          # (B,)
        hit = (F_s[te, :NK][None, :, :] >= tau[:, None, None])                     # (B, nte, NK)
        hits += np.einsum("bi,bic->bc", W[:, te], hit)
    return (hits / tot[:, None]).min(1)


def auc_w(a, f, W):
    M = (f[None, :] > a[:, None]) + 0.5 * (f[None, :] == a[:, None])
    return np.einsum("bi,ij,bj->b", W, M, W) / W.sum(1) ** 2


def one_rep(rng, base, trt, W):
    d0, sA, L, h, g = base
    Ac, Fc, u = V1.gen(rng, d0, sA, L, h, g=g)
    Ad, Fd, _ = V1.gen(rng, d0 + trt["dd"], sA * (1 - trt["r"]), L * (1 - trt["r"]), h, V1.corr_u(rng, u), g=g)
    r = {"mintpr_C": [], "mintpr_D": [], "wfpr_D": [], "inc_D": [], "wfpr_C": [], "inc_C": [], "auc_C": [], "auc_D": []}
    dboot = np.zeros(W.shape[0]); dauc = np.zeros(W.shape[0]); one = np.ones((1, N))
    for s in range(SEEDS):
        fc, tc = point(Ac[s], Fc[s]); fd, td = point(Ad[s], Fd[s])
        r["mintpr_C"].append(tc.min()); r["mintpr_D"].append(td.min())
        r["wfpr_D"].append(fd.max()); r["inc_D"].append((fd - fd[0]).max()); r["wfpr_C"].append(fc.max()); r["inc_C"].append((fc - fc[0]).max())
        r["auc_C"].append(auc_w(Ac[s, :, 0], Fc[s, :, 0], one)[0]); r["auc_D"].append(auc_w(Ad[s, :, 0], Fd[s, :, 0], one)[0])
        dboot += boot_mintpr(Ad[s], Fd[s], W) - boot_mintpr(Ac[s], Fc[s], W)
        dauc += auc_w(Ad[s, :, 0], Fd[s, :, 0], W) - auc_w(Ac[s, :, 0], Fc[s, :, 0], W)
    dboot /= SEEDS; dauc /= SEEDS
    r = {k: np.array(v) for k, v in r.items()}
    r["dmin_seeds"] = r["mintpr_D"] - r["mintpr_C"]
    r["dmin"] = float(r["dmin_seeds"].mean())
    r["dmin_lo"] = float(np.percentile(dboot, 2.5))
    r["p1"] = float((1 + np.sum(dboot <= 0)) / (W.shape[0] + 1))
    r["dauc"] = float(r["auc_D"].mean() - r["auc_C"].mean()); r["dauc_lo"] = float(np.percentile(dauc, 2.5))
    return r


def decide(r):
    g1_core = r["dmin"] >= 0.10 and r["dmin_lo"] > 0 and bool((r["dmin_seeds"] >= 0.05).all())
    g2_fpr = r["wfpr_D"].mean() <= 0.10 and r["wfpr_D"].max() <= 0.125
    g2_inc = r["inc_D"].mean() <= 0.08
    g3 = r["dauc_lo"] >= -0.02
    g1_lo = g1_core and r["p1"] <= 0.0125
    g1_hi = g1_core and r["p1"] <= 0.05
    return {"G1_core(margin,CI,every-seed)": g1_core, "G1_Holm_lower": g1_lo, "G1_Holm_upper": g1_hi,
            "G2_wFPR_clauses": g2_fpr, "G2_increase_clause": g2_inc, "G2_full": g2_fpr and g2_inc, "G3": g3,
            "PRIMARY_lower": g1_lo and g2_fpr and g2_inc and g3, "PRIMARY_upper": g1_hi and g2_fpr and g2_inc and g3}


def calibrate(rng, reps=120):
    rows = []
    for sA, L in ((0.6, 0.9), (0.5, 1.0), (0.7, 0.8)):
        for dl in (-0.1, 0.0, 0.1, 0.2):
            d0 = 1.645 - 0.3186 + sA + L + dl            # Phi^-1(0.375) = -0.3186
            acc = {k: [] for k in TARGET}
            for _ in range(reps):
                A, F, _ = V1.gen(rng, d0, sA, L, 0.0, g=0.0)
                for s in range(SEEDS):
                    fp, tp = point(A[s], F[s])
                    acc["wfpr"].append(fp.max()); acc["mintpr"].append(tp.min()); acc["inc"].append((fp - fp[0]).max())
                a = A[0, :, :NK].ravel(); f = F[0, :, :NK].ravel()
                acc["auc"].append(np.searchsorted(np.sort(a), f).sum() / (a.size * f.size))
            row = {"d0": round(d0, 3), "sA": sA, "L": L, **{k: round(float(np.mean(v)), 4) for k, v in acc.items()}}
            row["loss"] = round(sum((row[k] - v) ** 2 for k, v in TARGET.items()), 6)
            rows.append(row)
    return rows


def wilson(p, n, z=1.96):
    c = (p + z * z / (2 * n)) / (1 + z * z / n); h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(float(max(0, c - h)), 3), round(float(min(1, c + h)), 3)]


def main(reps=500):
    t0 = time.time()
    rng = np.random.default_rng(20261130)
    cal = calibrate(rng)
    best = min(cal, key=lambda r: r["loss"])
    base_ex = (best["d0"], best["sA"], best["L"], 0.0, 0.0)
    # stressed regime: fold-level clustering g = 1.1 (as v1); d0 raised until min-TPR approx 0.375 at ROB05
    st_rows = []
    for d0 in (3.9, 4.1, 4.3):
        mt, wf = [], []
        for _ in range(80):
            A, F, _ = V1.gen(rng, d0, best["sA"], best["L"], 0.0, g=1.1)
            for s in range(SEEDS):
                fp, tp = point(A[s], F[s]); mt.append(tp.min()); wf.append(fp.max())
        st_rows.append((abs(np.mean(mt) - 0.375), d0, round(float(np.mean(mt)), 3), round(float(np.mean(wf)), 3)))
    st = min(st_rows)
    base_st = (st[1], best["sA"], best["L"], 0.0, 1.1)
    W = rng.multinomial(N, np.ones(N) / N, size=B).astype(float)
    scen = [("null", 0.0, 0.0), ("null + clean cost", 0.0, -0.25), ("small gain r=0.25", 0.25, 0.0), ("moderate gain r=0.50", 0.5, 0.0),
            ("large gain r=0.75", 0.75, 0.0), ("moderate gain + small clean cost", 0.5, -0.15), ("moderate gain + clean cost", 0.5, -0.25),
            ("large gain + large clean cost", 0.75, -0.5)]
    regimes = {"exchangeable": base_ex, "stressed (fold clustering g=1.1)": base_st}
    out = {"what": "SYNTHETIC operating characteristics of the F3 v5 primary criteria; design evidence only, not experimental evidence",
           "settings": {"N": N, "seeds": SEEDS, "folds": FOLDS, "alpha_target": ALPHA, "bootstrap_B": B, "reps_per_scenario": reps,
                        "rho": V1.RHO, "kappa": V1.KAPPA, "rng_seed": 20261130,
                        "threshold_reestimation_in_bootstrap": True, "holm": "bracketed: lower p1<=0.0125, upper p1<=0.05"},
           "calibration_target_RF@0.05|ROB05": TARGET, "calibration_grid": cal, "chosen_exchangeable": best,
           "stressed_calibration": {"d0": st[1], "mintpr": st[2], "wfpr": st[3]}, "scenarios": []}
    for reg, bp in regimes.items():
        print("==", reg, bp, flush=True)
        for name, r_, dd in scen:
            dec, est = [], {k: [] for k in ("dmin", "dauc", "wfpr_D", "inc_D", "p1")}
            for _ in range(reps):
                x = one_rep(rng, bp, {"r": r_, "dd": dd}, W)
                dec.append(decide(x))
                est["dmin"].append(x["dmin"]); est["dauc"].append(x["dauc"]); est["wfpr_D"].append(x["wfpr_D"].mean())
                est["inc_D"].append(x["inc_D"].mean()); est["p1"].append(x["p1"])
            pr = {k: float(np.mean([d[k] for d in dec])) for k in dec[0]}
            row = {"regime": reg, "scenario": name, "r": r_, "dd": dd,
                   "P(pass)": {k: round(v, 3) for k, v in pr.items()},
                   "P(pass)_wilson95": {k: wilson(v, reps) for k, v in pr.items()},
                   "mean_true_effect": {k: round(float(np.mean(v)), 4) for k, v in est.items() if k != "p1"},
                   "median_p1": round(float(np.median(est["p1"])), 4)}
            out["scenarios"].append(row)
            print(f"  {name:36s} dmin={row['mean_true_effect']['dmin']:+.3f} dAUC={row['mean_true_effect']['dauc']:+.4f} "
                  + " ".join(f"{k}={v:.2f}" for k, v in pr.items()), flush=True)
    out["runtime_s"] = round(time.time() - t0, 1)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "aawf_f3_criteria_sim_v5.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    L = [out["what"], f"exchangeable baseline: {best}", f"stressed: {out['stressed_calibration']}", ""]
    for s in out["scenarios"]:
        L.append(f"[{s['regime'][:5]}] {s['scenario']}: effect {s['mean_true_effect']} | P {s['P(pass)']}")
    (OUT / "aawf_f3_criteria_sim_v5.txt").write_text("\n".join(L), encoding="utf-8")
    print("runtime", out["runtime_s"])


if __name__ == "__main__":
    if "--quick" in sys.argv:
        main(reps=20)
    else:
        main()
