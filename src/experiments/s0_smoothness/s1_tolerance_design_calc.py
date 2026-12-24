"""S1 protocol v4 DESIGN CALCULATION (2026-11-30): is the v3 Mahalanobis tolerance meaningful?

Reads ONLY the stored AAWF-F1 clean measurements of the 119 development (S) photos (A = authentic, F = existing F2 image,
A1 = authentic re-encoded with its own JPEG tables, V = VAE reconstruction); the same file S0 used. No image is loaded, no
detector is used or fitted, no protected set is touched. The only estimate is a Ledoit-Wolf covariance of 6 statistics.
Output: data/s0_smoothness/s1_tolerance_design_calc.json
"""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.covariance import LedoitWolf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from s0_analysis import MEAS, s_photos  # noqa: E402  (variable names; S manifest rows for generator labels and the split guard)

V6 = ["log_lap_var", "log_tenengrad", "hf_ratio", "immerkaer_sigma", "mscn_std", "log_dct_hf_mean"]


def main():
    S = s_photos()                                         # asserts 119 photos, split == training
    gens = np.array([p["gen"] for p in S])
    m = np.load(ROOT / "data" / "incoming" / "aawf_fusion_p1" / "features" / "S" / "clean__meas.npz")
    j = [MEAS.index(v) for v in V6]
    X = {k: m[k].astype(float)[:, j] for k in ("A", "F", "A1", "V")}
    mu, sd = X["A"].mean(0), X["A"].std(0, ddof=1)
    Z = {k: (x - mu) / sd for k, x in X.items()}
    lw = LedoitWolf().fit(Z["A"])
    P = np.linalg.inv(lw.covariance_)
    d = lambda a, b: np.sqrt(np.einsum("ij,jk,ik->i", a - b, P, a - b))
    n = len(S)
    iu = np.triu_indices(n, 1)
    diff = Z["A"][iu[0]] - Z["A"][iu[1]]
    d_aa = np.sqrt(np.einsum("ij,jk,ik->i", diff, P, diff))
    d_af, d_aa1, d_av = d(Z["F"], Z["A"]), d(Z["A1"], Z["A"]), d(Z["V"], Z["A"])
    pct = lambda x: {f"p{q}": round(float(np.percentile(x, q)), 3) for q in (5, 10, 25, 50, 75, 90, 95)}
    c25 = float(np.percentile(d_aa, 25))
    res = {"what": "design calculation for the S1 tolerance; stored S measurements only",
           "ledoit_wolf_shrinkage": round(float(lw.shrinkage_), 4), "condition_number": round(float(np.linalg.cond(lw.covariance_)), 2),
           "authentic_authentic_pairs (different photos; content + camera variation)": {"n": int(len(d_aa)), **pct(d_aa)},
           "existing_F2_to_own_source d(A_i, F_i)": pct(d_af),
           "re-encoding nuisance d(A_i, A1_i)": pct(d_aa1),
           "VAE reconstruction d(A_i, V_i)": pct(d_av),
           "v3_caliper_c25": round(c25, 3),
           "share_existing_F2_already_within_c25": round(float(np.mean(d_af <= c25)), 3),
           "share_existing_F2_within_c25_by_generator": {g: round(float(np.mean(d_af[gens == g] <= c25)), 3) for g in sorted(set(gens))},
           "per_variable_paired_SMD_existing_F2 (mean(zF - zA) / sd_A=1)": {v: round(float((Z["F"][:, i] - Z["A"][:, i]).mean()), 3) for i, v in enumerate(V6)}}
    out = ROOT / "data" / "s0_smoothness" / "s1_tolerance_design_calc.json"
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()


def balance_sim(reps=400, seed=11):
    """Model-based caliper calibration (design only, no images): candidates of photo i ~ N(mu_i, f^2 * Sigma_res), with
    mu_i the per-generator multivariate OLS prediction of z_F from z_A (content-driven part) and Sigma_res its residual
    covariance (an UPPER bound for seed-to-seed spread; f in {1, 0.5, 0.25}). Select argmin d to the own source; accept if
    d <= c. Report match rate and the matched-set paired SMD per variable (mean z_sel - z_A; authentic SD = 1)."""
    S = s_photos(); gens = np.array([p["gen"] for p in S])
    m = np.load(ROOT / "data" / "incoming" / "aawf_fusion_p1" / "features" / "S" / "clean__meas.npz")
    j = [MEAS.index(v) for v in V6]
    A, F = m["A"].astype(float)[:, j], m["F"].astype(float)[:, j]
    mu, sd = A.mean(0), A.std(0, ddof=1)
    ZA, ZF = (A - mu) / sd, (F - mu) / sd
    P = np.linalg.inv(LedoitWolf().fit(ZA).covariance_)
    K = {"sdxl_base_1_0": 16, "pixart_sigma_512": 8, "sd35_medium": 8}
    rng = np.random.default_rng(seed)
    grid = [0.5, 0.75, 1.0, 1.25, 1.5, 1.94]
    out = {}
    for f in (1.0, 0.5, 0.25):
        rows = {}
        for c in grid:
            mr = {g: [] for g in K}; smd = []; maxabs = []
            for _ in range(reps):
                diffs = []
                for g in K:
                    k = gens == g
                    Xg = np.c_[np.ones(k.sum()), ZA[k]]
                    B, *_ = np.linalg.lstsq(Xg, ZF[k], rcond=None)
                    M = Xg @ B; R = ZF[k] - M
                    L = np.linalg.cholesky(np.cov(R.T) * f ** 2 + 1e-9 * np.eye(6))
                    cand = M[:, None, :] + rng.standard_normal((k.sum(), K[g], 6)) @ L.T
                    dd = cand - ZA[k][:, None, :]
                    dist = np.sqrt(np.einsum("nkj,jl,nkl->nk", dd, P, dd))
                    best = dist.argmin(1); bd = dist[np.arange(k.sum()), best]
                    acc = bd <= c
                    mr[g].append(acc.mean())
                    if acc.any():
                        diffs.append(dd[np.arange(k.sum()), best][acc])
                D = np.concatenate(diffs) if diffs else np.zeros((0, 6))
                if len(D):
                    s = D.mean(0); smd.append(s); maxabs.append(np.abs(s).max())
            rows[f"c={c}"] = {"match_rate": {g: round(float(np.mean(v)), 3) for g, v in mr.items()},
                              "mean_paired_SMD": {v: round(float(x), 3) for v, x in zip(V6, np.mean(smd, 0))} if smd else None,
                              "P(max|SMD|<=0.10)": round(float(np.mean(np.array(maxabs) <= 0.10)), 3) if maxabs else None}
        out[f"seed_spread={f}*residual"] = rows
    return out


if __name__ == "__main__" and "--balance" in sys.argv:
    r = balance_sim()
    p = ROOT / "data" / "s0_smoothness" / "s1_tolerance_design_calc.json"
    d = json.loads(p.read_text(encoding="utf-8")); d["model_based_balance_simulation"] = r
    p.write_text(json.dumps(d, indent=1), encoding="utf-8")
    for f, rows in r.items():
        print(f)
        for c, v in rows.items():
            print(" ", c, v["match_rate"], "P(max|SMD|<=.1)=", v["P(max|SMD|<=0.10)"], v["mean_paired_SMD"])
