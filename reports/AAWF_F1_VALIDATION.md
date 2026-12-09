# AAWF-F1 adaptive fusion pilot (primary): scientific validation report (v2)

**v2 (2026-11-26, second validation pass).** Added:
* an **independent recomputation** (§1.1);
* mean ± SD over seeds (§2, and `AAWF_F1_RESULTS_TABLES.md`);
* explanations of every failed criterion, PI1–PI3 and HF3 vs the verdict (§4.0.1);
* the **root-cause analysis** (`AAWF_F1_ROOT_CAUSE_ANALYSIS.md`);
* the AAWF-F2 assessment.

v1 is kept as `AAWF_F1_VALIDATION_v1.md`. **The frozen NOT SUPPORTED verdict is unchanged.**

**Reviewed 2026-11-26.**
* Source: `data/incoming/aawf_fusion_p1/` (244 files, 145 MB). Review record and digests: `data/colab_runs/aawf_f1_review/`.
* **Frozen verdict: NOT SUPPORTED** (pre-registered rules; nothing retuned).
* CP2: NOT APPROVED. Phase 3: NOT APPROVED. F2 gate 0.65 unchanged. Global detection only: **no partial-edit claim**.

Terms:
* **S** = the 119 training photos. Every number in §2–§6 is **source-grouped, fully nested out-of-fold on S**.
* **K_train** = the 10 approved conditions used for fitting; **K_unk** = 8 unseen and combined conditions.
* **OP1** = threshold set on training data for 5% pooled authentic FPR.
* **wFPR** = worst-condition authentic FPR at OP1.
* "mean" = mean over seeds 0, 1, 2. Criteria require **every** seed.
* **D1** = CLIP-F2, **D2** = DINOv2-F2, **D3** = aligned CLIP.
* **BEST** = best single detector, chosen on training data per fold (it was D1 in all 15 folds).


## Errata and clarifications (2026-11-26, added after your review; the verdict is unchanged)
1. **Method identifiers** (frozen config):
   * **M6** = adaptive, f = b₀ + Σₖ softplus(aₖ + Bₖ·q̂)·zₖ;
   * **M7** = M6 + disagreement main effects d = (|z₁ − z₂|, sd(z), 1[sign z₁ ≠ sign z₂]);
   * **M8** = oracle, M6 with the *true* condition-family indicators instead of q̂ (diagnostic only).
2. **Weights that "sum above one":**
   * The fusion weights are softplus(·) ≥ 0 **unnormalised scale factors** on calibrated logits, not a convex combination. Their sum has no meaning and may exceed 1; e.g. clean authentic: CLIP 0.98, DINOv2 0.57, aligned 0.39.
   * Each detector's influence is its contribution wₖ·zₖ to the fused logit, which depends on the logit magnitude. That is why CLIP dominates even at equal weight.
3. **Hashes:**
   * **freeze manifest** = sha256 of `freeze.json` = `37eb9157c1480b6135c4cd8d1df732a536e279a8459c8580221ab6355e9e3ee4` (equals `freeze.sha256`);
   * the **verdict hash** recorded *inside* the freeze = sha256 of `verdict.json` = `9b4674fb3d95b9c3d9e53c094a11436e9dae1124a08e7cb70acf24af9767dae3`;
   * the S_results hash = `12b4d856…`.

   `AAWF_F1_REPORT.md` labels the second one "freeze verdict sha". Laptop dry-run hashes (e.g. `7c171d…`, `a3987def…`) belong to simulated runs only.
4. **No equivalence claim:** failing to demonstrate superiority of M6 over M5 does **not** prove equivalence. No equivalence margin was pre-registered or tested. Statements such as "adaptive = fixed", "adds nothing" or "changes nothing" should be read as **"no evidence of a difference within the measured CIs"**; the per-seed CIs of ΔAUC are about ±0.002.
5. **Oracle finding is configuration-specific:** "the oracle provides little improvement" holds **for the tested configuration only**: linear weight-only gating, no condition offset, log-loss objective, pooled OP1 threshold, these three detectors. It does not show that condition knowledge is useless in general; condition-dependent thresholds or offsets were not tested.

## 0. Summary
1. **Integrity: complete and verified.**
   * Config byte-identical (`7fde8d35…`); package `9ca52f8f…`. The freeze (`37eb9157…`), 9 nested files and 3 final models verify. The R3-D9 detectors' freeze was verified.
   * Every metric **including all bootstrap CIs** was recomputed identically from the saved predictions, and the verdict was recomputed independently.
   * The validation-photo second look was re-predicted exactly.
2. **Fusion beats the best single detector, by less than the pre-registered margin.**
   * Pooled AUC: M6 0.950 and M5 0.948 vs BEST 0.934.
   * HF3 (M6 > BEST) is **Holm-significant** (p_Holm 0.008).
   * But ΔAUC is +0.028 / +0.012 / +0.009 by seed, so A1 (≥ 0.020 on every seed) **fails**.
3. **Adaptive fusion does not improve on fixed fusion (main comparison).**
   * ΔAUC(M6 − M5) = +0.0035 / +0.0006 / +0.0025 (HF1 p_Holm 0.68).
   * wFPR reduction = +0.025 / +0.017 / −0.017 (HF2 not significant).
   * **A2 fails**, and the oracle M8 is no better *in this configuration* (§5). Within this configuration, condition estimation is not the bottleneck: the fused score space itself cannot remove the false positives on degraded authentic images.
4. **False positives on blurred and resized authentic photos remain the dominant failure.**
   * Under blur σ 0.8 the FPR is about 21% (M5 21.6%, M6 20.7%, against 2% clean). The worst seed reaches 30–33%.
   * Only **DINOv2 alone (M2)** stays at or below 8% in every condition, and it is the only method passing the provisional detector robustness requirement (DLR), on seed 0.
5. **The condition-estimator leakage is confirmed:** AUC **0.832** (laptop preview 0.88) for separating clean authentic from clean F2 with q̂ alone. A7 fails on this.
   * However, the swap ablation costs only 0.001–0.002 AUC, so there is **no evidence that the fusion exploits the leak**.
   * Passing or failing A7 says nothing conclusive about shortcut elimination.
6. **Calibration and uncertainty (qualifying):**
   * A6 fails: per-condition ECE up to 0.14–0.20 (blur, resize).
   * A8 fails: selective accuracy 0.90–0.92 < 0.95, although conformal coverage (0.88–0.95), decision coverage (0.92–0.94) and rejection rates (≤ 10%) pass.
   * **No claim of reliable calibration or deployment readiness.**

## 1. Verification
| Check | Result |
|---|---|
| Completeness | features S / C / X: 72 each (18 conditions × 3 seeds + measurements); E: 4; nested files 9; final models 3; results C, X, E present (TGIF ran; no E_failed) |
| Config / package | `config.json` byte-identical to code; package `9ca52f8f…` (recorded by the run); laptop_dryrun False; Colab Python 3.13.18, scikit-learn 1.6.1 |
| R3-D9 inputs | 33 files checksum-verified by the notebook; freeze `042d144c…` with 30 model hashes; recipes recorded |
| Freeze | locked 2026-11-26 11:16:51 UTC, before C, X and TGIF (enforced by code) |
| Leakage checks | 25 fold assertions passed (photo-level grouping, 5 outer × 4 inner) |
| Recomputation | sklearn AUC and PR-AUC within rounding (5e-5); all confusion counts identical; the full metric tables with bootstrap CIs are identical for all 3 seeds; criteria, Holm and verdict identical |
| Second look | C seed-0 M6 AUC re-predicted from the frozen R3-D9 level-0 and the frozen level-1: 0.8979 = stored |
| Recipe re-selection | agreement with the frozen R3-D9 (view, C): 10/15, 10/15 and 9/15 folds. The selection history did not leak into S out-of-fold scores, by design |
| Evidence | Run 3 92/92, R3-D8 180/180, Run 2 13/13, R3-D9 96/96; packages intact |

### 1.1 Independent recomputation (does not use the experiment's evaluation code)
Script output: `data/colab_runs/aawf_f1_review/independent_recomputation.txt`.

| Check | Result |
|---|---|
| AUC, PR-AUC (sklearn), confusion counts, all 12 methods × 3 seeds | identical to the stored values (AUC/AP within 1e-4 rounding; counts exact) |
| Photo bootstrap (B 2000, seed 0) re-implemented with sklearn on duplicated photo rows | AUC CIs for BEST, M5, M6; ΔAUC(M6 − M5) CI; ΔwFPR(M5 − M6) CI: **identical** for every seed |
| One-sided p-values HF1–HF4 and Holm (own implementation) | identical: HF1 0.682, HF2 1.0, **HF3 0.008 (rejected)**, HF4 1.0 |
| Nesting and leakage | every stored row's outer fold equals the pre-registered sha256 rule; every (photo, condition, image type) scored exactly once; inner folds form 4 groups inside each outer-training set; 25 runtime fold assertions passed during the run |
| Evidence preservation | Run 3 92/92, R3-D8 180/180, Run 2 13/13, R3-D9 96/96; packages intact; review record with 244 file hashes |

## 2. Nine methods under identical conditions (S, K_train pooled, OP1; mean of 3 seeds; SD in `AAWF_F1_RESULTS_TABLES.md`)
| Method | ROC-AUC | PR-AUC | Bal. acc. | TPR | FPR (pooled) | wFPR | max FPR increase | worst-cond. AUC | K_unk AUC | K_unk wFPR | ECE | Brier |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M1 CLIP-F2 | 0.934 | 0.933 | 0.837 | 0.738 | 0.064 | 0.247 | 0.233 | 0.895 | 0.914 | 0.233 | 0.043 | 0.100 |
| M2 DINO-F2 | 0.879 | 0.896 | 0.770 | 0.589 | 0.050 | **0.067** | **0.028** | 0.869 | 0.875 | **0.062** | 0.066 | 0.142 |
| M3 CLIP-aligned | 0.737 | 0.700 | 0.556 | 0.162 | 0.049 | 0.087 | 0.059 | 0.646 | 0.703 | 0.101 | 0.086 | 0.213 |
| BEST (= D1 in all folds) | 0.934 | 0.933 | 0.837 | 0.738 | 0.064 | 0.247 | 0.233 | 0.895 | 0.914 | 0.233 | 0.043 | 0.100 |
| M4 equal weights | 0.948 | 0.950 | 0.868 | 0.798 | 0.062 | 0.213 | 0.193 | 0.923 | 0.935 | 0.227 | 0.082 | 0.097 |
| **M5 fixed** | 0.948 | 0.950 | 0.866 | 0.795 | 0.063 | 0.216 | 0.196 | 0.922 | 0.934 | 0.221 | 0.035 | 0.089 |
| **M6 adaptive** | **0.950** | **0.953** | 0.866 | 0.794 | 0.062 | 0.207 | 0.185 | 0.927 | 0.935 | 0.221 | 0.036 | 0.087 |
| M6r reliability-weighted | 0.948 | 0.950 | 0.864 | 0.795 | 0.066 | 0.224 | 0.204 | 0.922 | 0.935 | 0.221 | 0.065 | 0.093 |
| M7 + disagreement | 0.948 | 0.952 | 0.865 | 0.793 | 0.062 | 0.213 | 0.196 | 0.924 | 0.935 | 0.230 | 0.039 | 0.089 |
| M8 oracle (diagnostic) | 0.948 | 0.951 | 0.863 | 0.790 | 0.063 | 0.204 | 0.185 | 0.926 | 0.936 | 0.176 | 0.038 | 0.088 |
| Ablation M6-noq (q̂ permuted) | 0.948 | 0.950 | 0.865 | 0.795 | 0.064 | 0.213 | 0.193 | 0.922 | 0.934 | 0.227 | 0.037 | 0.089 |
| Ablation M6-swap | 0.949 | 0.952 | 0.865 | 0.791 | 0.061 | 0.207 | 0.188 | 0.922 | 0.934 | 0.207 | 0.036 | 0.088 |

**Equivalent operating points (training-only):**
* OP2, FPR at TPR 0.80: BEST 0.103; M5 0.075; M6 0.073; M2 0.211.
* OP3, selective accuracy at the 80%-coverage band: BEST 0.911; M5 0.934; M6 0.935.

No evaluation-set-derived operating point was computed.

### 2.1 Primary comparison M6 vs M5 and fusion vs BEST, per seed (95% photo-bootstrap CIs)
| Seed | AUC BEST / M5 / M6 | ΔAUC M6 − M5 [CI] | wFPR BEST / M5 / M6 | wFPR reduction M5 − M6 [CI] | TPR M5 / M6 | M6 TP/FN/FP/TN (pooled K_train) |
|---|---|---|---|---|---|---|
| 0 | 0.920 / 0.945 / 0.948 | +0.0035 [0.0019, 0.0050] | 0.403 / 0.328 / 0.303 | +0.025 [0.000, 0.059] | 0.837 / 0.827 | 984 / 206 / 99 / 1091 |
| 1 | 0.933 / 0.944 / 0.945 | +0.0006 [−0.0009, 0.0023] | 0.101 / 0.118 / 0.101 | +0.017 [0.000, 0.042] | 0.771 / 0.774 | 921 / 269 / 44 / 1146 |
| 2 | 0.948 / 0.954 / 0.956 | +0.0025 [0.0013, 0.0039] | 0.235 / 0.202 / 0.219 | −0.017 [−0.042, 0.000] | 0.778 / 0.782 | 930 / 260 / 77 / 1113 |

The per-seed wFPR differences are large (0.10–0.40) because the worst condition is decided by a handful of photos at blur σ 0.8. Each condition has 119 authentic images, so one photo changes FPR by 0.8 points.

## 3. Results by condition family (S, mean of seeds: AUC / mean FPR (max over conditions and seeds) / TPR)
| Family | M1 CLIP-F2 | M2 DINO-F2 | M5 fixed | M6 adaptive | M8 oracle |
|---|---|---|---|---|---|
| Clean | 0.975 / 0.014 (0.017) / 0.77 | 0.887 / 0.039 (0.059) / 0.61 | 0.977 / 0.020 (0.025) / 0.82 | 0.978 / 0.022 (0.025) / 0.84 | 0.977 / 0.020 / 0.82 |
| Blurred (0.4, 0.8, 0.6\*) | 0.936 / 0.151 (**0.403**) / 0.86 | 0.880 / 0.055 (0.076) / 0.61 | 0.951 / 0.140 (0.328) / 0.88 | 0.954 / 0.137 (0.302) / 0.88 | 0.953 / 0.133 (0.311) / 0.87 |
| Compressed (60, 80, 70\*) | 0.953 / 0.027 (0.050) / 0.67 | 0.874 / 0.053 (0.067) / 0.60 | 0.960 / 0.033 (0.059) / 0.76 | 0.958 / 0.034 (0.059) / 0.76 | 0.958 / 0.034 / 0.76 |
| Resized (×0.5, ×0.75, ×1.5, ×0.6\*) | 0.946 / 0.112 (0.269) / 0.85 | 0.882 / 0.054 (0.076) / 0.62 | 0.958 / 0.106 (0.244) / 0.88 | 0.960 / 0.104 (0.227) / 0.87 | 0.959 / 0.112 (0.252) / 0.88 |
| Noisy (σ 2, 4, 3\*) | 0.947 / 0.007 (0.017) / 0.54 | 0.875 / 0.038 (0.067) / 0.51 | 0.955 / 0.009 (0.017) / 0.63 | 0.954 / 0.010 (0.017) / 0.62 | 0.953 / 0.009 / 0.61 |
| Combined (all K_unk\*) | 0.927 / 0.107 (0.387) / 0.73 | 0.872 / 0.053 (0.084) / 0.59 | 0.942 / 0.098 (0.353) / 0.79 | 0.941 / 0.106 (0.344) / 0.80 | 0.944 / 0.089 (0.261) / 0.79 |

\* = K_unk (never fitted).

The worst individual conditions for M6 (mean FPR / FPR increase):

| Condition | FPR | FPR increase |
|---|---|---|
| blur0.8 | 0.207 | +0.185 |
| blur0.8+down0.75 | 0.221 | +0.199 |
| blur0.6 | 0.174 | +0.151 |
| down0.6 | 0.146 | +0.123 |
| down0.75+jpeg60 | 0.123 | +0.101 |

JPEG and noise are harmless for every method. Noise lowers TPR (M6 0.54–0.62).

## 4. Acceptance criteria A1–A8 (every seed required)
| Criterion | Seed 0 | Seed 1 | Seed 2 | Result |
|---|---|---|---|---|
| **A1** fusion vs BEST: ΔAUC ≥ 0.020, CI > 0 | M5 +0.025 [0.013, 0.036] ✓; M6 +0.028 [0.016, 0.039] ✓ | M5 +0.011 [0.004, 0.019] ✗; M6 +0.012 [0.004, 0.021] ✗ | M5 +0.006 ✗; M6 +0.009 [0.003, 0.014] ✗ | **FAIL** (M5 and M6). The CI > 0 in every seed, but the margin is missed |
| **A2 (main)** adaptive vs fixed | path a: ΔAUC 0.0035 < 0.010; path b: wFPR −0.025 < 0.050 | 0.0006; 0.017 | 0.0025; −0.017 | **FAIL**. HF1 p_Holm 0.68; HF2 p_Holm 1.0 |
| **A3** wFPR ≤ 0.10, max FPR increase ≤ 0.10, ≤ BEST − 0.05 | M6 0.303 / 0.286 / BEST 0.403 ✗ | 0.101 / 0.076 / BEST 0.101 ✗ | 0.219 / 0.193 / BEST 0.235 ✗ | **FAIL** (M5 and M6) |
| **A4** TPR ≥ BEST − 0.05 (and ≥ M5 − 0.05), min condition TPR ≥ 0.50 | M6 0.827, min 0.546 ✓ | 0.774, 0.580 ✓ | 0.782, 0.504 ✓ | **PASS** (M5 and M6) |
| **A5** K_unk: AUC ≥ M5 − 0.01, wFPR ≤ 0.15, worst AUC ≥ 0.75 | M6 wFPR 0.345 ✗ | 0.135 ✓ | 0.185 ✗ | **FAIL** (M5 and M6). AUCs pass (0.91–0.94) |
| A6 (qualifying) ECE ≤ 0.05 pooled, ≤ 0.10 per condition; Brier | pooled 0.048, max 0.200 ✗ | 0.044, 0.142 ✗ | 0.014, 0.165 ✗ | **FAIL**. Brier M6 ≤ M5 holds |
| **A7** estimator per class ≥ 0.80, gap ≤ 0.10; leakage ≤ 0.70; swap loss ≤ 0.02 | family ✓, **leak 0.832** ✗, swap 0.0014 / 0.0016 ✓ | same leak ✗, swap 0.0011 / 0.0015 | same leak ✗, swap 0.0007 / −0.0001 | **FAIL** (leakage only) |
| A8 (qualifying) coverage ≥ 0.87; decision coverage ≥ 0.70; inconclusive ≤ 0.30; selective acc. ≥ 0.95; rejection ≤ 0.40 | 0.877 / 0.929; 0.921; 0.079; **0.902**; 0.103 / 0.054 | 0.955 / 0.894; 0.942; 0.058; **0.924**; 0.062 / 0.053 | 0.893 / 0.925; 0.929; 0.071; **0.917**; 0.079 / 0.062 | **FAIL** (selective accuracy only) |

**Primary improvements:**
* **PI1** = A1: fails.
* **PI2** (wFPR ≤ BEST − 0.05 with CI upper < 0, and A4): passes on seed 0 for M5 and M6 (−0.076 [−0.135, −0.025] and −0.101 [−0.168, −0.042]); fails on seed 1, where BEST has the same wFPR. Fails overall.
* **PI3** = A2: fails.

**Hypotheses** (p = max over seeds, Holm over 4):

| Hypothesis | p | p_Holm | Decision |
|---|---|---|---|
| HF1 AUC M6 > M5 | 0.227 | 0.682 | not rejected |
| HF2 wFPR M6 < M5 | 1.0 | 1.0 | not rejected |
| **HF3 AUC M6 > BEST** | **0.002** | **0.008** | **rejected** |
| HF4 disagreement helps (log-loss M7 < M6) | 1.0 | 1.0 | not rejected |

### 4.0 Mean ± SD over seeds (K_train pooled)
| Method | AUC | wFPR | TPR | ECE | Brier |
|---|---|---|---|---|---|
| BEST | 0.934 ± 0.014 | 0.247 ± 0.152 | 0.738 ± 0.041 | 0.043 ± 0.026 | 0.100 ± 0.013 |
| M2 DINOv2 | 0.879 ± 0.013 | **0.067 ± 0.008** | 0.589 ± 0.043 | 0.066 ± 0.021 | 0.142 ± 0.011 |
| M5 | 0.948 ± 0.005 | 0.216 ± 0.106 | 0.795 ± 0.036 | 0.035 ± 0.019 | 0.089 ± 0.006 |
| **M6** | **0.950 ± 0.006** | 0.207 ± 0.101 | 0.794 ± 0.029 | 0.036 ± 0.019 | 0.087 ± 0.005 |
| M8 oracle | 0.948 ± 0.006 | 0.204 ± 0.105 | 0.790 ± 0.029 | 0.038 ± 0.019 | 0.088 ± 0.006 |
| M6-noq | 0.948 ± 0.006 | 0.213 ± 0.101 | 0.795 ± 0.038 | 0.037 ± 0.019 | 0.089 ± 0.006 |
| M6-swap | 0.949 ± 0.006 | 0.207 ± 0.105 | 0.791 ± 0.029 | 0.036 ± 0.019 | 0.088 ± 0.006 |

The seed-to-seed SD of wFPR (about 0.10) is ten times the SD of AUC. The worst condition depends on a handful of photos under one view or crop draw.

### 4.0.1 Why each criterion failed
| Criterion | Reason |
|---|---|
| **A1** | fusion beats BEST on every seed with CI > 0, but the margin (+0.028 / +0.012 / +0.009) misses 0.020 on seeds 1 and 2. BEST = CLIP-F2 is already 0.934, and DINOv2 and aligned CLIP add little ranking information (root cause §2.8) |
| **A2** | adaptivity changes AUC by ≤ 0.0035 and wFPR by −0.017 to +0.025; neither superiority path reaches its margin, and HF1 / HF2 are not Holm-significant (max-over-seeds rule; seed 1 ΔAUC CI includes 0). The oracle and condition-permuted ablations perform the same, so condition information adds nothing in this architecture (root cause §2.6–§2.7) |
| **A3** | worst-condition FPR 0.10–0.30, always blur σ 0.8 (or down ×0.5): CLIP's authentic scores shift by +3 to +4.4 logits under smoothing and dominate the linear sum under a pooled threshold (root cause §2.1–§2.3). On seed 1 the improvement over BEST is 0 |
| **A5** | the same mechanism under unseen conditions: blur σ 0.6, down ×0.6, blur + down give wFPR 0.13–0.34 |
| **A6** | Platt calibration is pooled: per-condition ECE reaches 0.14–0.20 at blur / downscale (miscalibration under shift) |
| **A7** | only the leakage clause fails: q̂ separates clean authentic from clean F2 at 0.832 (F2 looks "smoothed"). The family AUCs and the swap test pass |
| **A8** | selective accuracy 0.90–0.92. Decided errors are degraded-authentic false positives and missed AI images under noise or JPEG. Mondrian cells inherit the estimator's blur→resample confusion (root cause §2.11) |
| **PI1** | = A1 (fails on seeds 1 and 2) |
| **PI2** | the false-positive improvement over BEST holds on seed 0 (M6 −0.101 [−0.168, −0.042]) but not on seed 1, where BEST's wFPR (0.101) equals M6's, and seed 2 (−0.017) |
| **PI3** | = A2 |

**HF3 vs the verdict.** HF3 tests whether fusion is better *at all*. Without a margin, a consistent +0.006 to +0.028 AUC is enough for significance (p_Holm 0.008). The verdict needs the pre-registered *practical* margins and the robustness criteria. Both statements are correct: fusion is reliably but only slightly better, and it does not meet the AAWF robustness goal.

### 4.1 Frozen verdict: **NOT SUPPORTED**
* Rule 1 (adaptive supported) fails on A2 and A7.
* Rule 2 (fusion supported) needs A1, A3, A4 and A5 for M5 or M6; A1, A3 and A5 fail.
* Rule 3 (PARTIAL) needs a primary improvement on **every** seed; none holds.
* Mandatory notes: no claim of reliable calibration or deployment readiness (A6 and A8 failed); A7 is not proof that shortcut learning was eliminated; global detection only.

**What this means scientifically:**
* Fusing the frozen detectors gives a **consistent, statistically significant but small** discrimination gain (+0.6 to +2.8 AUC points, HF3 rejected) and a large recall gain at the same pooled FPR (TPR 0.74 → 0.79).
* It does **not** solve the problem AAWF is meant to solve. Mild blur or downscaling of an authentic photo still triggers false AI alarms 20–30% of the time, because the strongest component (CLIP-F2) carries a smoothness shortcut that the other components cannot outvote.
* Condition-adaptive weighting moved weight in the right direction:
  * under blur, CLIP's mean weight falls from 0.90 to 0.60 and DINOv2's rises from 0.65 to 0.81;
  * the oracle shows that perfect condition knowledge would not help either.

  The limitation is therefore the **objective and the operating rule**, not condition estimation:
  * the fusion minimised pooled log-loss;
  * the threshold fixes a **pooled** 5% FPR, which lets false positives concentrate in the degraded conditions.

## 5. Condition estimator, leakage, class-specific errors, swap, weights (item 7)
| Diagnostic | Value |
|---|---|
| Family AUC: authentic / AI images | blur 0.860 / 0.829; JPEG 0.997 / 0.999; resample 0.908 / 0.892; noise 0.999 / 1.000. All ≥ 0.80; class gaps ≤ 0.031 |
| **Leakage AUC** (q̂ only, clean A vs clean F, grouped out-of-fold) | **0.832**: the preview's 0.88 is **confirmed in direction** (slightly lower at full scale) and fails the ≤ 0.70 rule. F2 images look "degraded" to the estimator, consistent with their smoothness |
| Class-specific estimation errors (cell = clean or one family) | authentic 27.4% (456 / 1666); AI 30.5% (508 / 1666); clean images called degraded: authentic 22 of 119, AI 30 of 119. Most errors are blur ↔ resample confusions |
| Swap ablation (q̂ exchanged with the paired other-class image) | AUC loss 0.0014 / 0.0011 / 0.0007 (pooled), 0.0016 / 0.0015 / −0.0001 (clean) |
| M6 − M5 on clean images | +0.0025 / −0.0004 / +0.0006 |
| OOD fallback rate | 0–1.3% per condition |
| M6 weights (seed 0; mean D1 / D2 / D3) | clean: authentic 0.90 / 0.65 / 0.41, AI 0.81 / 0.69 / 0.40; blur σ 0.8: 0.60 / 0.81 / 0.38; down ×0.5: 0.64 / 0.79 / 0.40; JPEG 60: 0.95 / 0.60 / 0.48; noise σ 4: 0.73 / 0.59 / 0.47. 5th–95th percentiles are in `S_results.json` |
| λ chosen for M6 | 0.1 in 13 of 15 folds (100 in 2) |
| Fixed M5 weights | D1 ≈ 0.75, D2 ≈ 0.6, D3 0.03–0.97 (unstable) |

**Interpretation:**
* The estimator encodes authenticity information, so A7 fails.
* But the fusion's use of q̂ is almost class-independent within a condition, and the swap costs almost nothing. The leak is a **risk that was measured, not an exploited shortcut** on these data.
* Neither statement proves the absence of shortcut learning.

## 6. Uncertainty (A8; M6, K_train, exact counts)
| Seed | Conformal coverage authentic / AI | Decision coverage | Inconclusive | Selective accuracy | Rejection authentic / AI | Decisions AI / AUTH / INC (both / empty) |
|---|---|---|---|---|---|---|
| 0 | 0.877 (1044/1190) [0.835, 0.915] / 0.929 (1105/1190) | 0.921 (2193/2380) [0.905, 0.937] | 0.079 | **0.902** (1977/2193) [0.872, 0.928] | 0.103 / 0.054 | 1178 / 1015 / 187 (172 / 15) |
| 1 | 0.955 / 0.894 | 0.942 | 0.058 | **0.924** [0.897, 0.949] | 0.062 / 0.053 | 1062 / 1181 / 137 |
| 2 | 0.893 / 0.925 | 0.929 | 0.071 | **0.917** [0.892, 0.939] | 0.079 / 0.062 | 1150 / 1062 / 168 |

**Interpretation:**
* Empirical conformal coverage meets its 0.87 target, but **decision coverage is high (≈ 93%) and 8–10% of decided images are wrong**, so selective accuracy stays below 0.95.
  * The class split of those errors was not broken down by condition in this run.
  * Authentic rejection is higher than AI rejection on seeds 0 and 2.
* At α = 0.10 the conformal sets are too permissive to reach 95% selective accuracy. With these detectors, the two A8 targets are only jointly attainable with more abstention. That is a design lesson, not a code fault.
* The disagreement-abstention variant is in `S_results.json`.

## 7. Exploratory second looks (NOT independent evaluation)
**Validation (28 photos previously evaluated in R3-D9), frozen models:**

| Seed | BEST AUC / wFPR | M5 | M6 |
|---|---|---|---|
| 0 | 0.863 / 0.536 | 0.894 / 0.464 | 0.898 / 0.393 |
| 1 | 0.892 / 0.464 | 0.900 / 0.500 | 0.899 / 0.500 |
| 2 | 0.885 / 0.321 | 0.903 / 0.250 | 0.907 / 0.214 |

* Direction agreement with S: HF3 3/3, HF1 2/3, HF2 1/3.
* Worst-condition FPR is very high on these 28 photos.

**FLUX (55, unseen generator):**

| Seed | BEST AUC / wFPR | M5 | M6 | M2 DINOv2 |
|---|---|---|---|---|
| 0 | 0.849 / 0.564 | 0.898 / 0.400 | 0.904 / 0.382 | 0.887 / 0.055 |
| 1 | 0.847 / 0.400 | 0.901 / 0.345 | 0.902 / 0.345 | 0.863 / 0.055 |
| 2 | 0.862 / 0.291 | 0.902 / 0.200 | 0.904 / 0.182 | 0.865 / 0.055 |

* Fusion transfers its AUC gain (+0.04 to +0.06), but only DINOv2 keeps degraded-authentic false positives low.

**TGIF sd2 (global scores only; no partial-edit claim):**
* full regeneration (fr): M6 0.71–0.76, aligned CLIP 0.72–0.82;
* spliced (sp): 0.50–0.53 for every method, which confirms that a local head is required.

## 8. Provisional detector robustness requirement (reported only; not a gate)
| Method | DLR result (seed 0) |
|---|---|
| **M2 DINOv2** | **passes**: max FPR increase 0.034, worst AUC 0.885, absolute wFPR 0.059 |
| M1 / BEST | fails: +0.395 |
| M5 | fails: +0.319 |
| M6 | fails: +0.286 |
| M3 | fails: worst AUC 0.69 |

## 8.1 Root cause and future direction (summary; full analysis in `reports/AAWF_F1_ROOT_CAUSE_ANALYSIS.md`)
* **Confirmed (post-hoc on S out-of-fold):**
  * CLIP-F2's authentic scores shift +3.0 to +4.4 logits under blur and downscaling while DINOv2's do not move.
  * CLIP's logits are 4–5× larger than DINOv2's after calibration, so the linear fusion follows CLIP even when its weight drops from 0.98 to 0.70.
  * The pooled threshold lets 34% of all false positives fall on blur σ 0.8 alone.
  * Within each condition, fused ranking beats DINOv2. Retrospectively, at an equal per-condition 5% FPR, M6's TPR under blur is 0.74 vs 0.59.
  * The estimator leaks (0.832; clean F2 called "blur" 21 vs 7 times) and recognises blur poorly (8–36%).
  * Neither the oracle nor the q̂ ablations show a measurable difference (no equivalence tested), so in the tested configuration estimation is not the binding constraint.
  * The aligned-CLIP branch adds no independent global evidence.
* **Hypotheses:** how much the log-loss objective contributes; whether condition-conditional thresholds can work prospectively without re-introducing the leak.
* **AAWF-F2:** justified only as **robustness-constrained, condition-normalised fusion** with:
  * a class-independent "smoothing" estimator;
  * a Neyman–Pearson constrained comparator and Group DRO as secondary;
  * D1 + D2 as the base and D3 as an ablation.

  Plain re-weighting is not worth repeating.

## 9. Limitations
* **Sample size:** 119 training photos; one photo is about 0.8 FPR points per condition. The validation photos have been seen twice.
* **Conditions:** K_unk contains only approved-family variants.
* **Detectors:** frozen linear models; two of the three were trained on gate-failing F2 data.
* **Threshold rule:** the pooled operating point was pre-registered. A per-condition or minimax-FPR rule was not tested.
* **Environment:** the final level-1 models are pickled and depend on scikit-learn; the Colab versions are recorded.
* **Criteria:** pilot-level and provisional.
* **Root-cause diagnostics:** post-hoc and exploratory, on the same S out-of-fold predictions; they cannot change the verdict.
* **TGIF:** exploratory and domain-confounded.
