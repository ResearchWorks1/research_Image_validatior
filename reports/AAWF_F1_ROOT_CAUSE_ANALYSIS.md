# AAWF-F1 root-cause analysis and future research direction

**Date:** 2026-11-26.

**Basis:**
* The verified, frozen AAWF-F1 outputs (`data/incoming/aawf_fusion_p1/`).
* **Post-hoc, exploratory diagnostics** computed on the saved nested out-of-fold training-photo (S) predictions. These are not pre-registered, so they **cannot change the frozen NOT SUPPORTED verdict**.
* Scripts and raw outputs: `data/colab_runs/aawf_f1_review/root_cause_diagnostics.txt` and `independent_recomputation.txt`.

Labels used throughout:
* **CONFIRMED** = directly measured on the S out-of-fold predictions.
* **HYPOTHESIS** = consistent with the data but not tested causally.
* **RETROSPECTIVE** = an operating point chosen on the same data it is evaluated on (diagnostic only).


## 0. Errata and clarifications (2026-11-26, added after your review; the verdict is unchanged)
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

## 1. The failure in one sentence
Fusion ranks images well in every condition. Under blur σ 0.8, M6 reaches AUC 0.936, higher than DINOv2's 0.878. But mild smoothing **shifts CLIP-F2's scores for authentic photos strongly towards "AI"**, and because the fused score adds CLIP's large logits linearly under a **single pooled threshold**, those shifted authentic photos cross the threshold. DINOv2's stable scores are too small to outvote them.

## 2. Findings
### 2.1 CLIP-F2 score shift on degraded authentic photos: **CONFIRMED (primary cause)**
Mean calibrated logit of authentic images (mean of 3 seeds):

| Condition | CLIP-F2 z1 | DINOv2 z2 | Aligned z3 | M6 fused shift vs clean |
|---|---|---|---|---|
| clean | −4.92 | −1.16 | −0.51 | 0 |
| blur σ 0.8 | **−0.57** (+4.35) | −1.07 (+0.09) | +0.07 | **+4.58** |
| blur σ 0.8 + down ×0.75 | −0.50 (+4.42) | −1.09 | +0.07 | +4.67 |
| down ×0.5 | −1.72 (+3.20) | −1.16 (0.00) | −0.09 | +3.69 |
| down ×0.75 | −1.94 (+2.98) | −1.12 | −0.08 | +3.62 |
| up ×1.5 | −3.24 (+1.68) | −1.13 | −0.24 | +2.27 |
| JPEG 60 | −4.40 (+0.52) | −1.03 | −0.35 | +0.83 |
| noise σ 4 | −5.87 (−0.95) | −1.31 | −0.54 | +0.34 |

* DINOv2's authentic scores do not move (≤ ±0.15 in every condition).
* CLIP's move by +3 to +4.4 logits under smoothing (blur and downscale), the same direction as the F2 smoothness shortcut found by the R3-D9 gate probe.
* **Where the false positives are** (authentic false positives at OP1, all seeds):

  | Method | Total | Blur σ 0.8 | Down ×0.5 | Down ×0.75 | Up ×1.5 | Clean |
  |---|---|---|---|---|---|---|
  | M6 | 220 | **34%** | 18% | 18% | 9% | 4% |
  | M5 | 225 | 34% | 20% | 18% | 8% | 3% |
  | M2 DINOv2 | 177 | 12% | 11% | 11% | 10% | 8% |

  DINOv2's 177 are spread evenly over all 10 conditions (7–12% each).
* **Who causes them:** among M6's false positives on blur σ 0.8 authentic photos, CLIP-F2 alone would also have flagged 34 of 36, 7 of 12 and 22 of 26 (seeds 0 / 1 / 2). DINOv2 alone would have flagged only 6, 6 and 5.

### 2.2 Why DINOv2's robustness is not inherited: **CONFIRMED (mechanism); HYPOTHESIS (best remedy)**
* **Scale dominance.** After Platt calibration on pooled data, CLIP's logits are 4–5× larger than DINOv2's: authentic clean −4.92 vs −1.16; AI clean +3.99 vs +1.37. In a linear sum, a +4.4 swing in CLIP cannot be offset by DINOv2 contributing about −0.76.
* **The adaptive weights moved the right way, but not far enough:**

  | Condition (authentic) | w(CLIP) | w(DINOv2) |
  |---|---|---|
  | clean | 0.98 | 0.57 |
  | blur σ 0.8 | 0.70 | 0.71 |
  | down ×0.5 | 0.72 | 0.68 |

  CLIP's contribution is still −0.40 vs DINOv2's −0.76 at blur σ 0.8, and the fused authentic score still rises by +4.6. CLIP does keep excessive *effective* influence on degraded images; it comes from logit magnitude, not from its weight.
* **Why the weights cannot go further:** the gate (M6) only rescales detector weights; by pre-registered design it has no condition-dependent offset, to prevent authenticity leakage through q̂. Down-weighting CLIP towards 0 under blur would also discard CLIP's AI evidence, which *increases* under blur (AI z1 +3.99 → +5.49). So under log-loss the optimum keeps CLIP.

### 2.3 Threshold calibration is a major contributor: **CONFIRMED retrospectively; HYPOTHESIS prospectively**
* OP1 fixes a **pooled** 5% FPR over all K_train authentic images, so the 5% budget can pile up in the shifted conditions (blur σ 0.8 alone takes 34% of all false positives).
* RETROSPECTIVE diagnostic: with a threshold chosen per true condition at 5% FPR on the same S out-of-fold scores, TPR becomes:

  | Method | clean | blur σ 0.8 | down ×0.5 | JPEG 60 | noise σ 4 |
  |---|---|---|---|---|---|
  | M6 | 0.92 | **0.74** | 0.80 | 0.84 | 0.81 |
  | M5 | 0.90 | 0.71 | 0.79 | 0.85 | 0.81 |
  | M1 CLIP | 0.92 | 0.59 | 0.70 | 0.80 | 0.80 |
  | M2 DINOv2 | 0.62 | 0.59 | 0.62 | 0.58 | 0.56 |

* So **within each condition, the fused ranking is better than DINOv2 alone**, and the problem is score location, not separability.
* This is not a training-only result. Achieving it prospectively requires estimating the condition without the label, which is exactly where §2.5 bites.

### 2.4 The objective prioritises average fit over worst-condition reliability: **CONFIRMED (by construction); HYPOTHESIS (size of its contribution)**
* The level-1 objective is mean log-loss with equal condition weights. The thresholds are a pooled quantile. **No term penalises the worst-condition FPR.**
* Log-loss by condition (M5): clean 0.20, blur σ 0.4 0.20, **blur σ 0.8 0.50**, noise σ 4 0.47, down ×0.5 0.34.
* The blur penalty is real but averaged with nine better conditions. Log-loss is also threshold-free, so it cannot see the false-positive concentration at a fixed operating point.

### 2.5 Condition-estimator authenticity leakage and estimator quality: **CONFIRMED**
* **Full-scale leakage AUC: 0.832** (q̂ alone, clean authentic vs clean F2, grouped out-of-fold). The laptop preview's 0.88 was close.
* **Source of the leak (seed 0, clean images):**
  * mean q̂_blur is 0.34 for AI vs 0.23 for authentic; mean q̂_resample 0.19 vs 0.05;
  * 21 of 119 clean AI images are called "blur" vs 7 of 119 authentic.
  * F2 images look smoothed, which is the gate's smoothness finding again.
* **Accuracy by true condition** (estimated cell = true family):

  | Condition | Authentic | AI |
  |---|---|---|
  | clean | 0.82 | 0.75 |
  | **blur σ 0.4** | 0.08 | 0.18 |
  | **blur σ 0.8** | 0.19 | 0.36 |
  | down ×0.5 | 0.82 | **0.38** |
  | down ×0.75 | 0.98 | 0.87 |
  | up ×1.5 | 0.40 | 0.52 |
  | JPEG | 0.95–1.00 | 0.95–1.00 |
  | noise | 0.98–0.99 | 0.95–1.00 |

  Blur is mostly confused with resampling, and **the accuracy differs by class**: this is the class-dependent part. Overall cell error: authentic 27.4%, AI 30.5%.
* Ranking-based family AUCs (0.83–1.00 per class) passed A7's first clause. They hide that argmax accuracy for blur is poor.

### 2.6 Swap and no-condition ablations: **CONFIRMED (no exploitation, no benefit)**
| Ablation | AUC (mean ± SD) | wFPR | Effect |
|---|---|---|---|
| M6-swap | 0.949 ± 0.006 | 0.207 | loses 0.0007–0.0014 AUC: the fusion is **not** exploiting the leak |
| M6-noq (q̂ permuted) | 0.948 ± 0.006 | 0.213 | **no measurable benefit** of condition information beyond model capacity (equivalence not tested) |
| M6 | 0.950 ± 0.006 | 0.207 | — |

### 2.7 Why the oracle provides little improvement: **CONFIRMED**
| | Pooled AUC | wFPR | blur σ 0.8 FPR |
|---|---|---|---|
| M8 oracle | 0.948 ± 0.006 | 0.204 ± 0.105 | 0.204 |
| M6 | 0.950 ± 0.006 | 0.207 ± 0.101 | 0.207 |

* M8 differs from M6 in only one way: the gate receives the true condition. It keeps the same linear weight-only family, the same log-loss objective and the same pooled threshold.
* Since §2.2–§2.4 are the binding limits **of this configuration**, perfect condition knowledge cannot fix them *within it*. **Estimation accuracy is therefore not the bottleneck for this architecture** (not a general claim). It would become one for any design that conditions thresholds or offsets on q̂ (§3).

### 2.8 Does the aligned-CLIP branch (D3) contribute independent evidence? **CONFIRMED: no, for global fusion on these data**
* Its frozen fixed weight is unstable across folds (0.03–0.97).
* Correlation with the others: z3–z1 0.30–0.47, z3–z2 0.21–0.34.
* Post-hoc grouped-CV branch ablation (logistic on calibrated z, outer folds, exploratory):

  | Branches | AUC, seed 0 / 1 / 2 | wFPR |
  |---|---|---|
  | D1 + D2 + D3 | 0.940 / 0.932 / 0.951 | 0.22 / 0.17 / 0.17 |
  | D1 + D2 | 0.939 / 0.936 / 0.951 | 0.22 / 0.13 / 0.17 |
  | D2 + D3 | 0.908 / 0.880 / 0.871 | 0.10 / 0.11 / 0.10 |
  | D2 alone | 0.888 / 0.867 / 0.861 | 0.06 / 0.07 / 0.08 |

* Removing D3 makes no measurable difference here (post-hoc, no equivalence test). D3 is a weak (0.70–0.77) and degradation-sensitive (0.65 under blur) global detector.
* In R3-D10-a, the VAE trace was useful mainly for TGIF full regeneration (0.80–0.86). That suggests a local or VAE-passage role, not a global-fusion role.

### 2.9 Why HF3 is significant while the verdict is NOT SUPPORTED: **CONFIRMED**
* **HF3** tests "fused AUC > best single AUC" with **no margin**. Each seed's bootstrap distribution of ΔAUC lies above 0 (p 0.0005–0.002), so it survives Holm (p 0.008).
* **A1** requires a **practically relevant margin**, ΔAUC ≥ 0.020, on every seed. Seeds 1 and 2 give +0.012 and +0.009.
* The verdict also needs robustness (A3, A5) and adaptivity (A2), which fail independently.
* **Statistical significance of a small gain ≠ meeting the pre-registered practical criteria.**

### 2.10 Why HF1 is not significant even though two seeds show p = 0.0005: **CONFIRMED**
The pre-registered rule takes the maximum p over seeds (intersection–union). On seed 1, ΔAUC(M6 − M5) = 0.0006 [−0.0009, 0.0023], p 0.227, so HF1 has p_Holm 0.68.

### 2.11 Uncertainty failures: **CONFIRMED (A6 and A8 mechanisms)**
* **A6, calibration.**
  * Pooled ECE is acceptable (0.014–0.048), but per-condition ECE reaches 0.14–0.20 at blur σ 0.8 and down ×0.5.
  * Platt calibration is fitted on pooled data, and degraded authentic images receive inflated AI probabilities (§2.1). This is miscalibration under covariate shift, consistent with Ovadia et al. 2019.
* **A8, selective accuracy 0.90–0.92.**
  * 571 decided errors across the 3 seeds. The largest groups:

    | Condition and class | Errors |
    |---|---|
    | blur σ 0.8, authentic | 66 |
    | noise σ 4, AI (missed) | 51 |
    | down ×0.5, authentic | 45 |
    | down ×0.75, authentic | 40 |
    | JPEG 80, AI | 31 |
    | up ×1.5, authentic | 30 |

  * About one third are degraded-authentic false positives; a large share are AI images missed under noise or JPEG.
  * The blur σ 0.8 authentic errors were mostly assigned the **resample** conformal cell (49 of 66), not their own. Mondrian calibration by *estimated* condition inherits the estimator's errors.
  * **Hypothesis:** α = 0.10 with high decision coverage (about 93%) leaves too few abstentions for 95% selective accuracy. This is an internal tension of the A8 targets with these detectors.

## 3. Future direction: is robustness-constrained adaptive fusion (AAWF-F2) justified?
**Yes, scientifically justified, but only in a form that targets the confirmed cause (§2.1–§2.4) and controls the confirmed risk (§2.5).** Plain re-weighting, which F1 already tested with M5, M6, M6r and M8, is not justified to repeat.

| Alternative | What it addresses | Evidence from F1 | Literature | Main risk | Assessment |
|---|---|---|---|---|---|
| **Robust threshold calibration / condition-conditional score normalisation** (per-condition offsets or thresholds equalising authentic FPR across estimated conditions) | score-location shift (§2.1, §2.3) | retrospective TPR at equal per-condition 5% FPR: M6 0.74 vs DINOv2 0.59 under blur | group-specific thresholds to equalise error rates (Hardt et al., *Equality of opportunity*, NeurIPS 2016); quality- and group-dependent score normalisation in biometric fusion (Poh et al.; Kittler et al.) | offsets conditioned on q̂ reintroduce the authenticity leak (0.83). Needs a class-independent estimator and a swap test | **Primary candidate** |
| **Worst-condition-FPR-constrained optimisation** (Neyman–Pearson / rate-constrained: maximise TPR or AUC subject to FPR_c ≤ α for every condition) | objective (§2.4) | M2 alone already meets about 6–8% wFPR; F1's objective never asked for it | Neyman–Pearson classification (Tong, Feng, Li 2018); rate constraints (Cotter et al., ICML 2019) | with 119 photos, the constraint is estimated from 119 authentic images per condition (resolution 0.8 points); some AUC loss | **Co-primary comparator** (needs no q̂ at test time if constraints are only used in training) |
| **Group-aware / worst-group optimisation** (Group DRO over conditions) | objective (§2.4) | the blur σ 0.8 loss is 2.5× clean | Sagawa et al. ICLR 2020 (Group DRO) | targets loss, not FPR at an operating point; may not fix thresholds | Secondary |
| **Reliability-based weighting** | weights | **M6r already tested: no gain** (wFPR 0.224, worse ECE) | Cruz et al. 2018 (dynamic selection) | — | **Not recommended alone** |
| **Class-independent degradation estimation** | leakage (§2.5), conformal cells (§2.11) | leakage 0.83; blur accuracy 0.08–0.36 and class-dependent | Q-stack (Kryszczuk & Drygajlo 2007: class-independent quality measures in fusion) | a merged "smoothing" family (blur + resample) is easier to estimate and is what matters for the shift; leakage must be measured, not assumed | **Required enabling component** |
| **Detector diversity and branch ablation** | ensemble value | D3 shows no measurable added value in global fusion (post-hoc); D1–D2 correlation 0.47–0.65 | Kuncheva & Whitaker 2003 (ensemble diversity) | replacing D3 needs a genuinely different, robust detector; low-level trace only for high-quality inputs (R3-D10-a) | **Pre-register D1 + D2 as the base**; D3 as an ablation; new branches only when justified |
| **DINOv2-anchored rule** (CLIP may raise the AI score only when DINOv2 agrees, or DINOv2 governs under detected smoothing) | scale dominance (§2.2) | among M6's blur false positives, DINOv2 flags ≤ 6 per seed | structural constraints in fusion (veto / AND rules; Kittler et al. 1998) | recall loss under blur | Candidate ablation within F2 |

**Comparison with F1's methodology:**
* **Keep:** source-grouped nesting, recipe re-selection, training-only operating points, swap / noq / oracle ablations, conformal reporting, all leakage tests.
* **Change:**
  1. The fusion objective or threshold must explicitly control **per-condition authentic FPR**.
  2. **Calibration per estimated (smoothing) condition**, with the estimator's class-independence pre-registered as a gating criterion (leakage AUC ≤ 0.70 *before* the fusion stage).
  3. D3 demoted to an ablation.
  4. A8 targets re-examined for internal consistency (§2.11) **before** freezing. Any change to criteria needs your separate approval; F1's frozen criteria stay as they are.

**Data constraint:** the 28 validation photos have been seen three times; any F2 claim beyond S needs fresh, untouched data. One option is to spend the 28 test candidates once, at the very end, under a pre-registered final test (your decision).

**Recommended next step:** prepare (not implement) an **AAWF-F2 design**:
* robustness-constrained, condition-normalised fusion of D1 + D2;
* a class-independent smoothing estimator;
* a Neyman–Pearson constrained comparator;
* Group DRO as secondary;
* reliability weighting and D3 as ablations;
* CPU only, existing frozen features, no new images.

Nothing has been implemented.

## 4. References
Standard references, not re-checked online in this session:
* Hardt, Price, Srebro, NeurIPS 2016;
* Tong, Feng, Li, *Science Advances* 2018;
* Cotter et al., ICML 2019;
* Sagawa et al., ICLR 2020;
* Kryszczuk & Drygajlo, ICB 2007;
* Kuncheva & Whitaker, *Machine Learning* 2003;
* Kittler et al., IEEE TPAMI 1998;
* Ovadia et al., NeurIPS 2019.

Already checked: Poh et al. / Kittler et al. quality-dependent fusion; Cruz et al. 2018 (see `docs/AAWF_FUSION_PILOT_DESIGN_v1.md` §11).
