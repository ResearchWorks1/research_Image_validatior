# AAWF-F1: first AI-aware attack-adaptive weighted fusion pilot (CPU only). DESIGN v2: criteria for review

* **Status:** APPROVED IN PRINCIPLE (2026-11-26) with corrections. **This v2 adds the exact numerical criteria for your approval.** Nothing is frozen, implemented or executed yet. v1 is kept as `AAWF_FUSION_PILOT_DESIGN_v1.md`.
* **Priority:** **primary research investigation.** The milestone is the first scientifically evaluated AI-aware adaptive fusion prototype.
* **Independent of R3-D10-a:** separate directory (`experiments/aawf_f1/`), package, notebook, Drive folder (`phase2_store/aawf_fusion_p1/`) and verdict.
* **Unchanged:** CP2 NOT APPROVED; Phase 3 NOT APPROVED; F2 gate 0.65 unchanged; no new images; blockchain deferred.
* **Scope:** **global AI-generation detection only. F1 makes no claim of partial AI-edit detection**; that is the job of the separate local head (§4.9).

## 1. Question and main comparison
Does fusion of CLIP-F2, DINOv2-F2 and aligned-CLIP, with weights that adapt to an **estimated** image condition, outperform **optimised fixed-weight fusion**? **This is the main research comparison (M6 vs M5).**

Secondary questions:
* Does fusion outperform the best single detector?
* Does it reduce false positives on degraded authentic images while retaining recall?
* Can it support calibrated inconclusive decisions?

R3-D9 motivation (28 validation photos): CLIP-F2 AUC 0.945 with a +58-point blur false-positive increase; DINOv2-F2 0.85 and stable (+4); aligned CLIP 0/84 false positives but TPR 0.26. These numbers need independent validation.

## 2. Data and detectors
| Set | Photos | Role |
|---|---|---|
| S (training split) | 119 (SDXL 46, PixArt 39, SD3.5 34) | **everything learned**: calibration, estimator, reliability, recipe re-selection, weights, λ, thresholds, conformal quantiles. Source-grouped, fully nested |
| C (validation) | 28 | **exploratory second look only** (already evaluated in R3-D9); no fitting, selection or tuning; never called confirmation |
| X (FLUX) | 55 | exploratory only |
| T (test candidates) | 28 | **untouched** (loader guard) |
| TGIF sd2-fr / sd2-sp (R3-D9 E features, clean) | 80 | exploratory global-score illustration only; **no partial-edit claim**. SDXL-fr and PS-sp excluded |

**Detectors** (R3-D9 frozen recipes; verified by `require_freeze`, freeze `042d144c…`):

| ID | Detector | Contrast |
|---|---|---|
| D1 | CLIP-F2 | `TF|clip` |
| D2 | DINO-F2 | `TF|dino` |
| D3 | CLIP-aligned | `TV|clip` |

Seeds 0, 1 and 2 are the R3-D9 view/crop seeds.

### 2.1 Leakage audit of the frozen R3-D9 recipes (correction 4)
| Possible leak | Assessment | Control in F1 |
|---|---|---|
| R3-D9 chose each recipe (view, C) by GroupKFold over **all 119 S photos**, so the choice "saw" photos that will be F1 held-out folds | mild selection optimism if the frozen (view, C) were reused inside F1's out-of-fold procedure | **Recipe re-selection inside every F1 fold:** the R3-D9 grid (view ∈ {Vg, Vn} × C ∈ {0.01, 0.1, 1, 10}) is re-selected by inner grouped CV on that fold's training photos only. The frozen R3-D9 (view, C) is **not** used for any S out-of-fold score. The agreement rate with the frozen choice is reported |
| Final R3-D9 models were fitted on all of S | their S scores are in-sample | never used for S; used only for C, X and TGIF (not in S) |
| R3-D9 S out-of-fold files (`*__oof.npz`) | produced with R3-D9's folds and frozen choices | **not reused**; recomputed in F1 folds |
| R3-D9 τ | clean-only operating point | not used by F1 methods; reported for continuity only |
| Choice of the 3 detectors and of the blur emphasis | made after seeing R3-D9 validation results (C) | declared: **C cannot confirm anything in F1**, it is a second look only |
| Backbone pre-training (CLIP, DINOv2) | external, frozen | none needed |

**Automated leakage tests** (run before the freeze):
* every held-out photo's images, conditions and views appear in no training fold of any level;
* recipe re-selection and every learned component read only training-fold photos (asserted by photo-id sets);
* a synthetic "leak canary" photo feature planted in the held-out fold must not change any fitted parameter.

### 2.2 Degradation conditions (approved family; applied to every class identically, before the R3-D9 view)
**Pixel scale:** uint8 RGB in [0, 255]. **Order inside a condition:** blur → resample → noise → JPEG (only the listed steps). Then the R3-D9 view: Vn crop or Vg tile, JPEG q U[70, 95] with draws per photo.

| Set | Conditions (exact) |
|---|---|
| **K_train** (10) | `clean`; `blur0.4`, `blur0.8` (cv2.GaussianBlur, kernel auto, σ in pixels); `jpeg60`, `jpeg80` (PIL, 4:2:0, quality q); `down0.5`, `down0.75` (INTER_AREA to ×k, INTER_CUBIC back to the original size); `up1.5` (INTER_CUBIC to ×1.5, INTER_AREA back); `noise2`, `noise4` |
| **K_unk** (8): never used to fit anything | `blur0.6`; `jpeg70`; `down0.6`; `noise3`; `blur0.4+jpeg70`; `down0.75+jpeg60`; `noise2+jpeg80`; `blur0.8+down0.75` |
| **Reserved:** refused by the validator | blur σ ≥ 1.0, WebP, social-media chains |

**Noise (Decision 3: σ 2–4 approved for these exploratory experiments only):**
* additive i.i.d. Gaussian, mean 0, σ ∈ {2, 3, 4} grey levels on the 0–255 scale, independent per pixel and channel;
* added in float64, then `np.rint`, then clipped to [0, 255], then cast to uint8;
* generator: `numpy.random.default_rng(seed_of('aawf_f1_noise', group_id, condition, seed))`, where `seed_of` is the R3-D9 SHA256-based integer. **All image types of one photo receive the identical noise field** (same size), so the noise is class-independent;
* applied to authentic and AI images alike.

**This does not change** `loader.AugConfig` or the final training augmentation protocol.

**Image types:** A and F under every condition; A1 and V under K_train (secondary aligned-proxy task). All conditions and views of a photo stay in that photo's fold (correction 5).

## 3. Methods (nine compared under identical conditions; correction 1)
| # | ID | Method |
|---|---|---|
| 1 | M1 | CLIP-F2 only |
| 2 | M2 | DINO-F2 only |
| 3 | M3 | CLIP-aligned only |
| 4 | M4 | equal-weight fusion: mean of calibrated logits |
| 5 | **M5** | **optimised fixed-weight fusion:** logistic stacking on (z1, z2, z3), weights ≥ 0 (softplus), L2 λ by inner CV |
| 6 | **M6** | **condition-adaptive fusion (primary)**: fused logit = b₀ + Σ_k softplus(a_k + Σ_j B_kj · q̂_j) · z_k. **No q̂ main effect.** L2 on B, λ ∈ {0.1, 1, 10, 100} by inner CV |
| 7 | M6r | reliability-weighted adaptive fusion: weights ∝ Σ_c π_c(q̂) · max(0, AUC_k(c) − 0.5), with no fitted fusion parameters beyond the reliability table |
| 8 | M7 | M6 + disagreement inputs d = (\|z1 − z2\|, sd(z1, z2, z3), 1[sign z1 ≠ sign z2]) as main effects |
| 9 | M8 | **oracle:** M6 with the true condition-family indicators instead of q̂. **Diagnostic only**: never selected and never in a verdict |

**Ablations** (corrections 7 and 8):

| Ablation | What it does | What it shows |
|---|---|---|
| **M6-noq** | M6's gated architecture and regularisation with q̂ replaced by its training-set mean (condition estimation removed) | differs from M5 only in parameterisation; isolates the value of condition estimation |
| **M6-swap** | each image gets the q̂ of its **paired image of the other class** (same photo, same condition) | if the q̂ weights encode authenticity, swapping them lowers the AUC |
| **M6-clean** | M6 vs M5 on clean images only | adaptive gains should come from degraded conditions, not clean ones |

**Identical evaluation for every method:**
* same photos, conditions, views, folds and bootstrap resamples;
* the same threshold rule (§4.6);
* the same uncertainty procedure (§4.7).

**Best single detector:** among M1–M3, the highest pooled K_train out-of-fold AUC, chosen per seed.

## 4. Methodology
### 4.1 Image-condition estimator (correction 6)
* **Input:** 16 no-reference measurements of the received image, before the view:
  * log Laplacian variance, Tenengrad, hf_ratio;
  * Immerkær noise σ;
  * 8 × 8 blockiness and DCT-histogram periodicity;
  * resampling periodicity (Popescu & Farid);
  * 8 BRISQUE-style MSCN statistics.
* **Output:** q̂ = (P(blur), P(JPEG), P(resample), P(noise)) from four one-vs-rest logistic models. Combined conditions activate several families.
* **Training:** targets are the applied families; grouped out-of-fold on S; trained on A and F jointly.
* **Evaluated separately on authentic and on AI images:** per family and per class: AUC, accuracy at 0.5, and the confusion of the condition sets.
* **OOD:** squared Mahalanobis distance of the measurement vector to the K_train training distribution, with a fold-fitted Ledoit–Wolf covariance. An input is OOD if the distance exceeds the 99th percentile of the S out-of-fold values. M6, M6r and M7 then fall back to the M5 weights and use the stricter inconclusive rule (§4.7).

### 4.2 Calibration
* Platt scaling per detector on inner out-of-fold logits pooled over K_train, with equal weight per condition.
* Isotonic calibration is a sensitivity analysis only.

### 4.3 Reliability table
R[k, c] from nested out-of-fold scores:
* AUC, PR-AUC, log-loss, Brier, ECE;
* absolute FPR and FPR increase vs clean at the detector's own τ;
* TPR at τ.

R is a published output.

### 4.4 Shortcut investigation for condition-dependent weights (correction 7)
1. **Leakage AUC:** grouped out-of-fold logistic using q̂ alone to separate clean A from clean F.
2. **M6-swap ablation** (§3).
3. **M6-clean:** clean-condition ΔAUC between M6 and M5.
4. **Weight profiles:** the learned weight of each detector per condition, with bootstrap CIs.
5. **Spearman ρ** within class between M6's fused score and authentic smoothness (hf_ratio, lap_var), compared with M5.

### 4.5 Disagreement
* d as defined for M7.
* Also tested as an inconclusive trigger (§4.7).

### 4.6 Nesting, thresholds and equivalent operating points (corrections 3 and 14)
**Fully nested.** For each outer GroupKFold(5) fold:
1. inner GroupKFold(4) on the training photos gives level-0 out-of-fold scores (recipe re-selected inside, §2.1);
2. calibrators, estimator, OOD statistics, reliability table, λ, fusion weights, τ and conformal quantiles are fitted on those inner scores;
3. level-0 is refit on all training photos of the fold (re-selected recipe), and the held-out photos are scored and fused.

Folds: `GroupKFold` on photo groups, ordered by `sha256('aawf_f1|' + group)`, identical for every method and seed.

**Operating points (all methods compared at each):**
* **OP-1 (primary):** τ_m = 95th percentile (numpy linear) of the method's inner out-of-fold scores on **authentic images pooled over K_train, equal weight per condition**. That is a pooled authentic FPR target of 5%, including degraded authentic images.
* **OP-2:** fixed TPR. The threshold gives a pooled TPR of 0.80 on inner out-of-fold scores; FPR is reported.
* **OP-3:** fixed coverage. Abstain on the 20% of images with the smallest |p − 0.5|, using thresholds from inner out-of-fold data; selective accuracy is reported at 0.80 coverage.
* **Continuity:** the R3-D9 clean-only τ for M1–M3.

### 4.7 Uncertainty and inconclusive decisions (corrections 12 and 13)
**Primary method:** Mondrian split-conformal prediction, class-conditional and condition-conditional:
* nonconformity = 1 − p̂(true class);
* calibrated per class **and per estimated condition family** (argmax q̂; "clean" when all q̂ < 0.5) on inner out-of-fold scores, with **one score per photo per cell**;
* α = 0.10; OOD inputs use α = 0.02.

| Prediction set | Decision |
|---|---|
| {AI} | AI |
| {authentic} | AUTHENTIC |
| {AI, authentic} or empty | **INCONCLUSIVE** |

**Disagreement rule (sensitivity):** also inconclusive when sign(z1) ≠ sign(z2) and |z1 − z2| exceeds its inner out-of-fold 90th percentile.

**Reported metrics:**
* coverage per class (fraction whose set contains the true label);
* decision rate;
* **selective accuracy** (accuracy among decided);
* inconclusive rate;
* **class-specific rejection rates** (inconclusive among authentic and among AI);
* risk–coverage curves and AURC.

**Assumptions and limitations (stated in every report):**
* Split-conformal coverage is guaranteed only if calibration and test points are **exchangeable**.
* **Correlated variants:** the 18 conditions × image types of one photo are dependent. F1 therefore calibrates with one score per photo per (class, condition-family) cell and resamples by photo. The guarantee is marginal over photos, not over variants.
* **Distribution shift:** K_unk, FLUX, TGIF and any new attack break exchangeability. Coverage there is an empirical diagnostic, not a guarantee.
* **Condition-conditional calibration** uses the estimated condition. Misclassified conditions receive the wrong cell's quantile, and the report gives coverage by true and by estimated condition.
* **Small cells:** about 119 photos per cell make the quantile resolution about 1/120. Coverage CIs are reported.

### 4.8 Detector-level robustness requirement (DLR): provisional exploratory criteria only
For every method, on S out-of-fold at OP-1:
* (i) FPR increase vs clean ≤ 10 percentage points for every K_train condition;
* (ii) worst-condition ROC-AUC ≥ 0.75.

**Absolute FPR per condition is always reported alongside.**

DLR results are **reported, not part of the F1 verdict**. They are not a CP2 gate change, and the F2 gate stays at 0.65.

### 4.9 The local AI-edit head (planned, not part of F1)
* **Two-headed AAWF:**
  * global head (this fusion): authentic vs fully AI-generated;
  * separate **local head** (partial-edit plan): localisation map, s_loc and its own calibrated logit, with schema 0.3 `reliability` fields.
* The same q̂-gated reliability mechanism will weight both heads later.
* **Outputs stay separate:** fully AI / partially AI-edited (with map) / authentic / inconclusive. AI involvement, reference derivation and ownership are not merged.
* **F1 makes no partial-edit claim.** TGIF sd2 is shown only to document the expected limitation of global scores.

## 5. Experimental matrix
| Block | Methods | Data | Conditions | Seeds | Role |
|---|---|---|---|---|---|
| B0 | leakage tests, recipe re-selection audit | S | — | 0–2 | must pass before the freeze |
| B1 | D1–D3 reliability R[k, c] | S nested out-of-fold | K_train | 0–2 | descriptive, published |
| B2 | estimator q̂, OOD | S nested out-of-fold, A and F separately | K_train fit; K_train + K_unk eval | image-level | **A7** |
| B3 | 9 methods + 3 ablations | S nested out-of-fold | K_train | 0–2 | **A1–A4, A6, A8** |
| B4 | 9 methods + ablations | S nested out-of-fold | K_unk | 0–2 | **A5** |
| B5 | 9 methods | S nested out-of-fold, A1 vs V | K_train | 0–2 | secondary (aligned proxy) |
| B6 | frozen 9 methods | C, 28 photos | K_train ∪ K_unk | 0–2 | **exploratory second look** |
| B7 | frozen 9 methods | X, FLUX 55 | K_train ∪ K_unk | 0–2 | exploratory |
| B8 | frozen M1–M7 | TGIF sd2-fr / sd2-sp | clean | 0–2 | exploratory illustration (no partial-edit claim) |
| B9 | DLR for all methods | S nested out-of-fold | K_train | 0–2 | provisional, reported |

**Freeze order:** B0 → B1–B5 (S only) → write-once freeze (config, criteria, final level-0 and level-1 models, τ, conformal quantiles, S results hash) → B6 → B7 → B8 → report.

## 6. Exact acceptance criteria (for approval; all on S fully nested out-of-fold, at OP-1, **every seed 0, 1, 2 must pass**)
**Definitions** (A = authentic images, F = fully AI images):
* **AUC_pool(K)** = ROC-AUC over all (A, F) images of condition set K.
* **FPR_c** = fraction of authentic images in condition c with score ≥ τ.
* **wFPR(K)** = max_c∈K FPR_c.
* **ΔFPR_c** = FPR_c − FPR_clean.
* **TPR_pool**, **TPR_c** = the corresponding true-positive rates.
* **CI** = 95% photo-level paired percentile bootstrap (B = 2000, seed 0; the same resamples for all methods).

| ID | Criterion | Exact rule (every seed) |
|---|---|---|
| **A1** | fusion beats the best single detector | AUC_pool(K_train)[m] − AUC_pool(K_train)[best single] ≥ **0.020** and CI lower bound > **0** |
| **A2** | **MAIN: adaptive beats fixed** | **(a)** AUC_pool(K_train)[M6] − [M5] ≥ **0.010** with CI lower > **0**, **or (b)** wFPR(K_train)[M5] − [M6] ≥ **0.050** with CI lower > **0**; **and** non-inferiority on the other measure: ΔAUC ≥ **−0.010** and wFPR(M6) ≤ wFPR(M5) + **0.020** |
| **A3** | false positives on degraded authentic images | wFPR(K_train)[m] ≤ **0.10**; max_c ΔFPR_c[m] ≤ **0.10**; and wFPR[m] ≤ wFPR[best single] − **0.05** |
| **A4** | recall retained | TPR_pool[m] ≥ TPR_pool[M5] − **0.05** (for m = M6) and ≥ TPR_pool[best single] − **0.05**; min_c TPR_c[m] ≥ **0.50** |
| **A5** | unknown and combined conditions | on K_unk: AUC_pool[m] ≥ AUC_pool[M5] − **0.010** (for m = M6); wFPR(K_unk)[m] ≤ **0.15**; worst-condition AUC(K_unk)[m] ≥ **0.75** |
| A6 (qualifying) | calibration | ECE (10 equal-mass bins) ≤ **0.05** pooled K_train and ≤ **0.10** per condition; Brier[M6] ≤ Brier[M5] + **0.005** |
| **A7** | estimator validity and no authenticity shortcut | per family, out-of-fold AUC ≥ **0.80 on authentic images and ≥ 0.80 on AI images separately**, with \|AUC_auth − AUC_AI\| ≤ **0.10**; leakage AUC (q̂ alone, clean A vs F) ≤ **0.70**; M6-swap: AUC_pool[M6] − AUC_pool[M6-swap] ≤ **0.020** on clean and ≤ **0.020** pooled |
| A8 (qualifying) | uncertainty | per-class conformal coverage ≥ **0.87** (nominal 0.90) on K_train; inconclusive rate ≤ **0.30**; selective accuracy ≥ **0.95**; each class-specific rejection rate ≤ **0.40** |

A1, A3, A4 and A5 are evaluated for m = M6, and separately for m = M5 (needed by the verdict rules). A7 is required for any credit to adaptivity.

### 6.1 Statistical hypotheses (Holm–Bonferroni over 4, α = 0.05, one-sided)
**p-values:** paired photo bootstrap, p = (1 + #{b : stat_b ≤ 0}) / (B + 1), with B = 2000 and minimum 0.0005. **p = the maximum over seeds.**

| ID | Hypothesis | Statistic |
|---|---|---|
| **HF1 (main)** | AUC_pool(K_train)[M6] > [M5] | ΔAUC |
| **HF2 (main)** | wFPR(K_train)[M6] < [M5] | wFPR(M5) − wFPR(M6) |
| HF3 | AUC_pool(K_train)[M6] > [best single] | ΔAUC |
| HF4 | log-loss[M7] < log-loss[M6] (disagreement adds evidence) | Δ log-loss |

### 6.2 Verdict rules (pre-registered; applied in order)
1. **ADAPTIVE FUSION SUPPORTED (pilot level):** A2 and A7 pass, and A1, A3, A4 and A5 pass for M6.
2. **FUSION SUPPORTED, ADAPTIVITY NOT SHOWN:** rule 1 fails, and A1, A3, A4 and A5 pass for M5 or for M6. The report names which method, and whether the cause was A2 or A7.
3. **PARTIAL:** rules 1–2 fail, and for M5 or M6 either (A3 and A4 pass) or (A1 and A4 pass). The failed criteria are named.
4. **NOT SUPPORTED:** otherwise.

**Every verdict text also reports:**
* A6 and A8 (qualifying);
* DLR (provisional);
* HF1–HF4 with Holm results;
* the oracle gap (M8 − M6);
* the second look on C and FLUX, labelled exploratory.

C and FLUX never change the verdict. No verdict approves CP2, Phase 3, deployment or a gate change, and none claims partial-edit capability.

### 6.3 Second look and exploratory reporting
B6 (C) and B7 (FLUX) report every metric above at the frozen thresholds:
* absolute FPR, FPR increase, TPR, ROC-AUC, PR-AUC, balanced accuracy;
* Wilson and bootstrap CIs;
* exact TP / FN / FP / TN;
* uncertainty metrics.

Each table is headed "exploratory second look: photos previously evaluated in R3-D9" or "exploratory (FLUX)". The report says only whether the direction of HF1–HF3 agrees.

## 7. Safeguards (checklist)
1. Source-grouped nested learning only.
2. Recipe re-selection inside folds.
3. No reuse of R3-D9 out-of-fold files or τ for S.
4. Leakage tests (B0).
5. Variants and conditions of a photo stay in one fold.
6. The estimator is evaluated per class.
7. The shortcut ablations (M6-swap, M6-noq, M6-clean).
8. Oracle diagnostic only.
9. Validation and FLUX are a second look only.
10. Test candidates untouched; reserved conditions refused; SDXL-fr and PS-sp excluded.
11. Write-once freeze before C, X and TGIF.
12. Input checksums. R3-D9 is read-only.
13. Outputs only in `aawf_fusion_p1/`.
14. Failure isolation for X and TGIF.

## 8. Runtime and storage (estimates; laptop unit costs; Colab CPU assumed 1–2× slower)
| Part | Estimate |
|---|---|
| CLIP + DINOv2 features, both views (needed for recipe re-selection): S ≈ 119 × (2 × 17 new + 2 × 9) × 3 seeds ≈ 18.6 k renderings × about 0.2 s | 1–2 h |
| C | 15–25 min |
| FLUX | 25–50 min |
| Estimator measurements | 10 min |
| Nested fitting, including recipe re-selection (about 1,500 small logistic fits) | 20–40 min |
| Bootstrap, CIs and conformal | 15–25 min |
| **Total (Colab CPU, free, resumable)** | **3–4.5 h** |

* A T4 option (inference only): about 1 h in total.
* RAM < 4 GB. Drive 150–250 MB (float16 features, scores, models, reports). VM disk about 2 GB.
* Laptop: automated tests and a 10-photo pseudo-split smoke run only.

## 9. Expected outcomes and limitations
**Expected (prior):**
* M5 and M6 gain mainly on degraded-authentic false positives through DINOv2.
* Whether adaptive beats fixed (A2) is genuinely uncertain.
* q̂ "blur" may leak authenticity because of F2 smoothness; A7 and M6-swap test this.

**Limitations:**
* **Small data:** 119 training photos; C has been seen; K_unk varies only the approved family.
* **Detectors:** frozen linear detectors, two of them trained on gate-failing F2 data.
* **Conformal:** guarantees are marginal and fail under shift.
* **Scope:** global only.
* **Criteria:** pilot-level.

## 10. Literature
As in v1 §11 (in `AAWF_FUSION_PILOT_DESIGN_v1.md`): quality-dependent biometric fusion (Kittler, Poh et al. 2007; Poh et al. TIFS benchmark), dynamic classifier selection (Cruz et al. 2018), stacking (Wolpert 1992), calibration (Platt; Zadrozny & Elkan; Guo et al. 2017), selective classification (Chow 1970; Geifman & El-Yaniv 2017) and conformal prediction (Vovk et al. 2005; Angelopoulos & Bates 2021).

Added in v2 (standard references, not re-checked online):
* Ledoit & Wolf, *A well-conditioned estimator for large-dimensional covariance matrices*, J. Multivariate Analysis 2004;
* Tibshirani et al., *Conformal prediction under covariate shift*, NeurIPS 2019 (why shift breaks the plain guarantee).

## 11. Final corrections (2026-11-26) and frozen implementation
Approved for implementation with these clarifications. They are all part of the frozen config (`experiments/aawf_f1/aawf_f1/resources/config.json`, sha256 `7fde8d3526369a84ab2ce756fb449c2d21dc1690d8a3e9eb649677673e72462e`).

**A2 (main):**
* The superiority path must pass its point margin in every seed **and** be Holm-rejected: HF1 for AUC (≥ 0.010), or HF2 for wFPR (≥ 0.050).
* Non-inferiority on the other metric uses **bootstrap CIs**:
  * AUC path: the CI upper bound of wFPR(M6) − wFPR(M5) ≤ 0.020;
  * wFPR path: the CI lower bound of ΔAUC ≥ −0.010.

**Training-only selection:**
* **BEST** (best single detector) is chosen inside each outer fold, from the level-1 training rows of that fold: inner out-of-fold scores, highest pooled K_train AUC.
* **M5**'s weights and every λ are fitted the same way.
* Thresholds:
  * OP1: 5% pooled authentic FPR;
  * OP2: TPR 0.80;
  * OP3: 80% coverage band;
  * plus the conformal quantiles.

  All come from inner out-of-fold scores of training photos. **No evaluation-set-derived operating point is computed.** Any future one would be labelled a retrospective diagnostic.

**A7:** the numbers are unchanged. The report includes:
* class-specific condition-estimation errors (confusion by true cell, for authentic and AI separately);
* M6 weight distributions per condition and class (mean, 5th and 95th percentiles);
* swap results.

Passing A7 is **not** proof that shortcut learning has been eliminated.

**A8:** empirical conformal coverage (true label in the set) is distinct from decision coverage (fraction decided).

| A8 rule | Value |
|---|---|
| Conformal coverage | ≥ 0.87 per class |
| Decision coverage | ≥ 0.70 |
| Inconclusive rate | ≤ 0.30 |
| Selective accuracy | ≥ 0.95 |
| Per-class rejection | ≤ 0.40 |

All are reported with exact counts, Wilson and photo-bootstrap CIs. A6 and A8 remain qualifying; if either fails, the verdict text states "NO claim of reliable calibration or deployment readiness".

**Primary improvements (for PARTIAL):**
* **PI1:** A1 passes for M5 or M6.
* **PI2:** for M5 or M6, wFPR[m] ≤ wFPR[BEST] − 0.05 with the CI upper bound of wFPR[m] − wFPR[BEST] < 0, and A4 passes.
* **PI3:** A2 passes.

**Verdict:**
1. **ADAPTIVE SUPPORTED:** A2, A7, and A1/A3/A4/A5 for M6.
2. **FUSION SUPPORTED, ADAPTIVITY NOT SHOWN:** A1/A3/A4/A5 for M5 or M6.
3. **PARTIAL:** any of PI1–PI3.
4. **NOT SUPPORTED:** none of them.

**Implementation decisions found necessary during testing** (they do not change scope):
* **Penalty:** λ shrinks only the adaptive gates B and the disagreement terms c towards the fixed-weight solution; the base weights get a fixed tiny ridge.
  * The first implementation also shrank the base weights. With small data, inner CV then always chose the strongest penalty and collapsed M5, M6, M7 and M8 to the same equal-weight solution, which made the main comparison trivially null.
  * Found in the real-data smoke run and fixed. For M5, λ has no effect.
* **M6-noq** = M6 trained and applied with q̂ randomly permuted across images. That removes condition information while keeping capacity; a constant q̂ is mathematically identical to M5, which is reported anyway.
* **Noise seed:** int(sha256('r3d8|aawf_f1_noise|<group>|<condition>')[:16], 16) mod 2^63, giving the same field for every image type of a photo.
* **Features** are stored in float16. A1 and V are computed under K_train only (secondary B5).
* **Conformal:** one score per photo per (class, estimated-cell). Cells with fewer than 20 photos fall back to class-only.
